# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""FlashInfer SM120 Cake MegaMoE (MXFP4 activations) for the routed experts of a DSA prefill CP Prefill.

With ``SGLANG_FI_MOE_EP=cake_mxfp4`` on the ``--moe-a2a-backend megamoe`` build, every MoE call runs the routed
experts through ``flashinfer.moe_ep.MoEEpLayer`` (one layer object per MoE layer, all sharing the backend's pooled
workspace) instead of DeepGEMM MegaMoE; the shared expert stays on the model's MLP. The FP4 experts are stored once:
the kernel's transformed FC1 / FC2 alias ``w13_weight`` / ``w2_weight``, and the checkpoint-layout scales are freed.

Requires DSA prefill CP or DP attention with size == EP size (every rank reaches each MoE layer of a step), no CUDA
graphs and no runtime EPLB: the megamoe build has no other path for a step to take.

Unset, the megamoe build keeps the SM120 routed path of ``mega_moe.py`` (DeepGEMM, or FlashInfer's Cake kernel with
MXFP8 activations under ``SGLANG_SM120_MEGAMOE_FLASHINFER``), whose weight build needs DeepGEMM's SM120 routed-MoE API.
This path converts the checkpoint's MXFP4 experts with FlashInfer alone.

Environment:
  SGLANG_FI_MOE_EP              cake_mxfp4 ("" = off: the mega_moe.py SM120 routed path)
  SGLANG_FI_MOE_EP_MAX_ROWS     rows per EP rank of one MoE call (default 4096 = a 16K chunk over CP4)
  SGLANG_FI_MOE_EP_CHECK_EVERY  read the kernel's protocol word every N MoE calls (a host sync; default 0 = never)
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.eplb.expert_distribution import (
    _ExpertDistributionRecorderReal,
    get_global_expert_distribution_recorder,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

ENV_KERNEL = "SGLANG_FI_MOE_EP"
ENV_MAX_ROWS = "SGLANG_FI_MOE_EP_MAX_ROWS"
ENV_CHECK_EVERY = "SGLANG_FI_MOE_EP_CHECK_EVERY"
KERNEL = "cake_mxfp4"
# Measured V19 settings (FlashInfer PR #8634 + kernel_sched); the transport table picks P2P where reachable.
RETURN_CODEC = "int8"
TRANSPORT_TABLE = "lsa_where_reachable"
LOG_EVERY = 4300


class _Stats:
    layers = 0
    seconds_build = 0.0
    calls = 0
    rows = 0
    max_rows = 0
    checks = 0


def fi_moe_ep_overlay_enabled() -> bool:
    kernel = os.environ.get(ENV_KERNEL, "").strip()
    if not kernel:
        return False
    if kernel != KERNEL:
        raise RuntimeError(f"{ENV_KERNEL} must be {KERNEL} or unset, got {kernel!r}")
    return get_moe_a2a_backend().is_megamoe()


def _max_rows() -> int:
    return int(os.environ.get(ENV_MAX_ROWS, "4096"))


def _prefill_cp_size() -> int:
    from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
    from sglang.srt.runtime_context import get_parallel

    return int(get_parallel().attn_cp_size) if is_dsa_enable_prefill_cp() else 1


def _check_deployment(world: int) -> None:
    """Every step must reach this layer with an equal row count on every EP rank."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_parallel

    cp = _prefill_cp_size()
    # Attention DP (--attn-dp-size); --dp-size counts model replicas.
    dp = int(get_parallel().attn_dp_size)
    if cp != world and not (cp == 1 and dp == world):
        raise RuntimeError(
            f"{ENV_KERNEL}: needs DSA prefill CP or DP attention with size == EP size (EP{world}, CP {cp}, DP {dp})"
        )
    graph = get_exec().graph
    graphs = graph.cuda_graph_config
    if not graph.disable_cuda_graph and (
        graphs.decode.backend != Backend.DISABLED
        or graphs.prefill.backend != Backend.DISABLED
    ):
        raise RuntimeError(f"{ENV_KERNEL}: needs CUDA graphs disabled")
    if get_exec().moe.enable_eplb:
        raise RuntimeError(
            f"{ENV_KERNEL}: runtime EPLB moves the expert weights; use a static placement"
        )


def _cp_rows_bound(global_num_tokens, num_tokens: int, cp_size: int) -> int:
    """Rows per EP rank of a step, the same on every rank (DP attention: cp_size 1, the largest rank's rows).

    The round-robin split pads the step to equal shares of ceil(N / cp_size); a step shorter than cp_size is not
    split and every rank holds all N rows. This is the sizing xutizhou/sglang#15 uses for the MegaMoE launch.
    """
    share = -(-max(int(n) for n in global_num_tokens) // cp_size)
    return max(share, int(num_tokens))


# ---------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------


def _ue8m0_bytes(scale: torch.Tensor) -> torch.Tensor:
    """FP32 power-of-two block scales -> UE8M0 exponent bytes (exact; refuses anything else)."""
    if scale.dtype != torch.float32:
        raise RuntimeError(
            f"{ENV_KERNEL}: expected fp32 FP4 block scales, got {scale.dtype}"
        )
    bits = scale.contiguous().view(torch.int32)
    if bool(((bits & 0x807FFFFF) != 0).any()):
        raise RuntimeError(
            f"{ENV_KERNEL}: FP4 block scales are not positive powers of two"
        )
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def _megakernel_config(*, intermediate: int, top_k: int, swiglu_limit):
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp4_bf16_cake import (
        Sm120_Mxfp4_Mxfp4_Bf16_Cake_MegaMoeConfig,
    )

    limit = 0 if swiglu_limit is None else int(swiglu_limit)
    if swiglu_limit is not None and float(limit) != float(swiglu_limit):
        raise RuntimeError(
            f"{ENV_KERNEL}: swiglu_limit {swiglu_limit} is not an integer"
        )
    return Sm120_Mxfp4_Mxfp4_Bf16_Cake_MegaMoeConfig(
        intermediate_size=intermediate,
        top_k=top_k,
        swiglu_limit=limit,
        shared_expert=None,
        transport_table=TRANSPORT_TABLE,
        kernel_sched=True,
        return_codec=RETURN_CODEC,
    )


# One copy of the kernel's constant FP8 filler operands per (shape, device), shared by all layers.
_FILLERS: dict = {}


def _shared_filler(tensor: torch.Tensor) -> torch.Tensor:
    key = (tuple(tensor.shape), tensor.dtype, tensor.device)
    return _FILLERS.setdefault(key, tensor)


def _warm_fillers(device, hidden: int, intermediate: int) -> None:
    """Create the filler operands in the default pool before a pooled conversion would put them in the private one."""
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_weights import (
        _noshared_operands,
    )

    for t in _noshared_operands(device, hidden, intermediate):
        _shared_filler(t)


def _transform_aliasing(
    pack, w13_u8: torch.Tensor, w2_u8: torch.Tensor, *, hidden: int, intermediate: int
):
    """Kernel preprocessing of the canonical pack; FC1 / FC2 then alias the layer's w13 / w2 storage."""
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake import (
        preprocess_mega_weights,
    )

    tw = preprocess_mega_weights(
        pack, hidden_size=hidden, intermediate_size=intermediate
    )
    w13_u8.copy_(tw.w1_fp4.view(torch.uint8))
    if tw.w2_fp4.data_ptr() != w2_u8.data_ptr() and not torch.equal(
        tw.w2_fp4.view(torch.uint8), w2_u8
    ):
        raise RuntimeError(f"{ENV_KERNEL}: FC2 is not the canonical w2 layout")
    return dataclasses.replace(
        tw,
        w1_fp4=w13_u8.view(tw.w1_fp4.dtype),
        w2_fp4=w2_u8.view(tw.w2_fp4.dtype),
        w1_b8=_shared_filler(tw.w1_b8),
        w2_b8=_shared_filler(tw.w2_b8),
    )


class _ConversionPool:
    """Private CUDA allocator pool for one layer's weight conversion.

    In the default pool the conversion's persistent outputs are carved out of cached segments that its temporaries
    (and other weight post-processing) freed, and pin them: measured ~0.3 GiB per GPU at EP4 that SGLang's KV sizing
    cannot reclaim. ``out()`` copies a persistent output into fresh default-pool memory.
    """

    def __init__(self) -> None:
        self.pool = torch.cuda.MemPool()
        self._released = False

    def __enter__(self):
        self._ctx = torch.cuda.use_mem_pool(self.pool)
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self._ctx.__exit__(*exc)
        return False

    def out(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self._released:
            torch.cuda.empty_cache()
            self._released = True
        copy = torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device
        )
        copy.copy_(tensor)
        return copy

    def close(self) -> None:
        self.pool = None
        torch.cuda.empty_cache()


def _transformed_out(tw, conv: _ConversionPool, keep_storage: tuple):
    """Copy the transformed weights out of the conversion pool, except the aliased w13 / w2 and the shared fillers."""
    keep = {t.untyped_storage().data_ptr() for t in keep_storage}
    keep |= {v.untyped_storage().data_ptr() for v in _FILLERS.values()}
    changes = {}
    for f in dataclasses.fields(tw):
        t = getattr(tw, f.name)
        if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() not in keep:
            changes[f.name] = conv.out(t)
    return dataclasses.replace(tw, **changes)


def _drop_checkpoint_scales(layer) -> None:
    """The FlashInfer layer holds its own kernel-layout scales; nothing else reads these."""
    for scale_param in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
        scale_param.data = scale_param.data.new_empty((scale_param.shape[0], 0, 0))


def build_fi_moe_ep_experts_weights(layer) -> None:
    """Fp8MoEMethod.process_weights_after_loading hook for FP4 experts (instead of the MegaMoE weight build)."""
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEWeightPack,
    )

    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    t0 = time.time()
    num_experts, ep_size = int(layer.num_experts), int(layer.moe_ep_size)
    if num_experts % ep_size or int(layer.num_local_experts) != num_experts // ep_size:
        raise RuntimeError(
            f"{ENV_KERNEL}: expects plain EP sharding (no redundant / fused shared slots); got num_experts="
            f"{num_experts} ep_size={ep_size} num_local_experts={layer.num_local_experts}"
        )
    group = get_moe_ep_group().device_group
    world = torch.distributed.get_world_size(group)
    rank = torch.distributed.get_rank(group)
    if world != ep_size:
        raise RuntimeError(
            f"{ENV_KERNEL}: MoE EP group size {world} != moe_ep_size {ep_size}"
        )
    _check_deployment(world)

    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    if w13.dtype != torch.int8 or w2.dtype != torch.int8:
        raise RuntimeError(
            f"{ENV_KERNEL}: expected packed E2M1 int8 experts, got {w13.dtype}/{w2.dtype}"
        )
    e, n1, half_h = w13.shape
    hidden, intermediate = 2 * half_h, n1 // 2
    w13_u8, w2_u8 = w13.view(torch.uint8), w2.view(torch.uint8)
    _warm_fillers(w13.device, hidden, intermediate)
    conv = _ConversionPool()
    with conv:
        pack = MoEWeightPack(
            w13_u8,
            w2_u8,
            _ue8m0_bytes(layer.w13_weight_scale_inv.data),
            _ue8m0_bytes(layer.w2_weight_scale_inv.data),
        )
        transformed = _transform_aliasing(
            pack, w13_u8, w2_u8, hidden=hidden, intermediate=intermediate
        )
    transformed = _transformed_out(transformed, conv, (w13_u8, w2_u8))
    layer.fi_moe_ep_layer = MoEEpLayer(
        bootstrap=BootstrapConfig(
            world_size=world,
            rank=rank,
            device=torch.cuda.current_device(),
            process_group=group,
        ),
        fleet_params=FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=_max_rows(),
            token_hidden_size=hidden,
        ),
        weights=pack,  # not stored when transformed_weights is supplied
        backend=MegaConfig(
            megakernel=_megakernel_config(
                intermediate=intermediate,
                top_k=int(layer.top_k),
                swiglu_limit=layer.moe_runner_config.swiglu_limit,
            ),
            quantize_input=True,
            preprocess_weights=False,
            transformed_weights=transformed,
        ),
    )
    del pack, transformed
    _drop_checkpoint_scales(layer)
    conv.close()
    _Stats.layers += 1
    _Stats.seconds_build += time.time() - t0
    if _Stats.layers == 1 or _Stats.layers % 10 == 0:
        logger.info(
            "%s=%s: built %d MoE layers (EP%d rank %d, %d local experts, max_rows %d, %.1fs)",
            ENV_KERNEL,
            KERNEL,
            _Stats.layers,
            world,
            rank,
            e,
            _max_rows(),
            _Stats.seconds_build,
        )


# ---------------------------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------------------------


def forward_fi_moe_ep(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
    input_ids_global: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    from flashinfer.moe_ep import MoEEpTensors

    experts = moe.experts
    num_tokens = int(hidden_states.shape[0])
    synced = None if forward_batch is None else forward_batch.global_num_tokens_cpu
    rows = _cp_rows_bound(synced or [num_tokens], num_tokens, _prefill_cp_size())
    shared_output = None
    if num_tokens > 0:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        # The DeepSeek-V4 layer loop may already hold the recorder's current layer (nested with_value asserts).
        rec = get_global_expert_distribution_recorder()
        held = (
            isinstance(rec, _ExpertDistributionRecorderReal)
            and rec._current_layer_idx.value is not None
        )
        # Routed as the mega_moe.py path routes (TopK resolves the dispatch info and padding itself).
        with nullcontext() if held else rec.with_current_layer(moe.layer_id):
            if (
                not moe.is_hash
                and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
            ):
                from sglang.srt.multimodal.dsv41.vl_routing import vision_topk

                topk_output = vision_topk(moe, router_logits, input_ids_global)
            else:
                topk_output = moe.topk(hidden_states, router_logits, **topk_kwargs)
        topk_ids = topk_output.topk_ids.to(torch.int64).contiguous()
        topk_weights = topk_output.topk_weights.to(torch.float32)
        if not moe.routed_scaling_factor_fused_in_topk:
            topk_weights = topk_weights * float(moe.routed_scaling_factor)
        topk_weights = topk_weights.contiguous()
        shared_output = moe._forward_shared_experts(hidden_states)
    else:
        topk_ids = torch.empty(
            (0, int(experts.top_k)), dtype=torch.int64, device=hidden_states.device
        )
        topk_weights = torch.empty(
            (0, int(experts.top_k)), dtype=torch.float32, device=hidden_states.device
        )

    # Collective on the EP group: every rank calls it for every MoE layer of the step, also with 0 tokens.
    # A step above max_rows per rank (mix-dcp: an owner's extend plus helper segments) runs in equal chunks.
    hidden_states = hidden_states.contiguous()
    out = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    fi_layer = experts.fi_moe_ep_layer
    chunks = max(1, -(-rows // _max_rows()))
    size = -(-rows // chunks)
    for c in range(chunks):
        start, end = min(c * size, num_tokens), min((c + 1) * size, num_tokens)
        chunk_rows = min(size, rows - c * size)
        fi_layer.stage_inputs(
            MoEEpTensors(
                hidden_states=hidden_states[start:end],
                topk_ids=topk_ids[start:end],
                topk_weights=topk_weights[start:end],
            ),
            compile_tokens_per_rank=chunk_rows,
            rows_by_rank=[chunk_rows] * int(experts.moe_ep_size),
        )
        fi_layer.compute_staged(output=out[start:end])
    routed = out
    _after_call(experts, num_tokens)
    if shared_output is None:
        return routed
    return shared_output.add_(routed)


def _after_call(experts, num_tokens: int) -> None:
    _Stats.calls += 1
    _Stats.rows += num_tokens
    _Stats.max_rows = max(_Stats.max_rows, num_tokens)
    check_every = int(os.environ.get(ENV_CHECK_EVERY, "0"))
    if check_every > 0 and _Stats.calls % check_every == 0:
        fi_layer = experts.fi_moe_ep_layer
        perr = fi_layer._kernel.protocol_error(fi_layer._workspace)
        _Stats.checks += 1
        if perr != 0:
            raise RuntimeError(
                f"{ENV_KERNEL}: protocol_error={perr} after {_Stats.calls} layer calls "
                f"(layer {experts.layer_id}); the call's output is invalid"
            )
    if _Stats.calls == 1 or _Stats.calls % LOG_EVERY == 0:
        logger.info(
            "%s=%s: %d layer calls, %d rows (max %d per call), protocol_error checks %d (all 0)",
            ENV_KERNEL,
            KERNEL,
            _Stats.calls,
            _Stats.rows,
            _Stats.max_rows,
            _Stats.checks,
        )
