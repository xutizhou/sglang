"""SGLang-owned glue for EvenMoE, the framework-neutral MoE load balancer.

EvenMoE (https://github.com/ai-dynamo/evenmoe, import name ``evenmoe``) owns
the algorithms (L1 expert placement: EPLB variants, UltraEP; L2 replica
routing: static, LPLB, Waterfill, UltraEP). SGLang stays the authority over
the committed expert placement and the collectives; this module translates
between the two. Everything here is a no-op unless
``--moe-load-balancer-algorithm`` is set, and ``evenmoe`` is only imported then.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_exec, get_parallel

_STANDARD_TOPK_OUTPUT_CLS = None


def _get_standard_topk_output_cls():
    global _STANDARD_TOPK_OUTPUT_CLS
    if _STANDARD_TOPK_OUTPUT_CLS is None:
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        _STANDARD_TOPK_OUTPUT_CLS = StandardTopKOutput
    return _STANDARD_TOPK_OUTPUT_CLS


_FORWARD_MODE_TO_STAGE = {
    ForwardMode.EXTEND: "prefill",
    ForwardMode.DLLM_EXTEND: "prefill",
    ForwardMode.DECODE: "decode",
    ForwardMode.MIXED: "mixed",
    ForwardMode.IDLE: "idle",
    ForwardMode.TARGET_VERIFY: "speculative",
    ForwardMode.DRAFT_EXTEND_V2: "speculative",
}


def route_topk_ids_inplace_fast(
    *,
    layer_id: int,
    routed_ids: torch.Tensor,
    num_tokens: int,
    num_token_non_padded: Optional[torch.Tensor],
    padded_rows_masked: bool,
) -> Optional[torch.Tensor]:
    """Zero-allocation in-place fast path for ``auto`` / ``local_waterfill``.

    Returns the remapped ``routed_ids`` tensor when handled (with padded rows
    preserved or masked directly inside the CUDA kernel), or ``None`` to fall
    back to the generic ``route_topk_with_mlb`` pipeline.
    """
    context = get_context()
    if context.resources.mlb_placement_refresh is not None:
        return None
    wf_router = mega_gate_inplace_waterfill_router()
    if wf_router is None:
        return None
    if num_tokens <= 0:
        if wf_router.p2p_active_for_layer(layer_id):
            wf_router.route_inplace_empty(layer_id, routed_ids.device)
            return routed_ids
        return None
    topk_ids = routed_ids if routed_ids.is_contiguous() else routed_ids.contiguous()
    use_wf = (
        wf_router.passes > 0
        and num_tokens >= wf_router.min_tokens
        and wf_router.has_replicated_layer(layer_id)
    )
    rank_invariant = get_exec().moe.moe_a2a_backend == "none"
    ep_rank = -1 if rank_invariant else get_parallel().moe_ep_rank
    wf_router.route_inplace(
        layer_id,
        topk_ids,
        rank_seed=0 if rank_invariant else ep_rank * 2654435761,
        passes=wf_router.passes if use_wf else 0,
        my_rank=ep_rank,
        num_token_non_padded=None if padded_rows_masked else num_token_non_padded,
    )
    context.resources.expert_distribution_recorder.on_select_experts(topk_ids=topk_ids)
    return topk_ids


def route_topk_with_mlb(
    *,
    moe_load_balancer,
    layer_id: int,
    topk_output,
    num_tokens: int,
    num_token_non_padded: Optional[torch.Tensor],
    routed_scaling_factor: float,
    padded_rows_masked: bool = False,
):
    """Run the configured L2 pipeline and materialize SGLang TopK output.

    ``topk_output`` holds logical expert ids straight from the router; the
    returned output holds physical ids (and the fused shared-expert slot when
    the pipeline routes it) and has been recorded for EPLB statistics. Routed-
    experts capture keeps the logical ids and runs in TopK before this call.
    """

    context = get_context()
    refresh = context.resources.mlb_placement_refresh
    if refresh is not None:
        # Per-layer refresh re-plans this layer from the current batch and
        # commits it before routing reads the placement.
        refresh(layer_id, topk_output.topk_ids)

    # Zero-copy, zero-wrapper fast path for auto -> local_waterfill:
    # runs waterfill on heavy prefill batches (>= min_tokens) and 1-kernel
    # in-place uniform/affinity replica remap (passes=0) on small / decode batches.
    if refresh is None and num_tokens > 0:
        wf_router = mega_gate_inplace_waterfill_router()
        if wf_router is not None:
            topk_ids = topk_output.topk_ids
            if not topk_ids.is_contiguous():
                topk_ids = topk_ids.contiguous()
            use_wf = (
                wf_router.passes > 0
                and num_tokens >= wf_router.min_tokens
                and wf_router.has_replicated_layer(layer_id)
            )
            rank_invariant = get_exec().moe.moe_a2a_backend == "none"
            ep_rank = -1 if rank_invariant else get_parallel().moe_ep_rank
            wf_router.route_inplace(
                layer_id,
                topk_ids,
                rank_seed=0 if rank_invariant else ep_rank * 2654435761,
                passes=wf_router.passes if use_wf else 0,
                my_rank=ep_rank,
                num_token_non_padded=None
                if padded_rows_masked
                else num_token_non_padded,
            )
            context.resources.expert_distribution_recorder.on_select_experts(
                topk_ids=topk_ids
            )
            return _get_standard_topk_output_cls()(
                topk_weights=topk_output.topk_weights,
                topk_ids=topk_ids,
                router_logits=topk_output.router_logits,
            )

    from evenmoe.adapters.sglang import (
        to_routing_request,
        to_sglang_routing_output,
    )

    StandardTopKOutput = _get_standard_topk_output_cls()

    request = to_routing_request(
        context=context,
        layer_id=layer_id,
        logical_topk_ids=topk_output.topk_ids,
        topk_weights=topk_output.topk_weights,
        token_count=(
            num_token_non_padded if num_token_non_padded is not None else num_tokens
        ),
        stage=_current_stage(),
        routed_scaling_factor=routed_scaling_factor,
    )
    decision = moe_load_balancer.route_tokens(request)
    output = to_sglang_routing_output(
        decision,
        context=context,
        router_logits=topk_output.router_logits,
        routed_scaling_factor=routed_scaling_factor,
    )
    # With a balancer, physical ids are recorded here rather than in TopK.
    context.resources.expert_distribution_recorder.on_select_experts(
        topk_ids=output.recorded_physical_topk_ids
    )
    return StandardTopKOutput(
        topk_weights=output.topk_weights,
        topk_ids=output.topk_ids,
        router_logits=output.router_logits,
    )


def _current_stage() -> Optional[str]:
    """Routing stage of the active forward (ForwardContext.forward_mode)."""
    if not has_forward_context():
        return None
    return _FORWARD_MODE_TO_STAGE.get(get_forward_context().forward_mode)


def get_configured_moe_load_balancer_pipeline():
    """The server's ``--moe-load-balancer-algorithm`` pipeline, or None."""
    return get_moe_load_balancer_pipeline(get_exec().moe.moe_load_balancer_algorithm)


def native_ep_dispatch_algorithm_for_auto() -> Optional[str]:
    """Return SGLang's native ``ep_dispatch_algorithm`` when ``auto`` resolves
    L2 to plain ``static`` or ``dynamic`` (or ``local_waterfill`` on MegaGate).

    Delegating plain ``static``/``dynamic`` L2 mapping to SGLang's native path
    preserves fused kernels such as ``bf16_mega_gate`` and avoids per-layer
    Python post-TopK overhead, while keeping EvenMoE active for L1 placement.
    For ``local_waterfill`` under MegaMoE + MegaGate, we also keep MegaGate
    active and invoke the in-place CUDA waterfill hook inside ``run_mega_gate``.
    """
    if get_exec().moe.moe_load_balancer_algorithm != "auto":
        return None
    moe_load_balancer = get_context().resources.moe_load_balancer
    if moe_load_balancer is None:
        return None
    resolved = getattr(moe_load_balancer, "routing_pipeline", None)
    if (
        resolved is None
        or resolved.input_transform is not None
        or uses_coupled_placement(resolved)
        or refreshes_placement_per_layer(resolved)
    ):
        return None
    if resolved.policies == ("static",):
        return "dynamic" if get_exec().moe.moe_a2a_backend == "none" else "static"
    if resolved.policies == ("dynamic",):
        return "dynamic"
    if resolved.policies == ("local_waterfill",):
        from sglang.srt.environ import envs

        if (
            get_exec().moe.moe_a2a_backend == "megamoe"
            and envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()
        ):
            return "dynamic"
    return None


def mega_gate_inplace_waterfill_router():
    """Return the prepared EvenMoE ``LocalWaterfillL2Router`` for fast in-place routing, or None."""
    if get_exec().moe.moe_load_balancer_algorithm not in ("auto", "local_waterfill"):
        return None
    ctx = get_context()
    moe_load_balancer = ctx.resources.moe_load_balancer
    if moe_load_balancer is None:
        return None
    resolved = getattr(moe_load_balancer, "routing_pipeline", None)
    if resolved is None or resolved.policies != ("local_waterfill",):
        return None
    router = getattr(moe_load_balancer, "_routing_policies", {}).get("local_waterfill")
    if router is None:
        return None
    metadata = ctx.resources.expert_location_metadata
    if (
        metadata is not None
        and getattr(metadata, "_local_waterfill_router", None) is not router
    ):
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        dev = metadata.physical_to_logical_map.device
        cpu_map = metadata.physical_to_logical_map_cpu
        rank_invariant = get_exec().moe.moe_a2a_backend == "none"
        ep_rank = -1 if rank_invariant else get_parallel().moe_ep_rank
        for layer_id in range(metadata.num_layers):
            router.prepare_layer_map(
                layer_id,
                cpu_map[layer_id],
                num_logical=metadata.num_logical_experts,
                num_ranks=metadata.ep_size,
                device=dev,
                my_rank=ep_rank,
            )
        metadata._local_waterfill_router = router
    return router


def resolve_moe_load_balancer():
    """The MoELoadBalancer a target (Hash)TopK under construction routes through.

    None unless the pipeline routes after TopK. ModelRunner publishes the
    target's balancer before it builds the model, so it is bound once here
    instead of being attached to every router after loading.
    """
    pipeline = get_configured_moe_load_balancer_pipeline()
    if pipeline is None or not pipeline.capabilities.requires_post_topk_routing:
        return None
    moe_load_balancer = get_context().resources.moe_load_balancer
    if moe_load_balancer is None:
        raise RuntimeError(
            "--moe-load-balancer-algorithm routes after TopK, but no "
            "MoELoadBalancer is published; ModelRunner must create it before "
            "building the model."
        )
    if native_ep_dispatch_algorithm_for_auto() is not None:
        return None
    return moe_load_balancer


def get_moe_load_balancer_pipeline(algorithm):
    """Parse ``--moe-load-balancer-algorithm`` into an EvenMoE RoutingPipeline."""
    if algorithm is None:
        return None
    try:
        from evenmoe import RoutingPipeline
    except ImportError as error:
        raise ImportError(
            "--moe-load-balancer-algorithm requires the evenmoe package "
            "(https://github.com/ai-dynamo/evenmoe)."
        ) from error

    pipeline = RoutingPipeline.from_value(algorithm)
    if not pipeline.steps:
        # A set flag must name a policy; leaving it unset is the off state.
        raise ValueError(
            f"--moe-load-balancer-algorithm {algorithm!r} names no routing "
            "policy; omit the flag to disable EvenMoE routing."
        )
    return pipeline


def uses_coupled_placement(pipeline_or_balancer) -> bool:
    """Whether routing is coupled to its own placement policy (today: UltraEP).

    Routing consumes state that placement produces (a per-source-rank quota), so
    the two run as a pair, and the layout keeps each rank's master experts
    fixed. Accepts a RoutingPipeline or the MoELoadBalancer built from it; a
    balancer is asked about its routing pipeline, since its own default
    placement policy is set from --eplb-algorithm for every pipeline.
    """
    pipeline = getattr(pipeline_or_balancer, "routing_pipeline", pipeline_or_balancer)
    return pipeline is not None and pipeline.placement_policy is not None


def refreshes_placement_per_layer(pipeline_or_balancer) -> bool:
    """Whether ``--enable-eplb`` re-plans placement one layer at a time inside
    the forward (``eplb.layer_refresh``) instead of the periodic whole-model
    rebalance (``EPLBManager``).
    """
    refresh_mode = getattr(pipeline_or_balancer, "placement_refresh_mode", None)
    if callable(refresh_mode):
        return refresh_mode() == "per_layer"
    return uses_coupled_placement(pipeline_or_balancer)


def resolve_pipeline_a2a_backend(pipeline, moe_a2a_backend: str) -> str:
    """The ``--moe-a2a-backend`` to run ``pipeline`` with: the requested one if
    supported, else the pipeline's first supported backend SGLang has."""
    from evenmoe.adapters.sglang import resolve_sglang_a2a_backend

    return resolve_sglang_a2a_backend(pipeline.capabilities, moe_a2a_backend)
