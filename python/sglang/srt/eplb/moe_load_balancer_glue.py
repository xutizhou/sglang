"""SGLang-owned glue for EvenMoE, the framework-neutral MoE load balancer.

EvenMoE (https://github.com/ai-dynamo/evenmoe, import name ``evenmoe``) owns
the algorithms (L1 expert placement: EPLB variants, UltraEP; L2 replica
routing: static, LPLB, Waterfill, UltraEP). SGLang stays the authority over
the committed expert placement and the collectives; this module translates
between the two. Everything here is a no-op unless
``--moe-load-balancer-algorithm`` is set, and ``evenmoe`` is only imported then.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_exec, get_parallel

_FORWARD_MODE_TO_STAGE = {
    ForwardMode.EXTEND: "prefill",
    ForwardMode.DLLM_EXTEND: "prefill",
    ForwardMode.DECODE: "decode",
    ForwardMode.MIXED: "mixed",
    ForwardMode.IDLE: "idle",
    ForwardMode.TARGET_VERIFY: "speculative",
    ForwardMode.DRAFT_EXTEND_V2: "speculative",
}


def route_topk_with_mlb(
    *,
    moe_load_balancer,
    layer_id: int,
    topk_output,
    num_tokens: int,
    num_token_non_padded: Optional[torch.Tensor],
    routed_scaling_factor: float,
):
    """Run the configured L2 pipeline and materialize SGLang TopK output.

    ``topk_output`` holds logical expert ids straight from the router; the
    returned output holds physical ids (and the fused shared-expert slot when
    the pipeline routes it) and has been recorded for EPLB statistics. Routed-
    experts capture keeps the logical ids and runs in TopK before this call.
    """

    from evenmoe.adapters.sglang import (
        to_routing_request,
        to_sglang_routing_output,
    )

    from sglang.srt.layers.moe.topk import StandardTopKOutput

    context = get_context()
    refresh = context.resources.mlb_placement_refresh
    if refresh is not None:
        # Per-layer refresh re-plans this layer from the current batch and
        # commits it before routing reads the placement.
        refresh(layer_id, topk_output.topk_ids)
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


def resolve_moe_load_balancer():
    """Bind target routers to the balancer ModelRunner published before model construction."""
    from sglang.srt.layers.moe.utils import is_draft_moe_model

    if is_draft_moe_model() or get_exec().moe.moe_load_balancer_algorithm is None:
        return None
    moe_load_balancer = get_context().resources.moe_load_balancer
    if moe_load_balancer is None:
        raise RuntimeError(
            "--moe-load-balancer-algorithm routes after TopK, but no "
            "MoELoadBalancer is published; ModelRunner must create it before "
            "building the model."
        )
    if not moe_load_balancer.routing_capabilities.requires_post_topk_routing:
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

    A different question from coupling, though today the same pipelines answer
    yes: only UltraEP refreshes per layer, and EvenMoE does not declare it apart.
    """
    return uses_coupled_placement(pipeline_or_balancer)


def resolve_pipeline_a2a_backend(pipeline, moe_a2a_backend: str) -> str:
    """The ``--moe-a2a-backend`` to run ``pipeline`` with: the requested one if
    supported, else the pipeline's first supported backend SGLang has."""
    from evenmoe.adapters.sglang import resolve_sglang_a2a_backend

    return resolve_sglang_a2a_backend(pipeline.capabilities, moe_a2a_backend)


# UltraEP's kernel solves at most this many EP ranks per NVLink domain.
_MAX_GPUS_PER_NVL = 72


@functools.cache
def _moe_ep_group_is_one_nvlink_clique() -> bool:
    """Whether every MoE EP rank sits in one NVLink clique.

    Checks the GPUs that actually form the EP group rather than this node's
    fabric support, so an MNNVL-capable job spread over several racks, or a
    rack with fabric capable GPUs that are not joined into one clique, still
    gets per-host domains. Collective over the EP group's CPU group; cached, so
    it runs once per process.
    """
    if not torch.cuda.is_available():
        return False
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        is_one_nvlink_clique,
    )
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    return is_one_nvlink_clique(
        get_moe_ep_group().cpu_group,
        torch.device("cuda", torch.cuda.current_device()),
    )


def ultraep_placement_kwargs(moe_load_balancer) -> dict:
    """``policy_metadata`` for an EvenMoE placement request, when UltraEP needs it.

    UltraEP solves placement once per NVLink domain and reads the domain size
    from ``policy.metadata["num_nvl_ranks"]``. EvenMoE fills that in itself
    only when no ``policy_metadata`` is given, and its default depends on the
    EvenMoE version (the GPUs per host, or the whole EP group), so always pass
    the resolved size explicitly through the existing ``policy_metadata``
    argument. On a single node and on an EP group inside one NVLink clique (an
    NVL72 rack) the whole EP group is one domain, so pass ``ep_size``. On
    multi-node HGX the domain is one host, so pass the GPUs per host.
    ``SGLANG_EVENMOE_NUM_NVL_RANKS`` overrides the choice. ``rank`` is passed
    alongside, as EvenMoE would fill it in. Only UltraEP reads the metadata, so
    other placement policies get no keyword.

    The clique check is a collective over the MoE EP group, so the first call
    has to happen on every EP rank at the same point:
    ``create_moe_load_balancer`` makes it at startup and later requests reuse
    the cached answer.
    """
    # The balancer's default L1 is the policy to_placement_request names.
    if getattr(moe_load_balancer, "placement_policy", None) != "ultraep":
        return {}

    parallel = get_parallel()
    ep_size, nnodes = parallel.ep_size, parallel.nnodes
    override = envs.SGLANG_EVENMOE_NUM_NVL_RANKS.get()
    if override is not None:
        num_nvl_ranks = override
    elif nnodes <= 1:
        # One node is one NVLink domain: the whole EP group.
        num_nvl_ranks = ep_size
    else:
        if _moe_ep_group_is_one_nvlink_clique():
            # GB200/GB300 NVL72: every tray in the rack shares one NVLink domain.
            num_nvl_ranks = ep_size
        elif ep_size % nnodes != 0:
            raise ValueError(
                f"UltraEP needs the EP group evenly spread across nodes to use "
                f"the GPUs per host as its NVLink domain (ep_size={ep_size}, "
                f"nnodes={nnodes}); set SGLANG_EVENMOE_NUM_NVL_RANKS to the "
                f"NVLink domain size."
            )
        else:
            num_nvl_ranks = ep_size // nnodes

    if num_nvl_ranks == ep_size and ep_size > _MAX_GPUS_PER_NVL:
        raise ValueError(
            f"UltraEP solves at most {_MAX_GPUS_PER_NVL} EP ranks per NVLink "
            f"domain, but the EP group has {ep_size} ranks and would be "
            f"solved as one domain; set SGLANG_EVENMOE_NUM_NVL_RANKS to the "
            f"NVLink domain size."
        )
    if (
        num_nvl_ranks <= 0
        or num_nvl_ranks > _MAX_GPUS_PER_NVL
        or ep_size % num_nvl_ranks != 0
    ):
        raise ValueError(
            f"UltraEP needs num_nvl_ranks to be between 1 and "
            f"{_MAX_GPUS_PER_NVL} and to evenly divide the EP group (got "
            f"ep_size={ep_size}, num_nvl_ranks={num_nvl_ranks}); set "
            f"SGLANG_EVENMOE_NUM_NVL_RANKS to a valid NVLink domain size."
        )
    return {
        "policy_metadata": {
            "rank": parallel.moe_ep_rank,
            "num_nvl_ranks": num_nvl_ranks,
        }
    }
