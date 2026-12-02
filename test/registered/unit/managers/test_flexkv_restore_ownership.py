"""Exercise the real scheduling methods without loading the GPU serving stack."""

import ast
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _load_method(filename, class_name, method_name, namespace):
    # Execute the complete production method, not a copy of the guard logic.
    path = Path(__file__).resolve().parents[4] / "python/sglang/srt/managers" / filename
    tree = ast.parse(path.read_text())
    node = next(
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == class_name
    )
    method = (
        node
        if isinstance(node, ast.FunctionDef)
        else next(
            item
            for item in node.body
            if isinstance(item, ast.FunctionDef) and item.name == method_name
        )
    )
    method.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            method,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[method_name]


# The production restore guard, shared by the scheduler and the policy.
has_uncommitted_restore = _load_method(
    "schedule_policy.py", "has_uncommitted_restore", "has_uncommitted_restore", {}
)


class AddReqResult(Enum):
    CONTINUE = auto()
    OTHER = auto()
    NO_TOKEN = auto()
    UNSCHEDULABLE = auto()


class _WaitingQueue(list):
    def reorder(self, items):
        self[:] = list(items)


def _scheduler_case(*, chunked=False, flexkv=True, defer_shared=None):
    req = SimpleNamespace(
        rid="restore",
        cache_request_handle=CacheRequestHandle("restore", 0),
        init_next_round_input=MagicMock(),
        beam_group=None,
        token_indices_to_pool=None,
        kv=SimpleNamespace(holds_kv=False),
        time_stats=SimpleNamespace(observe_storage_prefetch_ready=MagicMock()),
    )
    leased = {req.rid}
    cache = SimpleNamespace(
        buffer_pipeline=None,
        storage_prefetch_retries=None,
        has_uncommitted_restore=lambda r: r.rid in leased,
        check_prefetch_progress=MagicMock(return_value=True),
        pop_prefetch_loaded_span=MagicMock(return_value=(0, None)),
    )
    if defer_shared is not None:
        cache.should_defer_shared_restore = defer_shared
    running = SimpleNamespace(reqs=[], batch_is_full=False, is_empty=lambda: True)
    adder = SimpleNamespace(
        can_run_list=[],
        preempt_list=[],
        rem_chunk_tokens=16,
        new_chunked_req=None,
        running_batch=running,
        add_one_req=MagicMock(return_value=AddReqResult.OTHER),
        add_chunked_req=MagicMock(return_value=None),
        budget_state=lambda: AddReqResult.CONTINUE,
        should_defer=lambda _req: False,
    )
    # The production rule for when a rejected admission may be retried.
    batch_is_full_after_rejection = _load_method(
        "schedule_policy.py", "PrefillAdder", "batch_is_full_after_rejection", {}
    )
    adder.batch_is_full_after_rejection = lambda r: batch_is_full_after_rejection(
        adder, r
    )
    scheduler = SimpleNamespace(
        grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
        tree_cache=cache,
        processed_tokens_counter=0,
        enable_priority_preemption=False,
        is_hybrid_swa=False,
        waiting_queue=_WaitingQueue([] if chunked else [req]),
        chunked_req=req if chunked else None,
        min_free_slots_delayer=None,
        get_num_allocatable_reqs=lambda *_args, **_kwargs: 8,
        get_prefill_adder_class=lambda: (lambda *_args, **_kwargs: adder),
        _ack_waiting_health_checks=MagicMock(),
        _maybe_log_schedule_decision=MagicMock(),
        _drop_unadmitted_match=MagicMock(),
        policy=SimpleNamespace(
            _bounded_active=False,
            poll_storage_prefetches=MagicMock(),
            calc_priority=lambda queue, *_args, **_kwargs: list(queue),
            prefill_token_budget=lambda **_kwargs: None,
            shortest_prefill_chunk_limit=MagicMock(return_value=None),
            can_join_continuing_chunk=lambda _req: True,
        ),
        disagg_prefill_bootstrap_queue=None,
        disagg_prefill_transfer_queue=[],
        chunked_prefill_size=16,
        dynamic_chunk_sizer=None,
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=object())),
        page_size=4,
        token_to_kv_pool_allocator=SimpleNamespace(state_slots=None),
        new_token_ratio_tracker=SimpleNamespace(current=0.5),
        max_prefill_tokens=32,
        is_mixed_chunk=False,
        priority_scheduling_preemption_threshold=0,
        max_prefill_bs=8,
        max_running_requests=8,
        dllm_config=None,
        request_retirer=MagicMock(),
        prefill_launched_reqs=[],
        enable_lora=False,
        enable_hicache_storage=False,
        enable_lmcache=False,
        enable_unified_cache_external_linker=False,
        enable_flexkv=flexkv,
        disaggregation_mode=None,
        truncation_align_size=None,
    )
    run = _load_method(
        "scheduler.py",
        "Scheduler",
        "_get_new_batch_prefill_raw",
        {
            "get_schedule": lambda: SimpleNamespace(prefill_max_requests=None),
            "TEST_RETRACT": False,
            "AddReqResult": AddReqResult,
            "DisaggregationMode": SimpleNamespace(PREFILL="prefill"),
            "has_uncommitted_restore": has_uncommitted_restore,
            "shares_memory": lambda _allocator: False,
            "move": MagicMock(),
        },
    )
    return req, leased, adder, lambda: run(scheduler, None, running)


def test_idle_flexkv_retries_admission_after_no_token():
    _, leased, adder, run = _scheduler_case()
    leased.clear()
    adder.add_one_req.side_effect = [AddReqResult.NO_TOKEN, AddReqResult.OTHER]
    run()
    assert adder.running_batch.batch_is_full is False
    run()
    assert adder.add_one_req.call_count == 2


@pytest.mark.parametrize("chunked", [False, True])
def test_scheduler_defers_restore_rematch_then_resumes_after_commit(chunked):
    req, leased, adder, run = _scheduler_case(chunked=chunked)
    run()
    req.init_next_round_input.assert_not_called()
    adder.add_one_req.assert_not_called()
    adder.add_chunked_req.assert_not_called()
    leased.clear()
    run()
    req.init_next_round_input.assert_called_once()
    if chunked:
        adder.add_chunked_req.assert_called_once_with(req)
    else:
        adder.add_one_req.assert_called_once()


def test_restore_guard_is_inert_without_flexkv():
    req, _, adder, run = _scheduler_case(flexkv=False)
    run()
    req.init_next_round_input.assert_called_once()
    adder.add_one_req.assert_called_once()


def test_admission_cannot_reject_after_allocating_restore_slots():
    req, leased, adder, run = _scheduler_case()
    leased.clear()

    def load_then_reject(*_args, **_kwargs):
        leased.add(req.rid)
        return AddReqResult.OTHER

    adder.add_one_req.side_effect = load_then_reject
    with pytest.raises(RuntimeError, match="rejected after storage load-back"):
        run()
    assert req.rid in leased


def test_lease_guard_and_shared_restore_deferral_run_at_distinct_stages():
    defer_shared = MagicMock(return_value=True)
    req, leased, adder, run = _scheduler_case(defer_shared=defer_shared)
    # A producer with its own lease must not rematch or enter duplicate deferral.
    run()
    req.init_next_round_input.assert_not_called()
    defer_shared.assert_not_called()
    adder.add_one_req.assert_not_called()

    # A waiter with no lease rematches, then defers before allocation/admission.
    leased.clear()
    for _ in range(3):
        run()
    assert req.init_next_round_input.call_count == 3
    assert defer_shared.call_count == 3
    adder.add_one_req.assert_not_called()

    # Once publication/abort clears the shared-prefix marker, admission resumes.
    defer_shared.return_value = False
    run()
    adder.add_one_req.assert_called_once()


@pytest.mark.parametrize("cache_aware", [False, True])
def test_priority_matching_preserves_uncommitted_restore(cache_aware):
    req = SimpleNamespace(
        rid="restore",
        cache_request_handle=CacheRequestHandle("restore", 0),
        origin_input_ids=list(range(4)),
        output_ids=[],
        prefix_len=4,
        extra_key=None,
        cache_salt=None,
    )
    leased = {req.rid}
    matcher = MagicMock()
    cache = SimpleNamespace(
        has_uncommitted_restore=lambda r: r.rid in leased,
        supports_fast_match_prefix=lambda: True,
    )

    class CacheAwarePolicy(Enum):
        LPM = auto()
        SHORTEST_PREFILL_FIRST = auto()
        UNIBOOST = auto()

    class CacheAgnosticPolicy(Enum):
        FCFS = auto()

    namespace = {
        "match_kv_cache": matcher,
        "has_uncommitted_restore": has_uncommitted_restore,
        "CacheAwarePolicy": CacheAwarePolicy,
        "CacheAgnosticPolicy": CacheAgnosticPolicy,
    }
    if cache_aware:
        policy = SimpleNamespace(tree_cache=cache, waiting_queue_radix_tree=MagicMock())
        run = _load_method(
            "schedule_policy.py",
            "SchedulePolicy",
            "_compute_prefix_matches",
            {**namespace, "IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD": 0},
        )
        invoke = lambda: run(policy, [req], CacheAwarePolicy.LPM)
    else:
        policy = SimpleNamespace(
            tree_cache=cache,
            policy=CacheAgnosticPolicy.FCFS,
            _bounded_active=False,
            _bounded_lpm_enabled=False,
            _determine_active_policy=lambda _q: CacheAgnosticPolicy.FCFS,
            _touch_waiting_prefixes=MagicMock(),
            enable_priority_scheduling=False,
        )
        run = _load_method(
            "schedule_policy.py",
            "SchedulePolicy",
            "calc_priority",
            {
                **namespace,
                "WAITING_QUEUE_PREFIX_MATCH_MAX": 128,
                "get_disagg": lambda: SimpleNamespace(disaggregation_mode=None),
            },
        )
        invoke = lambda: run(policy, [req])
    invoke()
    matcher.assert_not_called()
    leased.clear()
    invoke()
    matcher.assert_called_once()
