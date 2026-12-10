from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import pickle
import time
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, List

import torch.cuda
import torch.distributed as dist
from torch import nn

from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    format_expert_location_layout,
    format_expert_location_layout_diff,
    get_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.runtime_context import get_context, get_exec, get_model, get_parallel

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


class EPLBManager:
    def __init__(
        self,
        *,
        model_config: ModelConfig,
        get_model: Callable[[], nn.Module],
        get_expert_location_updater: Callable[[], ExpertLocationUpdater],
        get_expert_backup_client: Callable[[], Any],
        get_weight_updater: Callable[[], Any],
        moe_load_balancer=None,
    ):
        super().__init__()
        # These collaborators are set on ModelRunner AFTER EPLBManager is
        # constructed (model load, expert_backup_client, weight_updater), so
        # they are read through getters at rebalance time, not captured here.
        self._moe_load_balancer = moe_load_balancer
        self._model_config = model_config
        self._get_model = get_model
        self._get_expert_location_updater = get_expert_location_updater
        self._get_expert_backup_client = get_expert_backup_client
        self._get_weight_updater = get_weight_updater
        self._rebalance_layers_per_chunk = (
            get_exec().moe.eplb_rebalance_layers_per_chunk
        )
        self._rebalance_num_iterations = get_exec().moe.eplb_rebalance_num_iterations
        self._current_rebalance_interval = self._rebalance_num_iterations
        self._max_rebalance_interval = max(self._rebalance_num_iterations * 4, 1000)
        self._consecutive_unchanged = 0
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        self._plan_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._plan_seq = 0
        # Preallocated CPU control tensors and 1-element views for lockstep Gloo
        # status & readiness collectives so recovery paths never dynamically allocate.
        # status layout: [code, meta_len, ctrl_flag] (ctrl_flag: 0=none, 1=reset, 2=disable).
        self._eplb_status_buf = torch.zeros((3,), dtype=torch.int64, device="cpu")
        self._eplb_status_v0 = self._eplb_status_buf[0:1]
        self._eplb_status_v1 = self._eplb_status_buf[1:2]
        self._eplb_status_v2 = self._eplb_status_buf[2:3]
        self._eplb_buf_ready_t = torch.ones((1,), dtype=torch.int32, device="cpu")
        self._eplb_commit_ready_t = torch.ones((1,), dtype=torch.int32, device="cpu")
        self._host_count_buf: torch.Tensor | None = None
        self._pending_plan_future: concurrent.futures.Future | None = None
        self._pending_gloo_work: Any = None
        self._in_gloo_transaction: bool = False
        self._deferred_reset_requested: bool = False
        self._deferred_disable_reason: str | None = None
        self._gloo_faulted: bool = False
        if self._moe_load_balancer is not None:
            ep_group = get_parallel().moe_ep_group
            is_init_planner = (
                ep_group is None
                or ep_group.world_size <= 1
                or ep_group.rank_in_group == 0
            )
            if is_init_planner:
                self._plan_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="eplb-plan"
                )
                self._plan_executor.submit(lambda: None).result()
                if torch.cuda.is_available():
                    try:
                        meta = get_global_expert_location_metadata()
                        buf_size = int(
                            get_exec().moe.expert_distribution_recorder_buffer_size
                        )
                        if meta is not None and buf_size > 0:
                            dim0 = max(buf_size, int(meta.ep_size))
                            self._host_count_buf = torch.empty(
                                (
                                    dim0,
                                    int(meta.num_layers),
                                    int(meta.num_logical_experts),
                                ),
                                dtype=torch.int32,
                                pin_memory=True,
                            )
                    except Exception:
                        logger.warning(
                            "[EPLBManager] failed to preallocate pinned host count buffer; will allocate lazily",
                            exc_info=True,
                        )

        # Otherwise, the circular buffer will contain stale data. If the case is needed, it can be implemented.
        assert (
            get_exec().moe.eplb_rebalance_num_iterations
            >= get_exec().moe.expert_distribution_recorder_buffer_size
        ), (
            "eplb_rebalance_num_iterations must be greater than expert_distribution_recorder_buffer_size"
        )

        if not get_global_expert_distribution_recorder().recording:
            get_global_expert_distribution_recorder().start_record()

        logger.info(
            f"[EPLBManager] system started, will rebalance per {self._rebalance_num_iterations} iterations."
        )

        self._main_generator = self._entrypoint()

    def on_forward_pass_end(self):
        next(self._main_generator)

    def reset_generator(self):
        if self._gloo_faulted:
            raise RuntimeError(
                "[EPLBManager] cannot reset generator after a Gloo collective failure"
            )
        if self._in_gloo_transaction or self._pending_gloo_work is not None:
            # Defer reset so the active Fixed-EP distributed rebalance
            # (including pre-status copy/planning yields and all Gloo
            # collectives) finishes or aborts in lockstep across all ranks
            # via the collective control plane without stranding peers.
            self._deferred_reset_requested = True
            return
        # Reset adaptive backoff state to base interval so existing ranks and
        # joining/restarted ranks stay lockstep on the next rebalance boundary.
        self._deferred_reset_requested = False
        self._consecutive_unchanged = 0
        self._current_rebalance_interval = self._rebalance_num_iterations
        self._main_generator = self._entrypoint()

    def disable_rebalance(self, reason: str):
        if self._in_gloo_transaction or self._pending_gloo_work is not None:
            # Propagate disable through the collective control plane (status /
            # buf_ready_t / ready_t) so all ranks disable in lockstep and never
            # strand peers on the current or next transaction.
            self._deferred_disable_reason = reason
            self._deferred_reset_requested = True
            return
        self._rebalance_disabled_reason = reason
        self._rebalance_disabled_logged = False
        if not self._gloo_faulted:
            self.reset_generator()

    def enable_rebalance(self):
        if self._gloo_faulted:
            raise RuntimeError(
                "[EPLBManager] cannot re-enable rebalance after a Gloo collective failure"
            )
        self._deferred_disable_reason = None
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        self.reset_generator()

    # can be more complex if needed
    def _entrypoint(self):
        while True:
            for _ in range(self._current_rebalance_interval):
                yield

            yield from self.rebalance()

    def _get_pinned_host_count_buf(
        self, shape: torch.Size, dtype: torch.dtype
    ) -> torch.Tensor:
        numel = 1
        for dim in shape:
            numel *= int(dim)
        buf = self._host_count_buf
        if buf is None or buf.dtype != dtype or buf.numel() < numel:
            buf = torch.empty(shape, dtype=dtype, pin_memory=True)
            self._host_count_buf = buf
            return buf
        return buf.reshape(-1)[:numel].view(shape)

    def _on_rebalance_result(self, *, changed: bool) -> None:
        if self._moe_load_balancer is None:
            return
        if changed:
            self._consecutive_unchanged = 0
            self._current_rebalance_interval = self._rebalance_num_iterations
        else:
            self._consecutive_unchanged += 1
            # Wait until adaptive placement has accumulated enough windows for
            # its slow and covariance paths (default recent_checks + 1 = 5)
            # before exponentially backing off steady-state check frequency.
            if self._consecutive_unchanged >= 6:
                self._current_rebalance_interval = min(
                    self._current_rebalance_interval * 2,
                    self._max_rebalance_interval,
                )

    def rebalance(self):
        if self.__dict__.get("_gloo_faulted") is True:
            raise RuntimeError(
                "[EPLBManager] rebalance disabled permanently after a Gloo collective failure"
            )
        try:
            yield from EPLBManager._rebalance_body(self)
        finally:
            if self.__dict__.get("_in_gloo_transaction") is True:
                self._in_gloo_transaction = False

    def _rebalance_body(self):
        if self._rebalance_disabled_reason is not None:
            if not self._rebalance_disabled_logged:
                logger.debug(
                    "[EPLBManager] rebalance disabled: %s",
                    self._rebalance_disabled_reason,
                )
                self._rebalance_disabled_logged = True
            return

        elastic_state = ElasticEPStateManager.instance()
        is_post_scale_rebalance = elastic_state is not None and elastic_state.has_scaled
        # A failed later scale leaves the previously committed world serving.
        if is_post_scale_rebalance and (
            elastic_state.pending_ep_size is not None
            or elastic_state.scale_phase not in ("serving_expanded", "failed")
        ):
            return

        logger.info("[EPLBManager] rebalance start")

        enable_timing = self._rebalance_layers_per_chunk is None
        # An EvenMoE planner plans from host counts one forward pass after the
        # dump, so a check that moves nothing never waits for the GPU.
        plan_on_host = (
            self._moe_load_balancer is not None and not is_post_scale_rebalance
        )

        if enable_timing and not plan_on_host:
            torch.get_device_module().synchronize()
            time_start = time.time()

        _t_dump0 = time.perf_counter()
        dump_record_output = get_global_expert_distribution_recorder().dump_record(
            output_mode="object"
        )
        _dump_record_ms = (time.perf_counter() - _t_dump0) * 1000.0
        logical_count = dump_record_output["logical_count"]
        average_utilization_rate_over_window = dump_record_output[
            "average_utilization_rate_over_window"
        ]

        # Check whether rebalancing is needed
        if not self._check_rebalance_needed(average_utilization_rate_over_window):
            return

        prev_seq = self.__dict__.get("_plan_seq", 0)
        plan_id = (prev_seq + 1) if isinstance(prev_seq, int) else 1
        self._plan_seq = plan_id
        _copy_submit_ms = 0.0
        _copy_sync_ms = 0.0
        _req_prep_ms = 0.0
        _future_wait_ms = 0.0
        _validate_prep_ms = 0.0
        _bcast_status_ms = 0.0
        _bcast_payload_ms = 0.0
        _commit_prep_ms = 0.0
        _commit_apply_ms = 0.0
        _total_sync_wait_ms = 0.0
        parallel = get_parallel()
        ep_group = getattr(parallel, "moe_ep_group", None)
        ep_rank_id = (
            int(ep_group.rank_in_group)
            if ep_group is not None
            else int(getattr(parallel, "tp_rank", 0))
        )
        logger.info(
            "[EPLBManager] rebalance plan start (plan_id=%d, rank=%d)",
            plan_id,
            ep_rank_id,
        )

        use_bg_planner = bool(
            plan_on_host
            and self._moe_load_balancer is not None
            and isinstance(self, EPLBManager)
        )
        use_ep_sync = False
        is_planner_rank = True
        plan_failed = False
        if use_bg_planner:
            multi_rank_ep = ep_group is not None and ep_group.world_size > 1
            if multi_rank_ep:
                if (
                    getattr(ep_group, "cpu_group", None) is None
                    or not dist.is_available()
                    or not dist.is_initialized()
                ):
                    raise RuntimeError(
                        "[EPLBManager] multi-rank EP host planning requires an initialized CPU Gloo ep_group"
                    )
                use_ep_sync = True
            is_planner_rank = (not use_ep_sync) or (ep_group.rank_in_group == 0)

        # Protect the entire Fixed-EP distributed transaction (including the
        # pre-status copy and planning yields) so no rank can prematurely
        # replace _main_generator and strand peers on the status collective.
        use_async_gloo = bool(use_ep_sync and elastic_state is None)
        if use_async_gloo:
            self._in_gloo_transaction = True

        pending_future = self.__dict__.get("_pending_plan_future")
        if is_planner_rank and pending_future is not None:
            if pending_future.done():
                self._pending_plan_future = None
            else:
                plan_failed = True
                logger.warning(
                    "[EPLBManager] prior background planning future still running; "
                    "aborting rebalance (plan_id=%d, rank=%d) to protect pinned buffer",
                    plan_id,
                    ep_rank_id,
                )

        if (
            plan_on_host
            and isinstance(logical_count, torch.Tensor)
            and logical_count.is_cuda
        ):
            if use_bg_planner:
                host_count = None
                copied = None
                if is_planner_rank and not plan_failed:
                    _t_csub0 = time.perf_counter()
                    try:
                        host_count = self._get_pinned_host_count_buf(
                            logical_count.shape, logical_count.dtype
                        )
                        host_count.copy_(logical_count, non_blocking=True)
                        copied = torch.cuda.Event()
                        copied.record()
                    except Exception:
                        plan_failed = True
                        logger.exception(
                            "[EPLBManager] rank-0 pinned host count copy submit failed; aborting rebalance"
                        )
                    _copy_submit_ms = (time.perf_counter() - _t_csub0) * 1000.0
                for _ in range(4):
                    yield
                if (
                    is_planner_rank
                    and not plan_failed
                    and copied is not None
                    and host_count is not None
                ):
                    _t_cs0 = time.perf_counter()
                    try:
                        copied.synchronize()
                        logical_count = host_count
                    except Exception:
                        plan_failed = True
                        logger.exception(
                            "[EPLBManager] rank-0 pinned host count copy sync failed; aborting rebalance"
                        )
                    _copy_sync_ms = (time.perf_counter() - _t_cs0) * 1000.0
            else:
                host_count = torch.empty(
                    logical_count.shape,
                    dtype=logical_count.dtype,
                    pin_memory=True,
                )
                host_count.copy_(logical_count, non_blocking=True)
                copied = torch.cuda.Event()
                copied.record()
                yield
                copied.synchronize()
                logical_count = host_count
        if enable_timing and plan_on_host:
            time_start = time.time()

        if use_bg_planner:
            from evenmoe.adapters.sglang import to_placement_request, to_sglang_maps

            plan_future = None
            if is_planner_rank and not plan_failed:
                # Build request on main thread and run CPU planning off the GPU
                # dispatch thread on rank 0 only (avoids 8x CPU contention on
                # shared-host EP groups while keeping all ranks in lockstep).
                # Protect request prep + submission so rank 0 never diverges
                # from peers waiting on the status broadcast below.
                _t_prep0 = time.perf_counter()
                try:
                    request = to_placement_request(
                        logical_count.unsqueeze(0)
                        if logical_count.ndim == 2
                        else logical_count,
                        context=get_context(),
                        num_nodes=None,
                        active_ranks=elastic_state.active_ranks
                        if elastic_state is not None
                        else None,
                    )
                    if self._plan_executor is None:
                        self._plan_executor = concurrent.futures.ThreadPoolExecutor(
                            max_workers=1, thread_name_prefix="eplb-plan"
                        )
                    plan_future = self._plan_executor.submit(
                        lambda req: to_sglang_maps(
                            self._moe_load_balancer.plan_placement(req)
                        ),
                        request,
                    )
                    # Track immediately upon submit so even an early reset_generator()
                    # before polling completes cannot overwrite self._host_count_buf
                    # or race self._moe_load_balancer while the worker is still active.
                    self._pending_plan_future = plan_future
                except Exception:
                    plan_failed = True
                    logger.exception(
                        "[EPLBManager] rank-0 placement request prep/submit failed; aborting rebalance"
                    )
                _req_prep_ms = (time.perf_counter() - _t_prep0) * 1000.0
            for _ in range(16):
                yield
            dev = (
                get_context().device.device
                if hasattr(get_context(), "device")
                else torch.device("cuda")
            )
            live = None
            maps = None
            p2l_cpu = None
            meta_buf_r0 = None
            meta_len_r0 = 0
            local_code = 2

            def _collect_and_validate_rank0() -> None:
                nonlocal live, maps, p2l_cpu, meta_buf_r0, meta_len_r0, local_code
                nonlocal plan_failed, _future_wait_ms, _validate_prep_ms
                live = get_global_expert_location_metadata()
                if not plan_failed and plan_future is not None:
                    if not plan_future.done():
                        # Polling budget exhausted: abort non-blockingly rather than
                        # blocking the GPU dispatch thread or Gloo peers. Keep a handle
                        # so subsequent rebalances never overwrite self._host_count_buf
                        # while the abandoned worker thread is still running.
                        self._pending_plan_future = plan_future
                        plan_failed = True
                        local_code = 2
                        logger.warning(
                            "[EPLBManager] background placement planning timed out after polling budget "
                            "(plan_id=%d, rank=%d); aborting rebalance non-blockingly",
                            plan_id,
                            ep_rank_id,
                        )
                    else:
                        if self._pending_plan_future is plan_future:
                            self._pending_plan_future = None
                        _t_fw0 = time.perf_counter()
                        try:
                            maps = plan_future.result(timeout=0)
                        except Exception:
                            plan_failed = True
                            logger.exception(
                                "[EPLBManager] background placement planning failed; aborting rebalance"
                            )
                        _future_wait_ms = (time.perf_counter() - _t_fw0) * 1000.0
                if not plan_failed:
                    _t_vp0 = time.perf_counter()
                    try:
                        if maps is None or live is None:
                            raise RuntimeError(
                                "Missing placement maps or live metadata"
                            )
                        local_unchanged = (
                            not maps.routing_metadata
                            and maps.physical_to_logical_map.device.type == "cpu"
                            and torch.equal(
                                maps.physical_to_logical_map.to(torch.int64),
                                live.physical_to_logical_map_cpu.to(torch.int64),
                            )
                        )
                        if local_unchanged:
                            local_code = 0
                        else:
                            p2l_cpu = maps.physical_to_logical_map.to(
                                device="cpu", dtype=torch.int64
                            ).contiguous()
                            if p2l_cpu.shape != live.physical_to_logical_map_cpu.shape:
                                raise RuntimeError(
                                    f"p2l shape mismatch: {tuple(p2l_cpu.shape)} vs {tuple(live.physical_to_logical_map_cpu.shape)}"
                                )
                            if maps.logical_to_all_physical_map is None:
                                raise RuntimeError(
                                    "Missing logical_to_all_physical_map"
                                )
                            if maps.routing_metadata:
                                # Pre-serialize AND tensorize routing_metadata BEFORE
                                # broadcasting success so rank 0 cannot fail afterward.
                                raw_bytes = pickle.dumps(
                                    maps.routing_metadata,
                                    protocol=pickle.HIGHEST_PROTOCOL,
                                )
                                meta_buf_r0 = torch.frombuffer(
                                    bytearray(raw_bytes), dtype=torch.uint8
                                ).clone()
                                meta_len_r0 = int(meta_buf_r0.numel())
                                local_code = 3
                            else:
                                meta_buf_r0 = None
                                meta_len_r0 = 0
                                local_code = 1
                    except Exception:
                        plan_failed = True
                        local_code = 2
                        p2l_cpu = None
                        meta_buf_r0 = None
                        meta_len_r0 = 0
                        logger.exception(
                            "[EPLBManager] rank-0 placement validation/payload prep failed; aborting rebalance"
                        )
                    _validate_prep_ms = (time.perf_counter() - _t_vp0) * 1000.0

            if use_ep_sync:
                # 0 = unchanged, 1 = changed (no routing metadata),
                # 2 = error, 3 = changed (with routing metadata),
                # 4 = still planning (all ranks yield in lockstep and re-poll)
                # Only overlap async Gloo CPU collectives across yields when
                # ElasticEP is inactive (elastic_state is None), so asynchronous
                # elastic control-plane disable_rebalance()/reset_generator()
                # calls can never intersect an in-flight collective or cancel
                # between terminal status submission and payload collectives.
                def _local_ctrl_flag() -> int:
                    if self.__dict__.get("_deferred_disable_reason") is not None:
                        return 2
                    if self.__dict__.get("_deferred_reset_requested") is True:
                        return 1
                    return 0

                def _apply_coordinated_ctrl(ctrl_flag: int) -> bool:
                    if ctrl_flag >= 2:
                        reason = (
                            self.__dict__.get("_deferred_disable_reason")
                            or "disabled by peer rank"
                        )
                        self._rebalance_disabled_reason = reason
                        self._rebalance_disabled_logged = False
                        self._deferred_disable_reason = None
                        self._deferred_reset_requested = False
                        self._consecutive_unchanged = 0
                        self._current_rebalance_interval = (
                            self._rebalance_num_iterations
                        )
                        return True
                    if ctrl_flag == 1:
                        self._deferred_reset_requested = False
                        self._consecutive_unchanged = 0
                        self._current_rebalance_interval = (
                            self._rebalance_num_iterations
                        )
                        return True
                    return False

                def _run_gloo_op(op_fn, *, yield_steps: int = 8):
                    elapsed_ms = 0.0
                    if use_async_gloo:
                        prev_work = self._pending_gloo_work
                        if prev_work is not None:
                            t0 = time.perf_counter()
                            try:
                                prev_work.wait()
                            except Exception:
                                self._gloo_faulted = True
                                self._rebalance_disabled_reason = (
                                    "Gloo collective failure"
                                )
                                raise
                            self._pending_gloo_work = None
                            elapsed_ms += (time.perf_counter() - t0) * 1000.0
                        t0 = time.perf_counter()
                        try:
                            work = op_fn(True)
                        except Exception:
                            self._gloo_faulted = True
                            self._rebalance_disabled_reason = "Gloo collective failure"
                            raise
                        self._pending_gloo_work = work
                        elapsed_ms += (time.perf_counter() - t0) * 1000.0
                        for _ in range(yield_steps):
                            yield
                        t0 = time.perf_counter()
                        try:
                            if work is not None:
                                work.wait()
                        except Exception:
                            self._gloo_faulted = True
                            self._rebalance_disabled_reason = "Gloo collective failure"
                            raise
                        if self._pending_gloo_work is work:
                            self._pending_gloo_work = None
                        elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    else:
                        t0 = time.perf_counter()
                        try:
                            op_fn(False)
                        except Exception:
                            self._gloo_faulted = True
                            self._rebalance_disabled_reason = "Gloo collective failure"
                            raise
                        elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    return elapsed_ms

                status = self._eplb_status_buf
                code = 2
                meta_len = 0
                max_poll_rounds = 32 if use_async_gloo else 64
                for _poll_round in range(max_poll_rounds):
                    local_ctrl = _local_ctrl_flag()
                    if is_planner_rank:
                        still_running = (
                            not plan_failed
                            and plan_future is not None
                            and not plan_future.done()
                            and _poll_round < (max_poll_rounds - 1)
                        )
                        if still_running:
                            self._eplb_status_v0.fill_(4)
                            self._eplb_status_v1.fill_(0)
                        else:
                            _collect_and_validate_rank0()
                            self._eplb_status_v0.fill_(local_code)
                            self._eplb_status_v1.fill_(meta_len_r0)
                        self._eplb_status_v2.fill_(local_ctrl)
                    else:
                        status.zero_()
                        self._eplb_status_v2.fill_(local_ctrl)
                    # Overlap the 24-byte Gloo CPU status+control all_reduce(MAX)
                    # with 8 unconditional forward passes in lockstep across all
                    # ranks (Fixed EP) so normal inter-DP async launch skew never
                    # blocks early ranks and any rank's deferred reset/disable is
                    # propagated atomically to all ranks.
                    _bcast_status_ms += yield from _run_gloo_op(
                        lambda async_op: (
                            dist.all_reduce(
                                status,
                                op=dist.ReduceOp.MAX,
                                group=ep_group.cpu_group,
                                async_op=True,
                            )
                            if async_op
                            else dist.all_reduce(
                                status,
                                op=dist.ReduceOp.MAX,
                                group=ep_group.cpu_group,
                            )
                        ),
                        yield_steps=8,
                    )
                    code = int(status[0].item())
                    meta_len = int(status[1].item())
                    ctrl_flag = int(status[2].item())
                    if _apply_coordinated_ctrl(ctrl_flag):
                        _total_sync_wait_ms = (
                            _dump_record_ms
                            + _copy_submit_ms
                            + _copy_sync_ms
                            + _req_prep_ms
                            + _future_wait_ms
                            + _validate_prep_ms
                            + _bcast_status_ms
                        )
                        logger.warning(
                            "[EPLBManager] rebalance aborted after coordinated control request "
                            "(plan_id=%d, rank=%d, ctrl_flag=%d, plan_wait_ms=%.4f, "
                            "dump_record_ms=%.4f, copy_submit_ms=%.4f, copy_sync_ms=%.4f, "
                            "req_prep_ms=%.4f, future_wait_ms=%.4f, validate_prep_ms=%.4f, "
                            "bcast_status_ms=%.4f)",
                            plan_id,
                            ep_rank_id,
                            ctrl_flag,
                            _total_sync_wait_ms,
                            _dump_record_ms,
                            _copy_submit_ms,
                            _copy_sync_ms,
                            _req_prep_ms,
                            _future_wait_ms,
                            _validate_prep_ms,
                            _bcast_status_ms,
                        )
                        return
                    if code == 4:
                        for _ in range(8):
                            yield
                        continue
                    break
                if live is None:
                    live = get_global_expert_location_metadata()
                _total_sync_wait_ms = (
                    _dump_record_ms
                    + _copy_submit_ms
                    + _copy_sync_ms
                    + _req_prep_ms
                    + _future_wait_ms
                    + _validate_prep_ms
                    + _bcast_status_ms
                )
                if code == 2:
                    # Do NOT increment unchanged-placement backoff on transient error.
                    logger.warning(
                        "[EPLBManager] rebalance aborted after rank-0 planning failure "
                        "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, "
                        "copy_submit_ms=%.4f, copy_sync_ms=%.4f, req_prep_ms=%.4f, "
                        "future_wait_ms=%.4f, validate_prep_ms=%.4f, bcast_status_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        _total_sync_wait_ms,
                        _dump_record_ms,
                        _copy_submit_ms,
                        _copy_sync_ms,
                        _req_prep_ms,
                        _future_wait_ms,
                        _validate_prep_ms,
                        _bcast_status_ms,
                    )
                    return
                if code == 0:
                    self._on_rebalance_result(changed=False)
                    logger.info(
                        "[EPLBManager] rebalance end: placement unchanged "
                        "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, "
                        "copy_submit_ms=%.4f, copy_sync_ms=%.4f, req_prep_ms=%.4f, "
                        "future_wait_ms=%.4f, validate_prep_ms=%.4f, bcast_status_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        _total_sync_wait_ms,
                        _dump_record_ms,
                        _copy_submit_ms,
                        _copy_sync_ms,
                        _req_prep_ms,
                        _future_wait_ms,
                        _validate_prep_ms,
                        _bcast_status_ms,
                    )
                    return
                # Allocate all receive buffers inside try/except and run a lockstep
                # buffer-readiness all_reduce BEFORE payload broadcasts so no rank can
                # throw after status announcement and strand peers.
                _bcast_payload_ms = 0.0
                _t_bp0 = time.perf_counter()
                buf_ready = 1
                meta_buf = None
                try:
                    if live is None:
                        raise RuntimeError("Missing live ExpertLocationMetadata")
                    if not is_planner_rank:
                        p2l_cpu = torch.empty_like(
                            live.physical_to_logical_map_cpu,
                            device="cpu",
                            dtype=torch.int64,
                        )
                    if p2l_cpu is None:
                        raise RuntimeError("Missing p2l_cpu buffer")
                    if code == 3 and meta_len > 0:
                        if is_planner_rank:
                            if meta_buf_r0 is None:
                                raise RuntimeError("Missing rank-0 meta_buf")
                            meta_buf = meta_buf_r0
                        else:
                            meta_buf = torch.empty(meta_len, dtype=torch.uint8)
                except Exception:
                    buf_ready = 0
                    logger.exception(
                        "[EPLBManager] rank-%d payload buffer allocation failed; aborting rebalance",
                        ep_rank_id,
                    )
                local_ctrl = _local_ctrl_flag()
                if local_ctrl >= 2:
                    buf_ready = -2
                elif local_ctrl == 1:
                    buf_ready = -1
                buf_ready_t = self._eplb_buf_ready_t
                buf_ready_t.fill_(buf_ready)
                _bcast_payload_ms += (time.perf_counter() - _t_bp0) * 1000.0
                _bcast_payload_ms += yield from _run_gloo_op(
                    lambda async_op: (
                        dist.all_reduce(
                            buf_ready_t,
                            op=dist.ReduceOp.MIN,
                            group=ep_group.cpu_group,
                            async_op=True,
                        )
                        if async_op
                        else dist.all_reduce(
                            buf_ready_t,
                            op=dist.ReduceOp.MIN,
                            group=ep_group.cpu_group,
                        )
                    ),
                    yield_steps=8,
                )
                buf_ready_val = int(buf_ready_t.item())
                if buf_ready_val < 0:
                    _apply_coordinated_ctrl(-buf_ready_val)
                    logger.warning(
                        "[EPLBManager] rebalance aborted after coordinated control request "
                        "(plan_id=%d, rank=%d, ctrl_flag=%d, plan_wait_ms=%.4f, "
                        "dump_record_ms=%.4f, copy_submit_ms=%.4f, copy_sync_ms=%.4f, "
                        "req_prep_ms=%.4f, future_wait_ms=%.4f, validate_prep_ms=%.4f, "
                        "bcast_status_ms=%.4f, bcast_payload_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        -buf_ready_val,
                        _total_sync_wait_ms,
                        _dump_record_ms,
                        _copy_submit_ms,
                        _copy_sync_ms,
                        _req_prep_ms,
                        _future_wait_ms,
                        _validate_prep_ms,
                        _bcast_status_ms,
                        _bcast_payload_ms,
                    )
                    return
                if buf_ready_val != 1:
                    logger.warning(
                        "[EPLBManager] rebalance aborted after payload-buffer allocation failure "
                        "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, "
                        "copy_submit_ms=%.4f, copy_sync_ms=%.4f, req_prep_ms=%.4f, "
                        "future_wait_ms=%.4f, validate_prep_ms=%.4f, bcast_status_ms=%.4f, "
                        "bcast_payload_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        _total_sync_wait_ms,
                        _dump_record_ms,
                        _copy_submit_ms,
                        _copy_sync_ms,
                        _req_prep_ms,
                        _future_wait_ms,
                        _validate_prep_ms,
                        _bcast_status_ms,
                        _bcast_payload_ms,
                    )
                    return
                assert p2l_cpu is not None
                _bcast_payload_ms += yield from _run_gloo_op(
                    lambda async_op: (
                        dist.broadcast(
                            p2l_cpu,
                            src=ep_group.ranks[0],
                            group=ep_group.cpu_group,
                            async_op=True,
                        )
                        if async_op
                        else dist.broadcast(
                            p2l_cpu,
                            src=ep_group.ranks[0],
                            group=ep_group.cpu_group,
                        )
                    ),
                    yield_steps=8,
                )
                if code == 3 and meta_len > 0:
                    assert meta_buf is not None
                    _bcast_payload_ms += yield from _run_gloo_op(
                        lambda async_op: (
                            dist.broadcast(
                                meta_buf,
                                src=ep_group.ranks[0],
                                group=ep_group.cpu_group,
                                async_op=True,
                            )
                            if async_op
                            else dist.broadcast(
                                meta_buf,
                                src=ep_group.ranks[0],
                                group=ep_group.cpu_group,
                            )
                        ),
                        yield_steps=8,
                    )

                # Prepare per-rank GPU metadata inside try/except and run a lockstep
                # commit-readiness all_reduce before entering weight-transfer collectives.
                _t_cp0 = time.perf_counter()
                local_ready = 1
                expert_location_metadata = None
                try:
                    routing_metadata = (
                        pickle.loads(bytes(meta_buf.tolist()))
                        if meta_buf is not None
                        else {}
                    )
                    if is_planner_rank and maps is not None:
                        l2p_dev = maps.logical_to_all_physical_map.to(dev)
                    else:
                        from evenmoe.policies.l1.adaptive import (
                            maps_from_physical_to_logical,
                        )

                        l2p_cpu, _ = maps_from_physical_to_logical(
                            p2l_cpu, live.num_logical_experts
                        )
                        l2p_dev = l2p_cpu.to(dev)
                    common = ExpertLocationMetadata._init_common(self._model_config)
                    expert_location_metadata = ExpertLocationMetadata._init_raw(
                        ep_size=common["ep_size"],
                        physical_to_logical_map=p2l_cpu.to(dev),
                        logical_to_all_physical_map=l2p_dev,
                        mlb_routing_metadata=routing_metadata,
                    )
                except Exception:
                    local_ready = 0
                    expert_location_metadata = None
                    logger.exception(
                        "[EPLBManager] rank-%d commit metadata preparation failed; aborting rebalance",
                        ep_rank_id,
                    )
                local_ctrl = _local_ctrl_flag()
                if local_ctrl >= 2:
                    local_ready = -2
                elif local_ctrl == 1:
                    local_ready = -1
                ready_t = self._eplb_commit_ready_t
                ready_t.fill_(local_ready)
                _commit_prep_ms = (time.perf_counter() - _t_cp0) * 1000.0
                _commit_prep_ms += yield from _run_gloo_op(
                    lambda async_op: (
                        dist.all_reduce(
                            ready_t,
                            op=dist.ReduceOp.MIN,
                            group=ep_group.cpu_group,
                            async_op=True,
                        )
                        if async_op
                        else dist.all_reduce(
                            ready_t,
                            op=dist.ReduceOp.MIN,
                            group=ep_group.cpu_group,
                        )
                    ),
                    yield_steps=8,
                )
                ready_val = int(ready_t.item())
                if ready_val < 0:
                    _apply_coordinated_ctrl(-ready_val)
                    logger.warning(
                        "[EPLBManager] rebalance aborted after coordinated control request "
                        "(plan_id=%d, rank=%d, ctrl_flag=%d, plan_wait_ms=%.4f, "
                        "dump_record_ms=%.4f, copy_submit_ms=%.4f, copy_sync_ms=%.4f, "
                        "req_prep_ms=%.4f, future_wait_ms=%.4f, validate_prep_ms=%.4f, "
                        "bcast_status_ms=%.4f, bcast_payload_ms=%.4f, commit_prep_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        -ready_val,
                        _total_sync_wait_ms,
                        _dump_record_ms,
                        _copy_submit_ms,
                        _copy_sync_ms,
                        _req_prep_ms,
                        _future_wait_ms,
                        _validate_prep_ms,
                        _bcast_status_ms,
                        _bcast_payload_ms,
                        _commit_prep_ms,
                    )
                    return
                if ready_val != 1 or expert_location_metadata is None:
                    logger.warning(
                        "[EPLBManager] rebalance aborted after commit-prep failure "
                        "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, "
                        "copy_submit_ms=%.4f, copy_sync_ms=%.4f, req_prep_ms=%.4f, "
                        "future_wait_ms=%.4f, validate_prep_ms=%.4f, bcast_status_ms=%.4f, "
                        "bcast_payload_ms=%.4f, commit_prep_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        _total_sync_wait_ms,
                        _dump_record_ms,
                        _copy_submit_ms,
                        _copy_sync_ms,
                        _req_prep_ms,
                        _future_wait_ms,
                        _validate_prep_ms,
                        _bcast_status_ms,
                        _bcast_payload_ms,
                        _commit_prep_ms,
                    )
                    return
                logger.info(
                    "[EPLBManager] rank-0 plan broadcasted for commit "
                    "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, copy_submit_ms=%.4f, "
                    "copy_sync_ms=%.4f, req_prep_ms=%.4f, future_wait_ms=%.4f, validate_prep_ms=%.4f, "
                    "bcast_status_ms=%.4f, bcast_payload_ms=%.4f, commit_prep_ms=%.4f)",
                    plan_id,
                    ep_rank_id,
                    _total_sync_wait_ms,
                    _dump_record_ms,
                    _copy_submit_ms,
                    _copy_sync_ms,
                    _req_prep_ms,
                    _future_wait_ms,
                    _validate_prep_ms,
                    _bcast_status_ms,
                    _bcast_payload_ms,
                    _commit_prep_ms,
                )
            else:
                for _poll_round in range(63):
                    if plan_failed or plan_future is None or plan_future.done():
                        break
                    for _ in range(8):
                        yield
                _collect_and_validate_rank0()
                _total_sync_wait_ms = (
                    _dump_record_ms
                    + _copy_submit_ms
                    + _copy_sync_ms
                    + _req_prep_ms
                    + _future_wait_ms
                    + _validate_prep_ms
                )
                if plan_failed or maps is None:
                    logger.warning(
                        "[EPLBManager] rebalance aborted after single-rank planning failure "
                        "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, future_wait_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        _total_sync_wait_ms,
                        _future_wait_ms,
                    )
                    return
                if local_code == 0:
                    self._on_rebalance_result(changed=False)
                    logger.info(
                        "[EPLBManager] rebalance end: placement unchanged "
                        "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, "
                        "copy_submit_ms=%.4f, copy_sync_ms=%.4f, req_prep_ms=%.4f, "
                        "future_wait_ms=%.4f, validate_prep_ms=%.4f)",
                        plan_id,
                        ep_rank_id,
                        _total_sync_wait_ms,
                        _dump_record_ms,
                        _copy_submit_ms,
                        _copy_sync_ms,
                        _req_prep_ms,
                        _future_wait_ms,
                        _validate_prep_ms,
                    )
                    return
                _t_cp0 = time.perf_counter()
                common = ExpertLocationMetadata._init_common(self._model_config)
                expert_location_metadata = ExpertLocationMetadata._init_raw(
                    ep_size=common["ep_size"],
                    physical_to_logical_map=maps.physical_to_logical_map.to(dev),
                    logical_to_all_physical_map=maps.logical_to_all_physical_map.to(
                        dev
                    ),
                    mlb_routing_metadata=maps.routing_metadata,
                )
                _commit_prep_ms = (time.perf_counter() - _t_cp0) * 1000.0
        else:
            if self._moe_load_balancer is not None:
                if (
                    is_post_scale_rebalance
                    and dist.is_available()
                    and dist.is_initialized()
                    and dist.get_world_size() > 1
                ):
                    live_meta = get_global_expert_location_metadata()
                    abort_dev = (
                        live_meta.physical_to_logical_map.device
                        if live_meta is not None
                        else torch.device("cpu")
                    )
                    abort_flag = torch.tensor(
                        [1 if plan_failed else 0],
                        dtype=torch.int32,
                        device=abort_dev,
                    )
                    dist.all_reduce(abort_flag, op=dist.ReduceOp.MAX)
                    if int(abort_flag.item()) != 0:
                        return
                elif plan_failed:
                    return
            expert_location_metadata = self._compute_expert_location_metadata(
                logical_count,
                broadcast_over_world=is_post_scale_rebalance,
                counts_on_host=plan_on_host,
            )
        if expert_location_metadata is get_global_expert_location_metadata():
            # The planner kept every layer (see init_by_eplb).
            self._on_rebalance_result(changed=False)
            logger.info(
                "[EPLBManager] rebalance end: placement unchanged "
                "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, "
                "copy_submit_ms=%.4f, copy_sync_ms=%.4f, req_prep_ms=%.4f, "
                "future_wait_ms=%.4f, validate_prep_ms=%.4f, bcast_status_ms=%.4f)",
                plan_id,
                ep_rank_id,
                _total_sync_wait_ms,
                _dump_record_ms,
                _copy_submit_ms,
                _copy_sync_ms,
                _req_prep_ms,
                _future_wait_ms,
                _validate_prep_ms,
                _bcast_status_ms,
            )
            return

        on_placement_committed = None
        if self._moe_load_balancer is not None:
            from evenmoe.adapters.sglang import commit_placement

            on_placement_committed = partial(
                commit_placement, self._moe_load_balancer, get_context()
            )

        # Move and re-commit only the layers whose placement changed.
        live_metadata = get_global_expert_location_metadata()
        changed_layer_ids = {
            layer_id
            for layer_id in self._get_model().routed_experts_weights_of_layer.keys()
            if not torch.equal(
                live_metadata.physical_to_logical_map_cpu[layer_id],
                expert_location_metadata.physical_to_logical_map_cpu[layer_id],
            )
        }
        if not changed_layer_ids:
            self._on_rebalance_result(changed=False)
            logger.info(
                "[EPLBManager] rebalance end: placement unchanged "
                "(plan_id=%d, rank=%d, plan_wait_ms=%.4f, dump_record_ms=%.4f, "
                "copy_submit_ms=%.4f, copy_sync_ms=%.4f, req_prep_ms=%.4f, "
                "future_wait_ms=%.4f, validate_prep_ms=%.4f, bcast_status_ms=%.4f, "
                "bcast_payload_ms=%.4f, commit_prep_ms=%.4f)",
                plan_id,
                ep_rank_id,
                _total_sync_wait_ms,
                _dump_record_ms,
                _copy_submit_ms,
                _copy_sync_ms,
                _req_prep_ms,
                _future_wait_ms,
                _validate_prep_ms,
                _bcast_status_ms,
                _bcast_payload_ms,
                _commit_prep_ms,
            )
            return
        self._on_rebalance_result(changed=True)
        old_p2l_cpu = live_metadata.physical_to_logical_map_cpu.to(
            device="cpu", dtype=torch.int64
        ).clone()
        update_layer_ids_chunks = [
            chunk
            for chunk in (
                [layer_id for layer_id in chunk if layer_id in changed_layer_ids]
                for chunk in self._compute_update_layer_ids_chunks()
            )
            if chunk
        ]
        all_update_layer_ids = [
            layer_id for chunk in update_layer_ids_chunks for layer_id in chunk
        ]
        self._log_rebalance_layout_before_update(
            expert_location_metadata,
            update_layer_ids=all_update_layer_ids,
        )
        for chunk_layer_ids in update_layer_ids_chunks:
            if len(update_layer_ids_chunks) > 1:
                yield
            _t_ca0 = time.perf_counter()
            update_expert_location_with_recovery(
                on_placement_committed=on_placement_committed,
                expert_location_updater=self._get_expert_location_updater(),
                model=self._get_model(),
                new_expert_location_metadata=expert_location_metadata,
                update_layer_ids=chunk_layer_ids,
                tp_rank=(
                    self._elastic_global_rank()
                    if is_post_scale_rebalance
                    else get_parallel().tp_rank
                ),
                use_flat_topology=is_post_scale_rebalance,
                expert_backup_client=self._get_expert_backup_client(),
                update_weights_from_disk_callable=self._get_weight_updater().update_weights_from_disk,
            )
            if is_post_scale_rebalance:
                # P2P waits only synchronize participating peers. Ranks without
                # moves must also install this chunk before NIXL resumes.
                dist.barrier()
            torch.get_device_module().synchronize()
            _commit_apply_ms += (time.perf_counter() - _t_ca0) * 1000.0

        # Discard physical-slot counts collected under the previous placement
        # during the yielded planning/chunk steps so the next dump never decodes
        # old physical IDs through the new physical_to_logical_map. Synchronize
        # GPU work submitted by reset_records() inside commit_apply_ms.
        _t_rst0 = time.perf_counter()
        get_global_expert_distribution_recorder().reset_records()
        torch.get_device_module().synchronize()
        _commit_apply_ms += (time.perf_counter() - _t_rst0) * 1000.0

        committed_meta = get_global_expert_location_metadata()
        new_p2l_cpu = (
            committed_meta.physical_to_logical_map_cpu.to(
                device="cpu", dtype=torch.int64
            ).contiguous()
            if committed_meta is not None
            else old_p2l_cpu
        )
        committed_moved_slots = int((old_p2l_cpu != new_p2l_cpu).sum().item())
        p2l_sha256 = hashlib.sha256(new_p2l_cpu.numpy().tobytes()).hexdigest()
        logger.info(
            "EPLB_COMMIT_JSON %s",
            json.dumps(
                {
                    "rank": ep_rank_id,
                    "plan_id": plan_id,
                    "changed_layers": sorted(int(x) for x in all_update_layer_ids),
                    "moved_slots": committed_moved_slots,
                    "p2l_sha256": p2l_sha256,
                    "plan_wait_ms": round(_total_sync_wait_ms, 4),
                    "dump_record_ms": round(_dump_record_ms, 4),
                    "copy_submit_ms": round(_copy_submit_ms, 4),
                    "copy_sync_ms": round(_copy_sync_ms, 4),
                    "req_prep_ms": round(_req_prep_ms, 4),
                    "future_wait_ms": round(_future_wait_ms, 4),
                    "validate_prep_ms": round(_validate_prep_ms, 4),
                    "bcast_status_ms": round(_bcast_status_ms, 4),
                    "bcast_payload_ms": round(_bcast_payload_ms, 4),
                    "commit_prep_ms": round(_commit_prep_ms, 4),
                    "commit_apply_ms": round(_commit_apply_ms, 4),
                },
                sort_keys=True,
            ),
        )

        self._log_rebalance_layout_after_update(update_layer_ids=all_update_layer_ids)

        msg = f"[EPLBManager] rebalance end"
        if enable_timing:
            torch.get_device_module().synchronize()
            time_end = time.time()
            msg += f" time={time_end - time_start:.3f}s"
        logger.info(msg)
        if (
            self.__dict__.get("_deferred_disable_reason") is None
            and self.__dict__.get("_deferred_reset_requested") is True
        ):
            # A committed placement already resets backoff to base interval in
            # lockstep on all ranks, satisfying any reset requested during
            # ready_t or chunked weight updates. Pending disable stays queued
            # for the next status collective so all ranks disable in lockstep.
            self._deferred_reset_requested = False

    def _compute_expert_location_metadata(
        self, logical_count, *, broadcast_over_world: bool, counts_on_host: bool = False
    ) -> ExpertLocationMetadata:
        if not broadcast_over_world:
            return ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
                moe_load_balancer=self._moe_load_balancer,
                counts_on_host=counts_on_host,
            )

        current_metadata = get_global_expert_location_metadata()
        assert current_metadata is not None
        # One owner prevents process-local launch topology from influencing
        # the mapping chosen for the expanded world.
        if dist.get_rank() == 0:
            computed_metadata = ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
                moe_load_balancer=self._moe_load_balancer,
                # Arbitrary append topologies may not preserve node divisibility.
                use_flat_topology=True,
            )
            physical_to_logical_map = (
                computed_metadata.physical_to_logical_map.contiguous()
            )
        else:
            physical_to_logical_map = torch.empty_like(
                current_metadata.physical_to_logical_map
            )

        dist.broadcast(physical_to_logical_map, src=0)
        return ExpertLocationMetadata.init_by_mapping(
            self._model_config,
            physical_to_logical_map,
            moe_ep_rank=self._elastic_global_rank(),
        )

    def _elastic_global_rank(self) -> int:
        return get_parallel().tp_rank + get_parallel().ep_join_rank_offset

    def _check_rebalance_needed(self, average_utilization_rate_over_window):
        if average_utilization_rate_over_window is None:
            return True

        if (
            average_utilization_rate_over_window
            > get_exec().moe.eplb_min_rebalancing_utilization_threshold
        ):
            logger.info(
                f"[EPLBManager] Skipped ep rebalancing: current GPU utilization {average_utilization_rate_over_window:.2f} > minimum rebalance threshold {get_exec().moe.eplb_min_rebalancing_utilization_threshold:.2f}"
            )
            return False

        return True

    def _compute_update_layer_ids_chunks(self) -> List[List[int]]:
        all_layer_ids = sorted(
            list(self._get_model().routed_experts_weights_of_layer.keys())
        )
        chunk_size = self._rebalance_layers_per_chunk or 1000000
        return list(_chunk_list(all_layer_ids, chunk_size=chunk_size))

    def _should_log_expert_location_metadata(self) -> bool:
        return (
            get_parallel().tp_rank == 0
            and envs.SGLANG_LOG_EXPERT_LOCATION_METADATA.get()
        )

    def _log_rebalance_layout_before_update(
        self,
        new_expert_location_metadata: ExpertLocationMetadata,
        update_layer_ids: List[int],
    ):
        if not self._should_log_expert_location_metadata():
            return

        old_expert_location_metadata = get_global_expert_location_metadata()
        logger.info(
            "[EPLBManager] rebalance layout before:\n%s",
            format_expert_location_layout(
                old_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout target:\n%s",
            format_expert_location_layout(
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout diff:\n%s",
            format_expert_location_layout_diff(
                old_expert_location_metadata,
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )

    def _log_rebalance_layout_after_update(self, update_layer_ids: List[int]):
        if not self._should_log_expert_location_metadata():
            return

        logger.info(
            "[EPLBManager] rebalance layout after:\n%s",
            format_expert_location_layout(
                get_global_expert_location_metadata(),
                layer_ids=update_layer_ids,
            ),
        )


def update_expert_location_with_recovery(
    *,
    expert_location_updater: ExpertLocationUpdater,
    model: nn.Module,
    new_expert_location_metadata: ExpertLocationMetadata,
    update_layer_ids: List[int],
    tp_rank: int,
    use_flat_topology: bool = False,
    expert_backup_client,
    update_weights_from_disk_callable,
    on_placement_committed=None,
):
    p2p_missing_logical_experts = expert_location_updater.update(
        model.routed_experts_weights_of_layer,
        new_expert_location_metadata,
        update_layer_ids=update_layer_ids,
        nnodes=get_parallel().nnodes,
        rank=tp_rank,
        use_flat_topology=use_flat_topology,
    )

    if len(p2p_missing_logical_experts) > 0:
        # Load the missing expert weights from disk
        if callable(getattr(model, "generate_weight_name_filter", None)):
            # Filter and load only missing expert weights
            weight_name_filter = model.generate_weight_name_filter(
                p2p_missing_logical_experts
            )
        else:
            # Do a full reload from disk/DRAM
            logger.info(
                "[Elastic EP] Model does not implement generate_weight_name_filter. "
                "Performing full weight reload."
            )
            weight_name_filter = None

        if expert_backup_client is not None and expert_backup_client.use_backup:
            # Load the missing weights from the DRAM backup
            expert_backup_client.update_weights(weight_name_filter)
        else:
            # Load the missing weights from disk
            update_weights_from_disk_callable(
                get_model().model_path,
                get_model().load_format,
                weight_name_filter=weight_name_filter,
            )

    if on_placement_committed is not None:
        on_placement_committed(update_layer_ids)


def _chunk_list(items: List, chunk_size):
    for start_index in range(0, len(items), chunk_size):
        yield items[start_index : start_index + chunk_size]
