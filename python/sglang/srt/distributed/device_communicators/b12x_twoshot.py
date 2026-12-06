"""Persistent SM120 PCIe FP8 two-shot all_gather / reduce_scatter communicator."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.distributed as dist


def _run_twoshot(
    ts,
    method: str,
    payload: torch.Tensor,
    scale: torch.Tensor,
    *,
    out: torch.Tensor,
    plan,
    threads: int,
    block_limit: int,
    capturing: bool,
) -> None:
    fn = getattr(ts, method)
    if capturing:
        with ts.capture(plan=plan):
            fn(
                payload,
                scale,
                out=out,
                plan=plan,
                threads=threads,
                block_limit=block_limit,
            )
    else:
        fn(
            payload,
            scale,
            out=out,
            plan=plan,
            threads=threads,
            block_limit=block_limit,
        )


class B12XTwoShotHandle:
    """Persistent 8-GPU SM120 PCIe FP8 two-shot all_gather / reduce_scatter handle.

    Supports both flat 8-GPU two-shot collectives and a 2-island (2x4) hierarchy
    that reduces cross-NUMA PCIe traffic by 4x once per-rank rows reach
    ``two_island_min_rows``. When ``paired_layout`` is active across a
    row-independent MoE block, all_gather keeps the 2-island paired row order
    and reduce_scatter inverts it directly without intermediate transposes.
    """

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        world_size: int,
        row_elems: int,
        max_rows_per_rank: int,
        *,
        threads: int = 512,
        blocks: int = 64,
        two_island_min_rows: int = 0,
        paired_enabled: bool = False,
    ) -> None:
        import b12x
        from b12x.preparation import PreparedCall, prepare_default
        from sgl_kernel import sgl_per_token_quant_fp8

        self.world_size = world_size
        self.row_elems = row_elems
        self.max_rows_per_rank = max_rows_per_rank
        self.threads = threads
        self.blocks = blocks
        self.two_island_min_rows = two_island_min_rows
        self.paired_enabled = paired_enabled
        self._paired_active = False
        self.quant_fp8 = sgl_per_token_quant_fp8
        self.ts = None
        self.ts4 = None
        self.ts2 = None
        self._subgroups: list = []

        pcie = b12x.comm.pcie
        sample_rows = min(48, max_rows_per_rank)

        self.ts = pcie.TwoShotReduceScatter.from_exchange_group(
            exchange_group=cpu_group,
            device=device,
            max_rows=max_rows_per_rank * world_size,
            row_elems=row_elems,
        )
        local_err: BaseException | None = None
        try:
            self.q_buf = torch.empty(
                (max_rows_per_rank * world_size, row_elems),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            self.s_buf = torch.empty(
                (max_rows_per_rank * world_size,),
                dtype=torch.float32,
                device=device,
            )
            dummy_out_ag = torch.empty(
                (sample_rows * world_size, row_elems),
                dtype=torch.bfloat16,
                device=device,
            )
            dummy_out_rs = torch.empty(
                (sample_rows, row_elems), dtype=torch.bfloat16, device=device
            )

            self.p_ag = self._plan_and_prepare(
                pcie,
                self.ts,
                "TwoShotReduceScatter.all_gather_fp8",
                "sgl_b12x_ts_ag",
                self.q_buf[:sample_rows],
                self.s_buf[:sample_rows],
                dummy_out_ag,
                prepare_default,
                PreparedCall,
            )
            self.p_rs = self._plan_and_prepare(
                pcie,
                self.ts,
                "TwoShotReduceScatter.reduce_scatter_fp8",
                "sgl_b12x_ts_rs",
                self.q_buf[: sample_rows * world_size],
                self.s_buf[: sample_rows * world_size],
                dummy_out_rs,
                prepare_default,
                PreparedCall,
            )
            del dummy_out_ag, dummy_out_rs
        except Exception as exc:
            local_err = exc
        self._raise_if_any_rank_failed(cpu_group, local_err)

        if world_size == 8 and two_island_min_rows > 0:
            ranks = dist.get_process_group_ranks(cpu_group)
            my_local = dist.get_rank(cpu_group)
            # Use local synchronization so subgroup creation within this TP
            # group never depends on global new_group ordering across other
            # groups (e.g., PP stages).
            isl_ranks = ranks[:4] if my_local < 4 else ranks[4:]
            isl_cpu = dist.new_group(
                isl_ranks, backend="gloo", use_local_synchronization=True
            )
            self._subgroups.append(isl_cpu)
            pair_idx = my_local % 4
            pair_cpu = dist.new_group(
                [ranks[pair_idx], ranks[pair_idx + 4]],
                backend="gloo",
                use_local_synchronization=True,
            )
            self._subgroups.append(pair_cpu)

            self.ts4 = pcie.TwoShotReduceScatter.from_exchange_group(
                exchange_group=isl_cpu,
                device=device,
                max_rows=max_rows_per_rank * 8,
                row_elems=row_elems,
            )
            self.ts2 = pcie.TwoShotReduceScatter.from_exchange_group(
                exchange_group=pair_cpu,
                device=device,
                max_rows=max_rows_per_rank * 4,
                row_elems=row_elems,
            )
            local_err = None
            try:
                self.out_ag_tmp = torch.empty(
                    (max_rows_per_rank * 8, row_elems),
                    dtype=torch.bfloat16,
                    device=device,
                )
                self.mid_ag = torch.empty(
                    (max_rows_per_rank * 2, row_elems),
                    dtype=torch.bfloat16,
                    device=device,
                )
                self.mid_rs = torch.empty(
                    (max_rows_per_rank * 2, row_elems),
                    dtype=torch.bfloat16,
                    device=device,
                )
                self.q_pair = torch.empty(
                    (max_rows_per_rank * 2, row_elems),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                self.s_pair = torch.empty(
                    (max_rows_per_rank * 2,), dtype=torch.float32, device=device
                )
                self.p_ag4 = self._plan_and_prepare(
                    pcie,
                    self.ts4,
                    "TwoShotReduceScatter.all_gather_fp8",
                    "sgl_b12x_ts4_ag",
                    self.q_buf[:sample_rows],
                    self.s_buf[:sample_rows],
                    self.out_ag_tmp[: sample_rows * 4],
                    prepare_default,
                    PreparedCall,
                )
                self.p_rs4 = self._plan_and_prepare(
                    pcie,
                    self.ts4,
                    "TwoShotReduceScatter.reduce_scatter_fp8",
                    "sgl_b12x_ts4_rs",
                    self.q_buf[: sample_rows * 4],
                    self.s_buf[: sample_rows * 4],
                    self.mid_rs[:sample_rows],
                    prepare_default,
                    PreparedCall,
                )
                self.p_ag2 = self._plan_and_prepare(
                    pcie,
                    self.ts2,
                    "TwoShotReduceScatter.all_gather_fp8",
                    "sgl_b12x_ts2_ag",
                    self.q_buf[:sample_rows],
                    self.s_buf[:sample_rows],
                    self.mid_ag[: sample_rows * 2],
                    prepare_default,
                    PreparedCall,
                )
                self.p_rs2 = self._plan_and_prepare(
                    pcie,
                    self.ts2,
                    "TwoShotReduceScatter.reduce_scatter_fp8",
                    "sgl_b12x_ts2_rs",
                    self.q_pair[: sample_rows * 2],
                    self.s_pair[: sample_rows * 2],
                    self.mid_rs[:sample_rows],
                    prepare_default,
                    PreparedCall,
                )
            except Exception as exc:
                local_err = exc
            self._raise_if_any_rank_failed(cpu_group, local_err)

    def _raise_if_any_rank_failed(
        self, cpu_group, local_err: BaseException | None
    ) -> None:
        """Synchronize local init failures across all peers before collective teardown."""
        peer_errors: list[str | None] = [None] * self.world_size
        local_msg = (
            f"{type(local_err).__name__}: {local_err}"
            if local_err is not None
            else None
        )
        dist.all_gather_object(peer_errors, local_msg, group=cpu_group)
        if any(err is not None for err in peer_errors):
            self.close()
            if local_err is not None:
                raise local_err
            failed = ", ".join(
                f"rank {r}: {msg}"
                for r, msg in enumerate(peer_errors)
                if msg is not None
            )
            raise RuntimeError(f"B12XTwoShotHandle init failed on peer(s): {failed}")

    def close(self) -> None:
        """Release b12x PCIe IPC runtimes and owned subgroup communicators."""
        for attr in ("ts2", "ts4", "ts"):
            rt = getattr(self, attr, None)
            if rt is not None:
                setattr(self, attr, None)
                close_fn = getattr(rt, "close", None)
                if callable(close_fn):
                    close_fn()
        for pg in reversed(self._subgroups):
            if pg is not None:
                dist.destroy_process_group(pg)
        self._subgroups.clear()

    def _plan_and_prepare(
        self,
        pcie,
        runtime,
        surface: str,
        name: str,
        payload: torch.Tensor,
        scale: torch.Tensor,
        out: torch.Tensor,
        prepare_default,
        prepared_call_cls,
    ):
        plan = pcie.plan(
            pcie.query_from_runtime(
                runtime,
                surface=surface,
                call={
                    "payload": payload,
                    "scale": scale,
                    "out": out,
                    "threads": self.threads,
                    "block_limit": self.blocks,
                },
            ),
            runtime=runtime,
        )
        prepare_default(
            plan.request(
                name=name,
                prepare_call=lambda _: prepared_call_cls(run=lambda: None),
            )
        )
        return plan

    def supports_paired_for_local_rows(self, local_tensor: torch.Tensor) -> bool:
        """Return True iff both AG and RS for ``local_tensor`` will execute on this paired handle."""
        return (
            self.paired_enabled
            and self.ts4 is not None
            and local_tensor.is_cuda
            and local_tensor.dtype == torch.bfloat16
            and local_tensor.ndim == 2
            and local_tensor.shape[1] == self.row_elems
            and self.two_island_min_rows <= local_tensor.shape[0] <= self.max_rows_per_rank
        )

    @contextmanager
    def paired_layout(self, enabled: bool) -> Iterator[None]:
        if not (enabled and self.paired_enabled):
            yield
            return
        prev = self._paired_active
        self._paired_active = True
        try:
            yield
        finally:
            self._paired_active = prev

    def all_gather(self, output: torch.Tensor, inp: torch.Tensor) -> None:
        m = inp.shape[0]
        capturing = torch.cuda.is_current_stream_capturing()
        inp_c = inp if inp.is_contiguous() else inp.contiguous()
        q = self.q_buf[:m]
        s = self.s_buf[:m]
        self.quant_fp8(inp_c, q, s)

        if self.ts4 is not None and m >= self.two_island_min_rows:
            ma = self.mid_ag[: m * 2]
            _run_twoshot(
                self.ts2,
                "all_gather_fp8",
                q,
                s,
                out=ma,
                plan=self.p_ag2,
                threads=self.threads,
                block_limit=self.blocks,
                capturing=capturing,
            )
            q2 = self.q_buf[: m * 2]
            s2 = self.s_buf[: m * 2]
            self.quant_fp8(ma, q2, s2)
            if self.paired_enabled and self._paired_active:
                _run_twoshot(
                    self.ts4,
                    "all_gather_fp8",
                    q2,
                    s2,
                    out=output,
                    plan=self.p_ag4,
                    threads=self.threads,
                    block_limit=self.blocks,
                    capturing=capturing,
                )
                return
            raw = self.out_ag_tmp[: m * 8]
            _run_twoshot(
                self.ts4,
                "all_gather_fp8",
                q2,
                s2,
                out=raw,
                plan=self.p_ag4,
                threads=self.threads,
                block_limit=self.blocks,
                capturing=capturing,
            )
            output.view(2, 4, m, self.row_elems).copy_(
                raw.view(4, 2, m, self.row_elems).transpose(0, 1)
            )
            return

        _run_twoshot(
            self.ts,
            "all_gather_fp8",
            q,
            s,
            out=output,
            plan=self.p_ag,
            threads=self.threads,
            block_limit=self.blocks,
            capturing=capturing,
        )

    def reduce_scatter(self, output: torch.Tensor, inp: torch.Tensor) -> None:
        m_total = inp.shape[0]
        capturing = torch.cuda.is_current_stream_capturing()
        inp_c = inp if inp.is_contiguous() else inp.contiguous()
        q = self.q_buf[:m_total]
        s = self.s_buf[:m_total]
        self.quant_fp8(inp_c, q, s)

        if self.ts4 is not None and (m_total // 8) >= self.two_island_min_rows:
            m = m_total // 8
            if self.paired_enabled and self._paired_active:
                _run_twoshot(
                    self.ts4,
                    "reduce_scatter_fp8",
                    q,
                    s,
                    out=self.mid_rs[: m * 2],
                    plan=self.p_rs4,
                    threads=self.threads,
                    block_limit=self.blocks,
                    capturing=capturing,
                )
            else:
                _run_twoshot(
                    self.ts4,
                    "reduce_scatter_fp8",
                    self.q_buf[: m * 4],
                    self.s_buf[: m * 4],
                    out=self.mid_rs[:m],
                    plan=self.p_rs4,
                    threads=self.threads,
                    block_limit=self.blocks,
                    capturing=capturing,
                )
                _run_twoshot(
                    self.ts4,
                    "reduce_scatter_fp8",
                    self.q_buf[m * 4 : m * 8],
                    self.s_buf[m * 4 : m * 8],
                    out=self.mid_rs[m : m * 2],
                    plan=self.p_rs4,
                    threads=self.threads,
                    block_limit=self.blocks,
                    capturing=capturing,
                )
            qp = self.q_pair[: m * 2]
            sp = self.s_pair[: m * 2]
            self.quant_fp8(self.mid_rs[: m * 2], qp, sp)
            _run_twoshot(
                self.ts2,
                "reduce_scatter_fp8",
                qp,
                sp,
                out=output,
                plan=self.p_rs2,
                threads=self.threads,
                block_limit=self.blocks,
                capturing=capturing,
            )
            return

        _run_twoshot(
            self.ts,
            "reduce_scatter_fp8",
            q,
            s,
            out=output,
            plan=self.p_rs,
            threads=self.threads,
            block_limit=self.blocks,
            capturing=capturing,
        )
