"""DP-attention joint verification pricing with a common TP-MoE graph tier."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections import deque
from pathlib import Path

import torch

from sglang.srt.speculative.dspark_components.dspark_live_cost import (
    PERSIST_SECONDS,
    LiveBlockCost,
)


def tier_choices(batch_sizes, gamma, capture_tokens):
    if gamma < 1 or any(size < 0 for size in batch_sizes):
        raise ValueError(
            "Joint budgets require gamma >= 1 and nonnegative rank batch sizes"
        )
    maximum = max(batch_sizes, default=0)
    if maximum <= 0:
        return []
    lower, upper = maximum, maximum * (gamma + 1)
    choices = sorted(
        {lower, upper, *(tier for tier in capture_tokens if lower <= tier <= upper)}
    )
    return [
        (hint, [max(0, min(size * gamma, hint - size)) for size in batch_sizes])
        for hint in choices
    ]


def select_joint_budget(survivals, gamma, capture_tokens, seconds_for_hint):
    if any(len(row) != gamma for rows in survivals for row in rows):
        raise ValueError("Each survival row must have gamma entries")
    sizes = [len(rows) for rows in survivals]
    prefix_rewards = []
    for rows in survivals:
        candidates = sorted((value for row in rows for value in row), reverse=True)
        prefix = [float(len(rows))]
        for value in candidates:
            prefix.append(prefix[-1] + value)
        prefix_rewards.append(prefix)
    best = None
    for hint, budgets in tier_choices(sizes, gamma, capture_tokens):
        seconds = seconds_for_hint(hint)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("DP cost prediction must be finite and positive")
        reward = sum(prefix[budget] for prefix, budget in zip(prefix_rewards, budgets))
        score = reward / seconds
        if best is None or score > best[0]:
            best = score, hint, budgets
    return None if best is None else (best[1], best[2])


class DpLiveBlockCost(LiveBlockCost):
    supports_attention_dp = True

    def __init__(self, path, gamma, planner, server_args):
        from sglang.srt.environ import envs
        from sglang.srt.managers.scheduler_components.dp_attn import (
            should_skip_scheduler_all_gather,
        )
        from sglang.srt.runtime_context import get_parallel, get_schedule

        parallel = get_parallel()
        if (
            parallel.attn_tp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.attn_dp_size != parallel.tp_size
            or parallel.pp_size != 1
            or get_schedule().disable_overlap_schedule
            or should_skip_scheduler_all_gather(parallel.num_dp_ranks)
        ):
            raise ValueError(
                "DP live costs require TP=attention-DP, CP1, PP1 and overlap DP synchronization"
            )
        if os.environ.get("SGLANG_DSPARK_LIVE_COST_MODEL", "cells") != "fit":
            raise ValueError("DP live costs currently require the fitted model")
        identity = {
            "dp_implementation": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "decode_graph_bs": getattr(server_args, "cuda_graph_bs_decode", None),
            "decode_graph_max_bs": getattr(
                server_args, "cuda_graph_max_bs_decode", None
            ),
            "max_running_requests": getattr(server_args, "max_running_requests", None),
            "disable_cuda_graph": getattr(server_args, "disable_cuda_graph", False),
        }
        super().__init__(path, gamma, planner, server_args, extra_identity=identity)
        if self.rank == self.source_rank and self.history.has_measurements:
            logging.getLogger(__name__).info(
                "Restored DP fit observations=%d",
                sum(fit.num_observes for fit in self.history.fits.values()),
            )
        self.fuse_priced_steps = envs.SGLANG_DSPARK_ENABLE_DP_PRICED_HEADER_FUSION.get()
        self.protect_tail = envs.SGLANG_DSPARK_ENABLE_DP_TAIL_PROTECTION.get()
        self.min_cap_hits = envs.SGLANG_DSPARK_DP_TAIL_MIN_CAP_HITS.get()
        if not 0 <= self.min_cap_hits <= 8:
            raise ValueError("DSpark DP tail cap-hit threshold must be between 0 and 8")
        self.dp_rank = parallel.attn_dp_rank
        self.dp_size = parallel.attn_dp_size
        self.step = 0
        self.pending_steps = deque()
        self._ready_sample = None
        self.completed_steps = {}
        self.prepared = None
        self.timed_step = None
        self.planner._budget_planner.capture_survival = True
        self.planner._dp_tier_gather_enabled = False
        self.uniform_fallback = False
        if self.rank == self.source_rank:
            logging.getLogger(__name__).info(
                "DSpark fitted DP cost enabled (ranks=%d, gamma=%d, min local batch=%d)",
                self.dp_size,
                gamma,
                self.min_batch_size,
            )

    @staticmethod
    def _priority_rows(reqs, min_cap_hits=0):
        # Wait for eight completed verifies. Fewer than 2.25 committed tokens
        # per verify identifies requests progressing slowly across several steps.
        # Counters belong to the request, so recycled pool slots inherit no state.
        rows = [
            req.spec_verify_ct >= 8
            and 4 * req.spec_num_correct_drafts < 5 * req.spec_verify_ct
            and (
                not min_cap_hits or req.spec_recent_cap_hits.bit_count() >= min_cap_hits
            )
            for req in reqs
        ]
        return torch.tensor(rows, dtype=torch.bool, device="cpu") if any(rows) else None

    def _peek_sample(self):
        # A step produces at most one timing. Retire reports in stream order;
        # a busy rank can report a different step than its idle peers.
        if self._ready_sample is not None:
            return self._ready_sample
        if self.pending_steps and self.pending_steps[0][1].query():
            start, end, metadata = self.pending_steps[0]
            # An idle rank may poll many times before a batch consumes the
            # header. Read the completed CUDA timestamp only once.
            self._ready_sample = (*metadata, round(start.elapsed_time(end) * 1_000_000))
            return self._ready_sample
        return (0, 0, 0, 0, 0)

    def _record_samples(self, ranks):
        for rank_index, payload in enumerate(ranks):
            for step, maximum, context, hint, seconds in payload["samples"]:
                key = (step, maximum, context, hint)
                reports = self.completed_steps.setdefault(key, {})
                reports[rank_index] = seconds
                if len(reports) == self.dp_size:
                    self.history.record(
                        maximum, context, hint - maximum, max(reports.values())
                    )
                    del self.completed_steps[key]
        if len(self.completed_steps) > 4096:
            raise RuntimeError("DP timing reports failed to converge across ranks")

    def _decision(self, ranks):
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            ragged_capture_max_slots,
        )

        if len({payload["step"] for payload in ranks}) != 1:
            raise RuntimeError("DP cost collective steps diverged")
        sizes = [payload["size"] for payload in ranks]
        maximum = max(sizes)
        full = [size * self.gamma for size in sizes]
        result = dict(
            phase="fallback",
            budgets=full,
            maximum=maximum,
            context=0,
            hint=maximum * (self.gamma + 1),
            timed=False,
            use_tier=False,
        )
        if maximum == 0 or any(payload["mixed"] for payload in ranks):
            return result
        tiers = self.history._resolve_tiers()
        max_slots = ragged_capture_max_slots(model_runner=self.planner.model_runner)
        if (
            not tiers
            or (max_slots is not None and maximum > max_slots)
            or maximum * (self.gamma + 1) > tiers[-1]
        ):
            return result
        context = self.history.context_bin(max(payload["context"] for payload in ranks))
        result.update(context=context, timed=True, use_tier=True)
        if maximum < self.min_batch_size:
            return result
        curve = self.history.curve(maximum, context)
        if curve is None:
            seed = self.seed_rounds.get((maximum, context), 0)
            coarse = [maximum * (width + 1) for width in range(self.gamma + 1)]
            hint = coarse[seed % len(coarse)]
            budgets = [max(0, min(size * self.gamma, hint - size)) for size in sizes]
            self.seed_rounds[maximum, context] = seed + 1
            result.update(phase="seed", hint=hint, budgets=budgets)
        else:
            hint, budgets = select_joint_budget(
                [payload["survival"] for payload in ranks],
                self.gamma,
                tiers,
                lambda hint: 1 / curve[1][hint - maximum],
            )
            result.update(phase="priced", hint=hint, budgets=budgets)
        return result

    def _step_header(self, batch, step, *, before_resolve=False):
        size = batch.batch_size() if batch is not None else 0
        decode = (
            size > 0 and batch.forward_mode.is_decode() and not batch.is_extend_in_batch
        )
        context = 0
        if decode:
            # FutureMap discards the CPU mirror when it resolves future rows on
            # GPU-only backends. Use exactly the length the later hook would see.
            future_rows = (
                before_resolve
                and batch.spec_info is not None
                and batch.spec_info.future_indices is not None
            )
            if not future_rows and batch.seq_lens_cpu is not None:
                context = int(batch.seq_lens_cpu.max())
            else:
                context = max(
                    len(req.origin_input_ids) + len(req.output_ids)
                    for req in batch.reqs
                )
        return (
            step,
            size if decode else 0,
            int(size > 0 and not decode),
            context,
            *self._peek_sample(),
        )

    def prepare_dp_cost_header(self, batch):
        # Non-decode and synchronous grammar batches can change between the
        # MLP sync and the worker hook. Every participant sees the zero marker.
        size = batch.batch_size() if batch is not None else 0
        if size and (
            not batch.forward_mode.is_decode()
            or batch.grammar_needs_sync()
            or (not self.fuse_priced_steps and size >= self.min_batch_size)
        ):
            # A single high-load rank makes the entire group use the original
            # timing and header exchange when priced-step fusion is disabled.
            return (0,) * 9
        return self._step_header(batch, self.step + 1, before_resolve=True)

    def _gather_step_metadata(self, batch):
        metadata = batch.spec_dp_cost_metadata
        batch.spec_dp_cost_metadata = None
        rows = metadata.tolist() if metadata is not None else None
        if rows is None or any(row[0] == 0 for row in rows):
            header = torch.tensor(
                self._step_header(batch, self.step), dtype=torch.int64, device="cpu"
            )
            gathered = header.new_empty(self.dp_size * header.numel())
            torch.distributed.all_gather_into_tensor(gathered, header, group=self.group)
            rows = gathered.view(self.dp_size, -1).tolist()
        if any(row[0] != self.step for row in rows):
            raise RuntimeError(
                "DP cost metadata belongs to a different scheduling step"
            )
        # An empty poll or a discarded prebuilt batch must not retire an event.
        if rows[self.dp_rank][4]:
            self.pending_steps.popleft()
            self._ready_sample = None
        ranks = []
        for (
            step,
            count,
            is_mixed,
            ctx,
            tick,
            maximum,
            ctx_bin,
            hint,
            ns,
        ) in rows:
            ranks.append(
                dict(
                    step=step,
                    size=count,
                    mixed=is_mixed,
                    context=ctx,
                    samples=[(tick, maximum, ctx_bin, hint, ns * 1e-9)] if tick else [],
                )
            )
        return ranks

    def _gather_survival(self, ranks, size, maximum, survival):
        local = torch.zeros((maximum, self.gamma), dtype=torch.float32, device="cpu")
        if size:
            if survival is None:
                local[:size].fill_(1)
            else:
                local[:size].copy_(survival)
        rows = (
            [torch.empty_like(local) for _ in ranks]
            if self.rank == self.source_rank
            else None
        )
        torch.distributed.gather(local, rows, dst=self.source_rank, group=self.group)
        if rows is not None:
            for rank, matrix in zip(ranks, rows):
                rank["survival"] = matrix[: rank["size"]].tolist()

    def prepare_overlap(self, batch, future_map):
        self.step += 1
        budget_planner = self.planner._budget_planner
        budget_planner.last_survival = None
        size = batch.batch_size()
        decode = batch.forward_mode.is_decode() and not batch.is_extend_in_batch
        ranks = self._gather_step_metadata(batch)
        sizes = [r["size"] for r in ranks]
        maximum = max(sizes)
        price = (
            maximum > 0
            and maximum >= self.min_batch_size
            and not any(r["mixed"] for r in ranks)
        )
        # All ranks use the same header, including idle and prefill participants.
        # Advance an explicitly configured extra confidence lag even on skipped steps.
        if price or budget_planner.carry_steps:
            prior_fraction = getattr(budget_planner, "forced_budget_frac", None)
            budget_planner.forced_budget_frac = 1.0
            try:
                self.planner.prepare_verify_budget(batch, future_map)
            finally:
                budget_planner.forced_budget_frac = prior_fraction
        else:
            budget_planner.note_non_decode_step()
        if price:
            self._gather_survival(
                ranks, sizes[self.dp_rank], maximum, budget_planner.last_survival
            )
        decision = [None]
        if not price or self.rank == self.source_rank:
            try:
                if self.rank == self.source_rank:
                    self._record_samples(ranks)
                decision[0] = self._decision(ranks)
            except Exception as error:
                decision[0] = {"error": f"{type(error).__name__}: {error}"}
        if price:
            torch.distributed.broadcast_object_list(
                decision, src=self.source_rank, group=self.group
            )
        chosen = decision[0]
        if "error" in chosen:
            raise RuntimeError(chosen["error"])
        self.prepared = chosen
        self.policy_phase = chosen["phase"]
        if batch.spec_info is not None and decode:
            budget = chosen["budgets"][self.dp_rank]
            batch.spec_info.verify_token_budget = budget
            batch.spec_info.verify_priority_rows = None
            if (
                self.protect_tail
                and chosen["phase"] == "priced"
                and 0 < budget < size * self.gamma
            ):
                rows = self._priority_rows(batch.reqs, self.min_cap_hits)
                batch.spec_info.verify_priority_rows = rows
        if chosen["use_tier"]:
            batch.global_spec_verify_tier_num_tokens = [chosen["hint"]] * self.dp_size
        else:
            batch.global_spec_verify_tier_num_tokens = None
        batch.spec_verify_tier_num_tokens = (
            sizes[self.dp_rank] + chosen["budgets"][self.dp_rank]
        )
        # On a pure low-load decode the common tier is exactly max(B) * (gamma+1).
        # The existing uniform layout cache keys on both local B and this global B.
        self.uniform_fallback = chosen["use_tier"] and chosen["phase"] == "fallback"
        if self.rank == self.source_rank:
            self.policy_counts[
                f"{chosen['phase']}:sizes={tuple(row['size'] for row in ranks)}:hint={chosen['hint']}"
            ] += 1
            self._persist()

    def _persist(self):
        if (
            not self.history.has_measurements
            or time.monotonic() - self._persisted_at < PERSIST_SECONDS
        ):
            return
        payload = self.history.dump()
        payload["policy_observations"] = dict(self.policy_counts)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(self.path)
        self._persisted_at = time.monotonic()

    def begin(self, bs, context=None):
        if self.prepared is None:
            raise RuntimeError("DP cost policy was not prepared")
        chosen, self.prepared = self.prepared, None
        self.timed_step = None
        if chosen["timed"]:
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self.timed_step = (
                start,
                (self.step, chosen["maximum"], chosen["context"], chosen["hint"]),
            )

    def end(self, budget):
        if self.timed_step is not None:
            start, metadata = self.timed_step
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.pending_steps.append((start, end, metadata))
            self.timed_step = None

    def prepare_layout(self, budget, bs):
        self.planner._is_verify_all = self.uniform_fallback
