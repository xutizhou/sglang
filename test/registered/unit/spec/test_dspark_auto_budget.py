"""Host policy and Gloo collective contracts for opt-in DSpark Auto Budget."""

import itertools
import json
import math
import os
import socket
import sys
import tempfile
import unittest
from collections import Counter, deque
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.speculative.dspark_components.dspark_dp_cost import (
    DpLiveBlockCost,
    select_joint_budget,
    tier_choices,
)
from sglang.srt.speculative.dspark_components.dspark_live_cost import (
    BlockCostHistory,
    FittedCostHistory,
    LiveBlockCost,
    _runtime_fingerprint,
    create_live_block_cost,
)
from sglang.srt.speculative.dspark_components.dspark_step_cost import StepCostFit
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


class TestStepCostFit(unittest.TestCase):
    def test_learns_across_batches_and_preserves_measured_cells(self):
        fit = StepCostFit()
        for _ in range(12):
            for bs, tokens in itertools.product((4, 8, 16), (32, 64, 128)):
                fit.observe(bs=bs, graph_tokens=tokens, ms=2 + 0.1 * bs + 0.02 * tokens)
        self.assertTrue(fit.ready)
        self.assertAlmostEqual(fit.predict(bs=8, graph_tokens=64), 4.08)
        self.assertAlmostEqual(fit.predict(bs=12, graph_tokens=96), 5.12, places=3)

    def test_single_tier_cannot_enable_budgeting(self):
        fit = StepCostFit()
        for _ in range(100):
            fit.observe(bs=8, graph_tokens=64, ms=4)
        self.assertFalse(fit.ready)

    def test_bad_timings_do_not_poison_fit(self):
        fit = StepCostFit()
        for ms in (0, -1, math.nan, math.inf, -math.inf):
            fit.observe(bs=8, graph_tokens=64, ms=ms)
        self.assertEqual(fit.num_observes, 0)
        self.assertEqual(fit.dump()["cells"], [])

    def test_invalid_shapes_are_rejected(self):
        for bs, tokens in ((0, 64), (-1, 64), (8, 7)):
            with self.subTest(bs=bs, tokens=tokens), self.assertRaises(ValueError):
                StepCostFit().observe(bs=bs, graph_tokens=tokens, ms=4)

    def test_state_round_trip(self):
        fit = StepCostFit()
        for tokens in (32, 64, 128):
            for _ in range(30):
                fit.observe(bs=8, graph_tokens=tokens, ms=2 + tokens / 64)
        restored = StepCostFit()
        restored.restore(fit.dump())
        self.assertEqual(restored.dump(), fit.dump())
        self.assertEqual(restored.ready, fit.ready)

    def test_corrupt_snapshot_does_not_replace_valid_state(self):
        fit = StepCostFit()
        fit.observe(bs=2, graph_tokens=4, ms=2.5)
        expected = fit.dump()
        for key, bad in (
            ("xx", [[1]]),
            ("xy", [0, math.inf, 0]),
            ("coefficients", [math.nan, 1, 2]),
            ("cells", [[2, 4, -1, 1]]),
            ("num_observes", -1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                fit.restore({**expected, key: bad})
            self.assertEqual(fit.dump(), expected)

    def test_host_fit_ignores_torch_default_device(self):
        # A serving process may set its default to CUDA. Host fitting must not
        # allocate there or synchronize CUDA during the CPU budget decision.
        with torch.device("meta"):
            fit = StepCostFit()
            fit.observe(bs=8, graph_tokens=64, ms=4)
            fit.observe(bs=8, graph_tokens=64, ms=4)
            fit.observe(bs=8, graph_tokens=64, ms=4)
        self.assertEqual(fit._xx.device.type, "cpu")
        with torch.device("meta"):
            restored = StepCostFit()
            restored.restore(fit.dump())
        self.assertEqual(restored._xx.device.type, "cpu")


class TestCostHistories(unittest.TestCase):
    def test_cells_require_all_widths_including_root_only(self):
        h = BlockCostHistory(2, {"model": "a"})
        for budget, seconds in ((2, 0.02), (4, 0.03)):
            for _ in range(3):
                h.record(2, 0, budget, seconds)
        self.assertIsNone(h.curve(2, 0))
        for _ in range(3):
            h.record(2, 0, 0, 0.01)
        tokens, rates = h.curve(2, 0)
        self.assertEqual(tokens, [2, 3, 4, 5, 6])
        self.assertEqual(rates, [100, 50, 50, 1 / 0.03, 1 / 0.03])
        self.assertIsNone(h.curve(2, 1))

    def test_noisy_cell_curve_cannot_price_more_tokens_cheaper(self):
        h = BlockCostHistory(2, {})
        for budget, seconds in ((0, 0.02), (2, 0.01), (4, 0.03)):
            for _ in range(3):
                h.record(2, 0, budget, seconds)
        _, rates = h.curve(2, 0)
        self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])))

    def test_cache_identity_and_validation(self):
        h = BlockCostHistory(2, {"model": "a"})
        h.record(2, 0, 2, 0.01)
        state = h.dump()
        self.assertFalse(BlockCostHistory(2, {"model": "b"}).restore(state))
        state["cells"][0]["seconds"] = math.nan
        with self.assertRaises(ValueError):
            h.restore(state)
        self.assertEqual(h.cells[2, 0, 2].seconds, 0.01)

    def test_fitted_curve_prices_captured_tiers(self):
        h = FittedCostHistory(2, {}, lambda: [4, 8, 16])
        for _ in range(30):
            for bs, budget in ((2, 0), (2, 4), (4, 8)):
                h.record(bs, 0, budget, 0.001 * (2 + h._tier(bs + budget)))
        tokens, rates = h.curve(3, 0)
        self.assertEqual(tokens, list(range(3, 10)))
        self.assertEqual(rates[0], rates[1])  # 3 and 4 tokens share tier 4.
        self.assertEqual(rates[2], rates[5])  # 5..8 share tier 8.
        self.assertIsNone(h.curve(3, 1))
        restored = FittedCostHistory(2, {}, lambda: [4, 8, 16])
        self.assertTrue(restored.restore(h.dump()))
        self.assertEqual(restored.curve(3, 0), h.curve(3, 0))

    def test_empty_capture_grid_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "captured"):
            FittedCostHistory(2, {}, lambda: []).record(1, 0, 0, 0.01)

    def test_runtime_identity_excludes_secrets_and_tracks_tiers(self):
        with patch.dict(os.environ, {"SGLANG_RAGGED_VERIFY_EXTRA_TIERS": "4,8"}):
            before = _runtime_fingerprint()
            os.environ["SGLANG_ADMIN_API_KEY"] = "test-only"
            os.environ["SGLANG_DSPARK_LIVE_COST_PATH"] = "new.json"
            self.assertEqual(_runtime_fingerprint(), before)
            os.environ["SGLANG_RAGGED_VERIFY_EXTRA_TIERS"] = "8,16"
            self.assertNotEqual(_runtime_fingerprint(), before)

    def test_cache_write_failure_is_nonfatal_and_preserves_previous_file(self):
        cost = LiveBlockCost.__new__(LiveBlockCost)
        cost.history = BlockCostHistory(2, {})
        cost.history.record(2, 0, 4, 0.01)
        cost.policy_counts = Counter()
        with tempfile.TemporaryDirectory() as directory:
            cost.path = Path(directory) / "cost.json"
            cost._persisted_at = -math.inf
            cost._persist()
            snapshot = json.loads(cost.path.read_text())
            self.assertEqual(snapshot["cells"], cost.history.dump()["cells"])
            cost.history.record(2, 0, 0, 0.005)
            cost._persisted_at = -math.inf
            with (
                patch.object(Path, "replace", side_effect=OSError),
                self.assertLogs(level="WARNING"),
            ):
                cost._persist()
            self.assertEqual(json.loads(cost.path.read_text()), snapshot)
            self.assertEqual(list(Path(directory).iterdir()), [cost.path])

    def test_disabled_factory_does_not_initialize_runtime(self):
        with patch.dict(os.environ, {"SGLANG_DSPARK_LIVE_COST_PATH": ""}):
            self.assertIsNone(create_live_block_cost(None, 5, None))

    def test_fit_outside_capture_grid_skips_calibration(self):
        cost = LiveBlockCost.__new__(LiveBlockCost)
        cost.history = FittedCostHistory(2, {}, lambda: [2, 4, 6])
        cost.rounds, cost.min_batch_size, cost.gamma = 1, 0, 2
        cost.planner = SimpleNamespace(_budget_planner=SimpleNamespace())
        cost.seed_rounds = {}
        cost.prepare(3, 0)
        self.assertEqual(cost.policy_phase, "fallback")
        self.assertEqual(cost.planner._budget_planner.forced_budget_frac, 1.0)
        cost.prepare(2, 0)
        self.assertEqual(cost.policy_phase, "seed")
        self.assertEqual(cost.planner._budget_planner.forced_budget_frac, 0.0)

    def test_full_budget_retains_uniform_layout(self):
        cost = LiveBlockCost.__new__(LiveBlockCost)
        cost.gamma, cost.planner = 5, SimpleNamespace(_is_verify_all=False)
        for budget, expected in ((None, True), (10, True), (0, False), (9, False)):
            cost.prepare_layout(budget, 2)
            self.assertEqual(cost.planner._is_verify_all, expected)


class TestJointBudget(unittest.TestCase):
    def test_tier_candidates_bound_every_rank(self):
        choices = tier_choices([0, 1, 4], 2, [1, 4, 6, 8, 12, 16])
        self.assertEqual([hint for hint, _ in choices], [4, 6, 8, 12])
        for hint, budgets in choices:
            self.assertEqual(budgets[0], 0)
            for size, budget in zip((0, 1, 4), budgets):
                self.assertLessEqual(size + budget, hint)
                self.assertLessEqual(budget, size * 2)

    def test_matches_exhaustive_per_rank_budget_search(self):
        survivals = [[[0.9, 0.8]], [], [[0.6, 0.2], [0.7, 0.4]]]
        tiers = [2, 4, 6]
        seconds = {2: 1.0, 4: 1.3, 6: 2.0}
        hint, budgets = select_joint_budget(survivals, 2, tiers, seconds.__getitem__)
        best = -1
        for candidate, _ in tier_choices([1, 0, 2], 2, tiers):
            limits = [min(len(rows) * 2, candidate - len(rows)) for rows in survivals]
            for allocation in itertools.product(*(range(n + 1) for n in limits)):
                reward = sum(
                    len(rows)
                    + sum(sorted((v for row in rows for v in row), reverse=True)[:n])
                    for rows, n in zip(survivals, allocation)
                )
                best = max(best, reward / seconds[candidate])
        reward = sum(
            len(rows) + sum(sorted((v for row in rows for v in row), reverse=True)[:n])
            for rows, n in zip(survivals, budgets)
        )
        self.assertAlmostEqual(reward / seconds[hint], best)

    def test_all_idle_and_invalid_inputs(self):
        self.assertIsNone(select_joint_budget([[], []], 2, [4], lambda _: 1))
        for gamma, sizes in ((0, [1]), (2, [-1])):
            with self.assertRaises(ValueError):
                tier_choices(sizes, gamma, [4])
        with self.assertRaisesRegex(ValueError, "gamma entries"):
            select_joint_budget([[[0.9]]], 2, [4], lambda _: 1)
        for seconds in (0, -1, math.nan, math.inf):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                select_joint_budget([[[0.9, 0.8]]], 2, [4], lambda _: seconds)

    def test_ties_choose_smaller_tier(self):
        self.assertEqual(
            select_joint_budget([[[0.0, 0.0]]], 2, [1, 2, 3], lambda _: 1),
            (1, [0]),
        )


class TestDpState(unittest.TestCase):
    def make_cost(self, curve=None):
        cost = DpLiveBlockCost.__new__(DpLiveBlockCost)
        cost.gamma, cost.dp_size, cost.min_batch_size = 2, 2, 2
        cost.seed_rounds = {}
        cost.history = SimpleNamespace(
            _resolve_tiers=lambda: [2, 4, 6, 8, 12],
            context_bin=lambda context: context // 1024,
            curve=lambda bs, ctx: curve,
        )
        cost.planner = SimpleNamespace(model_runner=None)
        return cost

    def decision(self, cost, ranks):
        # No model or CUDA graph is needed to exercise the host policy.
        planner = SimpleNamespace(ragged_capture_max_slots=lambda **_: 8)
        with patch.dict(
            sys.modules,
            {"sglang.srt.speculative.dspark_components.dspark_planner": planner},
        ):
            return cost._decision(ranks)

    def ranks(self, sizes=(0, 2)):
        return [
            dict(step=1, size=n, mixed=False, context=1024, survival=[[0.9, 0.7]] * n)
            for n in sizes
        ]

    def test_seed_cycle_has_shared_tier_and_idle_rank(self):
        cost = self.make_cost()
        decisions = [self.decision(cost, self.ranks()) for _ in range(3)]
        self.assertEqual([d["hint"] for d in decisions], [2, 4, 6])
        self.assertTrue(all(d["budgets"][0] == 0 for d in decisions))
        self.assertTrue(all(d["phase"] == "seed" for d in decisions))

    def test_priced_and_fallback_transitions(self):
        cost = self.make_cost((list(range(2, 7)), [100, 100, 80, 60, 30]))
        self.assertEqual(self.decision(cost, self.ranks())["phase"], "priced")
        low = self.decision(cost, self.ranks((0, 1)))
        self.assertEqual(
            (low["phase"], low["budgets"], low["hint"]), ("fallback", [0, 2], 3)
        )
        mixed = self.ranks()
        mixed[0]["mixed"] = True
        self.assertFalse(self.decision(cost, mixed)["use_tier"])
        self.assertFalse(self.decision(cost, self.ranks((0, 9)))["timed"])

    def test_divergent_steps_fail(self):
        ranks = self.ranks()
        ranks[1]["step"] = 2
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            self.decision(self.make_cost(), ranks)

    def test_priority_requires_slow_progress_and_optional_cap_hits(self):
        reqs = [
            SimpleNamespace(
                spec_verify_ct=n,
                spec_num_correct_drafts=correct,
                spec_recent_cap_hits=hits,
            )
            for n, correct, hits in [(7, 0, 3), (8, 10, 3), (8, 9, 1), (8, 9, 3)]
        ]
        self.assertEqual(
            DpLiveBlockCost._priority_rows(reqs).tolist(), [False, False, True, True]
        )
        self.assertEqual(
            DpLiveBlockCost._priority_rows(reqs, 2).tolist(),
            [False, False, False, True],
        )
        self.assertIsNone(DpLiveBlockCost._priority_rows(reqs, 3))

    def test_timing_waits_for_all_ranks_and_uses_slowest(self):
        cost = self.make_cost()
        recorded = []
        cost.completed_steps = {}
        cost.history.record = lambda *args: recorded.append(args)
        sample = (1, 2, 0, 4, 0.01)
        cost._record_samples([{"samples": [sample]}, {"samples": []}])
        self.assertEqual(recorded, [])
        cost._record_samples([{"samples": []}, {"samples": [(*sample[:-1], 0.02)]}])
        self.assertEqual(recorded, [(2, 0, 2, 0.02)])
        self.assertEqual(cost.completed_steps, {})


def _gloo_budget_worker(rank, port):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        cost = DpLiveBlockCost.__new__(DpLiveBlockCost)
        cost.gamma, cost.dp_size, cost.dp_rank = 2, 2, rank
        cost.rank, cost.source_rank, cost.step = rank, 0, 0
        cost.group = dist.group.WORLD
        cost.pending_steps, cost._ready_sample = deque(), None
        cost.completed_steps, cost.seed_rounds = {}, {}
        cost.policy_counts = Counter()
        cost.min_batch_size, cost.protect_tail, cost.fuse_priced_steps = 2, False, False
        cost.history = FittedCostHistory(2, {}, lambda: [2, 4, 6])
        cost._persisted_at = math.inf
        planner = SimpleNamespace(carry_steps=0, note_non_decode_step=lambda: None)

        def prepare(batch, future_map):
            planner.last_survival = torch.tensor([[0.9, 0.7]] * batch.batch_size())

        cost.planner = SimpleNamespace(
            model_runner=None, _budget_planner=planner, prepare_verify_budget=prepare
        )
        batch = SimpleNamespace(
            batch_size=lambda: rank * 2,
            forward_mode=SimpleNamespace(is_decode=lambda: rank == 1),
            is_extend_in_batch=False,
            spec_info=SimpleNamespace(future_indices=None) if rank else None,
            spec_dp_cost_metadata=None,
            seq_lens_cpu=torch.tensor([1024, 1024]),
            grammar_needs_sync=lambda: False,
        )
        module = SimpleNamespace(ragged_capture_max_slots=lambda **_: 2)
        with patch.dict(
            sys.modules,
            {"sglang.srt.speculative.dspark_components.dspark_planner": module},
        ):
            cost.prepare_overlap(batch, None)
            assert cost.policy_phase == "seed"
            assert batch.global_spec_verify_tier_num_tokens == [2, 2]
            assert cost.prepared["budgets"] == [0, 0]
            if rank == 0:
                for _ in range(30):
                    for budget in (0, 2, 4):
                        cost.history.record(2, 1, budget, 0.01 + budget * 0.002)
            cost.prepare_overlap(batch, None)
            assert cost.policy_phase == "priced"
            assert batch.global_spec_verify_tier_num_tokens == [6, 6]
            if rank:
                batch.spec_info.verify_token_budget = 1
                batch.spec_info.verify_priority_rows = torch.ones(2, dtype=torch.bool)
            batch.is_extend_in_batch = True
            cost.prepare_overlap(batch, None)
            assert cost.policy_phase == "fallback"
            assert batch.global_spec_verify_tier_num_tokens is None
            if rank:
                assert batch.spec_verify_tier_num_tokens == 6
                assert batch.spec_info.verify_token_budget is None
                assert batch.spec_info.verify_priority_rows is None
            batch.is_extend_in_batch = False
            batch.batch_size = lambda: rank
            header = torch.tensor(cost.prepare_dp_cost_header(batch))
            both = torch.empty((2, header.numel()), dtype=header.dtype)
            dist.all_gather_into_tensor(both.flatten(), header)
            batch.spec_dp_cost_metadata = both
            with patch.object(
                dist,
                "all_gather_into_tensor",
                side_effect=AssertionError("duplicate gather"),
            ):
                cost.prepare_overlap(batch, None)
            assert batch.spec_dp_cost_metadata is None
            assert cost.uniform_fallback and cost.prepared["budgets"] == [0, 2]
            assert batch.global_spec_verify_tier_num_tokens == [3, 3]
            batch.batch_size = lambda: rank * 2
            cost.prepare_overlap(batch, None)
            assert cost.policy_phase == "priced"
    finally:
        dist.destroy_process_group()


class TestDpCollectives(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "Gloo is required")
    def test_idle_rank_joins_metadata_survival_and_decision_collectives(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        mp.spawn(_gloo_budget_worker, args=(port,), nprocs=2, join=True)


class TestPriorityKernel(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_priority_torch_triton_parity_and_budget_bounds(self):
        from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
            ScheduleVerifyLensTopk,
        )
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            DSparkScheduleConfig,
        )

        cfg = DSparkScheduleConfig(gamma=5)
        for bs in (1, 3, 16):
            confidence = torch.full((bs, 5), 0.8, device="cuda")
            priority = torch.arange(bs, device="cuda") % 2 == 0
            for budget in (0, 1, bs, 3 * bs, 5 * bs):
                expected = ScheduleVerifyLensTopk.torch(
                    confidence=confidence,
                    budget=budget,
                    cfg=cfg,
                    priority_rows=priority,
                )
                actual = ScheduleVerifyLensTopk.triton(
                    confidence=confidence,
                    budget=budget,
                    cfg=cfg,
                    priority_rows=priority,
                )
                torch.testing.assert_close(actual, expected)
                self.assertLessEqual(int((actual - 1).sum()), budget)
                self.assertTrue(bool(((actual >= 1) & (actual <= 6)).all()))


if __name__ == "__main__":
    unittest.main()
