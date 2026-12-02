import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe import flashinfer_moe_ep as fi
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _backend(megamoe: bool):
    return SimpleNamespace(is_megamoe=lambda: megamoe)


class TestFiMoeEpGate(CustomTestCase):
    def test_unset_is_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(fi.ENV_KERNEL, None)
            self.assertFalse(fi.fi_moe_ep_overlay_enabled())

    def test_cake_mxfp4_needs_megamoe(self):
        with mock.patch.dict(os.environ, {fi.ENV_KERNEL: "cake_mxfp4"}):
            with mock.patch.object(fi, "get_moe_a2a_backend", lambda: _backend(True)):
                self.assertTrue(fi.fi_moe_ep_overlay_enabled())
            with mock.patch.object(fi, "get_moe_a2a_backend", lambda: _backend(False)):
                self.assertFalse(fi.fi_moe_ep_overlay_enabled())

    def test_unknown_kernel_rejected(self):
        with mock.patch.dict(os.environ, {fi.ENV_KERNEL: "cake_mxfp8"}):
            with self.assertRaises(RuntimeError):
                fi.fi_moe_ep_overlay_enabled()


class TestFiMoeEpDeployment(CustomTestCase):
    def _check(self, world, *, cp=1, attn_dp=1, graphs="disabled", eplb=False):
        phase = SimpleNamespace(backend=graphs)
        exec_ = SimpleNamespace(
            graph=SimpleNamespace(
                disable_cuda_graph=False,
                cuda_graph_config=SimpleNamespace(decode=phase, prefill=phase),
            ),
            moe=SimpleNamespace(enable_eplb=eplb),
        )
        parallel = SimpleNamespace(attn_dp_size=attn_dp)
        with (
            mock.patch.object(fi, "_prefill_cp_size", lambda: cp),
            mock.patch("sglang.srt.runtime_context.get_exec", lambda: exec_),
            mock.patch("sglang.srt.runtime_context.get_parallel", lambda: parallel),
        ):
            fi._check_deployment(world)

    def test_prefill_cp_or_attention_dp_of_ep_size(self):
        self._check(4, cp=4)  # V19: DSA prefill CP4
        self._check(4, attn_dp=4)  # V20: attention DP4

    def test_other_layouts_rejected(self):
        for kwargs in (
            dict(cp=1, attn_dp=1),
            dict(cp=2),
            dict(attn_dp=2),
            dict(cp=4, graphs="full"),
            dict(cp=4, eplb=True),
        ):
            with self.subTest(**kwargs), self.assertRaises(RuntimeError):
                self._check(4, **kwargs)


class TestFiMoeEpRows(CustomTestCase):
    def test_rows_bound(self):
        # CP4: DP-synced whole-chunk count, every rank holds a quarter.
        self.assertEqual(fi._cp_rows_bound([16384], 4096, 4), 4096)
        # Attention DP: the largest rank's rows, also on an idle rank.
        self.assertEqual(fi._cp_rows_bound([3000, 5000, 100, 0], 0, 1), 5000)
        # A step shorter than the CP size is not split.
        self.assertEqual(fi._cp_rows_bound([3], 3, 4), 3)

    def test_forward_stages_equal_chunks_above_max_rows(self):
        staged = []

        class _Layer:
            def stage_inputs(self, tensors, *, compile_tokens_per_rank, rows_by_rank):
                staged.append(
                    (
                        tensors.hidden_states.shape[0],
                        compile_tokens_per_rank,
                        rows_by_rank,
                    )
                )

            def compute_staged(self, *, output):
                output.fill_(1.0)

        hidden, top_k, local = 8, 2, 7
        experts = SimpleNamespace(
            fi_moe_ep_layer=_Layer(), moe_ep_size=4, top_k=top_k, layer_id=0
        )
        moe = SimpleNamespace(
            experts=experts,
            layer_id=0,
            is_hash=False,
            gate=lambda x, forward_batch=None: torch.zeros(x.shape[0], 16),
            topk=lambda x, logits: SimpleNamespace(
                topk_ids=torch.zeros(x.shape[0], top_k, dtype=torch.int32),
                topk_weights=torch.ones(x.shape[0], top_k),
            ),
            routed_scaling_factor=1.5,
            routed_scaling_factor_fused_in_topk=False,
            _forward_shared_experts=lambda x: torch.zeros(
                x.shape[0], hidden, dtype=torch.bfloat16
            ),
        )
        fake_moe_ep = ModuleType("flashinfer.moe_ep")
        fake_moe_ep.MoEEpTensors = lambda **kw: SimpleNamespace(**kw)
        batch = SimpleNamespace(global_num_tokens_cpu=[local, 10, 0, 3])
        x = torch.randn(local, hidden, dtype=torch.bfloat16)
        with (
            mock.patch.dict(sys.modules, {"flashinfer.moe_ep": fake_moe_ep}),
            mock.patch.dict(os.environ, {fi.ENV_MAX_ROWS: "4"}),
            mock.patch.object(fi, "_prefill_cp_size", lambda: 1),
        ):
            out = fi.forward_fi_moe_ep(moe, x, batch)
        # The largest rank has 10 rows: 3 chunks of ceil(10 / 3) = 4 rows, the same 4, 4, 2 rows_by_rank on
        # every rank; this rank's 7 rows go 4, 3, 0.
        self.assertEqual(staged, [(4, 4, [4] * 4), (3, 4, [4] * 4), (0, 2, [2] * 4)])
        self.assertEqual(tuple(out.shape), (local, hidden))
        self.assertTrue(bool((out == 1.0).all()))


class TestFiMoeEpHook(CustomTestCase):
    def test_deepseek_v2_moe_forward_takes_the_path_first(self):
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        calls = []

        def fake_forward(moe, hidden_states, forward_batch, input_ids_global=None):
            calls.append((moe, hidden_states, forward_batch, input_ids_global))
            return "fi"

        moe, x, batch, ids = object(), torch.zeros(2, 4), object(), torch.zeros(2)
        with (
            mock.patch.object(fi, "fi_moe_ep_overlay_enabled", lambda: True),
            mock.patch.object(fi, "forward_fi_moe_ep", fake_forward),
        ):
            out = DeepseekV2MoE.forward(moe, x, batch, input_ids_global=ids)
        self.assertEqual(out, "fi")
        self.assertEqual(calls, [(moe, x, batch, ids)])


if __name__ == "__main__":
    unittest.main()
