import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups import mega_moe_hook
from sglang.srt.layers.moe import mega_moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestMegaMoeArchValidation(CustomTestCase):
    def _check(self, device_sm, backend="megamoe", **platform):
        cfg = SimpleNamespace(
            moe_a2a_backend=backend,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
        )
        facts = dict(is_cuda=True, is_sm90=False, is_sm100=False, is_hip=False)
        facts.update(platform)
        with (
            mock.patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            mock.patch.object(
                mega_moe_hook, "get_platform", return_value=SimpleNamespace(**facts)
            ),
            mock.patch("sglang.srt.models.deepseek_common.utils._device_sm", device_sm),
        ):
            mega_moe_hook.check_mega_moe_compat(object())

    def test_supported_arches_allowed(self):
        self._check(90, is_sm90=True)
        self._check(100, is_sm100=True)
        self._check(120)

    def test_unknown_arch_rejected(self):
        for device_sm in (None, 80, 121):
            with self.assertRaises(ValueError):
                self._check(device_sm)

    def test_other_backends_unaffected(self):
        for backend in ("none", "deepep", "deepep_v2", "flashinfer"):
            self._check(121, backend=backend)

    def test_sm120_builds_only_fp4_routed_experts(self):
        def experts(dtype):
            weight = SimpleNamespace(data=torch.empty((1, 1, 1), dtype=dtype))
            return SimpleNamespace(
                w13_weight=weight,
                w2_weight=weight,
                w13_weight_scale_inv=SimpleNamespace(data=None),
                w2_weight_scale_inv=SimpleNamespace(data=None),
                _mega_moe_weights_built=False,
            )

        fp8 = experts(torch.float8_e4m3fn)
        mega_moe._build_sm120_mega_moe_experts_weights(fp8)
        self.assertFalse(fp8._mega_moe_weights_built)
        with mock.patch.object(mega_moe, "_device_sm", 120):
            self.assertFalse(mega_moe.is_mega_moe_experts_ready(fp8))
        # Packed E2M1 experts outside the DeepSeek-V4 layout are rejected.
        with self.assertRaises(ValueError):
            mega_moe._build_sm120_mega_moe_experts_weights(experts(torch.int8))

    def _effective(self, local, global_counts, cp_size, flashinfer=False):
        with (
            mock.patch.object(
                mega_moe,
                "_get_dp_global_num_tokens_or_none",
                return_value=global_counts,
            ),
            mock.patch.object(
                mega_moe, "_get_prefill_cp_size_or_one", return_value=cp_size
            ),
            mock.patch.object(
                mega_moe, "_sm120_flashinfer_enabled", return_value=flashinfer
            ),
        ):
            return mega_moe._get_effective_num_tokens(local)

    def test_effective_tokens_use_the_cp_share_under_prefill_cp(self):
        # DSA prefill CP4 with a 16K chunk: the DP-synced count is the whole
        # chunk, each CP rank holds 4096 tokens. Sizing the launch to 16384
        # broke the SM120 routed cap of 8192 tokens per rank.
        self.assertEqual(self._effective(4096, [16384], cp_size=4), 4096)
        # Uneven round-robin shares: the launch covers the largest share.
        self.assertEqual(self._effective(4097, [16385], cp_size=4), 4097)
        self.assertEqual(self._effective(4096, [16385], cp_size=4), 4097)

    def test_effective_tokens_without_cp_keep_the_dp_max(self):
        self.assertEqual(self._effective(3000, [6000, 3000], cp_size=1), 6000)
        self.assertEqual(self._effective(3000, None, cp_size=1), 3000)

    def test_flashinfer_bucket_uses_the_cp_share_under_prefill_cp(self):
        self.assertEqual(
            self._effective(2048, [8192], cp_size=4, flashinfer=True), 2048
        )
        self.assertEqual(
            self._effective(2048, [8192], cp_size=1, flashinfer=True), 8192
        )
        with self.assertRaises(ValueError):
            self._effective(2049, [8192], cp_size=4, flashinfer=True)

    def test_prefill_cp_size_defaults_to_one_without_cp_state(self):
        with mock.patch.object(
            mega_moe, "is_dsa_enable_prefill_cp", side_effect=RuntimeError
        ):
            self.assertEqual(mega_moe._get_prefill_cp_size_or_one(), 1)
        with mock.patch.object(
            mega_moe, "is_dsa_enable_prefill_cp", return_value=False
        ):
            self.assertEqual(mega_moe._get_prefill_cp_size_or_one(), 1)
        with (
            mock.patch.object(mega_moe, "is_dsa_enable_prefill_cp", return_value=True),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(attn_cp_size=4),
            ),
        ):
            self.assertEqual(mega_moe._get_prefill_cp_size_or_one(), 4)

    def test_sm120_scale_layout_interleaves_gate_up(self):
        scales = (
            torch.arange(2 * 32, dtype=torch.float32)
            .reshape(2, 32, 1)
            .expand(-1, -1, 4)
            .contiguous()
        )
        captured = {}

        def transform(value, **kwargs):
            captured["value"] = value.clone()
            self.assertEqual(kwargs["recipe"], (1, 32))
            return value[..., :1].to(torch.int32)

        fake_deep_gemm = SimpleNamespace(
            transform_sf_into_required_layout=transform,
        )
        with mock.patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}):
            result = mega_moe._transform_sm120_weight_scales(
                scales,
                mn=32,
                k=128,
                num_groups=2,
                interleave_gate_up=True,
            )

        expected_rows = list(range(8)) + list(range(16, 24))
        expected_rows += list(range(8, 16)) + list(range(24, 32))
        self.assertEqual(captured["value"][0, :, 0].tolist(), expected_rows)
        self.assertEqual(result.shape, (2, 1, 32))
        self.assertTrue(result.is_contiguous())

    def test_sm120_session_workspace_are_reused(self):
        calls = []

        class Session:
            def __init__(self, group, device):
                calls.append(("session", group, device))

        class Workspace:
            def __init__(self, **kwargs):
                calls.append(("workspace", kwargs))

        fake_deep_gemm = SimpleNamespace(
            SM120RoutedMoESession=Session,
            SM120RoutedMoEWorkspace=Workspace,
        )
        group = mock.Mock()
        group.size.return_value = 4
        mega_moe._SM120_ROUTED_MOE_STATE.clear()
        with (
            mock.patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}),
            mock.patch.object(torch.cuda, "current_device", return_value=2),
            mock.patch.object(torch.distributed, "barrier") as barrier,
        ):
            first = mega_moe._get_sm120_routed_moe_state(group)
            second = mega_moe._get_sm120_routed_moe_state(group)

        self.assertIs(first, second)
        self.assertEqual(len(calls), 2)
        barrier.assert_called_once_with(group=group, device_ids=[2])

    def test_sm120_run_aligns_ep_launch(self):
        hidden_states = torch.ones((1, 4), dtype=torch.bfloat16)
        topk_ids = torch.zeros((1, 2), dtype=torch.int64)
        topk_weights = torch.ones((1, 2), dtype=torch.float32)
        experts = SimpleNamespace(
            mega_l1_weights=object(),
            mega_l2_weights=object(),
        )
        moe = SimpleNamespace(
            config=SimpleNamespace(num_experts_per_tok=2),
            experts=experts,
        )
        output = torch.full((32, 4), 2, dtype=torch.bfloat16)
        events = []

        def launch(*args):
            events.append("launch")
            return output

        fake_deep_gemm = SimpleNamespace(
            fp8_fp4_routed_moe_sm120=mock.Mock(side_effect=launch),
        )
        group = SimpleNamespace(device_group=object())

        with (
            mock.patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}),
            mock.patch(
                "sglang.kernels.ops.quantization.fp8_kernel."
                "sglang_per_token_group_quant_fp8",
                return_value=(
                    torch.ones((32, 4), dtype=torch.uint8),
                    torch.ones((32, 1), dtype=torch.int32),
                ),
            ) as quantize,
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(moe_ep_group=group),
            ),
            mock.patch.object(
                mega_moe, "_sm120_flashinfer_enabled", return_value=False
            ),
            mock.patch.object(
                mega_moe,
                "_get_sm120_routed_moe_state",
                return_value=(object(), object()),
            ),
            mock.patch.object(
                torch.cuda,
                "synchronize",
                side_effect=lambda *_: events.append("synchronize"),
            ) as synchronize,
            mock.patch.object(
                torch.distributed,
                "barrier",
                side_effect=lambda **_: events.append("barrier"),
            ) as barrier,
        ):
            result = mega_moe._run_sm120_routed(
                moe, hidden_states, topk_ids, topk_weights, 32
            )

        self.assertTrue(torch.equal(result, output[:1]))
        self.assertEqual(quantize.call_args.args[0].shape, (32, 4))
        launch = fake_deep_gemm.fp8_fp4_routed_moe_sm120.call_args.args
        self.assertEqual(launch[4].shape, (32, 2))
        self.assertTrue(torch.equal(launch[4][0], topk_ids[0]))
        self.assertTrue(torch.all(launch[4][1:] == -1))
        self.assertTrue(torch.all(launch[5][1:] == 0))
        self.assertEqual(
            synchronize.call_args_list,
            [mock.call(hidden_states.device)],
        )
        barrier.assert_called_once_with(
            group=group.device_group,
            device_ids=[hidden_states.device.index],
        )
        self.assertEqual(events, ["barrier", "synchronize", "launch"])


if __name__ == "__main__":
    unittest.main()
