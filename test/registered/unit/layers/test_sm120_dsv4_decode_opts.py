"""CPU unit tests for SM120 DeepSeek-V4.1 decode optimizations."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.kernels.ops.moe.humming_scatter_idx import (  # noqa: E402
    build_humming_scatter_idx,
)
from sglang.srt.distributed.device_communicators.b12x_twoshot import (  # noqa: E402
    B12XTwoShotHandle,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.attention.dsv4.b12x_wo_proj import (  # noqa: E402
    b12x_wo_proj_enabled,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (  # noqa: E402
    BlockIds,
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (  # noqa: E402
    DeepGEMMDecodeData,
)
from sglang.srt.layers.logits_processor import (  # noqa: E402
    can_use_sm120_target_fp8_lm_head,
    fp8_quant_per_row,
    prequantize_fp8_lm_head,
)
from sglang.srt.layers.moe.moe_runner import humming  # noqa: E402
from sglang.srt.layers.quantization.fp8 import Fp8Config  # noqa: E402
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE  # noqa: E402


def test_humming_estimate_local_valid_shape_m_ep_scaling(monkeypatch):
    runner = object.__new__(humming.HummingRunnerCore)
    runner.num_experts = 32
    runner.global_num_experts = 256
    topk_ids = torch.zeros((64, 8), dtype=torch.int32)

    # Non-SM120 keeps default unscaled behavior.
    monkeypatch.setattr(
        humming, "get_platform", lambda: SimpleNamespace(is_sm120=False)
    )
    assert runner.estimate_local_valid_shape_m(topk_ids) == 512

    # SM120 scales global token-expert pairs to local EP experts.
    monkeypatch.setattr(
        humming, "get_platform", lambda: SimpleNamespace(is_sm120=True)
    )
    assert runner.estimate_local_valid_shape_m(topk_ids) == 64
    assert runner.estimate_local_valid_shape_m(topk_ids, expected_m=4) == 128

    tiny = torch.zeros((1, 1), dtype=torch.int32)
    assert runner.estimate_local_valid_shape_m(tiny) == 1

    # Non-EP and legacy mocks without global_num_experts return full nelement.
    runner.global_num_experts = 32
    assert runner.estimate_local_valid_shape_m(topk_ids) == 512
    del runner.global_num_experts
    assert runner.estimate_local_valid_shape_m(topk_ids) == 512


def test_humming_build_scatter_idx_matches_reference():
    topk_ids = torch.tensor(
        [[0, 31, 32, -1], [5, 100, 1, 0]],
        dtype=torch.int32,
    )
    out = build_humming_scatter_idx(topk_ids, num_experts=32)
    expected = torch.tensor(
        [[0], [1], [-1], [-1], [4], [-1], [6], [7]], dtype=torch.int32
    )
    assert out.dtype == torch.int32
    assert torch.equal(out, expected)

    empty = torch.empty((0, 8), dtype=torch.int32)
    out_empty = build_humming_scatter_idx(empty, num_experts=32)
    assert out_empty.shape == (0, 1)
    assert out_empty.dtype == torch.int32


def test_b12x_twoshot_paired_layout_and_deterministic_guard(monkeypatch):
    handle = object.__new__(B12XTwoShotHandle)
    handle.paired_enabled = True
    handle._paired_active = False
    handle.row_elems = 5120
    handle.max_rows_per_rank = 128
    handle.two_island_min_rows = 96
    handle.ts4 = object()

    with handle.paired_layout(True):
        assert handle._paired_active is True
        with handle.paired_layout(True):
            assert handle._paired_active is True
        assert handle._paired_active is True
    assert handle._paired_active is False

    with pytest.raises(RuntimeError):
        with handle.paired_layout(True):
            assert handle._paired_active is True
            raise RuntimeError("boom")
    assert handle._paired_active is False

    # GroupCoordinator._get_b12x_twoshot must reject deterministic inference
    # even when SGLANG_USE_1STAGE_ALLREDUCE=0 is explicitly set.
    group = object.__new__(GroupCoordinator)
    group._b12x_twoshot_handle = handle
    fake_tensor = SimpleNamespace(
        dtype=torch.bfloat16, ndim=2, shape=(16, 5120), is_cuda=True
    )
    with (
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True),
        envs.SGLANG_USE_1STAGE_ALLREDUCE.override(False),
    ):
        assert group._get_b12x_twoshot(fake_tensor) is None
    with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False):
        assert group._get_b12x_twoshot(fake_tensor) is handle


def test_b12x_wo_proj_enabled_checks_geometry(monkeypatch):
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsv4.b12x_wo_proj.get_platform",
        lambda: SimpleNamespace(is_sm120=True),
    )
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsv4.b12x_wo_proj.get_parallel",
        lambda: SimpleNamespace(attn_tp_size=1),
    )
    qcfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[32, 32])
    valid_cfg = SimpleNamespace(
        o_groups=8, o_lora_rank=1024, head_dim=512, hidden_size=5120
    )
    bad_hidden_cfg = SimpleNamespace(
        o_groups=8, o_lora_rank=1024, head_dim=512, hidden_size=7168
    )

    with envs.SGLANG_OPT_SM120_B12X_WO_PROJ.override(False):
        assert b12x_wo_proj_enabled(qcfg, valid_cfg) is False
    with envs.SGLANG_OPT_SM120_B12X_WO_PROJ.override(True):
        assert b12x_wo_proj_enabled(qcfg, valid_cfg) is True
        assert b12x_wo_proj_enabled(qcfg, bad_hidden_cfg) is False
        assert b12x_wo_proj_enabled(qcfg, None) is False


def test_dense_blocks_gather_paged_indices_from_raw():
    page_table = torch.tensor([[10, 20, 30], [7, 8, 9]], dtype=torch.int32)
    raw = torch.tensor([[0, 5, 11, -1], [4, -1, 9, 3]], dtype=torch.int64)
    out = DenseBlocksBackend._gather_paged_indices_from_raw(
        raw, page_table, compressed_page_size=4
    )
    expected = torch.tensor(
        [
            [10 * 4 + 0, 20 * 4 + 1, 30 * 4 + 3, -1],
            [8 * 4 + 0, -1, 9 * 4 + 1, 7 * 4 + 3],
        ],
        dtype=torch.int32,
    )
    assert out.dtype == torch.int32
    assert torch.equal(out, expected)


def test_prequantize_fp8_lm_head_caches_and_guards_weight_updates(monkeypatch):
    torch.manual_seed(0)
    lm_head = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    w_fp8, w_scale_t = prequantize_fp8_lm_head(lm_head)
    assert w_fp8.shape == (16, 32)
    assert w_fp8.dtype == torch.float8_e4m3fn
    assert w_scale_t.shape == (1, 16)
    assert w_scale_t.is_contiguous()
    assert lm_head._fp8_weight_cache is w_fp8
    assert lm_head._fp8_wscale_t_cache is w_scale_t
    assert isinstance(getattr(lm_head, "_direct_weight_update_error", None), str)

    ref_fp8, ref_scale = fp8_quant_per_row(lm_head.weight)
    assert torch.equal(w_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(w_scale_t, ref_scale.t())

    # Target FP8 gate must reject non-SM120 and deterministic mode.
    with envs.SGLANG_OPT_SM120_TARGET_FP8_LM_HEAD.override(True):
        with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
            assert can_use_sm120_target_fp8_lm_head(lm_head) is False


def test_deepseek_v2_moe_skip_shared_experts_dual_stream_gate(monkeypatch):
    moe = object.__new__(DeepseekV2MoE)
    moe.ep_size = 1
    moe._enable_a2a_moe = False
    moe.alt_stream = object()
    moe.num_fused_shared_experts = 0
    moe.is_hash = False
    moe.gate = SimpleNamespace(e_score_correction_bias_vl=None)
    moe._can_dual_stream_graph = lambda _x: False
    moe.forward_normal_dual_stream = MagicMock(return_value="dual_out")
    moe.forward_normal = MagicMock(return_value="normal_out")

    monkeypatch.setattr(
        "sglang.srt.layers.moe.flashinfer_moe_ep.fi_moe_ep_overlay_enabled",
        lambda: False,
    )
    monkeypatch.setattr(
        "sglang.srt.layers.moe.gluon_backend.should_use_gluon_moe",
        lambda _moe: False,
    )
    monkeypatch.setattr(
        "sglang.srt.layers.moe.mega_moe.should_use_mega_moe",
        lambda _moe, _x: False,
    )
    monkeypatch.setattr("sglang.srt.models.deepseek_v2.get_is_capture_mode", lambda: True)
    monkeypatch.setattr(
        "sglang.srt.models.deepseek_v2.is_in_breakable_cuda_graph", lambda: False
    )

    x = torch.randn(4, 16)
    fwd_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: False),
        moe_num_token_non_padded=lambda: None,
    )

    # skip_shared_experts=True must bypass forward_normal_dual_stream.
    assert moe.forward(x, fwd_batch, skip_shared_experts=True) == "normal_out"
    moe.forward_normal_dual_stream.assert_not_called()
    moe.forward_normal.assert_called_once()
    assert moe.forward_normal.call_args.kwargs["skip_shared_experts"] is True

    # skip_shared_experts=False still enters forward_normal_dual_stream.
    assert moe.forward(x, fwd_batch, skip_shared_experts=False) == "dual_out"
    moe.forward_normal_dual_stream.assert_called_once()


def test_dense_blocks_sm120_consume_grouped_verify_rows(monkeypatch):
    """Speculative verify (rows_per_request > 1) must use flat row lengths and page table."""
    backend = object.__new__(DenseBlocksBackend)
    backend.token_to_kv_pool = None
    backend.block_size = 8
    backend.topk_blocks = 2

    # 2 requests x 3 draft tokens = 6 query rows.
    fake_data = DeepGEMMDecodeData(
        q_fp4=torch.zeros((6, 1, 4, 64), dtype=torch.int8),
        q_sf=torch.zeros((6, 1, 4), dtype=torch.int32),
        weights=torch.ones((6, 4), dtype=torch.float32),
        k_cache=torch.zeros((1, 1, 1, 68), dtype=torch.uint8),
    )
    seq_lens = torch.tensor([8, 9, 10, 11, 12, 13], dtype=torch.int32)
    page_table = torch.tensor(
        [
            [10, 11, 12, 13],
            [10, 11, 12, 13],
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [20, 21, 22, 23],
            [20, 21, 22, 23],
        ],
        dtype=torch.int32,
    )
    metadata = SimpleNamespace(
        rows_per_request=3,
        compressed_seq_lens=seq_lens,
        page_table=page_table,
        compressed_page_size=4,
        deep_gemm_indices=None,
        deep_gemm_metadata=object(),
        max_compressed_seq_len=16,
    )
    out_page_indices = torch.full((6, 4), -99, dtype=torch.int32)
    inputs = SimpleNamespace(
        paged_metadata=metadata,
        out_page_indices=out_page_indices,
    )
    published = BlockIds(
        blocks=torch.tensor([[0, 1]] * 6, dtype=torch.int32),
    )

    # Descending scores per column: valid positions 0, 1, 2, 3 win in every row.
    fake_logits = torch.arange(16, 0, -1, dtype=torch.float32).repeat(6, 1)
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks.get_deep_gemm_decode_data",
        lambda _inputs, _pool: fake_data,
    )
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks.deep_gemm_fp4_paged_mqa_logits",
        lambda q, k, w, lens, table, plan, max_len, indices=None: (
            assert_grouped_args(lens, table),
            fake_logits,
        )[1],
    )

    def assert_grouped_args(lens, table):
        assert lens.shape == (2, 3)
        assert table.shape == (2, 4)

    backend._sm120_deep_gemm_consume_decode(inputs, published)
    # Request 0 (rows 0..2) maps raw [0,1,2,3] -> page 10 -> [40,41,42,43];
    # Request 1 (rows 3..5) maps raw [0,1,2,3] -> page 20 -> [80,81,82,83].
    expected = torch.tensor(
        [
            [40, 41, 42, 43],
            [40, 41, 42, 43],
            [40, 41, 42, 43],
            [80, 81, 82, 83],
            [80, 81, 82, 83],
            [80, 81, 82, 83],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(out_page_indices.sort(dim=-1).values, expected)


def test_b12x_twoshot_init_peer_error_triggers_coordinated_close(monkeypatch):
    handle = object.__new__(B12XTwoShotHandle)
    handle.world_size = 2
    closed = []
    handle.close = lambda: closed.append(True)

    def fake_all_gather_object(out_list, local_msg, group=None):
        out_list[0] = local_msg
        out_list[1] = "RuntimeError: peer OOM"

    monkeypatch.setattr(
        "sglang.srt.distributed.device_communicators.b12x_twoshot.dist.all_gather_object",
        fake_all_gather_object,
    )
    with pytest.raises(RuntimeError, match="rank 1: RuntimeError: peer OOM"):
        handle._raise_if_any_rank_failed(cpu_group=object(), local_err=None)
    assert closed == [True]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
