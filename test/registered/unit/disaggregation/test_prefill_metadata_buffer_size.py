import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue  # noqa: E402
from sglang.srt.disaggregation.utils import (  # noqa: E402
    ReqToMetadataIdxAllocator,
    compute_prefill_metadata_buffer_size,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = "SGLANG_DISAGG_PREFILL_MIN_METADATA_BUFFERS"


class TestPrefillMetadataBufferSize(CustomTestCase):
    def test_default_floor_applies_below_threshold(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV, None)
            self.assertEqual(compute_prefill_metadata_buffer_size(64), 1024)
            self.assertEqual(compute_prefill_metadata_buffer_size(512), 1024)

    def test_scales_above_floor(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV, None)
            self.assertEqual(compute_prefill_metadata_buffer_size(1024), 2048)

    def test_zero_restores_legacy_2x_sizing(self):
        with mock.patch.dict(os.environ, {ENV: "0"}):
            self.assertEqual(compute_prefill_metadata_buffer_size(64), 128)

    def test_custom_floor_override(self):
        with mock.patch.dict(os.environ, {ENV: "2048"}):
            self.assertEqual(compute_prefill_metadata_buffer_size(64), 2048)
            self.assertEqual(compute_prefill_metadata_buffer_size(1500), 3000)

    def test_negative_floor_raises(self):
        with mock.patch.dict(os.environ, {ENV: "-1"}):
            with self.assertRaises(ValueError):
                compute_prefill_metadata_buffer_size(64)

    def test_bootstrap_queue_admits_above_2x_max_running_requests(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV, None)
            size = compute_prefill_metadata_buffer_size(64)
            queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
            queue.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(size)

            # 256 concurrent requests exceed legacy 64 * 2 = 128, but all fit in
            # the 1024-slot floor without stalling in the FCFS bootstrap queue.
            reqs = [SimpleNamespace(metadata_buffer_index=-1) for _ in range(256)]
            for idx, req in enumerate(reqs):
                self.assertTrue(queue.ensure_metadata_buffer(req))
                self.assertEqual(req.metadata_buffer_index, idx)
            self.assertEqual(
                queue.req_to_metadata_buffer_idx_allocator.available_size(), 1024 - 256
            )


if __name__ == "__main__":
    unittest.main()
