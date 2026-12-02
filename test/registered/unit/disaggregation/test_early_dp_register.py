import os
import queue
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation import early_dp_register
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers import io_struct
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    LoadBalanceMethod,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = "SGLANG_PREFILL_EARLY_DP_REGISTER"


def _register() -> early_dp_register.EarlyDpRegister:
    """An instance without its posting thread."""
    reg = early_dp_register.EarlyDpRegister.__new__(early_dp_register.EarlyDpRegister)
    reg.port = 30001
    reg.q = queue.Queue()
    return reg


def _req(room=7, host="10.0.0.1", routed_dp_rank=None):
    return SimpleNamespace(
        bootstrap_room=room, bootstrap_host=host, routed_dp_rank=routed_dp_rank
    )


class TestEarlyDpRegister(CustomTestCase):
    def _make(self, env, mode):
        disagg = SimpleNamespace(
            disaggregation_mode=mode, disaggregation_bootstrap_port=30001
        )
        with (
            mock.patch.dict(os.environ, env),
            mock.patch("sglang.srt.runtime_context.get_disagg", lambda: disagg),
            mock.patch.object(
                early_dp_register, "EarlyDpRegister", lambda port: ("reg", port)
            ),
        ):
            return early_dp_register.make()

    def test_off_unless_set_on_a_prefill(self):
        os.environ.pop(ENV, None)
        self.assertIsNone(self._make({}, "prefill"))
        self.assertIsNone(self._make({ENV: "1"}, "decode"))
        self.assertIsNone(self._make({ENV: "1"}, "null"))
        self.assertEqual(self._make({ENV: "1"}, "prefill"), ("reg", 30001))

    def test_put_skips_requests_without_a_bootstrap(self):
        reg = _register()
        reg.put(_req(room=None), 1)
        reg.put(_req(host=None), 1)
        reg.put(_req(host=FAKE_BOOTSTRAP_HOST), 1)
        self.assertTrue(reg.q.empty())
        reg.put(_req(), 2)
        self.assertEqual(
            reg.q.get_nowait(), ("http://10.0.0.1:30001/register_dp_rank", 7, 2)
        )


class TestControllerRegistersAtDispatch(CustomTestCase):
    def _controller(self):
        ctl = DataParallelController.__new__(DataParallelController)
        ctl.workers = [MagicMock(name=f"worker_{i}") for i in range(4)]
        ctl._active_workers = list(range(4))
        ctl.load_balance_method = LoadBalanceMethod.ROUND_ROBIN
        ctl.round_robin_counter = 0
        ctl.early_dp_register = MagicMock()
        return ctl

    def test_default_is_off(self):
        self.assertIsNone(DataParallelController.early_dp_register)

    # SimpleNamespace requests reach worker.send_pyobj with the pickle codec only.
    @mock.patch.object(io_struct, "_USE_PICKLE_IPC", True)
    def test_round_robin_and_routed_rank(self):
        ctl = self._controller()
        first, second, routed = _req(room=1), _req(room=2), _req(3, routed_dp_rank=3)
        ctl.round_robin_scheduler(first)
        ctl.round_robin_scheduler(second)
        ctl.round_robin_scheduler(routed)
        self.assertEqual(
            ctl.early_dp_register.put.call_args_list,
            [mock.call(first, 0), mock.call(second, 1), mock.call(routed, 3)],
        )
        ctl.workers[3].send_pyobj.assert_called_once()


if __name__ == "__main__":
    unittest.main()
