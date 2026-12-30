import os
import threading
import time
import unittest
from unittest import mock

from aeroviz_backend import isolation_probes
from aeroviz_backend.isolated_backend import IsolatedRunner, SolverCrashError


def _wait_until(predicate, timeout=10.0, interval=0.05):
    """Poll predicate() until true or timeout; returns the final value."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    return predicate()


def _alive(pid):
    """Whether process ``pid`` runs (a zombie, not yet reaped, has ended)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as stat:
            return stat.read().split()[2] != "Z"
    except FileNotFoundError:
        return False


class TestIsolatedRunnerCalls(unittest.TestCase):
    """The core isolation contract: results round-trip, errors are distinguished
    from crashes, and a native abort is contained + self-healed."""

    def setUp(self):
        self.runner = IsolatedRunner("probe")

    def tearDown(self):
        self.runner.close()

    def test_runs_in_subprocess_and_returns_result(self):
        self.assertEqual(self.runner.run(isolation_probes.echo, 7), {"echoed": 7})

    def test_a_worker_watches_the_backend_and_ends_with_it(self):
        """B2 (2026-11-04): a worker of a backend killed without cleanup ran on alone."""
        self.assertIn("exit-with-parent", self.runner.run(isolation_probes.thread_names, None))

    def test_value_error_propagates_not_treated_as_crash(self):
        with self.assertRaises(ValueError):
            self.runner.run(isolation_probes.raise_value_error, None)

    def test_disabled_isolation_runs_in_process(self):
        sentinel = object()
        with mock.patch.dict(os.environ, {"AEROVIZ_ISOLATE_SOLVER": "0"}):
            # An un-picklable closure returning a local object proves the call ran
            # in-process (it could not have crossed a spawn boundary).
            result = self.runner.run(lambda payload: (sentinel, payload), 5)
        self.assertEqual(result, (sentinel, 5))


class TestWorkerLifecycle(unittest.TestCase):
    """ONE worker a runner: started by the first call, kept for the next, reclaimed once idle or closed — without
    leaking a process or a thread (audit D2, 2026-11-04: no sessions)."""

    def test_one_worker_is_kept_across_calls(self):
        runner = IsolatedRunner("probe")
        try:
            self.assertEqual(runner.run(isolation_probes.worker_pid, None),
                             runner.run(isolation_probes.worker_pid, None))
        finally:
            runner.close()

    def test_close_reclaims_the_worker_and_stops_the_watchdog(self):
        runner = IsolatedRunner("probe")
        pid = runner.run(isolation_probes.worker_pid, None)
        self.assertTrue(_alive(pid))
        runner.close()
        self.assertTrue(_wait_until(lambda: not _alive(pid)), "worker must be reclaimed after close")
        self.assertTrue(_wait_until(lambda: not any(t.name == "probe-idle-watchdog" for t in threading.enumerate())),
                        "idle watchdog thread must stop after close")

    def test_an_aborted_worker_is_replaced_by_the_next_call(self):
        runner = IsolatedRunner("probe")
        try:
            pid = runner.run(isolation_probes.worker_pid, None)
            with self.assertRaises(SolverCrashError):
                runner.run(isolation_probes.abort_worker, None)
            self.assertNotEqual(runner.run(isolation_probes.worker_pid, None), pid)
        finally:
            runner.close()

    def test_the_idle_watchdog_reclaims_the_worker_and_a_later_call_starts_another(self):
        runner = IsolatedRunner("probe", idle_timeout_s=0.3)
        pid = runner.run(isolation_probes.worker_pid, None)
        self.assertTrue(_wait_until(lambda: not _alive(pid), timeout=5.0), "idle watchdog must reclaim the worker")
        try:
            self.assertNotEqual(runner.run(isolation_probes.worker_pid, None), pid)
        finally:
            runner.close()


if __name__ == "__main__":
    unittest.main()
