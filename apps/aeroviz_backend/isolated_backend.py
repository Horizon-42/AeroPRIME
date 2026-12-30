"""isolated_backend.py
=====================
Run the casadi-heavy backend call (the dynamics comparison) in a **worker subprocess**, so a *native* crash in casadi
cannot take down the HTTP server.

Why this exists
---------------
casadi aborts the **whole process** on certain inputs (a heap fault in a symbolic construction raises ``SIGABRT`` from
C++ ``abort()``). That is a process-level signal, **not** a Python exception — the ``try/except`` in ``http_server``
cannot catch it, so the entire backend would die.

Containment + self-healing
---------------------------
``IsolatedRunner`` submits the call to a worker process (``ProcessPoolExecutor(max_workers=1)``). If the worker aborts,
``Future.result()`` raises ``BrokenProcessPool``; the runner drops the dead worker and re-raises a clean
:class:`SolverCrashError` (a 500). The next request spawns a fresh worker.

Worker lifecycle
----------------
ONE worker a runner, started by its first call and kept (its casadi functions stay built) until it has been idle for
``AEROVIZ_WORKER_IDLE_TIMEOUT_S`` (default 600 s): a watchdog then reclaims it, and the next call starts another.
(Until 2026-11-04 the page opened and closed "sessions" that kept the worker; measured, a resident worker saved
~0.25 s a run, and a lost close left the count wrong — audit D2.) The worker watches the backend and ends with it
(`parent_watch`). ``close()`` (the backend stops) reclaims it at once.

Set ``AEROVIZ_ISOLATE_SOLVER=0`` to run in-process (useful when you *want* the native traceback).
"""

from __future__ import annotations

import concurrent.futures as _futures
import multiprocessing as _mp
import os
import threading
import time
from concurrent.futures.process import BrokenProcessPool

from aeroviz_backend.parent_watch import exit_with_parent
from typing import Any, Callable


def _isolation_enabled() -> bool:
    return os.environ.get("AEROVIZ_ISOLATE_SOLVER", "1") != "0"


def _default_idle_timeout_s() -> float:
    return float(os.environ.get("AEROVIZ_WORKER_IDLE_TIMEOUT_S", "600"))


class SolverCrashError(RuntimeError):
    """A solver worker died on a native abort (e.g. casadi SIGABRT). The request
    is lost, but the server stays up and the next request gets a fresh worker."""


class IsolatedRunner:
    """Owns one casadi worker subprocess (module docstring).

    A single worker (``max_workers=1``) is deliberate: runs are CPU-bound, so concurrency would not help throughput,
    and serial use keeps casadi's global state uncontended; runs are serialised.
    """

    def __init__(self, name: str, idle_timeout_s: float | None = None) -> None:
        self._name = name
        self._context = _mp.get_context("spawn")
        self._idle_timeout_s = (
            _default_idle_timeout_s() if idle_timeout_s is None else idle_timeout_s
        )
        # Check often enough to reclaim promptly, but never busy-spin.
        self._watchdog_interval_s = max(0.05, min(self._idle_timeout_s / 4.0, 30.0))

        self._state_lock = threading.RLock()  # guards the fields below
        self._solve_lock = threading.Lock()  # serialises runs -> one footprint
        self._executor: _futures.ProcessPoolExecutor | None = None
        self._last_used = 0.0  # time.monotonic() of the last run
        self._watchdog: threading.Thread | None = None
        self._watchdog_stop: threading.Event | None = None

    def run(self, func: Callable[[Any], Any], payload: Any) -> Any:
        if not _isolation_enabled():
            return func(payload)
        with self._solve_lock:
            with self._state_lock:
                self._last_used = time.monotonic()
                if self._executor is None:
                    self._executor = self._new_executor()
                    self._ensure_watchdog_locked()
                executor = self._executor
            try:
                return executor.submit(func, payload).result()
            except BrokenProcessPool as exc:
                # The worker aborted (native crash): drop it so the next call starts a fresh one (self-heal).
                with self._state_lock:
                    if executor is self._executor:
                        self._discard_executor_locked()
                raise SolverCrashError(
                    f"the {self._name} worker crashed (native solver abort); the "
                    "request was aborted but the backend is still running — retry it"
                ) from exc
            finally:
                with self._state_lock:
                    self._last_used = time.monotonic()

    def close(self) -> None:
        """Reclaim the worker now (the backend stops)."""
        with self._state_lock:
            self._discard_executor_locked()

    # ── internals ─────────────────────────────────────────────────────────────

    def _new_executor(self) -> _futures.ProcessPoolExecutor:
        return _futures.ProcessPoolExecutor(max_workers=1, mp_context=self._context,
                                             initializer=exit_with_parent, initargs=(os.getpid(),))

    def _discard_executor_locked(self) -> None:
        # Non-blocking shutdown: an idle worker exits promptly; a worker still
        # finishing a run exits when that run returns. Either way memory is
        # reclaimed without blocking the caller.
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self._stop_watchdog_locked()

    def _ensure_watchdog_locked(self) -> None:
        if self._watchdog is None:
            self._watchdog_stop = threading.Event()
            self._watchdog = threading.Thread(
                target=self._watch,
                args=(self._watchdog_stop,),
                name=f"{self._name}-idle-watchdog",
                daemon=True,
            )
            self._watchdog.start()

    def _stop_watchdog_locked(self) -> None:
        if self._watchdog_stop is not None:
            self._watchdog_stop.set()
        self._watchdog = None
        self._watchdog_stop = None

    def _watch(self, stop: threading.Event) -> None:
        while not stop.wait(self._watchdog_interval_s):
            with self._state_lock:
                if stop.is_set():
                    return
                if self._executor is None:
                    self._stop_watchdog_locked()
                    return
                idle_for = time.monotonic() - self._last_used
                if idle_for > self._idle_timeout_s:
                    # idle: reclaim the worker; the watchdog stops itself inside _discard_executor_locked
                    self._discard_executor_locked()
                    return


# ── Worker entry point ────────────────────────────────────────────────────────
# Module-level (so the 'spawn' start method can pickle it by reference); one backend per worker process.

_WORKER_COMPARISON: Any = None


def _worker_compare(payload: Any) -> Any:
    global _WORKER_COMPARISON
    if _WORKER_COMPARISON is None:
        from aeroviz_backend.dynamics_comparison_backend import DynamicsComparisonBackend

        _WORKER_COMPARISON = DynamicsComparisonBackend()
    return _WORKER_COMPARISON.run(payload)


class IsolatedDynamicsComparisonBackend:
    """The comparison's run in the worker; its history (numpy and file IO only) in-process, on the same directory."""

    def __init__(self) -> None:
        from aeroviz_backend.dynamics_comparison_backend import DynamicsComparisonBackend

        self._runner = IsolatedRunner("dynamics-comparison")
        self._inprocess = DynamicsComparisonBackend()

    def run(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._runner.run(_worker_compare, payload)

    def close(self) -> None:
        self._runner.close()

    def history_count(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._inprocess.history_count(payload)

    def average(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._inprocess.average(payload)

    def clear(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._inprocess.clear(payload)
