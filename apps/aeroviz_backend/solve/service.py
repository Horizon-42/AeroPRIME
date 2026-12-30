"""The Solve view's service in the HTTP backend (`docs/apps/frontend/38-solve-view.md` §3): one worker process for each
model line (`worker.py`), started when the line is first opened, closed after it has been idle for
`IDLE_TIMEOUT_S` (a reaper thread looks every `REAP_EVERY_S`). Stdlib only: torch lives in the workers.

A line's state is ``closed``, ``opening``, ``ready`` or ``failed`` (with the reason; a worker that stopped is failed,
and opening the line starts a new one). A request to a line that is not
ready is answered `LineNotReady` (a 503 with its state): the page opens the line and waits for it. One request at a
time reaches a worker; a second waits for the first.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from aeroviz_backend.paths import REPO_ROOT
import import_roots  # noqa: E402  (`aeroviz_backend.paths` put the repository's root on the path)
from aeroviz_backend.solve.registry import REGISTRY, read_registry
from aeroviz_backend.http_errors import NotFound, NotReady, Refused

#: A worker idle this long is closed (its memory freed); reopening takes about 8 s (the worker's start, then 6 s of opening).
IDLE_TIMEOUT_S = float(os.environ.get("AEROVIZ_SOLVE_IDLE_TIMEOUT_S", "1800"))
#: How often the reaper looks for idle workers, at most.
REAP_EVERY_S = 60.0
CLOSED, OPENING, READY, FAILED = "closed", "opening", "ready", "failed"


class UnknownLine(NotFound):
    """No model line of that id."""

    def __init__(self, line: str) -> None:
        super().__init__(f"no model line {line!r}")


class LineNotReady(NotReady):
    """The line is not open yet (or failed to open): the answer carries its state (the page opens it and waits)."""

    def __init__(self, line: str, state: str, error: str | None) -> None:
        super().__init__(f"model line {line} is {state}" + (f": {error}" if error else ""), {"state": state})
        self.line, self.state, self.error = line, state, error


class WorkerFailed(RuntimeError):
    """The worker failed on a request it accepted (a 500)."""


class _Worker:
    """One line's worker process and its state."""

    def __init__(self, line: str, command: list[str], env: dict[str, str]) -> None:
        self.line, self.state, self.error = line, OPENING, None
        self.info: dict[str, Any] = {}
        self.lock = threading.Lock()
        self.used_s = time.monotonic()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
                                        text=True, encoding="utf-8", env=env, cwd=str(REPO_ROOT))
        threading.Thread(target=self._wait_ready, name=f"solve-open-{line}", daemon=True).start()

    def _wait_ready(self) -> None:
        first = self.process.stdout.readline()
        record = json.loads(first) if first else {"ready": False, "error": "the worker stopped while opening"}
        if record["ready"]:
            self.info, self.state = record, READY
        else:
            self.error, self.state = record["error"], FAILED
            self.close()

    def alive(self) -> bool:
        """Whether the process runs; a ready worker whose process stopped becomes failed."""
        code = self.process.poll()
        if code is not None and self.state == READY:
            self.state, self.error = FAILED, f"the worker stopped (exit code {code})"
        return code is None

    def ask(self, request: dict[str, Any]) -> Any:
        with self.lock:
            if not self.alive() or self.state != READY:
                raise LineNotReady(self.line, self.state, self.error)
            try:
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
                raw = self.process.stdout.readline()
            except (OSError, ValueError) as exc:          # a broken pipe, or a stream closed under us
                self.state, self.error = FAILED, f"the worker stopped ({type(exc).__name__})"
                raise WorkerFailed(f"the worker of line {self.line} stopped") from exc
            self.used_s = time.monotonic()
            if not raw:
                self.alive()
                self.state = FAILED
                self.error = self.error or "the worker stopped"
                raise WorkerFailed(f"the worker of line {self.line} stopped")
        record = json.loads(raw)
        if record["ok"]:
            return record["answer"]
        raise (Refused if record["refused"] else WorkerFailed)(record["error"])

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class SolveService:
    """The workers of the registry's lines (module docstring). ``command`` builds a worker's command for a line id
    (tests give their own)."""

    def __init__(self, registry: Path = REGISTRY, command: Callable[[str], list[str]] | None = None,
                 idle_timeout_s: float = IDLE_TIMEOUT_S) -> None:
        lines = read_registry(registry)
        self.entries = {e["id"]: e for e in lines}
        self.order = [e["id"] for e in lines]
        self.command = command or (lambda line: [sys.executable, "-m", "aeroviz_backend.solve.worker", "--line", line])
        self.idle_timeout_s = idle_timeout_s
        self.workers: dict[str, _Worker] = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._reap, name="solve-reaper", daemon=True).start()

    def _reap(self) -> None:
        while not self._stop.wait(min(REAP_EVERY_S, max(self.idle_timeout_s / 4.0, 0.05))):
            self._close_idle()

    def lines(self) -> dict[str, Any]:
        """Every line: its id, label and state (the first is the default)."""
        with self.lock:
            out = []
            for line in self.order:
                worker = self.workers.get(line)
                if worker is not None:
                    worker.alive()
                state = CLOSED if worker is None else worker.state
                out.append({"id": line, "label": self.entries[line]["label"], "state": state,
                            "error": None if worker is None else worker.error,
                            "airports": worker.info["airports"] if state == READY else []})
        return {"lines": out}

    def open(self, line: str) -> dict[str, Any]:
        """Start the line's worker unless it runs (a failed one is started again)."""
        if line not in self.entries:
            raise UnknownLine(line)
        with self.lock:
            worker = self.workers.get(line)
            if worker is not None:
                worker.alive()
            if worker is None or worker.state == FAILED:
                # The repo's own trees first, then the backend's own PYTHONPATH (a worktree's stack puts its geokit
                # there: the editable install is the main checkout's).
                env = {**import_roots.child_env(), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
                self.workers[line] = _Worker(line, self.command(line), env)
        return {"id": line, "state": self.workers[line].state}

    def ask(self, line: str, request: dict[str, Any]) -> Any:
        """The answer of the line's worker; `LineNotReady` unless the line is open."""
        if line not in self.entries:
            raise UnknownLine(line)
        with self.lock:
            worker = self.workers.get(line)
        if worker is None:
            raise LineNotReady(line, CLOSED, None)
        return worker.ask(request)

    def _close_idle(self) -> None:
        """Close every ready worker idle longer than the timeout. A worker answering a request is not idle; one that a
        request reaches after it was closed finds it closed (`LineNotReady`)."""
        now = time.monotonic()
        with self.lock:
            for line, worker in list(self.workers.items()):
                if worker.state != READY or now - worker.used_s <= self.idle_timeout_s:
                    continue
                if not worker.lock.acquire(blocking=False):
                    continue
                try:
                    worker.state = CLOSED
                    worker.close()
                    del self.workers[line]
                finally:
                    worker.lock.release()

    def close(self) -> None:
        self._stop.set()
        with self.lock:
            for worker in self.workers.values():
                worker.close()
            self.workers.clear()
