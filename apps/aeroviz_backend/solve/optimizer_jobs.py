"""The optimizer's solves of the Solve view (`docs/apps/frontend/38-solve-view.md` §3.4): one job at a time, each a process
of its own (`optimizer_job.py`: casadi is not thread-safe, and a solve takes minutes). Stdlib only.

A job runs under ``nice 10`` with one solver thread (`OMP_NUM_THREADS` and the other pools at 1), in a session of its
own, so a cancel stops its children too. Its directory holds ``spec.json``, ``job.log``, ``progress.json`` and, last,
``state.json``. A job's state is ``running``, ``done`` (with the answer), ``failed`` (with the reason: the job's own, or
its exit code when it wrote none) or ``cancelled``. The process is held unreaped until its end is seen, so its group is
signalled only while it is this job's; the service's lock keeps a status from reaping it between a cancel's look and
its signal. The newest `KEPT_JOBS` directories are kept; stopping the backend cancels a running job and removes them.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from aeroviz_backend.parent_watch import BACKEND_PID_ENV
from aeroviz_backend.paths import REPO_ROOT
import import_roots  # noqa: E402  (`aeroviz_backend.paths` put the repository's root on the path)
from aeroviz_backend.http_errors import Conflict, NotFound

RUNNING, DONE, FAILED, CANCELLED = "running", "done", "failed", "cancelled"
KEPT_JOBS = 5
#: The thread pools a job pins to one thread (a MIRROR of `scenario_batch.SOLVER_THREAD_ENV`: no optimizer import here).
SOLVER_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS")
#: How long a cancelled job has to stop before it is killed.
STOP_GRACE_S = 5.0


class JobBusy(Conflict):
    """A job runs already (a 409)."""


class UnknownJob(NotFound):
    """No job of that id (a 404)."""


class _Job:
    def __init__(self, job_id: str, directory: Path, process: subprocess.Popen) -> None:
        self.id, self.directory, self.process = job_id, directory, process
        self.cancelled = False

    def status(self) -> dict[str, Any]:
        """The job's state (module docstring); a running job's progress."""
        code = self.process.poll()
        progress_file = self.directory / "progress.json"
        progress = json.loads(progress_file.read_text(encoding="utf-8")) if progress_file.exists() else None
        if self.cancelled:
            return {"id": self.id, "state": CANCELLED, "progress": progress, "error": None}
        if code is None:
            return {"id": self.id, "state": RUNNING, "progress": progress, "error": None}
        state_file = self.directory / "state.json"
        if not state_file.exists():
            return {"id": self.id, "state": FAILED, "progress": progress,
                    "error": f"the job stopped without an answer (exit code {code}); see {self.directory / 'job.log'}"}
        record = json.loads(state_file.read_text(encoding="utf-8"))
        return {"id": self.id, "progress": progress, "error": None, **record}

    def stop(self) -> None:
        """Stop the job's process group (SIGTERM, SIGKILL after `STOP_GRACE_S`), while its process is unreaped."""
        if self.process.poll() is not None:
            return
        self.cancelled = True
        os.killpg(self.process.pid, signal.SIGTERM)
        try:
            self.process.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()




class OptimizerJobs:
    """The jobs of one backend (module docstring). ``root``: where the job directories go (by default a new
    temporary directory, made at the first job: a backend that runs none leaves nothing in /tmp); ``command`` builds a job's command from its spec and output paths (tests give their own)."""

    def __init__(self, root: Path | None = None,
                 command: Callable[[Path, Path], list[str]] | None = None) -> None:
        self._root = root
        self.command = command or (lambda spec, out: [sys.executable, "-m", "aeroviz_backend.solve.optimizer_job",
                                                      "--spec", str(spec), "--out", str(out)])
        self.jobs: dict[str, _Job] = {}
        self.counter = itertools.count(1)
        self.lock = threading.Lock()

    @property
    def root(self) -> Path | None:
        """Where the job directories are (None before the first job, when no root was given)."""
        return self._root

    def start(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Start a job for ``spec`` (`engine.Line.optimizer_scene`'s answer); refused while another runs."""
        with self.lock:
            running = [j for j in self.jobs.values() if j.process.poll() is None]
            if running:
                raise JobBusy(f"the optimizer is busy with job {running[0].id}; cancel it or wait for it")
            self._prune()
            job_id = f"job-{next(self.counter)}"
            if self._root is None:
                self._root = Path(tempfile.mkdtemp(prefix="aeroviz-solve-jobs-"))
            directory = self._root / job_id
            directory.mkdir(parents=True)
            spec_path = directory / "spec.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            # the job watches this process and ends with it (`parent_watch`, B2)
            env = {**import_roots.child_env(), **{name: "1" for name in SOLVER_THREAD_ENV}, BACKEND_PID_ENV: str(os.getpid())}
            with (directory / "job.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(self.command(spec_path, directory), stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, cwd=str(REPO_ROOT), env=env,
                                           start_new_session=True)
            self.jobs[job_id] = _Job(job_id, directory, process)
            return {"jobId": job_id}

    def status(self, job_id: str) -> dict[str, Any]:
        with self.lock:                    # one thread reaps a job's process at a time (`stop` signals while unreaped)
            return self._job(job_id).status()

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self._job(job_id)
            job.stop()
            return job.status()

    def close(self) -> None:
        """Cancel a running job and remove the jobs' directory (the backend stops)."""
        with self.lock:
            for job in list(self.jobs.values()):
                job.stop()
            if self._root is not None:
                shutil.rmtree(self._root, ignore_errors=True)

    def _job(self, job_id: str) -> _Job:
        if job_id not in self.jobs:
            raise UnknownJob(f"no optimizer job {job_id!r}")
        return self.jobs[job_id]

    def _prune(self) -> None:
        """Keep the newest `KEPT_JOBS` − 1 finished jobs (a new one is about to start)."""
        finished = [j for j in self.jobs.values() if j.process.poll() is not None]
        for job in finished[: max(len(finished) - (KEPT_JOBS - 1), 0)]:
            shutil.rmtree(job.directory)
            del self.jobs[job.id]
