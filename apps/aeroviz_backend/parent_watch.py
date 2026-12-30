"""A child process of the backend ends when the backend does (audit B2, 2026-11-04).

A casadi worker (`isolated_backend`) and a Solve optimizer job (`solve/optimizer_job`) ran on alone after the backend
died without its own cleanup (SIGKILL, the OOM killer): the worker never saw its pipe close, the job ran for minutes at
nice 10. ``PR_SET_PDEATHSIG`` cannot replace this: it fires when the THREAD that started the child ends, and a request
thread ends with its request. So the child watches its parent process: the backend hands it its own pid, and a thread
checks every `PERIOD_S` whether the child's parent is still that process, and ends the child with `EXIT_CODE` when not
(also at once, when the backend died before the watch started).
"""

from __future__ import annotations

import os
import threading
import time

#: How often the parent is checked (s): a child outlives a killed backend by at most this.
PERIOD_S = 1.0
#: The exit code of a child whose parent ended.
EXIT_CODE = 70
#: The environment variable a Solve optimizer job reads the backend's pid from (`optimizer_jobs` sets it, the job's main
#: reads it): here, stdlib only, so the job's main imports nothing that changes its own ``sys.path``.
BACKEND_PID_ENV = "AEROVIZ_BACKEND_PID"


def exit_with_parent(parent: int) -> None:
    """Start the watch (a daemon thread) in this process, whose parent is the process ``parent`` (the backend's pid)."""

    def watch() -> None:
        while True:
            if os.getppid() != parent:
                os._exit(EXIT_CODE)       # no cleanup to run: the parent that would read the result is gone
            time.sleep(PERIOD_S)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()
