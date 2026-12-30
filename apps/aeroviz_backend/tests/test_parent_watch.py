"""`parent_watch.exit_with_parent` (audit B2): a child of a backend killed without its cleanup ends too."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: a "backend" that starts a watching child, prints its pid, and waits to be killed
PARENT = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c",
    "import os, time; from aeroviz_backend.parent_watch import exit_with_parent; "
    "exit_with_parent(os.getppid()); print('watching', flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True)
assert child.stdout.readline().strip() == "watching"
print(child.pid, flush=True)
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as stat:   # a zombie (not yet reaped) has ended
            return stat.read().split()[2] != "Z"
    except FileNotFoundError:                                       # reaped in between
        return False


def test_a_child_ends_within_its_period_once_its_parent_is_killed():
    parent = subprocess.Popen([sys.executable, "-c", PARENT], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())                            # read once the child is watching
    assert _alive(child)
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    end = time.monotonic() + 5.0
    while _alive(child) and time.monotonic() < end:
        time.sleep(0.1)
    assert not _alive(child)


def test_a_child_whose_backend_died_before_its_watch_started_ends_at_once():
    """The backend's pid is handed to the child: a backend gone before the watch starts is seen at the first check."""
    code = subprocess.run([sys.executable, "-c", "import time; from aeroviz_backend.parent_watch import exit_with_parent; "
                           "exit_with_parent(1); time.sleep(60)"], cwd=ROOT, timeout=20).returncode
    assert code == 70
