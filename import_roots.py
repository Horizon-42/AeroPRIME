"""Where Python imports this repository's packages from: the one definition.

The packages live in lane directories (`simulation/`, `data_pipe/`, `learning/`, `apps/`) and are imported by their
own names (``import evaluation``, ``from ts_transformer.autopilot import replay``), so the lane directories go on
``sys.path``. `geokit` is src-layout: its ``src/`` goes on the path, never ``simulation/`` alone for it.

`optimization/` is NOT a lane on the path here. Its modules are flat top-level names (``traffic``, ``procedure``,
``collocation``); the name ``traffic`` would hide the installed `traffic` library. Code that imports the optimizer puts
`OPTIMIZATION` on the path itself.

A script reaches this module by putting `REPO_ROOT` on ``sys.path`` first::

    sys.path.insert(0, str(REPO_ROOT))
    import import_roots
    import_roots.install()
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parent
#: The import roots, in the order they stand at the front of ``sys.path``.
LANES = (
    REPO_ROOT / "simulation" / "geokit" / "src",
    REPO_ROOT / "simulation",
    REPO_ROOT / "data_pipe",
    REPO_ROOT / "learning",
    REPO_ROOT / "apps",
)
#: The optimizer's directory: its modules are flat top-level names (see the module docstring).
OPTIMIZATION = REPO_ROOT / "optimization"


def child_env(environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """``environ`` with ``PYTHONPATH`` = `REPO_ROOT`, `LANES`, then its own entries: a child process started as
    ``python -m <package>`` imports this checkout's packages (the working directory no longer holds them)."""
    inherited = [p for p in environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    return {**environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), *map(str, LANES), *inherited])}


def install() -> None:
    """Put `LANES` at the front of ``sys.path`` (each once), in their order."""
    for path in reversed(LANES):
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)
