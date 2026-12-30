#!/usr/bin/env python
"""The ts_transformer experiment runners: `python learning/run_ts.py <name> [args]`, `--list` for the names.

The runners live in `learning/ts_transformer/experiments/` (review §4.5); this is the
door to them, and it puts the repository's lanes (`import_roots.py`) on the path.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()

from ts_transformer.experiments.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
