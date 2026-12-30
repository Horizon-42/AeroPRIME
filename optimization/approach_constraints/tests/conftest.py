"""Put the repo root (for ``optimization`` and ``import_roots``) and the lanes on the path."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]  # repo root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()
