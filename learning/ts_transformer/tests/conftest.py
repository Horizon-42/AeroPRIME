"""Put the package's parent and the repository root on ``sys.path`` once, for every test here.

``ts_transformer`` is a regular package under ``learning/``; its modules are imported by
their qualified names (``ts_transformer.data.dataset``), so what goes on the path is
``learning/`` (with the other lanes, `import_roots.py`) — never ``ts_transformer/`` itself, which would make the flat names
importable beside the qualified ones and load every module twice. Older test files still
carry their own preamble doing the same; a new one does not need to.
"""

from __future__ import annotations

from pathlib import Path
import sys

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()


from ts_transformer.tests.support import (  # noqa: E402,F401
    test_airports_have_no_terrain,
    test_contracts_are_named,
    test_airports_have_synthetic_finals,
)
