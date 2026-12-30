from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import import_roots  # noqa: E402
import_roots.install()

from ts_transformer.tests.support import (  # noqa: E402,F401
    test_airports_have_no_terrain,
    test_airports_have_synthetic_finals,
)
