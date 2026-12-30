"""The backend's paths and names, defined once (audit D4, 2026-11-04); importing this module puts the repository's
trees on ``sys.path`` (`install_import_paths`)."""

from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
#: An airport as the frontend's directories name it (upper case, as the page sends it); a request's airport is a path
#: segment, so anything else is refused, never normalised.
AIRPORT_CODE = re.compile(r"[A-Z0-9]{3,4}")
TRAJECTORY_OPTIMIZATION_DIR = REPO_ROOT / "optimization"
AEROVIZ_PYTHON_DIR = REPO_ROOT / "apps" / "frontend" / "python"


def install_import_paths() -> None:
    """The repository's lanes (`import_roots`), then the optimizer's and the frontend tooling's directories."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import import_roots

    import_roots.install()
    for path in (TRAJECTORY_OPTIMIZATION_DIR, AEROVIZ_PYTHON_DIR):
        path_text = str(path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)


install_import_paths()
