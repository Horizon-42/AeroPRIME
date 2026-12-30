"""The backend's paths and names, defined once (audit D4, 2026-11-04); importing this module puts the repository's
trees on ``sys.path`` (`install_import_paths`)."""

from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
#: An airport as the frontend's directories name it (upper case, as the page sends it); a request's airport is a path
#: segment, so anything else is refused, never normalised.
AIRPORT_CODE = re.compile(r"[A-Z0-9]{3,4}")


def install_import_paths() -> None:
    """The repository root (for the `optimization` package), then its lanes (`import_roots`)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import import_roots

    import_roots.install()


install_import_paths()
