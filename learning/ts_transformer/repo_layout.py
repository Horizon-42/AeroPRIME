"""Where this repository keeps things, resolved from the package's own location.

The ONE definition the experiment runners read (2026-09-10, review §4.5).
"""

from __future__ import annotations

from pathlib import Path

# the repository's path and state helpers are defined once below the lanes (`data_roots`); the learning lane's runners
# import them from here
from data_roots import HARVEST_ROOT, git_state, repo_relative, this_checkout  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[2]
TS_DIR = REPO_ROOT / "learning" / "ts_transformer"
CZML_SCRIPT = REPO_ROOT / "apps" / "frontend" / "python" / "build_scenario_comparison_czml.py"


def arrival_manifest_path(airport: str, harvest_root: Path = HARVEST_ROOT) -> Path:
    """The harvest's arrivals manifest for ``airport`` under ``harvest_root``."""
    return harvest_root / airport.upper() / "arrivals" / "manifest.json"


def tracks_manifest_path(airport: str, harvest_root: Path = HARVEST_ROOT) -> Path:
    """The harvest's tracks manifest (every outcome) for ``airport`` under ``harvest_root``."""
    return harvest_root / airport.upper() / "tracks" / "manifest.json"


def discover_k_airports(harvest_root: Path = HARVEST_ROOT) -> list[str]:
    """The K-airports with a harvested arrivals manifest under ``harvest_root``, sorted."""
    if not harvest_root.exists():
        return []
    return sorted(
        child.name.upper()
        for child in harvest_root.iterdir()
        if child.is_dir()
        and child.name.upper().startswith("K")
        and arrival_manifest_path(child.name, harvest_root).exists()
    )
