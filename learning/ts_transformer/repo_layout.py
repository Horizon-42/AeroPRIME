"""Where this repository keeps things, resolved from the package's own location.

The ONE definition the experiment runners read (2026-09-10, review §4.5).
"""

from __future__ import annotations

from pathlib import Path

# the repository's path and state helpers are defined once below the lanes (`data_roots`); the learning lane's runners
# import them from here
from data_roots import (  # noqa: F401
    HARVEST_ROOT, arrival_manifest_path, discover_k_airports, git_state, repo_relative, this_checkout,
    tracks_manifest_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TS_DIR = REPO_ROOT / "learning" / "ts_transformer"
