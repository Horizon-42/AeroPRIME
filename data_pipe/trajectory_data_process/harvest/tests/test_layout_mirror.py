"""`data_roots`' harvest manifest paths are the harvest's own (a root module imports no lane, so they restate it)."""

from pathlib import Path

import data_roots
from trajectory_data_process.harvest import arrivals
from trajectory_data_process.harvest.store import HarvestPaths


def test_the_manifest_paths_of_data_roots_are_the_harvests(tmp_path: Path) -> None:
    paths = HarvestPaths(tmp_path, "KRDU")
    assert data_roots.tracks_manifest_path("KRDU", tmp_path) == paths.manifest
    assert data_roots.arrival_manifest_path("KRDU", tmp_path) == arrivals.arrival_manifest_path(paths)
