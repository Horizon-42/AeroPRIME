"""The rename table of the data move (`data_roots.renamed`, the user 2026-11-11): every old place reads as its new one."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from data_roots import LINKED_TREES, renamed


@pytest.mark.parametrize(("old", "new"), [
    ("4dTrajectory/outputs/POOLED/multi/x/campaign.json", "outputs/learning/POOLED/multi/x/campaign.json"),
    ("4dTrajectory/outputs/POOLED", "outputs/learning/POOLED"),
    ("4dTrajectory/outputs/KRDU/ts_pred_pooled_x_val/summary.json", "outputs/learning/KRDU/ts_pred_pooled_x_val/summary.json"),
    ("4dTrajectory/outputs/KSJC/experiments/a/b.pt", "outputs/learning/KSJC/experiments/a/b.pt"),
    ("4dTrajectory/outputs/KRDU/experiment_predictions/index.json", "outputs/learning/KRDU/experiment_predictions/index.json"),
    ("4dTrajectory/outputs/KRDU/runway_cons/summary.json", "outputs/optimization/KRDU/runway_cons/summary.json"),
    ("4dTrajectory/outputs/KRDU/traffic_m1_runway_cons", "outputs/optimization/KRDU/traffic_m1_runway_cons"),
    ("trajectory_data_process/outputs/harvest/KRDU/arrivals/manifest.json", "data/harvest/KRDU/arrivals/manifest.json"),
    ("trajectory_data_process/outputs/harvest-heldout", "data/harvest-heldout"),
    ("trajectory_data_process/outputs/harvest-v5-20260823/FROZEN.json", "data/harvest-v5-20260823/FROZEN.json"),
    ("trajectory_data_process/outputs/adsb-metadata/KRDU/manifest.json", "data/adsb-metadata/KRDU/manifest.json"),
    ("trajectory_data_process/outputs/evaluation_reports/observed_v9", "outputs/apps/evaluation_reports/observed_v9"),
    ("flight_scenarios/outputs/KSJC_arrivals_threshold_scenarios.json", "data/flight_scenarios/KSJC_arrivals_threshold_scenarios.json"),
    ("aeroviz-4d/public/data/airports", "data/airports"),
    ("aeroviz-4d/public/data/airports/KRDU/procedures.geojson", "data/airports/KRDU/procedures.geojson"),
    ("aeroviz-4d/public/data/airports/KRDU/comparison/runway/x.czml", "outputs/published/airports/KRDU/comparison/runway/x.czml"),
    ("aeroviz-4d/public/data/airports/KRDU/training/index_v5.json", "outputs/published/airports/KRDU/training/index_v5.json"),
    ("dynamics_comparison_history/lag_openap", "outputs/apps/dynamics_comparison_history/lag_openap"),
])
def test_an_old_place_reads_as_its_new_one(old, new):
    assert renamed(old) == PurePosixPath(new)
    assert renamed(new) == PurePosixPath(new)                     # a new place is no old one


@pytest.mark.parametrize("path", ["data/metar/KRDU", "apps/frontend/src", "4dTrajectory/outputs/KRDU", "4dTrajectory",
                                  "aeroviz-4d/src/App.tsx", "outputs/learning/POOLED/x"])
def test_any_other_path_is_kept(path):
    assert renamed(path) == PurePosixPath(path)


def test_every_new_place_is_under_a_linked_tree():
    """A renamed path is read under this checkout's linked trees (`repo_layout.this_checkout`)."""
    from data_roots import RENAMED

    assert all(PurePosixPath(new).parts[0] in LINKED_TREES for _, _, new in RENAMED)


def test_a_harvest_root_holds_the_airports_with_the_rosters_manifest(tmp_path):
    """`harvested_airports` (architecture review 4.2): an airport is a directory with the named roster's manifest;
    `discover_k_airports` keeps its arrivals list's K-airports; a missing root holds none."""
    from data_roots import arrival_manifest_path, discover_k_airports, harvested_airports, tracks_manifest_path
    for code, manifests in {"KAAA": (arrival_manifest_path, tracks_manifest_path), "KBBB": (tracks_manifest_path,),
                            "KCCC": (), "XDDD": (arrival_manifest_path,)}.items():
        (tmp_path / code).mkdir()
        for manifest in manifests:
            path = manifest(code, tmp_path)
            path.parent.mkdir(parents=True)
            path.write_text("{}")
    assert harvested_airports(tmp_path, "arrivals") == ["KAAA", "XDDD"]
    assert harvested_airports(tmp_path, "tracks") == ["KAAA", "KBBB"]
    assert discover_k_airports(tmp_path) == ["KAAA"]
    assert harvested_airports(tmp_path / "missing") == []
