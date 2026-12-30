"""The lanes' order (the user, 2026-11-11): `simulation/` at the bottom, then `data_pipe/`, then `learning/` and
`optimization/` side by side, then `apps/` on top. A lane imports the lanes below it.

`simulation/` imports nothing outside it — no exception (the user: "simulation 要能保证无外部引用"). Every other import
that goes up or sideways is a CROSSING, listed one by one in `CROSSINGS` (the user: move whole modules first, list what
is left): a new crossing fails here, and so does a listed one that is gone, so the list stays the true one. Each entry
is cut later; none is added without the user's say.

Code only: tests, archives and build trees are not read. An import is placed by its top-level name, which each lane's
directory owns (`import_roots.LANES`; `optimization/` holds flat names, `geokit` is src-layout).
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
#: The lanes and their order: an import from a lane of a lower rank is downward.
RANK = {"simulation": 0, "data_pipe": 1, "learning": 2, "optimization": 2, "apps": 3}
#: Directories never read: tests, archives, build trees and caches.
SKIPPED = {"tests", "archive", "build", "__pycache__", "node_modules"}

#: The crossings left after architecture step 2 (2026-11-11), by (file, top-level name it imports).
CROSSINGS = {
    # the evaluation's data paths (`evaluation.cli.DEFAULT_CIFP`, `DEFAULT_CONFIG`, `DEFAULT_METAR_ROOT`)
    ("data_pipe/flight_scenarios/runway_target.py", "evaluation"),
    ("data_pipe/labeller/airport.py", "evaluation"),
    ("data_pipe/trajectory_data_process/harvest/__main__.py", "evaluation"),
    ("learning/ts_transformer/campaign/training_sets.py", "evaluation"),
    ("learning/ts_transformer/experiments/baseline_evaluate.py", "evaluation"),
    ("learning/ts_transformer/experiments/instruction_signals.py", "evaluation"),
    ("learning/ts_transformer/experiments/prior_wind_regrade.py", "evaluation"),
    ("optimization/traffic/runways.py", "evaluation"),
    # the write side of the evaluation record contract (`evaluation.record_writer`)
    ("data_pipe/trajectory_data_process/harvest/observed.py", "evaluation"),
    ("learning/ts_transformer/campaign/baseline_judge.py", "evaluation"),
    ("learning/ts_transformer/campaign/executor_records.py", "evaluation"),
    ("optimization/scenario_batch.py", "evaluation"),
    ("optimization/scenario_replay.py", "evaluation"),
    ("optimization/scenario_solve.py", "evaluation"),
    # the labeller on the learning lane's data plane (`data.series`, `data.channels`, `repo_layout`) and the closed-loop
    # reading through its replay, start and executor check
    ("data_pipe/labeller/closed_loop.py", "ts_transformer"),
    ("data_pipe/labeller/flights.py", "ts_transformer"),
    ("data_pipe/labeller/signals.py", "ts_transformer"),
    # learning and optimization side by side: the executor's records in the optimizer's batch layout
    ("learning/ts_transformer/campaign/executor_records.py", "evaluation_export"),
}


def _owners() -> dict[str, str]:
    """The lane that owns each top-level name: a package directory or a module directly in the lane (`geokit` in its
    `src/`)."""
    owners: dict[str, str] = {}
    for lane in RANK:
        base = REPO_ROOT / lane
        for path in base.iterdir():
            if path.name in SKIPPED or path.name.startswith("."):
                continue
            if path.suffix == ".py":
                owners[path.stem] = lane
            elif path.is_dir() and any(path.rglob("*.py")):
                owners[path.name] = lane
    owners["geokit"] = "simulation"
    return owners


def _imports(path: Path) -> set[str]:
    """The top-level names of every absolute import of ``path`` (inside functions too)."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _crossings() -> set[tuple[str, str]]:
    owners, found = _owners(), set()
    for lane in RANK:
        for path in (REPO_ROOT / lane).rglob("*.py"):
            relative = path.relative_to(REPO_ROOT)
            if SKIPPED & set(relative.parts):
                continue
            for name in _imports(path):
                owner = owners.get(name)
                if owner is not None and owner != lane and RANK[owner] >= RANK[lane]:
                    found.add((relative.as_posix(), name))
    return found


def test_the_simulation_imports_nothing_outside_it():
    assert not [entry for entry in CROSSINGS if entry[0].startswith("simulation/")], "simulation/ has no exception"
    found = sorted(entry for entry in _crossings() if entry[0].startswith("simulation/"))
    assert not found, f"simulation/ imports outside it: {found}"


def test_every_crossing_between_the_lanes_is_listed():
    found = _crossings()
    assert not found - CROSSINGS, f"new crossings (cut them; list one only with the user's say): {sorted(found - CROSSINGS)}"
    assert not CROSSINGS - found, f"listed crossings that are gone (delete them from CROSSINGS): {sorted(CROSSINGS - found)}"


def test_the_owners_are_found():
    """The scan sees each lane's packages (a vacuous map would pass every check above)."""
    owners = _owners()
    assert {owners[name] for name in ("vocabulary", "executor", "judge", "traffic_scene", "geokit")} == {"simulation"}
    assert owners["labeller"] == owners["scenes"] == "data_pipe" and owners["ts_transformer"] == "learning"
    assert owners["scenario_solve"] == "optimization" and owners["evaluation"] == owners["aeroviz_backend"] == "apps"
