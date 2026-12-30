"""Where the data and the products live: the one definition (architecture step 3, the user 2026-11-11).

`data/` holds what the data stage holds, whole: the downloads (CIFP, charts, METAR, terrain, aircraft data), the
harvest generations (tracks, arrivals, approach), the ADS-B metadata, the flight scenarios and the frontend's static
airport files. Retired products kept for the record stay there too, each marked retired.

`outputs/<lane>/` holds what the learning, optimization and apps stages produce: `outputs/learning/`,
`outputs/optimization/`, `outputs/apps/`, and `outputs/published/`, the files the frontend draws.

The frontend serves `data/airports/` at ``/data/airports/`` and `outputs/published/airports/` at
``/published/airports/``, through two links in its `public/` directory.

A path that an artefact recorded before the move names the old place. `renamed` reads it as the new place, by the
`RENAMED` table (the user, 2026-11-11: one rename table; the stored files are not edited). `this_checkout` reads a
recorded path in this checkout, `repo_relative` names a path as a written artefact records it, and `git_state` is the
code state a formal artefact records: every lane's runners read them (moved here from `ts_transformer.repo_layout`,
architecture plan step 4.5d, so that a method below the learning lane can write a test read).
"""

from __future__ import annotations

import os
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
DATA = REPO_ROOT / "data"
OUTPUTS = REPO_ROOT / "outputs"

#: The live harvest: one directory an airport, with its `tracks/`, `arrivals/` and `approach/`.
HARVEST_ROOT = DATA / "harvest"
#: The held-out airports' harvest (KAUS). Never the live root, whose every airport is a training airport.
HELD_OUT_HARVEST_ROOT = DATA / "harvest-heldout"
#: The ADS-B state metadata downloaded with the tracks, one directory an airport.
ADSB_METADATA_ROOT = DATA / "adsb-metadata"
#: The flight scenario sets (`flight_scenarios`), one file per airport and kind.
SCENARIOS_DIR = DATA / "flight_scenarios"
#: The frontend's static airport files: airport, runways, procedures, charts, terrain, the observed CZML, landings.
STATIC_AIRPORTS_ROOT = DATA / "airports"
#: The FAA minimum vectoring altitude charts, one directory per download date.
MVA_ROOT = DATA / "MVA"

#: The learning lane's products: `POOLED/` (every two-tier artefact, campaign and readout) and the one-tier lines'
#: per-airport directories.
LEARNING_OUTPUTS = OUTPUTS / "learning"
POOLED = LEARNING_OUTPUTS / "POOLED"
#: The optimizer's records, one directory an airport, one subdirectory a category.
OPTIMIZATION_OUTPUTS = OUTPUTS / "optimization"
#: The apps' products: the batch evaluation reports and the backend's run history.
APPS_OUTPUTS = OUTPUTS / "apps"
EVALUATION_REPORTS = APPS_OUTPUTS / "evaluation_reports"
DYNAMICS_COMPARISON_HISTORY = APPS_OUTPUTS / "dynamics_comparison_history"
#: What the frontend draws from the stages' products: per airport, `comparison/` (every published category, the
#: harvest's `observed` among them) and `training/` (the Training sets).
PUBLISHED_AIRPORTS_ROOT = OUTPUTS / "published" / "airports"

#: The trees every checkout links to the main checkout's (a worktree holds links named so).
LINKED_TREES = ("data", "outputs")

#: The old places, read as the new ones: (old place, the names that must follow it, new place). The first entry
#: that matches wins; a following name is a pattern (`fnmatch`) of one path component, kept as it is.
RENAMED: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("4dTrajectory/outputs", ("POOLED",), "outputs/learning"),
    ("4dTrajectory/outputs", ("*", "ts_*"), "outputs/learning"),
    ("4dTrajectory/outputs", ("*", "experiment_predictions"), "outputs/learning"),
    ("4dTrajectory/outputs", ("*", "experiments"), "outputs/learning"),
    ("4dTrajectory/outputs", ("*", "*"), "outputs/optimization"),
    ("trajectory_data_process/outputs", ("evaluation_reports",), "outputs/apps"),
    ("trajectory_data_process/outputs", ("*",), "data"),
    ("flight_scenarios/outputs", (), "data/flight_scenarios"),
    ("aeroviz-4d/public/data/airports", ("*", "comparison"), "outputs/published/airports"),
    ("aeroviz-4d/public/data/airports", ("*", "training"), "outputs/published/airports"),
    ("aeroviz-4d/public/data/airports", (), "data/airports"),
    ("dynamics_comparison_history", (), "outputs/apps/dynamics_comparison_history"),
)


def renamed(inside: str | PurePosixPath) -> PurePosixPath:
    """A repository-relative path as it reads after the move: the new place of the first `RENAMED` entry it matches,
    else the path as given."""
    path = PurePosixPath(inside)
    for old, following, new in RENAMED:
        if not path.is_relative_to(old):
            continue
        rest = path.relative_to(old).parts
        if len(rest) >= len(following) and all(map(fnmatchcase, rest, following)):
            return PurePosixPath(new, *rest)
    return path


def _from_linked_tree(path: Path, root: Path) -> Path:
    """``path`` read in ``root``'s checkout from its first linked tree on (`LINKED_TREES`, renamed as `renamed`
    reads), or as recorded when it lies in none."""
    for start in range(1, len(path.parts)):
        inside = renamed(PurePosixPath(*path.parts[start:]))
        if any(inside.is_relative_to(tree) for tree in LINKED_TREES):
            return root / inside
    return path


def repo_relative(path: Path) -> str:
    """How a written artefact names a path: relative to the repository when it is inside it (so the name is the same
    from any checkout), else as given."""
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.as_posix()


def git_state() -> dict[str, Any]:
    """The repository's HEAD and whether the working tree differs from it — what a formal artefact records
    about the code that wrote it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()
    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def this_checkout(recorded: str | Path, root: Path = REPO_ROOT, main: Path | None = None) -> Path:
    """A path a runner recorded — perhaps in another checkout, perhaps before the data move — as this checkout reads it.
    The linked trees (`data_roots.LINKED_TREES`) of the main checkout and of every worktree
    (``<main>/.claude/worktrees/<name>``) are links to the same data, so a path under one of them, in whichever checkout
    recorded it, is the same path under this checkout's tree — mapped by its place, never through the recording
    checkout's links, which go when that worktree is deleted. A place from before the data move reads as its new place
    (`data_roots.renamed`). A relative path is the repository's. The main checkout is ``main`` — the one the path was
    recorded under, given where it is not this machine's (a campaign's helper on another machine, its trees mounted,
    `campaign_helper --campaign-main`) — by default the parent of the live outputs tree. An absolute path of another checkout that is not on this machine is read from its linked tree on in this
    checkout when this checkout holds it there (the data copied with the release to another place, 2026-11-17); any
    other path as recorded."""
    path = Path(os.path.normpath(recorded))
    if not path.is_absolute():
        return root / renamed(path.as_posix())
    main = (root / "outputs").resolve().parent if main is None else main
    if not path.is_relative_to(main):
        if path.exists():
            return path
        here = _from_linked_tree(path, root)
        return here if here.exists() else path
    parts = path.relative_to(main).parts
    if parts[:2] == (".claude", "worktrees") and len(parts) > 3:
        parts = parts[3:]                                     # the same place in the worktree that recorded it
    inside = renamed(Path(*parts).as_posix() if parts else ".")
    if any(inside.is_relative_to(tree) for tree in LINKED_TREES):
        return root / inside
    return path
