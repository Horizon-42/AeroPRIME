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
#: The frontend's static airport files: airport, runways, procedures, charts, terrain, the observed CZML, landings.
STATIC_AIRPORTS_ROOT = DATA / "airports"
#: The FAA minimum vectoring altitude charts, one directory per download date.
MVA_ROOT = DATA / "MVA"
#: The MADIS aircraft wind reports near each airport, one file an airport and day (`trajectory_data_process.madis`).
MADIS_ROOT = DATA / "madis"
#: The wind field built from them, one file an airport (`trajectory_data_process.madis.build_wind_field`). The v29
#: line's fields (two-tier3, the user 2026-12-01): built with the day before and after each harvest day
#: (`fetch_madis_acars.days_with_neighbours`); the fields of ``data/wind_field`` (harvest days only) stay for the v28 line.
WIND_FIELD_ROOT = DATA / "wind_field_v2"
#: The FAA CIFP cycle in force: its directory holds `FAACIFP18` (runway records, path points, procedures) and
#: `IN_CIFP.txt` (the procedure index). One cycle for every reader; a new cycle changes this one line.
CIFP_ROOT = DATA / "CIFP" / "CIFP_260806"
CIFP_FILE = CIFP_ROOT / "FAACIFP18"
#: The METAR reports of each airport, `<ICAO>/*.csv` (`trajectory_data_process.metar.fetch_iem_asos`).
METAR_ROOT = DATA / "metar"
#: The runway thresholds configuration of the harvest (the airports and runways it reads).
RUNWAY_THRESHOLDS_CONFIG = REPO_ROOT / "data_pipe" / "trajectory_data_process" / "config" / "runway_thresholds.json"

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


def repo_path(path: str | Path) -> Path:
    """A path a command line gave: an absolute one as given, a relative one the repository's (`REPO_ROOT`); the one
    form of that rule (architecture review 4.5)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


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


#: The harvest's layout under a root (moved from `ts_transformer.repo_layout`, architecture review 2.3, 2026-11-20: the
#: labeller reads it too). A MIRROR of `harvest.store.HarvestPaths.manifest` and `harvest.arrivals.arrival_manifest_path`
#: (a root module imports no lane), pinned by the harvest's tests/test_layout_mirror.py; every other reader calls these.
def arrival_manifest_path(airport: str, harvest_root: Path = HARVEST_ROOT) -> Path:
    """The harvest's arrivals manifest for ``airport`` under ``harvest_root``."""
    return harvest_root / airport.upper() / "arrivals" / "manifest.json"


def tracks_manifest_path(airport: str, harvest_root: Path = HARVEST_ROOT) -> Path:
    """The harvest's tracks manifest (every outcome) for ``airport`` under ``harvest_root``."""
    return harvest_root / airport.upper() / "tracks" / "manifest.json"


#: The rosters of a harvested airport, by name: its arrivals manifest and its tracks manifest (every outcome).
ROSTERS = {"arrivals": arrival_manifest_path, "tracks": tracks_manifest_path}


def harvested_airports(harvest_root: Path = HARVEST_ROOT, roster: str = "arrivals") -> list[str]:
    """The airports under ``harvest_root`` that hold the manifest of ``roster`` (`ROSTERS`), sorted: the one rule of
    "which airports a harvest root has" (harvest is manifest-only; architecture review 4.2). A missing root has none."""
    manifest_path = ROSTERS[roster]
    if not harvest_root.exists():
        return []
    return sorted(child.name.upper() for child in harvest_root.iterdir()
                  if child.is_dir() and manifest_path(child.name, harvest_root).exists())


def discover_k_airports(harvest_root: Path = HARVEST_ROOT) -> list[str]:
    """The K-airports with a harvested arrivals manifest under ``harvest_root``, sorted: every default airport list
    (KAUS is held out by living in another root, root CLAUDE.md)."""
    return [code for code in harvested_airports(harvest_root, "arrivals") if code.startswith("K")]
