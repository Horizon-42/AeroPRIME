"""The flights of one instruction-artefact split as POSITION rows on the UTC step grid. Torch-free.

The artefact (`data_pipe/labeller/artefact.py`, schema `ts-instruction-signals-v3`) stores per row: time, east, north, altitude,
track, ground speed and vertical rate. This module reads the first four only. Track, ground speed and vertical rate come
from a velocity fit centred on each row (`flight_scenarios.state_samples_from_track`, ±7.5 s), so at an anchor row they
already depend on positions after the anchor. They are never loaded, so no model can see them.

Every row is on the UTC clock: row ``k`` of a flight is at ``first_row_utc_s + k · step_s``, and the first row is on a
whole multiple of the step. Two flights' rows at the same UTC second are therefore the same instant,
which is what a scene needs. The rows are a linear interpolation of the ADS-B reports onto that grid
(`data/channels.resample_uniform`): the anchor row's position leans on the first report after the anchor, at most one
report interval later (~1 s; longer inside a reception gap). The two-tier line reads the same rows.

Contracts: ts_transformer `CLAUDE.md` (C30, C32).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from trajectory_data_process.harvest.utc import parse_iso_utc_s
from scenes.day_split import DaySplit, landing_day
from ts_transformer.baselines.config import VARIATES
from labeller.signals import SIGNALS_SCHEMA
from io_utils import file_sha256

#: The splits a baseline may read: the development splits of an artefact, and the test split of a TEST artefact only
#: (the user, 2026-11-07: the paper's comparison is read on the test days).
READABLE_SPLITS = ("train", "select", "val", "test")
#: MIRROR of `labeller.artefact.TEST_OPENING` (the baselines import no instruction module but signals): the key of
#: ``signals.json`` that makes an artefact a test artefact, the only one that holds the test days.
TEST_OPENING = "test_opening"

#: A flight's landed runway as the runway frame reads it (`frame.py`): its threshold in the airport frame (metres), its
#: course (degrees true) and the threshold elevation (metres MSL), from the artefact's candidates (`runway_table`).
RUNWAY_FIELDS = ("threshold_e_m", "threshold_n_m", "course_deg", "elevation_m")

#: The two arrays read beside the variates: the row ranges of the flights and the row times.
_FRAME_ARRAYS = ("offsets", "time_s")


@dataclass(frozen=True)
class PositionTracks:
    """All flights of one split. The rows of flight ``i`` are ``positions[offsets[i]:offsets[i + 1]]``."""

    dataset_ids: tuple[str, ...]
    airports: tuple[str, ...]
    first_row_utc_s: np.ndarray   # [F] int64, UTC seconds of each flight's row 0
    offsets: np.ndarray           # [F + 1] int64
    positions: np.ndarray         # [R, 3] float32, metres, in `VARIATES` order
    runways: np.ndarray           # [F, 4] float64, each flight's landed runway, `RUNWAY_FIELDS`
    step_s: float

    def __post_init__(self) -> None:
        n = len(self.dataset_ids)
        if len(self.airports) != n or self.first_row_utc_s.shape != (n,) or self.offsets.shape != (n + 1,):
            raise ValueError("flight fields differ in length")
        if self.positions.ndim != 2 or self.positions.shape[1] != len(VARIATES):
            raise ValueError(f"positions must be [rows, {len(VARIATES)}]")
        if int(self.offsets[0]) != 0 or int(self.offsets[-1]) != len(self.positions):
            raise ValueError("offsets do not cover the position rows")
        if self.runways.shape != (n, len(RUNWAY_FIELDS)) or not np.all(np.isfinite(self.runways)):
            raise ValueError(f"runways must be [flights, {len(RUNWAY_FIELDS)}] and finite")
        if np.any(np.diff(self.offsets) < 1):
            raise ValueError("every flight needs at least one row")
        if not np.all(np.isfinite(self.positions)):
            raise ValueError("positions hold a non-finite value")

    @property
    def n_flights(self) -> int:
        return len(self.dataset_ids)

    @property
    def row_counts(self) -> np.ndarray:
        return np.diff(self.offsets)

    @classmethod
    def from_flights(cls, flights: Sequence[tuple[str, str, int, np.ndarray, Sequence[float]]],
                     step_s: float) -> PositionTracks:
        """Build from ``(dataset_id, airport, first_row_utc_s, positions[rows, 3], runway[4])`` per flight (tests,
        small sets; the runway in `RUNWAY_FIELDS` order)."""
        lengths = [len(f[3]) for f in flights]
        return cls(
            dataset_ids=tuple(f[0] for f in flights),
            airports=tuple(f[1] for f in flights),
            first_row_utc_s=np.array([f[2] for f in flights], dtype=np.int64),
            offsets=np.concatenate(([0], np.cumsum(lengths))).astype(np.int64),
            positions=np.concatenate([np.asarray(f[3], dtype=np.float32) for f in flights]).reshape(-1, len(VARIATES)),
            runways=np.array([f[4] for f in flights], dtype=np.float64).reshape(-1, len(RUNWAY_FIELDS)),
            step_s=float(step_s),
        )


def runway_table(geometries: Mapping[str, Any]) -> dict[tuple[str, str], tuple[float, ...]]:
    """``(airport, runway ident)`` → the runway in `RUNWAY_FIELDS` order, of every candidate of ``geometries`` (the
    artefact's `labeller.artefact.load_candidates`, which the runners pass)."""
    return {(code, c.ident): (c.threshold_e_m, c.threshold_n_m, c.course_deg, c.elevation_m)
            for code, geometry in geometries.items() for c in geometry.candidates}


def load_tracks(artefact: Path, split: str, step_s: float, flights: Sequence[int],
                runways: Mapping[tuple[str, str], Sequence[float]]) -> PositionTracks:
    """One split of an instruction artefact, positions only, of the flights at the places ``flights`` (ascending, each
    once) in the split's signals: the two-tier model's labelled flights (the user, 2026-11-06: the baselines' data is
    the two-tier experiments' own; `labeller.artefact.labelled_flights`, which the runners pass). Each flight's
    landed runway (its signals record's ``runway``) is looked up in ``runways`` (`runway_table`).

    Refuses a split it may not read (the test split of an artefact that is not a test artefact), ``flights`` that are
    not ascending places of the split, each once, a flight that lands on a day of another split (on a development split
    a test day by name), and rows off the ``step_s`` UTC grid.
    """
    if split not in READABLE_SPLITS:
        raise ValueError(f"a baseline reads the splits {READABLE_SPLITS}, not {split!r}")
    record = json.loads((artefact / "signals.json").read_text(encoding="utf-8"))
    if record["schema"] != SIGNALS_SCHEMA:
        raise ValueError(f"{artefact / 'signals.json'} is not a {SIGNALS_SCHEMA} file")
    if (split == "test") != (TEST_OPENING in record):
        raise ValueError(f"{artefact}: the test split is read from a test artefact, and a test artefact holds it alone")
    days = DaySplit.from_dict(record["day_split"])
    kept = np.asarray(flights, dtype=np.int64)
    every = record["splits"][split]["flights"]
    if kept.ndim != 1 or len(kept) == 0 or np.any(np.diff(kept) <= 0) or kept[0] < 0 or kept[-1] >= len(every):
        raise ValueError(f"the flights kept must be places in the {split} signals, ascending, each once")
    flights = [every[i] for i in kept]
    for flight in flights:
        day = landing_day(flight["landing_time_utc"])
        found = days.split_of(day) if split == "test" else days.development_split(day)  # SealedDay for a test day
        if found != split:
            raise ValueError(f"{flight['dataset_id']} lands on a {found} day, not a {split} day")

    # np.load on an .npz reads one array per key access: the fitted columns are never decompressed.
    with np.load(artefact / f"signals_{split}.npz") as arrays:
        offsets, time_s = (np.asarray(arrays[name]) for name in _FRAME_ARRAYS)
        positions = np.stack([np.asarray(arrays[name], dtype=np.float32) for name in VARIATES], axis=1)
    if len(offsets) != len(every) + 1:
        raise ValueError(f"{len(every)} flights but {len(offsets) - 1} row ranges")
    ranges = [np.arange(offsets[i], offsets[i + 1]) for i in kept]
    offsets = np.concatenate(([0], np.cumsum([len(r) for r in ranges])))
    rows = np.concatenate(ranges)
    time_s, positions = time_s[rows], positions[rows]

    first_row = np.empty(len(flights), dtype=np.int64)
    for i, flight in enumerate(flights):
        first_row[i] = _first_row_utc_s(flight["entry_time_utc"], step_s, flight["dataset_id"])
        rows = time_s[offsets[i]:offsets[i + 1]]
        expected = np.arange(len(rows)) * step_s
        if rows[0] != 0.0 or not np.allclose(rows, expected, atol=1e-6):
            raise ValueError(f"{flight['dataset_id']}: rows are not on a {step_s} s grid from 0")
    return PositionTracks(
        dataset_ids=tuple(f["dataset_id"] for f in flights),
        airports=tuple(f["airport"] for f in flights),
        first_row_utc_s=first_row,
        offsets=offsets.astype(np.int64),
        positions=positions,
        runways=np.array([runways[(f["airport"], f["runway"])] for f in flights], dtype=np.float64),
        step_s=float(step_s),
    )


def data_identity(artefact: Path, kept: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """What a run read: the artefact's directory, the sha256 of its signals record (flights, days), and of each split
    read (``kept``: the places of its flights kept, `load_tracks`) the flights kept and the sha256 of its sentences
    file, which decides them (`labeller.artefact.labelled_flights`). `same_data` compares them."""
    return {"artefact": str(artefact), "signals_json_sha256": file_sha256(artefact / "signals.json"),
            "flights": {split: len(places) for split, places in kept.items()},
            "sentences_sha256": {split: file_sha256(artefact / f"sentences_{split}.npz") for split in kept}}


def same_data(artefact: Path, identity: Mapping[str, Any]) -> bool:
    """Whether ``artefact`` holds the data of ``identity`` (`data_identity`): its signals record and the sentences
    files of every split recorded."""
    return (file_sha256(artefact / "signals.json") == identity["signals_json_sha256"]
            and all(file_sha256(artefact / f"sentences_{split}.npz") == sha
                    for split, sha in identity["sentences_sha256"].items()))


def _first_row_utc_s(entry_time_utc: str, step_s: float, dataset_id: str) -> int:
    """Row 0's UTC second. It must be a whole multiple of the step."""
    utc = parse_iso_utc_s(entry_time_utc)
    if abs(utc - round(utc)) > 1e-6 or math.fmod(round(utc), step_s) != 0.0:
        raise ValueError(f"{dataset_id}: row 0 at {entry_time_utc} is not on the {step_s} s UTC grid")
    return int(round(utc))
