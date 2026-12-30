"""The recorded-traffic artefact (`ts-recorded-traffic-v2`): the departures and the other tracks near the airports of one
instruction artefact, on its row grid (design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`, S4; the user
2026-11-20).

ONE DIRECTORY, WRITTEN ONCE, belonging to one instruction artefact (`labeller.artefact`), which is unchanged:

``recorded_traffic.json``          the instruction artefact it belongs to (its directory relative to the repository and
                                   the SHA-256 of its ``signals.json``, checked on every read), the rosters it was read
                                   from (`harvest.recorded_kinds`, each with its SHA-256), the instruction artefact's
                                   day split (and test opening) copied, each split's tracks (kind, key, airport, runway
                                   of a departure or None, the UTC time of row 0, a departure's estimated lift-off or
                                   None, the time its day is read from) and what was counted out, by reason
``recorded_traffic_<split>.npz``   each split's rows: ``offsets``, ``e_m``, ``n_m`` (the airport frame of the artefact's
                                   ``candidates.json``) and ``altitude_m`` (MSL)

THE ROWS are the instruction artefact's grid: the UTC clock's even seconds (`ROW_STEP_S`), from the first at or after
the slice's first sample to the last at or before its last, nothing extrapolated; each row the slice's positions
interpolated linearly in time (as the arrivals' rows are, in their chart, `flight_series.channels
.resample_uniform`) — a slice's positions projected into the airport frame first, its altitudes converted to MSL once
at the seam (`flight_scenarios.datum.recorded_to_msl`). No words: these aircraft are never commanded.

A DEPARTURE'S LIFT-OFF is estimated in its roster (`harvest.liftoff`, v2 of this artefact, 2026-11-22): its slice starts
at its first sample at or after the lift-off, and ``liftoff_utc`` is the lift-off itself, at or before row 0 (a track
that starts in the air lifted off before its first sample). The time since a departure's lift-off is counted from it.

THE DAY of a track is the operating day (`scenes.day_split.operational_day`) of its slice's first sample: a departure's
first sample at or after its lift-off, an ``other`` track's entry into the ring; an arrival the arrival roster lists and the instruction artefact does
not hold (an ``other`` slice, ``why`` `ROSTERED_ARRIVAL`) keeps the arrival's own rule, its landing day, so that a
test-day landing is sealed whatever its entry time (`day_time_utc`). Its split is the instruction artefact's for that day: the
development splits of its day split, a test day SEALED (C32) — never opened (the roster's metadata decides, so the
track is not read) and never written; a test artefact's: the test split alone; a held-out airport's: every day of its
deal. A track on a day the deal never saw is counted out (``day_outside_split``); on read every track's day is checked
again, and a split the artefact does not hold is refused.

Identity: `trajectory_data_process.identity.recorded_key` (never an arrival's `flight_key`); a key twice is refused by name. An
arrival of the instruction artefact is never recorded traffic: the rosters must have been read against the arrival
rosters the instruction artefact recorded (their SHA-256), and an ``other`` slice of one of its flights is refused by
name.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from flight_scenarios.datum import recorded_to_msl
from trajectory_data_process.identity import DEPARTURE, landing_time, recorded_key
from trajectory_data_process.harvest.recorded_kinds import OTHER, ROSTERED_ARRIVAL
from labeller.artefact import HELD_OUT, TEST_OPENING, TEST_SPLIT, artefact_splits, npz_rows
from scenes.day_split import DaySplit, operational_day
from scenes.held_out_split import HeldOutSplit
from traffic_scene.grid import parse_utc
from vocabulary.airport import AirportGeometry
from io_utils import write_json_atomic
from io_utils import file_sha256

#: v2 (2026-11-22): a departure's slice starts at its estimated lift-off, which each departure carries (``liftoff_utc``).
RECORDED_TRAFFIC_SCHEMA = "ts-recorded-traffic-v2"
RECORD_NAME = "recorded_traffic.json"
#: The row step: the instruction artefact's (`flight_series.series_settings.SeriesSettings.dt_s`, MIRROR: this
#: group stays torch-free; `labeller.artefact` holds none).
ROW_STEP_S = 2.0
ROW_FIELDS = ("e_m", "n_m", "altitude_m")
#: Why a slice is not in the artefact (counted, by reason).
SEALED, OUTSIDE_SPLIT, OTHER_SPLIT, FEWER_ROWS = ("sealed_test_day", "day_outside_split", "not_this_artefacts_split",
                                                  "fewer_than_two_rows")


class NotThisArtefact(LookupError):
    """A development day's track asked of a test artefact: in no split of it."""


@dataclass(frozen=True)
class RecordedTrack:
    """One recorded slice on the rows: its kind, its key, its airport, its runway (a departure's; None for ``other``),
    the UTC time of its row 0, a departure's estimated lift-off (None for ``other``; module docstring), the time its
    day is read from (its first sample's), and its rows."""

    kind: str
    key: str
    airport: str
    runway: str | None
    row0_utc: str
    liftoff_utc: str | None
    day_time_utc: str
    e_m: np.ndarray
    n_m: np.ndarray
    altitude_m: np.ndarray

    def __post_init__(self) -> None:
        if (self.liftoff_utc is not None) != (self.kind == DEPARTURE):
            raise ValueError(f"{self.key}: a departure, and only a departure, has a lift-off")
        if self.liftoff_utc is not None and parse_utc(self.liftoff_utc) > parse_utc(self.row0_utc):
            raise ValueError(f"{self.key}: lifts off at {self.liftoff_utc}, after its row 0 {self.row0_utc}")

    @property
    def n_rows(self) -> int:
        return len(self.e_m)


def track_split(signals_record: Mapping[str, Any], day: str) -> str:
    """The split of the instruction artefact (its ``signals.json`` record) that holds a track of operating day ``day``
    (module docstring); raises `SealedDay` for a sealed test day and `KeyError` for a day the deal never saw. In a test
    artefact a development day's track is in no split of it (`OTHER_SPLIT`, `NotThisArtefact`)."""
    test = TEST_OPENING in signals_record
    if test and HELD_OUT in signals_record[TEST_OPENING]:
        HeldOutSplit.from_dict(signals_record[TEST_OPENING][HELD_OUT]["deal"]).part_of(day)
        return TEST_SPLIT
    days = DaySplit.from_dict(signals_record["day_split"])
    if test:
        if days.split_of(day) != TEST_SPLIT:
            raise NotThisArtefact(f"operating day {day} is no test day: not in a test artefact")
        return TEST_SPLIT
    return days.development_split(day)


def day_of(time_utc: str) -> str:
    return operational_day(parse_utc(time_utc))


def day_time_utc(kind: str, row: Mapping[str, Any]) -> str:
    """The time a slice's day is read from (module docstring, THE DAY): a roster ``row`` of ``kind`` (or a loaded slice
    of it): the landing time of a rostered arrival (its flight key's landing stamp, `identity.landing_time`), else the
    slice's first sample."""
    if kind == OTHER and row["why"] == ROSTERED_ARRIVAL:
        return landing_time(row["track_key"]).isoformat().replace("+00:00", "Z")
    return row["first_time_utc"]


def rows_of(flight: Mapping[str, Any], geometry: AirportGeometry) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """A recorded slice (MSL, `recorded_to_msl`) on the even UTC seconds (module docstring): the UTC time of row 0 and
    ``e_m``, ``n_m``, ``altitude_m``; fewer than two rows: empty arrays."""
    start = parse_utc(flight["first_time_utc"]).timestamp()
    w = np.asarray(flight["waypoints"], dtype=np.float64)
    times = start + w[:, 0]
    first, last = math.ceil(times[0] / ROW_STEP_S), math.floor(times[-1] / ROW_STEP_S)
    grid = np.arange(first, last + 1, dtype=np.float64) * ROW_STEP_S
    e, n = geometry.frame.horizontal_from_latlon(w[:, 2], w[:, 1])
    row0 = _utc(grid[0]) if len(grid) else flight["first_time_utc"]
    return (row0, np.interp(grid, times, e), np.interp(grid, times, n), np.interp(grid, times, w[:, 3]))


def _utc(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def recorded_track(flight: Mapping[str, Any], geometry: AirportGeometry) -> RecordedTrack | None:
    """A roster slice (`harvest.recorded_kinds.load_recorded_flights`, HAE) as a track on the rows; None with fewer
    than two rows. A departure's lift-off: its first sample's time plus its ``liftoff_offset_s`` (at most 0)."""
    msl = recorded_to_msl(dict(flight))
    row0, e, n, altitude = rows_of(msl, geometry)
    if len(e) < 2:
        return None
    liftoff = (_utc(parse_utc(msl["first_time_utc"]).timestamp() + msl["liftoff_offset_s"])
               if msl["kind"] == DEPARTURE else None)
    return RecordedTrack(kind=msl["kind"], key=recorded_key(msl), airport=msl["airport"], runway=msl["runway"],
                         row0_utc=row0, liftoff_utc=liftoff, day_time_utc=day_time_utc(msl["kind"], msl), e_m=e,
                         n_m=n, altitude_m=altitude)


def write_recorded_traffic(directory: Path, instruction: Path, tracks: Mapping[str, Sequence[RecordedTrack]],
                           record: dict[str, Any]) -> None:
    """Write the artefact into the NEW ``directory`` (module docstring): ``tracks`` split → tracks, each split one the
    instruction artefact holds and every track on a day of it (all checked before a file is written); ``record`` the
    runner's fields (the rosters, the counts out)."""
    if directory.exists():
        raise FileExistsError(f"{directory} exists; a recorded-traffic artefact is never overwritten")
    signals_record = json.loads((instruction / "signals.json").read_text(encoding="utf-8"))
    held = artefact_splits(instruction)
    keys: set[str] = set()
    for split, items in tracks.items():
        if split not in held:
            raise ValueError(f"{instruction} holds the splits {held}, not {split!r}")
        for track in items:
            if track_split(signals_record, day_of(track.day_time_utc)) != split:
                raise ValueError(f"{track.key} is of another split than {split}")
            if track.key in keys:
                raise ValueError(f"the recorded track {track.key} is listed twice")
            keys.add(track.key)
    directory.mkdir(parents=True)
    splits = {}
    for split, items in tracks.items():
        lengths = np.array([t.n_rows for t in items], dtype=np.int64)
        arrays = {"offsets": np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)}
        for name in ROW_FIELDS:
            arrays[name] = (np.concatenate([getattr(t, name) for t in items]) if items else np.zeros(0)
                            ).astype(np.float64)
        np.savez_compressed(directory / f"recorded_traffic_{split}.npz", **arrays)
        splits[split] = {"tracks": [{"kind": t.kind, "key": t.key, "airport": t.airport, "runway": t.runway,
                                     "row0_utc": t.row0_utc, "liftoff_utc": t.liftoff_utc,
                                     "day_time_utc": t.day_time_utc} for t in items]}
    write_json_atomic(directory / RECORD_NAME, {
        "schema": RECORDED_TRAFFIC_SCHEMA, **record,
        "instruction_signals_sha256": file_sha256(instruction / "signals.json"),
        "row_step_s": ROW_STEP_S,
        "day_split": signals_record["day_split"],
        **({TEST_OPENING: signals_record[TEST_OPENING]} if TEST_OPENING in signals_record else {}),
        "splits": splits})


def load_recorded_traffic(directory: Path, instruction: Path, split: str, geometries: Mapping[str, AirportGeometry],
                          airports: Collection[str] | None = None, span_s: tuple[float, float] | None = None
                          ) -> list[RecordedTrack]:
    """One split's recorded tracks of the artefact ``directory``, which must belong to the instruction artefact
    ``instruction`` (its ``signals.json`` bytes) and hold ``split``; every track's day checked again (C32). With
    ``airports`` None (the default) every track is of an airport of ``geometries``; with ``airports`` (each an airport of
    ``geometries``) only the tracks of those airports are read, each track's rows copied out of the split's arrays (a
    reader of one airport, `traffic_windows.scene.scenes_of`'s ``airports``). ``span_s`` (UTC s, first and last; only
    with ``airports``): only the tracks of those airports from their lift-off (a departure's) or their row 0 to their
    last row at some time of it (a reader of one window, `scenes_of`'s ``held``)."""
    if span_s is not None and airports is None:
        raise ValueError("a span of the recorded tracks is read for some airports only")
    if airports is not None and not set(airports) <= set(geometries):
        raise ValueError(f"airports {sorted(airports)} are not all airports of the geometries {sorted(geometries)}")
    record = json.loads((Path(directory) / RECORD_NAME).read_text(encoding="utf-8"))
    if record["schema"] != RECORDED_TRAFFIC_SCHEMA:
        raise ValueError(f"{directory} is a {record['schema']!r} artefact, not {RECORDED_TRAFFIC_SCHEMA!r}")
    if record["instruction_signals_sha256"] != file_sha256(Path(instruction) / "signals.json"):
        raise ValueError(f"{directory} belongs to another instruction artefact than {instruction}")
    if record["row_step_s"] != ROW_STEP_S:
        raise ValueError(f"{directory}: rows {record['row_step_s']} s apart, not {ROW_STEP_S} s")
    if split not in record["splits"]:
        raise ValueError(f"{directory} holds the splits {tuple(record['splits'])}, not {split!r}")
    signals_record = json.loads((Path(instruction) / "signals.json").read_text(encoding="utf-8"))
    meta = record["splits"][split]["tracks"]
    for item in meta:
        if track_split(signals_record, day_of(item["day_time_utc"])) != split:
            raise ValueError(f"{item['key']} is of another split than {split}")
        if airports is None and item["airport"] not in geometries:
            raise ValueError(f"{item['key']} is of {item['airport']}, an airport the scenes do not hold")
    path = Path(directory) / f"recorded_traffic_{split}.npz"
    with np.load(path) as arrays:
        offsets = arrays["offsets"]
        rows = {name: arrays[name] for name in ROW_FIELDS} if airports is None else {}   # some airports: read below
    if len(offsets) != len(meta) + 1:
        raise ValueError(f"{directory}: {len(meta)} tracks but {len(offsets) - 1} row ranges in {split}")
    if airports is None:
        return [RecordedTrack(**item, **{name: rows[name][offsets[k]:offsets[k + 1]] for name in ROW_FIELDS})
                for k, item in enumerate(meta)]
    kept = [k for k, item in enumerate(meta) if item["airport"] in airports]
    if span_s is not None:
        first = {k: parse_utc(meta[k]["liftoff_utc"] or meta[k]["row0_utc"]).timestamp() for k in kept}
        kept = [k for k in kept if first[k] <= span_s[1]
                and parse_utc(meta[k]["row0_utc"]).timestamp() + (offsets[k + 1] - 1 - offsets[k]) * ROW_STEP_S
                >= span_s[0]]
    # the kept tracks' rows alone, read out of the split's arrays (`npz_rows`)
    held = npz_rows(path, ROW_FIELDS, [(int(offsets[k]), int(offsets[k + 1])) for k in kept])
    return [RecordedTrack(**meta[k], **{name: held[name][j] for name in ROW_FIELDS}) for j, k in enumerate(kept)]

