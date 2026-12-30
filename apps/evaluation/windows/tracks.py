"""The window tracks: the one format in which every method hands its flown traffic windows to the window judge
(`windows.judged`; the user, 2026-11-16: "用生成的多机航迹 跑通用的判定程序").

A METHOD (a position-only baseline rolled by `windows.run`, the trajectory optimizer's test read exported by
`windows.optimizer`, the two-tier model's read by `windows.two_tier`) writes a directory of three files:

* ``config.json`` — `TRACKS_SCHEMA`; the method (``method``: a label, ``source``: its own record of how it flew); the
  windows (``selection``: `windows.selection.Selection.record`; None for a method of `JUDGED_BY_THE_METHOD`, whose
  ``source`` names its windows); the
  executor spec whose closed-loop sentences give each aircraft's time limit (``executor``); the METAR archive and how
  the landing judge reads the wind at a crossing (``crossing_wind``: `METAR`, the speed a ground speed plus the METAR
  headwind, for a method that flies over the ground; `NO_WIND`, the speed as flown, for one that flies a plant in
  still air); the commit (``git``).
* ``aircraft.jsonl`` — a line a window, in the selection's order: its ``place`` and its commanded aircraft in the
  window's order, each with its KEY IN THE WINDOW (``key``), whether the method flew it (``flown``), its rows in
  ``tracks.npz`` and the method's own fields (``extra``, written by the judge beside its verdict); a window may carry
  its own ``extra``.
* ``tracks.npz`` — every flown aircraft's rows, in the lines' order, on the 2 s data rows from its start (row 0 the
  start): ``positions`` ``[N, 3]`` (east, north, height MSL, airport frame: the separation judge reads them), ``states``
  ``[N, 7]`` (the executor frame's columns, `executor.frame`: the landing judge reads them) and ``load_factor``
  ``[N]``; ``offsets`` ``[A + 1]`` over the aircraft (an aircraft not flown has no row).

A method that flies positions only gives the states the position-only judge derives from them
(`baseline_judge.track_states`); a method that flies states gives its own. A track holds at most its time limit's rows
after its start; one that ends before its limit with no event is ``replay_ended``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from io_utils import utc_now, write_json_atomic

#: The format of a window tracks directory (module docstring).
TRACKS_SCHEMA = "window-tracks-v1"
#: How the landing judge reads the wind at a crossing (module docstring).
METAR, NO_WIND = "metar", "none"
CROSSING_WINDS = (METAR, NO_WIND)
#: The method of the two-tier model's tracks (`windows.two_tier`): it judged them as it flew, each aircraft's verdict in
#: its ``extra``; the window judge does not judge a method of `JUDGED_BY_THE_METHOD` (`windows.judged` refuses it).
TWO_TIER = "two_tier"
JUDGED_BY_THE_METHOD = (TWO_TIER,)
#: The executor frame's state columns of ``states`` (`executor.frame`).
STATE_COLUMNS = 7


@dataclass(frozen=True)
class AircraftTrack:
    """One commanded aircraft of a window as a method hands it over (module docstring): its key in the window, whether
    the method flew it, its rows (None when not flown) and the method's own fields."""

    key: str
    flown: bool
    positions: np.ndarray | None = None
    states: np.ndarray | None = None
    load_factor: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arrays = (self.positions, self.states, self.load_factor)
        if not self.flown:
            if any(a is not None for a in arrays):
                raise ValueError(f"{self.key}: an aircraft not flown has no rows")
            return
        rows = len(self.positions)
        if rows < 2 or self.positions.shape != (rows, 3) or self.states.shape != (rows, STATE_COLUMNS) \
                or self.load_factor.shape != (rows,):
            raise ValueError(f"{self.key}: a flown track is its start and a row after it, [rows, 3] positions, "
                             f"[rows, {STATE_COLUMNS}] states and [rows] load factors")


@dataclass(frozen=True)
class TrackWindow:
    """One window's line: its place in the selection, its commanded aircraft (the window's order) and its own fields."""

    place: int
    aircraft: tuple[AircraftTrack, ...]
    extra: dict[str, Any] = field(default_factory=dict)


def write_tracks(out: Path, config: dict[str, Any], windows: Sequence[TrackWindow]) -> None:
    """``windows`` written into the new directory ``out`` (module docstring) with the method's ``config`` (its
    ``method``, ``source``, ``selection``, ``executor``, ``metar_root``, ``crossing_wind`` and ``git``)."""
    if config["crossing_wind"] not in CROSSING_WINDS:
        raise ValueError(f"crossing_wind {config['crossing_wind']!r} is none of {CROSSING_WINDS}")
    out.mkdir(parents=True)
    flown = [a for w in windows for a in w.aircraft if a.flown]
    lengths = [len(a.positions) for a in flown]
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    empty = (np.empty((0, 3)), np.empty((0, STATE_COLUMNS)), np.empty(0))
    np.savez_compressed(out / "tracks.npz",
                        positions=np.concatenate([a.positions for a in flown]) if flown else empty[0],
                        states=np.concatenate([a.states for a in flown]) if flown else empty[1],
                        load_factor=np.concatenate([a.load_factor for a in flown]) if flown else empty[2],
                        offsets=offsets)
    k = 0
    with open(out / "aircraft.jsonl", "w", encoding="utf-8") as handle:
        for w in windows:
            aircraft = []
            for a in w.aircraft:
                aircraft.append({"key": a.key, "flown": a.flown, "track": k if a.flown else None, "extra": a.extra})
                k += a.flown
            handle.write(json.dumps({"place": w.place, "aircraft": aircraft, "extra": w.extra}) + "\n")
    write_json_atomic(out / "config.json", {"schema": TRACKS_SCHEMA, "written_utc": utc_now(), **config})


def read_tracks(directory: Path) -> tuple[dict[str, Any], list[TrackWindow]]:
    """A tracks directory's config and windows (module docstring), refused by name unless it is `TRACKS_SCHEMA`."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config["schema"] != TRACKS_SCHEMA:
        raise SystemExit(f"{directory} is a {config['schema']} directory, not {TRACKS_SCHEMA}")
    if config["crossing_wind"] not in CROSSING_WINDS:
        raise SystemExit(f"{directory}: crossing_wind {config['crossing_wind']!r} is none of {CROSSING_WINDS}")
    arrays = np.load(directory / "tracks.npz")
    offsets = arrays["offsets"]
    positions, states, load = arrays["positions"], arrays["states"], arrays["load_factor"]
    windows = []
    for line in (directory / "aircraft.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        aircraft = []
        for a in item["aircraft"]:
            if a["flown"]:
                rows = slice(int(offsets[a["track"]]), int(offsets[a["track"] + 1]))
                aircraft.append(AircraftTrack(a["key"], True, positions[rows], states[rows], load[rows], a["extra"]))
            else:
                aircraft.append(AircraftTrack(a["key"], False, extra=a["extra"]))
        windows.append(TrackWindow(item["place"], tuple(aircraft), item["extra"]))
    return config, windows
