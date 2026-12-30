"""The commanded aircraft of the selected windows as every method flies them and the judge judges them (`prepared`):
the same for a producer of tracks (`windows.run`, `windows.optimizer`) and for the judge (`windows.judged`).

**Each commanded aircraft** (`Flyer`) starts where every method of the windows starts it: at the time it is commanded
(the anchor's first predicted step t0 for the anchor and a taken-over aircraft; its own first predicted step for one
that joins later; `optimization/traffic/layer_window.py` reads the same rule). Its record holds its rows up to that time
(window B's anchor: its moved record, `traffic_windows.kinds.judged_window`); its time limit is the two-tier model's for
the same aircraft (`autopilot.start.Start.time_limit_s`, counted from its start; the executor spec ``executor`` flew
the artefact's closed-loop sentences, refused otherwise), with no go-around time; its mass and type are its flight
scenario's (`labeller.flights.rebuild_series`).

**What the landing judge reads of it** (`Landing`): its airport, landed runway, mass, type, the rows of its record
before its start (the two-tier start's observation, `observation_rows`: the velocity at the start) and the wind table of
its airport on the clock of its start (the window's time: a flight the window moves crosses at its moved time).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from judge.landing import CrossingWind
from judge.wind import load_wind_tables
from labeller.artefact import closed_loop_sentences
from labeller.flights import rebuild_series
from traffic_scene.grid import interval_rows
from traffic_windows.kinds import judged_window
from traffic_windows.recorded import Recorded
from traffic_windows.scene import Window
from ts_transformer.autopilot import replay
from ts_transformer.autopilot.start import Start, start_row
from ts_transformer.baselines.tracks import runway_table
from vocabulary.airport import AirportGeometry
from vocabulary.spec import VocabularySpec

from evaluation.windows.selection import Selection

#: A runway of the runway frame: its threshold east and north (m, airport frame), course (deg true) and threshold
#: elevation (m MSL), `ts_transformer.baselines.tracks.RUNWAY_FIELDS`.
RunwayFields = tuple[float, float, float, float]


@dataclass(frozen=True)
class Flyer:
    """One commanded aircraft of a window: its record (the history: its rows up to ``start_s``), the time it is
    commanded, its most predicted rows and its landed runway (the runway frame's)."""

    key: str
    record: Recorded
    start_s: float
    limit_rows: int
    runway: RunwayFields


@dataclass(frozen=True)
class WindowFlight:
    """A window as it is flown: the window (its recorded aircraft), its commanded aircraft in the window's order, and
    each candidate runway of its airport by index (a recorded aircraft's runway frame is its landed runway's)."""

    window: Window
    flyers: tuple[Flyer, ...]
    runways: Mapping[int, RunwayFields]


@dataclass(frozen=True)
class Landing:
    """What the landing judge reads of one commanded aircraft (module docstring)."""

    geometry: AirportGeometry
    runway_index: int
    mass_kg: float
    typecode: str
    before: np.ndarray
    wind: CrossingWind


def flyer_landing(flyer: Flyer, geometry: AirportGeometry, mass_kg: float, typecode: str, history_rows: int,
                  wind_table: Any) -> Landing:
    """The `Landing` of ``flyer``: the ``history_rows`` − 1 rows of its record before its start (as the single read's
    judge reads them), the wind table of its airport on the clock of its start."""
    r, start = flyer.record, flyer.record.row_at(flyer.start_s)
    before = np.column_stack((r.e_m, r.n_m, r.height_m))[start - history_rows + 1: start].astype(np.float64)
    return Landing(geometry, r.runway_index, mass_kg, typecode, before, CrossingWind(wind_table, flyer.start_s))


def observation_rows(interval: float, step_s: float) -> int:
    """The rows of the two-tier start's observation (the start's row and those before it) on the ``step_s`` rows."""
    return start_row(interval) * interval_rows(interval, step_s) + 1


def prepared(selection: Selection, executor: Path, metar_root: Path
             ) -> tuple[list[WindowFlight], list[list[Landing]], VocabularySpec]:
    """Each selected window's commanded aircraft (module docstring), what the landing judge reads of each, and the
    artefact's spec; refused by name before any aircraft is flown: an airport without a METAR table, an aircraft
    without a row before its limit."""
    windows, interval = selection.windows, selection.interval_s
    start = Start(selection.instructions, selection.split_name, interval, executor)
    spec, signals, geometries = start.words.spec, start.signals, start.geometries
    history_rows = observation_rows(interval, spec.step_s)
    sentences = closed_loop_sentences(selection.instructions, selection.split_name, interval, spec)
    tables = load_wind_tables(metar_root)
    missing = sorted({w.scene.geometry.code for w in windows} - set(tables))
    if missing:
        raise SystemExit(f"no METAR table under {metar_root} for {missing}")
    indices = sorted({i for w in windows for i in w.signal_indices})
    series = dict(zip(indices, rebuild_series(selection.instructions, [signals[i] for i in indices])))
    runways = runway_table(geometries)
    flights, landings = [], []
    for window in windows:
        geometry = window.scene.geometry
        by_index = {k: runways[(geometry.code, c.ident)] for k, c in enumerate(geometry.candidates)}
        judged, t0 = judged_window(window, selection.split.signals, spec.step_s), window.first_step_s
        flyers, landing = [], []
        for record, i, given in zip(judged.commanded_all, window.signal_indices, window.given_rows().tolist()):
            start_s = t0 if record.first_step_s <= t0 + 1e-6 else record.first_step_s
            limit_rows = int(start.time_limit_s(i, sentences[i], int(given)) // spec.step_s)
            if limit_rows < 1:
                raise SystemExit(f"{record.key}: no row to predict before its time limit")
            flyer = Flyer(record.key, record, start_s, limit_rows, by_index[record.runway_index])
            flyers.append(flyer)
            landing.append(flyer_landing(flyer, geometry, series[i].scenario.initial.m,
                                         replay.flown_typecode(series[i]), history_rows, tables[geometry.code]))
        flights.append(WindowFlight(window, tuple(flyers), by_index))
        landings.append(landing)
    return flights, landings, spec

