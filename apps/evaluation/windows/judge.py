"""The window judge: a window's commanded aircraft, as a method flew them (`windows.tracks`), judged as the two-tier
model's stage D judges its windows (the user, 2026-11-15; one judge for every method, 2026-11-16).

**A flown aircraft's landing outcome** (`landing_judged`): its states and load factors on the 2 s rows from its start,
judged by the executor's events with the evaluation package's landing verdict (`landing_judge.outcome_of_track`), R its
landed runway on every row, G false; the speed at the crossing read as the tracks say (`windows.tracks.METAR`: a
ground speed plus the METAR headwind at the crossing's UTC; `NO_WIND`: as flown). A track that ends before its time
limit with no event is ``replay_ended``.

**An aircraft not flown** (`recorded_judged`; the optimizer's aircraft without a solution): ``no_solution`` (not landed,
in every share), on its record from its start in its window (judged by the position-only judge only to place the row
it leaves the scene at), answering for no loss (``silent``). One whose record ends at its start (window B's anchor: its
moved history ends there) leaves the scene at its start (the user, 2026-11-16).

**Separation** (`window_losses`) is stage D's (`traffic_windows.answering`): at each step of the window (every Δ
from its first row 0), the judged set is the commanded aircraft in the air — before its start on its record (window B's
anchor: its moved record; R from its record's words, G false), after it on its flown positions (R its landed runway, G
false, never over its threshold), and a commanded aircraft that landed in the Δ before the step once more, over its
threshold at its outcome's row (the wake minimum behind a commanded leader; the threshold rules on it, J14 and J15,
the only losses it answers for, the user 2026-11-23) — then the recorded aircraft
(`Window.others_at`). Of each loss, the commanded aircraft that answer are stage D's (`Answering`: those the rules make
responsible, and the commanded one of a loss that the records kept). Only an aircraft that flies its own rows and is not
silent answers: one in its record before its start and one that has answered already answer for nothing. An aircraft
is judged at the steps after its start and before its outcome's row (stage C judges no aircraft at the step it ends
in), and, landed, at the step over its threshold above. No method reacts to a loss here: an aircraft that answered
flies on, as stage D's silent aircraft does.

**The outcome** of an aircraft (`judged_line`) is ``lost_separation`` when it answered for a loss before its landing
outcome's row, else its landing outcome (``landing_outcome`` keeps the landing outcome in both cases).
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from typing import Any, Sequence

import numpy as np

from landing_judge import LANDED, TIMEOUT, outcome_of_track
from traffic_scene.runway_schedule import Separation
from traffic_windows.judge import scene_aircraft, scene_position_at, step_losses, traffic
from traffic_windows.kind_names import kind_of
from traffic_windows.recorded import Aircraft, AircraftAt, rows_position_at
from track_judge import NO_SOLUTION, REPLAY_ENDED, Judged, judge_track
from traffic_windows.multi import span_key
from traffic_windows.answering import Answering, classify
from vocabulary.masks.procedure import Final
from vocabulary.spec import VocabularySpec

from evaluation.windows.flights import Flyer, Landing, WindowFlight
from evaluation.windows.tracks import METAR, AircraftTrack, TrackWindow

#: An aircraft's outcome when it answered for a loss of separation before its landing outcome (stage D's name).
LOST_SEPARATION = "lost_separation"
#: The judge's fields of a window's line and of an aircraft in it (`judged_line`; a method's own field never takes one).
LINE_FIELDS = ("place", "airport", "kind", "span", "aircraft")
AIRCRAFT_FIELDS = ("key", "start_s", "limit_rows", "outcome", "landing_outcome", "end_row", "crossing", "separation",
                   "flown")


def landing_judged(track: AircraftTrack, flyer: Flyer, landing: Landing, spec: VocabularySpec, crossing_wind: str
                   ) -> Judged:
    """A flown aircraft's landing outcome (module docstring)."""
    if len(track.states) > flyer.limit_rows + 1:
        raise SystemExit(f"{flyer.key}: {len(track.states) - 1} rows after its start, beyond its limit of "
                         f"{flyer.limit_rows}")
    wind = landing.wind if crossing_wind == METAR else None
    outcome, end_row, crossing = outcome_of_track(track.states, track.load_factor, spec.step_s, landing.runway_index,
                                                  landing.geometry, spec, landing.typecode, wind)
    if outcome == TIMEOUT and end_row < flyer.limit_rows:
        outcome = REPLAY_ENDED
    return Judged(outcome, end_row, crossing, track.states[: end_row + 1], track.load_factor[: end_row + 1])


def recorded_judged(flyer: Flyer, landing: Landing, spec: VocabularySpec) -> tuple[Judged, np.ndarray]:
    """An aircraft not flown (module docstring): its judge and its record's rows from its start ``[rows, 3]``; a record
    that ends at its start leaves there (``no_solution`` at row 0, its one row its start; nothing reads its states)."""
    r = flyer.record
    first = r.row_at(flyer.start_s)
    track = np.column_stack((r.e_m, r.n_m, r.height_m))[first: first + flyer.limit_rows + 1].astype(np.float64)
    if len(track) == 1:
        return Judged(NO_SOLUTION, 0, None, np.empty((0, 0)), np.empty(0)), track
    judged = judge_track(landing.before, track, landing.geometry, landing.runway_index, landing.mass_kg,
                         landing.typecode, spec, landing.wind)
    return judged, track


def _flown(key: str, track: np.ndarray, row: int, runway_index: int, category: str | None, *, over: bool) -> Aircraft:
    """A commanded aircraft at its flown row ``row`` (``over``: over its threshold, once, after it landed)."""
    return Aircraft(key=key, at=tuple(track[row]), before=tuple(track[row - 1]), known=True, runway_index=runway_index,
                    category=category, last_step=over, go_around=False)


def window_losses(flight: WindowFlight, tracks: Sequence[np.ndarray], judged: Sequence[Judged], answering: Answering,
                  separation: Separation, finals: Sequence[Final], row_s: float,
                  silent: Sequence[bool] | None = None) -> list[dict[str, Any] | None]:
    """Each commanded aircraft's first loss of separation that it answers for (module docstring), None without one;
    ``tracks`` their positions from their starts, ``judged`` their landing outcomes, ``row_s`` the rows' step;
    ``silent`` (by aircraft) one that flies its rows but answers for nothing (an aircraft not flown, on its record)."""
    silent = [False] * len(flight.flyers) if silent is None else list(silent)
    if len(silent) != len(flight.flyers):
        raise ValueError(f"{len(silent)} silent flags for {len(flight.flyers)} commanded aircraft")
    window, interval = flight.window, flight.window.scene.interval_s
    found: list[dict[str, Any] | None] = [None] * len(flight.flyers)
    ends = [f.start_s + j.end_row * row_s for f, j in zip(flight.flyers, judged)]
    # where each was at a departure's roll start (the release): its track from its start, before it its record
    flown = {f.key: (lambda time, f=f, track=track: rows_position_at(track[:, 0], track[:, 1], f.start_s, row_s, time,
                                                                     f.key))
             for f, track in zip(flight.flyers, tracks)}
    position_at = scene_position_at(window.scene, [f.record for f in flight.flyers], flown)
    step = 0
    while window.step_s(step + 1) <= max(ends) + interval + 1e-6:
        step += 1
        time_s = window.step_s(step)
        present: list[tuple[int, Aircraft, bool]] = []          # (aircraft, its state, whether it answers)
        for k, (f, track, j) in enumerate(zip(flight.flyers, tracks, judged)):
            if time_s <= f.start_s + 1e-6:
                record = f.record
                if record.start_s <= time_s <= record.end_s:
                    present.append((k, record.at_step(time_s, interval)._replace(last_step=False), False))
                continue
            row = int(round((time_s - f.start_s) / row_s))
            if time_s < ends[k] - 1e-6:
                present.append((k, _flown(f.key, track, row, f.record.runway_index, f.record.category, over=False),
                                found[k] is None and not silent[k]))
            elif j.outcome == LANDED and time_s - interval < ends[k] - 1e-6:
                # over its threshold it answers only for the threshold rules on it (`answering.answers`)
                present.append((k, _flown(f.key, track, j.end_row, f.record.runway_index, f.record.category, over=True),
                                found[k] is None and not silent[k]))
        if not any(answers for _, _, answers in present):
            continue
        aircraft = scene_aircraft(AircraftAt.of([a for _, a, _ in present]), window.others_at(step))
        scene = traffic(aircraft, window.scene.geometry, separation, finals, row_s, time_s=time_s,
                        position_at=position_at)
        commanded = len(present)
        for loss in step_losses(scene, aircraft.last_step, separation, window.scene.judge):
            for place in answering(window, step, loss, aircraft, commanded):
                k, _, answers = present[place]
                if not answers or found[k] is not None:     # its first loss: one found earlier in this step
                    continue
                other = loss.j if loss.i == place else loss.i
                found[k] = {"step": step, "time_s": time_s - flight.flyers[k].start_s, "kind": loss.kind,
                            "relation": loss.relation, "other": aircraft.keys[other],
                            "pair": classify(loss, commanded),               # the class `Answering` reads
                            "required_m": loss.required_m, "distance_m": loss.distance_m,
                            "vertical_m": loss.vertical_m}
    return found


def judged_line(flight: WindowFlight, landings: Sequence[Landing], given: TrackWindow, answering: Answering,
                separation: Separation, finals: Sequence[Final], spec: VocabularySpec, crossing_wind: str
                ) -> tuple[dict[str, Any], list[np.ndarray]]:
    """One window's line (its place, airport, kind, span, and each commanded aircraft's key, start, limit, outcome,
    landing outcome, end row, crossing, loss, whether it was flown, and the method's fields) and its aircraft's judged
    positions ``[rows, 3]`` (a flown aircraft's flown rows, one not flown its record's rows from its start)."""
    keys = [f.key for f in flight.flyers]
    if [a.key for a in given.aircraft] != keys:
        raise SystemExit(f"window {given.place}: the tracks hold {[a.key for a in given.aircraft]}, the window {keys}")
    tracks, judged = [], []
    for flyer, landing, aircraft in zip(flight.flyers, landings, given.aircraft):
        if aircraft.flown:
            judged.append(landing_judged(aircraft, flyer, landing, spec, crossing_wind))
            tracks.append(np.asarray(aircraft.positions, dtype=np.float64))
        else:
            j, track = recorded_judged(flyer, landing, spec)
            judged.append(j)
            tracks.append(track)
    losses = window_losses(flight, tracks, judged, answering, separation, finals, spec.step_s,
                           silent=[not a.flown for a in given.aircraft])
    clash = sorted((set(given.extra) & set(LINE_FIELDS)) | {k for a in given.aircraft for k in a.extra
                                                             if k in AIRCRAFT_FIELDS})
    if clash:
        raise SystemExit(f"window {given.place}: the method's fields {clash} are the judge's")
    aircraft = []
    for flyer, j, loss, item in zip(flight.flyers, judged, losses, given.aircraft):
        landing_outcome = j.outcome if item.flown else NO_SOLUTION
        aircraft.append({"key": flyer.key, "start_s": flyer.start_s, "limit_rows": flyer.limit_rows,
                         "outcome": LOST_SEPARATION if loss is not None else landing_outcome,
                         "landing_outcome": landing_outcome, "end_row": j.end_row,
                         "crossing": j.crossing if item.flown else None, "separation": loss, "flown": item.flown,
                         **item.extra})
    line = {"place": given.place, "airport": flight.window.scene.geometry.code, "kind": kind_of(flight.window),
            "span": span_key(flight.window.span_s), "aircraft": aircraft, **given.extra}
    return line, tracks


def summed(lines: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """By airport, span and kind (each with ``all``): the windows, the commanded aircraft, each outcome, the landed and
    lost-separation shares of the aircraft, the landing outcomes (separation apart) and their landed share, the windows
    whose every aircraft landed, and the aircraft's losses by pair (stage D's `PAIRS`) and by kind of loss."""
    cells: dict[tuple[str, str, str], dict[str, Any]] = {}
    for line in lines:
        for key in product((line["airport"], "all"), (line["span"], "all"), (line["kind"], "all")):
            c = cells.setdefault(key, {"windows": 0, "aircraft": 0, "outcomes": Counter(), "landing_outcomes": Counter(),
                                       "windows_all_landed": 0, "loss_pairs": Counter(), "loss_kinds": Counter()})
            c["windows"] += 1
            c["aircraft"] += len(line["aircraft"])
            c["outcomes"].update(a["outcome"] for a in line["aircraft"])
            c["landing_outcomes"].update(a["landing_outcome"] for a in line["aircraft"])
            c["windows_all_landed"] += all(a["outcome"] == LANDED for a in line["aircraft"])
            c["loss_pairs"].update(a["separation"]["pair"] for a in line["aircraft"] if a["separation"])
            c["loss_kinds"].update(a["separation"]["kind"] for a in line["aircraft"] if a["separation"])
    out: dict[str, Any] = {}
    for (airport, span, kind), c in sorted(cells.items()):
        out.setdefault(airport, {}).setdefault(span, {})[kind] = {
            **{k: dict(v) if isinstance(v, Counter) else v for k, v in c.items()},
            "landed_share": c["outcomes"][LANDED] / c["aircraft"],
            "lost_separation_share": c["outcomes"][LOST_SEPARATION] / c["aircraft"],
            "landing_landed_share": c["landing_outcomes"][LANDED] / c["aircraft"]}
    return out
