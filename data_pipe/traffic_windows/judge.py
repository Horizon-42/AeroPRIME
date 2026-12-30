"""The separation judge on the instruction language: the inputs of `inference.separation` from the aircraft of a traffic
window at one step, and the event of a window.

`inference.separation` reads, for each aircraft, its runway in force, its position on the approach clock, its track
less the course of that runway, its distance right of the runway's extended centreline, whether it is established, its
CWT category, its track and ground speed; for a departure its departure runway, the time since its lift-off, its
distance past that runway's threshold (along its course and straight), the runway's length (a candidate runway's;
none for another runway) and its first turn (`Recorded.departure_turn_deg`, from its record); and the airport's candidate runways (their thresholds, courses and lengths: 3-10-4 a, 5-8-5 d). Here they come from the vocabulary's runway geometry (`vocabulary.airport.relative_to_runway` on
the candidate runways of the artefact), from "established on the final" (`traffic_windows.established`) and from the 2 s
displacement before the row (`traffic_windows.motion.motion`); the rules are read as written (7110.65BB IFR: no visual approach
clearance, no visual separation).

**The release** (5-8-4, `Traffic.before_at_roll_m`; design `docs/simulation/traffic_scene/judge_rules.md` §4 M2, §5):
for each departure within `DEPARTURE_RULES_S` of its lift-off and each aircraft with a runway in force, that
aircraft's distance before the threshold of that runway (on the approach clock, as now) at the departure's roll start
(`DEPARTURE_ROLL_S` before its lift-off), from where it was then: the caller's ``position_at(key, utc_s)`` (`PositionAt`;
`scene_position_at` for a scene's records and the tracks flown); +inf where it was not in the air then.

The commanded aircraft is aircraft 0 of the `Traffic`, the other aircraft follow in the scene's order. **The event of a
window** is the first loss of separation for which the commanded aircraft is responsible (`commanded_loss`), under the
judge contract of the window's scene (`Scene.judge`): a pair lost with the commanded aircraft among the responsible, or
a threshold rule's loss on another aircraft over its threshold with the commanded aircraft among the responsible. A recorded aircraft is over its threshold at its last step in the air
(`recorded.AircraftAt.last_step`: its last row is the last before the observed crossing, so the crossing falls within
one Δ after that step).

Design: post_training.md §3, §8, §9 (D92, D262); prior.md §7; vocabulary.md §6; multi_control.md (D149).
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np

from traffic_scene.judge_rules import JudgeContract
from traffic_scene.runway_schedule import Separation
from traffic_scene.separation import (DEPARTURE_ROLL_S, DEPARTURE_RULES_S, Judged, Loss, Traffic,
                                      step_judged as judged_at, step_losses as losses_at)
from vocabulary.airport import AirportGeometry, departure_place, relative_to_runway
from traffic_windows.established import established
from traffic_windows.recorded import AircraftAt, Recorded
from traffic_windows.runways import approach_clock_m
from traffic_windows.scene import Window
from traffic_windows.motion import motion
from vocabulary.masks.procedure import Final
from vocabulary.masks.separation import runway_lines


#: Where an aircraft (by key) was at a UTC time: (east, north) on the airport chart, None when it was not in the air
#: then (module docstring, the release).
PositionAt = Callable[[str, float], "tuple[float, float] | None"]


def scene_position_at(scene, records: Sequence[Recorded] = (),
                      flown: Mapping[str, Callable[[float], "tuple[float, float] | None"]] = MappingProxyType({})
                      ) -> PositionAt:
    """`PositionAt` of a scene's aircraft: a track flown (``flown``, by key: None before its first row) where it holds
    the time, else the record — ``records`` (a window's commanded ones, `Window.commanded_all`: moved as the window
    moves them) or the scene's (``scene.flight``, moved in a moved or compressed scene)."""
    own = {record.key: record for record in records}

    def at(key: str, time_s: float):
        if key in flown:
            where = flown[key](time_s)
            if where is not None:
                return where
        return (own[key] if key in own else scene.flight(key)).position_at(time_s)

    return at


def releases(aircraft: AircraftAt, geometry: AirportGeometry, separation: Separation, time_s: float,
             position_at: PositionAt) -> np.ndarray:
    """``[N, N]`` the release of ``aircraft`` at ``time_s`` (module docstring; `Traffic.before_at_roll_m`): NaN but
    for a departure within its minute that has begun its roll (row; a holding departure's roll start is still to come)
    and an aircraft with a runway in force (column)."""
    count = len(aircraft)
    out = np.full((count, count), np.nan)
    said = np.flatnonzero(aircraft.runway_index >= 0)
    for d, off in enumerate(aircraft.departure_runway):
        if off is None or not -DEPARTURE_ROLL_S <= aircraft.since_liftoff_s[d] < DEPARTURE_RULES_S:
            continue
        roll_s = time_s - float(aircraft.since_liftoff_s[d]) - DEPARTURE_ROLL_S
        for a in said:
            where = position_at(aircraft.keys[a], roll_s)
            if where is None:
                out[d, a] = math.inf
                continue
            index = int(aircraft.runway_index[a])
            out[d, a] = (separation.threshold_clock_m(geometry.candidates[index].ident)
                         - float(approach_clock_m(separation, geometry, index, where[0], where[1])))
    return out


def joined(own: AircraftAt, others: AircraftAt) -> AircraftAt:
    """The commanded aircraft (one) and the other aircraft of a step as one set, the commanded aircraft first."""
    if len(own) != 1:
        raise ValueError(f"one commanded aircraft, not {len(own)}")
    return scene_aircraft(own, others)


def scene_aircraft(commanded: AircraftAt, others: AircraftAt) -> AircraftAt:
    """The commanded aircraft (one or more) and the other aircraft of a step as one set,
    the commanded aircraft first, in their order."""
    return concat_aircraft([commanded, others])


def concat_aircraft(parts: Sequence[AircraftAt]) -> AircraftAt:
    """Several sets of aircraft as one set, in their order."""
    def tuples(name: str) -> tuple:
        return tuple(value for part in parts for value in getattr(part, name))

    def arrays(name: str) -> np.ndarray:
        return np.concatenate([getattr(part, name) for part in parts])

    return AircraftAt(keys=tuples("keys"), at=arrays("at"), before=arrays("before"), known=arrays("known"),
                      runway_index=arrays("runway_index"), category=tuples("category"), last_step=arrays("last_step"),
                      go_around=arrays("go_around"), departure_runway=tuples("departure_runway"),
                      since_liftoff_s=arrays("since_liftoff_s"), kind=tuples("kind"),
                      departure_turn_deg=arrays("departure_turn_deg"))


class SceneAt(NamedTuple):
    """One scene to judge at one step (`traffics`): its aircraft, its airport's geometry, minima and finals (the finals
    in the order of the candidate runways), its UTC time and where its aircraft were (``position_at``, the release)."""

    aircraft: AircraftAt
    geometry: AirportGeometry
    separation: Separation
    finals: Sequence[Final]
    time_s: float
    position_at: PositionAt


def traffic(aircraft: AircraftAt, geometry: AirportGeometry, separation: Separation, finals: Sequence[Final],
            step_s: float, *, time_s: float, position_at: PositionAt) -> Traffic:
    """`separation.Traffic` of ``aircraft`` at one step, at UTC ``time_s`` (module docstring), each one's G its
    ``go_around``, the release from ``position_at`` (`releases`)."""
    return traffics([SceneAt(aircraft, geometry, separation, finals, time_s, position_at)], step_s)[0]


def traffics(scenes: Sequence[SceneAt], step_s: float) -> list[Traffic]:
    """`traffic` of each of ``scenes`` (a window loop's windows at one tick), in their order.

    The scenes of one airport (the same geometry, minima and finals) are computed together: the values of all their
    aircraft in one array for each candidate runway (`_own_values`, `established`). An aircraft's values are its own
    alone (each is elementwise arithmetic on its own position and motion), so each scene's `Traffic` is the one
    `traffic` gives it alone. The release (`releases`) reads each scene's own ``position_at`` and is computed scene by
    scene."""
    airports: dict[tuple[int, int, int], list[int]] = {}
    for i, scene in enumerate(scenes):
        airports.setdefault((id(scene.geometry), id(scene.separation), id(scene.finals)), []).append(i)
    out: list[Traffic | None] = [None] * len(scenes)
    for members in airports.values():
        first = scenes[members[0]]
        everyone = concat_aircraft([scenes[i].aircraft for i in members])
        values = _own_values(everyone, first.geometry, first.separation, step_s)
        held = established(everyone, first.geometry, first.finals, step_s)
        lines = runway_lines(first.geometry)
        start = 0
        for i in members:
            scene = scenes[i]
            part = slice(start, start + len(scene.aircraft))
            start = part.stop
            out[i] = _traffic(scene.aircraft, lines, {name: value[part] for name, value in values.items()},
                              established=held[part],
                              before_at_roll_m=releases(scene.aircraft, scene.geometry, scene.separation, scene.time_s,
                                                        scene.position_at))
    return out


def traffic_of(aircraft: AircraftAt, geometry: AirportGeometry, separation: Separation, step_s: float, *,
               established: np.ndarray, before_at_roll_m: np.ndarray) -> Traffic:
    """`traffic` with each aircraft's ``established`` (`traffic_windows.established`) and the release
    (``before_at_roll_m``, `releases`) given: what a step's scene reads that its aircraft alone do not hold (the edge
    features' reference stores them, `ts_transformer.post.conformance`)."""
    return _traffic(aircraft, runway_lines(geometry), _own_values(aircraft, geometry, separation, step_s),
                    established=established, before_at_roll_m=before_at_roll_m)


def _own_values(aircraft: AircraftAt, geometry: AirportGeometry, separation: Separation, step_s: float
                ) -> dict[str, Any]:
    """The values of `Traffic` that each aircraft of ``aircraft`` holds alone, by field name (the runway in force as a
    tuple, every other value ``[N]``): its runway in force, its position on the approach clock, its track less the
    course and its distance right of the course; a departure's distance past its threshold, from its threshold and its
    runway's length; its track and ground speed. Computed for all the aircraft of one candidate runway at once."""
    moving = motion(aircraft.at, aircraft.before, aircraft.known, step_s)
    count = len(aircraft)
    east, north = aircraft.at[:, 0], aircraft.at[:, 1]
    said = aircraft.runway_index >= 0
    if np.any(said & ~moving.known):
        k = int(np.flatnonzero(said & ~moving.known)[0])
        raise ValueError(f"{aircraft.keys[k]} has a runway in force and no motion: R is in force only after the "
                         "first predicted step, 16 s after row 0")
    along, off_course, right = np.full(count, np.nan), np.full(count, np.nan), np.full(count, np.nan)
    runways: list[str | None] = [None] * count
    for index in np.unique(aircraft.runway_index[said]).tolist():
        k = np.flatnonzero(aircraft.runway_index == index)
        candidate = geometry.candidates[index]
        relative = relative_to_runway(east[k], north[k], moving.track_deg[k], 0.0, candidate)
        along[k] = approach_clock_m(separation, geometry, index, east[k], north[k])
        off_course[k] = relative.track_minus_course_deg
        right[k] = relative.right_of_course_m
        for j in k.tolist():
            runways[j] = candidate.ident
    past, distance, length = np.full(count, np.nan), np.full(count, np.nan), np.full(count, np.nan)
    off = np.array([ident if ident is not None else "" for ident in aircraft.departure_runway], dtype=object)
    for candidate in geometry.candidates:   # a departure off a candidate runway: where it is from its threshold (3-10-3 a2)
        k = np.flatnonzero(off == candidate.ident)
        if k.size:
            past[k], distance[k] = departure_place(candidate, east[k], north[k])
            length[k] = candidate.length_m
    return {"runway": tuple(runways), "along_m": along, "track_minus_course_deg": off_course,
            "right_of_course_m": right, "past_threshold_m": past, "from_threshold_m": distance, "runway_length_m": length,
            "track_deg": np.where(moving.known, moving.track_deg, np.nan),
            "ground_speed_mps": np.where(moving.known, moving.ground_speed_mps, np.nan)}


def _traffic(aircraft: AircraftAt, lines: Mapping[str, Any], values: Mapping[str, Any], *, established: np.ndarray,
             before_at_roll_m: np.ndarray) -> Traffic:
    """The `Traffic` of ``aircraft`` from their own values (`_own_values`, theirs alone), ``established`` and the
    release; ``lines`` the airport's runway lines (`runway_lines`, shared by the scenes of one airport)."""
    return Traffic(e_m=aircraft.at[:, 0].copy(), n_m=aircraft.at[:, 1].copy(), height_m=aircraft.at[:, 2].copy(),
                   runway=tuple(values["runway"]), along_m=values["along_m"],
                   track_minus_course_deg=values["track_minus_course_deg"],
                   right_of_course_m=values["right_of_course_m"], established=np.asarray(established, dtype=bool),
                   category=aircraft.category, departure_runway=aircraft.departure_runway,
                   since_liftoff_s=aircraft.since_liftoff_s.copy(), past_threshold_m=values["past_threshold_m"],
                   from_threshold_m=values["from_threshold_m"], runway_length_m=values["runway_length_m"],
                   track_deg=values["track_deg"], ground_speed_mps=values["ground_speed_mps"],
                   runway_lines=lines, before_at_roll_m=np.asarray(before_at_roll_m, dtype=np.float64),
                   departure_turn_deg=np.asarray(aircraft.departure_turn_deg, dtype=np.float64).copy())


def step_losses(scene: Traffic, over_threshold: np.ndarray, separation: Separation, contract: JudgeContract
                ) -> list[Loss]:
    """Every loss of separation at this step under ``contract`` (the window's scene's judge, `Scene.judge`), each with
    its two aircraft and the ones the rules make responsible (a caller applies its own rule of who is responsible): the
    pairs lost, then, for each aircraft over its threshold now (``over_threshold`` ``[N]`` bool), the losses of the
    contract's threshold rules on it; the loop is `traffic_scene.separation.step_losses`."""
    return losses_at(scene, np.flatnonzero(over_threshold), separation, contract)


def step_judged(scene: Traffic, over_threshold: np.ndarray, separation: Separation, contract: JudgeContract
                ) -> tuple[list[Judged], list[Loss]]:
    """`step_losses`, and every pair judged at this step, lost or not, each with its margin (`separation.Judged`); the
    pairs are judged once."""
    return judged_at(scene, np.flatnonzero(over_threshold), separation, contract)


def answered_loss(found: list[Loss], aircraft: int) -> Loss | None:
    """The first of the losses ``found`` (`step_losses`) for which aircraft ``aircraft`` is responsible, None without
    one."""
    return next((loss for loss in found if aircraft in loss.responsible), None)


def commanded_loss(scene: Traffic, over_threshold: np.ndarray, separation: Separation, contract: JudgeContract
                   ) -> Loss | None:
    """The first loss of separation at this step under ``contract`` for which the commanded aircraft (aircraft 0) is
    responsible (module docstring), None without one; ``over_threshold`` ``[N]`` bool, the aircraft over their
    thresholds now."""
    return answered_loss(step_losses(scene, over_threshold, separation, contract), 0)


def loss_at_first_step(window: Window, separation: Separation, finals: Sequence[Final], step_s: float, *,
                       recorded_runway: bool) -> Loss | None:
    """The loss of separation that ``window``'s commanded aircraft is responsible for at its first predicted step, on
    its record (for the census of the windows that open inside a loss). With ``recorded_runway`` False the aircraft has
    no runway in force there, as in the loop (its first runway word is said at that step); with it True, its recorded
    runway is in force (what the first row judged after its runway word can show at most)."""
    own = window.commanded
    time_s = window.first_step_s
    seen = own.at_step(time_s, window.scene.interval_s)
    runway = own.runway_index if recorded_runway else -1
    aircraft = joined(AircraftAt.of([seen._replace(runway_index=runway, last_step=False, go_around=False)]),
                      window.scene.others_at(time_s, own.key))
    scene = traffic(aircraft, window.scene.geometry, separation, finals, step_s, time_s=time_s,
                    position_at=scene_position_at(window.scene, window.commanded_all))
    return commanded_loss(scene, aircraft.last_step, separation, window.scene.judge)


def opens_inside_loss(window: Window, separation: Separation, finals: Sequence[Final], step_s: float) -> bool:
    """Whether ``window`` opens inside a loss of separation that its commanded aircraft is responsible for: at its first
    predicted step, on its record, with no runway in force — the loop's state there (`loss_at_first_step`). Such a
    window is left out of the draw, real or augmented: whatever the model says, it is judged lost at the first row
    flown (58 of 40,530 train windows when it was measured)."""
    return loss_at_first_step(window, separation, finals, step_s, recorded_runway=False) is not None
