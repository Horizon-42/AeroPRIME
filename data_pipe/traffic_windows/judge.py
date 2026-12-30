"""The separation judge on the instruction language: the inputs of `inference.separation` from the aircraft of a traffic
window at one step, and the event of a window.

`inference.separation` reads, for each aircraft, its runway in force, its position on the approach clock, its track
less the course of that runway, its distance right of the runway's extended centreline, whether it is established and
its CWT category. Here they come from the vocabulary's runway geometry (`vocabulary.airport.relative_to_runway` on
the candidate runways of the artefact), from "established on the final" (`traffic_windows.established`) and from the 2 s
displacement before the row (`traffic_windows.motion.motion`); the rules are read as written (7110.65BB IFR: no visual approach
clearance, no visual separation).

The commanded aircraft is aircraft 0 of the `Traffic`, the other aircraft follow in the scene's order. **The event of a
window** is the first loss of separation for which the commanded aircraft is responsible (`commanded_loss`): a pair that
`separation.losses` finds lost with the commanded aircraft among the responsible, or, when another aircraft is over
its threshold, the on-approach wake minimum behind it with the commanded aircraft as its follower
(`separation.wake_at_threshold`). A recorded aircraft is over its threshold at its last step in the air
(`recorded.AircraftAt.last_step`: its last row is the last before the observed crossing, so the crossing falls within
one Δ after that step).

Design: post_training.md §3, §8, §9 (D92, D262); prior.md §7; vocabulary.md §6; multi_control.md (D149).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from traffic_scene.runway_schedule import Separation
from traffic_scene.separation import Judged, Loss, Traffic, step_judged as judged_at, step_losses as losses_at
from vocabulary.airport import AirportGeometry, relative_to_runway
from traffic_windows.established import established
from traffic_windows.recorded import AircraftAt
from traffic_windows.runways import approach_clock_m
from traffic_windows.scene import Window
from traffic_windows.motion import motion
from vocabulary.masks.procedure import Final


def joined(own: AircraftAt, others: AircraftAt) -> AircraftAt:
    """The commanded aircraft (one) and the other aircraft of a step as one set, the commanded aircraft first."""
    if len(own) != 1:
        raise ValueError(f"one commanded aircraft, not {len(own)}")
    return scene_aircraft(own, others)


def scene_aircraft(commanded: AircraftAt, others: AircraftAt) -> AircraftAt:
    """The commanded aircraft (one or more) and the other aircraft of a step as one set,
    the commanded aircraft first, in their order."""
    own = commanded
    return AircraftAt(keys=own.keys + others.keys, at=np.concatenate((own.at, others.at)),
                      before=np.concatenate((own.before, others.before)),
                      known=np.concatenate((own.known, others.known)),
                      runway_index=np.concatenate((own.runway_index, others.runway_index)),
                      category=own.category + others.category, last_step=np.concatenate((own.last_step, others.last_step)),
                      go_around=np.concatenate((own.go_around, others.go_around)))


def traffic(aircraft: AircraftAt, geometry: AirportGeometry, separation: Separation, finals: Sequence[Final],
            step_s: float) -> Traffic:
    """`separation.Traffic` of ``aircraft`` at one step (module docstring), each one's G its ``go_around``."""
    moving = motion(aircraft.at, aircraft.before, aircraft.known, step_s)
    count = len(aircraft)
    along, off_course, right = np.full(count, np.nan), np.full(count, np.nan), np.full(count, np.nan)
    runways: list[str | None] = [None] * count
    for k in np.flatnonzero(aircraft.runway_index >= 0):
        if not moving.known[k]:
            raise ValueError(f"{aircraft.keys[k]} has a runway in force and no motion: R is in force only after the "
                             "first predicted step, 16 s after row 0")
        index = int(aircraft.runway_index[k])
        relative = relative_to_runway(aircraft.at[k, 0], aircraft.at[k, 1], moving.track_deg[k], 0.0,
                                      geometry.candidates[index])
        runways[k] = geometry.candidates[index].ident
        along[k] = float(approach_clock_m(separation, geometry, index, aircraft.at[k, 0], aircraft.at[k, 1]))
        off_course[k] = float(relative.track_minus_course_deg)
        right[k] = float(relative.right_of_course_m)
    return Traffic(e_m=aircraft.at[:, 0].copy(), n_m=aircraft.at[:, 1].copy(), height_m=aircraft.at[:, 2].copy(),
                   runway=tuple(runways), along_m=along, track_minus_course_deg=off_course, right_of_course_m=right,
                   established=established(aircraft, geometry, finals, step_s), category=aircraft.category)


def step_losses(scene: Traffic, over_threshold: np.ndarray, separation: Separation) -> list[Loss]:
    """Every loss of separation at this step, each with its two aircraft and the ones the rules make responsible (a
    caller applies its own rule of who is responsible): the pairs lost (`separation.losses`), then, for each aircraft
    over its threshold now (``over_threshold`` ``[N]`` bool), the on-approach wake minimum behind it
    (`separation.wake_at_threshold`); the loop is `traffic_scene.separation.step_losses`."""
    return losses_at(scene, np.flatnonzero(over_threshold), separation)


def step_judged(scene: Traffic, over_threshold: np.ndarray, separation: Separation
                ) -> tuple[list[Judged], list[Loss]]:
    """`step_losses`, and every pair judged at this step, lost or not, each with its margin (`separation.Judged`); the
    pairs are judged once."""
    return judged_at(scene, np.flatnonzero(over_threshold), separation)


def answered_loss(found: list[Loss], aircraft: int) -> Loss | None:
    """The first of the losses ``found`` (`step_losses`) for which aircraft ``aircraft`` is responsible, None without
    one."""
    return next((loss for loss in found if aircraft in loss.responsible), None)


def commanded_loss(scene: Traffic, over_threshold: np.ndarray, separation: Separation) -> Loss | None:
    """The first loss of separation at this step for which the commanded aircraft (aircraft 0) is responsible (module
    docstring), None without one; ``over_threshold`` ``[N]`` bool, the aircraft over their thresholds now."""
    return answered_loss(step_losses(scene, over_threshold, separation), 0)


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
    scene = traffic(aircraft, window.scene.geometry, separation, finals, step_s)
    return commanded_loss(scene, aircraft.last_step, separation)


def opens_inside_loss(window: Window, separation: Separation, finals: Sequence[Final], step_s: float) -> bool:
    """Whether ``window`` opens inside a loss of separation that its commanded aircraft is responsible for: at its first
    predicted step, on its record, with no runway in force — the loop's state there (`loss_at_first_step`). Such a
    window is left out of the draw, real or augmented: whatever the model says, it is judged lost at the first row
    flown (58 of 40,530 train windows when it was measured)."""
    return loss_at_first_step(window, separation, finals, step_s, recorded_runway=False) is not None
