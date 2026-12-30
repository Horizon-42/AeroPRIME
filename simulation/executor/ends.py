"""Where a flight ends: the landing judge's tests. The judge reads them on every state row of a flight
(numpy, `judge._outcome`); the C++ executor stops a flight by the same tests on every cycle
(`cpp/include/autopilot/ends.hpp`, `cpp/src/flight.cpp`), and `judge.outcome_of` refuses a flight the two end at
different rows: an approach crossing of the runway in force R, ground contact (below R's threshold elevation, before or
past it; or below the ground of the airport's terrain grid farther than `TERRAIN_CONTACT_EXEMPT_M` from every
candidate's threshold, `terrain_contact`), a lined-up crossing of another candidate
with G false (inside that runway's own limit), a dynamics failure (the stall cut-off included) — or the time limit, which
is the executor's own.

Design: vocabulary.md §5.8 (D33, D79).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from final_approach.fas_geometry import fas_course_geometry
from vocabulary.airport import AirportGeometry, landing_cross_limit_m
from vocabulary.spec import VocabularySpec


def runway_lateral_limit_m(geometry: AirportGeometry, index: int, spec: VocabularySpec) -> float:
    """How far off candidate ``index``'s centreline an approach crossing may lie and still be ON the runway: its final
    approach segment's full-scale course half-width at the threshold (FAA Order 8260.58D Formula 3-1-1,
    `final_approach.fas_geometry`; 350 ft = 106.7 m on every candidate here), and never beyond the harvest's limit
    (`landing_cross_limit_m`: 1,000 m, half the spacing to a parallel)."""
    return min(fas_course_geometry(geometry.candidates[index].length_m).course_width_m,
               landing_cross_limit_m(geometry, index, spec.landing_cross_limit_m, spec.parallel_course_delta_deg))


def plane_crossed(before_m: Any, past_m: Any) -> Any:
    """A candidate's threshold plane crossed between a row ``before_m`` before it and the next row ``past_m``."""
    return (before_m > 0.0) & (past_m <= 0.0)


def crossing_ends(cross_m: Any, off_course_deg: Any, go_around: Any, runway_in_force: Any, landing_limit_m: Any,
                  on_runway_m: Any, spec: VocabularySpec) -> tuple[Any, Any]:
    """A crossing of a candidate's threshold plane, interpolated ``cross_m`` right of its centreline, at the row after
    it ``off_course_deg`` off its course, under the go-around state ``go_around``; ``runway_in_force``: the candidate is R.
    ``(approach, other)``: an approach crossing of R (G false, lined up, inside the landing screen's lateral limit
    ``landing_limit_m``: whether it is a landing the evaluation decides, `landing_judge.landing_verdict`) and a crossing of
    another candidate that ends the flight (G false, lined up with it, inside its runway limit ``on_runway_m``,
    `runway_lateral_limit_m`, at any height). While G is true no crossing is an event."""
    flying = np.logical_not(go_around) & (abs(off_course_deg) <= spec.lined_up_deg)
    approach = runway_in_force & flying & (abs(cross_m) <= landing_limit_m)
    other = np.logical_not(runway_in_force) & flying & (abs(cross_m) <= on_runway_m)
    return approach, other


def ground_contact(was_m: Any, before_m: Any, height_above_threshold_m: Any) -> Any:
    """Below R's threshold elevation, before or past R's threshold (the user, 2026-11-20: "任何情况触底都结束飞行"), at a
    row ``before_m`` before it, the row before it ``was_m`` before it — on every row but one that crosses R's threshold
    plane (`plane_crossed`: that crossing is the row's event)."""
    return (height_above_threshold_m < 0.0) & np.logical_not(plane_crossed(was_m, before_m))


#: How far from every candidate's threshold the terrain grid's ground is read (`terrain_contact`), m (the user,
#: 2026-11-21). Nearer, the 250 m cell's highest point is the runway's slope, its lights and the buildings beside it:
#: 0.8–4.1 % of the recorded train-day arrivals at KSJC, KSTL, KMSY are under it there, on the runway (within 6 m of
#: the centreline, 0–15 m above the threshold); farther, none of 45 000 (plan `flow_and_terrain_mask.zh.md` §2.5).
TERRAIN_CONTACT_EXEMPT_M = 2_000.0


def terrain_contact(height_msl_m: Any, ground_msl_m: Any, nearest_threshold_m: Any) -> Any:
    """Below the ground of the cell (``ground_msl_m``: the terrain grid's ``top_msl`` layer, `vocabulary.terrain`; the
    user 2026-11-21), MSL, at a row ``nearest_threshold_m`` from the nearest candidate's threshold — farther than
    `TERRAIN_CONTACT_EXEMPT_M` (nearer, `ground_contact` alone). It ends the flight as ground contact."""
    return (nearest_threshold_m > TERRAIN_CONTACT_EXEMPT_M) & (height_msl_m < ground_msl_m)


def dynamics_failure(finite: Any, speed_mps: Any, stalled: Any) -> Any:
    """The dynamics left: a state not finite (``finite`` false), no airspeed, or a cycle the dynamics' own stall cut-off
    bound in (``stalled``)."""
    return np.logical_not(finite) | (speed_mps <= 0.0) | stalled
