"""The speed-word mask: a feasibility mask of a caller on the speed primitive (the speed column) of the commanded
aircraft, from the aircraft next ahead of it on the approach clock. A campaign chooses one of three rules
(`SPEED_MASKS`): `CROSSING` (`speed_check`, the default), `LEAST_GAP` (`least_gap_check`) and `IFR_SEPARATION`, which
puts the separation mask in its place (`vocabulary.masks.separation`) and adds the speed floor.

THE SPEED FLOOR (under `IFR_SEPARATION`). A commanded aircraft is never given a speed word below the lower edge of
its type's approach-speed window: the lower flap configuration's published approach speed, indicated, at the maximum
landing weight, scaled by the square root of its mass over that weight (the executor's own lower edge at a load
factor of 1, `executor.speed.approach_floor_ias_mps`), flown as the true airspeed at its present height
(`speed_floor_check`). A speed word is a ground speed, flown as the airspeed ``V_g / cos γ`` (no wind), so a word at
or above the floor is never flown below it. "Unchanged" and "unspecified" (the pilot's own speed, the middle of the
window) are never masked. A type that publishes no approach speed has no floor (nothing masked). Why: below the
window, the executor flies down to the stall speed itself (it asks no speed below it, with no margin), and a climb
then stalls.

THE RULE `CROSSING`. It applies only when the commanded aircraft and the aircraft next ahead of it on the approach
clock (on the same runway, or a pair separated as one: `Separation.one_runway`) are both established on their finals,
and while the commanded aircraft is more than `ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M` (9,260 m, 5 NM: 7110.65BB 5-7-1
b.4) from its threshold. Both aircraft are predicted to the time when the aircraft ahead crosses its threshold, each
along its course from its present speed along the course toward its speed target at the executor's rate
(`VocabularySpec.speed_accel_max_mps2`), holding the target once reached. A speed word whose
predicted gap on the approach clock is then less than the distance the rules require there (`Separation.distance_nm`)
is masked. When every word falls short, nothing is masked. When the aircraft ahead does not move toward its threshold
(its speed along its course is not positive: a recorded aircraft whose 2 s displacement is 0 or backward), its crossing
is not predicted, and nothing is masked.

**The prediction is an approximation, stated**: a constant rate, no turn, descent or wind acting on the speed. The
speeds are ground speeds along the course (the ground speed of the 2 s displacement × cos(track − course)), as the
speed words are ground-speed targets. A recorded aircraft has no speed word: its target is its present
speed along its course. "Unchanged" and "unspecified" (the pilot's own speed, which the mask cannot predict) are never
masked.

THE RULE `LEAST_GAP`. It applies when the commanded aircraft and the aircraft next ahead of it
are both established and the one ahead moves toward its threshold, at every distance from the threshold. The two are
predicted as above, each toward a target that the caller gives (``targets_mps``: the target of each aircraft of the
scene, NaN where its present speed is held), and a word is masked when the LEAST gap on the approach clock from now to
the crossing is less than the distance required: the gap moves as a quadratic in each piece between the times when one
of the two reaches its target, so the least gap is found exactly at the ends of the pieces and where the two speeds are
equal. Every word is predicted: a speed value is its own target, "unspecified" the caller's ``unspecified_mps`` (the
executor's target of it for this aircraft), "unchanged" the aircraft's own target in force (``targets_mps[0]``); a word
whose target is NaN (in a go-around, or a type without a published approach speed) is not
predicted and never masked. A leader whose target is NaN holds its present speed, and `SpeedCheck.held_leader` says so.
The caller's targets are the present's: no future position or speed of a recorded aircraft is read.

Part of the shared simulation beside the grammar and the procedure masks: it reads only the
separation rules (`traffic_scene`) and the vocabulary. Stage D's window loop (`campaign/window_loop.py`) applies it.

Both rules are computed in C++ (`vocabulary._masks_cpp.speed_word_mask`, `cpp/src/separation/speed.cpp`): this module
finds the aircraft ahead (`next_ahead`), reads the separation rules (the distance required, the thresholds on the
approach clock) and each speed word's target, and hands them over.

Design: training.md §5; prior.md §4; vocabulary.md §6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from geokit import NM_M

from traffic_scene.runway_schedule import Separation
from traffic_scene.separation import Traffic, next_ahead
from vocabulary import _masks_cpp as cpp
from vocabulary.grammar import column_words
from vocabulary.masks.procedure import MISSED_PROCEDURE_RULES
from vocabulary.spec import ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M
from vocabulary.words import SPEED, UNCHANGED, Words

#: The rules of the speed mask (module docstring), a campaign's setting ``masks.speed``: the first is the default.
#: `IFR_SEPARATION` replaces the speed mask by the separation mask (`vocabulary.masks.separation`; one
#: setting, so that a campaign flies under one of them only) and lays the speed floor on the speed column (module
#: docstring, THE SPEED FLOOR).
CROSSING, LEAST_GAP, IFR_SEPARATION = "crossing", "least-gap", "ifr-separation"
SPEED_MASKS = (CROSSING, LEAST_GAP, IFR_SEPARATION)


def require_speed_mask(speed_mask: str, procedure_rules: str) -> None:
    """Refuse ``speed_mask`` if it is not one of `SPEED_MASKS`, or if it is `IFR_SEPARATION` under procedure rules
    ``procedure_rules`` other than `MISSED_PROCEDURE_RULES` (rule 14 holds its go-around under the missed approach
    altitude straight). Every setting that names the two calls it, and so does each window loop."""
    if speed_mask not in SPEED_MASKS:
        raise ValueError(f"speed_mask {speed_mask!r} is none of {SPEED_MASKS}")
    if speed_mask == IFR_SEPARATION and procedure_rules != MISSED_PROCEDURE_RULES:
        raise ValueError(f"speed_mask {IFR_SEPARATION!r} is flown with the procedure rules {MISSED_PROCEDURE_RULES!r} "
                         f"only (rule 14 holds its go-around under the missed approach altitude straight), not "
                         f"{procedure_rules!r}")


@dataclass(frozen=True)
class SpeedCheck:
    """The mask on the commanded aircraft (module docstring): the words of the speed column it permits
    (`grammar.column_words` order) and, where it applies (or where the aircraft ahead does not move toward its
    threshold), the aircraft ahead, each word's predicted gap (`LEAST_GAP`: its least gap; NaN for the
    words it does not predict), the distance required, whether every word fell short (then nothing is masked) and,
    under `LEAST_GAP`, whether the leader held its present speed."""

    permitted: np.ndarray
    applies: bool
    leader: int | None = None
    gaps_m: np.ndarray | None = None
    required_m: float = math.nan
    fallback: bool = False
    #: `LEAST_GAP` only: the leader's target was NaN, so it was predicted at its present speed
    held_leader: bool = False


def along_course_speeds(ground_speed_mps: np.ndarray, scene: Traffic) -> np.ndarray:
    """``[N]``: each aircraft's ground speed along the course of its R (module docstring), NaN without R in force, from
    its ground speed (`traffic_windows.motion.motion`'s) and the `Traffic` of the same aircraft (`traffic_windows.judge.traffic`); each
    value its aircraft's alone, computed once for a window's aircraft."""
    return ground_speed_mps * np.cos(np.radians(scene.track_minus_course_deg))


def speed_check(scene: Traffic, along_speed_mps: np.ndarray, separation: Separation, words: Words,
                n_candidates: int) -> SpeedCheck:
    """The speed-word mask on the commanded aircraft (aircraft 0 of ``scene``, module docstring, `CROSSING`);
    ``along_speed_mps`` each aircraft's ground speed along the course of its R (`_masks_cpp.speed_word_mask`)."""
    nothing = np.full(len(scene.e_m), np.nan)
    return _check(cpp.SPEED_CROSSING, scene, along_speed_mps, nothing, math.nan, separation, words, n_candidates)


def least_gap_check(scene: Traffic, along_speed_mps: np.ndarray, targets_mps: np.ndarray, unspecified_mps: float,
                    separation: Separation, words: Words, n_candidates: int) -> SpeedCheck:
    """The speed-word mask on the commanded aircraft (aircraft 0 of ``scene``) under `LEAST_GAP` (module docstring):
    ``along_speed_mps`` each aircraft's ground speed along the course of its R, ``targets_mps`` each one's target (NaN:
    its present speed held), ``unspecified_mps`` aircraft 0's target of "unspecified" (NaN: its type publishes none)
    (`_masks_cpp.speed_word_mask`)."""
    return _check(cpp.SPEED_LEAST_GAP, scene, along_speed_mps, targets_mps, unspecified_mps, separation, words,
                  n_candidates)


def _check(rule: int, scene: Traffic, along_speed_mps: np.ndarray, targets_mps: np.ndarray, unspecified_mps: float,
           separation: Separation, words: Words, n_candidates: int) -> SpeedCheck:
    """The inputs of `_masks_cpp.speed_word_mask` from the scene and the separation rules: aircraft 0 and the aircraft
    next ahead of it (`next_ahead`; a runway's threshold on the approach clock is read only for an established
    aircraft or the leader, which has a runway in force), the distance the rules require between them, and each speed
    word's target."""
    def aircraft(k: int, threshold_m: float) -> tuple[bool, float, float, float, float]:
        return (bool(scene.established[k]), float(scene.along_m[k]), float(along_speed_mps[k]), float(targets_mps[k]),
                threshold_m)

    own = aircraft(0, separation.threshold_clock_m(scene.runway[0]) if scene.established[0] else math.nan)
    leader = next_ahead(scene, 0, separation)
    ahead, required = None, math.nan
    if leader is not None:
        ahead = aircraft(leader, separation.threshold_clock_m(scene.runway[leader]))
        required = separation.distance_nm(scene.runway[leader], scene.category[leader], scene.runway[0],
                                          scene.category[0]) * NM_M
    permitted, gaps, state, fallback, held = cpp.speed_word_mask(
        rule, own, ahead, required, _word_mps(words, n_candidates), unspecified_mps, words.spec.speed_accel_max_mps2,
        ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M)
    if state == cpp.SPEED_NOT_APPLIED:
        return SpeedCheck(permitted, applies=False)
    if state == cpp.SPEED_LEADER_STILL:
        return SpeedCheck(permitted, applies=False, leader=leader)
    return SpeedCheck(permitted, applies=True, leader=leader, gaps_m=gaps, required_m=required, fallback=fallback,
                      held_leader=held)


def speed_floor_check(floor_mps: float, words: Words, n_candidates: int) -> np.ndarray:
    """The speed floor (module docstring) of a commanded aircraft whose floor, as the true airspeed at its present
    height, is ``floor_mps``: the speed words it permits (`grammar.column_words` order) — "unchanged", "unspecified"
    and each value at or above the floor; every word where the floor is NaN (a type with no published approach
    speed)."""
    targets = _word_mps(words, n_candidates)
    return np.isnan(targets) | ~(targets < floor_mps)


def _word_mps(words: Words, n_candidates: int) -> np.ndarray:
    """Each speed word's target in `grammar.column_words` order: NaN for "unchanged" (place 0) and "unspecified"."""
    return np.array([math.nan if w == UNCHANGED or words.speed_mps(int(w)) is None else words.speed_mps(int(w))
                     for w in column_words(SPEED, words, n_candidates)])
