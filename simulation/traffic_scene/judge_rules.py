"""The rules of the loss-of-separation judge, one function each, and the judge contracts that compose them (design
`docs/simulation/traffic_scene/judge_rules.md` §2, §3; the rules' text: `separation`'s module docstring).

**A pair rule** is a function ``(separation, traffic, i, j)`` of one pair of `separation.Traffic` at one instant. It
answers one of three things: None (the rule does not apply: the contract asks its next rule), `EXEMPT` (the rule
applies and sets no minimum: the pair is not judged) or a `Requirement`. **A threshold rule** is a function
``(separation, traffic, over)`` of an aircraft over its threshold; it answers ``(j, Requirement)`` for each aircraft it
judges against it. A condition that two rules share is one function here (`dep_arrival`, `tracks_diverge`,
`crossing`, `preceded`), so the rules cannot disagree on it.

**A contract** (`JudgeContract`) is a name and its rules, written out: the pair rules in order, the first that applies
answers (`PAIR_RULES`' last rule, J4, always applies); every threshold rule is applied. A contract never changes; a
change of its rules, or of what one of them means, is a new contract. A record holds the name (`contract`); a name not
in `CONTRACTS` is refused.

**A measure** (`Requirement.measure`, the names in `separation`) is what the minimum is compared with;
`Requirement.measured_m` holds its value, computed by the rule from the measure's function here (M1 the pair's
distance, by the composer, `separation.judged_pairs`).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from geokit import NM_M, wrap180_deg

from traffic_scene.runway_schedule import (
    CWT_DIRECTLY_BEHIND_NM,
    DEPENDENT,
    FAA_RADAR_NM,
    INDEPENDENT,
    SAME,
    SINGLE,
    UNRELATED,
    Separation,
)
from traffic_scene.separation import (
    ARRIVAL_BEHIND_DEPARTURE,
    ARRIVAL_BEHIND_DEPARTURE_M,
    AT_THRESHOLD,
    BEFORE_THRESHOLD,
    CLOCK_GAP,
    CROSSING_AT_THRESHOLD,
    CROSSING_PATHS,
    DEPARTURE_ARRIVAL,
    DEPARTURE_ARRIVAL_DIVERGE_DEG,
    DEPARTURE_ARRIVAL_NM,
    DEPARTURE_ROLL_S,
    DEPARTURE_RULES_S,
    DEPARTURES_DIVERGE_DEG,
    DIAGONAL,
    DIVERGING_DEPARTURES,
    DIVERGING_DEPARTURES_NM,
    FROM_THRESHOLD,
    IN_TRAIL,
    NO_RUNWAY,
    PAIR_DISTANCE,
    PAST_THRESHOLD,
    RADAR_OR_VERTICAL,
    RELEASE,
    RELEASE_ESTIMATED,
    Traffic,
    next_behind,
    path_crossing,
    runways_diverge,
)

@dataclass(frozen=True)
class Requirement:
    """A minimum a rule sets on a pair: its kind (`separation`'s kinds), the runways' relation (`runway_schedule`'s,
    or `separation.NO_RUNWAY`), the minimum (m), the measure it is compared with and the measure's value (m; NaN for
    `PAIR_DISTANCE`, which the composer measures), whether vertical separation counts, the responsible ones (0: the
    first of the pair, 1: the second; at a threshold the first is the aircraft over it) and whether the wake
    categories are known."""

    kind: str
    relation: str
    required_m: float
    measure: str
    measured_m: float
    vertical: bool
    responsible: tuple[int, ...]
    wake_known: bool = True


class _Exempt:
    def __repr__(self) -> str:
        return "EXEMPT"


#: A rule applies and sets no minimum: the pair is not judged.
EXEMPT = _Exempt()

PairAnswer = Requirement | _Exempt | None
PairRule = Callable[[Separation, Traffic, int, int], PairAnswer]
ThresholdRule = Callable[[Separation, Traffic, int], list[tuple[int, Requirement]]]


# ---- the measures (design §4) ----------------------------------------------------------------------------------------

def before_threshold_m(separation: Separation, traffic: Traffic, arrival: int) -> float:
    """M3: the arrival's distance before the threshold of its runway in force now."""
    return separation.threshold_clock_m(traffic.runway[arrival]) - float(traffic.along_m[arrival])


def release_m(traffic: Traffic, departure: int, arrival: int) -> float:
    """M2: the arrival's distance before the threshold of its runway in force at the departure's roll start, from the
    position it flew then (`Traffic.before_at_roll_m`, the caller's history); refused where the caller gave none."""
    value = float(traffic.before_at_roll_m[departure, arrival])
    if math.isnan(value):
        raise ValueError("the flown release (5-8-4, M2) needs the arrival's position at the departure's roll start: "
                         "the judge's history input (Traffic.before_at_roll_m)")
    return value


def release_estimated_m(separation: Separation, traffic: Traffic, departure: int, arrival: int) -> float:
    """M2e: the arrival's distance before its threshold at the departure's roll start, `DEPARTURE_ROLL_S` before its
    lift-off, estimated as its distance now plus its ground speed now over that time (contract `ifr-departures-v1`)."""
    since_roll_s = float(traffic.since_liftoff_s[departure]) + DEPARTURE_ROLL_S
    return before_threshold_m(separation, traffic, arrival) + float(traffic.ground_speed_mps[arrival]) * since_roll_s


# ---- the conditions two rules share ----------------------------------------------------------------------------------

def tracks_diverge(a_deg: float, b_deg: float, limit_deg: float) -> bool:
    """Whether two compass directions differ by at least ``limit_deg``; an unknown one (NaN) never diverges."""
    return bool(abs(wrap180_deg(a_deg - b_deg)) >= limit_deg)


def departures(traffic: Traffic, i: int, j: int) -> tuple[str, str] | None:
    """The two departure runways of a pair of departures, the later within `DEPARTURE_RULES_S` of its lift-off, their
    tracks diverging at least `DEPARTURES_DIVERGE_DEG` (5-8-3); None otherwise."""
    runway_i, runway_j = traffic.departure_runway[i], traffic.departure_runway[j]
    if runway_i is None or runway_j is None:
        return None
    since, track = traffic.since_liftoff_s, traffic.track_deg
    if not min(since[i], since[j]) < DEPARTURE_RULES_S or not tracks_diverge(track[i], track[j], DEPARTURES_DIVERGE_DEG):
        return None
    return runway_i, runway_j


def dep_arrival(separation: Separation, traffic: Traffic, i: int, j: int) -> tuple[int, int, str] | None:
    """(departure, arrival, the relation of the departure runway and the arrival's runway) of a pair of one departure
    within `DEPARTURE_RULES_S` of its lift-off and one arrival established on its runway in force; None otherwise."""
    if (traffic.departure_runway[i] is None) == (traffic.departure_runway[j] is None):
        return None
    departure, arrival = (i, j) if traffic.departure_runway[i] is not None else (j, i)
    landing = traffic.runway[arrival]
    if landing is None or not traffic.established[arrival] or not traffic.since_liftoff_s[departure] < DEPARTURE_RULES_S:
        return None
    return departure, arrival, separation.relation(traffic.departure_runway[departure], landing)


def departure_diverges(traffic: Traffic, departure: int, arrival: int) -> bool:
    """The departure's track diverges at least `DEPARTURE_ARRIVAL_DIVERGE_DEG` from the arrival runway's course (5-8-5;
    the course stands for the missed approach course)."""
    course = traffic.track_deg[arrival] - traffic.track_minus_course_deg[arrival]
    return tracks_diverge(traffic.track_deg[departure], course, DEPARTURE_ARRIVAL_DIVERGE_DEG)


def departure_turns_away(traffic: Traffic, departure: int, arrival: int) -> bool:
    """The departure's first turn (`Traffic.departure_turn_deg`) diverges at least `DEPARTURE_ARRIVAL_DIVERGE_DEG` from
    the arrival runway's course (5-8-5 under `ifr-departures-v4`; the course stands for the missed approach course):
    one of its two tracks does (between them the track turns, and the one furthest from the course is one of them). A
    first turn not known (NaN: no track in that time, counted by the scene's builder) never diverges, as a track not
    known (`tracks_diverge`)."""
    turn = traffic.departure_turn_deg[departure]
    course = traffic.track_deg[arrival] - traffic.track_minus_course_deg[arrival]
    return any(tracks_diverge(float(t), course, DEPARTURE_ARRIVAL_DIVERGE_DEG) for t in turn)


def crossing(traffic: Traffic, departure: int, arrival: int) -> tuple[float, float] | None:
    """`separation.path_crossing` of the two candidate runways (the arrival's distance before its threshold there, the
    departure's past its threshold); None where they do not cross or a runway is no candidate."""
    lines, landing, off = traffic.runway_lines, traffic.runway[arrival], traffic.departure_runway[departure]
    if landing not in lines or off not in lines:
        return None
    return path_crossing(lines[landing], lines[off])


def preceded(traffic: Traffic, departure: int, arrival: int, before_m: float) -> bool:
    """3-10-4 a: the departure precedes — the arrival was still before the crossing (``before_m`` before its threshold)
    at the departure's roll start (M2)."""
    return release_m(traffic, departure, arrival) >= before_m


def _release(relation: str, measure: str, measured_m: float) -> Requirement:
    return Requirement(DEPARTURE_ARRIVAL, relation, DEPARTURE_ARRIVAL_NM * NM_M, measure, measured_m, False, (0, 1))


def holding(traffic: Traffic, k: int) -> bool:
    """Whether aircraft ``k`` is a departure before its roll start (`DEPARTURE_ROLL_S` before its lift-off): at its
    holding point beside the runway, in a scene that holds departures before their lift-off (contract
    `ifr-departures-v3`, `JudgeContract.departure_holding_s`)."""
    return traffic.departure_runway[k] is not None and bool(traffic.since_liftoff_s[k] < -DEPARTURE_ROLL_S)


def on_ground(traffic: Traffic, k: int) -> bool:
    """Whether aircraft ``k`` is a departure before its lift-off (holding, or rolling on its runway)."""
    return traffic.departure_runway[k] is not None and bool(traffic.since_liftoff_s[k] < 0.0)


# ---- the pair rules (design §2) --------------------------------------------------------------------------------------

def in_trail_m(separation: Separation, ahead: str | None, behind: str | None) -> tuple[float, bool]:
    """In trail on one final: the larger of the one-runway radar minimum and the directly-behind wake minimum (TBL
    5-5-1, 5-5-4 g), and whether both categories are known (unknown: the radar minimum alone)."""
    if ahead is None or behind is None:
        return separation.same_nm * NM_M, False
    return max(separation.same_nm * NM_M, CWT_DIRECTLY_BEHIND_NM.get((ahead, behind), 0.0) * NM_M), True


def _arrivals(separation: Separation, traffic: Traffic, i: int, j: int) -> tuple[str, int, int] | None:
    """(relation, ahead, behind) of a pair both established (so both on a runway in force); None otherwise."""
    if not (traffic.established[i] and traffic.established[j]):
        return None
    ahead, behind = (0, 1) if traffic.along_m[i] >= traffic.along_m[j] else (1, 0)
    return separation.relation(traffic.runway[i], traffic.runway[j]), ahead, behind


def j1_in_trail(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J1 (TBL 5-5-1, 5-5-4 g, 5-9-6 a5): both established on one runway (the same or a parallel separated as one)."""
    both = _arrivals(separation, traffic, i, j)
    if both is None or both[0] not in (SAME, SINGLE):
        return None
    relation, ahead, behind = both
    categories = (traffic.category[i], traffic.category[j])
    required, known = in_trail_m(separation, categories[ahead], categories[behind])
    return Requirement(IN_TRAIL, relation, required, PAIR_DISTANCE, math.nan, False, (behind,), known)


def j2_diagonal(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J2 (5-9-6 a2/a3): both established on dependent parallels: the diagonal minimum unless vertically separated."""
    both = _arrivals(separation, traffic, i, j)
    if both is None or both[0] != DEPENDENT:
        return None
    required = separation.diagonal_nm[frozenset((traffic.runway[i], traffic.runway[j]))] * NM_M
    return Requirement(DIAGONAL, DEPENDENT, required, PAIR_DISTANCE, math.nan, True, (both[2],))


def j3_independent(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J3 (5-9-7): both established on independent parallels: no minimum."""
    both = _arrivals(separation, traffic, i, j)
    return EXEMPT if both is not None and both[0] == INDEPENDENT else None


def j4_radar(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J4 (5-5-4 a/b, 5-5-5, 4-5-1 a): every pair: 3 NM unless vertically separated; the one joining (not established)
    answers where exactly one is established, otherwise both."""
    runway_i, runway_j = traffic.runway[i], traffic.runway[j]
    relation = separation.relation(runway_i, runway_j) if runway_i is not None and runway_j is not None else NO_RUNWAY
    established_i, established_j = bool(traffic.established[i]), bool(traffic.established[j])
    responsible = ((1,) if established_i else (0,)) if established_i != established_j else (0, 1)
    return Requirement(RADAR_OR_VERTICAL, relation, FAA_RADAR_NM * NM_M, PAIR_DISTANCE, math.nan, True, responsible)


def j5_release(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J5 (5-8-4, NOTE 1): a departure in its minute and an arrival established on one runway with it: the arrival's
    distance before its threshold at the roll start, flown (M2), at least 2 NM."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] not in (SAME, SINGLE):
        return None
    departure, arrival, relation = case
    return _release(relation, RELEASE, release_m(traffic, departure, arrival))


def j16_release_estimated(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J16: J5 with the release estimated from the arrival's present ground speed (M2e; contract `ifr-departures-v1`)."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] not in (SAME, SINGLE):
        return None
    departure, arrival, relation = case
    return _release(relation, RELEASE_ESTIMATED, release_estimated_m(separation, traffic, departure, arrival))


def j6_wide_parallels_diverging(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J6 (5-8-5 a): as J5 on parallels ≥ 2,500 ft, the departure's track diverging from the arrival's course: none."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] not in (DEPENDENT, INDEPENDENT) or not departure_diverges(traffic, case[0], case[1]):
        return None
    return EXEMPT


def j7_wide_parallels_release(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J7 (5-8-4 "Except as provided in paragraph 5-8-5"): as J6, not diverging: J5's release."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] not in (DEPENDENT, INDEPENDENT) or departure_diverges(traffic, case[0], case[1]):
        return None
    departure, arrival, relation = case
    return _release(relation, RELEASE, release_m(traffic, departure, arrival))


def j21_wide_parallels_turning(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J21 (5-8-5 a, `ifr-departures-v4`): J6 with the departure's first turn in place of its track now
    (`departure_turns_away`): none."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] not in (DEPENDENT, INDEPENDENT) or not departure_turns_away(traffic, case[0], case[1]):
        return None
    return EXEMPT


def j22_wide_parallels_release_turning(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J22 (5-8-4 "Except as provided in paragraph 5-8-5", `ifr-departures-v4`): as J21, not turning away: J5's
    release."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] not in (DEPENDENT, INDEPENDENT) or departure_turns_away(traffic, case[0], case[1]):
        return None
    departure, arrival, relation = case
    return _release(relation, RELEASE, release_m(traffic, departure, arrival))


def _crossing_case(separation: Separation, traffic: Traffic, i: int, j: int
                   ) -> tuple[int, int, float, float] | None:
    """(departure, arrival, the crossing's distance before the arrival's threshold, past the departure's) of a pair of
    J5's on runways of other directions whose flight paths cross, the departure preceding; None otherwise."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] != UNRELATED:
        return None
    departure, arrival, _ = case
    point = crossing(traffic, departure, arrival)
    if point is None or not preceded(traffic, departure, arrival, point[0]):
        return None
    return departure, arrival, point[0], point[1]


def j8_crossing_paths(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J8 (3-10-4 a): the flight paths cross before the arrival's threshold and the departure has not passed the
    crossing: the arrival stays before it (M3 at least the crossing's distance before its threshold)."""
    case = _crossing_case(separation, traffic, i, j)
    if case is None:
        return None
    departure, arrival, before_m, past_m = case
    if before_m <= 0.0 or traffic.past_threshold_m[departure] >= past_m:
        return None
    return Requirement(CROSSING_PATHS, UNRELATED, before_m, BEFORE_THRESHOLD,
                       before_threshold_m(separation, traffic, arrival), False, (0, 1))


def j9_crossing_passed(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J9 (3-10-4 a1): as J8 with the departure past the crossing, or the crossing at or past the arrival's threshold
    (judged there, J15): no minimum."""
    case = _crossing_case(separation, traffic, i, j)
    if case is None:
        return None
    departure, _, before_m, past_m = case
    return EXEMPT if before_m <= 0.0 or traffic.past_threshold_m[departure] >= past_m else None


def j10_runways_diverge(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J10 (5-8-5 d): as J5 on runways of other directions whose paths do not cross, the runways diverging and the
    departure's track diverging from the arrival's course: none."""
    case = dep_arrival(separation, traffic, i, j)
    if case is None or case[2] != UNRELATED:
        return None
    departure, arrival, _ = case
    lines, landing, off = traffic.runway_lines, traffic.runway[arrival], traffic.departure_runway[departure]
    if landing not in lines or off not in lines or crossing(traffic, departure, arrival) is not None:
        return None
    diverging = departure_diverges(traffic, departure, arrival) and runways_diverge(lines[landing], lines[off])
    return EXEMPT if diverging else None


def j11_departures_one_runway(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J11 (5-8-3 a): two departures, diverging, off one runway: 1 NM unless vertically separated."""
    runways = departures(traffic, i, j)
    if runways is None or separation.relation(*runways) not in (SAME, SINGLE):
        return None
    return Requirement(DIVERGING_DEPARTURES, separation.relation(*runways), DIVERGING_DEPARTURES_NM * NM_M,
                       PAIR_DISTANCE, math.nan, True, (0, 1))


def j12_departures_parallels(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J12 (5-8-3 b): two departures, diverging, off parallels ≥ 2,500 ft: none."""
    runways = departures(traffic, i, j)
    return EXEMPT if runways is not None and separation.relation(*runways) in (DEPENDENT, INDEPENDENT) else None


def j17_departure_holding(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J17: a departure at its holding point (`holding`, before its roll start) is not judged against any aircraft."""
    return EXEMPT if holding(traffic, i) or holding(traffic, j) else None


def j18_departure_on_ground(separation: Separation, traffic: Traffic, i: int, j: int) -> PairAnswer:
    """J18: a pair with a departure on the ground (`on_ground`) that no release rule (J5–J10) judged: no minimum (no
    radar separation on the ground; two departures are separated once both are airborne, J11, J12)."""
    return EXEMPT if on_ground(traffic, i) or on_ground(traffic, j) else None


# ---- the threshold rules (design §2) ---------------------------------------------------------------------------------

def j13_wake_at_threshold(separation: Separation, traffic: Traffic, leader: int) -> list[tuple[int, Requirement]]:
    """J13 (TBL 5-5-2, 5-5-4 h): the established aircraft next behind the leader (`separation.next_behind`) is at least
    the on-approach wake minimum behind it on the approach clock; a category unknown: not judged."""
    follower = next_behind(traffic, leader, separation)
    if follower is None:
        return []
    leader_category, follower_category = traffic.category[leader], traffic.category[follower]
    if leader_category is None or follower_category is None:
        return []
    required = separation.wake_nm.get((leader_category, follower_category), 0.0) * NM_M
    gap = float(traffic.along_m[leader] - traffic.along_m[follower])
    relation = separation.relation(traffic.runway[leader], traffic.runway[follower])
    return [(follower, Requirement(AT_THRESHOLD, relation, required, CLOCK_GAP, gap, False, (1,)))]


def j14_departure_at_threshold(separation: Separation, traffic: Traffic, arrival: int
                               ) -> list[tuple[int, Requirement]]:
    """J14 (3-10-3 a2): every departure off the arrival's runway end (the ident: the user 2026-11-23) has crossed the
    runway's end or is `ARRIVAL_BEHIND_DEPARTURE_M` from the threshold (M5); a departure off no candidate is not
    placed and not judged."""
    runway = traffic.runway[arrival]
    if runway is None:
        return []
    out = []
    for k, off in enumerate(traffic.departure_runway):
        if off != runway or not np.isfinite(traffic.past_threshold_m[k]):
            continue
        if traffic.past_threshold_m[k] >= traffic.runway_length_m[k]:
            continue                                            # past the runway's end
        out.append((k, Requirement(ARRIVAL_BEHIND_DEPARTURE, SAME, ARRIVAL_BEHIND_DEPARTURE_M, FROM_THRESHOLD,
                                   float(traffic.from_threshold_m[k]), False, (0, 1))))
    return out


def j15_crossing_at_threshold(separation: Separation, traffic: Traffic, arrival: int
                              ) -> list[tuple[int, Requirement]]:
    """J15 (3-10-4 a at the threshold): every departure within its minute whose flight path crosses the arrival's at or
    past the arrival's threshold, on runways of other directions, has passed the crossing (M6)."""
    if traffic.runway[arrival] is None:
        return []
    out = []
    for k, off in enumerate(traffic.departure_runway):
        if off is None or not traffic.since_liftoff_s[k] < DEPARTURE_RULES_S:
            continue
        if separation.relation(off, traffic.runway[arrival]) != UNRELATED:
            continue
        point = crossing(traffic, k, arrival)
        if point is None or point[0] > 0.0:
            continue
        out.append((k, Requirement(CROSSING_AT_THRESHOLD, UNRELATED, point[1], PAST_THRESHOLD,
                                   float(traffic.past_threshold_m[k]), False, (0, 1))))
    return out


def j19_departure_at_threshold_on_ground(separation: Separation, traffic: Traffic, arrival: int
                                        ) -> list[tuple[int, Requirement]]:
    """J19 (3-10-3 a, the departure seen from before its lift-off): J14, a holding departure not judged (it is not on
    the runway), a rolling one (on its runway, not airborne) read as at the threshold: M5 0, so the arrival may not
    cross while it rolls."""
    out = []
    for k, requirement in j14_departure_at_threshold(separation, traffic, arrival):
        if holding(traffic, k):
            continue
        if on_ground(traffic, k):
            requirement = Requirement(requirement.kind, requirement.relation, requirement.required_m,
                                      requirement.measure, 0.0, requirement.vertical, requirement.responsible)
        out.append((k, requirement))
    return out


def j20_crossing_at_threshold_rolling(separation: Separation, traffic: Traffic, arrival: int
                                      ) -> list[tuple[int, Requirement]]:
    """J20 (3-10-4 a at the threshold, the departure seen from before its lift-off): J15, a holding departure not
    judged (it has not begun its take-off)."""
    return [(k, r) for k, r in j15_crossing_at_threshold(separation, traffic, arrival) if not holding(traffic, k)]


# ---- the rules by ID and the contracts (design §3) -------------------------------------------------------------------

class JudgeRule(enum.IntEnum):
    """The rules by the design's IDs."""

    IN_TRAIL = 1
    DIAGONAL = 2
    INDEPENDENT = 3
    RADAR = 4
    RELEASE = 5
    WIDE_PARALLELS_DIVERGING = 6
    WIDE_PARALLELS_RELEASE = 7
    CROSSING_PATHS = 8
    CROSSING_PASSED = 9
    RUNWAYS_DIVERGE = 10
    DEPARTURES_ONE_RUNWAY = 11
    DEPARTURES_PARALLELS = 12
    WAKE_AT_THRESHOLD = 13
    DEPARTURE_AT_THRESHOLD = 14
    CROSSING_AT_THRESHOLD = 15
    RELEASE_ESTIMATED = 16
    DEPARTURE_HOLDING = 17
    DEPARTURE_ON_GROUND = 18
    DEPARTURE_AT_THRESHOLD_ON_GROUND = 19
    CROSSING_AT_THRESHOLD_ROLLING = 20
    WIDE_PARALLELS_TURNING = 21
    WIDE_PARALLELS_RELEASE_TURNING = 22


PAIR_RULES: dict[JudgeRule, PairRule] = {
    JudgeRule.IN_TRAIL: j1_in_trail, JudgeRule.DIAGONAL: j2_diagonal, JudgeRule.INDEPENDENT: j3_independent,
    JudgeRule.RADAR: j4_radar, JudgeRule.RELEASE: j5_release,
    JudgeRule.WIDE_PARALLELS_DIVERGING: j6_wide_parallels_diverging,
    JudgeRule.WIDE_PARALLELS_RELEASE: j7_wide_parallels_release, JudgeRule.CROSSING_PATHS: j8_crossing_paths,
    JudgeRule.CROSSING_PASSED: j9_crossing_passed, JudgeRule.RUNWAYS_DIVERGE: j10_runways_diverge,
    JudgeRule.DEPARTURES_ONE_RUNWAY: j11_departures_one_runway,
    JudgeRule.DEPARTURES_PARALLELS: j12_departures_parallels, JudgeRule.RELEASE_ESTIMATED: j16_release_estimated,
    JudgeRule.DEPARTURE_HOLDING: j17_departure_holding, JudgeRule.DEPARTURE_ON_GROUND: j18_departure_on_ground,
    JudgeRule.WIDE_PARALLELS_TURNING: j21_wide_parallels_turning,
    JudgeRule.WIDE_PARALLELS_RELEASE_TURNING: j22_wide_parallels_release_turning,
}
THRESHOLD_RULES: dict[JudgeRule, ThresholdRule] = {
    JudgeRule.WAKE_AT_THRESHOLD: j13_wake_at_threshold, JudgeRule.DEPARTURE_AT_THRESHOLD: j14_departure_at_threshold,
    JudgeRule.CROSSING_AT_THRESHOLD: j15_crossing_at_threshold,
    JudgeRule.DEPARTURE_AT_THRESHOLD_ON_GROUND: j19_departure_at_threshold_on_ground,
    JudgeRule.CROSSING_AT_THRESHOLD_ROLLING: j20_crossing_at_threshold_rolling,
}


@dataclass(frozen=True)
class JudgeContract:
    """A name and its rules (module docstring): the pair rules in order, the last `JudgeRule.RADAR`; the threshold
    rules in the order their losses are listed. ``departure_holding_s``: how long before its roll start a departure is
    in the scene, at its holding point (the scene's `traffic_windows.recorded.traffic_track` constructs its rows before
    its record); None: from its record's row 0 (after its lift-off)."""

    name: str
    pair_rules: tuple[JudgeRule, ...]
    threshold_rules: tuple[JudgeRule, ...]
    departure_holding_s: float | None = None

    def __post_init__(self) -> None:
        if not self.pair_rules or self.pair_rules[-1] != JudgeRule.RADAR or JudgeRule.RADAR in self.pair_rules[:-1]:
            raise ValueError(f"judge contract {self.name!r}: the radar rule J4 is the last pair rule, and only there")
        if not (set(self.pair_rules) <= set(PAIR_RULES) and set(self.threshold_rules) <= set(THRESHOLD_RULES)):
            raise ValueError(f"judge contract {self.name!r}: a pair rule among the threshold rules or the reverse")

    @property
    def reads_departures(self) -> bool:
        """Whether a rule of the contract judges a departure (one beyond the arrivals' J1–J4 and J13)."""
        return bool(set(self.pair_rules + self.threshold_rules) - set(_ARRIVAL_RULES))

    def pair(self, separation: Separation, traffic: Traffic, i: int, j: int) -> Requirement | None:
        """The requirement on the pair (i, j): the first rule that applies; None where it is `EXEMPT`."""
        for rule in self.pair_rules:
            answer = PAIR_RULES[rule](separation, traffic, i, j)
            if answer is not None:
                return None if answer is EXEMPT else answer
        raise AssertionError("J4 always applies")

    def at_threshold(self, separation: Separation, traffic: Traffic, over: int) -> list[tuple[int, Requirement]]:
        """The requirements on ``over`` (over its threshold now) and the aircraft each threshold rule judges against
        it, rule by rule."""
        return [item for rule in self.threshold_rules for item in THRESHOLD_RULES[rule](separation, traffic, over)]


#: How long before its roll start a departure is in a scene of `IFR_DEPARTURES_V3` (the user 2026-11-24: 10 minutes;
#: a tower knows its departures well before they roll).
DEPARTURE_HOLDING_S = 600.0

_ARRIVAL_PAIR_RULES = (JudgeRule.IN_TRAIL, JudgeRule.DIAGONAL, JudgeRule.INDEPENDENT, JudgeRule.RADAR)
#: The rules of arrivals alone (`JudgeContract.reads_departures`).
_ARRIVAL_RULES = (*_ARRIVAL_PAIR_RULES, JudgeRule.WAKE_AT_THRESHOLD)

#: The arrivals' rules: a departure's pair by the radar rule (the separation mask's rule 102).
IFR_ARRIVALS = JudgeContract("ifr-arrivals", _ARRIVAL_PAIR_RULES, (JudgeRule.WAKE_AT_THRESHOLD,))
#: S10 (recorded-traffic design §8): 5-8-3, 5-8-4 estimated, 5-8-5 a; 3-10-3 a2.
IFR_DEPARTURES_V1 = JudgeContract(
    "ifr-departures-v1",
    (JudgeRule.DEPARTURES_ONE_RUNWAY, JudgeRule.DEPARTURES_PARALLELS, JudgeRule.RELEASE_ESTIMATED,
     JudgeRule.WIDE_PARALLELS_DIVERGING, *_ARRIVAL_PAIR_RULES),
    (JudgeRule.WAKE_AT_THRESHOLD, JudgeRule.DEPARTURE_AT_THRESHOLD))
#: S11 with the flown release: + 5-8-4 on wide parallels, 3-10-4 a, 5-8-5 d.
IFR_DEPARTURES_V2 = JudgeContract(
    "ifr-departures-v2",
    (JudgeRule.DEPARTURES_ONE_RUNWAY, JudgeRule.DEPARTURES_PARALLELS, JudgeRule.RELEASE,
     JudgeRule.WIDE_PARALLELS_DIVERGING, JudgeRule.WIDE_PARALLELS_RELEASE, JudgeRule.CROSSING_PATHS,
     JudgeRule.CROSSING_PASSED, JudgeRule.RUNWAYS_DIVERGE, *_ARRIVAL_PAIR_RULES),
    (JudgeRule.WAKE_AT_THRESHOLD, JudgeRule.DEPARTURE_AT_THRESHOLD, JudgeRule.CROSSING_AT_THRESHOLD))

#: v2 with each departure in the scene from `DEPARTURE_HOLDING_S` before its roll start (the user 2026-11-24): at its
#: holding point not judged (J17); rolling, the release rules as v2, 3-10-3 a and 3-10-4 a at the threshold (J19, J20),
#: no other minimum on the ground (J18).
IFR_DEPARTURES_V3 = JudgeContract(
    "ifr-departures-v3",
    (JudgeRule.DEPARTURE_HOLDING, JudgeRule.RELEASE, JudgeRule.WIDE_PARALLELS_DIVERGING,
     JudgeRule.WIDE_PARALLELS_RELEASE, JudgeRule.CROSSING_PATHS, JudgeRule.CROSSING_PASSED, JudgeRule.RUNWAYS_DIVERGE,
     JudgeRule.DEPARTURE_ON_GROUND, JudgeRule.DEPARTURES_ONE_RUNWAY, JudgeRule.DEPARTURES_PARALLELS,
     *_ARRIVAL_PAIR_RULES),
    (JudgeRule.WAKE_AT_THRESHOLD, JudgeRule.DEPARTURE_AT_THRESHOLD_ON_GROUND, JudgeRule.CROSSING_AT_THRESHOLD_ROLLING),
    departure_holding_s=DEPARTURE_HOLDING_S)

#: v3 with 5-8-5 on wide parallels read from the departure's first turn (J21, J22 in place of J6, J7; the user
#: 2026-11-25: its track in its first 40 s after lift-off stands for the course it is cleared to).
IFR_DEPARTURES_V4 = JudgeContract(
    "ifr-departures-v4",
    (JudgeRule.DEPARTURE_HOLDING, JudgeRule.RELEASE, JudgeRule.WIDE_PARALLELS_TURNING,
     JudgeRule.WIDE_PARALLELS_RELEASE_TURNING, JudgeRule.CROSSING_PATHS, JudgeRule.CROSSING_PASSED,
     JudgeRule.RUNWAYS_DIVERGE, JudgeRule.DEPARTURE_ON_GROUND, JudgeRule.DEPARTURES_ONE_RUNWAY,
     JudgeRule.DEPARTURES_PARALLELS, *_ARRIVAL_PAIR_RULES),
    (JudgeRule.WAKE_AT_THRESHOLD, JudgeRule.DEPARTURE_AT_THRESHOLD_ON_GROUND, JudgeRule.CROSSING_AT_THRESHOLD_ROLLING),
    departure_holding_s=DEPARTURE_HOLDING_S)

CONTRACTS = {c.name: c for c in (IFR_ARRIVALS, IFR_DEPARTURES_V1, IFR_DEPARTURES_V2, IFR_DEPARTURES_V3,
                                 IFR_DEPARTURES_V4)}


def contract(name: str) -> JudgeContract:
    """The contract a record names; a name not in `CONTRACTS` refused."""
    if name not in CONTRACTS:
        raise ValueError(f"judge contract {name!r} is none of {sorted(CONTRACTS)}")
    return CONTRACTS[name]
