"""A pair with a departure at one instant, rule by rule (`traffic_scene.judge_rules` J5–J16, design
`docs/simulation/traffic_scene/judge_rules.md` §2; recorded-traffic design S9–S11): JO 7110.65BB 5-8-4 (the release at
the roll start), 5-8-5, 5-8-3 and 3-10-4 a for `DEPARTURE_RULES_S` after a lift-off, 3-10-3 a2 and 3-10-4 a at an
arrival's threshold, the radar rule everywhere else; and the contracts that compose them (§3)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from geokit import FT_M, NM_M

from traffic_scene.judge_rules import (
    CONTRACTS,
    IFR_ARRIVALS,
    IFR_DEPARTURES_V1,
    IFR_DEPARTURES_V2,
    IFR_DEPARTURES_V3,
    IFR_DEPARTURES_V4,
    JudgeContract,
    JudgeRule,
    contract,
)
from traffic_scene.separation import (
    ARRIVAL_BEHIND_DEPARTURE,
    ARRIVAL_BEHIND_DEPARTURE_M,
    CROSSING_AT_THRESHOLD,
    CROSSING_PATHS,
    DEPARTURE_ARRIVAL,
    DEPARTURE_ROLL_S,
    DEPARTURE_RULES_S,
    DEPARTURE_TURN_S,
    DIVERGING_DEPARTURES,
    NO_RUNWAY,
    RADAR_OR_VERTICAL,
    RunwayLine,
    Traffic,
    departure_turn,
    judged_pairs,
    path_crossing,
    step_losses,
)
from traffic_scene.tests.test_separation import SEPARATION as RUNWAYS

RADAR_M = 3.0 * NM_M
#: Every threshold 3,000 m east of the approach clock's origin: an arrival at east e is 3,000 − e before it.
THRESHOLD_M = 3000.0
SEPARATION = replace(RUNWAYS, along_nm={r: THRESHOLD_M / NM_M for r in ("R", "S1", "S2", "L1", "L2", "I1", "I2")})
ARRIVAL_MPS, DEPARTURE_MPS = 70.0, 80.0
V1, V2, V3, V4 = IFR_DEPARTURES_V1, IFR_DEPARTURES_V2, IFR_DEPARTURES_V3, IFR_DEPARTURES_V4


def scene(*aircraft, release: float | None = None) -> Traffic:
    """Each aircraft: ``("arr", east, north, height, runway, established, track °)`` — on its runway's centreline, the
    runway landing east (course 090), at `ARRIVAL_MPS` — or ``("dep", east, north, height, departure runway, seconds
    since lift-off, track °[, metres past its threshold along the course, its runway's length])`` at `DEPARTURE_MPS`,
    on the runway's extended centreline (no distance past a threshold: its runway is no candidate). The release of
    each departure and arrival (`Traffic.before_at_roll_m`): ``release`` where given, else the arrival flown at
    `ARRIVAL_MPS` since the roll start (so it equals J16's estimate)."""
    rows = []
    for kind, e, n, h, runway, value, track, *placed in aircraft:
        arrival = kind == "arr"
        past, length = placed or (np.nan, np.nan)
        rows.append((e, n, h, runway if arrival else None, e if arrival else np.nan, track - 90.0 if arrival else np.nan,
                     0.0 if arrival else np.nan, bool(value) if arrival else False, None if arrival else runway,
                     np.nan if arrival else float(value), past, abs(past), length, track,
                     ARRIVAL_MPS if arrival else DEPARTURE_MPS))
    e, n, h, runway, along, angle, right, established, departure, since, past, distance, length, track, speed = zip(*rows)
    rolled = np.full((len(rows), len(rows)), np.nan)
    for d, off in enumerate(departure):
        for a, landing in enumerate(runway):
            if off is not None and landing is not None:
                flown = THRESHOLD_M - e[a] + ARRIVAL_MPS * (since[d] + DEPARTURE_ROLL_S)
                rolled[d, a] = flown if release is None else release
    return Traffic(np.array(e), np.array(n), np.array(h), tuple(runway), np.array(along), np.array(angle),
                   np.array(right), np.array(established), (None,) * len(rows), departure_runway=tuple(departure),
                   since_liftoff_s=np.array(since), past_threshold_m=np.array(past),
                   from_threshold_m=np.array(distance), runway_length_m=np.array(length),
                   track_deg=np.array(track), ground_speed_mps=np.array(speed), before_at_roll_m=rolled)


def judged(traffic: Traffic, judge: JudgeContract = V2):
    return judged_pairs(traffic, SEPARATION, judge)


def only(pairs):
    assert len(pairs) == 1
    return pairs[0]


def test_j5_releases_a_departure_only_with_the_arrival_2_nm_out_where_it_flew_at_the_roll_start():
    """J5 (5-8-4, NOTE 1): the arrival's distance from the runway when the departure began its roll, read from the
    position it flew then (the history), is at least 2 NM; vertical separation does not count; both answer. One runway
    is the same end or a parallel separated as one; an arrival not yet established is the radar rule's."""
    def pair(release, height_gap=0.0, runway="R", established=True, off="R", north=0.0):
        return only(judged(scene(("arr", 2500.0, 0.0, 300.0, runway, established, 90.0),
                                 ("dep", 6000.0, north, 300.0 + height_gap, off, 0.0, 90.0), release=release)))
    tight = pair(2740.0)
    assert (tight.kind, tight.relation, tight.lost, tight.responsible) == (DEPARTURE_ARRIVAL, "same", True, (0, 1))
    assert (tight.required_m, tight.distance_m) == (pytest.approx(2.0 * NM_M), 2740.0)
    assert pair(2740.0, height_gap=2000.0 * FT_M).lost                       # 1,000 ft above does not release it
    assert not pair(2.0 * NM_M).lost                                         # exactly 2 NM is enough
    assert pair(2740.0, runway="S1").kind == RADAR_OR_VERTICAL               # S1 against R: no relation
    assert pair(2740.0, runway="S1", off="S2", north=50.0).kind == DEPARTURE_ARRIVAL
    assert pair(2740.0, established=False).kind == RADAR_OR_VERTICAL
    # not in the air at the roll start (+inf): released
    assert not pair(math.inf).lost
    # no history given: refused by name, never guessed
    bare = replace(scene(("arr", 2500.0, 0.0, 300.0, "R", True, 90.0), ("dep", 6000.0, 0.0, 300.0, "R", 0.0, 90.0)),
                   before_at_roll_m=None)
    with pytest.raises(ValueError, match="flown release"):
        judged(bare)


def test_j16_estimates_the_release_from_the_ground_speed_now_and_j5_reads_what_was_flown():
    """J16 (contract `ifr-departures-v1`, S10): the arrival's distance now plus its ground speed now over the time
    since the roll start. An arrival that slowed since: J16 holds it short, J5 reads where it was."""
    def pair(arrival_east, since, judge=V1, release=None):
        return only(judged(scene(("arr", arrival_east, 0.0, 300.0, "R", True, 90.0),
                                 ("dep", 6000.0, 0.0, 300.0, "R", since, 90.0), release=release), judge))
    # 500 m before the threshold at the lift-off: 500 + 70 · 32 = 2,740 m at the roll start, under 2 NM
    tight = pair(2500.0, 0.0)
    assert (tight.kind, tight.lost) == (DEPARTURE_ARRIVAL, True)
    assert tight.distance_m == pytest.approx(500.0 + ARRIVAL_MPS * DEPARTURE_ROLL_S)
    # 20 s later the same arrival is 1,400 m further in: the same roll start, the same estimate
    assert pair(2500.0 + ARRIVAL_MPS * 20.0, 20.0).distance_m == pytest.approx(tight.distance_m)
    assert not pair(0.0, 0.0).lost                                           # 3,000 + 2,240 m: released
    # it flew 4,000 m out at the roll start and slowed since: v1 loses it, v2 releases it
    assert pair(2500.0, 0.0, release=4000.0).lost and not pair(2500.0, 0.0, V2, release=4000.0).lost


@pytest.mark.parametrize("judge", [V1, V2])
def test_after_its_minute_a_departure_and_an_arrival_are_held_by_the_radar_rule(judge):
    """5-8-4's "3 miles … within 1 minute after takeoff": from the minute on, the radar rule J4 (a departure has no
    runway in force: NO_RUNWAY)."""
    late = only(judged(scene(("arr", 0.0, 0.0, 300.0, "R", True, 90.0),
                             ("dep", 2.5 * NM_M, 0.0, 300.0, "R", DEPARTURE_RULES_S, 90.0)), judge))
    assert (late.kind, late.relation, late.lost, late.required_m) == (RADAR_OR_VERTICAL, NO_RUNWAY, True, RADAR_M)


@pytest.mark.parametrize("judge", [V1, V2])
def test_j14_holds_an_arrival_at_its_threshold_behind_a_departure_off_its_runway_end(judge):
    """J14 (3-10-3 a2): at the arrival's threshold, a departure off that runway end (the same ident: the user
    2026-11-23) has crossed the runway's end or is 6,000 ft from the threshold; both answer. Another runway, a parallel
    separated as one included, or no candidate runway: not judged here."""
    def losses(past, length, runway="R"):
        found = step_losses(scene(("arr", THRESHOLD_M, 0.0, 15.0, "R", True, 90.0),
                                  ("dep", THRESHOLD_M + past, 0.0, 200.0, runway, 30.0, 90.0, past, length)),
                            [0], SEPARATION, judge)
        return [loss for loss in found if loss.kind == ARRIVAL_BEHIND_DEPARTURE]
    short = only(losses(1500.0, 3000.0))
    assert (short.i, short.j, short.responsible, short.relation) == (0, 1, (0, 1), "same")
    assert (short.required_m, short.distance_m) == (pytest.approx(ARRIVAL_BEHIND_DEPARTURE_M), 1500.0)
    assert losses(1900.0, 3000.0) == []                                       # past 6,000 ft
    assert losses(1200.0, 1088.0) == []                                       # past the end of a short runway
    assert losses(-1900.0, 3000.0) == []                                      # 6,000 ft from it, on the other side
    assert losses(1500.0, 3000.0, runway="S2") == []                          # another runway: 3-10-3 b's advisories
    nowhere = step_losses(scene(("arr", THRESHOLD_M, 0.0, 15.0, "R", True, 90.0),
                                ("dep", THRESHOLD_M + 1500.0, 0.0, 200.0, "R", 30.0, 90.0)), [0], SEPARATION, judge)
    assert ARRIVAL_BEHIND_DEPARTURE not in {loss.kind for loss in nowhere}    # its runway is no candidate


def test_j6_j7_a_departure_off_a_wide_parallel_diverging_needs_no_minimum_else_the_release():
    """J6 (5-8-5 a): parallels ≥ 2,500 ft (dependent or independent), the departure's track ≥ 30° from the arrival
    runway's course: no minimum. J7 (v2 only): diverging less, 5-8-4's release, which holds "Except as provided in
    paragraph 5-8-5" (S11); v1 leaves that pair to the radar rule. Another direction, or the minute over: the radar
    rule."""
    def pair(departure_track, since=20.0, runway="L2", arrival_east=0.0, judge=V2):
        return judged(scene(("arr", arrival_east, 0.0, 300.0, "L1", True, 90.0),
                            ("dep", 1.0 * NM_M, 1100.0, 300.0, runway, since, departure_track)), judge)
    assert pair(60.0) == [] and pair(125.0) == [] and pair(60.0, judge=V1) == []
    straight = only(pair(70.0))                                                  # 20° only
    assert (straight.kind, straight.relation, straight.responsible) == (DEPARTURE_ARRIVAL, "dependent", (0, 1))
    assert straight.distance_m == pytest.approx(THRESHOLD_M + ARRIVAL_MPS * (20.0 + DEPARTURE_ROLL_S))
    assert not straight.lost
    assert only(pair(70.0, since=0.0, arrival_east=2500.0)).lost                # 2,740 m at the roll start
    assert only(pair(70.0, judge=V1)).kind == RADAR_OR_VERTICAL
    assert only(judged(scene(("arr", 0.0, 0.0, 300.0, "I1", True, 90.0),         # independent parallels as well
                             ("dep", 1.0 * NM_M, 2800.0, 300.0, "I2", 20.0, 70.0)))).kind == DEPARTURE_ARRIVAL
    assert only(pair(60.0, since=DEPARTURE_RULES_S)).kind == RADAR_OR_VERTICAL
    assert only(pair(60.0, runway="X")).kind == RADAR_OR_VERTICAL               # no relation: none of the rules
    # the departure listed first: the same rule
    assert judged(scene(("dep", 1.0 * NM_M, 1100.0, 300.0, "L2", 20.0, 60.0),
                        ("arr", 0.0, 0.0, 300.0, "L1", True, 90.0))) == []


#: The arrival runway R (landing east, its threshold at `THRESHOLD_M`) and runways of other directions (S11): N1 north,
#: its path crossing R's approach 1,000 m before R's threshold; N2 north, crossing R 1,000 m past its threshold; D
#: south-east, its centreline meeting R's 1,000 m before R's threshold and 707 m behind its own (diverging); O R's
#: opposite end; N3 north, crossing R's approach 5,000 m before R's threshold.
LINES = {"R": RunwayLine(THRESHOLD_M, 0.0, 90.0, 3000.0), "N1": RunwayLine(2000.0, -1500.0, 0.0, 1000.0),
         "N2": RunwayLine(4000.0, -1500.0, 0.0, 1000.0), "D": RunwayLine(2500.0, -500.0, 135.0, 2000.0),
         "O": RunwayLine(6000.0, 0.0, 270.0, 3000.0), "N3": RunwayLine(-2000.0, -1500.0, 0.0, 1000.0)}


def lined(*aircraft, release: float | None = None) -> Traffic:
    return replace(scene(*aircraft, release=release), runway_lines=LINES)


def test_flight_paths_cross_where_both_paths_reach():
    """`path_crossing`: the arrival's distance before its threshold and the departure's past its own at the crossing;
    none for parallel or reciprocal runways, or a meeting point behind the departure's threshold."""
    assert path_crossing(LINES["R"], LINES["N1"]) == pytest.approx((1000.0, 1500.0))
    assert path_crossing(LINES["R"], LINES["N2"]) == pytest.approx((-1000.0, 1500.0))
    assert path_crossing(LINES["R"], LINES["O"]) is None and path_crossing(LINES["R"], LINES["D"]) is None


def test_j8_j9_hold_an_arrival_before_a_crossing_until_the_departure_has_passed_it():
    """J8 (3-10-4 a, v2): within the departure's minute the arrival stays before the crossing until the departure has
    passed it; J9: once passed, or the crossing at or past the threshold (J15's), no minimum; both answer. Without the
    runways' lines, or under v1: the radar rule."""
    def pair(arrival_east, departure_past, runway="N1", traffic=lined, judge=V2):
        e = LINES[runway].e_m
        return judged(traffic(("arr", arrival_east, 0.0, 300.0, "R", True, 90.0),
                              ("dep", e, -1500.0 + departure_past, 200.0, runway, 10.0, 0.0, departure_past, 1000.0),
                              release=5000.0), judge)
    clear = only(pair(1500.0, 500.0))                                           # 1,500 m before the threshold
    assert (clear.kind, clear.required_m, clear.distance_m, clear.lost) == (CROSSING_PATHS, 1000.0, 1500.0, False)
    late = only(pair(2500.0, 500.0))                                            # 500 m before it: past the crossing
    assert late.lost and late.responsible == (0, 1) and late.relation == "unrelated"
    assert pair(2500.0, 1600.0) == []                                           # the departure has passed it
    assert pair(2500.0, 500.0, runway="N2") == []                               # a crossing past the threshold
    assert only(pair(2500.0, 500.0, traffic=scene)).kind == RADAR_OR_VERTICAL
    assert only(pair(2500.0, 500.0, judge=V1)).kind == RADAR_OR_VERTICAL


def test_j8_holds_an_arrival_only_behind_a_departure_that_preceded_it():
    """The departure must precede (S11): an arrival already past the crossing where it flew at the departure's roll
    start crossed first, and the radar rule judges the pair."""
    def pair(release):
        return only(judged(lined(("arr", 0.0, 0.0, 300.0, "R", True, 90.0),
                                 ("dep", -2000.0, -1000.0, 200.0, "N3", 0.0, 0.0, 500.0, 1000.0), release=release)))
    # the crossing is 5,000 m before the threshold
    assert (pair(5240.0).kind, pair(5240.0).lost) == (CROSSING_PATHS, True)
    assert pair(4240.0).kind == RADAR_OR_VERTICAL


def test_j15_at_the_threshold_holds_a_crossing_beyond_it():
    """J15 (3-10-4 a at the threshold, v2): an arrival over its threshold has crossed every point before it: each
    departure within its minute whose path crosses the arrival's at or past the threshold and has not passed the
    crossing is a loss, both responsible; v1 has no such rule."""
    def found(runway, departure_past, since=10.0, judge=V2):
        e = LINES[runway].e_m
        losses = step_losses(lined(("arr", THRESHOLD_M, 0.0, 15.0, "R", True, 90.0),
                                   ("dep", e, -1500.0 + departure_past, 200.0, runway, since, 0.0, departure_past,
                                    1000.0), release=5000.0), [0], SEPARATION, judge)
        return [loss for loss in losses if loss.kind in (CROSSING_PATHS, CROSSING_AT_THRESHOLD)]
    loss = only(found("N2", 500.0))
    assert loss.kind == CROSSING_AT_THRESHOLD
    assert (loss.i, loss.j, loss.required_m, loss.distance_m, loss.responsible) == (0, 1, 1500.0, 500.0, (0, 1))
    assert found("N2", 1600.0) == [] and found("N2", 500.0, since=DEPARTURE_RULES_S) == []
    assert only(found("N1", 500.0)).kind == CROSSING_PATHS                    # before the threshold: the pair rule's only
    assert found("N2", 500.0, judge=V1) == []


def test_j10_a_departure_off_a_diverging_runway_turning_away_needs_no_minimum():
    """J10 (5-8-5 d, v2): nonintersecting runways diverging ≥ 15°, the departure's track ≥ 30° from the arrival's
    course: no minimum; under 30°, the opposite end, or under v1: the radar rule."""
    def pair(runway, track, judge=V2):
        return judged(lined(("arr", 1500.0, 0.0, 300.0, "R", True, 90.0),
                            ("dep", 3000.0, -1000.0, 200.0, runway, 10.0, track, 700.0, 2000.0)), judge)
    assert pair("D", 135.0) == []
    assert only(pair("D", 100.0)).kind == RADAR_OR_VERTICAL
    assert only(pair("O", 270.0)).kind == RADAR_OR_VERTICAL
    assert only(pair("D", 135.0, V1)).kind == RADAR_OR_VERTICAL


@pytest.mark.parametrize("judge", [V1, V2])
def test_j11_j12_two_departures_diverging_need_1_nm_off_one_runway_and_none_off_wide_parallels(judge):
    """J11 / J12 (5-8-3 a / b), while the later one (the shorter time since its lift-off) is within a minute of it; not
    diverging 15°: the radar rule."""
    def pair(track_b, runway_b="R", since_b=10.0):
        return judged(scene(("dep", 3000.0, 0.0, 600.0, "R", since_b + 40.0, 90.0),
                            ("dep", 700.0, 300.0, 400.0, runway_b, since_b, track_b)), judge)
    diverging = only(pair(70.0))
    assert (diverging.kind, diverging.required_m, diverging.lost) == (DIVERGING_DEPARTURES, 1.0 * NM_M, False)
    assert diverging.responsible == (0, 1)
    assert only(pair(80.0)).kind == RADAR_OR_VERTICAL and only(pair(80.0)).lost
    assert only(pair(70.0, since_b=DEPARTURE_RULES_S)).kind == RADAR_OR_VERTICAL
    # across north: 350° and 010° diverge by 20°, 355° and 005° by 10°
    across = lambda a, b: judged(scene(("dep", 3000.0, 0.0, 600.0, "R", 50.0, a),
                                       ("dep", 700.0, 300.0, 400.0, "R", 10.0, b)), judge)
    assert only(across(350.0, 10.0)).kind == DIVERGING_DEPARTURES
    assert only(across(355.0, 5.0)).kind == RADAR_OR_VERTICAL
    assert judged(scene(("dep", 3000.0, 0.0, 600.0, "L1", 50.0, 90.0),
                        ("dep", 1500.0, 1100.0, 400.0, "L2", 10.0, 60.0)), judge) == []


def test_an_unknown_track_never_diverges():
    """J6 does not apply to a departure whose track is unknown: J7's release (v2)."""
    unknown = Traffic(np.array([0.0, 1.0 * NM_M]), np.array([0.0, 1100.0]), np.full(2, 300.0), ("L1", None),
                      np.array([0.0, np.nan]), np.array([0.0, np.nan]), np.array([0.0, np.nan]),
                      np.array([True, False]), (None, None), departure_runway=(None, "L2"),
                      since_liftoff_s=np.array([np.nan, 20.0]), track_deg=np.array([90.0, np.nan]),
                      ground_speed_mps=np.array([ARRIVAL_MPS, np.nan]),
                      before_at_roll_m=np.array([[np.nan, np.nan], [5000.0, np.nan]]))
    assert only(judged(unknown)).kind == DEPARTURE_ARRIVAL


def test_the_arrivals_contract_judges_a_departure_by_the_radar_rule_alone():
    """`ifr-arrivals` (the mask's rule 102): within its minute a departure is J4's, and no threshold rule but J13."""
    arrival_departure = scene(("arr", 2500.0, 0.0, 300.0, "R", True, 90.0), ("dep", 6000.0, 0.0, 300.0, "R", 0.0, 90.0))
    assert only(judged(arrival_departure, IFR_ARRIVALS)).kind == RADAR_OR_VERTICAL
    over = scene(("arr", THRESHOLD_M, 0.0, 15.0, "R", True, 90.0),
                 ("dep", THRESHOLD_M + 1500.0, 0.0, 200.0, "R", 30.0, 90.0, 1500.0, 3000.0))
    assert ARRIVAL_BEHIND_DEPARTURE not in {x.kind for x in step_losses(over, [0], SEPARATION, IFR_ARRIVALS)}


def test_the_contracts_are_written_out_and_refuse_what_they_cannot_be():
    """Every contract ends with J4 and holds it once; a rule of the wrong kind or an unknown name is refused; the
    release is J16 in v1 and J5 in v2–v4, never both; only v3 and v4 hold departures before their lift-off; v4 is v3
    with J21, J22 in place of J6, J7."""
    assert set(CONTRACTS) == {"ifr-arrivals", "ifr-departures-v1", "ifr-departures-v2", "ifr-departures-v3",
                              "ifr-departures-v4"}
    for each in CONTRACTS.values():
        assert contract(each.name) is each and each.pair_rules[-1] == JudgeRule.RADAR
    assert JudgeRule.RELEASE_ESTIMATED in V1.pair_rules and JudgeRule.RELEASE not in V1.pair_rules
    assert JudgeRule.RELEASE in V2.pair_rules and JudgeRule.RELEASE_ESTIMATED not in V2.pair_rules
    assert JudgeRule.RELEASE in V3.pair_rules and JudgeRule.RELEASE_ESTIMATED not in V3.pair_rules
    assert [c.name for c in CONTRACTS.values() if c.departure_holding_s is not None] == ["ifr-departures-v3",
                                                                                         "ifr-departures-v4"]
    assert V3.departure_holding_s == V4.departure_holding_s == 600.0           # the user 2026-11-24: 10 minutes
    swapped = {JudgeRule.WIDE_PARALLELS_DIVERGING: JudgeRule.WIDE_PARALLELS_TURNING,
               JudgeRule.WIDE_PARALLELS_RELEASE: JudgeRule.WIDE_PARALLELS_RELEASE_TURNING}
    assert V4.pair_rules == tuple(swapped.get(r, r) for r in V3.pair_rules) and V4.threshold_rules == V3.threshold_rules
    with pytest.raises(ValueError, match="radar rule"):
        JudgeContract("x", (JudgeRule.RADAR, JudgeRule.IN_TRAIL), ())
    with pytest.raises(ValueError, match="threshold rules"):
        JudgeContract("x", (JudgeRule.WAKE_AT_THRESHOLD, JudgeRule.RADAR), ())
    with pytest.raises(ValueError, match="none of"):
        contract("ifr-departures-v5")


def test_v3_a_holding_departure_is_judged_by_no_rule_and_a_rolling_one_by_the_release_rules_alone():
    """`ifr-departures-v3` (the user 2026-11-24): before its roll start (`DEPARTURE_ROLL_S` before its lift-off) a
    departure at its holding point is not judged against any aircraft (J17); rolling, the release rules judge it as v2
    (J5, here the arrival 2,740 m out at the roll start: lost), and no other minimum holds on the ground (J18: no radar
    rule against an arrival not established, no 1 NM against an airborne departure); from its lift-off, as v2."""
    def pairs(since, established=True, other=None, release=2740.0):
        partner = other or ("arr", 2500.0, 0.0, 300.0, "R", established, 90.0)
        return judged(scene(partner, ("dep", 3500.0, 0.0, 30.0, "R", since, 90.0), release=release), V3)
    holding = -DEPARTURE_ROLL_S - 2.0
    assert pairs(holding) == [] and pairs(holding, established=False) == []
    rolling = only(pairs(-10.0))
    assert (rolling.kind, rolling.lost, rolling.distance_m) == (DEPARTURE_ARRIVAL, True, 2740.0)
    assert pairs(-10.0, established=False) == []                               # J18: no radar rule on the ground
    airborne = ("dep", 3600.0, 0.0, 300.0, "R", 10.0, 120.0)
    assert pairs(-10.0, other=airborne) == [] and pairs(holding, other=airborne) == []
    assert only(pairs(10.0, established=False)).kind == RADAR_OR_VERTICAL      # airborne, its minute: as v2
    assert only(judged(scene(("dep", 3600.0, 0.0, 300.0, "R", 10.0, 120.0), ("dep", 3500.0, 0.0, 300.0, "R", 5.0, 90.0)),
                       V3)).kind == DIVERGING_DEPARTURES                       # both airborne: J11 as v2


def test_v3_at_the_threshold_a_rolling_departure_holds_the_arrival_and_a_holding_one_does_not():
    """J19 (3-10-3 a): an arrival over its threshold while a departure off that runway end rolls on it has crossed
    the threshold of an occupied runway (read as 0 m from the threshold: it has not departed); a holding departure is
    not on the runway; an airborne one is J14's. J20 (3-10-4 a): a crossing departure holds the arrival from its roll
    start, not while it holds."""
    def threshold(since, past, length=3000.0):
        found = step_losses(scene(("arr", THRESHOLD_M, 0.0, 15.0, "R", True, 90.0),
                                  ("dep", THRESHOLD_M + past, 0.0, 0.0, "R", since, 90.0, past, length)),
                            [0], SEPARATION, V3)
        return [loss for loss in found if loss.kind == ARRIVAL_BEHIND_DEPARTURE]
    rolling = only(threshold(-1.0, 1900.0))                                    # 6,000 ft along, still on the ground
    assert (rolling.distance_m, rolling.responsible) == (0.0, (0, 1))
    assert threshold(-DEPARTURE_ROLL_S - 2.0, 0.0) == []                        # holding beside the threshold
    assert only(threshold(30.0, 1500.0)).distance_m == 1500.0 and threshold(30.0, 1900.0) == []   # airborne: J14

    def crossing(since):
        e = LINES["N2"].e_m
        losses = step_losses(lined(("arr", THRESHOLD_M, 0.0, 15.0, "R", True, 90.0),
                                   ("dep", e, -1500.0 + 500.0, 0.0, "N2", since, 0.0, 500.0, 1000.0), release=5000.0),
                             [0], SEPARATION, V3)
        return [loss for loss in losses if loss.kind == CROSSING_AT_THRESHOLD]
    assert only(crossing(-10.0)).distance_m == 500.0 and crossing(-DEPARTURE_ROLL_S - 2.0) == []


def test_a_scene_without_departures_is_judged_as_before_and_traffic_refuses_a_broken_departure():
    plain = Traffic(np.array([0.0, 2000.0]), np.zeros(2), np.full(2, 300.0), ("R", "R"), np.array([0.0, 2000.0]),
                    np.zeros(2), np.zeros(2), np.array([True, True]), (None, None))
    assert plain.departure_runway == (None, None) and np.isnan(plain.since_liftoff_s).all()
    assert np.isnan(plain.past_threshold_m).all() and np.isnan(plain.ground_speed_mps).all()
    assert np.isnan(plain.before_at_roll_m).all() and plain.before_at_roll_m.shape == (2, 2)
    none = dict(along_m=np.full(1, np.nan), track_minus_course_deg=np.full(1, np.nan),
                right_of_course_m=np.full(1, np.nan), established=np.zeros(1, bool), category=(None,))
    with pytest.raises(ValueError, match="time since its lift-off"):
        Traffic(np.zeros(1), np.zeros(1), np.zeros(1), (None,), **none, departure_runway=("R",),
                since_liftoff_s=np.full(1, np.nan))
    with pytest.raises(ValueError, match="no runway in force"):
        Traffic(np.zeros(1), np.zeros(1), np.zeros(1), ("R",), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1, bool),
                (None,), departure_runway=("R",), since_liftoff_s=np.zeros(1))
    with pytest.raises(ValueError, match="only a departure has a distance past"):
        Traffic(np.zeros(1), np.zeros(1), np.zeros(1), (None,), **none, past_threshold_m=np.zeros(1),
                from_threshold_m=np.zeros(1), runway_length_m=np.full(1, 3000.0))
    with pytest.raises(ValueError, match="track exactly when it has a ground speed"):
        Traffic(np.zeros(1), np.zeros(1), np.zeros(1), (None,), **none, track_deg=np.full(1, 90.0))
    with pytest.raises(ValueError, match="a release is given"):
        replace(plain, before_at_roll_m=np.array([[np.nan, 1.0], [np.nan, np.nan]]))
    joined = Traffic.joined([plain, scene(("dep", 0.0, 0.0, 100.0, "R", 5.0, 90.0, 400.0, 3000.0))]).take([2, 0])
    assert joined.departure_runway == ("R", None) and joined.since_liftoff_s[0] == 5.0
    assert (joined.past_threshold_m[0], joined.runway_length_m[0], joined.ground_speed_mps[0]) == (400.0, 3000.0, 80.0)
    both = Traffic.joined([scene(("arr", 0.0, 0.0, 300.0, "R", True, 90.0), ("dep", 6000.0, 0.0, 300.0, "R", 0.0, 90.0),
                                 release=4000.0), plain]).take([1, 0, 2])
    assert both.before_at_roll_m[0, 1] == 4000.0 and np.isnan(both.before_at_roll_m[0, 2])


def test_v4_5_8_5_on_wide_parallels_reads_the_departure_s_first_turn_on_the_roll_too():
    """`ifr-departures-v4` (the user 2026-11-25): on wide parallels the departure's first turn (its track in its first
    `DEPARTURE_TURN_S` after lift-off, `Traffic.departure_turn_deg`) decides 5-8-5 for its whole minute, the roll too:
    turning 30° or more from the arrival runway's course (either way), no minimum (J21); less, 5-8-4's release (J22),
    whatever its track now. v3 reads the track now, so on the roll (the runway's course) it always takes the release.
    A first turn not known never diverges."""
    def pairs(turn, since=-10.0, judge=V4, track=90.0):
        traffic = scene(("arr", 2500.0, 0.0, 300.0, "L1", True, 90.0),
                        ("dep", 1.0 * NM_M, 1100.0, 30.0, "L2", since, track), release=2740.0)
        return judged(replace(traffic, departure_turn_deg=np.array([[np.nan, np.nan], turn])), judge)
    assert pairs((88.0, 125.0)) == [] and pairs((55.0, 92.0)) == []          # right or left, 30° or more
    assert pairs((88.0, 125.0), since=30.0, track=95.0) == []                 # airborne, not turned yet: as on the roll
    lost = only(pairs((88.0, 110.0)))                                         # 20° only: the release, lost
    assert (lost.kind, lost.relation, lost.lost, lost.distance_m) == (DEPARTURE_ARRIVAL, "dependent", True, 2740.0)
    assert only(pairs((88.0, 110.0), since=30.0, track=125.0)).lost          # the track now does not decide
    assert only(pairs((88.0, 125.0), judge=V3)).lost                          # v3: the track now, the runway's
    assert only(pairs((np.nan, np.nan))).lost


def test_a_departure_s_first_turn_is_its_tracks_furthest_left_and_right_in_its_first_40_s():
    """`departure_turn`: at each 2 s row from the lift-off to `DEPARTURE_TURN_S` after it, the track over the next 4 s;
    the two furthest left and right of the first; rows before the lift-off, after the time and spans under 1 m read
    nothing; no track at all: NaN."""
    step, liftoff = 2.0, 1000.0
    times = 994.0 + step * np.arange(40)                                      # rows from 6 s before the lift-off
    heading = np.where(times < liftoff + 20.0, 90.0, 90.0 + 3.0 * (times - liftoff - 20.0))   # 3°/s from 20 s on
    heading = np.where(times < liftoff, 0.0, heading)                         # before the lift-off: north (not read)
    e, n = np.zeros(len(times)), np.zeros(len(times))
    for k in range(1, len(times)):
        e[k] = e[k - 1] + 160.0 * math.sin(math.radians(heading[k - 1]))
        n[k] = n[k - 1] + 160.0 * math.cos(math.radians(heading[k - 1]))
    low, high = departure_turn(e, n, times[0], step, liftoff)
    # the last track read: from the row at 40 s over 4 s, the two 2 s legs at 150° and 156° (equal legs: 153°)
    assert low == pytest.approx(90.0) and high == pytest.approx(90.0 + 3.0 * (DEPARTURE_TURN_S - 20.0 + 1.0))
    assert all(math.isnan(t) for t in departure_turn(np.zeros(5), np.zeros(5), 0.0, step, 0.0))   # no motion
    assert all(math.isnan(t) for t in departure_turn(e, n, times[0], step, times[-1] + 10.0))     # not lifted off
