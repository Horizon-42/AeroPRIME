"""The window check and its rows on a synthetic final: one recorded aircraft 2 NM ahead on the same runway."""

import math
from dataclasses import replace

import casadi as ca
import numpy as np
import pytest
from geokit import METRES_PER_DEG_LAT, NM_M, metres_per_deg_lon

from optimization.traffic import rules
from optimization.traffic.tests import airport
from optimization.approach_constraints import TargetFrame
from optimization.traffic import check as check_module
from optimization.traffic.check import FlownTrack, Window, check, check_times, landing_clear_s
from optimization.traffic.check import Conflict
from optimization.collocation.optimizer import AuxVariables
from optimization.traffic.rows import (
    CROSSING, EITHER, EITHER_NEAR, HORIZONTAL, LANDING_AFTER, RELEASE, RELEASE_ESTIMATED, VERTICAL_M, RowSpec,
    either_guess, either_row, extra_rows, row_spec,
)
from optimization.traffic.scene import RecordedFlight, Traffic
from traffic_windows.runways import airport_separation
from trajectory_data_process.identity import ARRIVAL, DEPARTURE, OTHER

LAT0, LON0, T0 = 35.0, -78.0, 1_800_000_000.0
SPEED = 70.0
GEOMETRY = airport.airport(LAT0, LON0, {"09": (LAT0, LON0, 90.0)})     # course 090, the threshold at the target
FINALS = airport.finals(GEOMETRY, 10_000.0)                              # FAF 10 km


def _west(metres):
    """The longitude ``metres`` west of the threshold."""
    return LON0 - metres / metres_per_deg_lon(LAT0)


def _final(t, start_before_m, start_t=0.0):
    """Positions on the 09 final at ``SPEED``, ``start_before_m`` before the threshold at ``start_t``."""
    before = start_before_m - SPEED * (np.asarray(t, float) - start_t)
    return np.full_like(before, LAT0), _west(before), 120.0 + np.tan(math.radians(3.0)) * before


def _own(start_before_m, speed=SPEED):
    """The commanded aircraft's record: on the 09 final up to its start, ``start_before_m`` before the threshold, flown
    at ``speed`` (negative: the wrong way, away from the threshold)."""
    t = np.arange(-20.0, 1e-9, 2.0)
    before = start_before_m - speed * t
    return _on_runway("OWN", "09", T0 + t, np.full_like(t, LAT0), _west(before), 120.0 + np.tan(math.radians(3.0)) * before)


def _window(recorded, categories=(None,), own=None, judge="ifr-departures-v1"):
    return Window(
        flight_key="OWN", t0_utc_s=T0, frame=TargetFrame(LAT0, LON0),
        rules=rules.separation({"09": {"lat": LAT0, "lon": LON0, "course_deg": 90.0}}, SPEED),
        runway="09", category=None, recorded=tuple(recorded), categories=tuple(categories),
        uncategorised_types=(), geometry=GEOMETRY, finals=FINALS, separation=airport_separation(GEOMETRY), row_s=2.0,
        own=_own(8000.0) if own is None else own, judge=rules.judge_contract(judge),
    )


def _flown(start_before_m):
    t = np.arange(0.0, start_before_m / SPEED + 1e-9, 0.5)
    lat, lon, alt = _final(t, start_before_m)
    return FlownTrack(t, lat, lon, alt)


def _ahead(start_before_m, first_s=0.0):
    t = np.arange(first_s, start_before_m / SPEED + 1e-9, 2.0)
    lat, lon, alt = _final(t, start_before_m)
    return _on_runway("AHEAD", "09", T0 + t, lat, lon, alt)


def _on_runway(key, runway, t, lat, lon, alt, go_around=None):
    """A recorded flight with ``runway`` in force at every sample after its first (a layer flight's R is in force only
    after its row 0: `Recorded.runway_in_force`), never going around unless ``go_around`` (per sample) says so."""
    g = np.zeros(len(t), dtype=bool) if go_around is None else np.asarray(go_around, dtype=bool)
    return RecordedFlight(key, runway, None, t, lat, lon, alt, (None,) + (runway,) * (len(t) - 1), g, ARRIVAL, None)


def test_an_aircraft_over_its_threshold_is_judged_at_it_and_the_one_behind_answers():
    # own lands (its replay ends 5 cm past the threshold); a recorded aircraft 2.9 NM behind it on the 3° path, ~920 ft
    # above it: the follower's loss at every instant: in trail once both are inside the FAF; at the landing instant own
    # is past its threshold, off its final (radar), and over it answers for nothing
    end_t = (8000.0 + 0.05) / SPEED
    t = np.append(np.arange(0.0, end_t, 0.5), end_t)
    lat, lon, alt = _final(t, 8000.0)
    behind = 8000.0 + 2.9 * NM_M
    tr = np.arange(0.0, end_t + 2.0, 2.0)
    rlat, rlon, ralt = _final(tr, behind)
    found = check(_window([_on_runway("BEHIND", "09", T0 + tr, rlat, rlon, ralt)]),
                  FlownTrack(t, lat, lon, alt), step_s=2.0)
    assert [c.kind for c in found.conflicts if c.t_s == end_t] == [rules.RADAR_OR_VERTICAL]
    assert {c.kind for c in found.conflicts if 60.0 < c.t_s < end_t} == {rules.IN_TRAIL}
    assert not any(c.responsible for c in found.conflicts)


def test_the_frame_is_the_targets_and_states_its_east_error():
    frame = TargetFrame(LAT0, LON0)
    n, e = frame.to_ne(LAT0 + 1000.0 / METRES_PER_DEG_LAT, LON0)
    assert float(e) == pytest.approx(0.0) and float(n) == pytest.approx(1000.0, rel=0.01)
    lat = LAT0 + 0.2
    assert frame.east_scale_error([lat]) == pytest.approx(abs(math.cos(math.radians(LAT0)) / math.cos(math.radians(lat)) - 1),
                                                          rel=0.01)


def test_check_finds_the_in_trail_loss_the_follower_answers_for():
    window = _window([_ahead(8000.0 - 2.0 * NM_M)])         # 2 NM ahead at t = 0, same speed
    found = check(window, _flown(8000.0), step_s=1.0)
    in_trail = [c for c in found.conflicts if c.kind == rules.IN_TRAIL]
    assert in_trail and all(c.responsible for c in in_trail)
    assert in_trail[0].required_m == pytest.approx(3.0 * NM_M)       # categories unknown: the radar minimum
    assert in_trail[0].distance_m == pytest.approx(2.0 * NM_M, rel=1e-3)
    assert found.background == 0
    # the leader's landing (its last sample) is a check instant (the wake rule's)
    assert window.recorded[0].end_utc_s - T0 in set(check_times(window, 8000.0 / SPEED, 1.0))


def test_the_release_reads_the_replay_from_its_first_time_and_the_records_before_it():
    """`check.position_at` (the release's lookup, judge_rules.md §5): the commanded aircraft on its replay from its
    first time, before it on its record; a recorded aircraft on its record; None where no record holds the time."""
    leader = _ahead(8000.0 - 2.0 * NM_M, first_s=-20.0)
    window, flown = _window([leader]), _flown(8000.0)
    at = check_module.position_at(window, flown)
    assert at("OWN", T0 + 4.0) == pytest.approx(check_module._on_chart(window, *flown.at(4.0))[:2])
    assert at("OWN", T0 - 10.0) == pytest.approx(check_module._recorded_at(window, window.own, T0 - 10.0)[:2])
    assert at("OWN", T0 - 100.0) is None
    assert at(leader.flight_key, T0 - 10.0) == pytest.approx(check_module._recorded_at(window, leader, T0 - 10.0)[:2])
    assert at(leader.flight_key, T0 - 30.0) is None


def test_before_its_first_flown_row_the_commanded_aircrafts_motion_is_read_off_its_record():
    # a leader seen from 20 s before the start: in the first row the commanded aircraft's track is its record's; on its
    # record it flies the final (in trail), flying the wrong way it is not established (radar or vertical)
    leader = _ahead(8000.0 - 2.0 * NM_M, first_s=-20.0)
    first = [c for c in check(_window([leader]), _flown(8000.0), step_s=1.0).conflicts if c.t_s < 2.0]
    assert first and {(c.kind, c.responsible) for c in first} == {(rules.IN_TRAIL, True)}
    away = _window([leader], own=_own(8000.0, speed=-SPEED))
    assert {c.kind for c in check(away, _flown(8000.0), step_s=1.0).conflicts if c.t_s < 2.0} == {
        rules.RADAR_OR_VERTICAL}


def test_a_horizontal_row_measures_the_distance_to_the_record_at_the_nodes_symbolic_time():
    window = _window([_ahead(8000.0 - 2.0 * NM_M)])
    spec = RowSpec(HORIZONTAL, 20.0, 0, 3.0 * NM_M)
    node_times = np.array([10.0, 20.0, 30.0, 200.0])                   # the last is outside the row window
    rows = extra_rows([spec], window, node_times, row_window_s=60.0)
    nodes = [ca.SX.sym(f"x{k}", 6) for k in range(4)]
    times = [ca.SX.sym(f"t{k}") for k in range(4)]
    out = rows(nodes, times, AuxVariables())
    assert len(out) == 3 and all(lb == pytest.approx((3.0 * NM_M) ** 2) for _e, lb, _u in out)
    # node 1 at the follower's own position on the final, at t = 25 s: the gap is the 2 NM spacing
    n, e = window.frame.to_ne(*_final(25.0, 8000.0)[:2])
    gap2 = ca.Function("g", [nodes[1], times[1]], [out[1][0]])([float(n), float(e), 0, 0, 0, 0], 25.0)
    assert math.sqrt(float(gap2)) == pytest.approx(2.0 * NM_M, rel=1e-3)


def test_the_wake_at_the_threshold_asks_for_a_later_landing_on_the_approach_clock():
    leader = _ahead(8000.0 - 2.0 * NM_M)
    leader_landed = leader.end_utc_s - T0
    conflict = Conflict(leader_landed, 0, rules.AT_THRESHOLD, 5.0 * NM_M, 2.0 * NM_M, 0.0, True, True,
                        rules.CLOCK_GAP, False)
    spec = row_spec(conflict, _window([leader]), margin=0.01)
    assert spec.family == LANDING_AFTER
    assert spec.bound == pytest.approx(leader_landed + 5.0 * NM_M * 1.01 / SPEED)
    # two parallels: the leader's threshold 1 NM further along its course lands it 1 NM "later" on the clock
    targets = {"09": {"lat": LAT0, "lon": LON0, "course_deg": 90.0},
               "09B": {"lat": LAT0 + 300.0 / METRES_PER_DEG_LAT, "lon": LON0 + NM_M / metres_per_deg_lon(LAT0),
                       "course_deg": 90.0}}
    window = _window([_on_runway("AHEAD", "09B", leader.t_utc_s, leader.lat_deg, leader.lon_deg, leader.alt_m)])
    window = Window(**{**window.__dict__, "rules": rules.separation(targets, SPEED)})
    a = window.rules.along_nm
    spec = row_spec(conflict, window, margin=0.01)
    assert a["09B"] - a["09"] == pytest.approx(1.0, rel=0.01)
    assert spec.bound == pytest.approx(leader_landed + ((a["09"] - a["09B"]) * NM_M + 5.0 * NM_M * 1.01) / SPEED)


def test_the_kind_of_a_loss_gives_its_row_family():
    either = Conflict(1.0, 0, rules.RADAR_OR_VERTICAL, 5556.0, 1000.0, 200.0, False, True, rules.PAIR_DISTANCE,
                      True)
    spec = row_spec(either, _window([_ahead(1000.0)]), margin=0.01)
    assert (spec.family, spec.bound, spec.vertical) == (EITHER, pytest.approx(5556.0 * 1.01),
                                                        pytest.approx(VERTICAL_M * 1.01))
    # the initial λ: near the side the loss is closer to keeping, here vertical ((1000/5556)² < (200/305)²)
    assert spec.guess == pytest.approx(1.0 - EITHER_NEAR)
    assert either_guess(5000.0, 5556.0, 10.0) == pytest.approx(EITHER_NEAR)
    in_trail = Conflict(2.0, 0, rules.IN_TRAIL, 5556.0, 1000.0, 200.0, False, True, rules.PAIR_DISTANCE, False)
    assert row_spec(in_trail, _window([_ahead(1000.0)]), margin=0.01).family == HORIZONTAL


@pytest.mark.parametrize("gap, dh, separated", [
    (6000.0, 0.0, True),          # horizontal enough
    (100.0, 400.0, True),         # vertical enough
    (100.0, -400.0, True),        # below counts too
    (5000.0, 250.0, False),       # both short: no λ in [0, 1] holds it
    (5556.0, 0.0, True),          # on the horizontal minimum
])
def test_the_either_row_holds_for_some_lambda_exactly_when_one_separation_does(gap, dh, separated):
    lam = ca.SX.sym("lam")
    row = ca.Function("row", [lam], [either_row(gap ** 2, dh, 5556.0, VERTICAL_M, lam)])
    best = max(float(row(x)) for x in np.linspace(0.0, 1.0, 101))     # linear in λ: an end of [0, 1] is the best
    assert (best >= -1e-12) == separated


def test_an_either_row_and_the_presence_weight_after_a_landing():
    window = _window([_ahead(8000.0 - 2.0 * NM_M)])
    landed = window.recorded[0].end_utc_s - T0
    node_times = np.array([landed - 5.0, landed + 30.0])
    specs = [RowSpec(EITHER, landed - 5.0, 0, 3.0 * NM_M, VERTICAL_M, 0.25),
             RowSpec(HORIZONTAL, landed + 20.0, 0, 3.0 * NM_M)]
    nodes = [ca.SX.sym("a", 6), ca.SX.sym("b", 6)]
    times = [ca.SX.sym("ta"), ca.SX.sym("tb")]
    aux = AuxVariables()
    either, horizontal = extra_rows(specs, window, node_times, row_window_s=10.0)(nodes, times, aux)
    assert (aux.lb, aux.ub, aux.guess) == ([0.0], [1.0], [0.25])      # one λ, for the either row only
    assert either[1:] == (0.0, ca.inf)
    # node 0, the leader in the air, at the leader's own position but 400 m below it: the vertical side (λ = 0) holds
    lat, lon, h_leader = _final(landed - 5.0, 8000.0 - 2.0 * NM_M)
    n, e = window.frame.to_ne(lat, lon)
    row = ca.Function("v", [nodes[0], times[0], aux.symbols[0]], [either[0]])
    assert float(row([float(n), float(e), float(h_leader) - 400.0, 0, 0, 0], landed - 5.0, 0.0)) > 0.0
    assert float(row([float(n), float(e), float(h_leader) - 100.0, 0, 0, 0], landed - 5.0, 0.0)) < 0.0
    # 30 s after the leader landed it is relaxed fully: any position, any λ
    assert float(row([float(n), float(e), float(h_leader), 0, 0, 0], landed + 30.0, 0.5)) >= 0.0
    # the horizontal row at node 1, 30 s after the leader landed: relaxed by the full weight, at any position
    g = ca.Function("g", [nodes[1], times[1]], [horizontal[0]])
    assert float(g([0, 0, 0, 0, 0, 0], landed + 30.0)) >= horizontal[1] - 1e-6
    assert float(g([0, 0, 0, 0, 0, 0], landed - 30.0)) < horizontal[1]      # in the air: not relaxed


def test_the_check_reads_a_recorded_aircrafts_r_and_g_at_each_instant():
    """The R and G of a recorded aircraft's sample at or before the instant: 2.9 NM behind the commanded aircraft
    with no runway in force it is off the approach clock, so no in-trail loss is found with it."""
    end_t = 8000.0 / SPEED
    t = np.arange(0.0, end_t + 1e-9, 0.5)
    lat, lon, alt = _final(t, 8000.0)
    tr = np.arange(0.0, end_t + 2.0, 2.0)
    rlat, rlon, ralt = _final(tr, 8000.0 + 2.9 * NM_M)
    flown = FlownTrack(t, lat, lon, alt)
    said = _on_runway("BEHIND", "09", T0 + tr, rlat, rlon, ralt)
    unsaid = RecordedFlight("BEHIND", "09", None, T0 + tr, rlat, rlon, ralt, (None,) * len(tr),
                            np.zeros(len(tr), dtype=bool), ARRIVAL, None)
    assert any(c.kind == rules.IN_TRAIL for c in check(_window([said]), flown, step_s=2.0).conflicts)
    assert not any(c.kind == rules.IN_TRAIL for c in check(_window([unsaid]), flown, step_s=2.0).conflicts)
    assert said.sample_at(T0 + 3.0) == 1 and said.sample_at(T0 + 4.0) == 2
    # its runway said halfway: off the approach clock before (radar and vertical only), in trail from that sample on
    half = len(tr) // 2
    later = RecordedFlight("BEHIND", "09", None, T0 + tr, rlat, rlon, ralt, (None,) * half + ("09",) * (len(tr) - half),
                           np.zeros(len(tr), dtype=bool), ARRIVAL, None)
    found = check(_window([later]), flown, step_s=2.0).conflicts
    assert {c.kind for c in found if c.t_s < tr[half]} == {rules.RADAR_OR_VERTICAL}
    assert min(c.t_s for c in found if c.kind == rules.IN_TRAIL) == tr[half]
    # under G at every sample it is not established: off the in-trail rule, judged on radar and the vertical
    around = _on_runway("BEHIND", "09", T0 + tr, rlat, rlon, ralt, go_around=np.ones(len(tr), dtype=bool))
    assert {c.kind for c in check(_window([around]), flown, step_s=2.0).conflicts} == {rules.RADAR_OR_VERTICAL}


def _departure(liftoff_s, end_s, kind=DEPARTURE, lifted_off_before_s=0.0):
    """A track lifting off 09 at its threshold at ``T0 + liftoff_s`` and flying east at ``SPEED``, climbing 5 m/s, to
    ``T0 + end_s`` (a departure; ``kind`` other: the same track with no runway). ``lifted_off_before_s``: its recorded
    lift-off that much earlier than its first sample (a track that starts in the air)."""
    t = np.arange(liftoff_s, end_s + 1e-9, 2.0)
    out = SPEED * (t - liftoff_s)
    lon = LON0 + out / metres_per_deg_lon(LAT0)
    return RecordedFlight("DEP", None, None, T0 + t, np.full_like(t, LAT0), lon, 120.0 + 5.0 * (t - liftoff_s),
                          (None,) * len(t), np.zeros(len(t), dtype=bool), kind, "09" if kind == DEPARTURE else None,
                          T0 + liftoff_s - lifted_off_before_s if kind == DEPARTURE else math.nan)


def test_a_departure_is_judged_by_the_departure_rule_in_its_first_minute_and_its_end_is_no_landing():
    """Design recorded_traffic_kinds.md S7, S10: the check gives a departure's runway and time since lift-off to the
    judge; a departure lifting off at 95 s began its roll at 63 s, when the arrival (8 km out at 0 s, 70 m/s) was
    3,590 m out: under 5-8-4's 2 NM, a release row; the departure's last sample is no check instant (only a landing
    is)."""
    departure = _departure(95.0, 125.0)                 # its end on an odd second: off the 2 s grid
    window = _window([departure])
    found = check(window, _flown(8000.0), step_s=2.0)
    lost = [c for c in found.conflicts if c.kind == rules.DEPARTURE_ARRIVAL]
    assert lost and all(c.required_m == pytest.approx(2.0 * NM_M) for c in lost)
    # over its threshold (its last instant) the commanded aircraft answers only for 3-10-3 a2 on it (the user
    # 2026-11-23: the threshold rules on a landed aircraft)
    landed = 8000.0 / SPEED // 2.0 * 2.0
    assert all(c.responsible == (c.t_s != landed or c.kind == rules.ARRIVAL_BEHIND_DEPARTURE) for c in found.conflicts)
    assert {c.kind for c in found.conflicts if c.t_s == landed} == {rules.DEPARTURE_ARRIVAL,
                                                                  rules.ARRIVAL_BEHIND_DEPARTURE}
    roll_start_s = 95.0 - rules.DEPARTURE_ROLL_S
    assert all(c.distance_m == pytest.approx(8000.0 - SPEED * roll_start_s, abs=1.0) for c in lost)
    assert row_spec(lost[0], window, margin=0.0).family == RELEASE_ESTIMATED      # ifr-departures-v1: J16's estimate
    assert departure.end_utc_s - T0 == 125.0 and 125.0 not in set(check_times(window, 8000.0 / SPEED, 2.0))
    # lifting off at 71 s, its roll began with the arrival 5,270 m out: released, no loss
    early = check(_window([_departure(71.0, 101.0)]), _flown(8000.0), step_s=2.0)
    assert rules.DEPARTURE_ARRIVAL not in {c.kind for c in early.conflicts}
    # a like track as an other track: no departure rule, judged as an aircraft with no runway
    other = check(_window([_departure(95.0, 125.0, OTHER)]), _flown(8000.0), step_s=2.0)
    assert other.conflicts and rules.DEPARTURE_ARRIVAL not in {c.kind for c in other.conflicts}


def test_3_10_3_a2_reads_the_departures_place_on_its_runway_from_the_airport_chart():
    """At the commanded aircraft's landing (114 s) the departure, lifted off its threshold at 95 s, is 1,330 m along:
    within 6,000 ft and before the end of a 3,000 m runway (a loss), past the end of a 1,000 m one (none)."""
    def kinds(length_m):
        geometry = replace(GEOMETRY, candidates=tuple(replace(c, length_m=length_m) for c in GEOMETRY.candidates))
        window = replace(_window([_departure(95.0, 125.0)]), geometry=geometry,
                         finals=airport.finals(geometry, 10_000.0), separation=airport_separation(geometry))
        return {c.kind for c in check(window, _flown(8000.0), step_s=2.0).conflicts}
    assert rules.ARRIVAL_BEHIND_DEPARTURE in kinds(3000.0)
    assert rules.ARRIVAL_BEHIND_DEPARTURE not in kinds(1000.0)


def test_an_estimated_release_row_reads_the_judges_estimate_of_the_commanded_aircraft_at_the_roll_start():
    """J16 (M2e): ``before + V·(t − t_roll) ≥ S'``: the threshold at the frame's origin, the course 090 (before =
    −east)."""
    window = _window([_departure(95.0, 125.0)])
    rows = extra_rows([RowSpec(RELEASE_ESTIMATED, 100.0, 0, 2.0 * NM_M)], window, np.array([100.0]),
                      row_window_s=10.0)
    node, t = ca.SX.sym("x", 6), ca.SX.sym("t")
    (expression, lower, upper), = rows([node], [t], AuxVariables())
    assert lower == pytest.approx(2.0 * NM_M) and upper == ca.inf
    value = ca.Function("r", [node, t], [expression])([0.0, -1000.0, 300.0, 70.0, 0.0, 0.0], 100.0)
    assert float(value) == pytest.approx(1000.0 + 70.0 * (100.0 - (95.0 - rules.DEPARTURE_ROLL_S)))


def test_the_flown_release_is_one_row_at_the_node_nearest_the_roll_start_or_none_before_the_solve():
    """J5 under `ifr-departures-v2` (M2, design judge_rules.md §7): the loss gives a release row at the roll start (63
    s), ``before ≥ S'`` on the ONE node nearest it (60 s of 50, 60, 70); a departure whose roll start is before the
    window's start (lift-off at 20 s) gives no row: the record decided it."""
    window = _window([_departure(95.0, 125.0)], judge="ifr-departures-v2")
    lost = [c for c in check(window, _flown(8000.0), step_s=2.0).conflicts if c.kind == rules.DEPARTURE_ARRIVAL]
    assert lost and all(c.measure == rules.RELEASE for c in lost)
    spec = row_spec(lost[0], window, margin=0.1)
    assert (spec.family, spec.t_s, spec.bound) == (RELEASE, pytest.approx(95.0 - rules.DEPARTURE_ROLL_S),
                                                   pytest.approx(2.2 * NM_M))
    rows = extra_rows([spec], window, np.array([50.0, 60.0, 70.0]), row_window_s=30.0)
    nodes, t = [ca.SX.sym(f"x{k}", 6) for k in range(3)], [ca.SX.sym(f"t{k}") for k in range(3)]
    (expression, lower, upper), = rows(nodes, t, AuxVariables())
    assert lower == pytest.approx(2.2 * NM_M) and upper == ca.inf
    assert ca.depends_on(expression, nodes[1]) and not ca.depends_on(expression, ca.vertcat(nodes[0], nodes[2]))
    value = ca.Function("r", [nodes[1]], [expression])([0.0, -1000.0, 300.0, 70.0, 0.0, 0.0])
    assert float(value) == pytest.approx(1000.0)
    early = replace(lost[0], other=0)
    assert row_spec(early, _window([_departure(20.0, 125.0)], judge="ifr-departures-v2"), margin=0.1) is None


def test_3_10_3_a2_at_the_landing_asks_for_a_landing_after_the_departure_is_clear():
    """J14 (M5) on the landed commanded aircraft: the departure's place is data, so the row is the landing time — the
    first departure sample after the last where it is within 6,000 ft × (1 + κ) of the threshold (lifted off at 95 s
    from the threshold at 70 m/s, sampled every 2 s from 95 s: 2,011.7 m away from 123.7 s, so the sample after 123 s,
    125 s; without the margin 1,828.8 m from 121.1 s, so 123 s)."""
    window = _window([_departure(95.0, 129.0)])
    landed = 8000.0 / SPEED // 2.0 * 2.0
    (loss,) = [c for c in check(window, _flown(8000.0), step_s=2.0).conflicts
               if c.kind == rules.ARRIVAL_BEHIND_DEPARTURE]
    assert loss.t_s == landed and loss.responsible and loss.measure == rules.FROM_THRESHOLD
    spec = row_spec(loss, window, margin=0.1)
    assert spec.family == LANDING_AFTER
    assert spec.bound == pytest.approx(125.0)
    assert landing_clear_s(window, loss, margin=0.0) == pytest.approx(123.0)
    # the landing between two samples, lost there and kept at the next sample: the bound is that sample, past the loss
    between = _window([_departure(87.9, 140.0)])
    (loss,) = [c for c in check(between, _flown(8000.0), step_s=2.0).conflicts
               if c.kind == rules.ARRIVAL_BEHIND_DEPARTURE]
    assert landing_clear_s(between, loss, margin=0.01) == pytest.approx(115.9) and loss.t_s < 115.9


def test_a_crossing_row_holds_the_commanded_aircraft_before_the_crossing():
    """3-10-4 a (S11): ``before ≥ S'``, the crossing's distance before the threshold with the margin; a crossing loss
    gives this family."""
    window = _window([_departure(95.0, 125.0)])
    rows = extra_rows([RowSpec(CROSSING, 100.0, 0, 1000.0)], window, np.array([100.0]), row_window_s=10.0)
    node, t = ca.SX.sym("x", 6), ca.SX.sym("t")
    (expression, lower, upper), = rows([node], [t], AuxVariables())
    assert lower == pytest.approx(1000.0) and upper == ca.inf
    assert float(ca.Function("r", [node, t], [expression])([0.0, -1500.0, 300.0, 70.0, 0.0, 0.0], 100.0)) == 1500.0
    spec = row_spec(Conflict(100.0, 0, rules.CROSSING_PATHS, 1000.0, 1500.0, 50.0, False, True,
                             rules.BEFORE_THRESHOLD, False), window, margin=0.1)
    assert (spec.family, spec.t_s, spec.other, spec.bound) == (CROSSING, 100.0, 0, pytest.approx(1100.0))


def test_the_departure_rule_counts_its_minute_from_the_lift_off_not_from_the_first_sample():
    """The same track whose recorded lift-off is 65 s before its first sample is past 5-8-4's minute at every check:
    the radar rule judges it, not the departure rule."""
    late = check(_window([_departure(95.0, 125.0, lifted_off_before_s=65.0)]), _flown(8000.0), step_s=2.0)
    assert late.conflicts and rules.DEPARTURE_ARRIVAL not in {c.kind for c in late.conflicts}


def test_a_recorded_flight_holds_its_kind_through_json_and_refuses_a_runway_of_another_kind():
    departure = _departure(0.0, 30.0)
    traffic = Traffic(GEOMETRY, (departure,), {}, 2.0, "ifr-arrivals")
    back = Traffic.from_json(traffic.to_json()).flights[0]
    assert (back.kind, back.runway, back.departure_runway, back.arrival) == (DEPARTURE, None, "09", False)
    assert back.liftoff_utc_s == departure.liftoff_utc_s and math.isnan(Traffic.from_json(
        Traffic(GEOMETRY, (_departure(0.0, 30.0, OTHER),), {}, 2.0, "ifr-arrivals").to_json()).flights[0].liftoff_utc_s)
    with pytest.raises(ValueError, match="only a departure, lifts off"):
        RecordedFlight("X", None, None, departure.t_utc_s, departure.lat_deg, departure.lon_deg, departure.alt_m,
                       departure.runway_in_force, departure.go_around, DEPARTURE, "09", departure.t_utc_s[0] + 1.0)
    with pytest.raises(ValueError, match="an arrival has its landed runway"):
        RecordedFlight("X", None, None, departure.t_utc_s, departure.lat_deg, departure.lon_deg, departure.alt_m,
                       departure.runway_in_force, departure.go_around, ARRIVAL, None)
    with pytest.raises(ValueError, match="an arrival has its landed runway"):
        RecordedFlight("X", None, None, departure.t_utc_s, departure.lat_deg, departure.lon_deg, departure.alt_m,
                       departure.runway_in_force, departure.go_around, DEPARTURE, None)
