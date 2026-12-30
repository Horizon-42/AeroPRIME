"""The window check and its rows on a synthetic final: one recorded aircraft 2 NM ahead on the same runway."""

import math

import casadi as ca
import numpy as np
import pytest
from final_approach.fas_geometry import fas_course_geometry
from geokit import METRES_PER_DEG_LAT, NM_M, metres_per_deg_lon

from traffic import rules
from approach_constraints import TargetFrame
from traffic.check import FlownTrack, Window, check, check_times
from traffic.check import Conflict
from collocation.optimizer import AuxVariables
from traffic.rows import EITHER, EITHER_NEAR, HORIZONTAL, LANDING_AFTER, VERTICAL_M, RowSpec, either_guess, either_row, extra_rows, row_spec
from traffic.runways import Runway, established, relative
from traffic.scene import RecordedFlight

LAT0, LON0, T0 = 35.0, -78.0, 1_800_000_000.0
SPEED = 70.0
CONE = fas_course_geometry(3000.0)
RUNWAY = Runway("09", 0.0, 0.0, 90.0, 10_000.0, CONE)    # course 090, the threshold at the target, FAF 10 km


def _west(metres):
    """The longitude ``metres`` west of the threshold."""
    return LON0 - metres / metres_per_deg_lon(LAT0)


def _final(t, start_before_m, start_t=0.0):
    """Positions on the 09 final at ``SPEED``, ``start_before_m`` before the threshold at ``start_t``."""
    before = start_before_m - SPEED * (np.asarray(t, float) - start_t)
    return np.full_like(before, LAT0), _west(before), 120.0 + np.tan(math.radians(3.0)) * before


def _window(recorded, categories=(None,)):
    return Window(
        flight_key="OWN", t0_utc_s=T0, frame=TargetFrame(LAT0, LON0), runways={"09": RUNWAY},
        rules=rules.separation({"09": {"lat": LAT0, "lon": LON0, "course_deg": 90.0}}, SPEED),
        runway="09", category=None, recorded=tuple(recorded), categories=tuple(categories),
        uncategorised_types=(),
    )


def _flown(start_before_m):
    t = np.arange(0.0, start_before_m / SPEED + 1e-9, 0.5)
    lat, lon, alt = _final(t, start_before_m)
    return FlownTrack(t, lat, lon, alt, np.full_like(t, 90.0))


def _ahead(start_before_m):
    t = np.arange(0.0, start_before_m / SPEED + 1e-9, 2.0)
    lat, lon, alt = _final(t, start_before_m)
    return _on_runway("AHEAD", "09", T0 + t, lat, lon, alt)


def _on_runway(key, runway, t, lat, lon, alt, go_around=None):
    """A recorded flight with ``runway`` in force at every sample, never going around unless ``go_around`` (per
    sample) says so."""
    g = np.zeros(len(t), dtype=bool) if go_around is None else np.asarray(go_around, dtype=bool)
    return RecordedFlight(key, runway, None, t, lat, lon, alt, (runway,) * len(t), g)


def test_relative_and_established_on_the_final():
    before, right, off = relative(RUNWAY, 100.0, -1000.0, 75.0)      # 1 km before, 100 m left, 15° off
    assert float(before) == pytest.approx(1000.0) and float(right) == pytest.approx(-100.0)
    assert float(off) == pytest.approx(-15.0)
    assert established(RUNWAY, before, right, off)
    assert not established(RUNWAY, before, right, -25.0)              # 25° off the course
    assert established(RUNWAY, 11_000.0, 0.0, 0.0)                    # outside the FAF on the course (D279)
    assert not established(RUNWAY, 11_000.0, 300.0, 0.0)              # outside the FAF beyond half scale
    assert not established(RUNWAY, 19_000.0, 0.0, 0.0)                # beyond 10 NM
    assert not established(RUNWAY, -0.05, 0.0, 0.0)                    # past the threshold (a replay's end)
    assert not established(Runway("09", 0, 0, 90.0, None, CONE), before, right, off)   # no procedure


def test_an_aircraft_over_its_threshold_is_judged_at_it_and_the_one_behind_answers():
    # own lands (its replay ends 5 cm past the threshold); a recorded aircraft 2.9 NM behind it on the 3° path, ~920 ft
    # above it: the follower's loss at every instant: in trail once both are inside the FAF, at the landing instant too
    end_t = (8000.0 + 0.05) / SPEED
    t = np.append(np.arange(0.0, end_t, 0.5), end_t)
    lat, lon, alt = _final(t, 8000.0)
    behind = 8000.0 + 2.9 * NM_M
    tr = np.arange(0.0, end_t + 2.0, 2.0)
    rlat, rlon, ralt = _final(tr, behind)
    found = check(_window([_on_runway("BEHIND", "09", T0 + tr, rlat, rlon, ralt)]),
                  FlownTrack(t, lat, lon, alt, np.full_like(t, 90.0)), step_s=2.0)
    assert [c.kind for c in found.conflicts if c.t_s == end_t] == [rules.IN_TRAIL]    # (outside the FAF: radar)
    assert not any(c.responsible for c in found.conflicts)


def test_runway_frame_builds_the_cone_of_the_runway_length_and_projects_the_faf(monkeypatch):
    from types import SimpleNamespace

    from traffic import runways

    monkeypatch.setattr(runways, "runway_lengths_m", lambda _airport, cifp_file: {"09": 3353.0, "27": 3353.0})
    faf_lon = _west(9000.0)
    monkeypatch.setattr(runways, "procedure_skeleton", lambda _a, ident, root: SimpleNamespace(
        faf=SimpleNamespace(lat_deg=LAT0 + 1000.0 / METRES_PER_DEG_LAT, lon_deg=faf_lon)))   # 1 km off the course

    def procedure_path(_a, ident, root):
        if ident == "27":
            raise ValueError("no RNAV(GPS) procedure")

    monkeypatch.setattr(runways, "rnav_gps_procedure_path", procedure_path)
    targets = {"09": {"lat": LAT0, "lon": LON0, "course_deg": 90.0}, "27": {"lat": LAT0, "lon": LON0, "course_deg": 270.0}}
    frame = runways.runway_frame(targets, TargetFrame(LAT0, LON0), "KXXX", "root")
    assert frame["09"].cone == fas_course_geometry(3353.0) != fas_course_geometry()
    assert frame["09"].d_faf_m == pytest.approx(9000.0, abs=0.5)        # along the course, not the 9,055 m chord
    assert frame["27"].d_faf_m is None and frame["27"].cone == fas_course_geometry(3353.0)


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
    conflict = Conflict(leader_landed, 0, rules.AT_THRESHOLD, 5.0 * NM_M, 2.0 * NM_M, 0.0, True, True)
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
    either = Conflict(1.0, 0, rules.RADAR_OR_VERTICAL, 5556.0, 1000.0, 200.0, False, True)
    spec = row_spec(either, _window([_ahead(1000.0)]), margin=0.01)
    assert (spec.family, spec.bound, spec.vertical) == (EITHER, pytest.approx(5556.0 * 1.01),
                                                        pytest.approx(VERTICAL_M * 1.01))
    # the initial λ: near the side the loss is closer to keeping, here vertical ((1000/5556)² < (200/305)²)
    assert spec.guess == pytest.approx(1.0 - EITHER_NEAR)
    assert either_guess(5000.0, 5556.0, 10.0) == pytest.approx(EITHER_NEAR)
    in_trail = Conflict(2.0, 0, rules.IN_TRAIL, 5556.0, 1000.0, 200.0, False, True)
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


def test_the_replay_track_is_compass():
    sample = lambda psi: type("S", (), dict(t=0.0, lat=LAT0, lon=LON0, alt=100.0, psi=psi))()   # noqa: E731
    flown = FlownTrack.from_samples([sample(math.pi / 2), sample(0.0), sample(-math.pi / 2)])
    assert flown.track_deg.tolist() == pytest.approx([0.0, 90.0, 180.0])


def test_a_recorded_aircraft_is_judged_on_its_runway_in_force_and_its_go_around_flag():
    """Architecture plan step 4.5c: a recorded aircraft with no runway in force is off the approach clock (no runway,
    NaN measures, not established); one under G is not established though on its final; the commanded aircraft flies
    its runway."""
    from traffic.check import _scene

    window = _window([])
    on_final = (0.0, -3000.0, 280.0, 90.0)                       # 3 km before the 09 threshold on the course
    rows = [(*on_final, "09", None, False), (*on_final, None, None, False), (*on_final, "09", None, True)]
    scene = _scene(window, rows, over=[])
    assert scene.runway == ("09", None, "09")
    assert list(scene.established) == [True, False, False]
    assert np.isfinite(scene.along_m[0]) and np.isnan(scene.along_m[1]) and np.isfinite(scene.along_m[2])


def test_the_check_reads_a_recorded_aircrafts_r_and_g_at_each_instant():
    """The R and G of a recorded aircraft's sample at or before the instant: 2.9 NM behind the commanded aircraft
    with no runway in force it is off the approach clock, so no in-trail loss is found with it."""
    end_t = 8000.0 / SPEED
    t = np.arange(0.0, end_t + 1e-9, 0.5)
    lat, lon, alt = _final(t, 8000.0)
    tr = np.arange(0.0, end_t + 2.0, 2.0)
    rlat, rlon, ralt = _final(tr, 8000.0 + 2.9 * NM_M)
    flown = FlownTrack(t, lat, lon, alt, np.full_like(t, 90.0))
    said = _on_runway("BEHIND", "09", T0 + tr, rlat, rlon, ralt)
    unsaid = RecordedFlight("BEHIND", "09", None, T0 + tr, rlat, rlon, ralt, (None,) * len(tr),
                            np.zeros(len(tr), dtype=bool))
    assert any(c.kind == rules.IN_TRAIL for c in check(_window([said]), flown, step_s=2.0).conflicts)
    assert not any(c.kind == rules.IN_TRAIL for c in check(_window([unsaid]), flown, step_s=2.0).conflicts)
    assert said.sample_at(T0 + 3.0) == 1 and said.sample_at(T0 + 4.0) == 2
    # its runway said halfway: off the approach clock before (radar and vertical only), in trail from that sample on
    half = len(tr) // 2
    later = RecordedFlight("BEHIND", "09", None, T0 + tr, rlat, rlon, ralt, (None,) * half + ("09",) * (len(tr) - half),
                           np.zeros(len(tr), dtype=bool))
    found = check(_window([later]), flown, step_s=2.0).conflicts
    assert {c.kind for c in found if c.t_s < tr[half]} == {rules.RADAR_OR_VERTICAL}
    assert min(c.t_s for c in found if c.kind == rules.IN_TRAIL) == tr[half]
