"""A position-only baseline's rolled track judged as the two-tier model's flights are (`track_judge`, `campaign.baseline_records`): the
states read off the positions, the executor's events on them, the evaluation's landing verdict with the speed read as a
ground speed plus the METAR headwind, its separation from the recorded traffic as stage C judges it, and the tally by
side, airport and stratum."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from aerodynamic_model.common import GRAVITY_MPS2
from judge.wind import WindObservation, WindTable
from executor.frame import ALT, GAMMA, LAT, LON, MASS, PSI, SPEED
from landing_judge import CrossingWind
from traffic_scene.judge_rules import IFR_ARRIVALS, IFR_DEPARTURES_V2
from traffic_scene.separation import ARRIVAL_BEHIND_DEPARTURE, ARRIVAL_BEHIND_DEPARTURE_M, IN_TRAIL
from trajectory_data_process.identity import DEPARTURE
from ts_transformer.campaign.baseline_records import tally
from track_judge import judge_track, separation_loss, track_states
from traffic_windows.recorded import Recorded
from traffic_windows.runways import airport_separation
from traffic_windows.scene import Scene
from ts_transformer.tests.post_support import airport, finals
from ts_transformer.tests.support import TEST_TCH_M, instruction_spec
from ts_transformer.tests.test_autopilot import HAND_MASS_KG, HAND_TYPE, _parallels

ROW_S = 2.0
ROW0 = datetime(2026, 8, 12, tzinfo=timezone.utc)


def test_a_straight_descent_reads_its_physical_speed_track_and_path_angle_and_a_load_factor_of_one():
    """A north-going final: the chart's north metres are not the earth's (the transport factor, about 0.3 % here), so
    the speed is the physical one, not the chart derivative's norm."""
    geometry = _parallels()
    chart = np.array([0.0, 60.0, -3.0])
    rows = np.array([50.0, -8000.0, 900.0]) + np.arange(-8, 12)[:, None] * ROW_S * chart
    states, load = track_states(rows[:8], rows[8:], geometry, HAND_MASS_KG, ROW_S)
    assert states.shape == (12, 7) and load.shape == (12,)
    f_n = np.array([geometry.frame.chart_velocity_factors(lat, alt)[1]
                    for lat, alt in zip(states[:, LAT], states[:, ALT])])
    assert np.allclose(states[:, SPEED], np.hypot(60.0 / f_n, 3.0))
    assert np.all(np.abs(states[:, SPEED] - np.linalg.norm(chart)) > 0.1)
    assert np.allclose(states[:, PSI], math.pi / 2) and np.allclose(states[:, GAMMA], np.arctan2(-3.0, 60.0 / f_n))
    assert np.allclose(load, 1.0) and np.all(states[:, MASS] == HAND_MASS_KG)
    assert np.allclose(states[:, ALT], rows[8:, 2])
    e, n = geometry.frame.horizontal_from_latlon(states[:, LAT], states[:, LON])
    assert np.allclose(e, rows[8:, 0], atol=1e-6) and np.allclose(n, rows[8:, 1], atol=1e-6)


def test_a_level_turn_reads_the_load_factor_of_its_turn_rate():
    speed, radius = 70.0, 3000.0
    angle = np.arange(-8, 20) * ROW_S * speed / radius
    rows = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), np.full(len(angle), 600.0)))
    states, load = track_states(rows[:8], rows[8:], _parallels(), HAND_MASS_KG, ROW_S)
    # central differences inside; the last row's velocity and the last two rows' turn rate are one-sided; the chart's
    # circle is the earth's to the transport factors (< 0.5 %)
    assert np.allclose(states[:-1, SPEED], speed, rtol=5e-3)
    assert np.allclose(load[:-2], math.sqrt(1.0 + (speed ** 2 / radius / GRAVITY_MPS2) ** 2), rtol=1e-3)


def test_a_track_with_a_non_finite_position_or_no_predicted_row_is_refused():
    rows = np.zeros((10, 3)) + np.arange(10)[:, None]
    with pytest.raises(ValueError, match="finite"):
        track_states(rows[:8], rows[8:9], _parallels(), HAND_MASS_KG, ROW_S)
    bad = rows.copy()
    bad[9, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        track_states(bad[:8], bad[8:], _parallels(), HAND_MASS_KG, ROW_S)


def _glide_in(speed_mps: float) -> tuple[np.ndarray, np.ndarray]:
    """A rolled track on 09R's glidepath to the threshold and past it, 5 m south of the centreline, at ``speed_mps``
    along the path: the observed rows before the start and the start with its predicted rows."""
    gamma = math.radians(3.0)
    e = -6000.0 + np.arange(-8, 70) * ROW_S * speed_mps * math.cos(gamma)
    height = 100.0 + TEST_TCH_M + np.maximum(-e, 0.0) * math.tan(gamma)
    rows = np.column_stack((e, np.full(len(e), -5.0), height))
    return rows[:8], rows[8:]


def _speed_inside_the_window() -> float:
    """A speed inside the A320's window at the hand mass: the hand-built flights' (`test_autopilot._hand_states`)."""
    from aircraft.reference_speeds import reference_speed
    from geokit import KT_MS

    published = reference_speed(HAND_TYPE)
    return published.approach_speed_kt * KT_MS * math.sqrt(HAND_MASS_KG / published.malw_kg) + 5.0


def test_a_rolled_track_on_the_glidepath_lands_and_a_headwind_past_the_window_fails_it():
    geometry = _parallels()
    spec = instruction_spec()
    before, flown = _glide_in(_speed_inside_the_window())
    calm = WindTable("XXX", [WindObservation(ROW0, 90.0, 0.0, None)])
    landed = judge_track(before, flown, geometry, 0, HAND_MASS_KG, HAND_TYPE, spec,
                         CrossingWind(calm, ROW0.timestamp()))
    assert landed.outcome == "landed" and landed.crossing["runway_index"] == 0
    assert len(landed.states) == landed.end_row + 1 and len(landed.load_factor) == landed.end_row + 1
    graded = landed.crossing["evaluation"]
    assert graded["wind"]["status"] == "estimated" and graded["airspeed_estimate_mps"] == pytest.approx(
        graded["speed_mps"])
    headwind = graded["speed_bounds_mps"][1] - graded["speed_mps"] + 1.0
    windy = WindTable("XXX", [WindObservation(ROW0, 90.0, headwind, None)])
    failed = judge_track(before, flown, geometry, 0, HAND_MASS_KG, HAND_TYPE, spec,
                         CrossingWind(windy, ROW0.timestamp()))
    assert (failed.outcome, failed.end_row) == ("landing_failed", landed.end_row)
    assert failed.crossing["evaluation"]["violations"] == ["speed"]


def test_the_landed_runway_is_the_runway_in_force():
    """R is the flight's landed runway: the same track judged under 09L crosses 09R's plane lined up, inside its runway
    limit, and ends there as another runway's crossing."""
    before, flown = _glide_in(_speed_inside_the_window())
    calm = WindTable("XXX", [WindObservation(ROW0, 90.0, 0.0, None)])
    judged = judge_track(before, flown, _parallels(), 1, HAND_MASS_KG, HAND_TYPE, instruction_spec(),
                         CrossingWind(calm, ROW0.timestamp()))
    assert judged.outcome == "crossed_other_runway" and judged.crossing["runway_index"] == 0


def test_the_tally_counts_each_side_airport_and_stratum():
    def row(index, airport, stratum, outcome, ade=None):
        return {"index": index, "airport": airport, "stratum": stratum, "outcome": outcome, "ade_m": ade,
                "fde_m": None if ade is None else 2 * ade, "separation": {"kind": "in_trail"} if index == 1 else None}
    rows = [row(0, "KAAA", "vectored", "landed", 100.0), row(1, "KAAA", "straight-in", "landing_failed", 300.0),
            row(2, "KBBB", "vectored", "timeout", 200.0), row(3, "KBBB", "vectored", "dynamics_failure")]
    sides = {0: "inside", 1: "inside", 2: "inside", 3: "outside_fault"}
    out = tally(rows, sides)
    every = out["inside"]["all"]["all"]
    assert every["flights"] == 3 and every["outcomes"] == {"landed": 1, "landing_failed": 1, "timeout": 1}
    assert every["landed_share"] == pytest.approx(1 / 3) and every["recorded"] == 3
    assert every["separation_lost"] == 1 and every["separation_lost_share"] == pytest.approx(1 / 3)
    assert every["ade_m"] == {"median": 200.0, "mean": 200.0} and every["fde_m"]["median"] == 400.0
    assert out["inside"]["KAAA"]["vectored"]["landed_share"] == 1.0
    assert out["outside_fault"]["all"]["all"]["ade_m"] is None and out["outside_fault"]["all"]["all"]["recorded"] == 0


# ── separation from the recorded traffic ────────────────────────────────────

T0_S = 1_780_000_000.0
EVERY = 4                                                      # Δ = 8 s on the 2 s rows


def _recorded(key: str, e0: float, n: float, height: float, *, rows: int = 80, start_s: float = T0_S - 40.0,
              category: str = "F") -> Recorded:
    """A recorded flight on runway 09's final (index 0) at 75 m/s east from ``e0``, R in force from its own start."""
    return Recorded(key=key, airport=airport().code, runway_index=0, category=category, typecode=None, start_s=start_s,
                    step_s=ROW_S, first_step_s=start_s + 16.0, landing_s=start_s + rows * ROW_S,
                    e_m=e0 + 150.0 * np.arange(rows), n_m=np.full(rows, n), height_m=np.full(rows, height),
                    go_around=np.zeros(rows, dtype=bool), runway_said=np.zeros(rows, dtype=np.int16))


def _judged(track: np.ndarray, end_row: int, *, leader_e0: float = -9_000.0, leader_height: float = 500.0,
            leader_category: str = "F", own_category: str | None = "M", landed: bool = False):
    """``track`` judged beside a recorded leader on 09's final (at T0 + 8 s its row 24, e = ``leader_e0`` + 3,600 m);
    the scene's own record of the rolled flight gives its category."""
    geometry = airport()
    leader = _recorded("leader", leader_e0, 0.0, leader_height, category=leader_category)
    own = _recorded("me", -20_000.0, 0.0, 900.0, category=own_category)
    scene = Scene(geometry, "select", [leader, own], EVERY * ROW_S, IFR_ARRIVALS)
    return separation_loss(track, end_row, "me", 0, T0_S, scene, airport_separation(geometry), finals(geometry),
                           EVERY, ROW_S, landed=landed)


def _behind(e0: float, n: float = 0.0, rows: int = 12, height: float = 600.0) -> np.ndarray:
    return np.column_stack((e0 + 150.0 * np.arange(rows), np.full(rows, n), np.full(rows, height)))


def test_a_rolled_flight_close_behind_an_established_leader_answers_in_trail():
    """1.6 km behind on the same final, both established: an in-trail loss at the first Δ step, the rolled aircraft
    (behind) responsible, the recorded aircraft named."""
    lost = _judged(_behind(-7_600.0), end_row=11)
    assert lost["row"] == EVERY and lost["time_s"] == EVERY * ROW_S
    assert lost["kind"] == IN_TRAIL and lost["other"] == "leader"
    assert lost["distance_m"] == pytest.approx(1_600.0) and lost["distance_m"] < lost["required_m"]


def test_a_rolled_flight_far_from_the_traffic_or_ended_before_a_step_loses_nothing():
    assert _judged(_behind(-7_600.0, n=30_000.0), end_row=11) is None    # 30 km north
    assert _judged(_behind(-7_600.0), end_row=EVERY) is None             # not judged at the step its outcome is read


def test_a_landed_flight_answers_at_its_crossing_only_for_the_threshold_rules_on_it():
    """The user 2026-11-23: landed, the flight is judged once more at its crossing row, over its threshold, and answers
    there for J14 (3-10-3 a2), at the first Δ step at or after its crossing (row 11 → row 12, as the window loop): a
    departure off its runway end, lifted off 6 s before, 420 m past the threshold. Not landed, the crossing is not
    judged; under `ifr-arrivals` there is no J14."""
    geometry = airport()
    liftoff = T0_S + 18.0
    dep = Recorded(key="dep", airport=geometry.code, runway_index=-1, category=None, typecode=None,
                   start_s=liftoff + 2.0, step_s=ROW_S, first_step_s=liftoff + 2.0, landing_s=math.nan,
                   e_m=300.0 + 60.0 * np.arange(20), n_m=np.zeros(20), height_m=np.full(20, 20.0),
                   go_around=np.zeros(20, dtype=bool), runway_said=np.full(20, -1, dtype=np.int16), kind=DEPARTURE,
                   departure_runway="09", liftoff_s=liftoff)
    own = _recorded("me", -20_000.0, 0.0, 900.0, category="M")
    track = _behind(-1_640.0, height=20.0)                               # row 11: 10 m past the threshold
    def judged(landed: bool, judge=IFR_DEPARTURES_V2):
        scene = Scene(geometry, "select", [dep, own], EVERY * ROW_S, judge)
        return separation_loss(track, 11, "me", 0, T0_S, scene, airport_separation(geometry), finals(geometry), EVERY,
                               ROW_S, landed=landed)
    lost = judged(True)
    assert lost["row"] == 12 and lost["kind"] == ARRIVAL_BEHIND_DEPARTURE and lost["other"] == "dep"
    assert lost["distance_m"] == pytest.approx(420.0)
    assert lost["required_m"] == pytest.approx(ARRIVAL_BEHIND_DEPARTURE_M)
    assert judged(False) is None and judged(True, IFR_ARRIVALS) is None


def test_the_rolled_flights_wake_category_is_its_own_records():
    """7.5 km behind a CWT B leader, both established: more than the 3 NM radar minimum, less than B → F's 5 NM wake
    minimum. Only the record's own category F loses; unknown (radar alone) or B (B → B, 3 NM) does not."""
    track = _behind(-8_500.0 - 600.0, height=450.0)                      # at row 4: e = −8,500 m
    def judged(category):
        return _judged(track, end_row=11, leader_e0=-4_600.0, leader_height=80.0, leader_category="B",
                       own_category=category)
    lost = judged("F")
    assert lost["kind"] == IN_TRAIL and lost["distance_m"] == pytest.approx(7_500.0)
    assert lost["required_m"] == pytest.approx(5.0 * 1852.0)
    assert judged(None) is None and judged("B") is None
