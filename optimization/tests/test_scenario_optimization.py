"""Tests for one scenario's solve, its replay and its records: the kernel (``scenario_solve``), the replay
(``scenario_replay``), the record files (``scenario_batch``), the IAF glue.

The full ``optimize_scenario`` path runs the solver, so the unit suite does not run it. The tests of the per-airport
batch (``scenario_optimization``, ``scenario_references``) are archived with it.
"""

import json
import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()

from judge import record_writer  # noqa: E402
import optimization.scenario_solve as ss  # noqa: E402
from optimization.collocation import CollocationSolution  # noqa: E402
import optimization.scenario_batch as batch  # noqa: E402
import optimization.scenario_replay as replay  # noqa: E402
from aerodynamic_model.casadi_lag_dynamics import Actuators  # noqa: E402
from aerodynamic_model.common import GeodeticState  # noqa: E402
from aerodynamic_model.rollout import RolloutSample  # noqa: E402
from aircraft.aero_params import aero_params_for_aircraft  # noqa: E402
from aircraft.aircraft_sets import A320  # noqa: E402
from flight_scenarios import FlightScenario  # noqa: E402


def _scenario(*, target: GeodeticState | None) -> FlightScenario:
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, A320.mass.max_takeoff_kg)
    return FlightScenario(
        initial=initial,
        aircraft=A320,
        aero=aero_params_for_aircraft(A320),
        # A scenario source as build_scenario writes it for a harvested arrival.
        source={"id": "AFR074", "callsign": "AFR074", "icao24": "ad7f04",
                "landing_time_utc": "2026-06-18T21:37:36Z", "arr_airport": "KRDU", "runway": "05L",
                "target_source": "runway_threshold", "window_s": 15.0},
        target=target,
    )


def _fake_optimizer(dense_states_geo, final_time, controls, *, on_init=None,
                    segment_durations_s=None, dense_times_s=None):
    """A minimal CollocationOptimizer stand-in for seam tests — the one shared shape
    (``monkeypatch.setattr(ss, "CollocationOptimizer", _fake_optimizer(...))``), so an
    interface change to the real optimizer is chased in one place."""

    count = len(dense_states_geo)
    times = dense_times_s if dense_times_s is not None else [final_time * (i + 1) / count for i in range(count)]

    def solution(final_time_s):
        return CollocationSolution(
            final_time_s=final_time_s, controls=controls, states=None,
            segment_durations_s=segment_durations_s if segment_durations_s is not None else [],
            dense_states_geo=dense_states_geo, dense_times_s=times, decision_vector=None, timings={})

    class FakeOptimizer:
        def __init__(self, *args, **kwargs):
            if on_init is not None:
                on_init(*args, **kwargs)

        def optimize_free_time(self, initial, tgt, max_duration, **_solve_kwargs):
            return solution(final_time)

        def optimize_trajectory(self, initial, tgt, duration, **_solve_kwargs):
            self.fixed_duration = duration
            return solution(duration)

    return FakeOptimizer


def _rollout_samples(initial: GeodeticState) -> list[RolloutSample]:
    """Three hand-built rollout samples spanning two control segments."""
    c0 = Actuators(thrust_fraction=0.4, bank_rad=0.1, load_factor=1.02)
    c1 = Actuators(thrust_fraction=0.3, bank_rad=-0.1, load_factor=0.98)
    mid = GeodeticState(35.7, -78.6, 1500.0, 120.0, 1.4, -0.05, initial.m)
    end = GeodeticState(35.8, -78.7, 1000.0, 110.0, 1.3, -0.05, initial.m)
    return [
        RolloutSample(0.0, initial, c0, 0),
        RolloutSample(5.0, mid, c0, 0),
        RolloutSample(10.0, end, c1, 1),
    ]


def test_node_states_to_samples_uses_supplied_times():
    node_state = [
        [35.0, -78.0, 2000.0, 130.0, 1.0, -0.05],
        [35.1, -78.1, 1500.0, 120.0, 1.0, -0.05],
        [35.2, -78.2, 1000.0, 110.0, 1.0, -0.05],
    ]
    # NON-uniform on purpose: multiphase solves space their nodes per phase (free
    # durations × per-phase auto substeps), so the serializer takes the optimizer's own
    # node times — an even spread over [0, T] time-warped every constrained plan export.
    samples = replay.node_states_to_samples(node_state, [0.0, 30.0, 100.0], mass=78000.0)
    assert [s.t for s in samples] == pytest.approx([0.0, 30.0, 100.0])
    assert samples[0].lat == 35.0 and samples[0].m == 78000.0
    assert samples[-1].alt == 1000.0
    with pytest.raises(ValueError):   # times must align 1:1 with the nodes
        replay.node_states_to_samples(node_state, [0.0, 30.0], mass=78000.0)


def test_dense_node_times_are_per_phase():
    from optimization.collocation.optimizer import dense_node_times

    # Two phases, 1 control segment each, 2 vs 1 substeps: the node step is
    # (T_p / n_seg) / m_sub PER PHASE — 10s/2 then 30s/1 — never a global even spread.
    assert dense_node_times([10.0, 30.0], [1, 1], [2, 1]) == pytest.approx(
        [5.0, 10.0, 40.0]
    )


def test_scenario_optimization_serialization():
    sample = replay.StateSample(t=0.0, lat=35.0, lon=-78.0, alt=2000.0, V=130.0, psi=1.0, gamma=-0.05, m=78000.0)
    result = replay.ScenarioOptimization(
        source={"id": "AFR074"},
        final_time_s=120.0,
        optimizer_states=[sample],
        simulator_states=[sample, sample],
    )
    d = result.to_dict()
    assert d["final_time_s"] == 120.0
    assert len(d["optimizer_states"]) == 1 and len(d["simulator_states"]) == 2
    assert d["optimizer_states"][0]["lat"] == 35.0


def test_the_shipped_eval_record_drops_only_the_states():
    result = replay.ScenarioOptimization(source={}, final_time_s=1.0, optimizer_states=[], simulator_states=[],
                                         evaluation={"states": [{"t": 0.0}], "final_time_s": 1.0})
    assert result.shipped_evaluation() == {"states": [], "final_time_s": 1.0}
    assert result.evaluation["states"] == [{"t": 0.0}]


def test_scenario_filename():
    # No icao24 / landing time in source -> falls back to the plain id_runway base.
    bare = _scenario(target=None)
    bare.source.pop("icao24")
    bare.source.pop("landing_time_utc")
    assert batch.scenario_filename(bare, 0) == "AFR074_05L_states.json"
    assert batch.scenario_filename(_scenario(target=None), 0) == "AFR074_05L_ad7f04_20260618T213736Z_states.json"


def test_scenario_filename_shares_the_ts_transformer_identity():
    # The stem is single-sourced in trajectory_data_process.identity.flight_key — the same
    # function keys ts_transformer's split and record stems. If this seam breaks, learned
    # and optimized records for one flight stop sharing a filename stem.
    from flight_scenarios import flight_key

    src = {"id": "EJA969", "runway": "05R", "icao24": "ad7f04",
           "landing_time_utc": "2026-06-18T21:37:36Z"}
    assert flight_key(src, 0) == "EJA969_05R_ad7f04_20260618T213736Z"


def test_scenario_filename_disambiguates_by_icao24_and_time():
    # Same callsign + runway + aircraft, different landing -> distinct, collision-free names
    # (the old id_runway name silently overwrote one of these).
    def scn(icao24, landing):
        return FlightScenario(
            initial=GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, A320.mass.max_takeoff_kg),
            aircraft=A320, aero=aero_params_for_aircraft(A320),
            source={"id": "EJA969", "runway": "05R", "icao24": icao24, "landing_time_utc": landing},
            target=None,
        )
    a = batch.scenario_filename(scn("ad7f04", "2026-06-18T21:37:36Z"), 0)
    b = batch.scenario_filename(scn("ad7f04", "2026-06-23T18:45:21Z"), 1)
    assert a == "EJA969_05R_ad7f04_20260618T213736Z_states.json"
    assert a != b


def test_optimize_scenario_requires_target():
    with pytest.raises(ValueError):
        ss.optimize_scenario(_scenario(target=None))


def test_the_stall_margin_floor_stays_below_every_published_lower_edge():
    # Why the floor lost its V_ref cap (2026-09-24): 1.10 x V_s1g is mass-independent relative
    # to the published speed and below its lower edge on every airframe the model builds, so
    # the cap could never bind. If a new airframe breaks this, the cap question is back.
    from aircraft.aircraft_sets import AIRCRAFT_PRESETS
    from aircraft.query_aircraft_parameters import get_aircraft_parameters, openap_direct_typecodes

    for code in sorted(set(openap_direct_typecodes()) | set(AIRCRAFT_PRESETS)):
        aircraft = AIRCRAFT_PRESETS.get(code) or get_aircraft_parameters(code)
        mass = aircraft.landing_mass
        floor = ss._STALL_MARGIN * ss._stall_speed_ms(mass, aircraft)
        assert floor < 0.95 * aircraft.approach.minimum_speed_ms(mass), code


def test_resolve_jobs_auto_and_explicit():
    # auto (0) leaves cores free: half the CPUs, capped at the task count, floored at 1
    assert batch.resolve_jobs(0, 100) == max(1, (os.cpu_count() or 2) // 2)
    assert batch.resolve_jobs(4, 100) == 4          # explicit count honoured
    assert batch.resolve_jobs(8, 3) == 3            # never more workers than scenarios
    assert batch.resolve_jobs(0, 0) == 1            # empty batch -> serial


def test_evaluation_record_aligns_controls_with_states():
    # The eval record maps the rollout samples 1:1: controls[i] is the ZOH control
    # active at states[i].t — no re-derivation of the control schedule.
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, 60000.0)
    target = GeodeticState(35.9, -78.8, 130.0, 70.0, 0.8, -0.05, 60000.0)
    record = record_writer.evaluation_record(
        initial, target, _rollout_samples(initial), {"id": "AFR074"},
        subject="optimized",
    )
    assert len(record["states"]) == len(record["controls"]) == 3
    assert record["final_time_s"] == 10.0
    assert record["states"][0] == {"t": 0.0, "lat": 35.6, "lon": -78.5, "alt": 2000.0,
                                   "V": 130.0, "psi": 1.5, "gamma": -0.05, "m": 60000.0}
    # ZOH: the mid sample still flies segment 0's control; the last flies segment 1's.
    assert record["controls"][1]["thrust_fraction"] == pytest.approx(0.4)
    assert record["controls"][2]["thrust_fraction"] == pytest.approx(0.3)
    assert record["target_state"]["alt"] == 130.0
    assert record["source"] == {"id": "AFR074", "subject": "optimized"}


def test_failed_evaluation_record_keeps_boundary_conditions_with_empty_lists():
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, 60000.0)
    record = record_writer.failed_evaluation_record(
        initial, None, {"id": "BAD"}, "ValueError: infeasible",
        subject="optimized",
    )
    assert record["states"] == [] and record["controls"] == []
    assert record["final_time_s"] is None and record["target_state"] is None
    assert record["initial_state"]["lat"] == 35.6
    assert record["reason"] == "ValueError: infeasible"
    assert record["source"]["subject"] == "optimized"


def test_eval_filename_mirrors_states_filename():
    assert batch.eval_filename("EJA969_05R_ad7f04_20260618T213736Z_states.json") == \
        "EJA969_05R_ad7f04_20260618T213736Z_eval.json"
    assert batch.reference_filename("EJA969_05R_states.json") == "EJA969_05R_reference_eval.json"


def test_require_usable_rollout_rejects_first_step_truncation():
    # An envelope exit at the very first integration step leaves a single-sample
    # rollout (zero horizontal extent) — that must FAIL the scenario (worker catches
    # it into a failed eval record) instead of exporting a degenerate "solved" one.
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, 60000.0)
    control = Actuators(thrust_fraction=0.4, bank_rad=0.0, load_factor=1.0)
    with pytest.raises(ValueError, match="envelope"):
        replay.require_usable_rollout([RolloutSample(0.0, initial, control, 0)])
    usable = [RolloutSample(0.0, initial, control, 0), RolloutSample(1.0, initial, control, 0)]
    assert replay.require_usable_rollout(usable) is usable


def test_rollout_controls_records_the_actuators_reached():
    # A record's ``controls`` are the ACTUATORS flown at each state (what the two-tier records hold), not the
    # commands: they start at the executor's rule (bank 0, load factor 1, thrust at the first command) and lag behind
    # each new command. Each row is the value over the step that ENDS at its state (row 0 the start's own).
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, A320.mass.max_takeoff_kg)
    node_control = [[0.3, 0.2, 1.1], [0.5, -0.2, 0.9]]
    samples = replay.rollout_controls(initial, node_control, final_time=8.0, aircraft=A320, dt=1.0,
                                      min_altitude_m=0.0, hold_to=None)
    assert samples[0].control == Actuators(0.3, 0.0, 1.0)
    assert samples[1].control == samples[0].control
    mid = samples[4].control                                   # t = 4 s, the end of segment 0
    assert mid.thrust_fraction == pytest.approx(0.3)
    assert 0.0 < mid.bank_rad < 0.2 and 1.0 < mid.load_factor < 1.1
    assert samples[-1].segment_index == 1
    assert 0.3 < samples[-1].control.thrust_fraction < 0.5 and samples[-1].control.bank_rad < mid.bank_rad


def test_a_replay_ending_short_of_the_threshold_flies_on_to_its_plane_and_no_further():
    """2026-11-04 (the user): the plan ends ON the threshold and its replay within metres of it; one that ends short
    flies on with its last command held to its first sample past the plane, at most ``HOLD_TO_THRESHOLD_S``."""
    import math

    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, 0.0, A320.mass.max_takeoff_kg)
    commands = [[0.3, 0.0, 1.0]]
    alone = replay.rollout_controls(initial, commands, 8.0, A320, dt=0.5, min_altitude_m=0.0, hold_to=None)
    end = alone[-1].state

    def threshold(ahead_m):                         # a threshold ``ahead_m`` past the replay's end, on its course
        lat = end.latitude + ahead_m * math.sin(end.psi) / 111_000.0
        lon = end.longitude + ahead_m * math.cos(end.psi) / (111_000.0 * math.cos(math.radians(end.latitude)))
        return GeodeticState(lat, lon, end.altitude, end.V, end.psi, 0.0, end.m)

    def along(state, at):
        frame = replay.TargetFrame(at.latitude, at.longitude)
        return replay._along_m(frame, at.psi, state)

    short = threshold(2.0)
    held = replay.rollout_controls(initial, commands, 8.0, A320, dt=0.5, min_altitude_m=0.0, hold_to=short)
    assert held[: len(alone)] == alone                                     # the replay itself unchanged
    assert len(held) == len(alone) + 1                                     # one 0.5 s step (65 m) crosses 2 m
    assert along(held[-2].state, short) < 0.0 <= along(held[-1].state, short)
    assert held[-1].t == pytest.approx(8.5) and held[-1].control == held[-2].control == alone[-1].control
    assert held[-1].segment_index == alone[-1].segment_index
    for past in (threshold(-2.0), threshold(0.5), threshold(10_000.0)):    # past; within 1 m; not crossed in 5 s
        assert replay.rollout_controls(initial, commands, 8.0, A320, dt=0.5, min_altitude_m=0.0,
                                       hold_to=past) == alone


def test_rollout_truncates_below_the_trajectory_floor():
    # The raw plant has NO envelope checks — a diverged replay used to record
    # kilometres below sea level. With min_altitude_m (the solve's guard altitude)
    # the rollout truncates at the guard instead.
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, A320.mass.max_takeoff_kg)
    descending = [[0.0, 0.0, 0.98]]         # idle thrust, n slightly < 1 -> gentle descent
    full = replay.rollout_controls(initial, descending, 60.0, A320, dt=0.5, min_altitude_m=0.0, hold_to=None)
    capped = replay.rollout_controls(initial, descending, 60.0, A320, dt=0.5,
                                 min_altitude_m=1900.0, hold_to=None)
    assert full[-1].t == pytest.approx(60.0, abs=1.0)          # sea-level backstop far away
    assert capped[-1].t < full[-1].t                            # truncated at the floor
    assert all(s.state.altitude >= 1900.0 for s in capped)


def test_rollout_guard_sits_a_margin_below_the_nlp_floor():
    # Min-time plans RIDE the NLP's altitude floor, and a faithful replay oscillates
    # centimetres around it — a guard placed AT the floor truncated those replays on
    # integration noise (97% of an unconstrained batch failed on cm-scale dips). The
    # guard therefore sits ROLLOUT_GUARD_MARGIN_M below the floor: noise passes,
    # genuine divergence (tens of metres+) still truncates.
    from optimization.collocation.components import altitude_floor_m

    target_alt = 144.8
    guard = replay.rollout_guard_altitude_m(target_alt)
    assert guard == pytest.approx(altitude_floor_m(target_alt) - replay.ROLLOUT_GUARD_MARGIN_M)
    assert guard < altitude_floor_m(target_alt)


def test_optimize_scenario_passes_the_guard_altitude_and_the_threshold_to_the_rollout(monkeypatch):
    # White-box seam test: the rollout guard must be rollout_guard_altitude_m(target),
    # NOT the NLP floor itself (the zero-margin regression).
    target = GeodeticState(35.59, -78.49, 500.0, 80.0, 1.5, -0.05, A320.landing_mass)
    scenario = _scenario(target=target)
    captured: dict[str, float] = {}

    def fake_rollout(initial, node_control, final_time, aircraft, **kwargs):
        captured["min_altitude_m"] = kwargs["min_altitude_m"]
        captured["hold_to"] = kwargs["hold_to"]
        return _rollout_samples(initial)

    monkeypatch.setattr(ss, "CollocationOptimizer", _fake_optimizer(
        [[35.6, -78.5, 1000.0, 100.0, 1.5, -0.05],
         [35.59, -78.49, 500.0, 80.0, 1.5, -0.05]],
        10.0, [[40000.0, 0.0, 1.0]],
    ))
    monkeypatch.setattr(ss, "rollout_controls", fake_rollout)
    ss.optimize_scenario(scenario)
    assert captured["min_altitude_m"] == pytest.approx(
        replay.rollout_guard_altitude_m(target.altitude)
    )
    assert captured["hold_to"] == target                       # the replay flies on to the target's plane (K12)


def test_scheme_for_fitting_maps_and_rejects():
    assert ss._scheme_for_fitting("hs") == "hermiteSimpsonNormalizedFullTransport"
    assert ss._scheme_for_fitting("trapezoidal") == "trapezoidalNormalizedFullTransport"
    assert ss._scheme_for_fitting("rk4") == "rk4NormalizedFullTransport"
    with pytest.raises(ValueError, match="unknown fitting"):
        ss._scheme_for_fitting("euler")


def test_optimize_scenario_fitting_selects_the_scheme(monkeypatch):
    # SEAM: the CLI's --fitting must reach CollocationOptimizer(scheme=...) — both
    # fittings compose with the normalized full-transport dynamics.
    target = GeodeticState(35.59, -78.49, 500.0, 80.0, 1.5, -0.05, A320.landing_mass)
    captured: dict[str, str] = {}

    monkeypatch.setattr(ss, "CollocationOptimizer", _fake_optimizer(
        [[35.6, -78.5, 1000.0, 100.0, 1.5, -0.05],
         [35.59, -78.49, 500.0, 80.0, 1.5, -0.05]],
        10.0, [[40000.0, 0.0, 1.0]],
        on_init=lambda *a, **kw: captured.update(scheme=kw.get("scheme")),
    ))
    monkeypatch.setattr(ss, "rollout_controls",
                        lambda initial, *a, **kw: _rollout_samples(initial))

    ss.optimize_scenario(_scenario(target=target), fitting="trapezoidal")
    assert captured["scheme"] == "trapezoidalNormalizedFullTransport"
    ss.optimize_scenario(_scenario(target=target))          # default stays HS
    assert captured["scheme"] == "hermiteSimpsonNormalizedFullTransport"


def test_optimize_scenario_passes_state_substeps(monkeypatch):
    # SEAM: --state-substeps must reach CollocationOptimizer(state_substeps=...);
    # None (the default) keeps the optimizer's auto per-phase density.
    target = GeodeticState(35.59, -78.49, 500.0, 80.0, 1.5, -0.05, A320.landing_mass)
    captured: dict[str, object] = {}

    monkeypatch.setattr(ss, "CollocationOptimizer", _fake_optimizer(
        [[35.6, -78.5, 1000.0, 100.0, 1.5, -0.05],
         [35.59, -78.49, 500.0, 80.0, 1.5, -0.05]],
        10.0, [[40000.0, 0.0, 1.0]],
        on_init=lambda *a, **kw: captured.update(state_substeps=kw.get("state_substeps")),
    ))
    monkeypatch.setattr(ss, "rollout_controls",
                        lambda initial, *a, **kw: _rollout_samples(initial))

    ss.optimize_scenario(_scenario(target=target), state_substeps=8)
    assert captured["state_substeps"] == 8
    ss.optimize_scenario(_scenario(target=target))
    assert captured["state_substeps"] is None               # default: auto density


def test_rollout_controls_rolls_forward():
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, A320.mass.max_takeoff_kg)
    # two constant-control segments over a short 4 s horizon
    node_control = [[0.3, 0.0, 1.0], [0.3, 0.0, 1.0]]
    samples = replay.rollout_controls(initial, node_control, final_time=4.0, aircraft=A320, dt=1.0,
                                      min_altitude_m=0.0, hold_to=None)
    assert len(samples) >= 2
    assert samples[0].t == 0.0
    assert samples[0].state.latitude == initial.latitude  # first sample is the initial state
    assert samples[-1].t == pytest.approx(4.0, abs=1.0)


# ── Constrained min-time-IAF glue (synthetic; the real procedure data is gitignored) ──

def _pc(waypoints, *, branch_id="branch:X", nominal_kt=140.0):
    from optimization.procedure.constraint import Glidepath, ProcedureConstraint
    return ProcedureConstraint(
        procedure_uid="UID", airport_icao="KRDU", runway_ident="RW05L",
        branch_id=branch_id, approach_course_deg=45.0,
        glidepath=Glidepath(3.0, 50.0), nominal_speed_kt=nominal_kt,
        waypoints=tuple(waypoints),
    )


def _wp(ident, lat, lon, *, alt_ft=None, fix_id=None, role="IF"):
    from optimization.procedure.constraint import ProcedureConstraintWaypoint
    return ProcedureConstraintWaypoint(
        fix_id=ident if fix_id is None else fix_id, ident=ident, role=role, leg_type="TF",
        lon_deg=lon, lat_deg=lat, altitude=None, altitude_ref_ft=alt_ft,
        geometry_alt_ft=None, speed_max_kt=None, distance_from_start_m=0.0,
    )


def test_solve_iaf_feeds_the_optimizer_a_segment_list(monkeypatch):
    # SEAM regression: build_constraint_segments returns a plain LIST of SegmentSpec
    # (its old (segments, spans) tuple return is gone). solve_iaf must pass that list
    # through to CollocationOptimizer(segments=...) verbatim — a stale 2-tuple unpack
    # here broke EVERY constrained batch (ValueError for != 2 legs, and for exactly
    # 2 legs a lone SegmentSpec reached the optimizer -> TypeError).
    from optimization.approach_constraints import SegmentSpec

    target = GeodeticState(35.88, -78.78, 130.0, 75.0, 0.8, -0.05, A320.landing_mass)
    # Three waypoints (two legs) ending AT the target -> the frame anchors at the runway.
    pc = _pc([
        _wp("CHWDR", 36.10, -78.70, alt_ft=5000),
        _wp("SCHOO", 36.00, -78.60, alt_ft=3000, role="FAF"),
        _wp("RW05L", 35.88, -78.78),
    ])
    scenario = _scenario(target=target)

    captured = {}

    monkeypatch.setattr(ss, "CollocationOptimizer", _fake_optimizer(
        [[35.9, -78.7, 500.0, 80.0, 0.8, -0.05]],
        100.0, [[1e5, 0.0, 1.0]],
        on_init=lambda *args, **kwargs: captured.update(
            segments=kwargs.get("segments"), scheme=kwargs.get("scheme"),
            state_substeps=kwargs.get("state_substeps"),
            n_seg_per_phase=kwargs.get("n_seg_per_phase")),
        segment_durations_s=[10.0],
    ))
    solve = ss.solve_iaf(pc, scenario, target, A320, 60.0,
                          max_duration=600.0, verbose=False)
    assert solve.final_time == 100.0
    assert isinstance(captured["segments"], list) and len(captured["segments"]) >= 2
    assert all(isinstance(s, SegmentSpec) for s in captured["segments"])
    assert captured["scheme"] == "hermiteSimpsonNormalizedFullTransport"  # default fitting
    # n_seg_per_phase defaults to the optimizer's own default (single-sourced)
    assert captured["n_seg_per_phase"] == ss.DEFAULT_N_SEG_PER_PHASE

    # --fitting / --state-substeps / --n-seg-per-phase all reach the CONSTRAINED path
    ss.solve_iaf(pc, scenario, target, A320, 60.0,
                  max_duration=600.0, verbose=False,
                  fitting="trapezoidal", state_substeps=6, n_seg_per_phase=5)
    assert captured["scheme"] == "trapezoidalNormalizedFullTransport"
    assert captured["state_substeps"] == 6
    assert captured["n_seg_per_phase"] == 5

    # a flight to a controlled time of arrival is a fixed-time solve (M2)
    fixed = ss.solve_iaf(pc, scenario, target, A320, 60.0, max_duration=600.0, verbose=False,
                         fixed_duration_s=321.0)
    assert fixed.final_time == 321.0


def test_procedure_threshold_agreement_accepts_the_cifp_rounding_gap():
    # The manifest's runway_target and the procedure document's last waypoint are two
    # renderings of the SAME CIFP threshold and round differently — measured 0.05-0.22 m
    # over the runways in service. The target must survive unmodified (it is what
    # `evaluation` grades against, to 1 cm), and the gap is merely reported.
    target = GeodeticState(37.3712, -121.9365, 26.58, 70.0, -0.9, -0.052, 60000.0)
    pc = _pc([_wp("ROSTE", 37.30, -121.80), _wp("OMSEE", 37.34, -121.87),
              _wp("RW12L", 37.37120100, -121.93650100)])
    gap_m = ss._require_procedure_threshold_agrees(target, [pc])
    assert 0.0 < gap_m < 1.0


def test_procedure_threshold_agreement_rejects_a_displaced_threshold():
    # The guard the old horizontal snap provided: a target built against DIFFERENT runway
    # data (the NASR config put KSJC 12L 390 m from the CIFP threshold) must fail loudly
    # rather than be silently moved, because moving it desynchronises the solve target
    # from the threshold `evaluation` measures against.
    config_target = GeodeticState(37.375, -121.94, 26.58, 70.0, -0.9, -0.052, 60000.0)
    pc = _pc([_wp("ROSTE", 37.30, -121.80), _wp("OMSEE", 37.34, -121.87),
              _wp("RW12L", 37.3712, -121.9365)])
    with pytest.raises(ValueError, match="different runway data"):
        ss._require_procedure_threshold_agrees(config_target, [pc])


def test_resolve_procedure_path_picks_rnav_gps(tmp_path):
    details = tmp_path / "KRDU" / "procedure-details"
    details.mkdir(parents=True)
    (details / "index.json").write_text(json.dumps({"runways": [{
        "runwayIdent": "RW05L",
        "procedures": [
            {"procedureUid": "KRDU-H05LZ-RW05L", "procedureFamily": "RNAV_RNP"},
            {"procedureUid": "KRDU-R05LY-RW05L", "procedureFamily": "RNAV_GPS"},
        ],
    }]}), encoding="utf-8")
    path = ss._resolve_procedure_path(tmp_path, "KRDU", "05L")
    assert path.name == "KRDU-R05LY-RW05L.json"           # RNAV(GPS), not the RNP
    with pytest.raises(ValueError):
        ss._resolve_procedure_path(tmp_path, "KRDU", "99X")


def test_pipeline_run_config_mirrors_the_optimizer_iteration_cap():
    # optimization/optimization_run_config.py is import-light on purpose (the pipeline runner shells out
    # and must not pull in casadi), so it restates DEFAULT_MAX_ITERATIONS with a "MUST
    # match" comment instead of importing it. This is the check that comment promises.
    from optimization.collocation.components import DEFAULT_MAX_ITERATIONS as optimizer_default
    from optimization.optimization_run_config import DEFAULT_MAX_ITERATIONS as pipeline_mirror

    assert pipeline_mirror == optimizer_default == ss.DEFAULT_MAX_ITERATIONS


def test_optimization_config_records_the_iteration_cap():
    # A batch run at a different cap is a different experiment: a lower cap converts slow
    # successes into failures, so --skip-optimize must not reuse across the change.
    from optimization.optimization_run_config import build_optimization_config

    base = dict(
        constrained_iaf=False, fitting="hs", n_segments=8, n_seg_per_phase=3,
        state_substeps=None, max_duration_s=2000.0, rollout_dt_s=0.5,
    )
    assert build_optimization_config(**base)["max_iterations"] == ss.DEFAULT_MAX_ITERATIONS
    assert build_optimization_config(**base, max_iterations=500) != build_optimization_config(**base)


def test_a_constrained_recipe_stamps_the_final_geometry():
    """O16: a record solved on the old final (9023 ft cone, flat glidepath) has no ``final_geometry`` and never
    resumes; an unconstrained solve has no procedure final, so no stamp."""
    from optimization.optimization_run_config import FINAL_GEOMETRY, build_optimization_config

    base = dict(fitting="hs", n_segments=8, n_seg_per_phase=3, state_substeps=None, max_duration_s=2000.0,
                rollout_dt_s=0.5)
    assert build_optimization_config(constrained_iaf=True, **base)["final_geometry"] == FINAL_GEOMETRY
    assert "final_geometry" not in build_optimization_config(constrained_iaf=False, **base)


def _path(ident, length_m):
    from types import SimpleNamespace
    return SimpleNamespace(waypoints=[SimpleNamespace(ident=ident)], length_m=length_m)


def test_shortest_iaf_solve_times_every_attempt_and_falls_through_any_exception(monkeypatch):
    """The timing experiment (multi-aircraft design §8.5): every solve_iaf call is timed, the failed IAFs first;
    any exception of one IAF falls through to the next (as before the timing); all failing keeps the attempts."""
    from types import SimpleNamespace
    calls = []

    def fake_solve(pc, *_a, **_k):
        calls.append(pc.waypoints[0].ident)
        if pc.waypoints[0].ident == "SHORT":
            raise RuntimeError("casadi error")
        if pc.waypoints[0].ident == "MID":
            raise ValueError("Infeasible_Problem_Detected")
        return SimpleNamespace(final_time=300.0, pc=pc)

    monkeypatch.setattr(ss, "path_length_m", lambda pc: pc.length_m)
    monkeypatch.setattr(ss, "solve_iaf", lambda pc, *a, **k: ss.IafSolve(fake_solve(pc).final_time, pc, *([None] * 6)))
    paths = [_path("LONG", 3.0), _path("SHORT", 1.0), _path("MID", 2.0)]
    best = ss.shortest_iaf_solve(SimpleNamespace(source={"id": "X"}), None, paths, None, 60.0, kind="eta")
    assert calls == ["SHORT", "MID", "LONG"] and best.pc.waypoints[0].ident == "LONG"
    assert [(a.kind, a.iaf, a.ok) for a in best.attempts] == [("eta", "SHORT", False), ("eta", "MID", False),
                                                              ("eta", "LONG", True)]
    assert all(a.wall_s >= 0.0 and a.cpu_s >= 0.0 for a in best.attempts)
    with pytest.raises(ss.IafSearchFailed, match="all 2 IAF") as failed:
        ss.shortest_iaf_solve(SimpleNamespace(source={"id": "X"}), None, paths[1:], None, 60.0, kind="baseline")
    assert [(a.iaf, a.ok) for a in failed.value.attempts] == [("SHORT", False), ("MID", False)]


def test_a_failed_timed_solve_is_freed_at_once():
    """``timing`` holds no exception: a failed solve's objects (its NLP in a real solve) are freed when the
    exception is dropped, without the cycle collector (the box swaps; a reference cycle kept every failed NLP)."""
    import gc
    import weakref

    class Nlp:
        pass

    refs = []

    def failing_solve():
        nlp = Nlp()
        refs.append(weakref.ref(nlp))
        raise ValueError("Maximum_Iterations_Exceeded")

    sink = []
    gc.disable()
    try:
        try:
            with ss.timing("resolve", "IAF", sink):
                failing_solve()
        except ValueError:
            pass
        assert refs[0]() is None and sink[0].ok is False
    finally:
        gc.enable()
