"""The replay flies the executor's C++ plant (`scenario_replay.ExecutorPlant`); the optimizer solves on the casadi lag
plant (`casadi_lag_dynamics`). On the same commands the two fly the same track.

Both are RK4 at the same step on the same continuous dynamics in two coordinate systems (the executor's transport chart,
the geodetic state), so their tracks differ only by the two truncation errors, which fall as the fourth power of the
step: centimetres at the plant's 0.5 s step, micrometres at a quarter of it. A difference in the physics would not fall
with the step.
"""

from __future__ import annotations

import math

import pytest

from aerodynamic_model.casadi_lag_dynamics import Actuators, LagSimulator, LagState, start_actuators
from aerodynamic_model.common import GeodeticState
from aerodynamic_model.rollout import rollout_piecewise_constant
from aircraft.aero_params import AeroParams
from aircraft.openap_performance import Airframe
from geokit import WGS84_A
from optimization.scenario_replay import ExecutorPlant

SEGMENT_S = 15.0
AIRFRAME = Airframe(aero=AeroParams(S=122.6, Cl_max=2.9, Cd0=0.022, k=0.041, stall_threshold=0.9, k_stall=0.1),
                    max_thrust_n=240_000.0, bypass_ratio=6.0)
#: ψ starts 0.2 rad short of π: the first turn carries it past π, where the plant's own ψ wraps.
START = GeodeticState(latitude=35.87, longitude=-78.78, altitude=1500.0, V=85.0, psi=math.pi - 0.2, gamma=-0.05,
                      m=60_000.0)
# Turns both ways, a climb and a descent, idle-reverse thrust: every actuator moves in every direction.
COMMANDS = [Actuators(0.30, 0.40, 1.10), Actuators(0.10, -0.30, 0.95), Actuators(0.50, 0.00, 1.00),
            Actuators(-0.10, 0.60, 1.20)]


def _track(simulator, dt_s: float) -> list[LagState]:
    samples = rollout_piecewise_constant(
        simulator, LagState(START, start_actuators(COMMANDS[0])), COMMANDS, SEGMENT_S * len(COMMANDS),
        integrator_dt=dt_s)
    return [s.state for s in samples if abs(s.t / SEGMENT_S - round(s.t / SEGMENT_S)) < 1e-9 and s.t > 0]


def _apart_m(a: GeodeticState, b: GeodeticState) -> float:
    north = math.radians(a.latitude - b.latitude) * WGS84_A
    east = math.radians(a.longitude - b.longitude) * WGS84_A * math.cos(math.radians(a.latitude))
    return math.hypot(north, east)


@pytest.mark.parametrize(("dt_s", "metres", "speed", "angle", "actuator"), [
    (0.5, 0.03, 1e-3, 1e-5, 1e-9),         # the plant's own step (`INTEGRATOR_DT_S`)
    (0.125, 1e-4, 3e-6, 1e-8, 1e-9),      # a quarter of it: the truncation errors gone, the physics left
])
def test_the_replay_s_plant_flies_the_optimizer_s_casadi_track(dt_s, metres, speed, angle, actuator):
    ours = _track(ExecutorPlant(AIRFRAME, START), dt_s)
    theirs = _track(LagSimulator(AIRFRAME), dt_s)
    assert len(ours) == len(theirs) == len(COMMANDS)
    assert max(abs(s.state.psi) for s in ours) > math.pi, "the track never carried ψ past π"
    for k, (o, t) in enumerate(zip(ours, theirs)):
        assert _apart_m(o.state, t.state) < metres, k
        assert o.state.altitude == pytest.approx(t.state.altitude, abs=metres)
        assert o.state.V == pytest.approx(t.state.V, abs=speed)
        assert o.state.psi == pytest.approx(t.state.psi, abs=angle)      # continuous, as the casadi plant writes it
        assert o.state.gamma == pytest.approx(t.state.gamma, abs=angle)
        assert o.state.m == t.state.m
        assert [o.actuators.thrust_fraction, o.actuators.bank_rad, o.actuators.load_factor] == pytest.approx(
            [t.actuators.thrust_fraction, t.actuators.bank_rad, t.actuators.load_factor], abs=actuator)


def test_a_longer_step_coarsens_the_samples_not_the_integration():
    """The plant integrates in steps of at most 0.5 s: a 1 s replay lands where the 0.5 s one does."""
    fine, coarse = _track(ExecutorPlant(AIRFRAME, START), 0.5), _track(ExecutorPlant(AIRFRAME, START), 1.0)
    assert len(fine) == len(coarse) == len(COMMANDS)
    for f, c in zip(fine, coarse):
        assert _apart_m(f.state, c.state) < 1e-6 and c.state.V == pytest.approx(f.state.V, abs=1e-9)


def test_the_chart_s_anchor_moves_no_result():
    """The replay anchors the chart at its start; the executor anchors it at the airport. 0.3° away, the same track."""
    away = GeodeticState(START.latitude + 0.3, START.longitude - 0.3, 0.0, START.V, START.psi, START.gamma, START.m)
    here, there = _track(ExecutorPlant(AIRFRAME, START), 0.5), _track(ExecutorPlant(AIRFRAME, away), 0.5)
    assert len(here) == len(there) == len(COMMANDS)
    for h, t in zip(here, there):
        assert _apart_m(h.state, t.state) < 1e-6 and h.state.altitude == pytest.approx(t.state.altitude, abs=1e-6)


def test_a_step_that_leaves_the_real_numbers_raises():
    stopped = LagState(GeodeticState(START.latitude, START.longitude, START.altitude, 0.0, START.psi, START.gamma,
                                     START.m), start_actuators(COMMANDS[0]))
    with pytest.raises(ValueError, match="real numbers"):
        ExecutorPlant(AIRFRAME, START).step(stopped, COMMANDS[0], 0.5)
