"""The point-mass plant with three first-order actuators, in casadi: the dynamics the optimizer solves on (its replay
flies the executor's C++ plant itself, `optimization/scenario_replay.ExecutorPlant`; the two agree on fixed commands).

This is the plant the two-tier executor flies (``simulation/executor/plant.py``, its C++ ``Plant``), written on the
geodetic state:

* the point mass is ``make_geodetic_dynamics_model(transport="full")`` — the exact WGS-84 transport, the same forces,
  stall and ISA density as the plant's chart RHS;
* three actuators chase their commands, ``ȧ = (u − a) / τ`` (``actuators``: thrust as a fraction of the static installed
  maximum, bank, load factor), and the point mass flies the ACTUAL values: thrust ``a_x · T_max``, bank ``φ``, load
  factor ``n``;
* the mass is constant (its rate is 0, as in the plant).

State ``x = (lat, lon, h, V, ψ, γ, a_x, φ, n, m)`` (lat, lon in radians, ψ math-ENU); command ``u = (u_x, u_φ, u_n)``;
parameters ``p = (S, C_L,max, C_D0, k, stall_threshold, k_stall, T_max)`` — an airframe's aero row and its static
maximum thrust (``aircraft.openap_performance.Airframe``). The mass is last so the optimizer, which freezes it, appends it
to a 9-value decision state.

``optimization/tests/test_replay_plant.py`` flies this model and the executor's C++ plant on the same commands and
requires the same track: the agreement of the two plants is a contract, not a refactor check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import casadi as ca
import numpy as np

from aerodynamic_model.actuators import BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S, THRUST_TIME_CONSTANT_S
from aerodynamic_model.casadi_simulator import make_geodetic_dynamics_model, rk4_step_expr
from aerodynamic_model.common import GeodeticState

#: The state's width with the mass, and the index of each actuator and of the mass.
LAG_STATE_DIM = 10
THRUST, BANK, LOAD, MASS = 6, 7, 8, 9
#: The command's width, and the parameter vector's (the aero row, then T_max).
COMMAND_DIM = 3
PARAMETER_DIM = 7
TIME_CONSTANTS_S = (THRUST_TIME_CONSTANT_S, BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S)

#: The actuators where a flight starts (executor design §4.2, the executor's own rule, MIRRORED: the executor is C++):
#: bank 0 and load factor 1; the thrust starts at the first command (`start_actuators`).
START_BANK_RAD = 0.0
START_LOAD_FACTOR = 1.0


@dataclass(frozen=True)
class Actuators:
    """Three actuator values, or three commands, in the same units: thrust as a fraction of the static installed
    maximum, bank in radians, load factor. The field names are a record's ``controls`` columns."""

    thrust_fraction: float
    bank_rad: float
    load_factor: float


def start_actuators(first_command: Actuators) -> Actuators:
    """The actuators at a flight's start (`START_BANK_RAD`, `START_LOAD_FACTOR`; the thrust at the first command)."""
    return Actuators(first_command.thrust_fraction, START_BANK_RAD, START_LOAD_FACTOR)


@lru_cache(maxsize=None)
def lag_rhs():
    """The continuous RHS, a casadi Function ``(x[10], u[3], p[7]) -> xdot[10]`` (module docstring). Built once;
    casadi symbol construction is not thread-safe, so a first call runs under the caller's lock."""
    return lag_rhs_of(make_geodetic_dynamics_model(transport="full")["rhs_func"])


def lag_rhs_of(point_mass: ca.Function) -> ca.Function:
    """The three actuators of `lag_rhs` around another point mass ``(x[7], u[3], aero[6]) -> xdot[7]`` whose state
    ends in the mass — the flat ENU model or a geodetic RHS of another transport (the dynamics comparison flies them
    all on the same actuators). ``lag_rhs`` is this around the geodetic RHS with the full transport."""
    x = ca.SX.sym("x", LAG_STATE_DIM)
    u = ca.SX.sym("u", COMMAND_DIM)
    p = ca.SX.sym("p", PARAMETER_DIM)
    actual = x[THRUST:MASS]
    flown = ca.vertcat(actual[0] * p[6], actual[1], actual[2])          # thrust in newtons, bank, load factor
    rate = point_mass(ca.vertcat(x[:6], x[MASS]), flown, p[:6])         # the point mass's 7 rates, the mass's last
    lag = ca.vertcat(*[(u[i] - actual[i]) / TIME_CONSTANTS_S[i] for i in range(COMMAND_DIM)])
    xdot = ca.vertcat(rate[:6], lag, rate[6])
    return ca.Function("lag_rhs", [x, u, p], [xdot], ["x", "u", "p"], ["xdot"])


@lru_cache(maxsize=None)
def lag_step():
    """One classical RK4 step of `lag_rhs`, a casadi Function ``(x[10], u[3], p[7], dt) -> x[10]``."""
    rhs = lag_rhs()
    x = ca.SX.sym("x", LAG_STATE_DIM)
    u = ca.SX.sym("u", COMMAND_DIM)
    p = ca.SX.sym("p", PARAMETER_DIM)
    dt = ca.SX.sym("dt")
    return ca.Function("lag_step", [x, u, p, dt], [rk4_step_expr(rhs, x, u, p, dt)], ["x", "u", "p", "dt"], ["x_next"])


def parameters(airframe) -> list[float]:
    """The parameter vector ``p`` of an airframe (``aircraft.openap_performance.Airframe``)."""
    a = airframe.aero
    return [a.S, a.Cl_max, a.Cd0, a.k, a.stall_threshold, a.k_stall, airframe.max_thrust_n]


class LagState(NamedTuple):
    """A replay's state: the geodetic state (lat, lon in degrees) and what the actuators have reached."""

    state: GeodeticState
    actuators: Actuators


class LagSimulator:
    """Steps `LagState` under a constant command (``step(state, command, dt)``, the shared rollout's interface,
    ``aerodynamic_model.rollout``). A step that leaves the real numbers (a zero speed, a vertical path) raises
    ``ValueError``: the rollout's envelope exit."""

    def __init__(self, airframe) -> None:
        self._step = lag_step()
        self._p = ca.DM(parameters(airframe))

    def step(self, state: LagState, command: Actuators, dt: float) -> LagState:
        g, a = state.state, state.actuators
        x = ca.DM([math.radians(g.latitude), math.radians(g.longitude), g.altitude, g.V, g.psi, g.gamma,
                   a.thrust_fraction, a.bank_rad, a.load_factor, g.m])
        u = ca.DM([command.thrust_fraction, command.bank_rad, command.load_factor])
        y = np.asarray(self._step(x, u, self._p, dt), dtype=float).reshape(-1)
        if not np.all(np.isfinite(y)):
            raise ValueError("the dynamics left the real numbers")
        return LagState(GeodeticState(math.degrees(y[0]), math.degrees(y[1]), *(float(v) for v in y[2:6]), float(y[MASS])),
                        Actuators(*(float(v) for v in y[THRUST:MASS])))
