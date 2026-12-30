"""The Fly view's live flight: the plant the Solve view's optimizer flies, stepped as the pilot commands it.

One plant (audit F, the user 2026-11-04: "统一"): the point mass behind three first-order actuators
(`aerodynamic_model.casadi_lag_dynamics.LagSimulator`, the optimizer's and the two-tier executor's), on the type's
``openap`` airframe at its landing mass (`fly_aircraft`). The old three simulations (angle of attack, load factor, casadi
load factor) are no longer flown here.

The pilot sets three commands — the thrust as a fraction of the static maximum, the bank, the load factor — each in the
box the optimizer and the executor fly under (thrust ``[MIN_THRUST_FRACTION, MAX_THRUST_FRACTION]``, bank
``±MAX_BANK_RAD``, load factor ``LOAD_FACTOR_BAND``: a command outside is refused when read, `read_command`). Every
integrator step then flies them under the two limits that move with the flight (`flown_command`):

* the thrust at most the engines' ceiling at the current speed and height
  (`aircraft.openap_performance.max_thrust_share`; the optimizer's constraint);
* the bank command within ``τ_φ · ROLL_RATE`` of the actual bank (the executor's roll-rate law: the actual bank then
  rolls at most ``ROLL_RATE_DEG_S``).

A request is read whole before anything changes (a refused request leaves the flight as it was; audit A4).
"""

from __future__ import annotations

import math
from typing import Any

from aeroviz_backend import paths  # noqa: F401
from aeroviz_backend.casadi_lock import CASADI_LOCK
from aeroviz_backend.fly_aircraft import FlyAircraft, fly_aircraft
from aeroviz_backend.http_errors import Refused
from aerodynamic_model.actuators import (
    BANK_TIME_CONSTANT_S,
    LOAD_FACTOR_BAND,
    MAX_BANK_RAD,
    MAX_THRUST_FRACTION,
    MIN_THRUST_FRACTION,
    ROLL_RATE_DEG_S,
)
from aerodynamic_model.casadi_exprs import aerodynamic_coefficients_expr, isa_density_expr
from aerodynamic_model.casadi_lag_dynamics import Actuators, LagSimulator, LagState, start_actuators
from aerodynamic_model.common import GeodeticState
from aircraft.aero_params import GRAVITY_M_S2
from aircraft.openap_performance import max_thrust_share

#: The largest step the page may ask for, and the integrator's (s).
MAX_DT_S = 2.0
MIN_DT_S = 0.001
#: The bank command's window around the actual bank (rad): the executor's roll-rate law.
BANK_WINDOW_RAD = BANK_TIME_CONSTANT_S * math.radians(ROLL_RATE_DEG_S)


def thrust_ceiling(fly: FlyAircraft, state: GeodeticState) -> float:
    """The largest thrust fraction at ``state``: the box's top, or the engines' ceiling at its speed and height."""
    return min(MAX_THRUST_FRACTION, max_thrust_share(fly.airframe.bypass_ratio, state.V, state.altitude))


def flown_command(fly: FlyAircraft, state: LagState, command: Actuators) -> Actuators:
    """The command the actuators chase this step: ``command`` (inside its boxes, `read_command`) under the thrust
    ceiling and the roll window (module docstring)."""
    actual_bank = state.actuators.bank_rad
    return Actuators(
        thrust_fraction=min(command.thrust_fraction, thrust_ceiling(fly, state.state)),
        bank_rad=clamp(command.bank_rad, actual_bank - BANK_WINDOW_RAD, actual_bank + BANK_WINDOW_RAD),
        load_factor=command.load_factor,
    )


class SimulationBackend:
    """One live flight (the page has one Fly view). ``reset`` starts it, ``step`` flies it on."""

    def __init__(self) -> None:
        self.fly: FlyAircraft | None = None
        self.simulator: LagSimulator | None = None
        self.state: LagState | None = None
        self.command: Actuators | None = None
        self.elapsed = 0.0

    def reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        state_payload = read_required_mapping(payload, "state")
        fly = fly_aircraft(read_string(state_payload, "aircraftType"))
        start = read_geodetic_state(state_payload, fly)
        command = read_command(read_required_mapping(payload, "command"))
        # building the plant's casadi function the first time touches casadi's thread-unsafe globals (casadi_lock)
        with CASADI_LOCK:
            simulator = LagSimulator(fly.airframe)
            # the actuators start as the executor's do (bank 0, load factor 1, the thrust at the first flown command)
            first = flown_command(fly, LagState(start, start_actuators(command)), command)
            self.fly, self.simulator, self.command, self.elapsed = fly, simulator, command, 0.0
            self.state = LagState(start, start_actuators(first))
            return self.snapshot()

    def step(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.state is None:
            raise Refused("no flight: reset it first")
        command = read_command(read_required_mapping(payload, "command"))
        dt = read_number(payload, "dtS", MIN_DT_S, MAX_DT_S)
        integrator_dt = read_number(payload, "integratorDtS", MIN_DT_S, MAX_DT_S)
        with CASADI_LOCK:
            state = self.state
            remaining = dt
            while remaining > 1e-12:
                step = min(integrator_dt, remaining)
                state = self.simulator.step(state, flown_command(self.fly, state, command), step)
                if state.state.altitude < 0.0:
                    raise Refused("simulation stopped: altitude below 0")
                remaining -= step
            self.state, self.command = state, command
            self.elapsed += dt
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        state, actual = self.state.state, self.state.actuators
        cl, cd, lift_load = lift_and_drag(self.fly, state, actual.load_factor)
        return {
            "ok": True,
            "elapsedS": self.elapsed,
            "state": format_geodetic_state(state, self.fly.aircraft.code),
            "command": format_actuators(self.command),
            "actuators": format_actuators(actual),
            "thrustN": actual.thrust_fraction * self.fly.airframe.max_thrust_n,
            "thrustCeilingFraction": thrust_ceiling(self.fly, state),
            "aero": {"liftCoefficient": cl, "dragCoefficient": cd, "actualLoadFactor": lift_load},
        }


def lift_and_drag(fly: FlyAircraft, state: GeodeticState, load_factor: float) -> tuple[float, float, float]:
    """``(C_L, C_D, the load factor the lift holds)`` of the plant's polar and stall at ``state`` under the actual
    ``load_factor`` (the plant's own expressions, `casadi_exprs`, on numbers): below the requested load factor once the
    wing stalls."""
    aero = fly.airframe.aero
    rho = float(isa_density_expr(state.altitude))
    coefficients = aerodynamic_coefficients_expr(
        load_factor, state.V, state.m, rho, [aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall])
    cl, cd = float(coefficients["Cl"]), float(coefficients["Cd"])
    return cl, cd, 0.5 * rho * state.V ** 2 * cl * aero.S / (state.m * GRAVITY_M_S2)


def read_required_mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if isinstance(value, dict):
        return value
    raise Refused(f"{key} must be an object")


def read_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise Refused(f"{key} must be a string")
    return value.strip().upper()


def read_number(payload: dict[str, Any], key: str, low: float = -math.inf, high: float = math.inf) -> float:
    """``payload[key]``, a finite number in ``[low, high]``; anything else is refused by name."""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Refused(f"{key} must be a finite number")
    if not low <= value <= high:
        raise Refused(f"{key} must be in [{low}, {high}], got {value}")
    return float(value)


def read_command(payload: dict[str, Any]) -> Actuators:
    """The pilot's command; the limits are flown (`flown_command`), a value outside the boxes is refused."""
    return Actuators(
        thrust_fraction=read_number(payload, "thrustFraction", MIN_THRUST_FRACTION, MAX_THRUST_FRACTION),
        bank_rad=math.radians(read_number(payload, "bankDeg", -math.degrees(MAX_BANK_RAD), math.degrees(MAX_BANK_RAD))),
        load_factor=read_number(payload, "loadFactor", *LOAD_FACTOR_BAND),
    )


def read_geodetic_state(payload: dict[str, Any], fly: FlyAircraft) -> GeodeticState:
    """A start state (``lat``, ``lon`` degrees, ``altM``, ``speedMps``, ``headingDeg`` ψ math-ENU, ``flightPathDeg``) at
    the type's flown mass."""
    return GeodeticState(
        latitude=read_number(payload, "lat", -90.0, 90.0),
        longitude=read_number(payload, "lon", -180.0, 180.0),
        altitude=read_number(payload, "altM", 0.0),
        V=read_number(payload, "speedMps", 1.0),
        psi=math.radians(read_number(payload, "headingDeg")),
        gamma=math.radians(read_number(payload, "flightPathDeg", -90.0, 90.0)),
        m=fly.mass_kg,
    )


def format_geodetic_state(state: GeodeticState, aircraft_type: str) -> dict[str, Any]:
    return {
        "lon": state.longitude,
        "lat": state.latitude,
        "altM": state.altitude,
        "speedMps": state.V,
        "headingDeg": math.degrees(state.psi) % 360.0,
        "flightPathDeg": math.degrees(state.gamma),
        "massKg": state.m,
        "aircraftType": aircraft_type,
    }


def format_actuators(actuators: Actuators) -> dict[str, float]:
    return {
        "thrustFraction": actuators.thrust_fraction,
        "bankDeg": math.degrees(actuators.bank_rad),
        "loadFactor": actuators.load_factor,
    }


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
