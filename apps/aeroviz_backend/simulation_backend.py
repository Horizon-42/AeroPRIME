"""The Fly view's live flight: the two-tier executor's plant, stepped as the pilot commands it.

One plant (audit F, the user 2026-11-04: "统一"; the user 2026-11-20: Fly flies the executor's C++ plant, casadi is only
the optimizer's flight model): the point mass behind three first-order actuators (`executor.airframe_plant`,
`executor/cpp/src/plant.cpp`), on the type's ``openap`` airframe at its landing mass (`fly_aircraft`), the thrust's lag
one constant (`THRUST_TIME_CONSTANT_S`, rising and falling).

The pilot sets three commands — the thrust as a fraction of the static maximum, the bank, the load factor — each in the
box the optimizer and the executor fly under (thrust ``[MIN_THRUST_FRACTION, MAX_THRUST_FRACTION]``, bank
``±MAX_BANK_RAD``, load factor ``LOAD_FACTOR_BAND``: a command outside is refused when read, `read_command`). Every
integrator step then flies them under the two limits that move with the flight (`flown_command`):

* the thrust at most the engines' ceiling at the current speed and height
  (`aircraft.openap_performance.max_thrust_share`; the optimizer's constraint);
* the bank command within ``τ_φ · ROLL_RATE`` of the actual bank (the executor's roll-rate law: the actual bank then
  rolls at most ``ROLL_RATE_DEG_S``).

**The wind** (the user, 2026-11-20): a reset names the wind the flight is in (`read_wind`): ``none`` (the flight
before the wind existed, unchanged), ``uniform`` (one wind everywhere: the direction it blows FROM and its speed) or
``field`` (the airport's recorded field, `wind_fields`, from a UTC start time on; a point the field does not know stops
the flight by name). The page's state is the AIR velocity (``speedMps``, ``headingDeg``, ``flightPathDeg``: the
airspeed, where the nose points, the path through the air); the plant's row holds the GROUND velocity, the air velocity +
the wind, and the plant takes the wind read at the start of each integrator step, held over it (the executor's cycle).
The air state shown is the row's ground velocity minus the wind where the aircraft now is.

A request is read whole before anything changes (a refused request leaves the flight as it was; audit A4).
"""

from __future__ import annotations

from dataclasses import astuple, dataclass
import math
import threading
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
    LOAD_TIME_CONSTANT_S,
    ROLL_RATE_DEG_S,
    THRUST_TIME_CONSTANT_S,
)
from aerodynamic_model.casadi_exprs import aerodynamic_coefficients_expr, isa_density_expr
from aerodynamic_model.casadi_lag_dynamics import Actuators, start_actuators
from aerodynamic_model.common import GeodeticState
from aerodynamic_model.common import GRAVITY_MPS2
from aircraft.openap_performance import max_thrust_share
from executor.airframe_plant import airframe_plant
from geokit import math_enu_to_compass_deg
from wind.field import NoWindKnown, WindField, course_components, wind_from, wind_vector

from aeroviz_backend.wind_fields import airport_field, read_airport

#: The largest step the page may ask for, and the longest the command and the wind are held (s); the C++ plant
#: integrates in RK4 steps of at most `executor.plant.INTEGRATOR_DT_S` inside it.
MAX_DT_S = 2.0
MIN_DT_S = 0.001
#: The bank command's window around the actual bank (rad): the executor's roll-rate law.
BANK_WINDOW_RAD = BANK_TIME_CONSTANT_S * math.radians(ROLL_RATE_DEG_S)


def thrust_ceiling(fly: FlyAircraft, state: GeodeticState) -> float:
    """The largest thrust fraction at ``state``: the box's top, or the engines' ceiling at its speed and height."""
    return min(MAX_THRUST_FRACTION, max_thrust_share(fly.airframe.bypass_ratio, state.V, state.altitude))


def flown_command(fly: FlyAircraft, air: GeodeticState, actuators: Actuators, command: Actuators) -> Actuators:
    """The command the actuators chase this step: ``command`` (inside its boxes, `read_command`) under the thrust
    ceiling at the air state ``air`` and the roll window around the actual bank (module docstring)."""
    actual_bank = actuators.bank_rad
    return Actuators(
        thrust_fraction=min(command.thrust_fraction, thrust_ceiling(fly, air)),
        bank_rad=clamp(command.bank_rad, actual_bank - BANK_WINDOW_RAD, actual_bank + BANK_WINDOW_RAD),
        load_factor=command.load_factor,
    )


#: The kinds of wind a flight may be in (`read_wind`).
WIND_KINDS = ("none", "uniform", "field")
#: The strongest uniform wind the page may set, m/s (the strongest recorded node at the six airports is 59 m/s).
MAX_UNIFORM_WIND_MPS = 60.0


@dataclass(frozen=True)
class FlyWind:
    """The wind of one flight: ``kind`` (`WIND_KINDS`); ``east_mps``/``north_mps`` everywhere (none: 0, uniform: the
    set wind); a field kind reads ``field`` at ``start_utc_s`` + the flight's elapsed time instead."""

    kind: str
    east_mps: float = 0.0
    north_mps: float = 0.0
    field: WindField | None = None
    start_utc_s: float = 0.0

    def utc_s(self, elapsed_s: float) -> float | None:
        """The UTC time of the flight at ``elapsed_s`` (a field kind only: the other kinds fly in no time of day)."""
        return self.start_utc_s + elapsed_s if self.kind == "field" else None

    def at(self, elapsed_s: float, altitude_m: float) -> tuple[float, float]:
        """``(east, north)`` m/s where the aircraft is; a point the field does not know is refused by name."""
        if self.field is None:
            return self.east_mps, self.north_mps
        try:
            east, north = self.field.at(self.start_utc_s + elapsed_s, altitude_m)
        except NoWindKnown as exc:
            raise Refused(f"simulation stopped: no recorded wind at {altitude_m:.0f} m, {elapsed_s:.1f} s into the "
                          f"flight ({exc})") from exc
        return float(east), float(north)


def read_wind(payload: dict[str, Any]) -> FlyWind:
    """A reset's ``wind``: ``{kind: none}``, ``{kind: uniform, fromDeg, speedMps}`` or ``{kind: field, airport,
    startUtcS}``; every field required."""
    kind = payload.get("kind")
    if kind not in WIND_KINDS:
        raise Refused(f"wind.kind must be one of {', '.join(WIND_KINDS)}, got {kind!r}")
    if kind == "none":
        return FlyWind("none")
    if kind == "uniform":
        east, north = wind_vector(read_number(payload, "fromDeg", 0.0, 360.0),
                                  read_number(payload, "speedMps", 0.0, MAX_UNIFORM_WIND_MPS))
        return FlyWind("uniform", float(east), float(north))
    airport = payload.get("airport")
    field = airport_field(read_airport(airport if isinstance(airport, str) else None))
    return FlyWind("field", field=field, start_utc_s=read_number(payload, "startUtcS"))


def ground_row(air: GeodeticState, east_mps: float, north_mps: float) -> list[float]:
    """The plant's row (lat, lon deg, altitude, speed, psi, gamma, mass) of the air state ``air`` in the wind ``(east,
    north)``: its velocity the ground velocity, the air velocity + the wind."""
    horizontal = air.V * math.cos(air.gamma)
    ve, vn = horizontal * math.cos(air.psi) + east_mps, horizontal * math.sin(air.psi) + north_mps
    vu = air.V * math.sin(air.gamma)
    ground = math.hypot(ve, vn)
    return [air.latitude, air.longitude, air.altitude, math.hypot(ground, vu), math.atan2(vn, ve),
            math.atan2(vu, ground), air.m]


def air_state(row: list[float], east_mps: float, north_mps: float) -> GeodeticState:
    """The air state of the plant's ``row`` in the wind ``(east, north)``: the inverse of `ground_row`."""
    latitude, longitude, altitude, speed, psi, gamma, mass = row
    horizontal = speed * math.cos(gamma)
    ve, vn = horizontal * math.cos(psi) - east_mps, horizontal * math.sin(psi) - north_mps
    vu = speed * math.sin(gamma)
    air = math.hypot(ve, vn)
    return GeodeticState(latitude, longitude, altitude, math.hypot(air, vu), math.atan2(vn, ve), math.atan2(vu, air),
                         mass)


class SimulationBackend:
    """One live flight (the page has one Fly view). ``reset`` starts it, ``step`` flies it on."""

    def __init__(self) -> None:
        self.fly: FlyAircraft | None = None
        self.plant: Any = None                      # the executor's C++ plant, in a chart at the flight's start
        self.row: list[float] | None = None         # the plant's row: the ground velocity (`ground_row`)
        self.air: GeodeticState | None = None       # the row in the air where the aircraft is (`air_state`)
        self.actuators: Actuators | None = None
        self.command: Actuators | None = None
        self.lock = threading.Lock()                # one flight: a reset or a step at a time
        self.wind = FlyWind("none")
        self.wind_now = (0.0, 0.0)
        self.elapsed = 0.0

    def reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        state_payload = read_required_mapping(payload, "state")
        fly = fly_aircraft(read_string(state_payload, "aircraftType"))
        start = read_geodetic_state(state_payload, fly)
        command = read_command(read_required_mapping(payload, "command"))
        wind = read_wind(read_required_mapping(payload, "wind"))
        wind_now = wind.at(0.0, start.altitude)
        plant = airframe_plant(fly.airframe, start.latitude, start.longitude, start.altitude,
                               (THRUST_TIME_CONSTANT_S, BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S),
                               thrust_up_time_constant_s=THRUST_TIME_CONSTANT_S)
        # the actuators start as the executor's do (bank 0, load factor 1, the thrust at the first flown command)
        first = flown_command(fly, start, start_actuators(command), command)
        with self.lock:
            self.fly, self.plant, self.command, self.elapsed = fly, plant, command, 0.0
            self.wind, self.wind_now = wind, wind_now
            self.row, self.air = ground_row(start, *wind_now), start
            self.actuators = start_actuators(first)
            return self.snapshot()

    def step(self, payload: dict[str, Any]) -> dict[str, Any]:
        command = read_command(read_required_mapping(payload, "command"))
        dt = read_number(payload, "dtS", MIN_DT_S, MAX_DT_S)
        integrator_dt = read_number(payload, "integratorDtS", MIN_DT_S, MAX_DT_S)
        with self.lock:
            if self.row is None:
                raise Refused("no flight: reset it first")
            row, actuators, air, wind_now = self.row, self.actuators, self.air, self.wind_now
            remaining = dt
            while remaining > 1e-12:
                step = min(integrator_dt, remaining)
                # the wind where the step starts, held over it (the executor's plant holds it over a cycle)
                flown = flown_command(self.fly, air, actuators, command)
                row, reached = self.plant.step(state=row, actuators=astuple(actuators), command=astuple(flown),
                                               duration_s=step, wind=list(wind_now))
                row, actuators = list(row), Actuators(*reached)
                if not all(math.isfinite(v) for v in row):
                    raise Refused("simulation stopped: the dynamics left the real numbers")
                if row[2] < 0.0:
                    raise Refused("simulation stopped: altitude below 0")
                remaining -= step
                wind_now = self.wind.at(self.elapsed + dt - remaining, row[2])
                air = air_state(row, *wind_now)
            self.row, self.actuators, self.air, self.command, self.wind_now = row, actuators, air, command, wind_now
            self.elapsed += dt
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        state, actual = self.air, self.actuators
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
            "utcS": self.wind.utc_s(self.elapsed),
            "wind": format_wind(state, *self.wind_now, kind=self.wind.kind),
        }


def format_wind(state: GeodeticState, east_mps: float, north_mps: float, *, kind: str) -> dict[str, Any]:
    """The wind where the aircraft is, and its ground velocity: the wind as east/north and as direction FROM and speed;
    the headwind and crosswind on the HEADING (`wind.field.course_components`: the crosswind positive from the left);
    the ground speed and compass track of the horizontal air velocity + the wind."""
    from_deg, speed = wind_from(east_mps, north_mps)
    heading_deg = float(math_enu_to_compass_deg(state.psi))
    headwind, crosswind = course_components(east_mps, north_mps, heading_deg)
    horizontal = state.V * math.cos(state.gamma)
    ground_e = horizontal * math.cos(state.psi) + east_mps
    ground_n = horizontal * math.sin(state.psi) + north_mps
    return {
        "kind": kind,
        "eastMps": east_mps,
        "northMps": north_mps,
        "fromDeg": float(from_deg),
        "speedMps": float(speed),
        "headwindMps": float(headwind),
        "crosswindMps": float(crosswind),
        "groundSpeedMps": math.hypot(ground_e, ground_n),
        "trackDeg": float(math_enu_to_compass_deg(math.atan2(ground_n, ground_e))),
    }


def lift_and_drag(fly: FlyAircraft, state: GeodeticState, load_factor: float) -> tuple[float, float, float]:
    """``(C_L, C_D, the load factor the lift holds)`` of the plant's polar and stall at ``state`` under the actual
    ``load_factor`` (the polar's expressions, `casadi_exprs`, on numbers; the C++ plant's polar mirrors them): below
    the requested load factor once the wing stalls. Display only; casadi's globals are not thread-safe (casadi_lock)."""
    aero = fly.airframe.aero
    with CASADI_LOCK:
        rho = float(isa_density_expr(state.altitude))
        coefficients = aerodynamic_coefficients_expr(
            load_factor, state.V, state.m, rho, aero.row())
        cl, cd = float(coefficients["Cl"]), float(coefficients["Cd"])
    return cl, cd, 0.5 * rho * state.V ** 2 * cl * aero.S / (state.m * GRAVITY_MPS2)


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
