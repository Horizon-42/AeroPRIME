"""The aircraft the Fly view offers, and the numbers of each it flies (audit F, the user 2026-11-04).

Fly flies the plant the Solve view's optimizer flies (`simulation_backend`, `aerodynamic_model.casadi_lag_dynamics`): the
type's ``openap`` airframe (`aircraft.openap_performance.openap_airframe`, the optimizer's only one) at its landing mass
(``Aircraft.landing_mass``, the published MALW: the scenarios' mass), through ``flight_scenarios.scenario.aircraft_for_code``
as every scenario resolves its type.

The ten types (the user: "10个比较热门的大中小飞机"; the choice is Claude's): the most frequent type of each family in the
live K-airport arrivals rosters (2026-11-04), by size — large (MTOW ≥ 136 t): B763 413, A333 220, A306 214 arrivals;
medium: B38M 10,049, B737 8,902, A319 3,036, BCS3 2,555; small (regional and business jets): E75L 5,568, CRJ9 2,547,
E55P 1,118. No propeller type: the performance index flies none of them (C172 and the turboprops are excluded).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

from aeroviz_backend import paths  # noqa: F401
from aeroviz_backend.http_errors import Refused
from aerodynamic_model.actuators import (
    BANK_TIME_CONSTANT_S,
    LOAD_FACTOR_BAND,
    LOAD_TIME_CONSTANT_S,
    MAX_BANK_RAD,
    MAX_THRUST_FRACTION,
    MIN_THRUST_FRACTION,
    ROLL_RATE_DEG_S,
    THRUST_TIME_CONSTANT_S,
)
from aircraft.aircraft_sets import Aircraft
from aircraft.openap_performance import Airframe, openap_airframe
from flight_scenarios.scenario import aircraft_for_code
from geokit import ms_to_kt

#: The offered types, in the order the page lists them, each with its size class.
FLY_AIRCRAFT: tuple[tuple[str, str], ...] = (
    ("B763", "large"), ("A333", "large"), ("A306", "large"),
    ("B38M", "medium"), ("B737", "medium"), ("A319", "medium"), ("BCS3", "medium"),
    ("E75L", "small"), ("CRJ9", "small"), ("E55P", "small"),
)
#: The type a new Fly session starts with: the most frequent arrival type.
DEFAULT_FLY_AIRCRAFT = "B38M"


@dataclass(frozen=True)
class FlyAircraft:
    """One offered type: its record, its ``openap`` airframe, its size class and the mass it is flown at."""

    aircraft: Aircraft
    airframe: Airframe
    size_class: str

    @property
    def mass_kg(self) -> float:
        return self.aircraft.landing_mass


@lru_cache(maxsize=None)
def fly_aircraft(code: str) -> FlyAircraft:
    """The offered type ``code``; any other code is refused by name."""
    size_class = dict(FLY_AIRCRAFT).get(code)
    if size_class is None:
        raise Refused(f"aircraftType {code!r} is not offered; one of {', '.join(c for c, _ in FLY_AIRCRAFT)}")
    aircraft = aircraft_for_code(code)
    return FlyAircraft(aircraft=aircraft, airframe=openap_airframe(aircraft), size_class=size_class)


def aircraft_catalog() -> dict[str, Any]:
    """``GET /simulation/aircraft``: the offered types with every number Fly flies them by, and the actuators' limits
    (one set for every type, `aerodynamic_model.actuators`)."""
    return {
        "ok": True,
        "aircraft": [_entry(fly_aircraft(code)) for code, _ in FLY_AIRCRAFT],
        "defaultAircraft": DEFAULT_FLY_AIRCRAFT,
        "limits": {
            "thrustFraction": [MIN_THRUST_FRACTION, MAX_THRUST_FRACTION],
            "maxBankDeg": math.degrees(MAX_BANK_RAD),
            "loadFactor": list(LOAD_FACTOR_BAND),
            "rollRateDegS": ROLL_RATE_DEG_S,
            "timeConstantsS": {"thrust": THRUST_TIME_CONSTANT_S, "bank": BANK_TIME_CONSTANT_S,
                               "loadFactor": LOAD_TIME_CONSTANT_S},
        },
    }


def _entry(fly: FlyAircraft) -> dict[str, Any]:
    a, aero = fly.aircraft, fly.airframe.aero
    approach = a.approach
    return {
        "code": a.code,
        "name": a.name,
        "sizeClass": fly.size_class,
        "massKg": fly.mass_kg,
        "maxTakeoffMassKg": float(a.mass.max_takeoff_kg),
        "wingAreaM2": aero.S,
        "clMax": aero.Cl_max,
        "cd0": aero.Cd0,
        "k": aero.k,
        "stallThreshold": aero.stall_threshold,
        "kStall": aero.k_stall,
        "maxThrustN": fly.airframe.max_thrust_n,
        "bypassRatio": fly.airframe.bypass_ratio,
        # the published approach speed at the flown mass (an RNAV start is set 25 kt above it)
        "terminalSpeedKt": ms_to_kt(approach.reference_speed_ms(fly.mass_kg)),
        # the final approach segment a map placement is guided along
        "finalApproachMinNm": approach.final_segment_min_nm,
        "finalApproachMaxNm": approach.final_segment_max_nm,
        "finalApproachLateralHalfWidthNm": approach.protection_half_width_nm,
        "finalApproachGlideAngleDeg": approach.glide_angle_deg,
        "thresholdCrossingHeightM": approach.threshold_crossing_height_m,
    }
