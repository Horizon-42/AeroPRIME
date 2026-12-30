"""OpenAP's drag, thrust and configuration models per airframe, for the airframe MEASUREMENT (open item "drag
coefficients", user 2026-10-31: "三块一起写成可选项，先测量；两种阻力模式都测量").

The executor's default airframe flies every type on one drag polar (``AeroParams``: C_D0 0.02, k 0.04), a thrust range
fixed as fractions of the static maximum thrust (−0.2 … 1.0, ``aerodynamic_model.actuators``) and a maximum lift coefficient by
mass class (``aero_params_for_aircraft``). This module gives each airframe what OpenAP 2.4 has instead, so that the
executor can fly a sample on it and the change can be measured before anything is decided:

1. the clean drag polar (C_D0, k) of the type's OpenAP drag-polar file, or of the file OpenAP names as its synonym;
2. the non-clean increments of ``openap.Drag.nonclean``: flaps on C_D0 (McCormick 1994), the landing gear on C_D0
   (Mair & Birdsall 1996, from MTOW and S) and flaps on k (Obert 2009);
3. the maximum thrust's fall with speed and altitude (``openap.Thrust.takeoff``, Bartel & Young 2008) and the idle
   thrust (``openap.Thrust.descent_idle``: 0.07 of the maximum available);
4. a maximum lift coefficient from the type's published approach speed (the FAA Aircraft Characteristics Database,
   ``simulation/aircraft/reference_speeds.json``): V_ref = 1.23 V_SR at the maximum landing weight (14 CFR 25.125(b)(2)(ii)) —
   the way the A320 family's 3.0 was calibrated (``aero_params``).

Every formula mirrors OpenAP operation for operation and is checked against the package in the tests. The numbers
are read from the installed ``openap`` package's data files when an airframe is first asked for.

WHERE THE POLAR COMES FROM. An OpenAP-direct type or a preset with an OpenAP drag polar takes its own file, or the
file OpenAP names as its synonym (`openap.Drag(..., use_synonym=True)`), with its own OpenAP aircraft file (span,
engine mount, engine). An OWN type of the performance index (``simulation/aircraft/performance_index.json``, decision "own") and
a preset without a polar take the median of each coefficient over the OpenAP types with their own drag-polar file in
their mass class (`mass_class`), and the more common engine mount there (user, 2026-10-31: "own 用同重量级中位数") —
also where OpenAP names a synonym polar for the own type (B735, C56X): the user's rule is by the type's decision. A
substitute type is flown on its substitute's airframe already (``performance_index``), so it gets the substitute's
polar. Every airframe's gear increment and C_L,max read the project's own MTOW, wing area and published approach
speed (``Aircraft``), not OpenAP's file.
"""

from __future__ import annotations

import functools
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple

from geokit import kt_to_ms

from aerodynamic_model.common import GRAVITY_MPS2
from aerodynamic_model.isa import ISA_RHO0_KG_M3
from aircraft.aero_params import AeroParams, aero_params_for_aircraft
from aircraft.aircraft_sets import Aircraft
from aircraft.performance_index import index_entry

#: 14 CFR 25.125(b)(2)(ii): the landing reference speed V_REF is not less than 1.23 V_SR, the 1-g stall speed in the
#: landing configuration. The published approach speed read as V_REF at the maximum landing weight gives C_L,max.
VREF_OVER_VSR = 1.23

# OpenAP 2.4 `openap.extra.aero`: the constants its thrust model reads (mirrored, not imported: `openap` is read only
# where an airframe is built).
_OPENAP_G0 = 9.80665
_OPENAP_R = 287.05287
_OPENAP_P0 = 101325.0
_OPENAP_RHO0 = 1.225
_OPENAP_T0 = 288.15
_OPENAP_BETA = -0.0065
_OPENAP_A0 = math.sqrt(1.40 * _OPENAP_R * _OPENAP_T0)
#: `openap.Thrust.descent_idle`: the idle thrust is 0.07 of the maximum available thrust.
IDLE_SHARE = 0.07

#: The configuration rule of the landing mode (user, 2026-10-31, "按1": by speed, for the whole fleet — flap angles
#: and V_FE per type are not collected): the equivalent airspeed against the type's published approach speed at its
#: mass. Flaps go linearly from 0° at `FLAPS_START_ABOVE_MPS` above it to `LANDING_FLAP_DEG` at `FLAPS_FULL_ABOVE_MPS`
#: above it; the gear is down below `GEAR_DOWN_ABOVE_MPS` above it. The rule was put to the user in knots (60, 5, 20).
LANDING_FLAP_DEG = 30.0
FLAPS_START_ABOVE_MPS = kt_to_ms(60.0)
FLAPS_FULL_ABOVE_MPS = kt_to_ms(5.0)
GEAR_DOWN_ABOVE_MPS = kt_to_ms(20.0)

Source = Literal["openap", "openap-synonym", "class-median"]


@dataclass(frozen=True)
class Performance:
    """One airframe's OpenAP coefficients (module docstring). Coefficients are dimensionless; ``source`` says where
    the polar came from (``polar_of`` names the OpenAP file, or the mass class for a median)."""

    code: str
    source: Source
    polar_of: str
    cd0: float
    k: float
    flap_lambda: float          # λ_f
    flap_chord_ratio: float     # c_f / c
    flap_area_ratio: float      # S_f / S
    aspect_ratio: float         # b² / S
    rear_engines: bool
    gear_cd0: float             # ΔC_D0 of the landing gear (Mair & Birdsall, from MTOW and S)
    bypass_ratio: float
    cl_max: float               # landing configuration, from the published approach speed


def mass_class(max_takeoff_kg: float) -> str:
    """The mass classes of ``aero_params_for_aircraft``: below 30 t, 30–100 t, above 100 t (a mirror of its
    thresholds: that function branches on them inline)."""
    if max_takeoff_kg > 100_000.0:
        return "above 100 t"
    if max_takeoff_kg >= 30_000.0:
        return "30-100 t"
    return "below 30 t"


def gear_cd0(max_takeoff_kg: float, wing_area_m2: float) -> float:
    """`openap.Drag.nonclean`'s landing gear increment (Mair & Birdsall 1996, eq. 6.1; K_uc at full flaps)."""
    return max_takeoff_kg * _OPENAP_G0 / wing_area_m2 * 3.16e-5 * max_takeoff_kg ** (-0.215)


def landing_cl_max(aircraft: Aircraft) -> float:
    """C_L,max in the landing configuration: the lower published approach speed at the maximum landing weight read as
    V_REF = 1.23 V_SR (`VREF_OVER_VSR`), through the stall model's own formula (``aero_params.stall_speed_ms``)."""
    speeds = aircraft.approach.speeds
    stall_mps = kt_to_ms(speeds.approach_speed_min_kt) / VREF_OVER_VSR
    return 2.0 * speeds.malw_kg * GRAVITY_MPS2 / (ISA_RHO0_KG_M3 * aircraft.geometry.wing_area_m2 * stall_mps ** 2)


def _openap_dir() -> Path:
    import openap
    return Path(openap.__file__).parent


@functools.cache
def _synonyms() -> dict[str, str]:
    import csv
    with (_openap_dir() / "data" / "dragpolar" / "_synonym.csv").open() as handle:
        return {row["orig"].upper(): row["new"].upper() for row in csv.DictReader(handle)}


def _polar_file(code: str) -> Path:
    return _openap_dir() / "data" / "dragpolar" / f"{code.lower()}.yml"


@functools.cache
def _polar(code: str) -> dict:
    import yaml
    return yaml.safe_load(_polar_file(code).read_text())


@functools.cache
def _openap_aircraft(code: str) -> dict:
    from openap import prop
    return prop.aircraft(code)


@functools.cache
def _bypass_ratio(code: str) -> float:
    from openap import prop
    return float(prop.engine(_openap_aircraft(code)["engine"]["default"])["bpr"])


def _polar_code(code: str) -> tuple[str, Source] | None:
    if _polar_file(code).exists():
        return code, "openap"
    synonym = _synonyms().get(code)
    return (synonym, "openap-synonym") if synonym is not None else None


@dataclass(frozen=True)
class _Coefficients:
    cd0: float
    k: float
    flap_lambda: float
    flap_chord_ratio: float
    flap_area_ratio: float
    aspect_ratio: float
    rear_engines: bool
    bypass_ratio: float


def _coefficients(polar_code: str, airframe_code: str) -> _Coefficients:
    """A polar file's coefficients with the airframe's own OpenAP aircraft file (span, area, mount, engine), as
    `openap.Drag` and `openap.Thrust` read them."""
    polar, aircraft = _polar(polar_code), _openap_aircraft(airframe_code)
    return _Coefficients(cd0=float(polar["clean"]["cd0"]), k=float(polar["clean"]["k"]),
                         flap_lambda=float(polar["flaps"]["lambda_f"]), flap_chord_ratio=float(polar["flaps"]["cf/c"]),
                         flap_area_ratio=float(polar["flaps"]["Sf/S"]),
                         aspect_ratio=aircraft["wing"]["span"] ** 2 / aircraft["wing"]["area"],
                         rear_engines=aircraft["engine"]["mount"] == "rear", bypass_ratio=_bypass_ratio(airframe_code))


@functools.cache
def class_medians() -> dict[str, _Coefficients]:
    """Each mass class's median coefficients over the OpenAP types with their own drag-polar file (module docstring);
    the engine mount is the class's more common one (wing on a tie)."""
    members: dict[str, list[_Coefficients]] = {}
    for path in sorted((_openap_dir() / "data" / "dragpolar").glob("*.yml")):
        code = path.stem.upper()
        members.setdefault(mass_class(float(_openap_aircraft(code)["mtow"])), []).append(_coefficients(code, code))
    out = {}
    for name, rows in members.items():
        median = {field: statistics.median(getattr(r, field) for r in rows)
                  for field in ("cd0", "k", "flap_lambda", "flap_chord_ratio", "flap_area_ratio", "aspect_ratio",
                                "bypass_ratio")}
        rear = sum(r.rear_engines for r in rows)
        out[name] = _Coefficients(**median, rear_engines=rear > len(rows) - rear)
    return out


def class_members() -> dict[str, list[str]]:
    """The OpenAP types each class median is taken over (for the measurement's record)."""
    out: dict[str, list[str]] = {}
    for path in sorted((_openap_dir() / "data" / "dragpolar").glob("*.yml")):
        code = path.stem.upper()
        out.setdefault(mass_class(float(_openap_aircraft(code)["mtow"])), []).append(code)
    return out


@functools.cache
def _performance(code: str, max_takeoff_kg: float, wing_area_m2: float, cl_max: float, own: bool) -> Performance:
    found = None if own else _polar_code(code)
    if found is None:
        name = mass_class(max_takeoff_kg)
        coefficients, source, polar_of = class_medians()[name], "class-median", name
    else:
        polar_of, source = found
        coefficients = _coefficients(polar_of, code)
    return Performance(code=code, source=source, polar_of=polar_of, cd0=coefficients.cd0, k=coefficients.k,
                       flap_lambda=coefficients.flap_lambda, flap_chord_ratio=coefficients.flap_chord_ratio,
                       flap_area_ratio=coefficients.flap_area_ratio, aspect_ratio=coefficients.aspect_ratio,
                       rear_engines=coefficients.rear_engines, gear_cd0=gear_cd0(max_takeoff_kg, wing_area_m2),
                       bypass_ratio=coefficients.bypass_ratio, cl_max=cl_max)


def performance(aircraft: Aircraft) -> Performance:
    """The airframe's OpenAP coefficients (module docstring): its own or its synonym's drag polar when OpenAP has one
    and the type is not an own type of the performance index, else its mass class's medians."""
    entry = index_entry(aircraft.code)
    return _performance(aircraft.code, float(aircraft.mass.max_takeoff_kg), float(aircraft.geometry.wing_area_m2),
                        landing_cl_max(aircraft), entry is not None and entry.decision == "own")


@dataclass(frozen=True)
class Airframe:
    """The airframe ``openap`` of the plant (the executor's `params.AIRFRAMES`; the optimizer's only one): the project's
    aero row with the type's OpenAP C_L,max, C_D0 and k (the wing area and the stall's drag rise stay the row's), the
    static installed maximum thrust the thrust fraction is a share of, and the engines' bypass ratio, from which the
    thrust's ceiling at a speed and a height is read (`max_thrust_share`)."""

    aero: AeroParams
    max_thrust_n: float
    bypass_ratio: float


def openap_airframe(aircraft: Aircraft) -> Airframe:
    """The airframe ``openap`` of ``aircraft`` (`Airframe`), as the executor builds it (`labeller.flights`)."""
    p = performance(aircraft)
    aero = aero_params_for_aircraft(aircraft)
    return Airframe(aero=AeroParams(S=aero.S, Cl_max=p.cl_max, Cd0=p.cd0, k=p.k, stall_threshold=aero.stall_threshold,
                                    k_stall=aero.k_stall),
                    max_thrust_n=float(aircraft.engine.max_thrust_total_n), bypass_ratio=p.bypass_ratio)


# ---- the formulas the executor reads each cycle (plain floats)

def configured_polar(p: Performance, flap_deg: float, gear_down: bool) -> tuple[float, float]:
    """``(C_D0, k)`` with flaps at ``flap_deg`` and the gear down or up (`openap.Drag.nonclean`; flaps 0 and gear up
    is the clean polar)."""
    flap_cd0 = p.flap_lambda * p.flap_chord_ratio ** 1.38 * p.flap_area_ratio * math.sin(math.radians(flap_deg)) ** 2
    cd0 = p.cd0 + flap_cd0 + (p.gear_cd0 if gear_down else 0.0)
    delta_e = (0.0046 if p.rear_engines else 0.0026) * flap_deg
    return cd0, 1.0 / (1.0 / p.k + math.pi * p.aspect_ratio * delta_e)


def configuration(eas_mps: float, approach_mps: float) -> tuple[float, bool]:
    """``(flap angle deg, gear down)`` at the equivalent airspeed ``eas_mps`` for a type whose published approach speed
    at its mass is ``approach_mps`` (the landing mode's rule, `LANDING_FLAP_DEG`). No hysteresis and no lag: the
    configuration is a function of the speed now (Claude's reading of "按速度放")."""
    above = eas_mps - approach_mps
    span = FLAPS_START_ABOVE_MPS - FLAPS_FULL_ABOVE_MPS
    flap_deg = LANDING_FLAP_DEG * min(max((FLAPS_START_ABOVE_MPS - above) / span, 0.0), 1.0)
    return flap_deg, above < GEAR_DOWN_ABOVE_MPS


class Operations(NamedTuple):
    """The three operations `max_thrust_share` needs, for the number type it is given: ``at_least(x, low)``, ``exp``,
    ``sqrt``. `FLOAT_OPERATIONS` for floats; a torch caller gives its own (the batch executor, `executor.inverse`)."""

    at_least: Callable[[Any, float], Any]
    exp: Callable[[Any], Any]
    sqrt: Callable[[Any], Any]


FLOAT_OPERATIONS = Operations(at_least=max, exp=math.exp, sqrt=math.sqrt)


def max_thrust_share(bypass_ratio: Any, tas_mps: Any, altitude_m: Any,
                     operations: Operations = FLOAT_OPERATIONS) -> Any:
    """The maximum available thrust as a share of the static sea-level maximum (`openap.Thrust.takeoff`: Bartel & Young
    2008 eq. 11–14; the Mach number at sea level's speed of sound, as OpenAP takes it). The arguments are floats, or
    any number type whose ``operations`` are given (one formula for the single-flight and the batch executor)."""
    at_least, exp, sqrt = operations
    temperature = at_least(_OPENAP_T0 + _OPENAP_BETA * altitude_m, 216.65)
    density = _OPENAP_RHO0 * (temperature / _OPENAP_T0) ** 4.256848030018761 * exp(
        -at_least(altitude_m - 11000.0, 0.0) / 6341.552161)
    pressure_ratio = density * _OPENAP_R * temperature / _OPENAP_P0
    mach = tas_mps / _OPENAP_A0
    g0 = 0.0606 * bypass_ratio + 0.6337
    a = -0.4327 * pressure_ratio ** 2 + 1.3855 * pressure_ratio + 0.0472
    z = 0.9106 * pressure_ratio ** 3 - 1.7736 * pressure_ratio ** 2 + 1.8697 * pressure_ratio
    x = 0.1377 * pressure_ratio ** 3 - 0.4374 * pressure_ratio ** 2 + 1.3003 * pressure_ratio
    return (a - 0.377 * (1 + bypass_ratio) / sqrt((1 + 0.82 * bypass_ratio) * g0) * z * mach
            + (0.23 + 0.19 * sqrt(bypass_ratio)) * x * mach ** 2)
