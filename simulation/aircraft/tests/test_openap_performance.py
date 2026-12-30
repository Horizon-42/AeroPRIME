"""`aircraft.openap_performance` mirrors OpenAP 2.4 (drag, non-clean increments, thrust lapse, idle) and keeps the
user's rules: the speed configuration rule (2026-10-31, "按1") and the class median for types without a polar
("own 用同重量级中位数")."""

from __future__ import annotations

import math
import warnings

import pytest

openap = pytest.importorskip("openap")

from aircraft import openap_performance as op  # noqa: E402
from aircraft.aero_params import stall_speed_ms  # noqa: E402
from aircraft.aircraft_sets import AIRCRAFT_PRESETS  # noqa: E402
from aircraft.query_aircraft_parameters import get_aircraft_parameters  # noqa: E402
from geokit import kt_to_ms  # noqa: E402


def _openap_drag(code: str, mass: float, tas_kt: float, alt_ft: float, flap: float, gear: bool) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drag = openap.Drag(code, use_synonym=True)
    if flap == 0.0 and not gear:
        return float(drag.clean(mass=mass, tas=tas_kt, alt=alt_ft))
    return float(drag.nonclean(mass=mass, tas=tas_kt, alt=alt_ft, flap_angle=flap, landing_gear=gear))


def _ours(code: str, mass: float, tas_kt: float, alt_ft: float, flap: float, gear: bool) -> float:
    from openap.extra import aero
    aircraft = openap.prop.aircraft(code)
    p = op._performance(code, float(aircraft["limits"]["MTOW"]), float(aircraft["wing"]["area"]), 2.5, False)
    cd0, k = op.configured_polar(p, flap, gear)
    q_s = 0.5 * float(aero.density(alt_ft * aero.ft)) * (tas_kt * aero.kts) ** 2 * aircraft["wing"]["area"]
    cl = mass * aero.g0 / q_s
    return q_s * (cd0 + k * cl * cl)


@pytest.mark.parametrize("code", ["B738", "A320", "CRJ9", "B763", "E75L"])
@pytest.mark.parametrize("flap,gear", [(0.0, False), (15.0, False), (30.0, True)])
def test_drag_mirrors_openap(code, flap, gear):
    mass = 0.9 * float(openap.prop.aircraft(code)["mlw"])
    for tas_kt, alt_ft in ((140.0, 1000.0), (250.0, 10000.0)):
        assert _ours(code, mass, tas_kt, alt_ft, flap, gear) == pytest.approx(
            _openap_drag(code, mass, tas_kt, alt_ft, flap, gear), rel=1e-12)


@pytest.mark.parametrize("code", ["B738", "A320", "E75L", "B77W"])
def test_thrust_lapse_and_idle_mirror_openap(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        thrust = openap.Thrust(code)
    static = thrust.eng_max_thrust * thrust.eng_number
    for tas_kt, alt_ft in ((0.0, 0.0), (140.0, 1000.0), (250.0, 10000.0)):
        share = op.max_thrust_share(thrust.eng_bpr, tas_kt * 0.514444, alt_ft * 0.3048)
        assert share * static == pytest.approx(float(thrust.takeoff(tas=tas_kt, alt=alt_ft)), rel=1e-9)
        assert op.IDLE_SHARE * share * static == pytest.approx(
            float(thrust.descent_idle(tas=tas_kt, alt=alt_ft)), rel=1e-9)


def test_sources():
    assert op.performance(get_aircraft_parameters("B738")).source == "openap"
    crj9 = op.performance(get_aircraft_parameters("CRJ9"))
    assert (crj9.source, crj9.polar_of) == ("openap-synonym", "E75L")
    c172 = op.performance(AIRCRAFT_PRESETS["C172"])
    assert (c172.source, c172.polar_of) == ("class-median", "below 30 t")
    median = op.class_medians()["below 30 t"]
    assert (c172.cd0, c172.k, c172.bypass_ratio) == (median.cd0, median.k, median.bypass_ratio)
    assert c172.gear_cd0 == op.gear_cd0(AIRCRAFT_PRESETS["C172"].mass.max_takeoff_kg,
                                        AIRCRAFT_PRESETS["C172"].geometry.wing_area_m2)


def test_every_flown_airframe_has_a_performance():
    """Every preset, OpenAP-direct type and own type of the performance index gets one; an own type is always its
    class's median, also where OpenAP names a synonym polar for it (B735, C56X)."""
    from aircraft.performance_index import _index
    from aircraft.query_aircraft_parameters import openap_direct_typecodes
    for aircraft in AIRCRAFT_PRESETS.values():
        op.performance(aircraft)
    for code in openap_direct_typecodes():
        try:
            aircraft = get_aircraft_parameters(code)
        except Exception:          # a direct type the model does not fly (no published approach speed)
            continue
        assert op.performance(aircraft).source in ("openap", "openap-synonym")
    owns = [e for e in _index().values() if e.decision == "own"]
    assert {"B735", "C56X"} <= {e.typecode for e in owns}
    for entry in owns:
        performance = op.performance(entry.aircraft)
        assert performance.source == "class-median"
        assert performance.polar_of == op.mass_class(entry.aircraft.mass.max_takeoff_kg)


def test_class_median_is_the_median():
    rows = [op._coefficients(code, code) for code in op.class_members()["30-100 t"]]
    cd0 = sorted(r.cd0 for r in rows)
    assert op.class_medians()["30-100 t"].cd0 == (cd0[len(cd0) // 2] if len(cd0) % 2 else
                                                 (cd0[len(cd0) // 2 - 1] + cd0[len(cd0) // 2]) / 2)


def test_cl_max_puts_vref_at_1_23_vsr():
    aircraft = get_aircraft_parameters("B738")
    speeds = aircraft.approach.speeds
    stall = stall_speed_ms(speeds.malw_kg, wing_area_m2=aircraft.geometry.wing_area_m2,
                           cl_max=op.landing_cl_max(aircraft))
    assert stall * op.VREF_OVER_VSR == pytest.approx(kt_to_ms(speeds.approach_speed_min_kt), rel=1e-12)


def test_configuration_rule():
    approach = 70.0
    assert op.configuration(approach + kt_to_ms(61.0), approach) == (0.0, False)
    assert op.configuration(approach + kt_to_ms(4.0), approach) == (30.0, True)
    flap, gear = op.configuration(approach + kt_to_ms(32.5), approach)
    assert flap == pytest.approx(15.0) and not gear
    assert op.configuration(approach + kt_to_ms(19.9), approach)[1]
    assert not op.configuration(approach + kt_to_ms(20.1), approach)[1]
    clean = op.performance(get_aircraft_parameters("B738"))
    assert op.configured_polar(clean, 0.0, False) == (clean.cd0, pytest.approx(clean.k, rel=1e-15))
    assert math.isfinite(op.configured_polar(clean, 30.0, True)[0])
