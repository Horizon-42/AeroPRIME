"""Write the C++ executor's constants header (`cpp/include/autopilot/constants.hpp`) from the Python sources.

The C++ executor cannot import the Python constants. This module reads each one from the module that defines it and
writes it into one generated header, so every value keeps one source. Never edit the header by hand. After a change of
any constant below, run:

    ./py -m executor.gen_cpp_constants           # write the header
    ./py -m executor.gen_cpp_constants --check   # exit 1 when the header is out of date

The CMake build runs ``--check`` before it compiles (`cpp/CMakeLists.txt`), and `learning/ts_transformer/tests/test_executor_cpp.py` checks it
too. Each float is written as Python's ``repr``: the shortest decimal that reads back to the same double, so the C++
value is bit for bit the Python value.

Only values that are fixed in code go here. The values of an executor spec and of a vocabulary spec (the cycle, the
time constants, the leads, the angle classes) change from spec to spec: they come in at run time (`Config` in
`cpp/include/autopilot/types.hpp`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aerodynamic_model.common import GRAVITY_MPS2
from aerodynamic_model.torch_dynamics import (
    ISA_DENSITY_EXPONENT, ISA_LAPSE_K_PER_M, ISA_RHO0_KG_M3, ISA_T0_K, STATE_NAMES,
)
from aircraft import openap_performance
from judge.speed_gate import MIN_BOUND_LOAD_FACTOR, SPEED_GATE_UPPER_ADDITIVE_MS
from geokit import METRES_PER_DEG_LAT, WGS84_A, WGS84_E2
from executor.record import GO_AROUND_EXTRA_S, LIMITS, MODES
from executor.inverse import BANK, BANK_MAX_RAD, LOAD, LOAD_FACTOR_MAX, LOAD_FACTOR_MIN, THRUST
from executor.plant import INTEGRATOR_DT_S, SCALED_TRANSPORT_CHART_REFERENCE_UNITS
from executor.vertical import GO_AROUND_MAX_RAD, GO_AROUND_MIN_RAD
from vocabulary.words import ALTITUDE, ANGLE, ANGLE_LEVEL, COLUMNS, HEADING, RUNWAY, SPEED
from aerodynamic_model.actuators import MAX_THRUST_FRACTION, MIN_THRUST_FRACTION

#: The generated header, beside this module.
HEADER = Path(__file__).resolve().parent / "cpp" / "include" / "autopilot" / "constants.hpp"


def _double(value: float) -> str:
    text = repr(float(value))
    return text if any(c in text for c in ".eE") or "inf" in text or "nan" in text else text + ".0"


def render() -> str:
    """The header's full text."""
    doubles = [
        ("physics", [
            ("GRAVITY_MPS2", GRAVITY_MPS2, "aerodynamic_model.common.GRAVITY_MPS2"),
            ("ISA_T0_K", ISA_T0_K, "aerodynamic_model.torch_dynamics.ISA_T0_K"),
            ("ISA_LAPSE_K_PER_M", ISA_LAPSE_K_PER_M, "aerodynamic_model.torch_dynamics.ISA_LAPSE_K_PER_M"),
            ("ISA_RHO0_KG_M3", ISA_RHO0_KG_M3, "aerodynamic_model.torch_dynamics.ISA_RHO0_KG_M3"),
            ("ISA_DENSITY_EXPONENT", ISA_DENSITY_EXPONENT, "aerodynamic_model.torch_dynamics.ISA_DENSITY_EXPONENT"),
            ("METRES_PER_DEG_LAT", METRES_PER_DEG_LAT, "geokit.METRES_PER_DEG_LAT"),
            ("WGS84_A", WGS84_A, "geokit.WGS84_A"),
            ("WGS84_E2", WGS84_E2, "geokit.WGS84_E2"),
        ]),
        ("the plant's integrator", [
            ("INTEGRATOR_DT_S", INTEGRATOR_DT_S, "plant.INTEGRATOR_DT_S"),
        ]),
        ("limits", [
            ("LOAD_FACTOR_MIN", LOAD_FACTOR_MIN, "inverse.LOAD_FACTOR_MIN"),
            ("LOAD_FACTOR_MAX", LOAD_FACTOR_MAX, "inverse.LOAD_FACTOR_MAX"),
            ("BANK_MAX_RAD", BANK_MAX_RAD, "inverse.BANK_MAX_RAD"),
            ("MIN_THRUST_FRACTION", MIN_THRUST_FRACTION, "aerodynamic_model.actuators.MIN_THRUST_FRACTION"),
            ("MAX_THRUST_FRACTION", MAX_THRUST_FRACTION, "aerodynamic_model.actuators.MAX_THRUST_FRACTION"),
            ("GO_AROUND_MIN_RAD", GO_AROUND_MIN_RAD, "vertical.GO_AROUND_MIN_RAD"),
            ("GO_AROUND_MAX_RAD", GO_AROUND_MAX_RAD, "vertical.GO_AROUND_MAX_RAD"),
            ("GO_AROUND_EXTRA_S", GO_AROUND_EXTRA_S, "record.GO_AROUND_EXTRA_S"),
        ]),
        ("OpenAP's maximum thrust (aircraft.openap_performance.max_thrust_share; the airframe ``openap``)", [
            ("OPENAP_R", openap_performance._OPENAP_R, "aircraft.openap_performance._OPENAP_R"),
            ("OPENAP_P0", openap_performance._OPENAP_P0, "aircraft.openap_performance._OPENAP_P0"),
            ("OPENAP_RHO0", openap_performance._OPENAP_RHO0, "aircraft.openap_performance._OPENAP_RHO0"),
            ("OPENAP_T0", openap_performance._OPENAP_T0, "aircraft.openap_performance._OPENAP_T0"),
            ("OPENAP_BETA", openap_performance._OPENAP_BETA, "aircraft.openap_performance._OPENAP_BETA"),
            ("OPENAP_A0", openap_performance._OPENAP_A0, "aircraft.openap_performance._OPENAP_A0"),
        ]),
        ("the speed gate (the unspecified speed)", [
            ("MIN_BOUND_LOAD_FACTOR", MIN_BOUND_LOAD_FACTOR, "judge.speed_gate.MIN_BOUND_LOAD_FACTOR"),
            ("SPEED_GATE_UPPER_ADDITIVE_MS", SPEED_GATE_UPPER_ADDITIVE_MS,
             "judge.speed_gate.SPEED_GATE_UPPER_ADDITIVE_MS"),
        ]),
    ]
    integers = [
        ("the geodetic state row (lat deg, lon deg, alt m, V m/s, psi rad, gamma rad, mass kg)", [
            ("STATE_" + name.upper(), STATE_NAMES.index(field), f"aerodynamic_model.torch_dynamics.STATE_NAMES[{field!r}]")
            for name, field in (("lat", "lat_deg"), ("lon", "lon_deg"), ("alt", "alt_m"), ("speed", "V"),
                                ("psi", "psi"), ("gamma", "gamma"), ("mass", "mass_kg"))
        ] + [("STATE_SIZE", len(STATE_NAMES), "len(STATE_NAMES)")]),
        ("the actuators and the commands", [
            ("THRUST", THRUST, "inverse.THRUST"), ("BANK", BANK, "inverse.BANK"), ("LOAD", LOAD, "inverse.LOAD"),
        ]),
        ("the word columns (the index of `WordsNow.issued_step`) and the level angle class", [
            ("COLUMN_RUNWAY", RUNWAY, "vocabulary.words.RUNWAY"),
            ("COLUMN_HEADING", HEADING, "vocabulary.words.HEADING"),
            ("COLUMN_ALTITUDE", ALTITUDE, "vocabulary.words.ALTITUDE"),
            ("COLUMN_ANGLE", ANGLE, "vocabulary.words.ANGLE"),
            ("COLUMN_SPEED", SPEED, "vocabulary.words.SPEED"),
            ("COLUMN_COUNT", len(COLUMNS), "len(vocabulary.words.COLUMNS)"),
            ("ANGLE_LEVEL", ANGLE_LEVEL, "vocabulary.words.ANGLE_LEVEL"),
        ]),
    ]
    lines = [
        "// GENERATED by simulation/executor/gen_cpp_constants.py. Do not edit by hand.",
        "// Each value is read from the Python module named beside it. Run the generator again after a change there.",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        "namespace autopilot {",
    ]
    for title, rows in doubles:
        lines += ["", f"// ---- {title}"]
        lines += [f"inline constexpr double {name} = {_double(value)};  // {source}" for name, value, source in rows]
    lines += ["", "// ---- the scaled transport chart's reference units "
                  "(executor.plant.SCALED_TRANSPORT_CHART_REFERENCE_UNITS)",
              "// east m, north m, up m, east velocity m/s, north velocity m/s, up velocity m/s, mass kg",
              f"inline constexpr std::array<double, {len(SCALED_TRANSPORT_CHART_REFERENCE_UNITS)}> CHART_UNITS = {{"
              + ", ".join(_double(v) for v in SCALED_TRANSPORT_CHART_REFERENCE_UNITS) + "};"]
    for title, rows in integers:
        lines += ["", f"// ---- {title}"]
        lines += [f"inline constexpr std::int64_t {name} = {int(value)};  // {source}" for name, value, source in rows]
    lines += ["", "// ---- the record's flag names, in order (record.LIMITS, record.MODES)",
              f"inline constexpr std::array<std::string_view, {len(LIMITS)}> LIMIT_NAMES = {{"
              + ", ".join(f'"{name}"' for name in LIMITS) + "};",
              f"inline constexpr std::array<std::string_view, {len(MODES)}> MODE_NAMES = {{"
              + ", ".join(f'"{name}"' for name in MODES) + "};",
              "inline constexpr std::size_t LIMIT_COUNT = LIMIT_NAMES.size();",
              "inline constexpr std::size_t MODE_COUNT = MODE_NAMES.size();",
              "", "}  // namespace autopilot", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="exit 1 when the header is not the generated text")
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        if not HEADER.exists() or HEADER.read_text(encoding="utf-8") != text:
            print(f"{HEADER} is out of date: run ./py -m executor.gen_cpp_constants", file=sys.stderr)
            return 1
        return 0
    HEADER.parent.mkdir(parents=True, exist_ok=True)
    HEADER.write_text(text, encoding="utf-8")
    print(f"wrote {HEADER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
