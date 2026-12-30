"""Can an airliner fly a predicted single-aircraft track? Its positions differenced and held against the envelope (the
user, 2026-11-18: the four position-only baselines and the two-tier model on the 1,000 test flights).

THE TRACKS are evaluation records (`judge.records`; a baseline's or the optimizer's rolled readout, a free-generation
readout's `generation_records`): each ``<key>_states.json`` under a method's directory, its ``predicted_states`` on
the 2 s rows from the start to the row its outcome is read at, with ``<key>_eval.json`` beside it (the threshold:
``target_state`` is LTP + TCH). Every method is read from the same thing, its positions: latitude, longitude, height
MSL. ``--observed`` reads, as one more row, the observed tracks the same records hold (``observed_states``, its rows
from the start, t ≥ 0: the recorded aircraft over the same part of its approach), so a limit reads against what
airliners fly.

WHAT IS DERIVED, at each row: the velocity by the observed data's own estimator, a least-squares line through the
positions of a window of ``--window-s`` (15 s, ``flight_scenarios.start_state.DEFAULT_WINDOW_S``) centred on the row
in the local east-north-up frame, clipped at the track's ends (`flight_scenarios.start_state.state_samples_from_track`):
its speed V, track ψ and flight-path angle γ. A row-to-row difference would read the noise of a position (an ADS-B
height comes in 25 ft steps) as a manoeuvre. The rates ψ̇ and γ̇ are the central differences of ψ and γ in time
(one-sided at the ends, `numpy.gradient`). From them, by the point-mass rotational equations
(`aircraft.kinematics.load_factor_components`): the lift along the flight-path normal and across it, in units of the
weight; their resultant is the load factor n (signed as the normal part: negative in a push-over below zero g). The
bank angle φ is the coordinated turn's, tan φ = V ψ̇ / g (the across part over cos γ): a push-over is the load
factor's to read, not a bank. The fit spreads a manoeuvre shorter than its window over the window: the peaks of
bank, turn rate and load factor read lower than a row-to-row difference reads them. The vertical rate is V sin γ. No wind is known to a track: V is the speed over the
ground, read as the true airspeed (the two-tier model and the optimizer fly without wind; a baseline's positions are
flown through it). The speed limits are indicated airspeeds: V is held against them as the equivalent airspeed
V √(ρ(h) / ρ0), the ISA density of the dynamics (`aerodynamic_model.common.Atmosphere.get_ISA_density`) at the row's
height MSL; the calibrated airspeed differs from it by the compressibility, under 1 % below 250 kt and 10,000 ft.

THE LIMITS (`CHECKS`), each a row test; a track breaks a limit when one of its rows does:

- ``below_stall``: the equivalent airspeed below the 1-g stall speed times √n. The stall speed is the type's published approach speed at
  the row's mass (`aircraft.reference_speeds`, the lower flap-configuration value, scaled by √(m / MALW)) over 1.23
  (V_REF ≥ 1.23 V_SR0, 14 CFR 25.125(b)(2)(i)(A); `aircraft.openap_performance.VREF_OVER_VSR`): the landing
  configuration's, the lowest stall speed of the type. Below zero g (n < 0) it does not fire: the load factor's
  check reads that row.
- ``over_250_kt``: the equivalent airspeed above 250 kt below 10,000 ft MSL (14 CFR 91.117(a)).
- ``bank_over_25_deg`` / ``bank_over_30_deg``: |φ| above 25° (the bank of the turns of an instrument approach
  procedure, ICAO Doc 8168) and above 30°.
- ``turn_rate_over_3_deg_s``: |ψ̇| above 3°/s (ICAO Doc 8168: an approach turn is flown at 25° or the bank of
  3°/s, whichever is less).
- ``sink_over_1000_fpm_below_1000_ft``: a descent faster than 1,000 ft/min under 1,000 ft above the threshold (the
  stabilized approach: "1,000 feet above the airport elevation and at a rate of descent no greater than 1,000 feet per
  minute", FAA AC 120-108 para 4.a; the threshold's elevation stands for the airport's).
- ``load_factor_outside``: n above 2.5 or below −1.0 (the least manoeuvring limits of a transport aeroplane, 14 CFR
  25.337(b), (c)).

The sources of every value: ``docs/literature/flyability_limits/README.md``. Longitudinal acceleration is not checked
(the user, 2026-11-18: it needs the thrust and drag of each type).

    ./py -m evaluation.flyability --method "D309 r7=<records dir>" --method "MAIFormer + runway=<records dir>" \\
        --out <new summary.json>
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from aerodynamic_model.common import Atmosphere
from aircraft.aero_params import GRAVITY_M_S2
from aircraft.kinematics import load_factor_components
from aircraft.openap_performance import VREF_OVER_VSR
from aircraft.reference_speeds import reference_speed
from flight_scenarios.start_state import DEFAULT_WINDOW_S, state_samples_from_track
from geokit import FT_M, FT_MIN_MS, kt_to_ms
from judge.speed_gate import record_typecode

#: The format of the summary this module writes.
FLYABILITY_SCHEMA = "evaluation-flyability-v1"
#: 14 CFR 91.117(a): the speed limit (kt) below 10,000 ft MSL.
SPEED_LIMIT_MS = kt_to_ms(250.0)
SPEED_LIMIT_BELOW_M = 10_000.0 * FT_M
#: The bank angles (deg) checked: ICAO Doc 8168's approach turns, and 30°.
BANK_LIMITS_DEG = (25.0, 30.0)
#: ICAO Doc 8168: the rate of turn (deg/s).
TURN_RATE_LIMIT_DEG_S = 3.0
#: FAA AC 120-108 para 4.a, the stabilized approach: the sink rate (ft/min) and the height above the threshold (ft) below which
#: it holds.
STABLE_SINK_MS = 1_000.0 * FT_MIN_MS
STABLE_BELOW_M = 1_000.0 * FT_M
#: 14 CFR 25.337(b), (c): the least manoeuvring load factors of a transport aeroplane.
LOAD_FACTOR_LIMITS = (-1.0, 2.5)


@dataclass(frozen=True)
class Track:
    """One predicted track: its rows' times (s), positions (deg, deg, m MSL) and masses (kg), its type and the
    threshold's elevation (m MSL)."""

    key: str
    typecode: str
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    mass: np.ndarray
    threshold_m: float


@dataclass(frozen=True)
class Kinematics:
    """What one track's rows imply (module docstring), SI units."""

    speed: np.ndarray
    equivalent_speed: np.ndarray
    vertical_rate: np.ndarray
    turn_rate: np.ndarray
    bank: np.ndarray
    load_factor: np.ndarray
    stall_speed: np.ndarray
    height_above_threshold: np.ndarray
    alt: np.ndarray


def kinematics(track: Track, window_s: float = DEFAULT_WINDOW_S) -> Kinematics:
    """The module docstring's quantities at each row of ``track`` (two rows at least), the velocity fitted over
    ``window_s``."""
    if len(track.t) < 2:
        raise SystemExit(f"{track.key}: a track of {len(track.t)} row cannot be differenced")
    waypoints = [[float(t), float(lon), float(lat), float(alt)]
                 for t, lon, lat, alt in zip(track.t, track.lon, track.lat, track.alt)]
    states = [s for _, s in state_samples_from_track(waypoints, mass_kg=float(track.mass[0]), window_s=window_s)]
    speed = np.array([s.V for s in states])
    gamma = np.array([s.gamma for s in states])
    turn_rate = np.gradient(np.unwrap([s.psi for s in states]), track.t)
    gamma_rate = np.gradient(gamma, track.t)
    up = speed * np.sin(gamma)
    parts = np.array([load_factor_components(float(v), float(g), float(gd), float(pd))
                      for v, g, gd, pd in zip(speed, gamma, gamma_rate, turn_rate)])
    normal, across = parts[:, 0], parts[:, 1]
    reference = reference_speed(track.typecode)
    if reference is None:
        raise SystemExit(f"{track.key}: no published approach speed for type {track.typecode}")
    stall = np.array([kt_to_ms(reference.vref_kt(float(m), edge="low")) for m in track.mass]) / VREF_OVER_VSR
    air = Atmosphere()
    density = np.array([air.get_ISA_density(float(h)) for h in track.alt]) / air.rho0
    return Kinematics(speed=speed, equivalent_speed=speed * np.sqrt(density), vertical_rate=up, turn_rate=turn_rate, bank=np.arctan(across / np.cos(gamma)),
                      load_factor=np.copysign(np.hypot(normal, across), normal), stall_speed=stall,
                      height_above_threshold=track.alt - track.threshold_m, alt=track.alt)


#: Each limit's row test (module docstring), in the table's order.
CHECKS: dict[str, Callable[[Kinematics], np.ndarray]] = {
    "below_stall": lambda k: k.equivalent_speed < k.stall_speed * np.sqrt(np.maximum(k.load_factor, 0.0)),
    "over_250_kt": lambda k: (k.equivalent_speed > SPEED_LIMIT_MS) & (k.alt < SPEED_LIMIT_BELOW_M),
    **{f"bank_over_{b:g}_deg": (lambda k, b=b: np.abs(k.bank) > math.radians(b)) for b in BANK_LIMITS_DEG},
    "turn_rate_over_3_deg_s": lambda k: np.abs(k.turn_rate) > math.radians(TURN_RATE_LIMIT_DEG_S),
    "sink_over_1000_fpm_below_1000_ft":
        lambda k: (k.height_above_threshold < STABLE_BELOW_M) & (k.vertical_rate < -STABLE_SINK_MS),
    "load_factor_outside": lambda k: (k.load_factor < LOAD_FACTOR_LIMITS[0]) | (k.load_factor > LOAD_FACTOR_LIMITS[1]),
}


#: The rows a record holds: the method's track, or the observed track from the start (``--observed``).
PREDICTED, OBSERVED = "predicted_states", "observed_states"


def read_track(states_path: Path, rows_key: str = PREDICTED) -> Track:
    """The track of one record: ``<key>_states.json`` and the ``<key>_eval.json`` beside it; its predicted rows, or its
    observed rows from the start (t ≥ 0)."""
    record = json.loads(states_path.read_text(encoding="utf-8"))
    key = states_path.name.removesuffix("_states.json")
    target = json.loads(states_path.with_name(f"{key}_eval.json").read_text(encoding="utf-8"))["target_state"]
    source = record["source"]
    rows = record[rows_key] if rows_key == PREDICTED else [row for row in record[rows_key] if row["t"] >= 0.0]
    typecode = record_typecode(source)
    if typecode is None:
        raise SystemExit(f"{states_path}: the record names no aircraft type")
    column = lambda name: np.array([float(row[name]) for row in rows])  # noqa: E731
    return Track(key=key, typecode=typecode, t=column("t"), lat=column("lat"), lon=column("lon"), alt=column("alt"),
                 mass=column("m"), threshold_m=float(target["alt"]) - float(source["threshold_crossing_height_m"]))


def method_records(directory: Path) -> list[Path]:
    """Every track record under ``directory`` (its ``references/`` left out: the observed tracks)."""
    found = sorted(p for p in directory.rglob("*_states.json") if "references" not in p.relative_to(directory).parts)
    if not found:
        raise SystemExit(f"{directory}: no track record (<key>_states.json)")
    return found


def method_summary(paths: Sequence[Path], rows_key: str = PREDICTED, window_s: float = DEFAULT_WINDOW_S
                   ) -> dict[str, Any]:
    """Of a method's tracks: how many, their rows, and for each limit the tracks and rows that break it; with the
    median and 95th percentile of each track's largest |bank| (deg), |turn rate| (deg/s), load factor and sink rate
    under 1,000 ft above the threshold (m/s; 0 when it never descends there)."""
    tracks = rows = 0
    broken = {name: {"tracks": 0, "rows": 0} for name in CHECKS}
    largest: dict[str, list[float]] = {"bank_deg": [], "turn_rate_deg_s": [], "load_factor": [], "sink_ms": []}
    for path in paths:
        k = kinematics(read_track(path, rows_key), window_s)
        tracks += 1
        rows += len(k.speed)
        for name, check in CHECKS.items():
            hit = check(k)
            broken[name]["rows"] += int(hit.sum())
            broken[name]["tracks"] += int(hit.any())
        low = k.height_above_threshold < STABLE_BELOW_M
        largest["bank_deg"].append(math.degrees(float(np.abs(k.bank).max())))
        largest["turn_rate_deg_s"].append(math.degrees(float(np.abs(k.turn_rate).max())))
        largest["load_factor"].append(float(k.load_factor.max()))
        largest["sink_ms"].append(float(max(0.0, -k.vertical_rate[low].min())) if low.any() else 0.0)
    return {"tracks": tracks, "track_rows": rows, "broken": broken,
            "largest": {name: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
                        for name, v in largest.items()}}


def limits(window_s: float) -> dict[str, Any]:
    """The limits and the fit's window as the summary records them (SI)."""
    return {"window_s": window_s, "speed_limit_ms": SPEED_LIMIT_MS, "speed_limit_below_m": SPEED_LIMIT_BELOW_M,
            "bank_limits_deg": list(BANK_LIMITS_DEG), "turn_rate_limit_deg_s": TURN_RATE_LIMIT_DEG_S,
            "stable_sink_ms": STABLE_SINK_MS, "stable_below_m": STABLE_BELOW_M,
            "load_factor_limits": list(LOAD_FACTOR_LIMITS), "vref_over_vsr": VREF_OVER_VSR,
            "gravity_ms2": GRAVITY_M_S2}


def parsed_methods(given: Sequence[str]) -> dict[str, Path]:
    """``LABEL=DIRECTORY`` each, the labels distinct."""
    out: dict[str, Path] = {}
    for item in given:
        label, sep, directory = item.partition("=")
        if not sep or not label or not directory:
            raise SystemExit(f"--method takes LABEL=DIRECTORY, got {item!r}")
        if label in out:
            raise SystemExit(f"--method {label!r} given twice")
        out[label] = Path(directory)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--method", action="append", required=True, help="LABEL=DIRECTORY of track records")
    parser.add_argument("--observed", help="LABEL=DIRECTORY: the observed tracks of these records, as one more row")
    parser.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S,
                        help="the velocity fit's window (s), centred on each row")
    parser.add_argument("--out", type=Path, required=True, help="a new summary file (JSON)")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    methods = {label: (directory, PREDICTED) for label, directory in parsed_methods(args.method).items()}
    if args.observed is not None:
        [(label, directory)] = parsed_methods([args.observed]).items()
        if label in methods:
            raise SystemExit(f"--observed {label!r} is a --method label too")
        methods[label] = (directory, OBSERVED)
    summary: dict[str, Any] = {"schema": FLYABILITY_SCHEMA, "limits": limits(args.window_s), "methods": {}}
    for label, (directory, rows_key) in methods.items():
        summary["methods"][label] = {"directory": str(directory), "rows": rows_key,
                                     **method_summary(method_records(directory), rows_key, args.window_s)}
        print(json.dumps({label: {"tracks": summary["methods"][label]["tracks"],
                                  **{n: b["tracks"] for n, b in summary["methods"][label]["broken"].items()}}}),
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
