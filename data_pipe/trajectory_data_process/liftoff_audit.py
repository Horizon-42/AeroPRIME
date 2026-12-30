"""Audit the departures' estimated lift-off (`harvest.liftoff`) and measure the take-off roll. Read-only.

Every departure of the departure rosters under ``--rosters`` (`harvest.recorded_kinds`, ``harvest-departures-v2``) of
the live harvest's airports (`data_roots.discover_k_airports`: never a held-out airport, whose tracks are test data and
must not set the judge's roll time) is read whole from its source track (the altitude filter's view, its bytes checked against the roster). The report holds,
by airport and pooled:

* **the lift-off** — the departures by way (`liftoff.GROUND_RUN`, `liftoff.CLIMB_BACK`) and the ones counted out
  (``no_liftoff_estimate``, from the roster); the lift-off's time after the stored track's first sample (where
  OpenSky's ground flag turned); the first sample's height above the runway and its reported ground speed; the reported
  ground speed at the lift-off (the ground-run departures).
* **the climb line checked** — each ground-run departure cut at its first sample more than `CUT_M` above the runway
  and traced back by `liftoff.climb_line` as a ``climb_back`` departure would be: that estimate less the ground run's
  lift-off.
* **the complete rolls** — the ground-run departures whose track starts below `ROLL_START_MAX_MPS` and lifts off at
  `LIFTOFF_MIN_MPS` or more (jets: the take-off roll almost whole in the samples). Each one's roll starts where a line
  through its reported speeds over the `ROLL_FIT_S` after they first pass `ROLLING_MPS` meets zero, and ends at its
  lift-off: the roll time. Beside it, the roll a constant acceleration gives from the roll's second half alone (from the
  first speed of `SECOND_HALF_MPS` or more to the lift-off, a line through the speeds traced back to zero), as a track
  that starts mid-roll would give it: its ratio to the roll time.

The complete rolls are few (a track starts where the ground flag turns, mid-roll at most airports); the report names
how many. Nothing is written but the report, into a NEW file.

    ./py -m trajectory_data_process.liftoff_audit --rosters <roster root> --out <new dir>/liftoff_audit.json [--jobs 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from data_roots import REPO_ROOT, discover_k_airports, repo_relative
from trajectory_data_process.harvest.altitude_filter import filtered_track
from trajectory_data_process.harvest.liftoff import CLIMB_BACK, GROUND_RUN, climb_line
from trajectory_data_process.harvest.recorded_kinds import (
    DEPARTURES, NO_LIFTOFF, read_recorded_manifest, recorded_manifest_path,
)

REPORT_SCHEMA = "liftoff-audit-v1"
#: The climb line's check: where a ground-run departure is cut (m above the runway).
CUT_M = 60.0
#: A complete roll: its track's first reported speed at most, its lift-off speed at least (m/s); where the roll is
#: rolling, and how long after that its speeds are fitted (s).
ROLL_START_MAX_MPS = 20.0
LIFTOFF_MIN_MPS = 60.0
ROLLING_MPS = 3.0
ROLL_FIT_S = 8.0
#: The second half of a roll, as a track starting mid-roll holds it: from this speed (m/s).
SECOND_HALF_MPS = 45.0
QUANTILES = (10, 25, 50, 75, 90)
CHUNK = 500


def _quantiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    q = np.percentile(np.asarray(values, dtype=np.float64), QUANTILES)
    return {"n": len(values), **{f"q{p}": round(float(v), 2) for p, v in zip(QUANTILES, q)}}


def _speed_line(time_s: np.ndarray, speed: np.ndarray) -> tuple[float, float] | None:
    """A straight line (acceleration, speed at time 0) through the speeds, or None with fewer than 3 or no rise."""
    if len(time_s) < 3 or time_s[-1] - time_s[0] <= 0.0:
        return None
    slope, at_zero = np.polyfit(time_s, speed, 1)
    return (float(slope), float(at_zero)) if slope > 0.0 else None


def departure_facts(row: dict[str, Any], track: dict[str, Any], elevation_m: float) -> dict[str, Any]:
    """The facts the report counts of one departure (module docstring): its roster ``row``, its source ``track`` (the
    filtered view, whole) and its departure threshold's elevation (HAE)."""
    samples = np.asarray(track["samples"], dtype=np.float64)
    speeds = track["reported_ground_speeds_m_s"]
    time, height = samples[:, 0], samples[:, 3] - elevation_m
    first = row["first_sample_index"]
    liftoff_s = time[first] + row["liftoff_offset_s"]
    facts: dict[str, Any] = {"method": row["liftoff_method"], "after_first_s": float(liftoff_s - time[0]),
                             "first_height_m": float(height[0]), "first_speed_mps": speeds[0]}
    if row["liftoff_method"] != GROUND_RUN:
        return facts
    facts["liftoff_speed_mps"] = speeds[first]
    above = np.flatnonzero(height > CUT_M)
    if len(above):
        cut = int(above[0])
        line = climb_line(time[cut:], height[cut:])
        if line is not None:
            rate, at_cut = line
            facts["climb_line_minus_ground_run_s"] = float(time[cut] - at_cut / rate - liftoff_s)
    run = [k for k in range(first + 1) if speeds[k] is not None]
    v = np.array([speeds[k] for k in run], dtype=np.float64)
    t = time[run]
    if (speeds[0] is None or speeds[0] > ROLL_START_MAX_MPS or speeds[first] is None
            or speeds[first] < LIFTOFF_MIN_MPS):
        return facts
    rolling = np.flatnonzero(v > ROLLING_MPS)
    if not len(rolling):
        return facts
    window = (t >= t[rolling[0]]) & (t <= t[rolling[0]] + ROLL_FIT_S)
    start = _speed_line(t[window], v[window])
    second = np.flatnonzero(v >= SECOND_HALF_MPS)
    if start is None or not len(second):
        return facts
    roll_start_s = -start[1] / start[0]
    facts["roll_s"] = float(liftoff_s - roll_start_s)
    half = _speed_line(t[second[0]:], v[second[0]:])
    if half is not None:
        acceleration, at_zero = half
        facts["second_half_roll_s"] = float((acceleration * liftoff_s + at_zero) / acceleration)
    return facts


def _chunk(job: tuple[str, str, list[dict[str, Any]], dict[str, float]]) -> list[dict[str, Any]]:
    tracks, _, rows, elevations = job
    out = []
    for row in rows:
        raw = (Path(tracks) / row["source_file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"source track {row['source_file']} changed; write the rosters again")
        out.append(departure_facts(row, filtered_track(json.loads(raw)), elevations[row["runway"]]))
    return out


def summary(facts: list[dict[str, Any]], counted_out: int) -> dict[str, Any]:
    """The report's block of one airport (or of all): the module docstring's counts and quantiles."""
    def of(name: str, method: str | None = None) -> list[float]:
        return [f[name] for f in facts if f.get(name) is not None and (method is None or f["method"] == method)]

    ratio = [f["second_half_roll_s"] / f["roll_s"] for f in facts if "second_half_roll_s" in f and f["roll_s"] > 0]
    return {
        "departures": len(facts), NO_LIFTOFF: counted_out,
        "by_method": dict(sorted(Counter(f["method"] for f in facts).items())),
        "liftoff_after_first_sample_s": {m: _quantiles(of("after_first_s", m)) for m in (GROUND_RUN, CLIMB_BACK)},
        "first_sample_height_m": {m: _quantiles(of("first_height_m", m)) for m in (GROUND_RUN, CLIMB_BACK)},
        "first_sample_speed_mps": _quantiles(of("first_speed_mps")),
        "liftoff_speed_mps": _quantiles(of("liftoff_speed_mps")),
        "climb_line_minus_ground_run_s": _quantiles(of("climb_line_minus_ground_run_s")),
        "complete_rolls": {"roll_s": _quantiles(of("roll_s")),
                           "second_half_roll_over_roll": _quantiles(ratio)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--rosters", type=Path, required=True, help="the root of the departure rosters")
    parser.add_argument("--out", type=Path, required=True, help="a new report file")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; the report is written into a new file")
    codes = discover_k_airports()
    report: dict[str, Any] = {"schema": REPORT_SCHEMA, "rosters": {}, "airports": {},
                              "settings": {"cut_m": CUT_M, "roll_start_max_mps": ROLL_START_MAX_MPS,
                                           "liftoff_min_mps": LIFTOFF_MIN_MPS, "rolling_mps": ROLLING_MPS,
                                           "roll_fit_s": ROLL_FIT_S, "second_half_mps": SECOND_HALF_MPS}}
    every, out_total = [], 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for code in codes:
            path = recorded_manifest_path(args.rosters, code, DEPARTURES)
            manifest = read_recorded_manifest(path, DEPARTURES)
            tracks = (REPO_ROOT / manifest["source_manifest"]).parent
            elevations = {ident: target["elevation_hae_m"] for ident, target in manifest["runway_targets"].items()}
            rows = manifest["records"]
            jobs = [(str(tracks), code, rows[i:i + CHUNK], elevations) for i in range(0, len(rows), CHUNK)]
            facts = [f for chunk in pool.map(_chunk, jobs) for f in chunk]
            counted_out = manifest["excluded_counts"].get(NO_LIFTOFF, 0)
            report["rosters"][code] = {"path": repo_relative(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            report["airports"][code] = summary(facts, counted_out)
            every += facts
            out_total += counted_out
            print(code, report["airports"][code]["by_method"], flush=True)
    report["pooled"] = summary(every, out_total)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
