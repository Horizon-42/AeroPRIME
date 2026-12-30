"""Audit the departure runway assignment (`final_approach.depart`) on the harvested airports. Read-only.

Every ``not_landing`` track of an airport's ``tracks/manifest.json`` (the roster; nothing is globbed) is read through
the altitude filter's view and assigned (`harvest.departures.classify_departure`). The report holds, by airport: the
outcomes, the departures by runway, the length of the straight outbound run (its quantiles and a histogram), the
reasons of the other outcomes (by their first words), and the design's heuristic estimate on the same tracks (design
`docs/data_pipe/traffic_windows/recorded_traffic_kinds.md` §1; its reading here is stated in `HEURISTIC`) crossed with
the outcomes. Nothing is written but the report, into a NEW file.

    ./py -m trajectory_data_process.departure_audit --out <new dir>/departure_audit.json [--jobs 8]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from data_roots import CIFP_FILE, HARVEST_ROOT, HELD_OUT_HARVEST_ROOT, RUNWAY_THRESHOLDS_CONFIG, harvested_airports, repo_relative
from geokit import haversine_km
from trajectory_data_process.harvest.airports import Airport, load_airport
from trajectory_data_process.harvest.altitude_filter import NoAltitudeView, filtered_track
from trajectory_data_process.harvest.departures import classify_departure
from trajectory_data_process.harvest.store import HarvestPaths, read_manifest

REPORT_SCHEMA = "departure-audit-v1"
DEFAULT_CONFIG = RUNWAY_THRESHOLDS_CONFIG
DEFAULT_CIFP = CIFP_FILE
#: The design's heuristic as read here (its text: "starts low within 5 km, climbs > 500 m, ends > 5 km further out").
HEURISTIC = ("first sample within 5 km of the airport reference and at most 300 m above the lowest threshold (HAE); "
             "the track climbs more than 500 m above it; its last sample is more than 5 km further from the reference "
             "than its first")
SPAN_BINS_M = (0, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10_000)
CHUNK = 2000
#: The outcome of a track the altitude filter cannot view (every sample an outlier): counted, never assigned.
NO_ALTITUDE_VIEW = "no_altitude_view"


def heuristic_departure(track: dict[str, Any], airport: Airport) -> bool:
    """The design's heuristic (`HEURISTIC`) on one track."""
    samples = track["samples"]
    first, last = samples[0], samples[-1]
    start_km = haversine_km(first[2], first[1], airport.lat, airport.lon)
    end_km = haversine_km(last[2], last[1], airport.lat, airport.lon)
    ground = min(r.elevation_hae_m for r in airport.runways)
    return (start_km <= 5.0 and first[3] - ground <= 300.0
            and max(s[3] for s in samples) - first[3] > 500.0 and end_km - start_km > 5.0)


def _reason_class(reason: str) -> str:
    """A reason's kind: its words before the first number."""
    words = []
    for word in reason.split():
        if any(c.isdigit() for c in word):
            break
        words.append(word)
    return " ".join(words)


def _chunk(job: tuple[str, str, list[str]]) -> list[dict[str, Any]]:
    code, root, files = job
    airport = load_airport(code, config_file=DEFAULT_CONFIG, cifp_file=DEFAULT_CIFP)
    tracks = HarvestPaths(Path(root), code).tracks
    out = []
    for name in files:
        try:
            track = filtered_track(json.loads((tracks / name).read_text(encoding="utf-8")))
        except NoAltitudeView:
            out.append({"outcome": NO_ALTITUDE_VIEW, "runway": None, "span_m": None, "run_samples": None,
                        "reason": None, "heuristic": False})
            continue
        result = classify_departure(track, airport)
        out.append({"outcome": result.outcome, "runway": result.runway,
                    "span_m": None if result.fit is None else result.fit.span_m,
                    "run_samples": None if result.fit is None else result.fit.n_samples,
                    "reason": None if result.reason is None else _reason_class(result.reason),
                    "heuristic": heuristic_departure(track, airport)})
    return out


def audit_airport(code: str, root: Path, pool: ProcessPoolExecutor) -> dict[str, Any]:
    """One airport's report (module docstring)."""
    manifest = read_manifest(HarvestPaths(root, code))
    files = [row["file"] for row in manifest["records"] if row["outcome"] == "not_landing"]
    jobs = [(code, str(root), files[i:i + CHUNK]) for i in range(0, len(files), CHUNK)]
    rows = [row for chunk in pool.map(_chunk, jobs) for row in chunk]
    spans = np.array([r["span_m"] for r in rows if r["outcome"] == "departed"], dtype=np.float64)
    histogram = np.histogram(spans, bins=[*SPAN_BINS_M, math.inf])[0] if len(spans) else []
    return {
        "harvest_root": repo_relative(root),
        "not_landing_tracks": len(rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows).most_common()),
        "departed_by_runway": dict(sorted(Counter(r["runway"] for r in rows if r["outcome"] == "departed").items())),
        "straight_run_m": {
            "quantiles": {f"p{q}": float(np.percentile(spans, q)) for q in (1, 5, 10, 25, 50, 75, 90, 99)}
            if len(spans) else {},
            "histogram": {"bins_m": [*SPAN_BINS_M, "inf"], "counts": [int(c) for c in histogram]},
            "samples_median": float(np.median([r["run_samples"] for r in rows if r["outcome"] == "departed"]))
            if len(spans) else None,
        },
        "reasons": {outcome: dict(Counter(r["reason"] for r in rows if r["outcome"] == outcome).most_common())
                    for outcome in ("not_departure", "unassignable", "ambiguous")},
        "heuristic": {"departures": sum(r["heuristic"] for r in rows),
                      "by_outcome": dict(Counter(r["outcome"] for r in rows if r["heuristic"]).most_common())},
    }


def default_airports() -> dict[str, Path]:
    """Every airport of the live root and of the held-out root, by its roster."""
    out = {}
    for root in (HARVEST_ROOT, HELD_OUT_HARVEST_ROOT):
        for code in harvested_airports(root, "tracks"):
            out[code] = root
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True, help="the report, a new file")
    parser.add_argument("--airport", action="append", help="an airport (default: every airport of both roots)")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; the audit writes a new file")
    airports = default_airports()
    if args.airport:
        airports = {code: airports[code] for code in args.airport}
    with ProcessPoolExecutor(args.jobs) as pool:
        report = {"schema": REPORT_SCHEMA, "heuristic": HEURISTIC,
                  "airports": {code: audit_airport(code, root, pool) for code, root in airports.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for code, item in report["airports"].items():
        print(code, item["outcomes"], "straight run p50", item["straight_run_m"]["quantiles"].get("p50"),
              "heuristic", item["heuristic"]["departures"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
