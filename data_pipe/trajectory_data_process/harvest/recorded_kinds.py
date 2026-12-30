"""The rosters of the recorded kinds beside the arrivals: ``departures/`` and ``other/`` (design
`docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`, step S2; the user 2026-11-20).

``arrivals/`` rosters the model's arrivals. Every other track of ``tracks/`` near the airport is recorded traffic of one
of two kinds:

* a **departure**: a ``not_landing`` track the departure assignment calls ``departed`` (`departures.classify_departure`,
  `final_approach.assign_departure_runway`), sliced from its estimated lift-off (`liftoff.estimate_liftoff`: `tracks`
  starts it where OpenSky's ground flag turns, often mid-roll) to its exit from the ring — the first run of
  `arrival_segment.ring_runs`; its row keeps the lift-off's offset from the slice's first sample (``liftoff_offset_s``,
  at most 0) and the way it was found (``liftoff_method``);
* **other**: every other track that is in the ring at some time — a ``not_landing`` track that did not depart
  (an overflight, a departure the assignment could not assign: ``ambiguous``, ``unassignable``, or one it calls
  ``not_departure``), an ``ambiguous`` or ``unassignable`` landing, an ``assigned`` landing the arrival roster
  excluded (its exclusion's outcome), and an arrival the roster lists (``why`` `ROSTERED_ARRIVAL`); one row for each
  run inside the ring.

A track is in one kind only. The arrival roster's tracks are listed as ``other`` here because the harvest does not
know which of them an instruction artefact holds: its reader (`labeller.recorded_traffic`, the runner
``run_ts.py recorded_traffic``) leaves out the slices of the artefact's own arrivals and keeps the others (refused
or not labelled), so that an arrival of the instruction artefact is never ``other`` (design §2, "Kinds"). The ring is the arrival slice's
(`arrival_segment.ENTRY_RADIUS_KM`, `ENTRY_HYSTERESIS_SAMPLES`). Every slice is read-time and MANIFEST-ONLY, as the
arrival roster: a row names its source file in ``tracks/``, the SHA-256 of its bytes and the inclusive sample slice;
``tracks/`` is never edited, and the loaders (`load_recorded_flights`) follow the roster, verify the bytes and hand on
the altitude filter's view. The geometry stays HAE; the seam (`flight_scenarios.datum.recorded_to_msl`) converts it,
a departure by its runway's offset (``runway_targets``, `arrivals.runway_target`), an ``other`` track by the airport's
(``airport_hae_minus_msl_m``, `airports.airport_hae_minus_msl_m`).

Counted, never dropped silently (``excluded`` and ``counts``): a track the altitude filter cannot view
(``no_altitude_view``), a track never in the ring (``never_in_ring``), a slice of fewer than two samples
(``single_sample_in_ring``), a departure whose lift-off cannot be estimated (``no_liftoff_estimate``). A stated limit: a departure's later runs in the ring (a return) are in no kind.

The rosters are written to a root of the caller's choice (``<root>/<ICAO>/{departures,other}/manifest.json``), never
into the harvest root: the source rosters are named by their path relative to the repository and their SHA-256.

    ./py -m trajectory_data_process.harvest.recorded_kinds --out-root <new dir> [--airport KRDU ...] [--jobs 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from data_roots import REPO_ROOT, repo_relative
from trajectory_data_process.arrival_segment import (
    ENTRY_HYSTERESIS_SAMPLES,
    ENTRY_RADIUS_KM,
    _entry_time_utc,
    ring_runs,
)
from trajectory_data_process.harvest.airports import Airport, airport_hae_minus_msl_m
from trajectory_data_process.harvest.altitude_filter import (
    DEFAULT_POLICY,
    FILTER_SCHEMA_VERSION,
    NoAltitudeView,
    filtered_track,
)
from trajectory_data_process.harvest.arrivals import (
    arrival_manifest_path,
    read_arrival_manifest,
    runway_target,
)
from trajectory_data_process.harvest.departures import classify_departure
from trajectory_data_process.harvest.liftoff import NoLiftoff, estimate_liftoff
from trajectory_data_process.harvest.store import (
    ALTITUDE_DATUM,
    ALTITUDE_SOURCE,
    HarvestPaths,
    read_manifest,
    require_source_timed_manifest,
)
from io_utils import file_sha256

DEPARTURES, OTHER = "departure", "other"
KINDS = (DEPARTURES, OTHER)
DIRECTORIES = {DEPARTURES: "departures", OTHER: "other"}
MANIFEST_NAME = "manifest.json"
#: ``other`` v2 (2026-11-20, the coordinator's review): the arrival roster's tracks are listed too (`ROSTERED_ARRIVAL`).
#: ``departures`` v2 (2026-11-22, the user): sliced from the estimated lift-off, not from the ground flag's turn.
SCHEMAS = {DEPARTURES: "harvest-departures-v2", OTHER: "harvest-other-v2"}
#: The ``why`` of an ``other`` slice of a track the arrival roster lists (module docstring).
ROSTERED_ARRIVAL = "assigned:rostered"
NO_ALTITUDE_VIEW, NEVER_IN_RING, SINGLE_SAMPLE = "no_altitude_view", "never_in_ring", "single_sample_in_ring"
NO_LIFTOFF = "no_liftoff_estimate"
#: Tracks read in one task of the pool.
CHUNK = 1000


def recorded_manifest_path(root: Path, code: str, kind: str) -> Path:
    """Where the roster of ``kind`` of airport ``code`` lives under ``root``."""
    return root / code / DIRECTORIES[kind] / MANIFEST_NAME


def _time_utc(track: dict[str, Any], index: int) -> str:
    """The absolute time of sample ``index`` of a stored track (its start plus the sample's offset, ms)."""
    return _entry_time_utc(track["start_time_utc"], float(track["samples"][index][0]))


def _outliers(track: dict[str, Any], first: int, last: int) -> int:
    return sum(first <= o["index"] <= last for o in track["altitude_filter"]["outliers"])


def _row(source: dict[str, Any], sha: str, track: dict[str, Any], first: int, last: int) -> dict[str, Any]:
    """The fields every roster row holds: the source, its bytes and the inclusive slice."""
    return {"track_key": source["flight_key"], "source_file": source["file"], "source_sha256": sha,
            "source_outcome": source["outcome"], "first_sample_index": first, "last_sample_index": last,
            "callsign": source["callsign"], "icao24": source["icao24"],
            "first_time_utc": _time_utc(track, first), "last_time_utc": _time_utc(track, last),
            "samples": last - first + 1, "altitude_outliers": _outliers(track, first, last)}


def classify_rows(airport: Airport, tracks: Path, rows: Iterable[dict[str, Any]],
                  excluded_by_arrivals: dict[str, str]) -> list[tuple[str, dict[str, Any]]]:
    """``(kind, row)`` for each slice of the source ``rows`` (none of them on the arrival roster), or ``("excluded",
    {track_key, outcome})`` for a track counted out (module docstring). ``excluded_by_arrivals``: an assigned track's
    exclusion outcome in the arrival roster, by its key."""
    out: list[tuple[str, dict[str, Any]]] = []
    for source in rows:
        path = tracks / source["file"]
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        try:
            track = filtered_track(json.loads(raw))
        except NoAltitudeView:
            out.append(("excluded", {"track_key": source["flight_key"], "outcome": NO_ALTITUDE_VIEW}))
            continue
        runs = ring_runs(track["samples"], airport.lat, airport.lon)
        if source["outcome"] == "not_landing":
            assignment = classify_departure(track, airport)
            why_other = f"not_landing:{assignment.outcome}"
        else:
            assignment = None
            # an assigned track off the arrival roster is one of its exclusions, by name
            why_other = (excluded_by_arrivals[source["flight_key"]] if source["outcome"] == "assigned"
                         else source["outcome"])
        if not runs:
            out.append(("excluded", {"track_key": source["flight_key"], "outcome": NEVER_IN_RING}))
            continue
        if assignment is not None and assignment.outcome == "departed":
            first, last = runs[0]
            if first != 0:
                raise ValueError(f"{source['flight_key']}: a departure's first sample is outside the ring")
            elevation_m = airport.runway(assignment.runway).elevation_hae_m   # the departure threshold's, HAE as the samples
            samples = track["samples"][:last + 1]
            try:
                liftoff = estimate_liftoff([s[0] for s in samples], [s[3] - elevation_m for s in samples])
            except NoLiftoff:
                out.append(("excluded", {"track_key": source["flight_key"], "outcome": NO_LIFTOFF}))
                continue
            first = liftoff.first_index
            if last <= first:
                out.append(("excluded", {"track_key": source["flight_key"], "outcome": SINGLE_SAMPLE}))
                continue
            row = _row(source, sha, track, first, last)
            run_first, run_last = assignment.run_indices(len(track["samples"]))
            row |= {"runway": assignment.runway, "straight_run_m": assignment.fit.span_m,
                    "straight_run_samples": [run_first, run_last], "scores_m": dict(assignment.scores),
                    "margin_m": assignment.margin_m,
                    "liftoff_offset_s": round(liftoff.offset_s, 3), "liftoff_method": liftoff.method}
            out.append((DEPARTURES, row))
            continue
        for first, last in runs:
            if last == first:
                out.append(("excluded", {"track_key": source["flight_key"], "outcome": SINGLE_SAMPLE}))
                continue
            out.append((OTHER, _row(source, sha, track, first, last) | {"why": why_other}))
    return out


def _task(job: tuple[Airport, str, list[dict[str, Any]], dict[str, str]]) -> list[tuple[str, dict[str, Any]]]:
    airport, tracks, rows, excluded = job
    return classify_rows(airport, Path(tracks), rows, excluded)


def write_recorded_kind_rosters(airport: Airport, paths: HarvestPaths, out_root: Path, *, cifp_file: Path,
                                pool: Executor) -> dict[str, dict[str, Any]]:
    """Write ``departures/`` and ``other/`` of ``airport`` under ``out_root`` (module docstring) from the harvest
    ``paths`` (its ``tracks/`` and ``arrivals/`` rosters, read only); returns the two manifests by kind. A roster that
    exists is never overwritten."""
    targets = {kind: recorded_manifest_path(out_root, airport.code, kind) for kind in KINDS}
    for path in targets.values():
        if path.exists():
            raise FileExistsError(f"{path} exists; a recorded-kind roster is never overwritten")
    source = read_manifest(paths)
    require_source_timed_manifest(source, path=paths.manifest)
    if source["altitude_datum"] != ALTITUDE_DATUM or source["altitude_source"] != ALTITUDE_SOURCE:
        raise ValueError(f"{paths.manifest}: altitude {source['altitude_source']!r} {source['altitude_datum']!r}, "
                         f"not {ALTITUDE_SOURCE!r} {ALTITUDE_DATUM!r}: the screen and the ring read HAE samples")
    arrivals = read_arrival_manifest(paths)
    excluded_by_arrivals = {row["flight_key"]: f"assigned:{row['outcome']}" for row in arrivals["excluded"]}
    excluded_by_arrivals |= {row["flight_key"]: ROSTERED_ARRIVAL for row in arrivals["records"]}
    rows = source["records"]
    jobs = [(airport, str(paths.tracks), rows[i:i + CHUNK], excluded_by_arrivals) for i in range(0, len(rows), CHUNK)]
    found = [item for chunk in pool.map(_task, jobs) for item in chunk]
    by_kind = {kind: [row for k, row in found if k == kind] for kind in KINDS}
    excluded = [row for k, row in found if k == "excluded"]
    for kind, items in by_kind.items():
        slices = [(row["track_key"], row["first_sample_index"]) for row in items]
        if len(set(slices)) != len(slices):
            raise ValueError(f"{airport.code}: a {kind} slice is listed twice")
    common = {
        "airport": airport.code,
        "source_manifest": repo_relative(paths.manifest), "source_manifest_sha256": file_sha256(paths.manifest),
        "arrival_manifest": repo_relative(arrival_manifest_path(paths)),
        "arrival_manifest_sha256": file_sha256(arrival_manifest_path(paths)),
        "entry_radius_km": ENTRY_RADIUS_KM, "hysteresis_samples": ENTRY_HYSTERESIS_SAMPLES,
        "altitude_source": source["altitude_source"], "altitude_datum": source["altitude_datum"],
        "altitude_filter": {"schema_version": FILTER_SCHEMA_VERSION, "policy": DEFAULT_POLICY.to_dict()},
        "excluded_counts": _counts(row["outcome"] for row in excluded),
        "excluded": excluded,
    }
    departures = by_kind[DEPARTURES]
    manifests = {
        DEPARTURES: {"schema_version": SCHEMAS[DEPARTURES], **common,
                     "counts": {"rows": len(departures), "by_runway": _counts(row["runway"] for row in departures)},
                     "runway_targets": {ident: runway_target(airport.runway(ident))
                                        for ident in sorted({row["runway"] for row in departures})},
                     "records": departures},
        OTHER: {"schema_version": SCHEMAS[OTHER], **common,
                "counts": {"rows": len(by_kind[OTHER]), "by_why": _counts(row["why"] for row in by_kind[OTHER])},
                "airport_hae_minus_msl_m": airport_hae_minus_msl_m(airport, cifp_file=cifp_file),
                "records": by_kind[OTHER]},
    }
    for kind, manifest in manifests.items():
        targets[kind].parent.mkdir(parents=True, exist_ok=True)
        staged = targets[kind].with_suffix(".json.tmp")
        staged.write_text(json.dumps(manifest, indent=1, allow_nan=False), encoding="utf-8")
        staged.replace(targets[kind])
    return manifests


def _counts(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def read_recorded_manifest(path: Path, kind: str) -> dict[str, Any]:
    """The roster of ``kind`` at ``path``, at its schema only."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest["schema_version"] != SCHEMAS[kind]:
        raise ValueError(f"{path} has schema {manifest['schema_version']!r}, not {SCHEMAS[kind]!r}")
    return manifest


def load_recorded_flights(path: Path, kind: str, *, include: set[tuple[str, int]] | None = None
                          ) -> list[dict[str, Any]]:
    """The slices of the roster of ``kind`` at ``path`` (module docstring), each verified against its source bytes and
    handed on as the altitude filter's view: ``kind``, ``track_key``, ``callsign``, ``icao24``, ``runway`` (a
    departure's; None for ``other``), ``first_time_utc`` (the slice's first sample: a departure's first sample at or
    after its lift-off, an ``other`` run's entry), a departure's ``liftoff_offset_s`` (its lift-off from that first
    sample, s, at most 0), ``waypoints`` ``[t from the first sample, lon, lat, alt HAE]``, ``altitude_source`` and
    the datum offset's source: a departure's ``runway_target``, an ``other`` slice's ``airport_hae_minus_msl_m``.
    ``include``: only the slices ``(track_key, first_sample_index)`` named (a caller that chose them from the roster's
    metadata, e.g. by day, opens no other track); each must be listed."""
    manifest = read_recorded_manifest(path, kind)
    source_manifest = REPO_ROOT / manifest["source_manifest"]
    if file_sha256(source_manifest) != manifest["source_manifest_sha256"]:
        raise ValueError(f"{path}: its source roster {source_manifest} changed; write the rosters again")
    tracks = source_manifest.parent
    flights = []
    listed = set()
    for row in manifest["records"]:
        name = (row["track_key"], row["first_sample_index"])
        listed.add(name)
        if include is not None and name not in include:
            continue
        raw = (tracks / row["source_file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"{path}: source track {row['source_file']} changed; write the rosters again")
        track = filtered_track(json.loads(raw))
        first, last = row["first_sample_index"], row["last_sample_index"]
        rows = track["samples"][first:last + 1]
        t0 = rows[0][0]
        flight = {"kind": kind, "track_key": row["track_key"], "airport": manifest["airport"],
                  "callsign": row["callsign"], "icao24": row["icao24"],
                  "runway": row["runway"] if kind == DEPARTURES else None,
                  "first_time_utc": row["first_time_utc"],
                  "waypoints": [[s[0] - t0, s[1], s[2], s[3]] for s in rows],
                  "altitude_source": manifest["altitude_source"]}
        if kind == DEPARTURES:
            flight |= {"runway_target": manifest["runway_targets"][row["runway"]],
                       "liftoff_offset_s": row["liftoff_offset_s"]}
        else:
            flight |= {"airport_hae_minus_msl_m": manifest["airport_hae_minus_msl_m"], "why": row["why"]}
        flights.append(flight)
    if include is not None and include - listed:
        raise ValueError(f"{path} does not roster the slice {min(include - listed)}")
    return flights


def main(argv: list[str] | None = None) -> int:
    from trajectory_data_process.departure_audit import DEFAULT_CIFP, DEFAULT_CONFIG, default_airports
    from trajectory_data_process.harvest.airports import load_airport

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--out-root", type=Path, required=True, help="the root of the rosters (never a harvest root)")
    parser.add_argument("--airport", action="append", help="an airport (default: every airport of both roots)")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    airports = default_airports()
    if args.airport:
        airports = {code: airports[code] for code in args.airport}
    if any(args.out_root.resolve() == root.resolve() for root in airports.values()):
        raise SystemExit(f"{args.out_root} is a harvest root; the rosters of the recorded kinds go elsewhere")
    with ProcessPoolExecutor(args.jobs) as pool:
        for code, root in airports.items():
            airport = load_airport(code, config_file=DEFAULT_CONFIG, cifp_file=DEFAULT_CIFP)
            manifests = write_recorded_kind_rosters(airport, HarvestPaths(root, code), args.out_root,
                                                    cifp_file=DEFAULT_CIFP, pool=pool)
            print(code, {kind: m["counts"] for kind, m in manifests.items()},
                  manifests[DEPARTURES]["excluded_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
