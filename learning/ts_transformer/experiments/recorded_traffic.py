"""Write the recorded-traffic artefact (`labeller.recorded_traffic`, `ts-recorded-traffic-v2`) of one instruction
artefact: its airports' departures and other tracks (the rosters of `trajectory_data_process.harvest.recorded_kinds`)
on its row grid, dealt to its splits by their day, test days sealed (C32). Design:
`docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`, S4.

The rosters must have been written against the arrival rosters the instruction artefact recorded (their SHA-256). The
``other`` roster lists the arrival roster's tracks too (``why`` `ROSTERED_ARRIVAL`): a slice of an arrival the
instruction artefact holds is left out (`artefact_arrival`, counted ``artefact_arrival``), a slice of one it does not
hold (refused by the labeller, or not labelled) is kept as ``other`` traffic, so that an arrival of the instruction
artefact is never recorded traffic (design §2, "Kinds"). Any other slice of one of its flights is refused by name. A track is opened only when its day (from the roster's metadata) is of a split the artefact holds; the others are
counted by reason, never read.

    python learning/run_ts.py recorded_traffic --artefact <instruction artefact> --rosters <roster root> --out <new dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from data_roots import repo_relative
from labeller.artefact import artefact_splits, load_candidates
from labeller.recorded_traffic import (
    FEWER_ROWS, OTHER_SPLIT, OUTSIDE_SPLIT, SEALED, NotThisArtefact, RecordedTrack, day_of, day_time_utc,
    recorded_track, track_split, write_recorded_traffic,
)
from scenes.day_split import SealedDay
from trajectory_data_process.harvest.recorded_kinds import (
    KINDS, OTHER, ROSTERED_ARRIVAL, load_recorded_flights, read_recorded_manifest, recorded_manifest_path,
)
from vocabulary.airport import AirportGeometry

#: Slices read in one task of the pool.
CHUNK = 2000
#: Why a slice of the instruction artefact's own arrival is left out (`artefact_arrival`).
ARTEFACT_ARRIVAL = "artefact_arrival"


def artefact_arrival(kind: str, row: dict[str, Any], artefact_flights: set[str]) -> bool:
    """Whether the roster ``row`` of ``kind`` is a slice of an arrival of the instruction artefact (its flight keys
    ``artefact_flights``), which is never recorded traffic (module docstring). Only an ``other`` slice of a rostered
    arrival may be one; any other slice of an artefact flight is refused by name."""
    if row["track_key"] not in artefact_flights:
        return False
    if kind != OTHER or row["why"] != ROSTERED_ARRIVAL:
        raise SystemExit(f"{row['track_key']} is an arrival of the instruction artefact, never a {kind} slice "
                         f"other than a rostered arrival's")
    return True


def _task(job: tuple[str, str, list[tuple[str, int]], dict[str, Any]]) -> tuple[list[RecordedTrack], int]:
    path, kind, names, geometry = job
    shape = AirportGeometry.from_dict(geometry)
    tracks = [recorded_track(f, shape) for f in load_recorded_flights(Path(path), kind, include=set(names))]
    return [t for t in tracks if t is not None], sum(t is None for t in tracks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--artefact", type=Path, required=True, help="the instruction artefact it belongs to")
    parser.add_argument("--rosters", type=Path, required=True, help="the root of the recorded-kind rosters")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a recorded-traffic artefact is never overwritten")
    signals_record = json.loads((args.artefact / "signals.json").read_text(encoding="utf-8"))
    held = artefact_splits(args.artefact)
    geometries = load_candidates(args.artefact)
    arrival_sha = {source["airport"]: source["arrival_manifest_sha256"] for source in signals_record["sources"]}
    artefact_flights = {meta["dataset_id"].partition(":")[2] for split in held
                        for meta in signals_record["splits"][split]["flights"]}
    jobs, rosters, out_counts = [], {}, Counter()
    for code in sorted(geometries):
        for kind in KINDS:
            path = recorded_manifest_path(args.rosters, code, kind)
            manifest = read_recorded_manifest(path, kind)
            if manifest["arrival_manifest_sha256"] != arrival_sha[code]:
                raise SystemExit(f"{path} was written against another arrival roster than {args.artefact} read for "
                                 f"{code}: write the rosters again from the harvest the artefact was built from")
            rosters.setdefault(code, {})[kind] = {"path": repo_relative(path), "sha256": _sha(path),
                                                  "rows": len(manifest["records"])}
            names = []
            for row in manifest["records"]:
                if artefact_arrival(kind, row, artefact_flights):
                    out_counts[f"{code} {kind} {ARTEFACT_ARRIVAL}"] += 1
                    continue
                try:
                    track_split(signals_record, day_of(day_time_utc(kind, row)))
                except SealedDay:
                    out_counts[f"{code} {kind} {SEALED}"] += 1
                    continue
                except NotThisArtefact:
                    out_counts[f"{code} {kind} {OTHER_SPLIT}"] += 1
                    continue
                except KeyError:
                    out_counts[f"{code} {kind} {OUTSIDE_SPLIT}"] += 1
                    continue
                names.append((row["track_key"], row["first_sample_index"]))
            jobs += [(str(path), kind, names[i:i + CHUNK], geometries[code].to_dict())
                     for i in range(0, len(names), CHUNK)]
    tracks: dict[str, list[RecordedTrack]] = {split: [] for split in held}
    with ProcessPoolExecutor(args.workers) as pool:
        for (path, kind, names, geometry), (found, short) in zip(jobs, pool.map(_task, jobs)):
            out_counts[f"{geometry['code']} {kind} {FEWER_ROWS}"] += short
            for track in found:
                tracks[track_split(signals_record, day_of(track.day_time_utc))].append(track)
    for split in tracks:
        tracks[split].sort(key=lambda t: (t.airport, t.row0_utc, t.key))
    counts = {split: dict(sorted(Counter(f"{t.airport} {t.kind}" for t in items).items()))
              for split, items in tracks.items()}
    write_recorded_traffic(args.out, args.artefact, tracks, {
        "instruction_artefact": repo_relative(args.artefact), "rosters": rosters,
        "counts": counts, "counted_out": dict(sorted(out_counts.items()))})
    print(json.dumps({"counts": counts, "counted_out": dict(sorted(out_counts.items()))}, indent=1))
    return 0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
