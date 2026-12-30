"""Instruction labeller, the check by eye: draw a seeded sample of SELECT flights with their instruction sequences.

Half of the flights are straight-in, half vectored; the pages go into ``figures/`` of the artefact directory. The val
days are read once, in the stage's validation readout, never here.

Each page: the plan view with the heading words (relative to the runway's course), the go-arounds and the capture, the
altitude against distance flown with the altitude and angle words and their tubes, the ground speed against time with
the speed words. An ``index.csv`` lists the pages for a verdict column.

    python learning/run_ts.py instruction_figures --dir outputs/learning/POOLED/instruction_language/<name> --count 24

Design: outline.md (D85).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from labeller.artefact import load_candidates, load_signals, load_spec, load_winds
from labeller.figures import draw_flight
from labeller.decoy_roster import load_decoys
from labeller.read import read_flight
from vocabulary.records import Refused
from labeller.readout import STRATA, stratum
from vocabulary.words import Words
from data_roots import repo_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24, help="pages, half per stratum")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    directory = repo_path(args.dir)
    out = directory / "figures"
    if out.exists():
        parser.error(f"{out} exists; an instruction artefact is never overwritten")
    if args.count % 2:
        parser.error("--count draws half per stratum: give an even number")
    spec = load_spec(directory)
    words = Words(spec)
    geometries = load_candidates(directory)
    flights = load_signals(directory, "select")
    rng = np.random.default_rng(args.seed)
    wanted = {stratum: args.count // 2 for stratum in STRATA}
    chosen = []
    winds, decoys = load_winds(directory, spec), load_decoys(directory, spec)
    for index in rng.permutation(len(flights)):
        flight = flights[int(index)]
        try:
            reading = read_flight(flight, geometries[flight.airport], spec, words, wind=winds.of(flight.airport),
                                  decoys=decoys.of(flight.dataset_id))
        except Refused:
            continue
        kind = stratum(reading)
        if wanted[kind]:
            wanted[kind] -= 1
            chosen.append((kind, flight, reading))
        if not any(wanted.values()):
            break
    out.mkdir()
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "dataset_id", "stratum", "verdict (对 / 漏读 / 误读)", "note"])
        for page, (kind, flight, reading) in enumerate(chosen):
            name = f"{page:02d}_{kind}_{flight.dataset_id.replace(':', '_')}.png"
            draw_flight(flight, reading, geometries[flight.airport], spec, out / name, winds.of(flight.airport))
            writer.writerow([name, flight.dataset_id, kind, "", ""])
    print(f"wrote {len(chosen)} pages to {out} (seed {args.seed}; short strata: "
          f"{ {s: n for s, n in wanted.items() if n} or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
