"""Render a sample of an airport's harvested arrivals as the viewer's observed layer: ``--per-airport`` assigned
flights of each airport, drawn with ``--seed`` from those whose track file is present, in place of the full
``trajectories.czml`` (the release snapshot holds the sample, 2026-11-17). The sample's size, its population and
its seed are printed and written beside the CZML as ``sample.json``; a full render (the harvest) writes no such file.

    ./py -m trajectory_data_process.harvest.czml_sample KMSY KRDU --per-airport 200
"""
from __future__ import annotations

import argparse
import json
import random

from data_roots import HARVEST_ROOT, HELD_OUT_HARVEST_ROOT
from trajectory_data_process.harvest.czml import render_observed_czml
from trajectory_data_process.harvest.store import HarvestPaths, read_manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("airports", nargs="+", help="ICAO codes; KAUS is read from the held-out harvest")
    parser.add_argument("--per-airport", type=int, default=200, help="flights drawn from each airport (at least 1)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.per_airport < 1:
        parser.error("--per-airport: at least 1")
    for code in args.airports:
        root = HELD_OUT_HARVEST_ROOT if (HELD_OUT_HARVEST_ROOT / code).is_dir() else HARVEST_ROOT
        paths = HarvestPaths(root=root, code=code)
        assigned = [row for row in read_manifest(paths)["records"] if row["outcome"] == "assigned"]
        present = sorted((row for row in assigned if (paths.tracks / row["file"]).exists()),
                         key=lambda row: row["flight_key"])
        drawn = random.Random(args.seed).sample(present, min(args.per_airport, len(present)))
        rendered = render_observed_czml(paths, rows=drawn)
        sample = {"per_airport": args.per_airport, "seed": args.seed, "drawn": rendered.flights,
                  "assigned": len(assigned), "with_track": len(present)}
        (rendered.combined_czml.parent / "sample.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")
        print(f"{code}: rendered a sample of {rendered.flights} of {len(assigned)} assigned flights "
              f"({len(present)} with their track here, seed {args.seed}) -> {rendered.combined_czml}")


if __name__ == "__main__":
    main()
