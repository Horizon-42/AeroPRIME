"""Write the Training sets of stage A: train and select flights with their labelled instructions, for the frontend.

For each airport, a set of train and select flights that the frontend's Training view reads: the observed track, the
open-loop instruction sequence on the 2 s rows, and at Δ = 2, 4, 8 s the closed-loop sentence (the labelled instruction
sequence, each correction word marked) with its flown states, the landing judge's outcome and the decision-altitude
check, each flown again here; the attitudes; the envelopes of every word (the views compute none).

WHO (no formal replay row is read). Of each split (`training_files.SPLITS`: train and select; `split_flights` takes
any split, val included, for a readout that a plan makes), per airport, ``--per-stratum``
straight-in and as many vectored flights, in a permutation seeded by ``--seed`` of the flights with a closed-loop sentence
at every Δ (`choose`), each one's stratum the sentence file's and its kind whether its sentence has a go-around.

CHECKED, NOT TRUSTED. Every flight is read again by the labeller and must give its stored sentence (words and runway);
every closed-loop sentence is flown again here from its first predicted step (`training_flights`, the setup the live
executor shares, after the start's refusals; `replay.fly_batch`) and is checked against its stored states on every 2 s
row and its stored outcome: a flight that today's executor flies farther than `STORED_SENTENCE_BOUND_M` from them or to
another outcome is left out and named in the cohort (``changedByExecutor``; the set holds what today's executor flies,
D305), and each split's count is the flights kept. The executor spec opens for the artefact
(`closed_loop.open_closed_loop`); no conformance check runs here. One split's chosen flights, from their head to
each Δ's closed-loop sentence flown again, are `split_flights`: the Training export of the prior calls it with its own
Δ.

WRITES a set ``<root>/<airport>/training/<set-id>/sample.json`` and its entry in ``<root>/<airport>/training/index_v5.json``
(`training_files`), never the instruction-v3 view's ``training/index.json``; refused when the set exists. Every airport
is built before any is written. From a clean tree (the set records the commit).

    python learning/run_ts.py training_export \\
        --instructions outputs/learning/POOLED/instruction_language/v9_20261004 \\
        --executor outputs/learning/POOLED/executor/v14_20261004 --set-id closed_loop_v9_20261004 \\
        --name "<the set's name>"

Design: vocabulary.md §12.1 (D70, D73, D74, D86, D305); outline.md §6.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ts_transformer.campaign.training_sets import (
    STRATA, build_airport, candidate_hae_minus_msl_m, index_entry, sample_of,
)
from labeller import closed_loop
from labeller import training_files as files
from data_roots import PUBLISHED_AIRPORTS_ROOT
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True, help="the executor spec directory")
    parser.add_argument("--set-id", required=True)
    files.add_set_name_argument(parser)
    parser.add_argument("--root", type=Path, default=PUBLISHED_AIRPORTS_ROOT)
    parser.add_argument("--airports", nargs="+", default=None, help="default: every airport of the artefact")
    parser.add_argument("--per-stratum", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    instructions = args.instructions if args.instructions.is_absolute() else REPO_ROOT / args.instructions
    executor = args.executor if args.executor.is_absolute() else REPO_ROOT / args.executor
    git = git_state()
    if git["dirty"]:
        parser.error("the tree has uncommitted changes; a Training set is exported from a commit")
    params, record, words = closed_loop.open_closed_loop(instructions, executor)
    spec = words.spec
    signals_record = json.loads((instructions / "signals.json").read_text(encoding="utf-8"))
    airports = args.airports or sorted({source["airport"] for source in signals_record["sources"]})
    started = time.perf_counter()
    existing = {airport: files.FILES.read_index(args.root / airport / "training", airport, args.set_id)
                for airport in airports}
    built = {}
    for airport in airports:
        payload = build_airport(airport, instructions, params, words, per_stratum=args.per_stratum,
                                seed=args.seed, device=torch.device(args.device))
        geometry, count = payload["geometry"], len(payload["flights"])
        hae = candidate_hae_minus_msl_m(signals_record["runway_ends_from"], geometry)
        # each split's flights kept: ``perStratum`` of each stratum, less those today's executor flies otherwise (D305)
        cohort = {"splits": payload["counts"], "perStratum": args.per_stratum,
                  "strata": list(STRATA), "seed": args.seed,
                  "drawnFrom": "a seeded permutation, per split and stratum, of the flights with a closed-loop sentence "
                               "at every row interval",
                  "changedByExecutor": [c.to_json() for c in payload["changed"]]}
        source = {"instructions": repo_relative(instructions), "executor": repo_relative(executor),
                  "specSha256": spec.sha256, "executorSpecSha256": record["sha256"], "git": git}
        sample = sample_of(args.set_id, geometry, hae, source, cohort, words, params.cycle_s, payload["flights"])
        entry = index_entry(args.set_id, args.name, sample)
        built[airport] = (entry, files.serialise(sample))
        print(f"{airport}: {count} flights, {len(built[airport][1]) / 1e6:.1f} MB, {time.perf_counter() - started:.0f}s",
              flush=True)
    for airport, (entry, _) in built.items():          # every airport writable before any is written
        files.FILES.require_writable(args.root / airport / "training", airport, entry, existing[airport])
    for airport, (entry, text) in built.items():
        out = files.FILES.write_set(args.root / airport / "training", airport, entry, text, existing[airport])
        print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
