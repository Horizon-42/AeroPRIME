"""Judge a free-generation readout again, with the flown speed read as a ground speed corrected by the METAR headwind.

The executor (Tier-2) flies without wind, so the speed that it flies is a ground speed. The runner judges the readout
again from its stored instruction sequences (sentences); it never generates them again.

Every sentence of the readout is flown again from its start with its own instructions, and must give its stored states
and outcome (`campaign.wind_regrade`). The landing judge then judges its approach crossing with the METAR table of the
airport (`judge.CrossingWind`). The readout is not changed. A val readout is read only when it is the one that the
prior's written claim of its val read names, as the Training export reads it. Writes into ``--out`` (new):
``config.json``, ``rows.jsonl`` (one row for each sentence) and ``summary.json`` (`wind_regrade.tally`, by the sides of
the prior's selection, airport and stratum).

    python learning/run_ts.py prior_wind_regrade --readout <a prior_free_generation directory> --out <a new directory>

Design: outline.md (D85); vocabulary.md (D69, D73).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evaluation.cli import DEFAULT_METAR_ROOT
from judge.wind import load_wind_tables
from labeller.closed_loop import open_closed_loop
from ts_transformer.campaign.free_generation import read_sentences
from ts_transformer.campaign.wind_regrade import regrade, tally
from labeller.artefact import closed_loop_sentences, load_signals, load_spec
from labeller.faults import faulty_flights
from io_utils import utc_now, write_json_atomic
from ts_transformer.prior import training_files as files
from ts_transformer.prior.checkpoint import CLAIM_SPENT_BY, holds_written_claim, written_claim
from ts_transformer.prior.selection import side
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative, this_checkout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--readout", type=Path, required=True, help="a prior_free_generation directory")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--metar-root", type=Path, default=DEFAULT_METAR_ROOT, help="<ICAO>/*.csv ASOS wind archives")
    parser.add_argument("--chunk", type=int, default=200, help="flights flown again in one loop")
    parser.add_argument("--device", default="cpu", help="the executor's device")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    readout_dir, out = (p if p.is_absolute() else REPO_ROOT / p for p in (args.readout, args.out))
    if args.chunk < 1:
        parser.error("--chunk is at least 1")
    if out.exists():
        parser.error(f"{out} exists; a regrade is written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; a regrade is run from a commit")
    if not (readout_dir / CLAIM_SPENT_BY).exists():
        parser.error(f"{readout_dir} holds no {CLAIM_SPENT_BY}: only a written readout is judged again")
    readout, stored = read_sentences(readout_dir)
    readout = {**readout, **{key: str(this_checkout(readout[key])) for key in ("instructions", "executor", "prior")}}
    if readout["smoke"] and not args.smoke:
        parser.error(f"{readout_dir} is a smoke readout: only a --smoke regrade is made from it")
    instructions, executor, prior_dir = (Path(readout[key]) for key in ("instructions", "executor", "prior"))
    split, interval = readout["split"], float(readout["row_interval_s"])
    if split == "val" and not holds_written_claim(prior_dir, files.CLAIM_READER, readout_dir):
        raise SystemExit(f"{readout_dir}: a readout of the val days that {prior_dir}'s written claim of its val read "
                         f"does not name ({written_claim(prior_dir, files.CLAIM_READER)}) (D85)")
    tables = load_wind_tables(args.metar_root)
    airports = sorted({s.row["airport"] for s in stored})
    missing = sorted(set(airports) - set(tables))
    if missing:
        parser.error(f"no METAR table under {args.metar_root} for {missing}")
    _, _, words = open_closed_loop(instructions, executor)
    sentences = closed_loop_sentences(instructions, split, interval, load_spec(instructions))
    signals = load_signals(instructions, split)
    device = torch.device(args.device)

    rows = []
    for sample in sorted({s.sample for s in stored}):
        one = [s for s in stored if s.sample == sample]
        for begin in range(0, len(one), args.chunk):
            rows += regrade(instructions, executor, split, interval, sentences, one[begin: begin + args.chunk], signals,
                            tables, words, device=device)
            print(f"sample {sample}: {begin + len(one[begin: begin + args.chunk])} of {len(one)}", flush=True)
    faulty = faulty_flights(instructions, split)
    sides = {r["index"]: side(readout["selection"], sentences[r["index"]].withheld.outcome, r["index"] in faulty)
             for r in rows}
    summary = tally(rows, sides)

    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": "ts-prior-wind-regrade-v1", "written_utc": utc_now(), "readout": repo_relative(readout_dir),
        "prior": repo_relative(prior_dir), "split": split, "selection": readout["selection"],
        "metar_root": repo_relative(args.metar_root), "git": git, "smoke": args.smoke,
        "device": str(device), "chunk": args.chunk,
        "rule": "the flown speed read as a ground speed: judged plus the METAR headwind at the crossing's UTC "
                "(evaluation ground_speed_wind); with no report within the evaluation's age limit, as it is"})
    with open(out / "rows.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    write_json_atomic(out / "summary.json", summary)
    print(json.dumps({"out": str(out), "sentences": len(rows), **{
        side_name: [cells["all"]["all"]["landed_share"], cells["all"]["all"]["landed_share_wind"]]
        for side_name, cells in summary.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
