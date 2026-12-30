"""Write the Training sets of stage B: flights of one free-generation readout of the prior, for the frontend.

For each airport, a set of the flights of one free-generation readout (`prior_free_generation`) that the frontend's
Training view reads: each flight's observed track and open-loop instruction sequence (the payload of stage A's Training
sets), and every instruction sequence the prior drew, flown again here. For each sequence: its words and the probability
of each in the distribution it was drawn from (the readout's), its flown track and attitude, its outcome with the
crossing and decision-altitude check, the probability of "go-around" and, at each row, the words the procedure masks
blocked.

WHO. ``--per-airport`` flights of each airport of the readout, drawn at random with ``--seed``, every sample of each.

CHECKED, NOT TRUSTED. Each instruction sequence is flown again through the start of a closed loop (`autopilot.start`)
with its own words, and must give the readout's states on every 2 s row (within the executor conformance's bound) and
its outcome, timeout and go-arounds. The executor spec opens for the artefact
(`open_closed_loop`); no conformance check runs here. The readout's prior opens as every runner of the prior opens it
(`checkpoint.open_prior`: today's artefact identity, its procedure masks on today's procedure data) and must be the
checkpoint and identity the readout records. A readout of the val days is exported only when it is the one that the
prior's claim of its val read names: the base model's one validation readout.

THE CLOSED-LOOP SENTENCE of each flight (its labelled instruction sequence) at the prior's Δ, with its head (the
observed track, the open-loop sentence), is the payload of stage A's Training sets, built and flown again by stage A's
code (`training_sets.split_flights`; the prior's runner imports from `autopilot/` only what the closed loop's public
interface lists): checked against its stored states and outcome, on any split.

WRITES a set ``<root>/<airport>/training/<set-id>/sample.json`` and its entry in
``<root>/<airport>/training/index_prior_v3.json`` (`prior.training_files`); refused when the set exists. Beside them the
airport's procedure file (`campaign.training_procedure`: each candidate's region, OCS floor, DA and entry point), written
where there is none and refused where it holds another. Every airport is built before any is written. From a clean tree (the set records the commit) unless ``--smoke``.

    python learning/run_ts.py prior_training_export --readout <a prior_free_generation directory> --set-id <id> \\
        --name "<name>" --per-airport 10

A set names no speed readout.

Design: prior.md §12 (D106, D119, D127); vocabulary.md (D67, D69, D73, D86); outline.md §6 (D55, D85).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ts_transformer.campaign.prior_training_sets import (
    build_airport, cohort_block, index_entry, model_block, sample_of, source_block,
)
from ts_transformer.campaign.training_procedure import procedure_text, require_procedure, write_procedure
from labeller.closed_loop import open_closed_loop
from ts_transformer.campaign.free_generation import read_sentences
from ts_transformer.campaign.training_sets import candidate_hae_minus_msl_m
from labeller import training_files as stage_a_files
from io_utils import file_sha256
from ts_transformer.prior import training_files as files
from ts_transformer.prior.checkpoint import (
    CLAIM_SPENT_BY,
    holds_written_claim,
    open_prior,
    readable_identity,
    trained_settings,
    written_claim,
)
from vocabulary.masks.procedure import PROCEDURE_MASKS
from labeller.procedure import airport_finals
from data_roots import PUBLISHED_AIRPORTS_ROOT
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative, this_checkout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--readout", type=Path, required=True, help="a prior_free_generation directory")
    parser.add_argument("--set-id", required=True)
    stage_a_files.add_set_name_argument(parser)
    parser.add_argument("--root", type=Path, default=PUBLISHED_AIRPORTS_ROOT)
    parser.add_argument("--airports", nargs="+", default=None, help="default: every airport of the readout")
    parser.add_argument("--per-airport", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337, help="the draw of each airport's flights from the readout")
    parser.add_argument("--device", default="cpu", help="the executor's device when the sentences are flown again")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; a Training set is exported from a commit")
    readout_dir = args.readout if args.readout.is_absolute() else REPO_ROOT / args.readout
    if not (readout_dir / CLAIM_SPENT_BY).exists():          # before any of its files is read
        parser.error(f"{readout_dir} holds no {CLAIM_SPENT_BY}: a readout that stopped before it was written; only a "
                     f"written readout is exported")
    readout, stored = read_sentences(readout_dir)
    # the readout's paths as this checkout reads them (a readout run in the main checkout, exported from a worktree)
    readout = {**readout, **{key: str(this_checkout(readout[key])) for key in ("instructions", "executor", "prior")}}
    if readout["smoke"] and not args.smoke:
        parser.error(f"{readout_dir} is a smoke readout: only a --smoke set is made from it")
    readout_airports = sorted({s.row["airport"] for s in stored})
    airports = args.airports or readout_airports
    unknown = sorted(set(airports) - set(readout_airports))
    if unknown:
        parser.error(f"airports {unknown} are not in the readout ({readout_airports})")
    instructions, executor = Path(readout["instructions"]), Path(readout["executor"])
    interval = float(readout["row_interval_s"])
    params, opened, words = open_closed_loop(instructions, executor)
    prior_dir = Path(readout["prior"])
    prior = open_prior(prior_dir, instructions)        # today's identity and procedure masks
    geometries = prior.geometries
    if (readable_identity(prior.checkpoint.identity) != readout["identity"] or prior.interval_s != interval
            or file_sha256(prior_dir / "checkpoint.pt") != readout["checkpoint_sha256"]
            or readout["procedure_masks"] != PROCEDURE_MASKS):
        raise SystemExit(f"{readout_dir}: not said by {prior_dir}'s checkpoint on this artefact's identity under "
                         f"{PROCEDURE_MASKS} (its data or its prior changed since the readout)")
    claim = None
    if readout["split"] == "val":           # the base's one validation readout, and only it
        if not holds_written_claim(prior_dir, files.CLAIM_READER, readout_dir):
            raise SystemExit(f"{readout_dir}: a readout of the val days that {prior_dir}'s written claim of its val "
                             f"read does not name ({written_claim(prior_dir, files.CLAIM_READER)}); only the base's one "
                             f"validation readout is exported (D85, D119)")
        claim = {"reader": files.CLAIM_READER, "prior": repo_relative(prior_dir),
                 "readout": repo_relative(readout_dir)}
    signals_record = json.loads((instructions / "signals.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    existing = {airport: files.FILES.read_index(args.root / airport / "training", airport, args.set_id)
                for airport in airports}
    model = model_block(readout, repo_relative(prior_dir), trained_settings(prior.config))
    source = source_block(repo_relative(readout_dir), readout, words, opened, git, smoke=args.smoke, device=args.device,
                          claim=claim)
    built = {}
    for airport in airports:
        flights, geometry, changed = build_airport(airport, readout, stored, params, words,
                                                   per_airport=args.per_airport, seed=args.seed,
                                                   device=torch.device(args.device))
        hae = candidate_hae_minus_msl_m(signals_record["runway_ends_from"], geometry)
        cohort = cohort_block(readout, len(flights), args.per_airport, args.seed,
                              len({s.index for s in stored if s.row["airport"] == airport}), changed)
        sample = sample_of(args.set_id, geometry, hae, source, model, cohort, words, params.cycle_s, flights)
        entry = index_entry(args.set_id, args.name, sample)
        built[airport] = (entry, stage_a_files.serialise(sample), procedure_text(airport_finals(geometries[airport])))
        print(f"{airport}: {len(flights)} flights, {entry['sentences']} sentences, "
              f"{len(built[airport][1]) / 1e6:.1f} MB, {time.perf_counter() - started:.0f}s", flush=True)
    for airport, (entry, _, procedure) in built.items():          # every airport writable before any is written
        files.FILES.require_writable(args.root / airport / "training", airport, entry, existing[airport])
        require_procedure(args.root / airport / "training", procedure)
    for airport, (entry, text, procedure) in built.items():
        print(f"→ {write_procedure(args.root / airport / 'training', procedure)}")
        out = files.FILES.write_set(args.root / airport / "training", airport, entry, text, existing[airport])
        print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
