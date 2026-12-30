"""Train one prior (Tier-1): a run on the train days of every airport, or one fold of the cross-validation.

With ``--held-out`` the run is one fold of the leave-one-airport-out cross-validation. Training stops on the select
days of its training airports.

The runner reads the artefact of labelled instruction sequences (sentences) through the vocabulary's public interface
at one row interval (``--row-interval-s``), with the artefact's executor spec (``--executor``) opened for it
(`ts_transformer.autopilot.closed_loop.open_closed_loop`; the conformance checks run at the campaign's start). It never reads the
validation days. Before training it checks the memory at the formal size: the largest batches, one forward and backward
pass each on the device. It refuses a run that would not fit (``memory.json``).

``--memory-check-only`` stops after the check (it writes ``config.json`` and ``memory.json``): the check at the formal
size before a formal run, from any tree.

``--lr-range-steps N``: instead of training, the learning-rate range test of this run's model
and data (`train.learning_rate_range`, from ``--lr-range-low`` to ``--lr-range-high`` over N steps, the run's seed and
batches) and its choice (`train.range_choice`), written to ``lr_range.json`` beside ``config.json`` and ``memory.json``.

``--gate`` (a campaign's step started early, `prior_campaign`): the data of the run are made, then the
run waits for its turn (`campaign.gate.wait_for_turn`) before it uses the device or writes a file.

Writes into ``--out`` (a new directory, never over an existing one; a clean tree unless ``--sample``, a SMOKE option
that trains on a random sample of N sentences of each airport and split, seed 1337, and says so in
``config.json``): ``checkpoint.pt`` (`prior.checkpoint`, with the identity of the data), ``config.json``,
``memory.json``, ``history.json`` (every epoch), ``procedure_masks.json`` (the set of procedure masks it speaks under,
the checkpoint's sha256, the digests of the CIFP procedure documents) and, for a fold, ``held_out.json`` (the per-step
loss on the select days of the held-out airport: the fold's score).

    python learning/run_ts.py prior_train --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --row-interval-s 2 --executor outputs/learning/POOLED/executor/<spec> \\
        --variant full --selection landed --out <a new directory> [--held-out KSJC] [--sample 200]

Design: prior.md §5, §8, §12 (D31, D39, D40); vocabulary.md (D69, D73); outline.md (D55, D85).
"""

from __future__ import annotations

import argparse
import json
import resource
from dataclasses import fields
from pathlib import Path

import torch

from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from ts_transformer.autopilot.closed_loop import open_closed_loop
from labeller.artefact import load_candidates
from io_utils import file_sha256, utc_now, write_json_atomic
from ts_transformer.campaign.gate import wait_for_turn
from ts_transformer.prior.batch import VARIANTS
from ts_transformer.prior.checkpoint import CHECKPOINT_SCHEMA, save_checkpoint
from ts_transformer.prior.model import Prior, PriorConfig
from vocabulary.masks.procedure import PROCEDURE_MASKS
from labeller.procedure import procedure_digests
from ts_transformer.prior.runs import SAMPLE_SEED, Run, held_out_sentences, run_data, sampled_run_data
from ts_transformer.prior.selection import RULES, selection_totals
from ts_transformer.prior.source import ArtefactSource, artefact_identity
from ts_transformer.prior.train import (TrainConfig, evaluate, first_step_runway, largest_batch_memory,
                                        learning_rate_range, range_choice, train)
from ts_transformer.repo_layout import git_state
from data_roots import repo_path

#: The GPU must hold the largest batches' reserved peak and the training state this many times over: the batches of a
#: run differ in shape, so the allocator's cache grows past one batch's peak.
GPU_MARGIN = 1.25
#: The model's shape flags: configuration C is the default.
SHAPE = ("d_model", "layers", "heads", "feedforward", "dropout")


def host_available_bytes() -> int:
    """The host's available memory (`/proc/meminfo` MemAvailable)."""
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("/proc/meminfo has no MemAvailable")


def _absolute(path: Path) -> Path:
    return repo_path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--row-interval-s", type=float, required=True)
    parser.add_argument("--executor", type=Path, required=True,
                        help="the directory of the artefact's executor spec: the closed-loop check flies with it (D69, D73)")
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--selection", required=True, choices=RULES,
                        help="the sentences trained and stopped on (D75): every run of B5 reads `landed`")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--held-out", default=None, help="the fold's held-out airport (D39); none: every airport")
    parser.add_argument("--sample", type=int, default=None,
                        help=f"SMOKE: a random sample of N sentences of each airport and split, seed {SAMPLE_SEED}")
    parser.add_argument("--memory-check-only", action="store_true",
                        help="the memory check at this run's size, written to --out (memory.json, config.json); no "
                             "training (§12 B3: the check at the formal size before a formal run)")
    parser.add_argument("--lr-range-steps", type=int, default=None,
                        help="the learning-rate range test over this many steps instead of training (lr_range.json)")
    parser.add_argument("--lr-range-low", type=float, default=1e-6)
    parser.add_argument("--lr-range-high", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT)
    parser.add_argument("--gate", action="store_true",
                        help="wait for a line `go` on stdin before the device is used (a campaign's step started early)")
    shape = {item.name: item.default for item in fields(PriorConfig) if item.name in SHAPE}
    for name, default in shape.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    for item in fields(TrainConfig):
        parser.add_argument(f"--{item.name.replace('_', '-')}", type=type(item.default), default=item.default)
    args = parser.parse_args(argv)
    if args.lr_range_steps is not None and (args.lr_range_steps < 2 or not 0 < args.lr_range_low < args.lr_range_high):
        parser.error(f"a range test needs --lr-range-steps >= 2 and 0 < --lr-range-low < --lr-range-high")
    instructions, executor, out = _absolute(args.instructions), _absolute(args.executor), _absolute(args.out)
    if out.exists():
        parser.error(f"{out} exists; a training run is never overwritten")
    git = git_state()
    if git["dirty"] and args.sample is None and not args.memory_check_only:
        parser.error("a run that is not a smoke run needs a clean tree")
    open_closed_loop(instructions, executor)
    device = torch.device(args.device)

    geometries = load_candidates(instructions)
    source = ArtefactSource(instructions, args.row_interval_s, args.variant, args.selection)
    run = Run(tuple(sorted(geometries)), args.held_out)
    data = run_data(source, run) if args.sample is None else sampled_run_data(source, run, args.sample)
    identity = artefact_identity(instructions, args.row_interval_s, args.selection)
    # the artefact's sentences that the rule keeps and leaves out in train and select, every airport (the run's own:
    # "sentences"); the identity keeps every split, but nothing shows a reading of the val days before the base's one
    # validation readout
    totals = selection_totals(identity["selection"])
    print(json.dumps({"artefact_selection": {split: totals[split] for split in ("train", "select")}}), flush=True)
    wait_for_turn(args.gate)
    config = TrainConfig(**{item.name: getattr(args, item.name) for item in fields(TrainConfig)})
    torch.manual_seed(config.seed)
    model = Prior(PriorConfig.from_words(source.words, args.variant,
                                         **{name: getattr(args, name) for name in SHAPE})).to(device)

    # the memory at the formal size, before anything is written
    free = int(torch.cuda.mem_get_info(device)[0]) if device.type == "cuda" else None
    memory = largest_batch_memory(model, data.train, config, device)
    memory.update(gpu_free_before_bytes=free, gpu_margin=GPU_MARGIN,
                  host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  host_available_bytes=host_available_bytes())
    if free is not None and (memory["gpu_peak_reserved_bytes"] + memory["training_state_bytes"]) * GPU_MARGIN > free:
        raise SystemExit(f"the largest batches reserve {memory['gpu_peak_reserved_bytes'] / 2**30:.2f} GiB and the "
                         f"training state takes {memory['training_state_bytes'] / 2**30:.2f} GiB (× {GPU_MARGIN}); "
                         f"{free / 2**30:.2f} GiB of the GPU is free")
    sample = None if args.sample is None else {"per_airport_and_split": args.sample, "seed": SAMPLE_SEED}
    out.mkdir(parents=True)
    write_json_atomic(out / "memory.json", memory)
    write_json_atomic(out / "config.json", {
        "schema": CHECKPOINT_SCHEMA, "written_utc": utc_now(), "instructions": str(instructions), "executor": str(executor),
        "identity": identity, "run": run.to_dict(), "model_config": model.config.to_dict(),
        "train_config": config.to_dict(), "git": git, "device": str(device),
        "sample": sample,
        "sentences": {"train": len(data.train), "select": len(data.select)},
        "parameters": sum(p.numel() for p in model.parameters())})

    if args.memory_check_only:
        print(json.dumps({"out": str(out), "memory": memory}))
        return 0
    if args.lr_range_steps is not None:
        rows = learning_rate_range(model, data, config, device, steps=args.lr_range_steps, low=args.lr_range_low,
                                   high=args.lr_range_high)
        choice = range_choice(rows)
        write_json_atomic(out / "lr_range.json", {"steps": args.lr_range_steps, "low": args.lr_range_low,
                                                  "high": args.lr_range_high, **choice, "rows": rows})
        print(json.dumps({"out": str(out), "chosen_learning_rate": choice["chosen_learning_rate"],
                          "steps_run": len(rows)}))
        return 0
    result = train(model, data, config, device, print)
    write_json_atomic(out / "history.json", {"best_epoch": result.best_epoch, "epochs": result.history})
    # the run record says whether it is a smoke run: the checkpoint alone must tell (its identity is the artefact's)
    save_checkpoint(out / "checkpoint.pt", model, result.state, identity=identity,
                    run={**run.to_dict(), "sample": sample}, train_config=config.to_dict())
    write_json_atomic(out / "procedure_masks.json", {
        "set": PROCEDURE_MASKS, "checkpoint_sha256": file_sha256(out / "checkpoint.pt"),
        "procedure_data": procedure_digests(geometries, root=args.procedure_root)})
    if run.held_out is not None:
        model.load_state_dict(result.state)
        sentences = held_out_sentences(source, run)
        held_out = evaluate(model, sentences, config.tokens_per_batch, device)
        runway = first_step_runway(model, sentences, config.tokens_per_batch, device)
        write_json_atomic(out / "held_out.json", {"airport": run.held_out, **held_out, "first_step_runway": runway})
        print(f"held out {run.held_out}: {held_out['loss_per_step']:.4f} per step, first-step runway "
              f"{runway['top1']} of {runway['sentences']}")
    print(json.dumps({"out": str(out), "best_epoch": result.best_epoch}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
