"""Read the chosen round of a campaign of stage C or D once on traffic windows of the validation days.

The readout is the selection readout of the campaign, applied to the chosen round's model on the val days. The stage is
the campaign's, by its format (`campaign_stage`).

THE READ: the chosen round's checkpoint of the campaign (`round_loop.round_model`, `multi_round.round_model`: refused for
another start, base, masks, traffic shape, settings, seed or round), its first run (no branch) on at most the campaign's
``select_per_airport`` real windows of each airport (stage D: of each span of each airport) of the val days, drawn as
the selection readout draws the select days' (`round_readout.selection_windows`, `multi_readout.selection_windows`:
the seed, without the windows that open inside a loss of separation) with the same random numbers. By airport (stage
D: by airport, span and kind): the rewards, the outcomes (a loss of separation among them), the rows where the
speed-word mask acted, the steps that read a faulty point of a recorded track and the losses near one (stage D also the
reward per window, the go-arounds, the losses by pair and the time the aircraft take); and the coverage stated (stage
C: each airport's real windows, those left out for opening inside a loss of separation and those read; stage D: each
airport's anchors and its windows read of each span): val is not read again to learn it. No criterion is applied. Only
the val days are opened: the train and select splits are never read here.

ONCE: the campaign's directory holds the claim of the val read (its reader `round_settings.CLAIM_READER`,
``val_read_post_validation.json``; stage D's `multi_settings.MULTI_CLAIM_READER`). The runner takes the read's lock,
checks its own options (the campaign, the round's checkpoint) and claims the read, naming its output and its options
(the round, the device; a rerun with them is the same read), before the val days are opened; their selection counts
are then checked against the base's identity (`require_selection_of`, the val readers' recount). The read is spent
when ``readout.json`` (`CLAIM_SPENT_BY`, the last file written) is in the output; a second read — another round,
another output, or the same one again — is refused by name. A run that stopped before its readout may be run again to
the same output with the same options, its directory moved aside first if it made one. The campaign's recorded paths
are read as this checkout reads them (`round_loop.inputs_here`). No conformance check runs here (they run
at the campaign's start, in the tests and by `conformance`). From a clean checkout, once
the campaign has done every round (the round is chosen on every round's selection readout); a campaign that is a smoke
has no formal read. ``--smoke`` (a tree with changes, a smoke campaign too) reads the select days instead and claims
nothing. Stage D's ``--unfinished`` is the user's exception: the read of a campaign that has not done every round, the
rounds done written in the claim and in ``config.json``.

STAGE D reads by the device rule of its campaign (D249: each batch on the device the rule gives it), by speaking
workers sized from the campaign's profiles (``--speak-workers`` and ``--profile``; ``--cpu-profile`` where the rule
gives the CPU batches: the CPU workers as many as the host holds at its peak; the process options the profile's:
`multi_process.profiled_speakers`). The context is opened on the CPU and the workers are forked
after the claim and the val days' opening, before this process uses the GPU.

    python learning/run_ts.py campaign_validation --campaign outputs/learning/POOLED/post/<campaign id> --round <r> \\
        --out <a new directory>
    python learning/run_ts.py campaign_validation --campaign outputs/learning/POOLED/multi/<campaign id> --round <r> \\
        --out <a new directory> --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile>

Design: post_training.md §4, §8 (D101, D104, D113, D114, D132, D157); multi_control.md §5 (D146, D249); vocabulary.md
(D69, D73); prior.md (D119, D128); outline.md (D7, D85, D163).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from labeller.closed_loop import open_closed_loop
from traffic_windows.record import window_record
from ts_transformer.campaign import multi_readout, multi_round, round_loop, round_readout
from ts_transformer.campaign.multi_process import (PROFILED_PROCESS, add_worker_arguments, profiled_speakers,
                                                    require_profiles, workers_refused)
from ts_transformer.campaign.multi_settings import MULTI_CLAIM_READER, multi_settings_of, span_key
from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA
from ts_transformer.campaign.round_settings import CAMPAIGN_SCHEMA, CLAIM_READER, open_context, split_data
from io_utils import file_sha256, utc_now, write_json_atomic
from ts_transformer.prior.checkpoint import CLAIM_SPENT_BY, open_val_read, readable_identity
from ts_transformer.prior.source import require_selection_of
from ts_transformer.repo_layout import REPO_ROOT, git_state

#: The format of each stage's readout files (``config.json``, ``readout.json``).
VALIDATION_SCHEMA = "ts-post-validation-v1"
MULTI_VALIDATION_SCHEMA = "ts-multi-validation-v1"
#: The stage of a campaign, by the format of its ``campaign.json``.
STAGE_OF_SCHEMA = {CAMPAIGN_SCHEMA: "C", MULTI_CAMPAIGN_SCHEMA: "D"}


def campaign_stage(argv: list[str] | None) -> str | None:
    """The stage ("C" or "D") of the campaign that ``argv``'s ``--campaign`` names, by its format (`STAGE_OF_SCHEMA`);
    None when ``argv`` names no campaign (the parser then refuses it). A campaign of another format is refused by
    name."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--campaign", type=Path)
    campaign = parser.parse_known_args(argv)[0].campaign
    if campaign is None:
        return None
    campaign = campaign if campaign.is_absolute() else REPO_ROOT / campaign
    schema = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))["schema"]
    if schema not in STAGE_OF_SCHEMA:
        raise SystemExit(f"{campaign} is a {schema} campaign, not one of {sorted(STAGE_OF_SCHEMA)}")
    return STAGE_OF_SCHEMA[schema]


def main(argv: list[str] | None = None) -> int:
    stage = campaign_stage(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True, help="a campaign's directory (stage C or D)")
    parser.add_argument("--round", type=int, required=True, help="the chosen round (the user's, D7)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: a tree with changes; reads the select days")
    if stage == "D":
        parser.add_argument("--unfinished", action="store_true",
                            help="the user's exception: read before the campaign has done every round (the rounds done "
                                 "are recorded)")
        parser.add_argument("--speak-workers", type=int, required=True, help="the workers on --device")
        add_worker_arguments(parser)
    args = parser.parse_args(argv)
    campaign, out = (p if p.is_absolute() else REPO_ROOT / p for p in (args.campaign, args.out))
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["inputs"]["smoke"] and not args.smoke:
        parser.error(f"{campaign} is a smoke campaign: it has no formal read of the val days")
    return (_stage_c if stage == "C" else _stage_d)(parser, args, campaign, out, record)


def _stage_c(parser: argparse.ArgumentParser, args: argparse.Namespace, campaign: Path, out: Path,
             record: dict[str, Any]) -> int:
    """The read of a campaign of stage C (module docstring)."""
    split = "select" if args.smoke else "val"
    done, settings = round_loop.done_rounds(campaign), round_loop.settings_of(record)
    if not 0 <= args.round < done:
        parser.error(f"{campaign} holds the checkpoints of rounds 0–{done - 1}, not round {args.round}")
    if done < settings.rounds and not args.smoke:
        parser.error(f"{campaign} has done {done} of its {settings.rounds} rounds: the val days are read once the round "
                     f"is chosen on every round's selection readout (D7, D85)")
    # the val read's lock, before the output is looked at, kept to the end
    val_read = open_val_read(campaign, CLAIM_READER, out, split)
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a readout that is not a smoke needs a clean tree")
    inputs = round_loop.inputs_here(record["inputs"])         # the paths as this checkout reads them
    instructions, executor = Path(inputs["instructions"]), Path(inputs["executor"])
    open_closed_loop(instructions, executor)
    edges_reference = Path(inputs["windows"]) / "conformance" / "edges.npz"
    device = torch.device(args.device)
    context = open_context(Path(inputs["prior"]), instructions, executor, edges_reference, device,
                           Path(inputs["procedure_root"]),
                           procedure_rules=settings.procedure_rules, speed_mask=settings.speed_mask,
                           formal=not args.smoke,
                           data=False, splits=())
    model = round_loop.round_model(context, settings, campaign, args.round)        # the read's own options, checked
    if split == "val":
        val_read.claim({"round": args.round, "device": str(device)})
        require_selection_of(instructions, context.interval_s, context.base_identity, split)
    context = replace(context, splits={split: split_data(instructions, split, context.words, context.interval_s,
                                                         context.geometries, executor)})
    windows = round_readout.selection_windows(context, settings, split)
    readout = round_loop.selection_readout(model, context, windows, settings, split)
    real = Counter(w.scene.geometry.code for w in context.splits[split]["windows"])
    read = Counter(w.scene.geometry.code for w in windows)
    coverage = {code: {"real": real[code], "left_out_inside_loss": real[code] - len(pool), "read": read[code]}
                for code, pool in round_readout.readout_pool(context, split).items()}
    checkpoint = campaign / f"round_{args.round}" / "checkpoint.pt"
    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": VALIDATION_SCHEMA, "written_utc": utc_now(), "campaign": str(campaign), "round": args.round,
        "checkpoint_sha256": file_sha256(checkpoint), "base": readable_identity(context.base_identity),
        "settings": inputs["settings"], "instructions": str(instructions), "executor": str(executor),
        "edges_reference": str(edges_reference), "git": git, "smoke": args.smoke,
        "device": str(device)})
    write_json_atomic(out / CLAIM_SPENT_BY, {
        "schema": VALIDATION_SCHEMA, "split": split, "round": args.round,
        "coverage": coverage, "windows": [round_loop.window_record(w) for w in windows], "readout": readout})
    val_read.spend()                                                       # its readout written: the read is spent
    print(json.dumps({"out": str(out), "reward_mean": {code: r["reward_mean"] for code, r in readout.items()}}))
    return 0


def _stage_d(parser: argparse.ArgumentParser, args: argparse.Namespace, campaign: Path, out: Path,
             record: dict[str, Any]) -> int:
    """The read of a campaign of stage D (module docstring), by its device rule."""
    split = "select" if args.smoke else "val"
    try:
        settings = multi_settings_of(record)
    except ValueError as refused:
        parser.error(f"{campaign}: {refused}")
    refused = workers_refused(args.speak_workers, settings.cpu_batches, args.profile, args.cpu_profile,
                              torch.device(args.device))
    if refused is not None:
        parser.error(refused)
    done = round_loop.done_rounds(campaign)
    if not 0 <= args.round < done:
        parser.error(f"{campaign} holds the checkpoints of rounds 0–{done - 1}, not round {args.round}")
    if done < settings.rounds and not (args.smoke or args.unfinished):
        parser.error(f"{campaign} has done {done} of its {settings.rounds} rounds: the val days are read once the round "
                     f"is chosen on every round's selection readout (D7, D85)")
    inputs = round_loop.inputs_here(record["inputs"])         # the paths as this checkout reads them
    here = [None if p is None else p if p.is_absolute() else REPO_ROOT / p for p in (args.profile, args.cpu_profile)]
    device = torch.device(args.device)
    require_profiles(here[0], here[1], settings, inputs, device)                    # before the val read's claim
    # the val read's lock, before the output is looked at, kept to the end
    val_read = open_val_read(campaign, MULTI_CLAIM_READER, out, split)
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a readout that is not a smoke needs a clean tree")
    instructions, executor = Path(inputs["instructions"]), Path(inputs["executor"])
    open_closed_loop(instructions, executor)
    edges_reference = Path(inputs["windows"]) / "conformance" / "edges.npz"
    # the context is opened on the CPU: the workers are forked before this process uses the GPU
    context = open_context(Path(inputs["prior"]), instructions, executor, edges_reference, torch.device("cpu"),
                           Path(inputs["procedure_root"]),
                           procedure_rules=settings.procedure_rules, speed_mask=settings.speed_mask,
                           formal=not args.smoke,
                           data=False, splits=())
    multi_round.round_model(context, settings, campaign, args.round)               # the read's own options, checked
    if split == "val":
        val_read.claim({"round": args.round, "device": str(device), "rounds_done": done, "of_rounds": settings.rounds})
        require_selection_of(instructions, context.interval_s, context.base_identity, split)
    context = replace(context, splits={split: split_data(instructions, split, context.words, context.interval_s,
                                                         context.geometries, executor)})
    stage = multi_round.stage_d()
    context, speakers, fit = profiled_speakers(context, settings, inputs, stage, args.speak_workers, device, device,
                                               here[0], here[1])
    try:
        context = replace(context, device=device, base=context.base.to(device).eval())
        model = multi_round.round_model(context, settings, campaign, args.round)
        windows = multi_readout.selection_windows(context, settings, split)
        readout = multi_readout.selection_readout(model, context, windows, settings, speakers, stage=stage, split=split)
    finally:
        speakers.close()
    anchors = Counter(w.scene.geometry.code for w in context.splits[split]["windows"])
    read = Counter((w.scene.geometry.code, span_key(w.span_s)) for w in windows)
    coverage = {code: {"anchors": anchors[code], "read": {span_key(span): read[code, span_key(span)]
                                                          for span in settings.spans_s}} for code in sorted(anchors)}
    checkpoint = campaign / f"round_{args.round}" / "checkpoint.pt"
    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": MULTI_VALIDATION_SCHEMA, "written_utc": utc_now(), "campaign": str(campaign), "round": args.round,
        "checkpoint_sha256": file_sha256(checkpoint), "base": readable_identity(context.base_identity),
        "settings": inputs["settings"], "instructions": str(instructions), "executor": str(executor),
        "edges_reference": str(edges_reference), "git": git, "smoke": args.smoke,
        "device": str(device), "rounds_done": done, "of_rounds": settings.rounds,
        "workers": {"speak": args.speak_workers, "cpu": fit["cpu_workers"], "profile": str(args.profile),
                    "cpu_profile": None if args.cpu_profile is None else str(args.cpu_profile),
                    "process": {name: fit[name] for name in PROFILED_PROCESS}, "profiled_fit": fit}})
    write_json_atomic(out / CLAIM_SPENT_BY, {
        "schema": MULTI_VALIDATION_SCHEMA, "split": split, "round": args.round, "coverage": coverage,
        "windows": [window_record(w) for w in windows], "readout": readout})
    val_read.spend()                                                       # its readout written: the read is spent
    print(json.dumps({"out": str(out), "reward_mean": {code: r["reward_mean"] for code, r in readout.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
