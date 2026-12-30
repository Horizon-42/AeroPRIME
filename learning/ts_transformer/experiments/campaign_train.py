"""Run a post-training campaign of stage C or D (``--stage``): rounds of standard GRPO in traffic windows.

STAGE C: one aircraft of each traffic window is the commanded aircraft: the prior draws its instructions (constrained
decoding). The other aircraft are surrounding aircraft replayed from their records. The rest of this docstring is
stage C's campaign; stage D's is at its end.

THE START (or a round of another campaign, below): the base model (`prior.checkpoint.open_prior`) with a Traffic
Attention module at each layer whose output is zero (`post.traffic_attention`; one token network shared by the layers);
and the base itself, frozen, for the KL term (the pull to the base).

EACH ROUND r:

1. **The draw** (`draw_round`): windows of the train days, the count of each kind given (real, A and D in equal
   counts; B and the compressed windows each with a count of its own). The real windows come in a permutation by a
   generator of the seed and r, and each other kind is built from them. A: a flight of another time inserted with its
   record shifted to land near the commanded flight. D: the aircraft next ahead on the approach clock shifted by up to
   ±120 s. B: the moved start, the census's proposals (`post_windows`). Compressed: every other aircraft moved toward
   the commanded one by a factor c. A window is kept unless it opens inside a loss of separation (window B judged on
   its moved record). A shortfall is recorded, never silent.
2. **The batches** (`batches`): each batch commands each flight once (a loop holds each flight once), so a real window
   and its A, B or D are in different batches.
3. **The speaking** (`speak_round`, `campaign.grpo_round.sampled_round`): the prior draws instructions for every window
   of every batch `Settings.continuations` times from its start, with the model at the start of the round. Run 0 uses
   the numbers of the first instruction sequence (`first_numbers`), run d its own numbers (`landed_numbers`); each
   window's runs are one group. The informative groups are written to ``round_<r>/groups_<k>.pt`` (a round's groups
   are not held in memory) and the ends of run 0 are counted. With ``--speak-workers N``
   (N ≥ 2) N worker processes (`Speakers`) speak the batches, with the same groups and records (the pass after
   them agrees to float rounding): the speaking is simulation on the CPU (the executor, the masks, the scene), one batch
   at a time a process. Before the first round, one worker speaks a batch at the formal size, and N workers are refused
   by name where its memory times N does not fit (`require_workers_fit`). The measure is kept in ``campaign.json``
   and a later launch reads it instead of measuring again (`recorded_fit`). Every window is started through its
   split's `Start`, opened once before the workers fork.
4. **One training pass** (`train_pass`): the written groups, each file's in an order shuffled by the
   round's random numbers, `update_groups` at a time. Of stage C, each update is paired with `data_sentences`
   single-aircraft labelled instruction sequences of the train days in the base's selection
   (`prior.source.ArtefactSource`); stage D has no data term (the user, 2026-11-17). Each goes through the loss (`post.loss.passes`: the surrogate and the KL term in eval mode, the data term with dropout; every
   counted row weighs the same). The Traffic Attention modules have their own learning rate (`parameter_groups`). Each
   update's gradient is clipped to `Settings.clip_norm` before its step (None, the default: not clipped); its norms
   and the share clipped go into the round's record. `Settings.epochs` passes go over the round's groups (1, the
   default: one pass), each in its own order, every pass's ratio against the model at the round's start; each pass's
   means go into the round's record.
   Each informative group's advantages are divided by its rewards' standard deviation (GRPO's). `Settings.front_attention`
   (`copied` the default) sets how a window's copies read the front of the speaker's cache
   they hold once.
5. **The selection readout** (`selection_readout`): a fixed set of real windows of the select days (drawn once with the
   seed, without the windows that open inside a loss of separation; the same numbers every round), one instruction
   sequence a window, by airport: the rewards, the outcomes (a loss of separation among them), the rows where the
   speed-word mask acted, the steps that read a faulty point of a recorded track and the losses near one. The speaking
   workers read it when there are workers (one process is the reference mode, with the same ends). No criterion is
   applied; the validation days are never read here (`campaign_validation` reads
   them once, for the chosen round, with the same readout).
6. **The round's record** ``round_<r>/round.json`` (the draw, its windows, the speaking, the bytes of its groups, the
   pass, the readout, the heading and bank reversals of the readout's ends kept apart from it (`turns_readout`), the
   commit as information), then **its checkpoint** ``round_<r>/checkpoint.pt``: the
   model, the optimizer and the identity (`identity`). Then its groups files are deleted (only its own pass reads
   them, and a round is done once its checkpoint is written).

THE CHECKS, at the campaign's start (each launch, before the first round): the closed loop's check
(`require_conforming_closed_loop`, with the labeller's and the executor's) and the check of the census's edge-feature
reference (`checked_edges`). The runners that read the campaign's models (validation, test, ceiling, exports) run none
(the user, 2026-11-16).

ONE CAMPAIGN: from a clean checkout (``--smoke``: a tree with changes too; no result); each round's commit recorded as
information and never compared. Its intent is written by hand (read by the publisher), not checked
here. RESUMABLE: a round is done when its checkpoint is there (the last file it writes); a rerun
with the same inputs and settings continues from the last checkpoint. A round left half done keeps the batches it spoke
and speaks the others (a batch is done when its record ``record_<k>.json`` is there, written after its files, each
under a temporary name renamed when complete; a batch with files and no record is spoken again; done batches of another
draw are refused by name; a done batch keeps the device that spoke it, whatever this launch's rule and workers). With
``--restart-round`` the round is moved aside as ``round_<r>.aborted-<UTC>`` and run again whole. On changed code the
operator chooses: restart, or keep the done batches after a behaviour check on fixed inputs (`window_behaviour`, a few
windows of each span with the code before and after); each batch's record holds the commit of its launch as information,
never compared. Other inputs are refused. A rerun may raise the rounds: the
campaign goes on to the new count, unless its val read is claimed (the round would then be chosen after the val
days were read). It may also change the rule of the batches spoken on the CPU
(`RESUME_MAY_CHANGE`) and the workers, also in a round left half done (the rule then places only the batches not done),
each round's batch records holding the device that spoke them. The recorded paths
are compared as this checkout reads them (`inputs_here`: a campaign recorded in a worktree resumes from another
checkout), the recorded settings as the stage's settings read them (a setting added after the record reads as its
default, `SETTINGS_ADDED`). Every random number of a round comes from the seed and the round (the draw, the speaking,
the data term's instruction sequences and its dropout, `pass_seed`), so a resumed campaign is the campaign run through,
a raised one the campaign of the larger count from its start. A START FROM A ROUND
(``--start-campaign``, ``--start-round``;
`campaign_start`): instead of the base with zero-output Traffic Attention modules, the weights of a round of another
campaign on the same base, its checkpoint's bytes recorded in the settings, with a seed other than its campaign's; a
new optimizer, and the KL term toward the base either way. A formal campaign does not start from a smoke one.

STAGE D (multi-aircraft post-training, version 2): every arrival of a span T_w of each traffic window is a commanded
aircraft, and the campaign starts from a chosen round of stage C. Each commanded aircraft also reads the other commanded
aircraft of its window at the same tick through the Joint Control Attention module (`multi.joint`). Campaigns of
version 1 are refused by name. Its speaking workers are sized from its profiles (``--profile``, ``--cpu-profile``:
`multi_profile`): ``--speak-workers`` on the speak device; where the rule gives the CPU batches, as many CPU workers as
the host holds at the CPU profile's peak; the process options (``--draws-together``, ``--copy-rows``) the profile's (the
user, 2026-11-07). Its selection readout is read by the speaking workers (D249). The runner manual (R84) holds the
start, the draw of a round, the windows, the speaking, the pass, the selection readout, the identity and the joint
module.

    python learning/run_ts.py campaign_train --stage C --prior <the base's directory> --instructions <the instruction artefact> \\
        --executor <its spec> --windows <the census> --out outputs/learning/POOLED/post/<campaign id> \\
        --rounds … (every count given)
    python learning/run_ts.py campaign_train --stage D … --start-campaign <a campaign> --start-round <r> \\
        --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile> \\
        --out outputs/learning/POOLED/multi/<campaign id>

Design: post_training.md §2, §4, §8 (D29, D30, D36, D76, D100, D101, D103, D104, D107, D113, D114, D115, D116, D130,
D132, D157, D162, D167, D168, D169, D185, D214, D221, D231); multi_control.md (D190, D191, D221); vocabulary.md (D69,
D73); prior.md (D108); outline.md (D7, D21); stage D: multi_control.md §3–§5, §7, §11 (D141–D148, D152, D153, D164,
D166, D200, D212, D232, D249). Manual: docs/learning/ts_transformer/reference/runners.md (R84).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from labeller.closed_loop import require_conforming_closed_loop
from ts_transformer.campaign.arguments import (
    C_SELECT_PER_AIRPORT, add_shared_arguments, add_stage_c_arguments, stage_c_settings,
)
from ts_transformer.campaign.multi_process import add_worker_arguments, profiled_speakers, workers_refused
from ts_transformer.campaign.multi_round import (
    add_arguments, settings_from, stage_d, start_from,
)
from ts_transformer.campaign.multi_settings import (
    MULTI_CAMPAIGN_SCHEMA, MULTI_CLAIM_READER, MultiSettings, require_rule_kept,
)
from ts_transformer.campaign.round_loop import (
    STAGE_C, campaign_model, campaign_start, done_rounds, open_campaign, run_campaign, start_of,
)
from ts_transformer.campaign.round_settings import open_context
from ts_transformer.campaign.round_speak import CAMPAIGN_HOLDER, mark_shared
from ts_transformer.campaign.speaker_workers import (
    Speakers, cpu_workers_refused, name_fit, record_measure, recorded_fit, require_workers_fit, speak_device_refused,
)
from ts_transformer.campaign.window_loop import checked_edges
from ts_transformer.prior.cache import COPIED
from ts_transformer.repo_layout import REPO_ROOT, git_state

STAGES = ("C", "D")


def _parser(stage: str) -> argparse.ArgumentParser:
    """The command line of a campaign of ``stage``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--stage", choices=STAGES, required=True, help="C: one commanded aircraft a window; D: every "
                                                                       "arrival of a span")
    if stage == "C":
        add_shared_arguments(parser, select_per_airport=C_SELECT_PER_AIRPORT, front_attention=COPIED)
        add_stage_c_arguments(parser)
        parser.add_argument("--cpu-workers", type=int, default=0,
                            help="D191: speaking workers on the CPU besides, for the batches --cpu-batches gives the CPU")
    else:
        add_arguments(parser)
        add_worker_arguments(parser)
    parser.add_argument("--out", type=Path, required=True, help="the campaign's directory (new, or a resume)")
    parser.add_argument("--restart-round", action="store_true",
                        help="D185: a resume moves the round left half done aside and speaks it whole (default: its "
                             "done batches kept; on changed code, keep them only after a behaviour check)")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: a tree with changes too; no result")
    return parser


def main(argv: list[str] | None = None) -> int:
    first = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    first.add_argument("--stage", choices=STAGES)
    stage = first.parse_known_args(argv)[0].stage
    parser = _parser(stage or "C")
    args = parser.parse_args(argv)           # without --stage: refused by name here
    if args.speak_workers < 1:
        parser.error("--speak-workers is at least 1")
    return (_stage_c if args.stage == "C" else _stage_d)(parser, args)


def _stage_c(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """A campaign of stage C (module docstring)."""
    refused = speak_device_refused(args.speak_device, args.speak_workers + args.cpu_workers, args.device)
    if refused is not None:
        parser.error(refused)
    if args.shared_speaking:
        parser.error("--shared-speaking: no helper speaks stage C's batches (campaign_helper is stage D's)")
    if (args.start_campaign is None) != (args.start_round is None):
        parser.error("--start-campaign and --start-round go together")
    start = None
    if args.start_campaign is not None:
        source = args.start_campaign if args.start_campaign.is_absolute() else REPO_ROOT / args.start_campaign
        try:
            start = start_of(source, args.start_round, formal=not args.smoke)
        except ValueError as refused:
            parser.error(str(refused))
    prior_dir, instructions, executor, census, procedure_root, out = (p if p.is_absolute() else REPO_ROOT / p for p in (
        args.prior, args.instructions, args.executor, args.windows, args.procedure_root, args.out))
    try:
        settings = stage_c_settings(args, start)
    except ValueError as refused:                   # a setting refused by name (`Settings`), before anything opens
        parser.error(str(refused))
    speak_device = torch.device(args.speak_device or args.device)
    refused = cpu_workers_refused(args.cpu_workers, settings.cpu_batches, speak_device)  # CPU workers need CPU batches
    if refused is not None:
        parser.error(refused)
    speaking = args.speak_workers > 1 or args.cpu_workers > 0
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a campaign that is not a smoke runs on a clean checkout")
    _, opened, _ = require_conforming_closed_loop(instructions, executor)          # the checks run in this process
    edges_reference = census / "conformance" / "edges.npz"
    checked_edges(edges_reference)                                                 # the census's edge reference
    device = torch.device(args.device)
    # with speakers, the context is opened on the CPU and they are forked before this process uses the GPU
    context = open_context(prior_dir, instructions, executor, edges_reference,
                           torch.device("cpu") if speaking else device, procedure_root,
                           procedure_rules=settings.procedure_rules, speed_mask=settings.speed_mask,
                           formal=not args.smoke)
    if settings.start is not None:      # refused by name before the workers and campaign.json
        campaign_start(context, settings)
    stage = STAGE_C
    speakers = (Speakers(context, settings, args.speak_workers, speak_device, stage=stage,
                         cpu_workers=args.cpu_workers) if speaking else None)
    inputs = {"prior": str(prior_dir), "instructions": str(instructions), "executor": str(executor),
              "windows": str(census), "procedure_root": str(procedure_root), "settings": asdict(settings),
              "smoke": args.smoke}
    try:
        record = open_campaign(out, inputs, git, opened["checks"],      # a resume of other inputs refused before the measure
                               restart_round=args.restart_round)
        measuring = speakers is not None and done_rounds(out) < settings.rounds        # memory measure first
        fit = (recorded_fit(record, speakers.workers, device, speak_device, speakers.cpu_workers) if measuring
               else None)                                                       # the recorded measure, GPU unused
        context = replace(context, device=device, base=context.base.to(device).eval(),
                          pass_draws_on=args.pass_draws_on)
        if measuring and fit is None:              # the round's own model speaks the measure (campaign_model)
            fit = record_measure(out, require_workers_fit(speakers, context, settings, done_rounds(out),
                                                          campaign_model(out, context, settings, stage)[0]),
                                 device, speak_device, done_rounds(out))
        name_fit(out, fit)
        run_campaign(out, settings, context, speakers, stage=stage)
    finally:
        if speakers is not None:
            speakers.close()
    return 0


def _stage_d(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """A campaign of stage D (module docstring): its speaking workers sized from its profiles, the CPU workers as many
    as the host holds at the CPU profile's peak, the process options the profile's (the user, 2026-11-07)."""
    speak_device = torch.device(args.speak_device or args.device)
    refused = (workers_refused(args.speak_workers, args.cpu_batches, args.profile, args.cpu_profile, speak_device)
               or speak_device_refused(args.speak_device, args.speak_workers + int(args.cpu_batches > 0), args.device))
    if refused is not None:
        parser.error(refused)
    try:
        start = start_from(args, formal=not args.smoke)                               # the start's setting
        settings = settings_from(args, start)
    except ValueError as refused:
        parser.error(str(refused))
    prior_dir, instructions, executor, census, procedure_root, out = (
        p if p.is_absolute() else REPO_ROOT / p for p in (args.prior, args.instructions, args.executor, args.windows,
                                                          args.procedure_root, args.out))
    require_rule_kept(out, settings)                                                # the readout's device rule
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a campaign that is not a smoke runs on a clean checkout")
    _, opened, _ = require_conforming_closed_loop(instructions, executor)          # the checks run in this process
    edges_reference = census / "conformance" / "edges.npz"
    checked_edges(edges_reference)                                                 # the census's edge reference
    device = torch.device(args.device)
    # the context is opened on the CPU: the workers are forked before this process uses the GPU
    context = open_context(prior_dir, instructions, executor, edges_reference, torch.device("cpu"), procedure_root,
                           procedure_rules=settings.procedure_rules, speed_mask=settings.speed_mask,
                           formal=not args.smoke, data=False)                              # no data term
    if args.shared_speaking:                        # before the workers' fork: they claim the batches they speak
        context = replace(context, speaking_holder=CAMPAIGN_HOLDER)
    stage = stage_d()
    stage.start(context, settings)                  # refused by name before the workers and campaign.json
    inputs = {"prior": str(prior_dir), "instructions": str(instructions), "executor": str(executor),
              "windows": str(census), "procedure_root": str(procedure_root), "settings": asdict(settings),
              "smoke": args.smoke}
    # the memory fit from the profiles, before any process uses the GPU
    profile, cpu_profile = (None if p is None else p if p.is_absolute() else REPO_ROOT / p
                            for p in (args.profile, args.cpu_profile))
    context, speakers, _ = profiled_speakers(context, settings, inputs, stage, args.speak_workers, device,
                                             speak_device, profile, cpu_profile)
    context = replace(context, device=device, base=context.base.to(device).eval(),
                      pass_draws_on=args.pass_draws_on)
    try:
        open_campaign(out, inputs, git, opened["checks"], schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER,
                      settings_type=MultiSettings, restart_round=args.restart_round)
        mark_shared(out, args.shared_speaking)         # helpers speak only beside a launch that claims
        run_campaign(out, settings, context, speakers, stage=stage)
    finally:
        speakers.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
