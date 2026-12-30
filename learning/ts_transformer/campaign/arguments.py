"""The command line of a campaign of stage C or D: the arguments that both stages share (`add_shared_arguments`), and
stage C's own with its settings (`add_stage_c_arguments`, `stage_c_settings`). Stage D's own are
`multi_round.add_arguments`.

A required setting that every campaign so far has held takes that value as its default (the user, 2026-11-06); the
settings' fields stay required, so a record always holds the value.

Design: post_training.md §8 (D100, D168, D169, D190, D191, D221, D231); multi_control.md §10.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT

from ts_transformer.campaign.grpo_round import HEATED
from ts_transformer.campaign.hard_list import hard_list_setting
from ts_transformer.campaign.round_settings import (
    BASE, C_KEPT, DRAWN, GRPO, KEPT, KL_REFERENCES, NEW, PASS_DRAWS_ON, ROWS, SHORTFALL_CREDITS, START, START_TRAFFIC,
    TIED, UPDATE_ORDERS, Settings,
)
from ts_transformer.multi.spacing import WASTE_REFERENCES
from ts_transformer.post.branches import (
    CONTINUATIONS, GROUP_WEIGHTS, SHORTFALL_PER_RECORD, SHORTFALL_SCALES, SHORTFALL_SECONDS, SPREAD,
)
from ts_transformer.post.loss import DATA_WEIGHT, KL_WEIGHT, START_RECORDED, START_SCORES
from traffic_windows.kind_names import COMPRESSED, WINDOW_KINDS
from ts_transformer.prior.cache import FRONT_ATTENTIONS
from ts_transformer.prior.train import DECAY_SCOPES, DECAY_WEIGHTS
from vocabulary.masks.contracts import add_contract_argument, contract_given
from data_roots import repo_path, repo_relative
from executor.variation import VariationSetting
from vocabulary.masks.forced import ForcedGoAround
from traffic_windows.traffic_levels import ARRIVALS, JUDGE_HELP, JUDGES_ABOVE_ARRIVALS, LEVELS, RecordedTraffic
from traffic_windows.answering import BY_RULES, RECORDED_LOSSES

#: The weight decay and the data term's sentences of an update: every campaign's.
WEIGHT_DECAY = 0.01
DATA_SENTENCES = 64

#: Stage C's windows of a batch, select windows of each airport, traffic shape (the token network's hidden width and
#: the attention's heads) and the seed of the selection readout (C10's): every campaign's.
BATCH_WINDOWS = 64
C_SELECT_PER_AIRPORT = 200
TRAFFIC_HIDDEN, TRAFFIC_HEADS = 64, 4
C_SELECT_SEED = 1337


def add_window_counts(parser: argparse.ArgumentParser) -> None:
    """The windows of each kind in a round (`traffic_windows.kind_names.WINDOW_KINDS`): ``--windows-<kind>``, each
    required but the compressed windows' (default 0: a round without them)."""
    for kind in WINDOW_KINDS:
        if kind == COMPRESSED:
            parser.add_argument(f"--windows-{kind}", type=int, default=0,
                                help="the compressed windows of a round (D231; default 0)")
        else:
            parser.add_argument(f"--windows-{kind.lower()}", type=int, required=True,
                                help=f"the windows of kind {kind} of a round (D100)")


def window_counts(args: argparse.Namespace) -> dict[str, int]:
    """The windows of each kind in a round, as `add_window_counts`' arguments give them."""
    return {kind: getattr(args, f"windows_{kind.lower()}") for kind in WINDOW_KINDS}


def add_hard_arguments(parser: argparse.ArgumentParser) -> None:
    """Stage C's hard list and the windows of each kind drawn from it (`Settings.hard_list`, `Settings.hard_per_kind`)."""
    parser.add_argument("--hard-list", type=Path,
                        help="the hard list, a file of the runner hard_windows: a round draws the --hard-windows-<kind> "
                             "from its flights, beside its --windows-<kind> (default: none)")
    for kind in WINDOW_KINDS:
        parser.add_argument(f"--hard-windows-{kind.lower()}", type=int, default=0,
                            help=f"the windows of kind {kind} of a round drawn from the --hard-list (default 0)")


def hard_of(args: argparse.Namespace) -> dict[str, Any]:
    """The settings ``hard_list`` and ``hard_per_kind`` of `add_hard_arguments`' ``args``: both None without either."""
    counts = {kind: getattr(args, f"hard_windows_{kind.lower()}") for kind in WINDOW_KINDS}
    return {"hard_list": None if args.hard_list is None else hard_list_setting(repo_path(args.hard_list)),
            "hard_per_kind": counts if args.hard_list is not None or any(counts.values()) else None}


def add_shared_arguments(parser: argparse.ArgumentParser, *, select_per_airport: int, front_attention: str) -> None:
    """The inputs and the settings of a campaign that stages C and D share; ``select_per_airport`` and
    ``front_attention``: the stage's default (the newest design)."""
    parser.add_argument("--prior", type=Path, required=True, help="the base: a prior_train run's directory")
    parser.add_argument("--instructions", type=Path, required=True, help="the labelled instruction artefact")
    parser.add_argument("--executor", type=Path, required=True, help="the directory of the artefact's executor spec")
    parser.add_argument("--windows", type=Path, required=True,
                        help="stage C's census (post_windows), whose conformance/edges_v3.npz is the edge reference (D104)")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT,
                        help="the CIFP procedures of the finals (prior §7 item 6)")
    parser.add_argument("--start-campaign", type=Path,
                        help="start from a round of this campaign, with --start-round (stage C: a campaign of stage C; "
                             "stage D: of stage C or D, D164, D218); left out: the base")
    parser.add_argument("--start-round", type=int, help="the round of --start-campaign whose weights the campaign starts "
                                                        "from")
    parser.add_argument("--rounds", type=int, required=True)
    add_window_counts(parser)
    parser.add_argument("--continuations", type=int, default=CONTINUATIONS, help="D221: the draws of a window (K)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prior-lr", type=float, required=True)
    parser.add_argument("--traffic-lr", type=float, required=True, help="the traffic modules' own (§2 item 5)")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY,
                        help=f"(default {WEIGHT_DECAY:g}, every campaign's)")
    parser.add_argument("--update-groups", type=int, required=True, help="the groups of an update")
    parser.add_argument("--select-per-airport", type=int, default=select_per_airport,
                        help=f"the selection readout's windows of each airport (default {select_per_airport}, every "
                             f"campaign's of the stage)")
    parser.add_argument("--front-attention", choices=FRONT_ATTENTIONS, default=front_attention,
                        help=f"D190 (2): how a window's copies read the front they hold once (copied: bit for bit; "
                             f"merged: no copy; default {front_attention})")
    parser.add_argument("--clip-norm", type=float,
                        help="D168, D219: each update's gradient clipped to this norm (default: not clipped)")
    parser.add_argument("--epochs", type=int, default=1,
                        help="D169, D243: the passes over a round's groups, each in its own order (default: one)")
    parser.add_argument("--decay-scope", choices=DECAY_SCOPES, default=DECAY_WEIGHTS,
                        help="the parameters the weight decay shrinks (prior.train.DECAY_SCOPES): weights (default, "
                             "the user 2026-11-28: the weight matrices only, no bias, norm gain or embedding table) or "
                             "all (every campaign's before 2026-11-28)")
    parser.add_argument("--update-order", choices=UPDATE_ORDERS, default=DRAWN,
                        help="the order of the pass's groups files (round_settings.UPDATE_ORDERS): drawn (default, "
                             "every campaign's before it: kind after kind of window, so the updates run in blocks of "
                             "one kind) or shuffled (an order drawn each pass: the kinds alternate every few updates)")
    parser.add_argument("--start-scores", choices=START_SCORES, default=START_RECORDED,
                        help="how the pass start scores the words drawn (post.loss.START_SCORES): recorded (default: "
                             "the speaker's own log-probabilities, checked once a pass against a read; not with rule "
                             "105) or read (its model read again; every campaign's before 2026-11-28)")
    parser.add_argument("--cpu-batches", type=int, default=0,
                        help="D191: of every --cpu-period batches by index, the first this many on the CPU workers")
    parser.add_argument("--cpu-period", type=int, default=1, help="D191: the rule's period, batches")
    parser.add_argument("--gpu-squares", type=int, default=0,
                        help="a batch whose sum of commanded aircraft squared reaches this is spoken on the speak device "
                             "(default 0: off)")
    add_contract_argument(parser, reader=False)
    add_recorded_traffic_arguments(parser)
    parser.add_argument("--recorded-losses", choices=RECORDED_LOSSES, default=BY_RULES,
                        help="who answers for a loss with a recorded aircraft (traffic_windows.answering): by_rules "
                             "(default, every campaign's before it), commanded (the commanded aircraft, every such loss)")
    parser.add_argument("--variation-seed", type=int, default=None,
                        help="the executor variation's one seed (executor.variation; with --variation-floor; default: "
                             "no variation, every campaign's before it)")
    parser.add_argument("--variation-floor", type=float, default=None,
                        help="the executor variation's floor, replacing the spec's (with --variation-seed)")
    parser.add_argument("--forced-go-around-seed", type=int, default=None,
                        help="the forced go-around's seed (vocabulary.masks.forced; with --forced-go-around-share and a "
                             "--masks contract that has it; default: none, every campaign's before it)")
    parser.add_argument("--forced-go-around-share", type=float, default=None,
                        help="the share of commanded aircraft drawn for the forced go-around each training round")
    parser.add_argument("--forced-go-around-runs", type=int, default=None,
                        help="the mixed forced go-around (mask rule 105, stage C): the runs of a group forced, its last "
                             "draws (with --forced-go-around-weight); default: every run (rule 103)")
    parser.add_argument("--forced-go-around-weight", type=float, default=None,
                        help="the mixed forced go-around: the forced word's weight in the loss (with "
                             "--forced-go-around-runs)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--speak-workers", type=int, default=1,
                        help="processes that speak a round's batches in parallel (Speakers; the same results)")
    parser.add_argument("--speak-device",
                        help="the speaking workers' device (default: --device); e.g. cpu beside a pass on cuda (D180)")
    parser.add_argument("--shared-speaking", action="store_true",
                        help="claim each batch before speaking it, so that helpers on other machines sharing the "
                             "campaign's directory (campaign_helper) speak the batches they claim (Context."
                             "speaking_holder; the same batches). Default: off, every batch spoken here")
    parser.add_argument("--pass-draws-on", choices=PASS_DRAWS_ON, default=PASS_DRAWS_ON[0],
                        help="where the pass builds its next update while the device runs this one (Context.pass_draws_on; "
                             "the same updates): cpu (default; each piece moved to --device at its step — an 8 GB "
                             "GPU holds no second packed update) or device (on --device: faster where the GPU holds "
                             "two updates, e.g. a rented 24 GB one)")


def add_stage_c_arguments(parser: argparse.ArgumentParser) -> None:
    """Stage C's own settings (`stage_c_settings`)."""
    parser.add_argument("--data-sentences", type=int, default=DATA_SENTENCES,
                        help=f"the data term's sentences of an update (default {DATA_SENTENCES}, every campaign's)")
    parser.add_argument("--batch-windows", type=int, default=BATCH_WINDOWS,
                        help=f"the windows flown in one batch (default {BATCH_WINDOWS}, every campaign's)")
    parser.add_argument("--traffic-hidden", type=int, default=TRAFFIC_HIDDEN,
                        help=f"the Traffic Attention's token network width (default {TRAFFIC_HIDDEN}, every campaign's)")
    parser.add_argument("--traffic-heads", type=int, default=TRAFFIC_HEADS,
                        help=f"the Traffic Attention's heads (default {TRAFFIC_HEADS}, every campaign's)")
    parser.add_argument("--select-seed", type=int, default=C_SELECT_SEED,
                        help=f"the seed of the selection readout's windows and numbers (default {C_SELECT_SEED}, C10's)")
    parser.add_argument("--data-weight", type=float, default=DATA_WEIGHT,
                        help="the data term's weight in each update (default: the code's before the setting; 0: read "
                             "without a gradient)")
    parser.add_argument("--data-readout", action="store_true",
                        help="at --data-weight 0, still read the data term without a gradient as a readout "
                             "(Settings.data_readout; every campaign's before 2026-11-28); default: not read")
    parser.add_argument("--kl-weight", type=float, default=KL_WEIGHT,
                        help=f"the weight of the pull to the KL reference (--kl-reference; the KL term) in each "
                             f"update (default {KL_WEIGHT:g}: every campaign's before it)")
    parser.add_argument("--kl-easy-weight", type=float, default=Settings.kl_easy_weight,
                        help="the weight of that pull on the rows of the easy windows, those landed in at least "
                             "--kl-easy-landed of their --continuations runs (default: --kl-weight on every row)")
    parser.add_argument("--kl-easy-landed", type=int, default=Settings.kl_easy_landed,
                        help=f"the landed runs from which a window is easy (default {Settings.kl_easy_landed})")
    parser.add_argument("--kl-reference", choices=KL_REFERENCES, default=Settings.kl_reference,
                        help=f"the model the KL term pulls toward: {BASE} (default, every campaign's before "
                             f"2026-12-17) or {START}, the campaign's start (with --start-campaign)")
    parser.add_argument("--dual-clip", type=float,
                        help="the surrogate's dual clip c, above 1 (Settings.dual_clip; default: none, every campaign's "
                             "before 2026-12-08)")
    parser.add_argument("--start-traffic", choices=START_TRAFFIC, default=KEPT,
                        help=f"with --start-campaign: {KEPT} (default, every campaign's before it) takes every weight "
                             f"of the round; {NEW} takes its prior alone, with new Traffic Attention modules")
    add_tied_arguments(parser)
    add_failed_extra_draws(parser)
    parser.add_argument("--failed-extra-temperature", type=float, default=Settings.failed_extra_temperature,
                        help="the speakers' temperature of the runs added to a failed window (with "
                             "--failed-extra-draws; default 1: the model's own distribution, every campaign's before "
                             "2026-12-12)")
    parser.add_argument("--failed-extra-landed", type=int, default=Settings.failed_extra_landed,
                        help="a window is given the added runs when a commanded aircraft landed in at most this many "
                             "of its --continuations runs (default 0: failed in every run, every campaign's before "
                             "2026-12-18)")
    parser.add_argument("--failed-extra-heated", choices=sorted(HEATED), default=Settings.failed_extra_heated,
                        help="the columns the added runs draw at --failed-extra-temperature, the others at 1 (default "
                             "all, every campaign's before 2026-12-13)")
    parser.add_argument("--distil-weight", type=float, default=Settings.distil_weight,
                        help="the success term's weight: the negative log-probability of each landed sentence of a group "
                             "that landed in no more than --distil-share of its runs, not clipped (default 0: none, "
                             "every campaign's before 2026-12-17)")
    parser.add_argument("--distil-share", type=float, default=Settings.distil_share,
                        help=f"the largest share of its runs a group may land in for the success term (default "
                             f"{Settings.distil_share:g})")
    add_hard_arguments(parser)
    parser.add_argument("--teach-lr", type=float, default=Settings.teach_lr,
                        help="the learning rate of the taught pass after a round's pass: the landed sentences of the "
                             "windows given added runs, teacher-forced (with --failed-extra-draws; default 0: none)")


def add_failed_extra_draws(parser: argparse.ArgumentParser) -> None:
    """The draws added to a failed window (D290), the same for stage C (`Settings`) and stage D (`MultiSettings`, the
    same default)."""
    parser.add_argument("--failed-extra-draws", type=int, default=Settings.failed_extra_draws,
                        help="D290: the runs added to a window with a commanded aircraft failed in every run (default "
                             "0: none)")


def add_tied_arguments(parser: argparse.ArgumentParser) -> None:
    """The settings of the spacing waste and the margin shortfall of a group whose rewards are all the same, the same
    for stage C (`Settings`) and stage D (`MultiSettings`, the same defaults); each default is every campaign's before
    it."""
    parser.add_argument("--waste-weight", type=float, default=Settings.waste_weight,
                        help="D277: the weight of the spacing waste (s) of a group whose rewards are all the same and "
                             "whose aircraft landed in every draw (default 0: none)")
    parser.add_argument("--waste-margin", type=float, default=Settings.waste_margin,
                        help="D282: the margin above the minimum spacing that wastes nothing, a share k of the minimum "
                             "(default 0: none)")
    parser.add_argument("--waste-reference", choices=WASTE_REFERENCES, default=Settings.waste_reference,
                        help="D298: what the spacing waste is measured against: the aircraft's record and its leader "
                             "(D277), or its leader alone (default record: every campaign's before it)")
    parser.add_argument("--waste-cap", type=float, default=Settings.waste_cap,
                        help="D298: the cap of the gap's part of the spacing waste, a share of the minimum spacing "
                             "(default: none)")
    parser.add_argument("--shortfall-weight", type=float, default=Settings.shortfall_weight,
                        help="D301: the weight of the margin shortfall (shares of the minimum x s) of a group whose "
                             "rewards are all the same (default 0: none)")
    parser.add_argument("--shortfall-margin", type=float, default=Settings.shortfall_margin,
                        help="D301: the band above the minimum separation in which a margin counts as a shortfall, a "
                             "share k of the minimum (default 0: no shortfall counted)")
    parser.add_argument("--shortfall-credit", choices=SHORTFALL_CREDITS, default=TIED,
                        help=f"how the margin shortfall is given: {TIED} (default, every campaign's before it: a term "
                             f"of tied groups, D301) or {ROWS} (in every group, row by row, D325; only with "
                             f"--shortfall-margin and --group-weight equal)")
    parser.add_argument("--shortfall-scale", choices=SHORTFALL_SCALES, default=SHORTFALL_SECONDS,
                        help=f"the unit of a sentence's margin shortfall (post.branches.SHORTFALL_SCALES): "
                             f"{SHORTFALL_SECONDS} (default, every campaign's before it: shares of the minimum x s) or "
                             f"{SHORTFALL_PER_RECORD} (divided by the aircraft's record time in its window; only with "
                             f"--shortfall-margin; its weight measured again)")
    parser.add_argument("--group-weight", choices=GROUP_WEIGHTS, default=SPREAD,
                        help="each group's weight in the pass: spread (default, every campaign's of stage D and every "
                             "one of stage C since 2026-10-18: its advantages over its rewards' standard deviation) or "
                             "equal (as they are; the mixed forced go-around and --shortfall-credit rows take it)")


def stage_c_settings(args: argparse.Namespace, start: dict[str, Any] | None) -> Settings:
    """Stage C's settings of `add_shared_arguments`' and `add_stage_c_arguments`' ``args`` with the start ``start``:
    standard GRPO and the one value left of each setting of an archived design (`round_settings.C_KEPT`)."""
    return Settings(rounds=args.rounds, per_kind=window_counts(args), batch_windows=args.batch_windows,
                    continuations=args.continuations, seed=args.seed, prior_lr=args.prior_lr,
                    traffic_lr=args.traffic_lr, weight_decay=args.weight_decay, update_groups=args.update_groups,
                    data_sentences=args.data_sentences, select_per_airport=args.select_per_airport,
                    traffic_hidden=args.traffic_hidden, traffic_heads=args.traffic_heads, start=start, method=GRPO,
                    select_seed=args.select_seed, clip_norm=args.clip_norm, epochs=args.epochs,
                    dual_clip=args.dual_clip, front_attention=args.front_attention, cpu_batches=args.cpu_batches, cpu_period=args.cpu_period,
                    gpu_squares=args.gpu_squares, data_weight=args.data_weight, data_readout=args.data_readout,
                    mask_contract=contract_given(args).name,
                    recorded_traffic=recorded_traffic_of(args), executor_variation=variation_of(args),
                    forced_go_around=forced_of(args), recorded_losses=args.recorded_losses, kl_weight=args.kl_weight,
                    kl_easy_weight=args.kl_easy_weight, kl_easy_landed=args.kl_easy_landed,
                    start_traffic=args.start_traffic, shortfall_margin=args.shortfall_margin,
                    shortfall_weight=args.shortfall_weight, waste_weight=args.waste_weight,
                    waste_margin=args.waste_margin, waste_reference=args.waste_reference, waste_cap=args.waste_cap,
                    group_weight=args.group_weight, shortfall_credit=args.shortfall_credit,
                    shortfall_scale=args.shortfall_scale,
                    failed_extra_draws=args.failed_extra_draws,
                    failed_extra_temperature=args.failed_extra_temperature,
                    failed_extra_heated=args.failed_extra_heated, failed_extra_landed=args.failed_extra_landed,
                    distil_weight=args.distil_weight,
                    distil_share=args.distil_share, kl_reference=args.kl_reference, update_order=args.update_order,
                    **hard_of(args), teach_lr=args.teach_lr,
                    start_scores=args.start_scores,
                    decay_scope=args.decay_scope, **C_KEPT)


def variation_of(args: argparse.Namespace) -> VariationSetting | None:
    """The setting ``executor_variation`` of `add_shared_arguments`' ``args``: None without ``--variation-seed`` and
    ``--variation-floor``; the two go together."""
    if (args.variation_seed is None) != (args.variation_floor is None):
        raise ValueError("--variation-seed and --variation-floor go together")
    return None if args.variation_seed is None else VariationSetting(args.variation_seed, args.variation_floor)


def forced_of(args: argparse.Namespace) -> ForcedGoAround | None:
    """The setting ``forced_go_around`` of `add_shared_arguments`' ``args``: None without ``--forced-go-around-seed``
    and ``--forced-go-around-share``; the two go together."""
    if (args.forced_go_around_seed is None) != (args.forced_go_around_share is None):
        raise ValueError("--forced-go-around-seed and --forced-go-around-share go together")
    if args.forced_go_around_seed is None and (args.forced_go_around_runs, args.forced_go_around_weight) != (None, None):
        raise ValueError("--forced-go-around-runs and --forced-go-around-weight need --forced-go-around-seed")
    return (None if args.forced_go_around_seed is None
            else ForcedGoAround(args.forced_go_around_seed, args.forced_go_around_share, args.forced_go_around_runs,
                                args.forced_go_around_weight))


def add_recorded_traffic_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags of the setting ``recorded_traffic`` (`recorded_traffic_of`): a campaign's (`add_shared_arguments`)
    and a census's (``post_windows``)."""
    parser.add_argument("--recorded-traffic", choices=LEVELS, default=ARRIVALS,
                        help="the kinds of recorded aircraft of the scenes (traffic_windows.traffic_levels): arrivals "
                             "(default, every campaign's before it), departures (+ departures), all (+ every other "
                             "track in the ring); above arrivals with --recorded-traffic-artefact")
    parser.add_argument("--recorded-traffic-artefact", type=Path,
                        help="the recorded-traffic artefact of --instructions (run_ts.py recorded_traffic, C41)")
    parser.add_argument("--judge-contract", choices=JUDGES_ABOVE_ARRIVALS, help=JUDGE_HELP)


def recorded_traffic_of(args: argparse.Namespace) -> RecordedTraffic:
    """The setting ``recorded_traffic`` of `add_shared_arguments`' ``args`` (the artefact named as a record names it)."""
    artefact = args.recorded_traffic_artefact
    return RecordedTraffic(args.recorded_traffic, None if artefact is None else repo_relative(artefact.resolve()),
                           args.judge_contract)
