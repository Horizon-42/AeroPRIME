"""Stage D's parts of the campaign round (`stage_d`), the multi-aircraft post-training: drawing the runs of a batch, the
model of a round, the start and the identities, and the command line that a campaign and its profile share.

Design: multi_control.md §3–§5, §7 (D146, D164, D166, D200, D212, D218, D221, D232, D259, D260); outline.md (D7).
"""

from __future__ import annotations


import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.campaign.grpo_round import Rules, sampled_round
from ts_transformer.campaign.multi_draw import draw_windows, loop_options, span_batches, span_kinds
from ts_transformer.campaign.multi_readout import read_batch, selection_readout, selection_windows
from traffic_windows.record import window_record
from ts_transformer.campaign.point_values import Values
from ts_transformer.campaign.multi_settings import (
    D_KEPT, MULTI_CAMPAIGN_SCHEMA, MULTI_CHECKPOINT_SCHEMA, MultiSettings, multi_settings_of, require_not_retired,
    reversals_read, span_counts,
)
from traffic_windows.kind_names import COMPRESSED_C_MIN, FURTHER_C_MIN
from ts_transformer.campaign.round_loop import (
    Stage, held_identity, pass_memory_of, round_done, round_start, settings_of, source_campaign,
    speak_round, start_checkpoint, start_model, start_of, traffic_model,
)
from ts_transformer.campaign.round_pass import group_scale, piece_packing, train_pass
from ts_transformer.campaign.arguments import add_shared_arguments, window_counts
from ts_transformer.campaign.round_settings import Context, GRPO
from traffic_windows.kinds import A_OPPOSITE_DEG
from ts_transformer.campaign.round_speak import save_batch_file
from io_utils import file_sha256
from ts_transformer.campaign.multi_replay import with_replayed
from ts_transformer.multi import credit
from ts_transformer.multi.joint import JointConfig, add_joint_attention
from ts_transformer.multi.spacing import WASTE_REFERENCES
from traffic_windows.scene import Window
from ts_transformer.post.traffic_attention import TrafficConfig, parameter_groups
from ts_transformer.prior.cache import MERGED
from ts_transformer.prior.model import Prior
from vocabulary.masks.procedure import PROCEDURE_MASKS, opens_under_today
from vocabulary.masks.separation import TIERS
from vocabulary.masks.speed import LEAST_GAP, IFR_SEPARATION
from ts_transformer.repo_layout import REPO_ROOT, repo_relative, this_checkout


# ---- the speaking
def speak_batch(model: Prior, context: Context, windows: Sequence[Window], places: Sequence[int],
                settings: MultiSettings, round_: int, directory: Path, k: int) -> dict[str, Any]:
    """Batch ``k`` of a round (the windows at ``places``): its ``continuations`` runs under stage D's rules and loop
    (module docstring; `grpo_round.sampled_round`, standard GRPO), its groups written to ``groups_<k>.pt`` (the
    informative ones, and with `reversals_read` and a reversal, waste, late or shortfall weight the groups of equal
    rewards whose reversals, spacing wastes, times to a loss of separation or margin shortfalls differ),
    and its record (`round_loop.speak_round`'s sums, of every commanded aircraft, run 0's ends; besides, the outcomes
    over all runs, the windows with a failed aircraft (``unlanded``, D302) and the counts of the conflict credit, the
    reversals, the spacing wastes, the times to a loss of separation, the margin shortfalls (D301, with a
    ``shortfall_margin``), the points' values and the draws added to failed windows (D290) where the campaign has
    them)."""
    batch = [windows[p] for p in places]
    common = dict(split="train",
                  rules=Rules(**credit.rules(settings.seed, round_)),
                  loop_options={**loop_options(context), "attention": settings.front_attention,
                                "shortfall_margin": settings.shortfall_margin},
                  whole_windows=True)
    data = (model, context.start_loop("train", batch), batch, places, context.loop_inputs("train"))
    values = (Values(tuple(settings.value_depths_s), settings.value_continuations,
                     lambda place, member, d, tick, k: credit.value_numbers(settings.seed, round_, place, member,
                                                                            d, tick, k))
              if settings.value_depths_s else None)
    found = sampled_round(*data, draws=settings.continuations, conflict_credit=True,
                          values=values, draws_together=context.draws_together, copy_rows=context.copy_rows,
                          waste_margin=settings.waste_margin, waste_reference=settings.waste_reference,
                          waste_cap=settings.waste_cap,
                          temperature=settings.speak_temperature,
                          failed_extra_draws=settings.failed_extra_draws, **common)
    informative = [g for g in found.groups if g.informative]
    tied = ({id(g): a for g in found.groups if (a := g.reversal_advantages(1.0)) is not None}
            if reversals_read(settings) else {})                  # each tied group's reversals less its mean, negated
    wasted = ({id(g): a for g in found.groups if (a := g.waste_advantages(1.0)) is not None}
              if reversals_read(settings) else {})                # each tied group's wastes less its mean, negated
    late = ({id(g): a for g in found.groups if (a := g.late_advantages(1.0)) is not None}
            if reversals_read(settings) else {})                  # each failed group's times to its loss less its mean
    short = ({id(g): a for g in found.groups if (a := g.shortfall_advantages(1.0)) is not None}
             if reversals_read(settings) else {})                 # each tied group's shortfalls less its mean, negated
    units = [g for g in found.groups if g.informative or settings.reversal_weight and id(g) in tied
             or settings.waste_weight and id(g) in wasted or settings.late_weight and id(g) in late
             or settings.shortfall_weight and id(g) in short]
    save_batch_file(units, directory / f"groups_{k}.pt")
    anchors = {w.signal_index for w in batch}              # a window's count is in each of its aircraft's ends
    searched: dict[str, Any] = {"draw_outcomes": found.draw_outcomes}
    if reversals_read(settings):
        searched |= {"reversal_groups": len(tied), "reversal_sentences": sum(len(a) for a in tied.values()),
                     "reversal_deviation": float(sum(np.abs(a).sum() for a in tied.values())),
                     "waste_groups": len(wasted), "waste_sentences": sum(len(a) for a in wasted.values()),
                     "waste_deviation": float(sum(np.abs(a).sum() for a in wasted.values())),
                     "late_groups": len(late), "late_sentences": sum(len(a) for a in late.values()),
                     "late_deviation": float(sum(np.abs(a).sum() for a in late.values())),
                     "outcome_push": float(sum(np.abs(g.advantages()).sum()
                                               * group_scale(g)
                                               for g in informative))}
        if settings.shortfall_margin:
            searched |= {"shortfall_groups": len(short), "shortfall_sentences": sum(len(a) for a in short.values()),
                         "shortfall_deviation": float(sum(np.abs(a).sum() for a in short.values()))}
    searched |= {"partnered_groups": found.partnered_groups}
    if settings.speed_mask == LEAST_GAP:          # D307: the rows where the mask acted, and those with a held leader
        searched |= {"speed_mask_rows": sum(r.speed_mask_rows for r in found.first),
                     "speed_mask_held_rows": sum(r.speed_mask_held_rows for r in found.first)}
    if settings.speed_mask == IFR_SEPARATION:  # the rows where the mask acted, by tier, and its
        searched |= {"speed_mask_rows": sum(r.speed_mask_rows for r in found.first),   # fallbacks; the
                     "separation_tier_rows": [sum(r.separation_tier_rows[i] for r in found.first)   # go-arounds
                                              for i in range(len(TIERS))],         # forced, and those not permitted
                     "final_go_around_rows": [sum(r.final_go_around_rows[i] for r in found.first) for i in range(2)]}
    if settings.failed_extra_draws:
        searched |= {"extra_windows": found.extra_windows, "failed_aircraft": found.failed_aircraft,
                     "rescued_aircraft": found.rescued_aircraft, "extra_outcomes": found.extra_outcomes}
    if settings.value_depths_s:
        searched |= {"value_windows": found.value_windows, "value_points": found.value_points,
                     "value_copies": found.value_copies, "value_differed": found.value_differed,
                     "valued_sentences": found.valued_sentences}
    return {"groups": len(found.groups), "informative_groups": len(informative),
            "spoken_again": len(found.spoken_again), "differed": list(found.differed),
            "reward_sum": sum(r.reward for r in found.first),
            "faulty_steps": sum(r.faulty_steps for r in found.first if r.index in anchors),    # once a window
            "losses_reading_fault": sum(r.loss_reads_fault for r in found.first),
            "outcomes": dict(Counter(r.outcome for r in found.first)), "unlanded": list(found.unlanded), **searched}


def round_model(context: Context, settings: MultiSettings, out: Path, round_: int) -> Prior:
    """The model of stage D's campaign ``out`` after round ``round_`` (its checkpoint), in eval mode, refused by name
    unless its identity is this campaign's: stage D's format, the start's identity on this base, procedure masks that
    open under today's (`opens_under_today`), the seed, the spans and their counts, the kinds, c_min, the joint module,
    the windows' rule and that round."""
    model, _ = stage_d().start_model(context, settings)
    state = torch.load(out / f"round_{round_}" / "checkpoint.pt", weights_only=False, map_location=context.device)
    held = held_identity(state["identity"])
    expected = {"schema": MULTI_CHECKPOINT_SCHEMA, "seed": settings.seed,
                "spans_s": list(settings.spans_s), "per_kind": settings.per_kind, "per_span": span_counts(settings),
                "c_min": settings.c_min, **joint_identity(settings), **windows_identity(settings)}
    start = start_identity(context, settings)
    if ({k: held[k] for k in expected if k in held} != expected or held["start"] != start   # a key missing differs
            or not opens_under_today(held["procedure_masks"])
            or start_base(held["start"]) != context.base_identity or held["rounds"] != round_ + 1):
        raise ValueError(f"{out}/round_{round_}: a checkpoint of another start, base, masks, settings or "
                         f"round than this campaign's")
    model.load_state_dict(state["model"])
    return model.eval()


def of_stage_d(campaign: Path) -> bool:
    """Whether ``campaign`` is a campaign of stage D (a campaign can start from one of its rounds), by its record's
    format; a retired format of stage D is refused by name."""
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    require_not_retired(record)
    return record["schema"] == MULTI_CAMPAIGN_SCHEMA


def multi_source_campaign(campaign: Path, round_: int, *, formal: bool) -> MultiSettings:
    """The settings of the stage D campaign that a start comes from, refused by name (as `round_loop.source_campaign`'s
    rules) unless its round ``round_`` is done and, for a formal campaign (``formal``), it is not a smoke one."""
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    settings = multi_settings_of(record)
    if formal and record["inputs"]["smoke"]:
        raise ValueError(f"{campaign} is a smoke campaign: a formal campaign does not start from it")
    if not round_done(campaign, round_):
        raise ValueError(f"{campaign} holds no checkpoint of round {round_}")
    return settings


def multi_start_of(campaign: Path, round_: int, *, formal: bool) -> dict[str, Any]:
    """The setting of a start from round ``round_`` of stage D's campaign ``campaign``, as `round_loop.start_of`'s
    (the campaign repository-relative, the round, its checkpoint's sha256); the source's rules
    (`multi_source_campaign`) refused by name first."""
    multi_source_campaign(campaign, round_, formal=formal)
    return {"campaign": repo_relative(this_checkout(campaign)), "round": round_,
            "checkpoint_sha256": file_sha256(campaign / f"round_{round_}" / "checkpoint.pt")}


def start_identity(context: Context, settings: MultiSettings) -> dict[str, Any]:
    """The identity of a campaign's start in its checkpoints: from the base model, the base's identity and the traffic
    shape; from a round of stage C or of stage D, that round's checkpoint identity as today's formats read it
    (`held_identity`: the count of its rounds, its own start's the same)."""
    if settings.start is None:
        return {"base": context.base_identity,
                "traffic": TrafficConfig(settings.traffic_hidden, settings.traffic_heads).to_dict()}
    stored = torch.load(start_checkpoint(settings.start), weights_only=False, map_location="cpu")["identity"]
    return held_identity(stored)


def start_base(identity: Mapping[str, Any]) -> Any:
    """The base model's identity in a start's identity (`start_identity`): its own (the base's, or a round of stage
    C's), or for a round of stage D (whose identity holds its own start's) its start's."""
    return identity["base"] if "base" in identity else start_base(identity["start"])


def joint_identity(settings: MultiSettings) -> dict[str, Any]:
    """The part of a checkpoint's identity for Joint Control Attention (the joint module): its shape."""
    return {"joint": JointConfig(settings.joint_heads).to_dict()}


def windows_identity(settings: MultiSettings) -> dict[str, Any]:
    """The windows' part of a checkpoint's identity: the rule of its windows (aligned with stage C, aircraft in the air
    at t0 taken over), and the range of c of its windows compressed further where it has them (their counts are in its
    counts by span, `span_counts`)."""
    further = {"compressed_further_c": [FURTHER_C_MIN, COMPRESSED_C_MIN]} if settings.compressed_further else {}
    return {"windows": settings.windows, **further}


def pass_options(context: Context, settings: MultiSettings) -> dict[str, Any]:
    """The options of stage D's pass (`round_pass.train_pass`): no data term (the user, 2026-11-17)."""
    return dict(clip_norm=settings.clip_norm, epochs=settings.epochs, data_term=False,
                dual_clip=settings.dual_clip,
                reversal_weight=settings.reversal_weight, waste_weight=settings.waste_weight,
                late_weight=settings.late_weight, shortfall_weight=settings.shortfall_weight,
                windows_per_piece=settings.windows_per_piece, packing=packing_of(context, settings),
                carry_groups=settings.carry_groups, kl_weight=settings.kl_weight)


def packing_of(context: Context, settings: MultiSettings) -> tuple[Any, int] | None:
    """The pass's packing of its pieces by memory (`round_pass.update_pairs`): the profile's fit
    (`Context.piece_memory`) and `MultiSettings.piece_gib` in bytes; None without ``piece_gib``. Refused by name
    where no fit is given."""
    if settings.piece_gib is None:
        return None
    if context.piece_memory is None:
        raise SystemExit(f"piece_gib {settings.piece_gib}: the pieces are packed by the profile's fit of their memory, "
                         f"and none is given (a profile measured with --piece-gib, on a GPU)")
    return piece_packing(context.piece_memory, settings.piece_gib)


# ---- the stage
def stage_d() -> Stage:
    """Stage D's parts of a round (module docstring)."""
    #: the start's identity, read once (the bytes were checked when the campaign started, `round_start`)
    started: dict[str, Any] = {}

    def shaped(context: Context, settings: MultiSettings) -> Prior:
        """The model of stage D's shape: from the base model, the base with zero-output Traffic Attention modules of
        the campaign's seed and traffic shape (`round_loop.traffic_model`); from a round of stage C, stage C's start
        model of the source campaign's settings; then Joint Control Attention (its output at zero). From a round of
        stage D, the source campaign's own shape (its module trained), of this campaign's joint heads."""
        if settings.start is None:
            model = traffic_model(context, settings.seed, TrafficConfig(settings.traffic_hidden, settings.traffic_heads))
        elif of_stage_d(this_checkout(settings.start["campaign"])):         # stage D: the source's own shape
            source_d = multi_source_campaign(this_checkout(settings.start["campaign"]), settings.start["round"],
                                             formal=context.formal)
            if source_d.joint_heads != settings.joint_heads:
                raise ValueError(f"{settings.start['campaign']}: its joint_heads {source_d.joint_heads}, not this "
                                 f"campaign's {settings.joint_heads} (a start from stage D keeps its shape, D218)")
            return shaped(context, source_d)
        else:
            source = settings_of(source_campaign(this_checkout(settings.start["campaign"]), settings.start["round"],
                                                 formal=context.formal))
            model, _ = start_model(context, source)
        add_joint_attention(model, JointConfig(settings.joint_heads))  # its output at 0
        return model.to(context.device).eval()

    def optimizer_of(model: Prior, settings: MultiSettings) -> torch.optim.Optimizer:
        return torch.optim.AdamW(parameter_groups(model, settings.prior_lr, settings.traffic_lr),
                                 weight_decay=settings.weight_decay)

    def shape(context: Context, settings: MultiSettings) -> tuple[Prior, torch.optim.Optimizer]:
        model = shaped(context, settings)
        return model, optimizer_of(model, settings)

    def start(context: Context, settings: MultiSettings) -> tuple[Prior, torch.optim.Optimizer]:
        if settings.start is None:                                     # the start is the shaped base itself
            return shape(context, settings)
        campaign = this_checkout(settings.start["campaign"])
        if of_stage_d(campaign):                                       # stage D: as `round_loop.round_start`'s rules
            if file_sha256(start_checkpoint(settings.start)) != settings.start["checkpoint_sha256"]:
                raise ValueError(f"{start_checkpoint(settings.start)}: not the checkpoint the campaign started from "
                                 f"(its sha256 is not the recorded one)")
            source_d = multi_source_campaign(campaign, settings.start["round"], formal=context.formal)
            if source_d.seed == settings.seed:
                raise ValueError(f"{campaign}: its seed is {settings.seed}; a campaign from a round takes another seed, "
                                 f"so that its rounds draw new windows (D162)")
            source = round_model(context, source_d, campaign, settings.start["round"])
            identity = start_identity(context, settings)
        else:
            source, identity = round_start(context, settings.start, settings.seed)    # stage C: refused by name
        model = shaped(context, settings)
        model.load_state_dict({**model.state_dict(), **source.state_dict()})   # the round's (stage C: the joint module at 0)
        started["identity"] = identity
        return model, optimizer_of(model, settings)

    def identity(context: Context, settings: MultiSettings, out: Path, rounds: int) -> dict[str, Any]:
        if "identity" not in started:                                 # a resumed campaign, or a start from the base
            started["identity"] = start_identity(context, settings)
        return {"schema": MULTI_CHECKPOINT_SCHEMA, "start": started["identity"], "procedure_masks": PROCEDURE_MASKS,
                "seed": settings.seed,
                "spans_s": list(settings.spans_s), "per_kind": settings.per_kind, "per_span": span_counts(settings),
                "c_min": settings.c_min, **joint_identity(settings), **windows_identity(settings),
                "rounds": rounds}

    def draw(context: Context, settings: MultiSettings, round_: int, campaign: Path | None = None
             ) -> tuple[list[Window], dict[str, Any]]:
        """The round's own draw with the round's numbers, then the failed windows of the round before flown again
        (`multi_replay.with_replayed`, D302; ``campaign``: the campaign's directory, which only they read)."""
        own = draw_windows(context, settings, np.random.default_rng([settings.seed, round_]))
        return with_replayed(*own, context, settings, round_, campaign)

    return Stage(start_model=shape, start=start, identity=identity, draw=draw,
                 speak=lambda *args, stage, launch: speak_round(*args, stage=stage, launch=launch),
                 selection=lambda context, settings, split: selection_windows(context, settings, split),
                 readout=selection_readout, record=window_record, speak_batch=speak_batch, read_batch=read_batch,
                 batches=span_batches, kinds=span_kinds,
                 readout_devices=lambda settings: settings.readout_devices,
                 train=lambda model, context, optimizer, directory, settings, rng:
                 train_pass(model, context, optimizer, directory, settings, rng, **pass_options(context, settings)),
                 pass_memory=lambda context, settings, directory, stage:
                 pass_memory_of(context, settings, directory, stage, windows_per_piece=settings.windows_per_piece,
                                piece_gib=settings.piece_gib, data_term=False))


#: Stage D's spans, s, the most commanded aircraft of a batch of each span and the selection readout's windows of each
#: span of each airport: every campaign's (`add_arguments`' defaults).
#: Thesis: T_w (design symbols.md).
SPANS_S = (300.0, 600.0, 1200.0)
BATCH_ROWS = (64, 32, 24)
D_SELECT_PER_AIRPORT = 100
#: The seed of stage D's selection readout: every campaign's since D219 (2026-10-17), so that every campaign reads the
#: same select windows; the heads of the joint module: every campaign's since D264 (version 2 from base A; 6 before).
D_SELECT_SEED = 2035
D_JOINT_HEADS = 4


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """A campaign of stage D's settings (`settings_from`): the options it shares with stage C
    (`arguments.add_shared_arguments`, ``select_per_airport`` `D_SELECT_PER_AIRPORT`, ``front_attention`` `MERGED`) and
    its own; its profile (`multi_profile`) takes them too."""
    add_shared_arguments(parser, select_per_airport=D_SELECT_PER_AIRPORT, front_attention=MERGED)
    parser.add_argument("--traffic-hidden", type=int, help="D200: a start from the base: the traffic shape's hidden width")
    parser.add_argument("--traffic-heads", type=int, help="D200: a start from the base: the traffic shape's heads")
    parser.add_argument("--spans-s", type=float, nargs="+", default=list(SPANS_S),
                        help=f"the spans L, s, increasing (D146; default {' '.join(f'{s:g}' for s in SPANS_S)}, every "
                             f"campaign's)")
    parser.add_argument("--batch-rows", type=int, nargs="+", default=list(BATCH_ROWS),
                        help=f"the most commanded aircraft flown in one batch of each span, in the order of --spans-s "
                             f"(default {' '.join(map(str, BATCH_ROWS))}, every campaign's)")
    parser.add_argument("--gpu-batch-rows", type=int, nargs="+", default=[],
                        help="the most commanded aircraft of a batch spoken on the speak device, of each span: the "
                             "batches of --batch-rows that the rule gives it merged up to these (default: no merge)")
    parser.add_argument("--joint-heads", type=int, default=D_JOINT_HEADS,
                        help=f"D212: the heads of the module that reads the other commanded aircraft of a window at the "
                             f"same tick (default {D_JOINT_HEADS}, every campaign's since D264)")
    parser.add_argument("--dual-clip", type=float, default=MultiSettings.dual_clip,
                        help="D219: the surrogate's dual clip c > 1: a word of a negative advantage adds at most -c*A "
                             "(default: none)")
    parser.add_argument("--select-seed", type=int, default=D_SELECT_SEED,
                        help=f"D219: the seed of the selection readout's windows and numbers, so that campaigns of "
                             f"other seeds read the same windows (default {D_SELECT_SEED}, every campaign's since D219)")
    parser.add_argument("--compressed-further", type=int, default=MultiSettings.compressed_further,
                        help="D259: the windows of a round compressed further, c in "
                             f"[{FURTHER_C_MIN:g}, {COMPRESSED_C_MIN:g}) (default 0: none)")
    parser.add_argument("--windows-per-piece", type=int, default=MultiSettings.windows_per_piece,
                        help="D268: the windows of a piece of an update in the pass (default 1: a piece a window)")
    parser.add_argument("--piece-gib", type=float, default=MultiSettings.piece_gib,
                        help="the pieces of an update packed by their estimated GPU memory, each within this many GiB "
                             "(the profile's fit; with --windows-per-piece 1); default: --windows-per-piece windows a "
                             "piece")
    parser.add_argument("--carry-groups", action="store_true",
                        help="D274: a groups file's groups past its last full update go into the next file's updates "
                             "(default: each file's last update may hold fewer)")
    parser.add_argument("--reversal-weight", type=float, default=MultiSettings.reversal_weight,
                        help="D260, with no values: the weight of the "
                             "reversals of a group whose rewards are all the same (default 0: none)")
    parser.add_argument("--waste-weight", type=float, default=MultiSettings.waste_weight,
                        help="D277, with no values: the weight of the spacing waste (s) of a group whose rewards are all "
                             "the same and whose aircraft landed in every draw (default 0: none)")
    parser.add_argument("--waste-margin", type=float, default=MultiSettings.waste_margin,
                        help="D282: the margin above the minimum spacing that wastes nothing, a share k of the minimum "
                             "(default 0: none)")
    parser.add_argument("--waste-reference", choices=WASTE_REFERENCES, default=MultiSettings.waste_reference,
                        help="D298: what the spacing waste is measured against: the aircraft's record and its leader "
                             "(D277), or its leader alone (default record: every campaign's before it)")
    parser.add_argument("--waste-cap", type=float, default=MultiSettings.waste_cap,
                        help="D298: the cap of the gap's part of the spacing waste, a share of the minimum spacing "
                             "(default: none)")
    parser.add_argument("--late-weight", type=float, default=MultiSettings.late_weight,
                        help="D280, with no values: the weight of the time to a loss of separation (s) of a group whose "
                             "rewards are all 0 and whose aircraft lost separation in every draw (default 0: none)")
    parser.add_argument("--shortfall-weight", type=float, default=MultiSettings.shortfall_weight,
                        help="D301, with no values: the weight of the margin shortfall (shares of the minimum x s) of "
                             "a group whose rewards are all the same (default 0: none)")
    parser.add_argument("--shortfall-margin", type=float, default=MultiSettings.shortfall_margin,
                        help="D301: the band above the minimum separation in which a margin counts as a shortfall, a "
                             "share k of the minimum (default 0: no shortfall counted)")
    parser.add_argument("--replay-windows", type=int, default=MultiSettings.replay_windows,
                        help="D302: the most windows of the round before, with a commanded aircraft that did not land, "
                             "that a round flies again after its own draw (default 0: none)")
    parser.add_argument("--a-without-opposite", action="store_true",
                        help=f"D306: window A draws no flight landing against the commanded flight's direction (a "
                             f"runway course more than {A_OPPOSITE_DEG:g} deg from its recorded runway's; default: any "
                             f"flight)")
    parser.add_argument("--kl-weight", type=float, default=MultiSettings.kl_weight,
                        help=f"D297: the weight of the pull to the base (the KL term) in each update (default "
                             f"{MultiSettings.kl_weight:g}: every campaign's before it)")
    parser.add_argument("--speak-temperature", type=float, default=MultiSettings.speak_temperature,
                        help="D288: the speakers' temperature of a round's runs; the loss weighs each word by its "
                             "truncated importance weight (default 1: the model's own distribution)")
    parser.add_argument("--failed-extra-draws", type=int, default=MultiSettings.failed_extra_draws,
                        help="D290: the runs added to a window with a commanded aircraft failed in every run (default "
                             "0: none)")
    parser.add_argument("--value-depths-s", type=float, nargs="+", default=[],   # mirror of the field's default factory
                        help="D236: the depths of the points before each loss of separation, s (default: no point)")
    parser.add_argument("--value-continuations", type=int, default=MultiSettings.value_continuations,
                        help="D236: the copies of a window at each point")


def start_from(args: argparse.Namespace, *, formal: bool) -> dict[str, Any] | None:
    """The start of `add_arguments`' ``args``: None (the base model) without ``--start-campaign``; else the record of
    that round (`round_loop.start_of`, or `multi_start_of` for a campaign of stage D; the source's rules refused by
    name, ``formal`` as there). ``--start-campaign`` and
    ``--start-round`` go together, the traffic shape with the base only (refused by name)."""
    if (args.start_campaign is None) != (args.start_round is None):
        raise ValueError("--start-campaign and --start-round go together (a round of stage C or D; neither: the base)")
    given = (args.traffic_hidden, args.traffic_heads)
    if (args.start_campaign is None and None in given) or (args.start_campaign is not None and given != (None, None)):
        raise ValueError("--traffic-hidden and --traffic-heads go with a start from the base (D200); a start from a "
                         "round of stage C takes its campaign's traffic shape (D164)")
    if args.start_campaign is None:
        return None
    source = args.start_campaign if args.start_campaign.is_absolute() else REPO_ROOT / args.start_campaign
    if of_stage_d(source):                                                    # a campaign of stage D
        return multi_start_of(source, args.start_round, formal=formal)
    return start_of(source, args.start_round, formal=formal)


def settings_from(args: argparse.Namespace, start: dict[str, Any] | None) -> MultiSettings:
    """The settings of `add_arguments`' and `arguments.add_shared_arguments`' ``args`` with the start ``start``
    (`start_from`): standard GRPO, stage C's least c of a compressed window and the one value left of each setting of
    an archived design (`D_KEPT`)."""
    return MultiSettings(rounds=args.rounds, per_kind=window_counts(args),
                         spans_s=args.spans_s, c_min=COMPRESSED_C_MIN, batch_rows=args.batch_rows,
                         continuations=args.continuations, seed=args.seed, prior_lr=args.prior_lr,
                         traffic_lr=args.traffic_lr, weight_decay=args.weight_decay, update_groups=args.update_groups,
                         select_per_airport=args.select_per_airport, start=start,
                         front_attention=args.front_attention, cpu_batches=args.cpu_batches, cpu_period=args.cpu_period,
                         gpu_squares=args.gpu_squares,
                         gpu_batch_rows=args.gpu_batch_rows,
                         traffic_hidden=args.traffic_hidden, traffic_heads=args.traffic_heads,
                         joint_heads=args.joint_heads, clip_norm=args.clip_norm, dual_clip=args.dual_clip,
                         select_seed=args.select_seed, method=GRPO, value_depths_s=args.value_depths_s,
                         value_continuations=args.value_continuations, epochs=args.epochs,
                         compressed_further=args.compressed_further, reversal_weight=args.reversal_weight,
                         waste_weight=args.waste_weight, waste_margin=args.waste_margin,
                         waste_reference=args.waste_reference, waste_cap=args.waste_cap,
                         late_weight=args.late_weight, shortfall_weight=args.shortfall_weight,
                         shortfall_margin=args.shortfall_margin, replay_windows=args.replay_windows,
                         a_without_opposite=args.a_without_opposite,
                         kl_weight=args.kl_weight,
                         speak_temperature=args.speak_temperature, failed_extra_draws=args.failed_extra_draws,
                         windows_per_piece=args.windows_per_piece, piece_gib=args.piece_gib,
                         carry_groups=args.carry_groups, procedure_rules=args.procedure_rules,
                         speed_mask=args.speed_mask, **D_KEPT)
