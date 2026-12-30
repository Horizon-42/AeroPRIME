"""A chosen round of a stage D campaign read on a list of a fixed multi-aircraft window set: the read every reader of a
fixed list runs (`campaign_test`'s readout, `evaluation.windows.two_tier`'s window tracks; the user, 2026-11-18: the
general program calls the two-tier model's own reading and judging).

THE WINDOWS are a list of a fixed set (`traffic_windows.fixed_sets`; ``real`` or ``augmented``), read after the set's
checksum (`traffic_windows.record.checked_list`) and rebuilt by the window layer from each record
(`fixed_sets.rebuilt`) on the set's split of its artefact, as the optimizer's and the baselines' reads rebuild them.
Every window is read. A list of the val days is of the campaign's own artefact. A list of the test days is read only
with ``--test``; its test artefact is opened from the campaign's artefact (`labeller.artefact.opened_from`): the test
days of its airports, or a held-out airport (KAUS, D296), on which the prior flies with that airport's own candidates
(`prior.checkpoint.open_prior`).

EACH WINDOW is flown as stage D's readout flies a window (`multi_readout.read_batch`: its first run, each aircraft's
numbers of draw 0 by its place) and judged as it judges one (the landing judge while it flies, the separation judge
again on the states flown, `multi_readout.window_losses_of`), with the commanded aircraft the two-tier model flies
(`campaign.flyable.flown`: an aircraft taken over at t0 that the start does not take over is replayed from its record,
as traffic). Such an aircraft was never taken over: its outcome is ``not_flown: <reason>``, counted, and left out of the
shares, which are of the aircraft flown.

THE PROCEDURE RULES are the campaign's own (`MultiSettings.procedure_rules`) unless ``--procedure-rules`` names other
ones (the user, 2026-11-16: D309 r10 read again under the full procedure mask); THE SPEED MASK is the campaign's own
(`MultiSettings.speed_mask`) unless ``--speed-mask`` names another (the user, 2026-11-18: D309 r7 read under the
separation mask), the two refused by name where `vocabulary.masks.speed.require_speed_mask` refuses them.

A MODULE SWITCHED OFF (``--switched-off``, an ablation at reading time): ``traffic``, the output layer of every Traffic
Attention module set to zero (`post.traffic_attention.traffic_off`): its Traffic Attention reads no other aircraft, its
Joint Control Attention unchanged; ``joint``, the output layer of every Joint Control Attention module set to zero
(`multi.joint.joint_off`): no commanded aircraft reads the rows of the others, its Traffic Attention unchanged. Every
other weight is the round's.

A list is read from a clean tree, of a formal campaign. THE TEST READ (``--test``) is once a model, reader, list, rules,
speed mask and switch: claimed in the test artefact's ledger before the windows are opened (reader ``<reader>_<list>``, under rules
other than the campaign's ``_<rules>`` added, under another speed mask ``_<mask>``, with a module switched off
``_<module>_off``, `labeller.test_reads`; the
model the round's checkpoint), spent by the reader once it has written its read. The round's checkpoint is checked
against the campaign first; no conformance check runs here (they run at the campaign's start, in the tests and by
`conformance`: run it once before a batch of test reads).

A SMOKE (``--smoke AIRPORT``) reads no test day: of AIRPORT on the select days of the campaign's artefact, `SMOKE_REAL`
real windows of each span of the campaign and one window of each augmented kind and span, drawn as the set draws its
lists (`fixed_sets.real_list`, `fixed_sets.augmented_list`), each written as a record and rebuilt from it; any tree, no
claim.

Stage D's readout is read by the device rule of the campaign (D249) by speaking workers sized from the campaign's
profiles (`multi_process.profiled_speakers`), as `campaign_validation` reads it.

Design: multi_control.md §3.1 (D232, D295, D296); outline.md (D85); contracts C32.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Sequence

import torch

from io_utils import file_sha256
from labeller.artefact import held_out_airport, opened_from
from labeller.closed_loop import open_closed_loop
from labeller.test_reads import claim_test_read
from traffic_windows.fixed_sets import SplitWindows, augmented_list, real_list, rebuilt
from traffic_windows.multi import Anchors
from traffic_windows.record import FIXED_LISTS, checked_list, read_fixed_windows, window_record
from traffic_windows.scene import Window
from ts_transformer.campaign import multi_readout, multi_round, round_loop
from ts_transformer.campaign.flyable import flown, not_flown
from ts_transformer.campaign.multi_draw import takeover_rule
from ts_transformer.campaign.multi_process import add_worker_arguments, profiled_speakers, require_profiles, \
    workers_refused
from ts_transformer.campaign.multi_settings import MultiSettings, multi_settings_of
from ts_transformer.campaign.round_settings import Context, open_context, split_data
from ts_transformer.multi.joint import joint_off
from ts_transformer.post.traffic_attention import traffic_off
from ts_transformer.post.reward import LANDED, LOST_SEPARATION
from vocabulary.masks.procedure import PROCEDURE_RULES
from vocabulary.masks.speed import SPEED_MASKS, require_speed_mask
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative, this_checkout

#: The format of a read's ``config.json`` and ``readout.json`` (`campaign_test`'s; `evaluation.windows.two_tier` writes
#: them too).
READ_SCHEMA = "ts-multi-test-v2"
#: A smoke's real windows of each span (the augmented kinds are drawn from them: one each).
SMOKE_REAL = 3
#: The outcome of a commanded aircraft the two-tier model does not fly (module docstring): this prefix and the reason.
NOT_FLOWN = "not_flown"
#: The split a smoke reads.
SMOKE_SPLIT = "select"
#: The modules ``--switched-off`` names, each with what switches it off in place (module docstring).
SWITCHES = {"traffic": traffic_off, "joint": joint_off}


def reader(prefix: str, list_name: str, rules: str | None, speed_mask: str | None, switched_off: str | None) -> str:
    """The ledger's reader ``prefix`` of the list ``list_name`` under the campaign's rules (``rules`` None) or under
    ``rules``, the campaign's speed mask (``speed_mask`` None) or ``speed_mask``, with every module on (``switched_off``
    None) or ``switched_off`` off (module docstring)."""
    return (f"{prefix}_{list_name}" + ("" if rules is None else f"_{rules}")
            + ("" if speed_mask is None else f"_{speed_mask}")
            + ("" if switched_off is None else f"_{switched_off}_off"))


def add_read_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments of a read (module docstring), on ``parser``; `checked_read_arguments` checks them parsed."""
    parser.add_argument("--campaign", type=Path, required=True, help="a stage D campaign's directory")
    parser.add_argument("--round", type=int, required=True, help="the chosen round (the user's)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--windows", type=Path, help="a fixed set directory")
    parser.add_argument("--list", choices=FIXED_LISTS, help="the set's list")
    parser.add_argument("--test", action="store_true",
                        help="read a list of the test days (once a model); without it a test list is refused")
    parser.add_argument("--smoke", metavar="AIRPORT",
                        help="SMOKE: a few windows of AIRPORT on the select days drawn as the set draws them; no test day")
    parser.add_argument("--procedure-rules", choices=PROCEDURE_RULES, default=None,
                        help="the procedure masks' rules if not the campaign's own (vocabulary.masks.procedure.PROCEDURE_RULES)")
    parser.add_argument("--speed-mask", choices=SPEED_MASKS, default=None,
                        help="the speed mask if not the campaign's own (vocabulary.masks.speed.SPEED_MASKS)")
    parser.add_argument("--switched-off", choices=tuple(SWITCHES), default=None,
                        help="a module switched off at reading time (module docstring); default: none")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--speak-workers", type=int, required=True, help="the workers on --device")
    add_worker_arguments(parser)


def checked_read_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """``args`` refused by ``parser`` unless they name either a fixed list or a smoke."""
    if (args.smoke is None) == (args.windows is None or args.list is None):
        parser.error("either --windows and --list or --smoke AIRPORT")
    if args.smoke is not None and (args.windows is not None or args.test):
        parser.error("a smoke reads no fixed set")
    return args


@dataclass(frozen=True)
class ListRead:
    """What a read gives its reader (module docstring): where it writes, the record of what it read (``config``, the
    reader's own fields to add), each window's line in the list's order (`multi_readout.window_line`, the aircraft not
    flown added after the flown ones, `not_flown_part`), stage D's readout of the flown aircraft, and for each window
    of the list, in its order: the window the model flew (its commanded aircraft the flown ones), their ends
    (`WindowResult`, in that window's order) and the aircraft it did not fly (key, reason). The context is the read's
    (its words, geometries and split, read from ``instructions``); the ledger's claim, None but for a test read."""

    out: Path
    config: dict[str, Any]
    lines: list[dict[str, Any]]
    readout: dict[str, Any]
    windows: list[Window]
    ends: list[list[Any]]
    refused: list[list[tuple[str, str]]]
    context: Context
    instructions: Path
    split_name: str
    claim: Any


def read_list(args: argparse.Namespace, reader_prefix: str) -> ListRead:
    """The read of the module docstring with the arguments of `add_read_arguments`; its test claim under the reader
    ``reader_prefix`` (`reader`)."""
    absolute = lambda p: p if p.is_absolute() else REPO_ROOT / p                      # noqa: E731
    campaign, out = absolute(args.campaign), absolute(args.out)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    settings = multi_settings_of(record)
    if args.procedure_rules == settings.procedure_rules:
        raise SystemExit(f"--procedure-rules {args.procedure_rules} are the campaign's own: leave the option out")
    rules = args.procedure_rules or settings.procedure_rules
    if args.speed_mask == settings.speed_mask:
        raise SystemExit(f"--speed-mask {args.speed_mask} is the campaign's own: leave the option out")
    speed_mask = args.speed_mask or settings.speed_mask
    try:
        require_speed_mask(speed_mask, rules)
    except ValueError as refused:
        raise SystemExit(str(refused)) from None
    device = torch.device(args.device)
    refused_workers = workers_refused(args.speak_workers, settings.cpu_batches, args.profile, args.cpu_profile, device)
    if refused_workers is not None:
        raise SystemExit(refused_workers)
    if not round_loop.round_done(campaign, args.round):         # the round read, not the rounds before it
        raise SystemExit(f"{campaign} holds no checkpoint of round {args.round}")
    if out.exists():
        raise SystemExit(f"{out} exists; a read is written once, into a new directory")
    git = git_state()
    if args.smoke is None and (git["dirty"] or record["inputs"]["smoke"]):
        raise SystemExit("a list is read from a clean tree, of a formal campaign")
    inputs = round_loop.inputs_here(record["inputs"])         # the paths as this checkout reads them
    profiles = [None if p is None else absolute(p) for p in (args.profile, args.cpu_profile)]
    require_profiles(profiles[0], profiles[1], settings, inputs, device)           # before the claim
    development, executor = Path(inputs["instructions"]), Path(inputs["executor"])
    if args.smoke is None:
        path, header = checked_list(absolute(args.windows), args.list, test=args.test)
        instructions, split_name = this_checkout(header["instructions"]), header["split"]
        if (opened_from(instructions) if args.test else instructions) != development:
            raise SystemExit(f"{instructions} is not the campaign's artefact {development}"
                             + (", nor a test artefact of it" if args.test else ""))
        named = {"windows": repo_relative(path), "list": args.list, "set": header}
    else:
        instructions, split_name, named = development, SMOKE_SPLIT, {"smoke_airport": args.smoke}
    open_closed_loop(instructions, executor)
    edges_reference = Path(inputs["windows"]) / "conformance" / "edges.npz"
    # the context is opened on the CPU: the workers are forked before this process uses the GPU
    context = open_context(Path(inputs["prior"]), instructions, executor, edges_reference, torch.device("cpu"),
                           Path(inputs["procedure_root"]), procedure_rules=rules,
                           speed_mask=speed_mask, formal=args.smoke is None, data=False, splits=())
    multi_round.round_model(context, settings, campaign, args.round)               # the read's own options, checked
    if args.smoke is None and float(header["row_interval_s"]) != context.interval_s:
        raise SystemExit(f"{path}: windows at Δ {header['row_interval_s']} s, the prior's Δ {context.interval_s} s")
    checkpoint = campaign / f"round_{args.round}" / "checkpoint.pt"
    claim = None
    if args.test:
        claim = claim_test_read(instructions, checkpoint,
                                reader(reader_prefix, args.list, args.procedure_rules, args.speed_mask, args.switched_off), out, {
                                    "windows": repo_relative(path), "list": args.list,
                                    "campaign": repo_relative(campaign), "round": args.round,
                                    "switched_off": args.switched_off, "device": str(device)})
    context = replace(context, splits={split_name: split_data(instructions, split_name, context.words,
                                                              context.interval_s, context.geometries, executor)})
    if args.smoke is None:
        places, records = zip(*read_fixed_windows(path)[1])
        windows = [rebuilt(layer_split(context, split_name), r.to_json()) for r in records]
    else:
        windows = smoke_windows(context, settings, split_name, args.smoke)
        places = tuple(range(len(windows)))
    own, refused = model_windows(context, split_name, windows)
    stage = multi_round.stage_d()
    context, speakers, fit = profiled_speakers(context, settings, inputs, stage, args.speak_workers, device, device,
                                               profiles[0], profiles[1], selection={split_name: own})
    lines: list[dict[str, Any]] = []
    ends: dict[int, list[Any]] = {}
    try:
        context = replace(context, device=device, base=context.base.to(device).eval())
        model = multi_round.round_model(context, settings, campaign, args.round)
        if args.switched_off is not None:
            SWITCHES[args.switched_off](model)
        readout = multi_readout.selection_readout(model, context, own, settings, speakers, stage=stage,
                                                  split=split_name, lines=lines, ends=ends)
    finally:
        speakers.close()
    lines = [{**line, "place": places[line["place"]], **not_flown_part(line, why)}
             for line, why in zip(lines, refused, strict=True)]
    config = {"campaign": repo_relative(campaign), "round": args.round, "checkpoint_sha256": file_sha256(checkpoint),
              "settings": inputs["settings"], "procedure_rules": rules, "speed_mask": speed_mask,
              "switched_off": args.switched_off,
              "instructions": repo_relative(instructions), "split": split_name,
              "held_out_airport": held_out_airport(instructions), "executor": repo_relative(executor),
              "edges_reference": repo_relative(edges_reference), "windows_read": len(windows),
              **named, "git": git, "smoke": args.smoke is not None, "device": str(device),
              "workers": {"speak": args.speak_workers, "profile": str(args.profile),
                          "cpu_profile": str(args.cpu_profile), "profiled_fit": fit}}
    return ListRead(out=out, config=config, lines=lines, readout=readout, windows=own,
                    ends=[ends[p] for p in range(len(own))], refused=refused, context=context,
                    instructions=instructions, split_name=split_name, claim=claim)


def layer_split(context: Context, split_name: str) -> SplitWindows:
    """The split ``split_name`` of ``context`` as the window layer draws and rebuilds its windows: the anchors every
    flight that may be commanded, no method's refusals (`fixed_sets.split_windows`'s, from the context's opened
    split)."""
    data = context.splits[split_name]
    return SplitWindows(Anchors(data["commandable"]), data["signals"], context.separations, context.finals,
                        context.words.spec.step_s, {})


def model_windows(context: Context, split_name: str, windows: Sequence[Window]
                  ) -> tuple[list[Window], list[list[tuple[str, str]]]]:
    """Each window as the two-tier model flies it (`campaign.flyable.flown`) and, beside it, the commanded aircraft it
    does not fly (key, reason), in the window's order."""
    data = context.splits[split_name]
    refuse = takeover_rule(data)
    own = [flown(window, data["sentences"], refuse)[0] for window in windows]
    refused = [[(window.joined[place].record.key, why) for place, why in not_flown(window, data["sentences"], refuse)]
               for window in windows]
    return own, refused


def not_flown_part(line: dict[str, Any], refused: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """A window's line with the commanded aircraft the model does not fly added after the flown ones (module
    docstring)."""
    return {"aircraft": line["aircraft"] + [key for key, _ in refused],
            "outcomes": line["outcomes"] + [f"{NOT_FLOWN}: {why}" for _, why in refused]}


def test_shares(lines: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """By airport, span and kind (each with ``all``): the windows, every commanded aircraft, its outcomes, the
    aircraft not flown and those flown, and the landed and lost-separation shares of the aircraft flown (None where
    none is flown)."""
    cells: dict[tuple[str, str, str], dict[str, Any]] = {}
    for line in lines:
        for key in product((line["airport"], "all"), (line["span"], "all"), (line["kind"], "all")):
            c = cells.setdefault(key, {"windows": 0, "aircraft": 0, "outcomes": Counter()})
            c["windows"] += 1
            c["aircraft"] += len(line["outcomes"])
            c["outcomes"].update(line["outcomes"])
    out: dict[str, Any] = {}
    for (airport, span, kind), c in sorted(cells.items()):
        out.setdefault(airport, {}).setdefault(span, {})[kind] = {
            "windows": c["windows"], "aircraft": c["aircraft"], "outcomes": dict(c["outcomes"]),
            "not_flown": (refused := sum(n for o, n in c["outcomes"].items() if o.startswith(NOT_FLOWN))),
            "flown": (flown_ := c["aircraft"] - refused),
            "landed_share": c["outcomes"][LANDED] / flown_ if flown_ else None,
            "lost_separation_share": c["outcomes"][LOST_SEPARATION] / flown_ if flown_ else None}
    return out


def smoke_windows(context: Context, settings: MultiSettings, split_name: str, airport: str) -> list[Window]:
    """A smoke's windows (module docstring): of ``airport``, drawn as the set draws its lists with the two-tier model's
    refusal of an anchor without a closed-loop sentence, each written as a record and rebuilt from it."""
    split = layer_split(context, split_name)
    data = context.splits[split_name]
    mine = [w for w in data["commandable"] if w.scene.geometry.code == airport]
    if not mine:
        raise SystemExit(f"{airport} has no anchor on the {split_name} days")
    drawn = replace(split, anchors=Anchors(mine), unflyable={"two_tier": {
        w.commanded.key: "no closed-loop sentence at Δ" for w in mine if w.signal_index not in data["sentences"]}})
    real, _ = real_list(drawn, seed=settings.readout_seed, spans_s=settings.spans_s, per_airport=SMOKE_REAL)
    augmented, _ = augmented_list(drawn, real, seed=settings.readout_seed, per_airport=1)
    return [rebuilt(drawn, window_record(w)) for w in [*real, *(w for _, w in augmented)]]
