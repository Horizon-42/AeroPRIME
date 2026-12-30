"""Measure stage D's memory at the formal size: how many speaking workers fit, before the campaign's first round.

No criterion is applied: the report goes to the user, who sets the campaign.

WHAT IT MEASURES, from stage D's start (`multi_round.stage_d`: the round of stage C given, or the base model; the Joint
Control Attention module's output at zero), on round 0's draw at the formal counts (its batches by span recorded):

- **One speaking worker** (``--speak-workers`` of 2 or more, on ``--speak-device``, by default ``--device``): its peaks
  of the host and of the GPU (none on the CPU) on the first batch of each span and the batch of the most rows
  (`speaker_workers.measured_batches`; each batch's time and GPU peak beside), spoken with round 0's model;
- **the pass** (`Stage.pass_memory`: stage D's `round_loop.pass_memory_of`): this process's peak in one update on the
  worker's groups (in on-policy steps: on those groups taken again in turn to `update_groups`);
- for each N up to ``--speak-workers``, what does not fit (`speaker_workers.workers_fit`; empty: N fits), each measured
  peak times the safety factor `multi_process.MEASURE_MARGIN`, the factor and the workers' device recorded. Where
  ``--speak-workers`` do not fit, the measure stops there by name, its record written.

It speaks no round, reads no readout and measures no spread: a round's times and the readout's noise come from
the campaign's own round 0, and the select set's size is a setting. The record is ``profile.json``
(`MULTI_PROFILE_SCHEMA`), written after each part, under ``--out`` (a new directory); a campaign reads it with
``--profile`` (`profiled_fit`).

    python learning/run_ts.py multi_profile --prior <the base> --instructions <the instruction artefact> --executor <its spec> \\
        --windows <stage C's census> --start-campaign <stage C's campaign> --start-round <r> --out <a new directory> \\
        (campaign_train --stage D's settings) --speak-workers N [--speak-device cpu]
    (from the base: --traffic-hidden … --traffic-heads … in place of --start-campaign and --start-round)

Design: multi_control.md §11 (D164, D179, D180, D200, D212, D256); post_training.md (D104); vocabulary.md (D69, D73);
outline.md (D7).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

import torch

from labeller.closed_loop import open_closed_loop
from ts_transformer.campaign.multi_process import (
    MEASURE_MARGIN, MULTI_PROFILE_SCHEMA, add_process_arguments, process_of, process_refused, rows_of, with_margin,
)
from ts_transformer.campaign.multi_round import (
    add_arguments, settings_from, stage_d, start_from,
)
from ts_transformer.campaign.multi_settings import span_key
from ts_transformer.campaign.round_loop import Stage
from ts_transformer.campaign.round_speak import SPEAK, measured_kind
from ts_transformer.campaign.round_settings import Context, open_context
from ts_transformer.campaign.memory_measure import memory
from ts_transformer.campaign.speaker_workers import (
    Speakers, available_memory, measured_batches, speak_device_refused, workers_fit,
)
from io_utils import utc_now, write_json_atomic
from ts_transformer.repo_layout import REPO_ROOT, git_state


def profile(context: Context, settings: Any, out: Path, speakers: Speakers, stage: Stage,
            save: Callable[[dict[str, Any]], None] = lambda record: None) -> dict[str, Any]:
    """The record of the measure (module docstring), handed to ``save`` after each part."""
    device = context.device
    record: dict[str, Any] = {"memory_before": memory(device)}
    model, _ = stage.start(context, settings)
    windows, drawn = stage.draw(context, settings, 0)
    found = stage.batches(windows, settings)
    record["draw"] = drawn
    by_span: dict[str, list[int]] = defaultdict(list)
    for k, batch in enumerate(found):
        by_span[span_key(windows[batch[0]].span_s)].append(k)
    record["batches"] = {span: {"batches": len(ks), "windows": sum(len(found[k]) for k in ks),
                                "rows": [rows_of(windows, found[k]) for k in ks]} for span, ks in by_span.items()}
    save(record)
    with tempfile.TemporaryDirectory(prefix="multi_profile_measure_", dir=out) as scratch:
        measured = speakers.measure(0, Path(scratch), model)                    # round 0's model
        passed = stage.pass_memory(context, settings, Path(scratch), stage)
    available = available_memory(device)
    margined = [with_margin(m, MEASURE_MARGIN) for m in (measured, passed)]
    record["workers"] = {"measured": measured, "pass": passed, "speak_device": str(speakers.device),
                         "margin": MEASURE_MARGIN, "available": available,
                         "measured_batches": measured_batches(
                             windows, found, stage.kinds(windows, found, settings, SPEAK),
                             measured_kind(speakers.device.type, settings.cpu_batches)),
                         "short": {str(n): workers_fit(n, *margined, available, held_now=True)
                                   for n in range(1, speakers.workers + 1)}}
    save(record)
    if record["workers"]["short"][str(speakers.workers)]:
        raise SystemExit(f"{speakers.workers} speaking workers do not fit (O15, measured peaks × {MEASURE_MARGIN}): "
                         + "; ".join(record["workers"]["short"][str(speakers.workers)]) + " — measure fewer")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    add_arguments(parser)
    add_process_arguments(parser)               # the process options measured (a campaign takes the profile's)
    parser.add_argument("--out", type=Path, required=True, help="a new scratch directory")
    args = parser.parse_args(argv)
    if args.speak_workers < 2:
        parser.error("--speak-workers is 2 or more: the measure is a speaking worker's")
    if args.reversal_weight:
        parser.error("--reversal-weight is not profiled (D260): a campaign with it uses the profile made with 0")
    if args.waste_weight:
        parser.error("--waste-weight is not profiled (D277): a campaign with it uses the profile made with 0")
    if args.late_weight:
        parser.error("--late-weight is not profiled (D280): a campaign with it uses the profile made with 0")
    if args.shortfall_weight or args.shortfall_margin:
        parser.error("--shortfall-weight and --shortfall-margin are not profiled (D301): a campaign with them uses the "
                     "profile made with 0")
    if args.replay_windows:
        parser.error("--replay-windows is not profiled (D302): round 0 flies no window again, and a campaign with it "
                     "uses the profile made with 0")
    refused = process_refused(args)
    if refused is not None:
        parser.error(refused)
    refused = speak_device_refused(args.speak_device, args.speak_workers, args.device)
    if refused is not None:
        parser.error(refused)
    try:
        start = start_from(args, formal=False)                          # a profile is no campaign: no formal start
        settings = settings_from(args, start)
    except ValueError as refused:
        parser.error(str(refused))
    prior_dir, instructions, executor, census, procedure_root, out = (
        p if p.is_absolute() else REPO_ROOT / p for p in (args.prior, args.instructions, args.executor, args.windows,
                                                          args.procedure_root, args.out))
    if out.exists():
        parser.error(f"{out} exists: a profile writes a new directory")
    open_closed_loop(instructions, executor)
    edges_reference = census / "conformance" / "edges.npz"
    device = torch.device(args.device)
    context = open_context(prior_dir, instructions, executor, edges_reference, torch.device("cpu"), procedure_root,
                           procedure_rules=settings.procedure_rules, speed_mask=settings.speed_mask, formal=False,
                           data=False)
    context = replace(context, **process_of(args))     # before the workers' fork (`Speakers`)
    stage = stage_d()
    stage.start(context, settings)                        # refused by name before the workers and the output
    speakers = Speakers(context, settings, args.speak_workers, torch.device(args.speak_device or args.device),
                        stage=stage)
    context = replace(context, device=device, base=context.base.to(device).eval())
    out.mkdir(parents=True)
    head = {"schema": MULTI_PROFILE_SCHEMA, "started_utc": utc_now(), "git": git_state(),
            "inputs": {"prior": str(prior_dir), "instructions": str(instructions), "executor": str(executor),
                       "windows": str(census), "procedure_root": str(procedure_root), "settings": asdict(settings),
                       "speak_workers": args.speak_workers, **process_of(args)}}

    def save(parts: dict[str, Any], **more: Any) -> None:
        write_json_atomic(out / "profile.json", json.loads(json.dumps({**head, **parts, **more}, default=str)))

    try:
        record = profile(context, settings, out, speakers, stage, save)
    finally:
        speakers.close()
    save(record, finished_utc=utc_now())
    workers = record["workers"]
    print(json.dumps({"speak_device": workers["speak_device"], "margin": workers["margin"],
                      "batches": workers["measured"]["batches"], "pass_peak": None if workers["pass"] is None else
                      workers["pass"]["peak"], "short": workers["short"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
