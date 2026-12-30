"""Where the time of a stage D window loop goes, and how much of it the separation mask takes (the user, 2026-11-21:
"现在 separation mask 耗时多是不是就因为预测部分？").

THE READ: a stage D campaign's model (``--model``: ``start`` or a round's number) flies the first ``--batches`` batches
of the select windows (`Stage.selection`, `Stage.batches`) once, draw 0, as the selection readout flies them
(`multi_readout.read_batch`), in this process on the CPU, in three passes: (1) under the campaign's mask contract, timed
by the wall clock, with `RepeatProbe`; (2) the same, profiled (cProfile; its cumulative times summed for the parts named
in `PARTS`; the profiler slows the Python parts, so read its shares, and the wall clocks of passes 1 and 3); (3) under
``--without`` (the same contract without the separation mask), timed and profiled (its `say_column` calls, one a column of a batch step, compared with
pass 2's: a window without the mask may end sooner, at a loss of separation).

THE SPLIT OF THE MASK'S C++ CALLS: each RowJudge keeps its lateral (heading, speed) and vertical (altitude, angle,
speed) answers once computed. `RepeatProbe` calls every column's mask a second time on the same RowJudge with the same
inputs and times both calls: the second call finds every path and every answer kept, so it is the search alone; the
first less the second is the prediction and judging of the paths. The second call's answer is dropped and its state is
the first's (the same inputs set the same tier); its time is taken out of pass 1's wall clock.

WRITES ``--out``/profile.json and the cProfile tables of passes 2 and 3 (``profile_{with,without}.txt``, the 60
largest cumulative).

    ./py -m ts_transformer.diagnostics.separation_mask_profile --campaign outputs/learning/POOLED/multi/<campaign> \\
        --model 4 --batches 2 --without approach-v6-no-separation --out <a new directory>
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import time
from dataclasses import replace
from pathlib import Path

import torch

from ts_transformer.campaign import window_loop as window_loop_module
from ts_transformer.campaign.multi_readout import read_batch
from ts_transformer.campaign.multi_round import round_model, stage_d
from ts_transformer.campaign.multi_settings import multi_settings_of
from ts_transformer.campaign.round_loop import inputs_here
from ts_transformer.campaign.round_settings import CampaignPaths, open_context
from vocabulary.masks import separation as separation_mask
from vocabulary.masks.contracts import CONTRACTS
from data_roots import repo_path

SPLIT = "select"
#: The parts summed from the profile: (name, the profiled function's file suffix, its name).
PARTS = (
    ("separation mask, all (the column closure)", "campaign/window_loop.py", "masks"),
    ("  RowCheck assembled (Python, partners taken)", "campaign/window_loop.py", "_row_check"),
    ("    partners predicted (C++ Scene.predict; inside RowCheck)", "masks/separation.py", "predict_partners"),
    ("  runway column (C++)", "masks/separation.py", "runway_masks"),
    ("  other columns (C++)", "masks/separation.py", "column_masks"),
    ("speaker (the prior's forward)", "torch/nn/modules/module.py", "_call_impl"),
)


class RepeatProbe:
    """Times each column call twice on the same RowJudge (module docstring)."""

    def __init__(self) -> None:
        self.first_s = self.second_s = 0.0
        self.calls = 0

    def install(self) -> None:
        runway, columns = separation_mask.runway_masks, separation_mask.column_masks

        def timed(fn):  # noqa: ANN001, ANN202
            def call(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                t0 = time.perf_counter()
                out = fn(*args, **kwargs)
                t1 = time.perf_counter()
                fn(*args, **kwargs)
                t2 = time.perf_counter()
                self.first_s += t1 - t0
                self.second_s += t2 - t1
                self.calls += 1
                return out
            return call

        window_loop_module.runway_masks = timed(runway)
        window_loop_module.column_masks = timed(columns)


def run_pass(contract, paths, settings, model_name: str, campaign: Path, batches: int,
             probe: RepeatProbe | None = None, profile_to: Path | None = None) -> dict:
    """One pass (module docstring): the wall clock, less the probe's repeats; with ``profile_to``, the profile's parts."""
    settings = replace(settings, mask_contract=contract.name)
    context = open_context(paths, torch.device("cpu"), masks=contract, variation=settings.executor_variation,
                           recorded_traffic=settings.recorded_traffic,
                           recorded_losses=settings.recorded_losses, formal=True, data=False, splits=(SPLIT,))
    stage = stage_d()
    windows = stage.selection(context, settings, SPLIT)
    places = stage.batches(windows, settings)[:batches]
    model = (stage.start(context, settings)[0] if model_name == "start"
             else round_model(context, settings, campaign, int(model_name))).eval()
    restore = (window_loop_module.runway_masks, window_loop_module.column_masks)
    if probe is not None:
        probe.install()
    profile = cProfile.Profile() if profile_to is not None else None
    started = time.perf_counter()
    try:
        with torch.no_grad():
            if profile is not None:
                profile.enable()
            for batch in places:
                read_batch(model, context, windows, batch, settings, SPLIT)
            if profile is not None:
                profile.disable()
    finally:
        window_loop_module.runway_masks, window_loop_module.column_masks = restore
    wall = time.perf_counter() - started - (probe.second_s if probe is not None else 0.0)
    out = {"contract": contract.name, "windows": sum(len(b) for b in places), "wall_s": round(wall, 2)}
    if profile is not None:
        text = io.StringIO()
        pstats.Stats(profile, stream=text).sort_stats("cumulative").print_stats(60)
        profile_to.write_text(text.getvalue())
        whole = pstats.Stats(profile)
        stats = whole.stats
        out["profiled_total_s"] = round(whole.total_tt, 2)
        out["say_column_calls"] = sum(row[1] for (path, _, fn), row in stats.items()
                               if path.endswith("prior/speaker.py") and fn == "say_column")
        out["profiled_parts_s"] = {label: round(sum(row[3] for (path, _, fn), row in stats.items()
                                                    if path.endswith(suffix) and fn == function), 2)
                                   for label, suffix, function in PARTS}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--model", required=True, help="'start' or a round's number")
    parser.add_argument("--batches", type=int, required=True)
    parser.add_argument("--without", required=True, choices=sorted(CONTRACTS),
                        help="the campaign's contract without the separation mask")
    parser.add_argument("--threads", type=int, default=2, help="torch threads")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    campaign = repo_path(args.campaign)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    settings = multi_settings_of(record)
    paths = CampaignPaths.of(inputs_here(record["inputs"]))
    args.out.mkdir(parents=True, exist_ok=False)
    probe = RepeatProbe()
    timed = run_pass(settings.masks, paths, settings, args.model, campaign, args.batches, probe=probe)
    profiled = run_pass(settings.masks, paths, settings, args.model, campaign, args.batches,
                        profile_to=args.out / "profile_with.txt")
    without = run_pass(CONTRACTS[args.without], paths, settings, args.model, campaign, args.batches,
                       profile_to=args.out / "profile_without.txt")
    result = {"campaign": str(campaign), "model": args.model, "batches": args.batches, "threads": args.threads,
              "with": timed, "with_profiled": profiled, "without": without,
              "column_calls": {"calls": probe.calls, "first_s": round(probe.first_s, 2),
                               "repeat_s (search alone)": round(probe.second_s, 2),
                               "first_minus_repeat_s (paths predicted and judged)":
                                   round(probe.first_s - probe.second_s, 2)}}
    (args.out / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
