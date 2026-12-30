"""The hard list: the train windows that a stage C model lands in few of its runs, from which a campaign draws.

The runner reads every real window of the train days that does not open inside a loss of separation (`readout_pool`)
``--draws`` times with the model of a campaign's round, each run as the ceiling readout's (`round_readout.read_batch`:
the campaign's settings, one commanded aircraft). A window landed in at most ``--most-landed`` runs is hard. A campaign
draws windows of every kind from the hard flights (``campaign_train --hard-list``, `campaign.hard_list`).

It writes ``hard_windows.json`` in a new directory: the campaign, the round and its checkpoint's sha256, the runs, the
bound, each window with its airport and its landed count, and the counts by airport. The train days only: nothing of
the select, val or test days is opened. No conformance check runs here. A clean tree unless ``--smoke``.

    OMP_NUM_THREADS=1 python learning/run_ts.py hard_windows --campaign outputs/learning/POOLED/post/<campaign id> \\
        --round 23 --out <a new directory> --device cpu --speak-workers 5

Manual: docs/learning/ts_transformer/reference/runners.md (R110).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch

from ts_transformer.campaign.hard_list import HARD_LIST_FILE, HARD_LIST_SCHEMA, is_hard
from ts_transformer.campaign.round_loop import STAGE_C, Stage, done_rounds, inputs_here, round_model, settings_of
from ts_transformer.campaign.round_readout import read_batch, readout_pool
from ts_transformer.campaign.round_settings import CAMPAIGN_SCHEMA, CampaignPaths, open_context
from ts_transformer.campaign.speaker_workers import Speakers
from ts_transformer.post.reward import LANDED
from ts_transformer.repo_layout import git_state
from data_roots import repo_path
from io_utils import file_sha256, utc_now, write_json_atomic

#: The split read.
SPLIT = "train"
#: The batches of a read of the workers: the progress printed after each.
BATCHES_A_READ = 40


def screen_stage(draws: int) -> Stage:
    """Stage C with a batch read ``draws`` times in one task: each window's landed count. The task then lets go of the
    flights' kept series (`Start.release`): the train days' would fill a worker's memory."""
    def read(model: Any, context: Any, windows: Any, places: Any, settings: Any, split: str, draw: int) -> list[int]:
        landed = [0] * len(places)
        for d in range(draws):
            for i, end in enumerate(read_batch(model, context, windows, places, settings, split, d)):
                landed[i] += end.outcome == LANDED
        context.splits[split]["start"].release()
        return landed

    return replace(STAGE_C, read_batch=read)


def by_airport(rows: Sequence[dict[str, Any]], most_landed: int) -> dict[str, dict[str, int]]:
    """Each airport's windows read and hard."""
    read = Counter(r["airport"] for r in rows)
    hard = Counter(r["airport"] for r in rows if is_hard(r["landed"], most_landed))
    return {code: {"read": read[code], "hard": hard[code]} for code in sorted(read)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True, help="a stage C campaign's directory")
    parser.add_argument("--round", type=int, required=True, help="the round whose model reads the windows")
    parser.add_argument("--draws", type=int, default=8, help="the runs of each window (default 8)")
    parser.add_argument("--most-landed", type=int, default=2,
                        help="a window landed in at most this many runs is hard (default 2)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--device", default="cpu", help="the workers' device (default cpu)")
    parser.add_argument("--speak-workers", type=int, default=5, help="the worker processes, 2 or more (default 5)")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: a tree with changes too; no result")
    args = parser.parse_args(argv)
    campaign, out = repo_path(args.campaign), repo_path(args.out)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] != CAMPAIGN_SCHEMA:
        parser.error(f"{campaign} is a {record['schema']} campaign, not {CAMPAIGN_SCHEMA}")
    if record["inputs"]["smoke"] and not args.smoke:
        parser.error(f"{campaign} is a smoke campaign: only a --smoke read takes its model")
    if not 0 <= args.round < done_rounds(campaign):
        parser.error(f"{campaign} holds the checkpoints of rounds 0–{done_rounds(campaign) - 1}, not {args.round}")
    if not 0 <= args.most_landed < args.draws:
        parser.error(f"--most-landed {args.most_landed}: 0 or more, below --draws {args.draws}")
    if args.speak_workers < 2:
        parser.error("--speak-workers is at least 2")
    if out.exists():
        parser.error(f"{out} exists: the runner writes into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a hard list that is not a smoke needs a clean tree")
    settings, stage, device = settings_of(record), screen_stage(args.draws), torch.device(args.device)
    # opened on the CPU: the workers are forked before this process uses the GPU
    context = open_context(CampaignPaths.of(inputs_here(record["inputs"])), torch.device("cpu"), masks=settings.masks,
                           variation=settings.executor_variation, recorded_traffic=settings.recorded_traffic,
                           recorded_losses=settings.recorded_losses, formal=not args.smoke, data=False,
                           splits=(SPLIT,))
    windows = [w for mine in readout_pool(context, SPLIT).values() for w in mine]
    places = stage.batches(windows, settings)
    speakers = Speakers(context, settings, args.speak_workers, device, stage=stage, selection={SPLIT: windows})
    landed = [0] * len(windows)
    try:
        model = round_model(context, settings, campaign, args.round)
        for k in range(0, len(places), BATCHES_A_READ):
            chosen = places[k:k + BATCHES_A_READ]
            read = speakers.read(model, windows, chosen, SPLIT, 0, stage.readout_devices(settings))
            for batch, counts in zip(chosen, read, strict=True):
                for place, count in zip(batch, counts, strict=True):
                    landed[place] = count
            print(json.dumps({"utc": utc_now(), "batches": k + len(chosen), "of": len(places)}), flush=True)
    finally:
        speakers.close()
    rows = [{"flight": w.commanded.key, "row0_s": w.row0_s, "airport": w.scene.geometry.code, "landed": count}
            for w, count in zip(windows, landed, strict=True)]
    airports = by_airport(rows, args.most_landed)
    out.mkdir(parents=True)
    write_json_atomic(out / HARD_LIST_FILE, {
        "schema": HARD_LIST_SCHEMA, "written_utc": utc_now(), "git": git, "smoke": args.smoke,
        "campaign": str(campaign), "round": args.round,
        "checkpoint_sha256": file_sha256(campaign / f"round_{args.round}" / "checkpoint.pt"),
        "split": SPLIT, "device": str(device), "draws": args.draws, "most_landed": args.most_landed,
        "airports": airports, "windows": rows})
    print(json.dumps({"windows": len(rows), "hard": sum(a["hard"] for a in airports.values()), "airports": airports}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
