"""Speak a stage D campaign's batches on another machine beside the campaign (shared speaking, the user 2026-11-17).

The campaign runs with ``campaign_train --shared-speaking`` on its own machine; this helper runs on a second machine
that sees the campaign's directory and its inputs at the same places through a shared directory (NFS: the checkout's
``outputs`` and ``data`` links point at the mounts). Each round, once the round's directory exists and the campaign's
launch shares its speaking (`round_speak.shared_marker`), the helper draws the round's windows as the campaign does,
loads the round's model (the start, or the round before's checkpoint) and speaks with ``--workers`` CPU workers the
batches it claims (`round_speak.claimed`), from the last of the campaign's order (the campaign's workers take them from
the first: the two meet), each written to the round's directory as the campaign writes its own (`spoken_batch`: the
groups file, then the record). A batch the campaign claimed is skipped. The campaign waits for the helper's batches and
takes back those of a helper whose heartbeat (``helpers/<holder>.alive``, touched every `HEARTBEAT_S` by a thread;
a heartbeat that fails ends the helper) stopped (`round_speak.elsewhere_records`). The helper then waits for the round's checkpoint, and so on until the
campaign's last round; it never trains and never reads a readout.

The helper's machine is checked as the campaign's is at its start: the closed loop's check (labeller, executor, closed
loop; `require_conforming_closed_loop`) and the edge features' (`checked_edges`), on this machine's build. Its commit and
the campaign's are printed (information: each batch's record holds the commit that spoke it).

Memory: the workers share the host's available memory at the start (`multi_process.host_levels`); a batch past its
worker's share is spoken again after the others with fewer workers at once (`Speakers`' levels, each half the one
before, down to one).

    python learning/run_ts.py campaign_helper --campaign outputs/learning/POOLED/multi/<campaign> --workers 8 \\
        [--campaign-main <the campaign machine's main checkout>] [--holder <name>] [--draws-together 4]

The campaign records its inputs as paths on its own machine; ``--campaign-main`` names that machine's main checkout, so
that a helper whose ``outputs`` and ``data`` links point at the mounts reads each input under its own checkout.

The helper is its own process group with its workers: stop it with ``kill -- -<its pid>`` (a worker left speaking
would write a batch the campaign took back).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import threading
import time
from dataclasses import replace
from pathlib import Path

import torch

from labeller.closed_loop import require_conforming_closed_loop
from ts_transformer.campaign.multi_process import add_process_arguments, host_levels, process_of, process_refused
from ts_transformer.campaign.multi_round import round_model, stage_d
from ts_transformer.campaign.multi_settings import multi_settings_of
from ts_transformer.campaign.round_loop import done_rounds, inputs_here
from ts_transformer.campaign.round_settings import open_context
from ts_transformer.campaign.round_speak import (
    CAMPAIGN_HOLDER, HEARTBEAT_S, batch_record_path, heartbeat_path, launch_of, shared_marker,
)
from ts_transformer.campaign.speaker_workers import Speakers, available_memory
from ts_transformer.campaign.window_loop import checked_edges
from ts_transformer.repo_layout import REPO_ROOT

#: How often the helper looks for the next round's directory and the round's checkpoint, seconds.
POLL_S = 15.0


def beating(campaign: Path, holder: str) -> threading.Event:
    """A thread that touches this helper's heartbeat every `HEARTBEAT_S` until the event returned is set."""
    beat = heartbeat_path(campaign, holder)
    beat.parent.mkdir(exist_ok=True)
    stop = threading.Event()

    def run() -> None:
        while True:
            try:
                beat.touch()
            except OSError as error:          # a helper that cannot beat must not speak on: its batches are taken back
                print(f"heartbeat failed ({error}): the helper and its workers stop", flush=True)
                os.killpg(0, signal.SIGKILL)      # the workers too (`main`: the helper's own process group)
            if stop.wait(HEARTBEAT_S):
                return

    threading.Thread(target=run, daemon=True, name="heartbeat").start()
    return stop


def wait_for(path: Path, what: str) -> None:
    """Waits until ``path`` exists, saying once what it waits for."""
    if not path.exists():
        print(f"waiting for {what}", flush=True)
    while not path.exists():
        time.sleep(POLL_S)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True,
                        help="a stage D campaign launched with --shared-speaking (its directory, shared)")
    parser.add_argument("--workers", type=int, required=True, help="CPU speaking workers (2 or more)")
    parser.add_argument("--campaign-main", type=Path,
                        help="the campaign machine's main checkout, under which the campaign recorded its inputs "
                             "(e.g. /home/<user>/studys/thesis): each is read at the same place under this checkout "
                             "(`data_roots.this_checkout`). Default: this machine's main checkout")
    parser.add_argument("--holder", default=socket.gethostname(),
                        help="this helper's name in the claims and its heartbeat (default: the machine's name)")
    add_process_arguments(parser)
    args = parser.parse_args(argv)
    if os.getpgrp() != os.getpid():   # its own process group, its workers in it: one signal stops them all (`beating`);
        os.setpgrp()                  # a session leader (started by setsid) leads its group already, and may not move
    refused = process_refused(args)
    if refused is not None:
        parser.error(refused)
    if args.workers < 2:
        parser.error("--workers is at least 2 (Speakers)")
    if args.holder == CAMPAIGN_HOLDER:
        parser.error(f"--holder {CAMPAIGN_HOLDER} is the campaign's own name")
    campaign = args.campaign if args.campaign.is_absolute() else REPO_ROOT / args.campaign
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    settings = multi_settings_of(record)
    inputs = inputs_here(record["inputs"], main=args.campaign_main)
    instructions, executor = Path(inputs["instructions"]), Path(inputs["executor"])
    _, opened, _ = require_conforming_closed_loop(instructions, executor)          # this machine's build, checked
    edges_reference = Path(inputs["windows"]) / "conformance" / "edges.npz"
    checked_edges(edges_reference)
    launch = launch_of()
    if launch["dirty"] and not record["inputs"]["smoke"]:
        parser.error("a helper of a campaign that is not a smoke runs on a clean checkout, as the campaign does")
    print(json.dumps({"holder": args.holder, "commit": launch["commit"], "dirty": launch["dirty"],
                      "campaign_commit": (record["resumed"][-1] if record["resumed"] else record)["git"]["head"],
                      "checks": opened["checks"]}), flush=True)
    context = open_context(Path(inputs["prior"]), instructions, executor, edges_reference, torch.device("cpu"),
                           Path(inputs["procedure_root"]), procedure_rules=settings.procedure_rules,
                           speed_mask=settings.speed_mask, formal=False, data=False, splits=("train",))
    context = replace(context, speaking_holder=args.holder, **process_of(args))
    stage = stage_d()
    budget, deferred = host_levels(args.workers, available_memory(torch.device("cpu"))["host"])
    print(json.dumps({"workers": args.workers, "host_budget": budget, "deferred": deferred}), flush=True)
    stop = beating(campaign, args.holder)
    speakers = Speakers(context, settings, args.workers, torch.device("cpu"), stage=stage, host_budget=budget,
                        deferred=deferred)
    try:
        while (round_ := done_rounds(campaign)) < settings.rounds:
            directory = campaign / f"round_{round_}"
            wait_for(directory, f"round {round_}'s directory")
            wait_for(shared_marker(campaign), "a launch of the campaign that shares its speaking (--shared-speaking)")
            model = (stage.start(context, settings)[0] if round_ == 0
                     else round_model(context, settings, campaign, round_ - 1)).eval()
            windows, _ = stage.draw(context, settings, round_, campaign)
            context.splits["train"]["start"].release()        # a round's flights kept, not the campaign's
            places = stage.batches(windows, settings)
            # the campaign's order (`speak_round`: the longest span first), from its end
            order = sorted(range(len(places)), key=lambda k: -windows[places[k][0]].span_s)[::-1]
            todo = [k for k in order if not batch_record_path(directory, k).exists()]
            started = time.monotonic()
            spoken = speakers.speak(model, windows, places, round_, directory, todo, launch)
            mine = sum(isinstance(part, dict) for part in spoken)
            print(json.dumps({"round": round_, "batches": len(places), "spoken_here": mine,
                              "s": round(time.monotonic() - started)}), flush=True)
            wait_for(directory / "checkpoint.pt", f"round {round_}'s checkpoint")
    finally:
        speakers.close()
        stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
