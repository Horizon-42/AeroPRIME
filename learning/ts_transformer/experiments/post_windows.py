"""Build stage C's traffic windows and their census, for each airport and split (train, select).

Stage C is the post-training with one commanded aircraft. For each airport and split the census gives: the traffic
windows of recorded traffic at one Δ; the surrounding aircraft at the first generated step; the share with a leader in
the air; the windows that admit a window of kind D; the windows near the cut between two operating days; the windows
that open inside a loss of separation (at the first generated step, on the record); and the surrounding aircraft with
a faulty observed track (`post.fault_census`). With the train split it also writes the reference of the edge features,
and reads it again at once. ``--recorded-traffic`` (with its artefact and judge contract, as a campaign's) gives the
scenes their recorded traffic: the census, and the edge reference, of those windows.

The user chooses the count of each kind of window in a round from this census. A window that opens inside a loss of
separation is left out of the draw (the ``_kept`` counts). ``--out`` is a new directory: either a scratch directory,
or THE FORMAL CENSUS, whose edge reference every later process reads by its path. The formal census is a directory of
its own directly under `FORMAL_ROOT` (``outputs/learning/POOLED/post/<id>``), of train and select, from a clean
tree; anything else under `outputs/` is refused. ``--sample N``: N windows of each airport and split,
drawn at random with seed 1337; a smoke, never formal.

Only the index of the labelled instruction sequences (closed-loop sentences) is read (which flights have one at Δ),
never a sentence, so no closed-loop check is needed. The validation days are never read.

Design: post_training.md §2, §4, §8 (D104, D113); vocabulary.md §6 (D111); outline.md §5 (D55, D85).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from traffic_windows.kinds import A_APART_S, A_LANDING_SHIFT_S, B_HEIGHT_M, B_SPEED_SCALE, B_TURN_DEG, D_SHIFT_S
from traffic_windows.kinds import moved_commanded
from labeller.artefact import closed_loop_indices, load_candidates, load_day_split, load_spec
from labeller.faults import faulty_flights
from io_utils import utc_now, write_json_atomic
from ts_transformer.post.conformance import (
    REFERENCE_SEED, reference_steps, require_conforming_edges, write_edge_reference,
)
from ts_transformer.post.fault_census import fault_census, fault_rows
from traffic_windows.runways import airport_separation
from traffic_windows.commandable import split_not_commandable
from traffic_windows.scene import airport_scenes, commandable_windows
from ts_transformer.campaign.arguments import add_recorded_traffic_arguments, recorded_traffic_of
from ts_transformer.campaign.flyable import flyable_anchors
from traffic_windows.judge import loss_at_first_step, opens_inside_loss
from ts_transformer.post.window_census import census
from traffic_windows.kinds import inserted_window, leader_moved_window, moved_start_window
from labeller.procedure import airport_finals
from data_roots import OUTPUTS, POOLED, repo_path
from ts_transformer.repo_layout import git_state
from ts_transformer.post.conformance import EDGES_REFERENCE, census_edges

#: v2 (2026-11-23): the record holds the scenes' recorded traffic (``recorded_traffic``).
CENSUS_SCHEMA = "post-windows-census-v2"
#: Where a census may write under the outputs (`OUTPUTS`): the formal census, a directory of its own directly under
#: `FORMAL_ROOT`.
FORMAL_ROOT = POOLED / "post"
#: The splits a census reads (never val; the test days are sealed).
CENSUS_SPLITS = ("train", "select")
#: The seed of a smoke's sample.
SAMPLE_SEED = 1337


def first_step_losses(windows, separations, finals, step_s: float) -> dict:
    """For each airport: the windows whose commanded aircraft, on its record, loses separation that it is responsible
    for at its first generated step (`traffic_windows.judge.loss_at_first_step`) — without a runway in force (as in the loop)
    and with its recorded runway in force — and the kinds of those losses (for the user's decision on windows that open
    inside a loss)."""
    out: dict[str, dict] = {}
    for window in windows:
        code = window.scene.geometry.code
        counted = out.setdefault(code, {"without_runway": 0, "with_recorded_runway": 0,
                                        "kinds": {"without_runway": Counter(), "with_recorded_runway": Counter()}})
        for name, with_runway in (("without_runway", False), ("with_recorded_runway", True)):
            loss = loss_at_first_step(window, separations[code], finals[code], step_s, recorded_runway=with_runway)
            if loss is not None:
                counted[name] += 1
                counted["kinds"][name][loss.kind] += 1
    return {code: {**counted, "kinds": {name: dict(kinds) for name, kinds in counted["kinds"].items()}}
            for code, counted in out.items()}


def draw_checks(windows, separations, finals, step_s: float, seed: int, signals) -> dict:
    """For each airport: how many windows a draw of A, of D and of B gives (the drawing run once over every window),
    and how many of them the draw keeps — those that do not open inside a loss (`traffic_windows.judge.opens_inside_loss`;
    window B with its commanded aircraft on its moved record); the same for the real windows. B is drawn from a generator
    of its own, so that A's and D's draws do not change."""
    rng, moves = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    by_key = {s.dataset_id: s for s in signals}
    out: dict[str, dict] = {}
    for window in windows:
        code = window.scene.geometry.code
        counted = out.setdefault(code, {"real_kept": 0, "A": 0, "A_kept": 0, "D": 0, "D_kept": 0, "B": 0, "B_kept": 0})
        counted["real_kept"] += not opens_inside_loss(window, separations[code], finals[code], step_s)
        drawn = {"A": inserted_window(window, rng, landing_shift_s=A_LANDING_SHIFT_S, apart_s=A_APART_S),
                 "D": leader_moved_window(window, separations[code], rng, shift_s=D_SHIFT_S)}
        for kind, augmented in drawn.items():
            if augmented is not None:
                counted[kind] += 1
                counted[f"{kind}_kept"] += not opens_inside_loss(augmented, separations[code], finals[code], step_s)
        moved = moved_start_window(window, moves, turn_deg=B_TURN_DEG, height_m=B_HEIGHT_M, speed_scale=B_SPEED_SCALE)
        counted["B"] += 1
        counted["B_kept"] += not opens_inside_loss(replace(moved, commanded=moved_commanded(
            moved, by_key[window.commanded.key], step_s)), separations[code], finals[code], step_s)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True, help="the sentence artefact")
    parser.add_argument("--interval-s", type=float, required=True, help="Δ (vocabulary D11: the user chose 4 s)")
    parser.add_argument("--out", type=Path, required=True,
                        help="a new directory: a scratch one, or the formal census's under outputs/learning/POOLED/post/")
    parser.add_argument("--splits", nargs="+", default=list(CENSUS_SPLITS), choices=CENSUS_SPLITS)
    parser.add_argument("--sample", type=int, default=None, help="SMOKE: N windows of each airport and split (D55)")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT,
                        help="the CIFP procedures of the finals (prior §7 item 6)")
    add_recorded_traffic_arguments(parser)
    args = parser.parse_args(argv)
    traffic = recorded_traffic_of(args)
    instructions, out, procedure_root = (repo_path(p)
                                         for p in (args.instructions, args.out, args.procedure_root))
    if out.exists():
        parser.error(f"{out} exists; a census is written to a new directory")
    git = git_state()
    if out.resolve().is_relative_to(OUTPUTS.resolve()):
        if out.resolve().parent != FORMAL_ROOT.resolve():
            parser.error(f"under outputs/ a census writes only the formal one, a directory directly under "
                         f"{FORMAL_ROOT} (outline §5 rules 7 and 12, D104)")
        if args.sample is not None or set(args.splits) != set(CENSUS_SPLITS) or git["dirty"]:
            parser.error("the formal census reads every window of train and select (no --sample), from a clean tree")
    spec, geometries, days = load_spec(instructions), load_candidates(instructions), load_day_split(instructions)
    separations = {code: airport_separation(g) for code, g in geometries.items()}
    finals = {code: airport_finals(g, root=procedure_root) for code, g in geometries.items()}
    rng = np.random.default_rng(SAMPLE_SEED)
    record: dict = {"schema": CENSUS_SCHEMA, "written_utc": utc_now(), "instructions": str(instructions),
                    "spec_sha256": spec.sha256, "row_interval_s": args.interval_s, "sample": args.sample,
                    "sample_seed": SAMPLE_SEED if args.sample else None, "git": git,
                    "recorded_traffic": traffic.record(),
                    "proposals": {"A_landing_shift_s": A_LANDING_SHIFT_S, "A_apart_s": A_APART_S,
                                  "D_shift_s": D_SHIFT_S, "B_turn_deg": B_TURN_DEG, "B_height_m": B_HEIGHT_M,
                                  "B_speed_scale": B_SPEED_SCALE}, "splits": {}}
    out.mkdir(parents=True)
    for split in args.splits:
        scenes, signals = airport_scenes(instructions, split, spec, args.interval_s, geometries, traffic=traffic)
        refused = split_not_commandable(instructions, split, signals)
        windows = flyable_anchors(commandable_windows(scenes, dict(enumerate(signals)), refused),
                                  closed_loop_indices(instructions, split, args.interval_s, spec))
        if args.sample is not None:
            chosen = []
            for code in sorted(geometries):
                mine = [w for w in windows if w.scene.geometry.code == code]
                chosen += [mine[int(k)] for k in sorted(rng.choice(len(mine), min(args.sample, len(mine)), replace=False))]
            windows = chosen
        marked = {code: {} for code in geometries}
        for index, found in faulty_flights(instructions, split).items():
            marked[signals[index].airport][signals[index].dataset_id] = fault_rows(found)
        record["splits"][split] = {"airports": census(windows, separations, days),
                                   "faults": fault_census(windows, marked, separations, finals, spec.step_s),
                                   "augmented": draw_checks(windows, separations, finals, spec.step_s, SAMPLE_SEED,
                                                            signals),
                                   "lost_at_first_step": first_step_losses(windows, separations, finals, spec.step_s)}
        if split == "train":
            path = census_edges(out)
            write_edge_reference(path, reference_steps(windows, np.random.default_rng(REFERENCE_SEED), finals,
                                                       spec.step_s),
                                 geometries, spec.step_s, traffic.contract.name)
            checked = require_conforming_edges(path)
            record["edges_reference"] = {"path": EDGES_REFERENCE.as_posix(), "steps": checked.steps,
                                         "tokens": checked.tokens, "max_difference": checked.max_difference}
    write_json_atomic(out / "census.json", record)
    print(json.dumps({"out": str(out), "splits": {s: {c: v["windows"] for c, v in r["airports"].items()}
                                                  for s, r in record["splits"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
