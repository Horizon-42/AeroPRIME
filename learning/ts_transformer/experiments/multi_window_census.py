"""Count the multi-aircraft traffic windows of each kind, so that the user can choose the counts of a campaign.

The census counts the traffic windows of stage D (multi-aircraft post-training) in which the aircraft in the air at t0
are taken over, so that the user can choose how many windows of each kind a campaign uses.

For each split (train, select; never val; the test days are sealed), each span T_w (``L`` in the code) and each of stage
C's window kinds (real, A, D, B, compressed; `traffic_windows.kind_names.WINDOW_KINDS`), the census takes every flight
with a labelled instruction sequence (closed-loop sentence) at Δ as an anchor aircraft. For each anchor it builds the
window of the kind with stage C's code and ranges (`traffic_windows.kinds.kind_window`). It chooses the commanded
aircraft on the scene of that window, with the aircraft airborne at t0 taken over (`traffic_windows.multi.aligned`), and
keeps those the model flies (`campaign.flyable.flown`: a closed-loop sentence; the reasons of the start
`autopilot.start.Start.not_taken_over`). It counts: the anchors whose kind admits no window; the windows left out
because a commanded aircraft starts inside a loss of separation (`traffic_windows.multi.left_out`), by the anchor, by a
joined aircraft or by a taken-over one; and, of the windows kept, `multi.census.takeover_summary`: the commanded and
taken-over aircraft in a window, the given rows of each taken-over aircraft (its labelled instructions before t0), the
steps of a window before t0, the square of its number of commanded aircraft, and the aircraft in the air at t0 that stay
replayed from their records, by reason. Every start that the census asks about opens the executor spec
first (`autopilot.start.Start`).

A census is a measurement, not a formal build: it writes ``census.json`` into a new directory outside
`outputs/`. ``--sample N``: N anchors of each airport and split, drawn at random by a generator of seed
1337 and the split; the record states the sample (never silent). The random numbers of a window (the draw of its kind)
come from a generator of that seed, the span, the kind and the place of the anchor.

    python learning/run_ts.py multi_window_census --instructions <artefact> --executor <its spec> --interval-s 4 \\
        --sample 300 --out <scratch>/multi_window_census

Design: multi_control.md §3.1, §11 (D146, D232); post_training.md (D113); outline.md §5 (D55, D85); vocabulary.md
(D69, D73).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from ts_transformer.autopilot.closed_loop import open_closed_loop
from ts_transformer.campaign.multi_draw import takeover_rule
from traffic_windows.kinds import judged_window, kind_window
from ts_transformer.campaign.round_settings import split_data
from labeller.artefact import load_candidates, load_spec
from io_utils import utc_now, write_json_atomic
from ts_transformer.multi.census import takeover_summary
from ts_transformer.campaign.flyable import flown_aligned
from traffic_windows.multi import SPANS_S, Anchors, left_out
from traffic_windows.runways import airport_separation
from traffic_windows.kind_names import WINDOW_KINDS
from traffic_windows.scene import Window
from labeller.procedure import airport_finals
from data_roots import OUTPUTS, repo_path
from ts_transformer.repo_layout import git_state

CENSUS_SCHEMA = "multi-window-census-d232-v1"
#: The splits a census reads (never val).
CENSUS_SPLITS = ("train", "select")
#: The spans T_w of stage D's windows (`traffic_windows.multi.SPANS_S`), min.
SPANS_MIN = tuple(span_s / 60.0 for span_s in SPANS_S)
#: The seed of a sample and of the random numbers of each window.
SEED = 1337


def chosen_anchors(windows: Sequence[Window], sample: int | None, rng: np.random.Generator) -> list[Window]:
    """Every real window as an anchor, or ``sample`` of each airport drawn at random, in signal order."""
    if sample is None:
        return list(windows)
    out = []
    for code in sorted({w.scene.geometry.code for w in windows}):
        mine = [w for w in windows if w.scene.geometry.code == code]
        out += [mine[int(k)] for k in sorted(rng.choice(len(mine), min(sample, len(mine)), replace=False))]
    return out


def kind_census(chosen: Sequence[Window], kind: str, span_s: float, joinable: Anchors, not_taken_over, context: Any
                ) -> dict[str, Any]:
    """The census of one kind and span (module docstring) of the anchors ``chosen``, the flights that may be commanded
    ``joinable``; ``context`` holds the split's ``signals`` by key and closed-loop ``sentences``, the airports'
    separations and finals, and the step."""
    counts: Counter = Counter()
    kept, recorded = [], []
    kind_index = WINDOW_KINDS.index(kind)
    for place, anchor in enumerate(chosen):
        code = anchor.scene.geometry.code
        rng = np.random.default_rng([SEED, int(span_s), kind_index, place])
        shaped = kind_window(kind, anchor, rng, context["separations"][code])
        if shaped is None:
            counts["no_window_of_kind"] += 1
            continue
        window, why = flown_aligned(shaped, span_s, joinable, context["sentences"], not_taken_over)
        out_by = left_out(judged_window(window, context["signals"], context["step_s"]), context["separations"][code],
                          context["finals"][code], context["step_s"])
        if out_by:
            given = window.given_rows()
            counts["left_out"] += 1
            counts["left_out_by_anchor"] += 0 in out_by
            counts["left_out_by_a_taken_over_aircraft"] += any(given[k] > 0 for k in out_by)
            counts["left_out_by_a_joined_aircraft"] += any(k > 0 and given[k] == 0 for k in out_by)
            continue
        kept.append(window)
        recorded.append(why)
    return {"anchors": len(chosen), **dict(counts), "kept": takeover_summary(kept, recorded)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True, help="the sentence artefact")
    parser.add_argument("--executor", type=Path, required=True, help="the directory of the artefact's executor spec")
    parser.add_argument("--interval-s", type=float, required=True, help="Δ (vocabulary D11: the user chose 4 s)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory outside outputs/")
    parser.add_argument("--splits", nargs="+", default=list(CENSUS_SPLITS), choices=CENSUS_SPLITS)
    parser.add_argument("--spans-min", nargs="+", type=float, default=list(SPANS_MIN))
    parser.add_argument("--kinds", nargs="+", default=list(WINDOW_KINDS), choices=WINDOW_KINDS)
    parser.add_argument("--sample", type=int, default=None, help="N anchors of each airport and split (D55)")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT,
                        help="the CIFP procedures of the finals (prior §7 item 6)")
    args = parser.parse_args(argv)
    instructions, executor, out, procedure_root = (repo_path(p) for p in (
        args.instructions, args.executor, args.out, args.procedure_root))
    if out.exists():
        parser.error(f"{out} exists; a census is written to a new directory")
    if out.resolve().is_relative_to(OUTPUTS.resolve()):
        parser.error("a census is a measurement: it writes outside outputs/ (outline §5 rules 7, 12)")
    if any(span <= 0 for span in args.spans_min):
        parser.error("a span is above 0 min (L = 0 is stage C's window)")
    _, _, words = open_closed_loop(instructions, executor)
    spec, geometries = load_spec(instructions), load_candidates(instructions)
    common = {"separations": {code: airport_separation(g) for code, g in geometries.items()},
              "finals": {code: airport_finals(g, root=procedure_root) for code, g in geometries.items()},
              "step_s": spec.step_s}
    record: dict[str, Any] = {"schema": CENSUS_SCHEMA, "written_utc": utc_now(), "instructions": str(instructions),
                              "executor": str(executor), "spec_sha256": spec.sha256, "row_interval_s": args.interval_s,
                              "spans_min": args.spans_min, "kinds": args.kinds, "sample": args.sample,
                              "sample_seed": SEED if args.sample else None, "git": git_state(),
                              "splits": {}}
    out.mkdir(parents=True)
    for split in args.splits:
        data = split_data(instructions, split, words, args.interval_s, geometries, executor)
        context = {**common, "signals": data["signals"], "sentences": data["sentences"]}
        not_taken_over, joinable = takeover_rule(data), Anchors(data["commandable"])
        chosen = chosen_anchors(data["windows"], args.sample, np.random.default_rng([SEED, CENSUS_SPLITS.index(split)]))
        record["splits"][split] = {
            "anchors": len(chosen), "real_windows": len(data["windows"]),
            "spans": {f"{span:g}min": {kind: kind_census(chosen, kind, span * 60.0, joinable, not_taken_over, context)
                                       for kind in args.kinds} for span in args.spans_min}}
        write_json_atomic(out / "census.json", {**record, "complete": False})     # each split kept as it is done
        data["start"].release()
    record["complete"] = True
    write_json_atomic(out / "census.json", record)
    print(json.dumps({"out": str(out), "anchors": {s: r["anchors"] for s, r in record["splits"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
