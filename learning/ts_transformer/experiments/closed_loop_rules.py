"""Read a drawn sample of flights in closed loop under a correction rule, and measure what they say and fly.

The rule is `labeller.closed_loop`'s THE CORRECTION RULE. The drawn flights of one split are read in closed loop at
one row interval by an executor spec, with the correction words of ``rule``. The readout is what they say and fly: the
landed share and the outcomes, the heading, bank and angle reversals a minute (`post.turns.Turns`' counts), the bank
flown, and the lateral error at the last said row. A measurement: nothing is written into the artefact; the numbers
go to ``--output`` (never over an existing file). Train and select only (val is read on the user's word, test never).

    python learning/run_ts.py closed_loop_rules --split select --per-airport 100 --seed 2026 --row-interval-s 4 \\
        --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --executor outputs/learning/POOLED/executor/<spec> --no-overshoot-flip --start-rate commanded \\
        --output <file>.json

Design: vocabulary.md §4.9 (D53); post_training.md (D215).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from traffic_scene.grid import interval_rows
from labeller import closed_loop
from ts_transformer.autopilot import replay
from executor.corrector import START_RATES, CorrectionRule
from labeller.artefact import READ_SPLITS, ClosedLoopSentence
from io_utils import utc_now
from ts_transformer.post.turns import angle_reversals, bank_deg, bank_reversals, heading_reversals
from ts_transformer.repo_layout import REPO_ROOT, git_state

#: the bank above which a flown row counts as banked, deg (the column of an earlier readout of the bank)
BANKED_DEG = 5.0


def readout(results: list[Any], interval_s: float, step_s: float, words: Any) -> dict[str, Any]:
    """The numbers of the module docstring over ``results`` (`closed_loop.read_chunked`'s, a sentence or a refusal)."""
    every = interval_rows(interval_s, step_s)
    read = [r for r in results if isinstance(r, ClosedLoopSentence)]
    counts = Counter(heading=0, bank=0, angle=0)
    spoken_s = flown_s = 0.0
    banks, last_lateral = [], []
    for r in read:
        said, flown = r.rows.grid, r.rows.states[r.rows.start * every:]
        counts["heading"] += heading_reversals(said, words.n_heading)
        counts["angle"] += angle_reversals(said, words)
        counts["bank"] += bank_reversals(flown, step_s)
        spoken_s += len(said) * every * step_s
        flown_s += max(len(flown) - 1, 0) * step_s
        banks.append(np.abs(bank_deg(flown, step_s)))
        last_lateral.append(abs(float(r.withheld.lateral_m[-1])))
    bank = np.concatenate(banks) if banks else np.zeros(0)
    outcomes = Counter(r.withheld.outcome for r in read)
    lateral = np.array(last_lateral)
    return {"flights": len(results), "read": len(read),
            "refused": dict(Counter(r.reason for r in results if not isinstance(r, ClosedLoopSentence)).most_common()),
            "outcomes": dict(outcomes.most_common()),
            "landed_share": outcomes["landed"] / len(read) if read else None,
            "reversals_per_min": {name: 60.0 * counts[name] / seconds if seconds else None
                                  for name, seconds in (("heading", spoken_s), ("angle", spoken_s), ("bank", flown_s))},
            "mean_bank_deg": float(bank.mean()) if len(bank) else None,
            "banked_share": float((bank > BANKED_DEG).mean()) if len(bank) else None,
            "last_row_lateral_m": {f"p{q}": float(np.percentile(lateral, q)) for q in (50, 95)} if len(lateral) else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True, help="the executor spec directory")
    parser.add_argument("--split", choices=READ_SPLITS, required=True)
    parser.add_argument("--per-airport", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--row-interval-s", type=float, required=True)
    parser.add_argument("--no-overshoot-flip", action="store_true", help="no opposite correction on an overshoot (D53)")
    parser.add_argument("--start-rate", choices=START_RATES, default=CorrectionRule.start_rate)
    parser.add_argument("--lateral-lead-extra-s", type=float, default=CorrectionRule.lateral_lead_extra_s)
    parser.add_argument("--end-within", type=float, default=CorrectionRule.end_within,
                        help="a correction ends within this share of the tolerance (0: on the path)")
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists")
    if args.per_airport < 1:
        parser.error("--per-airport must be at least 1")
    try:
        rule = CorrectionRule(overshoot_flip=not args.no_overshoot_flip, start_rate=args.start_rate,
                              lateral_lead_extra_s=args.lateral_lead_extra_s, end_within=args.end_within)
    except ValueError as error:
        parser.error(str(error))
    instructions = args.instructions if args.instructions.is_absolute() else REPO_ROOT / args.instructions
    executor = args.executor if args.executor.is_absolute() else REPO_ROOT / args.executor
    params, record, words = replay.open_spec(executor, instructions)
    started = time.perf_counter()
    drawn, readings = replay.draw_readings(instructions, args.split, words.spec, words, per_airport=args.per_airport,
                                           seed=args.seed, groups=(replay.OWN, replay.STAND_IN))
    batch = replay.batch_of(drawn, list(range(len(readings))), readings, args.row_interval_s, words)
    results = closed_loop.read_chunked(batch, params, words, chunk=args.chunk, device=torch.device("cpu"), rule=rule)
    numbers = readout(results, args.row_interval_s, words.spec.step_s, words)
    payload = {"written_utc": utc_now(), "git": git_state(), "instructions": args.instructions.as_posix(),
               "executor": args.executor.as_posix(), "executor_spec_sha256": record["sha256"],
               "split": args.split, "per_airport": args.per_airport, "seed": args.seed,
               "row_interval_s": args.row_interval_s, "rule": asdict(rule), "seconds": time.perf_counter() - started,
               **numbers}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    per_min = numbers["reversals_per_min"]
    print(f"{asdict(rule)}: {numbers['read']} of {numbers['flights']} read, landed {numbers['landed_share']:.1%}; "
          f"reversals a minute heading {per_min['heading']:.2f}, bank {per_min['bank']:.2f}, angle {per_min['angle']:.2f};"
          f" mean bank {numbers['mean_bank_deg']:.1f}°, > {BANKED_DEG:g}° {numbers['banked_share']:.0%}; last row "
          f"lateral p50 / p95 {numbers['last_row_lateral_m']['p50']:.1f} / {numbers['last_row_lateral_m']['p95']:.1f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
