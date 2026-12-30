"""Read the numbers of the row-interval table (stage A: Δ = 2, 4, 8 s) from the sealed closed-loop sentences (read only).

Usage (from the repository root, in the thesis env: ``conda activate aeroviz``):
``python docs/paper_materials/ablation/scripts/row_interval_numbers.py``.
Output: ``docs/paper_materials/ablation/measured/row_interval_numbers.json``. It reads the closed-loop sentences of the
current labels (``instruction_language/v24_20261101/closed_loop``); it flies nothing and labels nothing. The train and
select splits are read together as one set (the labels are the same procedure on every flight, and no model is
involved). The val split is not read (its readings are sealed, D85).

Every number is computed here from the stored arrays, over the pooled sentences:
- steps, instructions (words other than "unchanged") and correction words: mean per sentence;
- outside the tolerance: of ALL steps of the flown (corrected) path that have a reference (a finite error; past the
  end of the observed path there is no observed height), the share whose |error| exceeds the tolerance in force at
  the step (`lateral_tolerance_m`, `vertical_tolerance_m`: the final's under "no level-off", else the level's). Unlike
  the closed-loop summary, the steps where no correction is permitted are counted too;
- end offset: |lateral error| at the last step of each sentence, median and p95;
- landed: the share of sentences whose outcome is "landed".
The sentence and landing counts must equal the summary's, or the script stops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import import_roots  # noqa: E402

import_roots.install()
from data_roots import POOLED  # noqa: E402
from executor.corrector import lateral_tolerance_m, vertical_tolerance_m  # noqa: E402
from labeller.artefact import load_spec  # noqa: E402
from vocabulary.interval import in_force  # noqa: E402
from vocabulary.words import ALTITUDE, COLUMNS, UNCHANGED, Words  # noqa: E402

LABELS = POOLED / "instruction_language" / "v24_20261101"
CLOSED_LOOP = LABELS / "closed_loop"
OUT = Path(__file__).resolve().parents[1] / "measured" / "row_interval_numbers.json"
SPLITS = ("train", "select")            # read together; val's readings are sealed (D85)
INTERVALS_S = (2, 4, 8)


def split_counts(split: str, interval_s: int, summary: dict, words: Words) -> dict:
    """One split at one row interval: the sums the pooled numbers are made of, and the per-sentence end offsets."""
    a = np.load(CLOSED_LOOP / f"{split}_{interval_s}s.npz")
    offsets, grid, outcome = a["offsets"], a["words"], a["outcome"]
    errors = {"lateral": a["lateral_m"], "vertical": a["vertical_m"]}
    n = len(offsets) - 1
    landed = int((outcome == "landed").sum())
    if n != summary["sentences"] or landed != summary["outcomes"]["landed"]:
        raise SystemExit(f"{split} {interval_s} s: the arrays do not give the summary's sentences or landings")
    altitude = np.concatenate([in_force(grid[offsets[k]:offsets[k + 1]])[:, ALTITUDE] for k in range(n)])
    if not words.has_no_level_off:
        raise SystemExit("an artefact with positions: its final rows are the labeller's (`Reading.final_rows`), not stored")
    final = altitude == words.altitude_no_level_off     # this artefact's vocabulary: its final descent says "no level-off"
    tolerance = {"lateral": lateral_tolerance_m(words, final), "vertical": vertical_tolerance_m(words, final)}
    outside = {}
    for name, e in errors.items():
        measured = np.isfinite(e)
        outside[name] = {"steps": int(measured.sum()),
                         "outside": int((measured & (np.abs(np.nan_to_num(e)) > tolerance[name])).sum())}
    return {"sentences": n, "steps": int(offsets[-1]), "instructions": int((grid != UNCHANGED).sum()),
            "corrections": a["correction"].sum(axis=0).astype(int).tolist(), "landed": landed,
            "outside": outside, "end_offset_m": np.abs(errors["lateral"][offsets[1:] - 1])}


def pooled(parts: list[dict]) -> dict:
    """The pooled numbers of one row interval from its splits' `split_counts`."""
    n = sum(p["sentences"] for p in parts)
    corrections = np.sum([p["corrections"] for p in parts], axis=0)
    end = np.concatenate([p["end_offset_m"] for p in parts])
    share = {}
    for name in ("lateral", "vertical"):
        steps = sum(p["outside"][name]["steps"] for p in parts)
        out = sum(p["outside"][name]["outside"] for p in parts)
        share[name] = {"steps_with_a_reference": steps, "outside": out, "share": out / steps}
    return {"sentences": {p["split"]: p["sentences"] for p in parts} | {"total": n},
            "steps_per_sentence": sum(p["steps"] for p in parts) / n,
            "instructions_per_sentence": sum(p["instructions"] for p in parts) / n,
            "corrections_per_sentence": {c: float(corrections[k] / n) for k, c in enumerate(COLUMNS)},
            "outside_the_tolerance_all_steps": share,
            "end_offset_m": {"p50": float(np.median(end)), "p95": float(np.percentile(end, 95)), "n": len(end)},
            "landed_share": sum(p["landed"] for p in parts) / n}


def main() -> None:
    summary = json.loads((CLOSED_LOOP / "summary.json").read_text())
    spec = load_spec(LABELS)
    words = Words(spec)
    intervals = {}
    for d in INTERVALS_S:
        parts = [split_counts(s, d, summary["splits"][s]["intervals"][str(d)], words) | {"split": s} for s in SPLITS]
        intervals[str(d)] = pooled(parts)
    tolerances = {k: getattr(spec, k) for k in ("closed_loop_lateral_m", "closed_loop_final_lateral_m",
                                                "closed_loop_vertical_m", "closed_loop_final_vertical_m")}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"directory": str(CLOSED_LOOP.relative_to(ROOT)), "executor": summary["executor"],
                               "splits_pooled": list(SPLITS), "tolerances_m": tolerances,
                               "intervals": intervals}, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for d, one in intervals.items():
        c, o, e = one["corrections_per_sentence"], one["outside_the_tolerance_all_steps"], one["end_offset_m"]
        print(f"{d} s: {one['sentences']['total']} sentences, steps {one['steps_per_sentence']:.1f}, instructions "
              f"{one['instructions_per_sentence']:.1f}, corrections heading {c['heading']:.1f} angle {c['angle']:.1f}, "
              f"outside lateral {100 * o['lateral']['share']:.1f} % vertical {100 * o['vertical']['share']:.1f} %, "
              f"end offset p50 {e['p50']:.1f} p95 {e['p95']:.1f} m, landed {100 * one['landed_share']:.2f} %")


if __name__ == "__main__":
    main()
