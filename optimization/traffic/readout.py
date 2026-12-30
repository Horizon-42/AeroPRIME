"""The readout of a fixed traffic run: what ``summary.json`` and the ``*_traffic.json`` sidecars say.

    ./py -m optimization.traffic.readout <fixed run output dir> [...]

(The readouts of the archived M1 and M2 runs were deleted 2026-11-20, architecture review §5.)

Of the whole set and of each kind and span: what `block_counts` counts, the windows left with a loss after the final
check, the windows M3 could not run, and the solve time of every scenario (`timing_of`; the multi-aircraft design §8.5).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]      # for import_roots (a run as a file)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()

from judge.record_files import EVAL_SUFFIX, STATES_SUFFIX  # noqa: E402
from judge.record_files import sidecar_filename  # noqa: E402
from optimization.traffic import WINDOWS_JOINT_MODE, WINDOWS_SEQ_MODE  # noqa: E402
from optimization.traffic import BLOCK_RECORD_SCHEMA  # noqa: E402

#: A slot later than its ETA by more than this is "delayed" (the approach clock's round trip leaves ~1e-7 s).
_DELAY_TOLERANCE_S = 1e-3


def _require_schema(summary: dict, expected: str, where: Path) -> None:
    """Refuse a run whose records another schema wrote (e.g. v3: judged under the deleted VISUAL reading), by name."""
    found = summary["optimization_config"]["traffic"]["schema"]
    if found != expected:
        raise ValueError(f"{where}: records of schema {found!r}, this readout reads {expected!r}")


def _sidecar(batch_dir: Path, row: dict, suffix: str) -> dict:
    """A summary row's sidecar: a solved row's, or a failed row's failed sidecar (named from its eval record)."""
    states = row["states_file"] or row["eval_file"].removesuffix(EVAL_SUFFIX) + STATES_SUFFIX
    return json.loads((batch_dir / sidecar_filename(states, suffix)).read_text(encoding="utf-8"))


def _spread(values: list[float]) -> dict:
    return ({"n": len(values), "mean": float(np.mean(values)), "median": float(np.median(values)),
             "p95": float(np.percentile(values, 95)), "max": float(max(values))} if values else {"n": 0})


def block_counts(blocks: list[dict]) -> dict:
    """What a run of blocks counts (each block's summary), its timing apart."""
    outcomes, delays = Counter(), []
    left = {"answered": 0, "not_answered": 0}
    aircraft = scheduled = 0
    failed_blocks = [b["label"] for b in blocks if "error" in b]
    for block in blocks:
        if "error" in block:
            continue
        aircraft += block["aircraft"]
        scheduled += block["scheduled"]
        delay = {slot["flight_key"]: slot["delay_s"] for slot in block["slots"]}
        delays += list(delay.values())
        for key, outcome in block["outcomes"].items():
            if outcome.startswith("BaselineFailed: ETA"):
                outcomes["eta_failed"] += 1
            elif outcome.startswith("BaselineFailed: slot"):
                outcomes["slot_failed"] += 1
            elif outcome == "solve_failed":
                outcomes["solve_failed_" + ("delayed" if delay[key] > _DELAY_TOLERANCE_S else "undelayed")] += 1
            else:
                outcomes[outcome] += 1
        for losses in block["final_losses"].values():
            for kind in ("answered", "not_answered"):
                left[kind] += losses[kind] > 0
    return {
        "blocks": len(blocks),
        "failed_blocks": failed_blocks,
        "aircraft": aircraft,
        "skipped_no_dynamics": sum(block["skipped_no_dynamics"] for block in blocks),
        "scheduled": scheduled,
        "delay_s": ({"median": float(np.median(delays)), "max": float(max(delays)),
                     "delayed_over_60s": sum(d > 60.0 for d in delays)} if delays else {}),
        "outcomes": dict(outcomes),
        "flown_aircraft_with_a_loss_left_after_the_block": left,
    }


def fixed_readout(out: Path) -> dict:
    """A fixed run (``traffic_optimization.py fixed``; its ``summary.json`` written when every window was done): of the
    whole set and of each kind and span, what `block_counts` counts, the windows whose flown aircraft are left with a
    loss after the final check (one they answer for; one they do not), the windows M3 could not run, and the solve
    time of every scenario."""
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if summary["mode"] not in (WINDOWS_JOINT_MODE, WINDOWS_SEQ_MODE) or "fixed_windows" not in summary:
        raise ValueError(f"{out}: mode {summary['mode']!r}, not a fixed run")
    _require_schema(summary, BLOCK_RECORD_SCHEMA, out)
    windows = summary["windows"]

    def counts(group: list[dict]) -> dict:
        left = {kind: sum(any(losses[kind] > 0 for losses in w["final_losses"].values()) for w in group
                          if "error" not in w) for kind in ("answered", "not_answered")}
        return {**block_counts(group), "windows_with_a_loss_left": left,
                "joint_errors": sum("error" in w.get("joint", {}) for w in group),
                "anchor_not_flown": sum(_anchor_not_flown(w) for w in group if "error" not in w)}

    groups: dict[str, list[dict]] = {}
    for w in windows:
        groups.setdefault(f"{w['window']['kind']} L{w['window']['span_s']:g}", []).append(w)
    rows = [row for w in windows for row in w["results"]]
    solve = timing_of([(Path(out) / "windows" / f"{w['place']:04d}", w["results"]) for w in windows])
    return {"windows": len(windows), "all": counts(windows),
            "by_kind_and_span": {name: counts(group) for name, group in sorted(groups.items())},
            "records": len(rows), "timing": solve}


def _anchor_not_flown(window: dict) -> bool:
    """Whether a fixed window's anchor was not flown (no dynamics model, or its ETA or slot solve failed): it flies its
    record (window B: its moved record up to t0, read as landing there; `traffic.layer_window`)."""
    key = window["window"]["anchor"].partition(":")[2]
    return key in window["no_dynamics"] or window["outcomes"][key].startswith("BaselineFailed")


def timing_of(parts: list[tuple[Path, list[dict]]]) -> dict:
    """`timing` over the records of several directories (each with its rows): the scenarios' solve times together."""
    merged: dict[str, list] = {"wall": [], "cpu": []}
    scenarios = untimed = 0
    for directory, rows in parts:
        for row in rows:
            side = _sidecar(directory, row, "_traffic.json")
            scenarios += 1
            if side["solves"] is None:
                untimed += 1
                continue
            merged["wall"].append(sum(s["wallS"] for s in side["solves"]))
            merged["cpu"].append(sum(s["cpuS"] for s in side["solves"]))
    return {"scenarios": scenarios, "untimed_scenarios": untimed, "solve_wall_s": _spread(merged["wall"]),
            "solve_cpu_s": _spread(merged["cpu"])}


def main() -> None:
    for arg in sys.argv[1:]:
        print(arg)
        print(json.dumps(fixed_readout(Path(arg)), indent=1))


if __name__ == "__main__":
    main()
