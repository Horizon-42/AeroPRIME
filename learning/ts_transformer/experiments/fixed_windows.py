"""A fixed multi-aircraft window set: the real and augmented traffic windows of one split of an instruction artefact,
drawn once by the shared window layer, written as records, read back and rebuilt, and kept read-only
(`traffic_windows.fixed_sets`; the user, 2026-11-09 and 2026-11-13: one set for every method; 2026-11-16: the drawer
takes the split to draw from, the val days by default, the test days only when asked).

THE INPUT is an instruction artefact and its split, its closed-loop sentences at Δ written (`instruction_closed_loop`):
by default the val days of a development artefact (``--split`` another of its splits); with ``--test`` a TEST artefact
(`instruction_signals --open-test`, C32), whose one split is the test days. A test artefact without ``--test`` and a
development artefact with it are refused. No model and no executor are opened: the windows are data; the read of a model
on a list of the test days stays once a model (`labeller.test_reads`, by the reader that will read them).

WHICH METHOD CAN FLY A FLIGHT (`campaign.test_window_set.unflyable`): the two-tier model flies a flight that may be commanded and holds a
closed-loop sentence at Δ; the optimizer flies every flight that may be commanded (rule 1 of the window rules holds its
flight model, and its runway is a candidate with a threshold), and refuses by name a flight it cannot build. A window is
kept only when both methods can fly every commanded aircraft of it; the set counts the windows each method left out.

THE OUTPUT, a new directory: ``real.json`` (the real list) and ``augmented.json`` (the augmented list, each window with
the place of the real window it was built from; none with ``--augmented-per-airport 0``, the user's choice for KAUS on
2026-11-15: its real windows alone), each in the format `record.FIXED_WINDOWS_SCHEMA` with what built it
(the artefact, its source, Δ, the spans, the seed, the recorded traffic (``recorded_traffic``: the level and its
artefact, `traffic_windows.traffic_levels`), the counts per airport, the commit), the flights each method cannot
fly by reason and what the draw counted; then every window read back from the files and rebuilt (`fixed_sets.rebuilt`),
and ``SHA256SUMS``; the files read-only. Written under `outputs/` only from a clean tree.

    python learning/run_ts.py fixed_windows --instructions outputs/learning/POOLED/instruction_language/v24_20261101 \\
        --interval-s 4 --out outputs/learning/POOLED/multi/<new directory>              # the val days
    python learning/run_ts.py fixed_windows --test --instructions <its test artefact> --interval-s 4 --out <new directory>

Design: multi_control.md §3.1 (D232, D259, D295); outline.md (D85); contracts C32; the architecture plan, step 4.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from data_roots import OUTPUTS, repo_path
from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from io_utils import file_sha256, utc_now, write_json_atomic
from labeller.artefact import TEST_SPLIT, artefact_splits, closed_loop_indices, opened_from
from traffic_windows.fixed_sets import (
    AUGMENTED_KINDS, SplitWindows, augmented_list, real_list, rebuilt, split_windows,
)
from traffic_windows.record import FIXED_WINDOWS_SCHEMA, window_record
from traffic_windows.scene import Window
from traffic_windows.traffic_levels import (ARRIVALS, ARRIVALS_ONLY, FIELD, JUDGE_HELP, JUDGES_ABOVE_ARRIVALS, LEVELS,
                                            RecordedTraffic)
from ts_transformer.campaign.arguments import recorded_traffic_of
from ts_transformer.campaign.test_window_set import SEED, SPANS_MIN, unflyable
from ts_transformer.repo_layout import git_state

#: The real windows of each airport and span: as many as stage D's selection and validation readouts read.
PER_AIRPORT = 100
#: The augmented windows of each airport, span and kind.
AUGMENTED_PER_AIRPORT = 20
#: The two files of a set.
REAL_FILE, AUGMENTED_FILE = "real.json", "augmented.json"


def counted_by(windows: Sequence[Any], key) -> dict[str, int]:
    """How many of ``windows`` each value of ``key`` has, by value."""
    return dict(sorted(Counter(key(w) for w in windows).items()))


def read_set(directory: Path, split: SplitWindows, names: Sequence[str]) -> dict[str, int]:
    """Every window of the files ``names`` of the set in ``directory`` rebuilt from its record (`fixed_sets.rebuilt`);
    the windows of each file."""
    out = {}
    for name in names:
        record = json.loads((directory / name).read_text(encoding="utf-8"))
        if record["schema"] != FIXED_WINDOWS_SCHEMA:
            raise ValueError(f"{directory / name}: format {record['schema']!r}, not {FIXED_WINDOWS_SCHEMA!r}")
        for item in record["windows"]:
            rebuilt(split, item["window"])
        out[name] = len(record["windows"])
    return out


def drawn_split(instructions: Path, split_name: str, interval_s: float, procedure_root: Path,
                traffic: RecordedTraffic = ARRIVALS_ONLY
                ) -> tuple[SplitWindows, list[Window], dict[str, dict[str, str]], str]:
    """The split ``split_name`` of ``instructions`` as the set draws it (`fixed_sets.split_windows` with the methods'
    refusals; the recorded traffic of ``traffic``), its anchors (every flight that may be commanded), by method the
    flights it cannot fly, and the sha256 of the artefact's spec."""
    split, windows, spec, _geometries = split_windows(instructions, split_name, interval_s, procedure_root, traffic)
    methods = unflyable(windows, closed_loop_indices(instructions, split_name, interval_s, spec))
    return replace(split, unflyable=methods), windows, methods, spec.sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True,
                        help="a development artefact, or with --test a test artefact (C32)")
    parser.add_argument("--split", help="the development artefact's split to draw from (default val)")
    parser.add_argument("--test", action="store_true",
                        help="draw the test days of a test artefact; without it a test artefact is refused")
    parser.add_argument("--interval-s", type=float, required=True, help="Δ (vocabulary D11: the user chose 4 s)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--spans-min", nargs="+", type=float, default=list(SPANS_MIN))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--per-airport", type=int, default=PER_AIRPORT, help="real windows of each airport and span")
    parser.add_argument("--augmented-per-airport", type=int, default=AUGMENTED_PER_AIRPORT,
                        help="augmented windows of each airport, span and kind (0: no augmented list)")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT,
                        help="the CIFP procedures of the finals (prior §7 item 6)")
    parser.add_argument("--recorded-traffic", choices=LEVELS, default=ARRIVALS,
                        help="the kinds of recorded aircraft of the scenes (traffic_windows.traffic_levels; default "
                             "arrivals, every set's before it); a set of another level is another set")
    parser.add_argument("--recorded-traffic-artefact", type=Path,
                        help="above arrivals: the recorded-traffic artefact of --instructions (C41)")
    parser.add_argument("--judge-contract", choices=JUDGES_ABOVE_ARRIVALS, help=JUDGE_HELP)
    args = parser.parse_args(argv)
    traffic = recorded_traffic_of(args)
    instructions, out, procedure_root = (repo_path(p) for p in (
        args.instructions, args.out, args.procedure_root))
    if out.exists():
        parser.error(f"{out} exists; a set is written once, to a new directory")
    source = opened_from(instructions)
    if args.test != (source is not None):
        parser.error(f"{instructions} is " + ("no test artefact: --test draws the test days of one" if args.test else
                                              "a test artefact: its test days are drawn only with --test"))
    if args.test and args.split is not None:
        parser.error("--test draws the test split of a test artefact; --split names a development artefact's")
    split_name = TEST_SPLIT if args.test else args.split or "val"
    if split_name not in artefact_splits(instructions):
        parser.error(f"{instructions} has no {split_name} split (its splits {artefact_splits(instructions)})")
    if any(span <= 0 for span in args.spans_min) or list(args.spans_min) != sorted(set(args.spans_min)):
        parser.error("the spans are above 0 min and increasing")
    if args.per_airport < 1 or args.augmented_per_airport < 0:
        parser.error("at least one window of each airport and span (real), and of each airport, span and kind "
                     "(augmented) or none")
    git = git_state()
    if out.resolve().is_relative_to(OUTPUTS.resolve()) and git["dirty"]:
        parser.error("a set under outputs/ is written from a clean tree")
    split, anchors, methods, spec_sha256 = drawn_split(instructions, split_name, args.interval_s, procedure_root,
                                                       traffic)
    spans_s = [60.0 * span for span in args.spans_min]
    real, real_left_out = real_list(split, seed=args.seed, spans_s=spans_s, per_airport=args.per_airport)

    built = {"instructions": str(instructions), "source": None if source is None else str(source),
             "spec_sha256": spec_sha256, "row_interval_s": args.interval_s, "split": split_name,
             "spans_s": spans_s, "seed": args.seed, FIELD: traffic.record(), "git": git, "written_utc": utc_now(),
             "unflyable": {method: counted_by(refused.values(), str) for method, refused in methods.items()}}
    airport = lambda w: w.scene.geometry.code                                          # noqa: E731
    out.mkdir(parents=True)
    write_json_atomic(out / REAL_FILE, {
        "schema": FIXED_WINDOWS_SCHEMA, "list": "real", **built, "per_airport": args.per_airport,
        "anchors": counted_by(anchors, airport), "counts": counted_by(real, airport), "left_out": real_left_out,
        "windows": [{"place": p, "window": window_record(w)} for p, w in enumerate(real)]})
    names = [REAL_FILE]
    if args.augmented_per_airport:
        augmented, drawn = augmented_list(split, real, seed=args.seed, per_airport=args.augmented_per_airport)
        write_json_atomic(out / AUGMENTED_FILE, {
            "schema": FIXED_WINDOWS_SCHEMA, "list": "augmented", **built, "kinds": list(AUGMENTED_KINDS),
            "per_airport": args.augmented_per_airport, "real": REAL_FILE, "drawn": drawn,
            "counts": counted_by([w for _, w in augmented], lambda w: f"{airport(w)} {window_record(w)['kind']}"),
            "windows": [{"place": p, "from_real": r, "window": window_record(w)} for p, (r, w) in enumerate(augmented)]})
        names.append(AUGMENTED_FILE)
    read = read_set(out, split, names)                              # every window rebuilt from the written files
    sums = "".join(f"{file_sha256(out / name)}  {name}\n" for name in names)
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8")
    for path in out.iterdir():
        path.chmod(0o444)
    print(f"fixed windows of the {split_name} days: {read} windows, each rebuilt from its record → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
