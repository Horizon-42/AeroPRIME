"""Check the labeller, the executor, the closed loop and the edge features by what they read, fly and compute.

The labeller reads an artefact's reference flights again (`labeller.conformance`) and must give the same instruction
sequences and refusals. With ``--executor``, the executor then flies every reference track of its spec again, in every
way it flies (`autopilot.conformance`), and the new tracks are compared with the reference within the bounds; the
executor's check needs a conforming labeller (its flights are read again), so it runs only after the labeller's passes.
When the artefact has closed-loop sentences, the closed-loop reading then reads its reference again
(`labeller.closed_loop.check`). With ``--edges`` (a census's ``conformance/edges.npz``), the edge features are computed
again for their reference steps (`post.conformance`). A test artefact is checked by its source's references
(`labeller.artefact.reference_artefact`, as the readers did). Nothing is written (the references are written with the
artefact, the spec, the closed-loop sentences and the census).

These checks run here, in the tests (`tests/test_formal_conformance.py`) and at the start of a campaign
(`campaign_train`, `prior_campaign`); no other runner runs them (the user, 2026-11-16: a check of the code runs where
the code is checked, not in every run). Run it after a change of the labeller, the executor, the closed loop or the
edge features, and once before a batch of readouts.

    python learning/run_ts.py conformance --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        [--executor outputs/learning/POOLED/executor/<spec>] [--edges <census>/conformance/edges.npz]

Design: vocabulary.md §7.2 (D73); outline.md (D21). Was `instruction_conformance` and `executor_conformance` (merged
2026-11-16, the script audit).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from labeller import closed_loop
from labeller import conformance as labeller_conformance
from labeller.artefact import CLOSED_LOOP_DIRECTORY, reference_artefact
from ts_transformer.autopilot import conformance as executor_conformance
from ts_transformer.autopilot import replay
from ts_transformer.post.conformance import require_conforming_edges
from ts_transformer.repo_layout import REPO_ROOT


def _labeller(instructions: Path) -> bool:
    checked = labeller_conformance.check(instructions)
    print(f"labeller: {checked.flights} reference flights read again; {len(checked.mismatches)} read otherwise",
          flush=True)
    for name, problems in list(checked.mismatches.items())[:20]:
        print(f"  {name}: " + "; ".join(problems[:6]))
    print("labeller conforming" if checked.passed else "labeller NOT conforming")
    return checked.passed


def _executor(executor: Path, instructions: Path) -> bool:
    checked = executor_conformance.check(executor, instructions)
    for mode, difference in checked.differences.items():
        summary = difference.summary()
        print(f"executor {mode}: {summary['flights']} flights, states {summary['horizontal_m']:.3g} m / "
              f"{summary['vertical_m']:.3g} m apart, other floats {summary['other']:.3g}; "
              f"{summary['mismatched_flights']} beyond the bounds", flush=True)
        for name, problems in difference.mismatches.items():
            print(f"  {name}: " + "; ".join(problems[:6]) + (" …" if len(problems) > 6 else ""))
    print("executor conforming" if checked.passed else "executor NOT conforming")
    return checked.passed


def _closed_loop(executor: Path, instructions: Path) -> bool:
    params, _, words = replay.open_spec(executor, instructions)
    checked = closed_loop.check(instructions, params, words)
    print(f"closed loop: {checked.flights} reference flights read again, largest state difference "
          f"{checked.largest_state_difference_m:.3g} m", flush=True)
    for name, problems in list(checked.mismatches.items())[:20]:
        print(f"  {name}: " + "; ".join(problems[:6]))
    print("closed loop conforming" if checked.passed else "closed loop NOT conforming")
    return checked.passed


def _edges(reference: Path) -> bool:
    try:
        checked = require_conforming_edges(reference)
    except ValueError as refused:
        print(f"edge features NOT conforming: {refused}")
        return False
    print(f"edge features: {checked.steps} reference steps, {checked.tokens} tokens, largest difference "
          f"{checked.max_difference:.3g}; conforming", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True,
                        help="the instruction artefact (with its conformance/)")
    parser.add_argument("--executor", type=Path,
                        help="an executor spec directory that flies the artefact: check it too, and the closed loop "
                             "when the artefact has closed-loop sentences")
    parser.add_argument("--edges", type=Path, help="a census's edge-feature reference (conformance/edges.npz): check it")
    args = parser.parse_args(argv)
    given = args.instructions if args.instructions.is_absolute() else REPO_ROOT / args.instructions
    instructions = reference_artefact(given)                 # a test artefact is checked by its source's references
    if instructions != given:
        print(f"{given.name} is a test artefact: checked by the references of {instructions.name}")
    passed = _labeller(instructions)
    if args.executor is not None:
        executor = args.executor if args.executor.is_absolute() else REPO_ROOT / args.executor
        if passed:
            passed = _executor(executor, instructions)
        else:
            print("executor not checked: its check reads the flights again with the labeller")
        if (instructions / CLOSED_LOOP_DIRECTORY).is_dir():
            if passed:
                passed = _closed_loop(executor, instructions)
            else:
                print("closed loop not checked: its check flies with the labeller and the executor")
    if args.edges is not None:
        passed = _edges(args.edges if args.edges.is_absolute() else REPO_ROOT / args.edges) and passed
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
