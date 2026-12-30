"""Write the executor's spec: its dynamics, limits and start rule, and the reference tracks that check its code.

The executor (Tier-2) takes no information beyond the vocabulary, the dynamics and the values decided or assumed: the
roll rate p 15°/s (`ROLL_RATE_DEG_S`), the actuators' first-order time constants (assumed, not identified from data);
the words' leads are the vocabulary's, read at run time; the limits are physical (the load band, the stall, the thrust
box, the bank the wing can turn at). The landing judge's decision-altitude check has no parameter (the evaluation
module's vertical bound and the FAS cone); each candidate runway's published vertical path and decision altitude (the
artefact's `candidates.json`) are recorded in ``measurements.json`` as the spec is written. Nothing is measured from
data. The design's fixed choices are module constants below. Writes ``spec.json`` + ``measurements.json`` into
``--dir`` (never over an existing file), from a clean tree only: the spec records the commit it was measured at. Then,
in the same run, it writes the spec's reference tracks, flown by that code (`autopilot.conformance`): every process that
opens the spec flies them again first and is refused by name off them.

The start rule (how the start state reads the observed rows before the row it starts at) is the user's choice from a
measurement of the rules, given with ``--start-rule``; only the rules of `params.FORMAL_START_RULES` are written (the
data plane's centred fit, which reads up to 7.5 s after the row, was only a comparison). ``--airframe`` and
``--bank-error-gain`` (`params` THE AIRFRAME, THE BANK'S ERROR GAIN): each default is the executor that a spec written
without the option has.

    python learning/run_ts.py executor_spec \\
        --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --dir outputs/learning/POOLED/executor/<name> --start-rule <rule>

Design: vocabulary.md §5, §7.2, §8, §12.1, §14 (D2, D38, D61, D73, D77).
"""

from __future__ import annotations

import argparse
import os
import platform
from dataclasses import asdict
from pathlib import Path

# τ_x, τ_φ, τ_n and the roll rate p: the plant's one definition, shared with the optimizer (`aerodynamic_model.actuators`).
from aerodynamic_model.actuators import (
    BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S, ROLL_RATE_DEG_S, THRUST_TIME_CONSTANT_S,
)
from ts_transformer.autopilot import conformance
from executor.params import AIRFRAMES, FORMAL_START_RULES, LATER_SETTINGS, ExecutorParams
from executor.spec import params_sha256, write_spec
from labeller.artefact import load_candidates, load_spec
from labeller.conformance import require_conforming_labeller
from ts_transformer.repo_layout import REPO_ROOT, git_state

#: Δt, the control period, s (the user's choice).
CYCLE_S = 1.0
#: A flight is given this many times its own instruction sequence's time before it times out.
TIMEOUT_FACTOR = 1.5


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True, help="the instruction artefact the executor flies")
    parser.add_argument("--dir", type=Path, required=True, help="the new executor spec directory")
    parser.add_argument("--start-rule", required=True, choices=FORMAL_START_RULES,
                        help="how the start state reads the observed rows before it (D77; the user's choice, A33)")
    parser.add_argument("--airframe", choices=AIRFRAMES, default=LATER_SETTINGS["airframe"],
                        help="the polar and the thrust's range (`params` THE AIRFRAME)")
    parser.add_argument("--bank-error-gain", type=float, default=LATER_SETTINGS["bank_error_gain"],
                        help="the bank asked for at most this × the heading error, deg/deg (0: none)")
    args = parser.parse_args(argv)
    # normalised (".." resolved, links kept): a worktree's data trees are links to the main tree's
    instructions = Path(os.path.normpath(args.instructions if args.instructions.is_absolute()
                                         else REPO_ROOT / args.instructions))
    directory = args.dir if args.dir.is_absolute() else REPO_ROOT / args.dir
    if directory.exists():
        parser.error(f"{directory} exists; an executor spec is never overwritten")
    # named as the repository names it (a worktree's data trees are links to the main tree's)
    if not instructions.is_relative_to(REPO_ROOT):
        parser.error(f"{instructions} is outside this repository ({REPO_ROOT}); name the artefact inside it")
    artefact_name = instructions.relative_to(REPO_ROOT).as_posix()
    git = git_state()
    if git["dirty"]:
        parser.error("the tree has uncommitted changes; an executor spec is measured at a commit")
    labeller = require_conforming_labeller(instructions)
    spec = load_spec(instructions)

    params = ExecutorParams(cycle_s=CYCLE_S, bank_rate_deg_s=ROLL_RATE_DEG_S,
                            thrust_time_constant_s=THRUST_TIME_CONSTANT_S, bank_time_constant_s=BANK_TIME_CONSTANT_S,
                            load_time_constant_s=LOAD_TIME_CONSTANT_S, timeout_factor=TIMEOUT_FACTOR,
                            start_rule=args.start_rule, airframe=args.airframe, bank_error_gain=args.bank_error_gain)
    try:
        params.check(spec, spec.step_s)
    except ValueError as error:
        parser.error(str(error))
    print(f"roll rate p {ROLL_RATE_DEG_S:g}°/s; actuator time constants (assumed) {params.time_constants_s} s",
          flush=True)

    measurements = {
        "decided": {
            "bank_rate_deg_s": {"value": ROLL_RATE_DEG_S,
                                "rule": "the user's decision D2 (vocabulary §5.4, 2026-10-11): the largest rate the "
                                        "actual bank is rolled at, from the roll-rate sweep on the lag plant"},
        },
        "assumed": {
            "time_constants_s": {"value": list(params.time_constants_s),
                                 "rule": "thrust, bank, load factor: the control path's TSConfig defaults, not "
                                         "identified from data (vocabulary §8); accepted over the literature's "
                                         "1–3.5 s for the bank (V3)"},
        },
        "from_the_vocabulary": {"heading_lead_s": spec.heading_lead_s, "angle_lead_s": spec.angle_lead_s,
                                "speed_lead_s": spec.speed_lead_s, "lined_up_deg": spec.lined_up_deg},
        "from_the_runway": {
            "rule": "each candidate's published threshold crossing height, glidepath angle and decision altitude (the "
                    "judge's decision-altitude check), from the artefact's candidates.json (D61); recorded here as the "
                    "spec was written",
            "published": {code: {candidate.ident: asdict(candidate.vertical_path) for candidate in geometry.candidates}
                          for code, geometry in sorted(load_candidates(instructions).items())},
        },
        "fixed": {"cycle_s": CYCLE_S, "timeout_factor": TIMEOUT_FACTOR},
        "chosen": {"start_rule": {"value": args.start_rule,
                                  "rule": "the user's choice from the measurement of A33 (D77): how the start state "
                                          "takes its velocity from the observed rows at or before its row"}},
    }
    source = {"python": platform.python_version(), "instructions": artefact_name, "git": git,
              "labeller_check": {"flights": labeller.flights, "read_otherwise": len(labeller.mismatches)}}
    write_spec(directory, params, spec.sha256, measurements, source)
    print(f"executor spec {params_sha256(params)[:12]} → {directory}")
    for name, value in asdict(params).items():
        print(f"  {name:26s} {value}")
    # its reference tracks, flown by the code that measured it in this run, and this code flies them alike in
    # every way it flies
    print(f"reference tracks → {conformance.write_reference(directory, instructions)}", flush=True)
    checked = conformance.check(directory, instructions)
    if not checked.passed:
        raise SystemExit(f"the code that measured the spec does not fly its own reference alike in every way: "
                         f"{checked.summary()}")
    print(f"flown alike in every way: {checked.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
