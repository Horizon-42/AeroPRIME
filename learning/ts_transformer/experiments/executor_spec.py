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
``--bank-error-gain`` (`params` THE AIRFRAME, THE BANK'S ERROR GAIN), ``--bank-max``, ``--normal-accel-max``,
``--speed-floor-ratio``, ``--turn-rate-max``, ``--longitudinal-accel-max``, ``--thrust-up`` and
``--go-around-bank-max`` (`params` THE FLYING LIMITS) and ``--variation-floor`` (`params` THE VARIATION FLOOR): each
default is the executor that a spec written without the
option has. The capture acceleration (`params` THE CAPTURE) is the vocabulary spec's `level_capture_accel_mps2` (the
labels say a level where its capture starts). ``--roll-rate`` sets p (default `ROLL_RATE_DEG_S`, the optimizer's too).

The flying limits of an airliner in service (the user, 2026-11-19; docs/simulation/executor/realism_review.zh.md):

    --roll-rate 5 --bank-max 30 --normal-accel-max 1.524 --speed-floor-ratio 1.23 \\
    --turn-rate-max 3 --longitudinal-accel-max 0.61 --thrust-up 2.7 --go-around-bank-max 15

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
from data_roots import repo_path

#: Δt, the control period, s (the user's choice).
CYCLE_S = 1.0
#: A flight is given this many times its own instruction sequence's time before it times out.
TIMEOUT_FACTOR = 1.5
#: Where each flying limit of an airliner in service comes from (the user, 2026-11-19; the sources and the quotes:
#: docs/simulation/executor/realism_review.zh.md, docs/literature/flyability_limits, roll_rate_and_turn_response,
#: control_normalization): each value and its source. ``measurements.json`` records the source of each value a spec
#: sets away from the executor before it, or that the value was given with no source.
IN_SERVICE = {
    "bank_rate_deg_s": (5.0, "FAA Order 8260.3G App. E Sec. 4 ¶6.a (roll-in/out nominally 3°/s, up to 5°/s); PANS-OPS "
                       "25° bank established in 5 s; the normal manual rate of NASA TN D-5957 (≈5°/s)"),
    "bank_max_deg": (30.0, "the recorded turns: bank on turning rows p95 26.0°, p99 28.9°, p99.9 31.5° (instruction "
                    "artefact v24 measurements, 1.67 M rows); with the turn-rate cap below this is PANS-OPS Doc 8168 "
                    "Vol II I-4-3 3.6.2 f) ('25° or the bank angle giving a turn rate of 3° per second, whichever is "
                    "the lesser') at the approach speeds, and leaves the faster recorded turns flyable"),
    "normal_accel_max_mps2": (1.524, "5 ft/s²: BADA 3.7 User Manual §5.2, a_n,max for civil flight"),
    "speed_floor_stall_ratio": (1.23, "14 CFR 25.125(b)(2)(i)(A), V_REF not less than 1.23 V_SR0"),
    "turn_rate_max_deg_s": (3.0, "PANS-OPS Doc 8168 Vol II Table I-2-3-1 general note 2: 'The rate of turn … shall not "
                           "be greater than 3º/s'; recorded turning rows p99 3.2°/s"),
    "longitudinal_accel_max_mps2": (0.61, "2 ft/s²: BADA 3.7 User Manual §5.2, a_l,max for civil flight; recorded "
                                   "ground-speed transitions p95 0.64 m/s² (instruction artefact v24 measurements)"),
    "thrust_up_time_constant_s": (2.7, "14 CFR 25.119: go-around thrust 'eight seconds after initiation of movement of "
                                 "the power controls from the minimum flight idle'; our reading: a first-order lag "
                                 "95 % there in 8 s, τ = 8 / 3"),
    "go_around_bank_max_deg": (15.0, "PANS-OPS Doc 8168 Vol II I-4-6 6.4.3 f) (missed approach: 'Average achieved bank "
                              "angle: 15°'); our reading: while the go-around climbs to its altitude target"),
}
#: The executor before the flying limits, each setting's value (the roll rate is the optimizer's p).
BEFORE = {**LATER_SETTINGS, "bank_rate_deg_s": ROLL_RATE_DEG_S}


def _source(name: str, value: float) -> str:
    known, source = IN_SERVICE[name]
    return source if value == known else "given at the command line; no source recorded"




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
    parser.add_argument("--roll-rate", type=float, default=ROLL_RATE_DEG_S, help="p, the largest roll rate, deg/s")
    parser.add_argument("--bank-max", type=float, default=LATER_SETTINGS["bank_max_deg"], help="the largest bank, deg")
    parser.add_argument("--normal-accel-max", type=float, default=LATER_SETTINGS["normal_accel_max_mps2"],
                        help="the largest acceleration normal to the path in the vertical plane, m/s² (0: none)")
    parser.add_argument("--speed-floor-ratio", type=float, default=LATER_SETTINGS["speed_floor_stall_ratio"],
                        help="the speed floor as a multiple of the stall speed at the load factor")
    parser.add_argument("--turn-rate-max", type=float, default=LATER_SETTINGS["turn_rate_max_deg_s"],
                        help="the largest turn rate, deg/s (0: none)")
    parser.add_argument("--longitudinal-accel-max", type=float, default=LATER_SETTINGS["longitudinal_accel_max_mps2"],
                        help="the largest airspeed rate either way, m/s² (0: none)")
    parser.add_argument("--thrust-up", type=float, default=LATER_SETTINGS["thrust_up_time_constant_s"],
                        help="the thrust's lag while it rises, s (0: the one thrust lag)")
    parser.add_argument("--go-around-bank-max", type=float, default=LATER_SETTINGS["go_around_bank_max_deg"],
                        help="the largest bank in a go-around's climb, deg (0: none)")
    parser.add_argument("--variation-floor", type=float, default=LATER_SETTINGS["variation_floor"],
                        help="a varied value's least factor under a variation seed, in (0, 1] (1: no variation)")
    args = parser.parse_args(argv)
    # normalised (".." resolved, links kept): a worktree's data trees are links to the main tree's
    instructions = Path(os.path.normpath(repo_path(args.instructions)))
    directory = repo_path(args.dir)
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

    params = ExecutorParams(cycle_s=CYCLE_S, bank_rate_deg_s=args.roll_rate,
                            thrust_time_constant_s=THRUST_TIME_CONSTANT_S, bank_time_constant_s=BANK_TIME_CONSTANT_S,
                            load_time_constant_s=LOAD_TIME_CONSTANT_S, timeout_factor=TIMEOUT_FACTOR,
                            start_rule=args.start_rule, capture_accel_mps2=spec.level_capture_accel_mps2,
                            airframe=args.airframe, bank_error_gain=args.bank_error_gain,
                            bank_max_deg=args.bank_max, normal_accel_max_mps2=args.normal_accel_max,
                            speed_floor_stall_ratio=args.speed_floor_ratio,
                            turn_rate_max_deg_s=args.turn_rate_max,
                            longitudinal_accel_max_mps2=args.longitudinal_accel_max,
                            thrust_up_time_constant_s=args.thrust_up, go_around_bank_max_deg=args.go_around_bank_max,
                            variation_floor=args.variation_floor,
                            words_frame=spec.words_frame)     # the executor flies the words in the frame they are said
    try:
        params.check(spec, spec.step_s)
    except ValueError as error:
        parser.error(str(error))
    print(f"roll rate p {params.bank_rate_deg_s:g}°/s; actuator time constants (assumed) {params.time_constants_s} s",
          flush=True)

    measurements = {
        "decided": {
            "bank_rate_deg_s": {"value": params.bank_rate_deg_s,
                                "rule": _source("bank_rate_deg_s", params.bank_rate_deg_s)
                                if params.bank_rate_deg_s != ROLL_RATE_DEG_S
                                else "the user's decision D2 (vocabulary §5.4, 2026-10-11): the largest rate the "
                                     "actual bank is rolled at, from the roll-rate sweep on the lag plant"},
            **{name: {"value": getattr(params, name), "rule": _source(name, getattr(params, name))}
               for name in IN_SERVICE if name != "bank_rate_deg_s" and getattr(params, name) != BEFORE[name]},
            "capture_accel_mps2": {"value": params.capture_accel_mps2,
                                   "rule": "the vocabulary spec's level_capture_accel_mps2 (labeller.measure "
                                           "CAPTURE_SOURCE)"},
        },
        "assumed": {
            "time_constants_s": {"value": list(params.time_constants_s),
                                 "rule": "thrust, bank, load factor: the control path's TSConfig defaults, not "
                                         "identified from data (vocabulary §8); accepted over the literature's "
                                         "1–3.5 s for the bank (V3)"},
        },
        "from_the_vocabulary": {"lined_up_deg": spec.lined_up_deg,
                                "descent_angle_max_deg": spec.descent_angle_max_deg,
                                "climb_angle_max_deg": spec.climb_angle_max_deg,
                                "step_targets": "each word is reached at the next step: a heading, an altitude and a "
                                                "speed target one row interval Δ after it is heard; the altitude law "
                                                "solves the path angle within the flyable angles (executor.vertical)"},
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
