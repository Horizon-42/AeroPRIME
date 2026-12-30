"""Instruction labeller, step 2: measure the vocabulary's measured values on the TRAIN signals
and write the spec.

Every flight first goes through the labeller's own gate (`labeller.read.admit`): the measured
population is the labelled one, cut before the landing, with the ground-speed refusals applied.
Pass A reads, with a provisional spec (the choices of `measure.SUGGESTED`, stand-ins for the
measured values), the bank in turns, the speed's acceleration between holds, the course error
on the last stretch of the final, and the path angle of every move piece; it also lists the
track's and the altitude's wander for the bands the two tolerances are chosen from. Those set
the bank range, the acceleration bound and the course tolerance; the move pieces' path angles and the climb angles'
distribution are a readout (no angle is a word). Pass B,
with the course tolerance, fits the capture corridor on the aligned final and compares the
heading grids on the rows before it. The altitude grid is fitted again on the level-offs above
the airport elevation E (`measure.fit_altitude_grid`) and written beside the fixed grid of 40 levels, each with the
rounding error of the level words (`measure.grid_candidates`). Writes ``spec.json`` (with the git state, as
information) and ``measurements.json`` into the signals directory (never over an existing file).

``--grid NAME`` (required when measuring) is the user's choice of the altitude grid: a row of the grid candidates
(`measure.GRID_NAMES`). The fitted grid and every row stay in ``measurements.json`` beside the choices.
``--closed-loop-final-lateral-m`` and ``--closed-loop-final-vertical-m`` (required when measuring) are the closed-loop
reading's lateral and vertical tolerances in the final descent, Y_final and H_final: not measured here, chosen by the
user; at most Y (`closed_loop_lateral_m`) and H (`closed_loop_vertical_m`); recorded beside the other choices.

``--words-frame air`` (default ``ground``) measures and writes an air-referenced spec: the heading and speed words read
the airspeed in each airport's wind field (`labeller.air`, design `docs/wind_air_referenced_words.md` W4), and every
measurement of the passes reads the same frame.

``--spec-from <artefact>`` measures nothing: that artefact's spec is kept unchanged (`artefact.keep_spec` — new rows
under the same vocabulary, e.g. rows moved onto the UTC steps, keep the spec; every model trained under it still opens).

    python learning/run_ts.py instruction_spec --dir outputs/learning/POOLED/instruction_language/<name> \
        --grid <name> --closed-loop-final-lateral-m <m> --closed-loop-final-vertical-m <m> \
        --heading-step-deg 2.5 --speed-step-mps 5 --decoy-share 0.4
    python learning/run_ts.py instruction_spec --dir <new> --spec-from outputs/learning/POOLED/instruction_language/<old>

Design: vocabulary.md §3.4, §3.5, §4.4, §4.9, §8 (D15, D22, D56, D58, D66).
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from labeller import measure
from vocabulary.airport import AirportGeometry
from labeller.decoy_roster import write_decoy_runways
from labeller.artefact import keep_spec, load_candidates, load_signals, write_spec
from labeller.air import AirportWinds, field_identity
from labeller.read import admit
from vocabulary.records import Refused
from vocabulary.spec import WORDS_FRAMES, VocabularySpec
from ts_transformer.repo_layout import git_state, repo_relative
from data_roots import repo_path

CHUNK = 1000


def _admitted(flights: list[Any], spec: VocabularySpec, geometry_data: dict[str, Any]
              ) -> tuple[list[tuple[Any, AirportGeometry]], Counter]:
    """The admitted flights, each with its airport's geometry."""
    geometries = {code: AirportGeometry.from_dict(data) for code, data in geometry_data.items()}
    admitted, refused = [], Counter()
    winds = AirportWinds(spec, field_identity() if spec.words_frame == "air" else None)   # recorded by write_spec
    for flight in flights:
        try:
            admitted.append((admit(flight, geometries[flight.airport], spec, winds.of(flight.airport)),
                             geometries[flight.airport]))
        except Refused as refusal:
            refused[refusal.reason] += 1
    return admitted, refused


def _pass_a(flights: list[Any], spec_data: dict[str, Any], geometry_data: dict[str, Any]) -> tuple[dict[str, np.ndarray], Counter]:
    spec = VocabularySpec.from_dict(spec_data)
    admitted, refused = _admitted(flights, spec, geometry_data)
    pooled: dict[str, list[np.ndarray]] = {}
    for flight, geometry in admitted:
        try:
            measured = measure.measure_flight(flight, spec, geometry.elevation_m)
        except Refused as refusal:            # a level out of the grid: the labeller refuses the flight too
            refused[refusal.reason] += 1
            continue
        for name, values in measured.items():
            pooled.setdefault(name, []).append(values)
    return {name: np.concatenate(values) for name, values in pooled.items()}, refused


def _pass_b(flights: list[Any], spec_data: dict[str, Any], geometry_data: dict[str, Any], course_tolerance_deg: float,
            grids: dict[float, float]) -> tuple[dict[str, np.ndarray], dict[str, list[list[float]]]]:
    spec = VocabularySpec.from_dict(spec_data)
    admitted, _ = _admitted(flights, spec, geometry_data)
    pooled: dict[str, list[np.ndarray]] = {}
    grid_rows: dict[str, list[list[float]]] = {}
    for flight, _ in admitted:
        arrays, rows = measure.measure_final(flight, spec, course_tolerance_deg, grids)
        for name, values in arrays.items():
            pooled.setdefault(name, []).append(values)
        for step, row in rows.items():
            grid_rows.setdefault(step, []).append(row)
    return {name: np.concatenate(values) for name, values in pooled.items()}, grid_rows


def _pool(results: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.concatenate([r[name] for r in results]) for name in results[0]}


def _grid_table(grid_rows: dict[str, list[list[float]]], grids: dict[float, float]) -> dict[str, Any]:
    table = {}
    for step, tolerance in grids.items():
        words = np.array([r[0] for r in grid_rows[f"{step:g}"]])
        table[f"{step:g}"] = {"tolerance_deg": tolerance, "classes": int(round(360 / step)),
                              "heading_words_per_flight": measure.percentiles(words)}
    return table


def choices_of(args: argparse.Namespace) -> measure.Choices:
    """The user's choices of ``--heading-step-deg``, ``--speed-step-mps``, ``--decoy-share`` and ``--words-frame``."""
    return measure.Choices(heading_step_deg=args.heading_step_deg, speed_step_mps=args.speed_step_mps,
                           decoy_share=args.decoy_share, words_frame=args.words_frame)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--dir", type=Path, required=True, help="the directory instruction_signals wrote")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--spec-from", type=Path, default=None,
                        help="an artefact whose spec is kept unchanged instead of measuring one (module docstring)")
    parser.add_argument("--grid", choices=measure.GRID_NAMES, default=None,
                        help="the user's choice of the altitude grid (D58; required when measuring)")
    parser.add_argument("--closed-loop-final-lateral-m", type=float, default=None,
                        help="Y_final, the lateral tolerance of the closed loop in the final descent (the user, "
                             "2026-10-12; required when measuring)")
    parser.add_argument("--closed-loop-final-vertical-m", type=float, default=None,
                        help="H_final, the vertical tolerance of the closed loop in the final descent (D66; required "
                             "when measuring)")
    parser.add_argument("--heading-step-deg", type=float, default=None,
                        help="the heading words' class width, deg (the user's choice; 2.5° since the user 2026-11-21); "
                             "the heading tolerance follows it: half a class + the wander allowance")
    parser.add_argument("--speed-step-mps", type=float, default=None,
                        help="the speed words' class width, m/s (5 in v29; 10 the coarse grid, the user 2026-12-03)")
    parser.add_argument("--decoy-share", type=float, default=None,
                        help="the share of flights first told a decoy runway (§3b; 0: none; the user 2026-12-03: 0.4)")
    parser.add_argument("--words-frame", choices=WORDS_FRAMES, default="ground",
                        help="what the heading and speed words mean when measuring (`VocabularySpec.words_frame`): "
                             "ground (the track and the ground speed) or air (the heading and the indicated airspeed in "
                             "each airport's wind field); a kept spec keeps its own")
    args = parser.parse_args(argv)
    choices = (args.grid, args.closed_loop_final_lateral_m, args.closed_loop_final_vertical_m, args.heading_step_deg,
               args.speed_step_mps, args.decoy_share)
    if args.spec_from is not None and args.words_frame != "ground":
        parser.error("--spec-from keeps that spec's words frame; --words-frame is for measuring")
    if (args.spec_from is None) == (args.grid is None) or len({c is None for c in choices}) != 1:
        parser.error("measuring needs --grid, --closed-loop-final-lateral-m, --closed-loop-final-vertical-m, "
                     "--heading-step-deg, --speed-step-mps and --decoy-share (the user's choices of D58, Y_final, D66, "
                     "the class widths and the decoy share); --spec-from keeps a spec and takes none")
    if args.spec_from is None:      # measuring: the choices refused by the spec's own rules before anything is read
        try:
            user_choices = choices_of(args)
            measure.build_spec(measure.provisional_measured(),
                               closed_loop_final_lateral_m=args.closed_loop_final_lateral_m,
                               closed_loop_final_vertical_m=args.closed_loop_final_vertical_m, choices=user_choices)
        except ValueError as error:
            parser.error(f"the user's choices: {error}")
    directory = repo_path(args.dir)
    for name in ("spec.json", "measurements.json"):
        if (directory / name).exists():
            parser.error(f"{directory / name} exists; an instruction artefact is never overwritten")
    if args.spec_from is not None:
        source = repo_path(args.spec_from)
        spec = keep_spec(source, directory, {"spec_from": repo_relative(source), "git": git_state()})
        if spec.decoy_share:                  # the runways in use are this artefact's flights' (`labeller.decoy`)
            write_decoy_runways(directory, spec)
        print(f"kept spec {spec.sha256[:12]} from {source}")
        return 0
    started = time.perf_counter()
    flights = load_signals(directory, "train")
    print(f"{len(flights)} train flights", flush=True)
    provisional = replace(measure.provisional_spec(), words_frame=args.words_frame)
    geometry_data = {code: geometry.to_dict() for code, geometry in load_candidates(directory).items()}
    suggested = measure.SUGGESTED
    chunks = [flights[i: i + CHUNK] for i in range(0, len(flights), CHUNK)]

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        results = [f.result() for f in [pool.submit(_pass_a, chunk, provisional.to_dict(), geometry_data) for chunk in chunks]]
        first = _pool([arrays for arrays, _ in results])
        refused = sum((counts for _, counts in results), Counter())
        print(f"  pass A done ({sum(refused.values())} flights not admitted: {dict(refused)}), "
              f"{time.perf_counter() - started:.0f}s", flush=True)
        course_tolerance = measure.round_up(float(np.percentile(first["final_course_error_deg"], 99)), 1.0)
        grids = {g: g / 2 + measure.HEADING_WANDER_ALLOWANCE_DEG
                 for g in sorted({*measure.HEADING_GRIDS_DEG, args.heading_step_deg})}
        results_b = [f.result() for f in [pool.submit(_pass_b, chunk, provisional.to_dict(), geometry_data,
                                                      course_tolerance, grids) for chunk in chunks]]
        second = _pool([arrays for arrays, _ in results_b])
        grid_rows: dict[str, list[list[float]]] = {}
        for _, rows in results_b:
            for step, items in rows.items():
                grid_rows.setdefault(step, []).extend(items)
        print(f"  pass B done, {time.perf_counter() - started:.0f}s", flush=True)

    angle, length = first["move_angle_deg"], first["move_length_m"]
    corridor = measure.fit_corridor(second["aligned_offset_m"], second["aligned_distance_m"])
    climb, climb_length, climb_counts = measure.climb_pieces(angle, length, first["move_go_around"],
                                                             provisional.climb_angle_max_deg)
    grids_m = measure.grid_candidates(first["level_height_m"])
    measured = measure.MeasuredValues(
        turn_rate_max_deg_s=measure.round_up(float(np.percentile(first["turn_row_rate_deg_s"], 99.9)), 0.1),
        turn_bank_max_deg=measure.round_up(float(np.percentile(first["turn_row_bank_deg"], 99.9)), 1.0),
        corridor_half_width_m=measure.round_up(corridor["half_width_m"], 5.0),
        corridor_widening_deg=measure.round_up(float(np.degrees(np.arctan(corridor["slope"]))), 0.05),
        corridor_course_tolerance_deg=course_tolerance,
        speed_accel_max_mps2=measure.round_up(float(np.percentile(first["transition_accel_mps2"], 99.9)), 0.1),
        **measure.grid_values(grids_m, args.grid),
    )
    spec = measure.build_spec(measured, closed_loop_final_lateral_m=args.closed_loop_final_lateral_m,
                              closed_loop_final_vertical_m=args.closed_loop_final_vertical_m, choices=user_choices)
    measurements = {
        "train_flights": len(flights), "not_admitted": dict(refused.most_common()),
        "suggested": suggested, "measured": measured.to_dict(),
        "chosen_grid": args.grid, "chosen_closed_loop_final_lateral_m": args.closed_loop_final_lateral_m,
        "chosen_closed_loop_final_vertical_m": args.closed_loop_final_vertical_m,
        "chosen_words_frame": args.words_frame, "chosen_heading_step_deg": args.heading_step_deg,
        "chosen": asdict(user_choices),
        "rules": {
            "heading_tolerance_deg": f"chosen: heading_step/2 + {measure.HEADING_WANDER_ALLOWANCE_DEG:g}° of wander "
                                     "(see sensitivity.heading_wander_p95_by_band)",
            "altitude_grid": f"the row {args.grid!r} of grid_candidates (the user's choice, D58): the grid fitted on the "
                             "level-offs above E (row 0 apart; the level pieces as the labeller reads them under the "
                             "provisional spec's D22 grid) or D22's; a level's band is half the larger gap to its "
                             "neighbours + altitude_fit_tolerance (Words.altitude_tolerances)",
            "level_band_m": "chosen: a level piece's rows lie within it of the piece's own median (vocabulary §4.4; see "
                            "sensitivity.level_wander_p95_by_fit_tolerance)",
            "level_angle_deg": "the user's choice (2026-10-13): a piece flatter than it is a level too (vocabulary §4.4) "
                               "— not measured here",
            "turn_rate_max_deg_s": "p99.9 of the turn rate on turning rows, up to 0.1°/s",
            "turn_bank_max_deg": "p99.9 of the bank on turning rows, up to 1°",
            "corridor_half_width_m": "p99 offset of the aligned final's nearest distance bin (0–3 km), up to 5 m",
            "corridor_widening_deg": "the smallest widening that keeps every bin's p99 inside at the bin's middle, up to 0.05°",
            "corridor_course_tolerance_deg": f"p99 of |track − course| on the last {measure.FINAL_MEASURE_M:.0f} m flown, up to 1°",
            "speed_accel_max_mps2": "p99.9 of |acceleration| on transition rows, up to 0.1",
            "closed_loop_final_lateral_m": "the user's choice of Y_final (2026-10-12) — not measured here",
            "closed_loop_final_vertical_m": "the user's choice of H_final (D66), from the measurement of A24 — not "
                                            "measured here",
            "ability_share": "the user's choice (2026-12-05): the labels use this share of the executor's ability "
                             "— not measured here",
            "descent_angle_max_deg": "chosen: the steepest descent an airliner could fly — not measured here (the "
                                     "move pieces' angles: move_pieces)",
            "climb_angle_max_deg": "chosen — not measured here (the climb angles: climb_angles)",
        },
        "sensitivity": {
            "heading_wander_p95_by_band": {f"{h:g}": float(np.percentile(first[f"heading_wander_deg_band{h:g}"], 95))
                                           for h in measure.FREE_HOLD_HALF_RANGES_DEG},
            "level_wander_p95_by_fit_tolerance": {f"{t:g}": float(np.percentile(first[f"level_wander_m_fit{t:g}"], 95))
                                                  for t in measure.LEVEL_FIT_TOLERANCES_M},
        },
        "pass_a": {name: measure.percentiles(values) for name, values in first.items()
                   if name not in ("move_angle_deg", "move_length_m", "move_go_around", "level_height_m")},
        "move_pieces": {"angle_deg": measure.percentiles(angle), "length_m": measure.percentiles(length),
                        "climb_pieces": climb_counts},
        "climb_angles": measure.climb_distribution(climb, climb_length),
        "grid_candidates": grids_m,
        "corridor_fit": corridor,
        "heading_grids": _grid_table(grid_rows, grids),
        "elapsed_s": time.perf_counter() - started,
    }
    source = {"git": git_state()}
    write_spec(directory, spec, measurements, source)
    if spec.decoy_share:
        write_decoy_runways(directory, spec)
    print(f"spec {spec.sha256[:12]} (grid {args.grid}, Y_final {args.closed_loop_final_lateral_m:g} m, H_final "
          f"{args.closed_loop_final_vertical_m:g} m):")
    for name, value in measured.to_dict().items():
        print(f"  {name:32s} {value}")
    print(f"  climb pieces {climb_counts['climb_pieces']}: {climb_counts['kept']} listed, left out "
          f"{climb_counts['left_out']}")
    for name, row in grids_m.items():
        error = row["rounding_error_m"]
        print(f"  grid {name:>6}: steps {row['altitude_segment_steps_m']} tops {row['altitude_segment_tops_m']} "
              f"({row['levels']} levels), level words ({error['n']}) rounding error p50 / p95 / max "
              + " / ".join(f"{error[k]:.0f}" for k in ("p50", "p95", "max")) + " m")
    for grid, row in measurements["heading_grids"].items():
        print(f"  heading grid {grid}°: tolerance {row['tolerance_deg']}°, heading words/flight "
              f"p50 {row['heading_words_per_flight']['p50']:.0f}, p95 {row['heading_words_per_flight']['p95']:.0f}")
    print(f"wrote spec.json and measurements.json in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
