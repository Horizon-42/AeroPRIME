"""A position-only baseline's read on traffic windows (the user, 2026-11-15: MAIFormer on the fixed multi-aircraft test
windows, every window, on the GPU): it rolls the windows and writes their WINDOW TRACKS (`windows.tracks`), which the
window judge judges (`./py -m evaluation.windows.judged --tracks <out>`; the user, 2026-11-16: every producer writes
the one format, one judge judges it).

THE WINDOWS are a fixed set's list (`windows.selection.list_selection`): a list of the val days of the development
artefact the model was trained on, or, only with ``--test``, a list of the test days of a test artefact opened from it;
or a smoke's (`--smoke ARTEFACT` ``--smoke-airport``: no test day, any tree, no claim;
`windows.selection.smoke_selection`). Every window is read.

EACH COMMANDED AIRCRAFT starts at the time it is commanded and is rolled with every other commanded aircraft of its
window in one scene (`windows.rollout`), up to the two-tier model's time limit of the same aircraft
(`windows.flights.prepared`; the executor spec ``--executor`` flew the artefact's closed-loop sentences, refused
otherwise), with no go-around time (a track says no go-around); the roll of an aircraft stops at its outcome
(`rollout.Ends`), which the judge of its whole track must find again (`rollout.outcome`). Its track is its positions
from its start and the states and load factors the position-only judge derives from them (`baseline_judge.track_states`,
with its record's rows before its start); its speed is a ground speed (``crossing_wind`` `METAR`).

A list is read from a clean tree, into a new directory. THE TEST READ (``--test``) is once a model and list: claimed in
the test artefact's ledger before the first window (reader ``baseline_windows_<list>``, `labeller.test_reads`), spent
once the tracks are written.

    ./py -m evaluation.windows --checkpoint outputs/learning/POOLED/baselines/maiformer_rel_v24_20261106/checkpoint.pt \\
        --windows <a fixed set of the val days> --list real \\
        --executor outputs/learning/POOLED/executor/v31_20261101 --out <new directory>
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from evaluation.cli import DEFAULT_METAR_ROOT
from evaluation.windows.flights import Landing, WindowFlight, observation_rows, prepared
from evaluation.windows.rollout import Ends, outcome, roll_windows
from evaluation.windows.selection import list_selection, smoke_selection
from evaluation.windows.tracks import METAR, AircraftTrack, TrackWindow, write_tracks
from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from labeller.artefact import opened_from
from labeller.test_reads import claim_test_read, spend_test_read
from traffic_windows.record import FIXED_LISTS
from ts_transformer.baselines.config import BaselineConfig
from ts_transformer.baselines.tracks import same_data
from ts_transformer.baselines.training import load_checkpoint, resolve_device
from ts_transformer.campaign.baseline_judge import track_states
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative
from vocabulary.spec import VocabularySpec

#: The method's label in its tracks (`windows.tracks`), with the model's name after it.
METHOD = "baseline"


def reader(list_name: str) -> str:
    """The ledger's reader of the list ``list_name`` (module docstring)."""
    return f"baseline_windows_{list_name}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True,
                        help="the executor spec that flew the artefact's closed-loop sentences (the time limits)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--windows", type=Path, help="a fixed set directory")
    parser.add_argument("--list", choices=FIXED_LISTS, help="the set's list")
    parser.add_argument("--test", action="store_true",
                        help="read a list of the test days (once a model and list); without it a test list is refused")
    parser.add_argument("--smoke", type=Path, metavar="ARTEFACT",
                        help="SMOKE: the development artefact whose train split gives a few windows; no test day")
    parser.add_argument("--smoke-airport", help="the smoke's one airport")
    parser.add_argument("--interval-s", type=float, default=4.0, help="Δ of the smoke's windows")
    parser.add_argument("--metar-root", type=Path, default=DEFAULT_METAR_ROOT, help="<ICAO>/*.csv ASOS wind archives")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-scenes", type=int, default=512, help="scenes a forward pass of the model")
    args = parser.parse_args(argv)
    if (args.smoke is None) == (args.windows is None or args.list is None):
        parser.error("either --windows and --list or --smoke ARTEFACT with --smoke-airport")
    if args.smoke is not None and (args.smoke_airport is None or args.windows is not None or args.test):
        parser.error("a smoke reads one airport of its artefact's train split (--smoke-airport), no fixed set")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    absolute = lambda p: p if p.is_absolute() else REPO_ROOT / p                      # noqa: E731
    out, checkpoint, executor = absolute(args.out), absolute(args.checkpoint), absolute(args.executor)
    if out.exists():
        raise SystemExit(f"{out} exists; a read is written once, into a new directory")
    git = git_state()
    if git["dirty"] and args.smoke is None:
        raise SystemExit("the tree has uncommitted changes; a list is read from a commit")
    device = resolve_device(args.device)
    config, model, payload = load_checkpoint(checkpoint, device)
    procedure_root, metar_root = absolute(args.procedure_root), absolute(args.metar_root)
    if args.smoke is None:
        selection = list_selection(absolute(args.windows), args.list, procedure_root, test=args.test)
        trained_on = opened_from(selection.instructions) if args.test else selection.instructions
        if trained_on is None or not same_data(trained_on, payload["data_identity"]):
            raise SystemExit(f"{selection.instructions} is not the artefact {checkpoint} was trained on"
                             + (", nor a test artefact of it" if args.test else ""))
    else:
        selection = smoke_selection(absolute(args.smoke), args.smoke_airport, float(args.interval_s), procedure_root)
        if opened_from(selection.instructions) is not None or not same_data(selection.instructions,
                                                                             payload["data_identity"]):
            raise SystemExit(f"{selection.instructions} is not the development artefact {checkpoint} was trained on")
    # every refusal that reads no result comes before the claim and the directory (a refused read leaves neither)
    flights, landings, spec = prepared(selection, executor, metar_root)
    if abs(spec.step_s - config.step_s) > 1e-9 or \
            config.history_rows != observation_rows(selection.interval_s, spec.step_s):
        raise SystemExit(f"{config.model}: {config.history_rows} history rows of {config.step_s} s are not the two-tier "
                         f"start's observation on the {spec.step_s} s rows")
    claim = None
    if args.test:
        claim = claim_test_read(selection.instructions, checkpoint, reader(args.list), out,
                                {"windows": selection.record["windows"], "list": args.list,
                                 "executor": repo_relative(executor), "metar_root": repo_relative(metar_root)})
    windows = rolled_windows(model, config, flights, landings, selection.places, spec, selection.interval_s,
                             device=device, batch_scenes=args.batch_scenes)
    write_tracks(out, {
        "method": f"{METHOD}:{config.model}", "selection": selection.record, "executor": repo_relative(executor),
        "metar_root": repo_relative(metar_root), "crossing_wind": METAR, "git": git,
        "source": {"checkpoint": repo_relative(checkpoint), "model": config.model, "baseline": config.to_dict(),
                   "device": str(device), "smoke": args.smoke is not None,
                   "rule": "each commanded aircraft from the time it is commanded, rolled 8 rows a step with its "
                           "window's other aircraft in one scene, to its two-tier time limit (no go-around time) or "
                           "its outcome; the states and load factors the position-only judge derives from its "
                           "positions"}}, windows)
    if claim is not None:
        spend_test_read(claim)
    print(f"{out}: {len(windows)} windows, {sum(len(w.aircraft) for w in windows)} commanded aircraft rolled; judge "
          f"them with ./py -m evaluation.windows.judged --tracks {out}", flush=True)
    return 0


def rolled_windows(model, config: BaselineConfig, flights: Sequence[WindowFlight],
                   landings: Sequence[Sequence[Landing]], places: Sequence[int], spec: VocabularySpec, interval: float,
                   *, device, batch_scenes: int) -> list[TrackWindow]:
    """Each window rolled (module docstring), its commanded aircraft's tracks in the window's order."""
    print(f"{config.model}: rolling {len(flights)} windows, {sum(len(f.flyers) for f in flights)} commanded aircraft "
          f"on {device}", flush=True)
    ends = Ends(landings, spec)
    rolled = roll_windows(model, config, flights, ends, interval_s=interval, device=device, batch_scenes=batch_scenes)
    out = []
    for place, flight, landing, window_tracks, decided in zip(places, flights, landings, rolled, ends.rows):
        aircraft = []
        for flyer, track, item, row in zip(flight.flyers, window_tracks, landing, decided):
            outcome(track, item, row, spec)                 # the whole track's judge finds the row the roll stopped at
            states, load = track_states(item.before, track, item.geometry, item.mass_kg, spec.step_s)
            aircraft.append(AircraftTrack(flyer.key, True, np.asarray(track, dtype=np.float64), states, load))
        out.append(TrackWindow(place, tuple(aircraft)))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
