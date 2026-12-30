"""The trajectory optimizer's read of a fixed multi-aircraft window set's list, written as WINDOW TRACKS
(`windows.tracks`) for the one window judge (`./py -m evaluation.windows.judged --tracks <out>`; the user, 2026-11-16:
every producer writes the one format, one judge judges it; the optimizer's own separation verdict is not used).

The optimizer's read (`optimization/traffic_optimization.py read`: ``config.json`` and ``run/`` in its directory) flew
each window's commanded aircraft. Here its files are turned into tracks; nothing is solved or flown again, and no test
read is claimed (a read of the test days is the optimizer's, spent when it was written; its list is opened as a list of
the test days because the read's artefact is a test artefact).

* THE WINDOWS are the set's list the read names, its checksum checked, the read's own copy of it of the same SHA-256,
  rebuilt as the judge rebuilds them (`windows.selection`, `windows.flights.prepared`). Each window of the read must
  hold the set's window unchanged.
* EACH COMMANDED AIRCRAFT is found in the read under the name the optimizer gives it (`read_names`: a moved aircraft is
  named by its landing time moved, `optimization.traffic.layer_window.identity_of`) and written under its key in the
  window.
* A FLOWN AIRCRAFT (the read's ``status`` solved: a states file) must start at its flyer's start. Its track is its
  open-loop replay (``simulator_states``) with its actuator's load factors (the eval file's ``controls``) on the 2 s rows
  from its start (`campaign.optimizer_tracks.track_rows`), cut at its time limit; its positions are its states' (east, north
  from latitude and longitude, height). The optimizer flies its plant in still air: its speed is an airspeed
  (``crossing_wind`` `NO_WIND`).
* AN AIRCRAFT NOT FLOWN (``status`` failed: no ETA or no slot solve) is written as not flown.
* THE METHOD'S FIELDS of an aircraft: the optimizer's own outcome, its delay (a slot later than its ETA) and whether its
  replay ran beyond its time limit (``beyond_limit``: cut there); of a window: the optimizer's wall time of it
  (``window_wall_s``, its joint loop, on the machine it was read on).

    ./py -m evaluation.windows.optimizer --read outputs/optimization/POOLED/test_windows_it1000_20261115/real \\
        --executor outputs/learning/POOLED/executor/v31_20261101 --out <new directory>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from evaluation.cli import DEFAULT_METAR_ROOT
from evaluation.windows.flights import WindowFlight, prepared
from evaluation.windows.selection import list_selection
from evaluation.windows.tracks import NO_WIND, AircraftTrack, TrackWindow, write_tracks
from executor.frame import ALT, LAT, LON
from flight_scenarios.identity import key_fields
from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from labeller.artefact import opened_from
from traffic_windows.record import checked_list, read_fixed_windows, window_record
from trajectory_data_process.harvest.utc import parse_iso_utc_s
from ts_transformer.campaign.optimizer_tracks import track_rows
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative, this_checkout
from vocabulary.spec import VocabularySpec

#: The method's label in its tracks.
METHOD = "optimizer"
#: The optimizer's status of an aircraft it flew, and of one it did not (no ETA or no slot solve).
SOLVED, FAILED = "solved", "failed"
#: The largest difference (s) between a flown aircraft's start in the read and its flyer's start.
START_TOLERANCE_S = 1e-3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--read", type=Path, required=True, help="the optimizer's read (its config.json and run/)")
    parser.add_argument("--executor", type=Path, required=True,
                        help="the executor spec that flew the artefact's closed-loop sentences (the time limits)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--metar-root", type=Path, default=DEFAULT_METAR_ROOT, help="<ICAO>/*.csv ASOS wind archives")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    absolute = lambda p: p if p.is_absolute() else REPO_ROOT / p                      # noqa: E731
    read, out, executor = absolute(args.read), absolute(args.out), absolute(args.executor)
    if out.exists():
        raise SystemExit(f"{out} exists; tracks are written once, into a new directory")
    git = git_state()
    if git["dirty"]:
        raise SystemExit("the tree has uncommitted changes; tracks of a read are written from a commit")
    config = json.loads((read / "config.json").read_text(encoding="utf-8"))
    run = json.loads((read / "run" / "summary.json").read_text(encoding="utf-8"))
    listed_path = this_checkout(config["windows"])
    test = opened_from(this_checkout(config["instructions"])) is not None       # the read was of the test days
    path, _ = checked_list(listed_path.parent, config["list"], test=test)
    selection_rule = run["optimization_config"]["traffic"]["selection"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if selection_rule["list"] != config["list"] or selection_rule["sha256"] != digest:
        raise SystemExit(f"{read}: read on list {selection_rule['list']} of SHA-256 {selection_rule['sha256']}, not "
                         f"{path} ({digest})")
    metar_root = absolute(args.metar_root)
    selection = list_selection(listed_path.parent, config["list"], absolute(args.procedure_root), test=test)
    listed = read_fixed_windows(path)[1]
    by_place = {w["place"]: w for w in run["windows"]}
    if sorted(by_place) != sorted(selection.places) or any("error" in w for w in run["windows"]):
        raise SystemExit(f"{read}: the read's windows are not the {len(selection.places)} windows of {path}, each flown")
    for place, record in listed:
        mine = by_place[place]["window"]
        if mine != {k: record.to_json()[k] for k in mine}:
            raise SystemExit(f"{read}: window {place} is not the set's window {record.to_json()}")
    for window, (place, record) in zip(selection.windows, listed):
        if window_record(window)["commanded"] != record.to_json()["commanded"]:     # the read's names pair by place
            raise SystemExit(f"window {place}: rebuilt with its commanded aircraft in another order")
    flights, _, spec = prepared(selection, executor, metar_root)
    windows = [window_tracks(read / "run" / "windows", by_place[place], flight, spec)
               for place, flight in zip(selection.places, flights)]
    write_tracks(out, {
        "method": METHOD, "selection": selection.record, "executor": repo_relative(executor),
        "metar_root": repo_relative(metar_root), "crossing_wind": NO_WIND, "git": git,
        "source": {"read": repo_relative(read), "read_config": config,
                   "rule": "each flown aircraft's open-loop replay on the 2 s rows from its start, cut at its two-tier "
                           "time limit; an aircraft without a solution not flown"}}, windows)
    print(f"{out}: {len(windows)} windows; judge them with ./py -m evaluation.windows.judged --tracks {out}",
          flush=True)
    return 0


def read_names(names: Sequence[str], results: Sequence[dict[str, Any]], place: int) -> list[str]:
    """The read's name of each commanded aircraft ``names`` (its key in the window) among the read's ``results`` of
    window ``place`` (module docstring): found by its callsign, runway and icao24 (the key's fields other than the
    landing time), each exactly once."""
    def aircraft(key: str) -> tuple[str, str, str]:
        fields = key_fields(key)
        return fields["id"], fields["runway"], fields["icao24"]

    found: dict[tuple[str, str, str], list[str]] = {}
    for r in results:
        name = r["eval_file"].removesuffix("_eval.json")
        found.setdefault(aircraft(name), []).append(name)
    out = []
    for name in names:
        match = found.get(aircraft(name), [])
        if len(match) != 1:
            raise SystemExit(f"window {place}, {name}: {len(match)} aircraft of its callsign, runway and icao24 in the "
                             "read")
        out.append(match[0])
    return out


def replay_of(states: dict[str, Any], evaluation: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """A flown aircraft's replay ``[T, 8]`` (t from 0, latitude, longitude, height, V, ψ math-ENU, γ, mass: the states
    file's ``simulator_states``) and its load factors ``[T]`` (the eval file's ``controls``), refused unless one a sample."""
    samples = np.array([[s[k] for k in ("t", "lat", "lon", "alt", "V", "psi", "gamma", "m")]
                        for s in states["simulator_states"]], dtype=float)
    load = np.array([c["load_factor"] for c in evaluation["controls"]], dtype=float)
    if len(load) != len(samples):
        raise ValueError(f"{len(samples)} replay samples but {len(load)} controls")
    return samples, load


def window_tracks(files: Path, mine: dict[str, Any], flight: WindowFlight, spec: VocabularySpec) -> TrackWindow:
    """One window of the read as tracks (module docstring); ``files`` the read's window directories, ``mine`` its line
    of the window."""
    place = mine["place"]
    status_of = {r["eval_file"].removesuffix("_eval.json"): r["status"] for r in mine["results"]}
    delays = {s["flight_key"]: s["delay_s"] for s in mine["slots"]}
    names = read_names([anchor.split(":", 1)[1] for anchor in mine["window"]["commanded"]], mine["results"], place)
    if len(names) != len(flight.flyers):
        raise SystemExit(f"window {place}: {len(names)} commanded aircraft in the read, {len(flight.flyers)} here")
    aircraft = []
    for name, flyer in zip(names, flight.flyers):
        directory = files / f"{place:04d}"
        status = status_of[name]
        extra = {"optimizer_outcome": mine["outcomes"].get(name), "delay_s": delays.get(name)}
        if status == SOLVED:
            evaluation = json.loads((directory / f"{name}_eval.json").read_text(encoding="utf-8"))
            start = parse_iso_utc_s(evaluation["source"]["entry_time_utc"])
            if abs(start - flyer.start_s) > START_TOLERANCE_S:
                raise SystemExit(f"window {place}, {name}: starts at {start} in the read, {flyer.start_s} here")
            samples, load = replay_of(json.loads((directory / f"{name}_states.json").read_text(encoding="utf-8")),
                                      evaluation)
            states, load_factor = track_rows(samples, load, spec.step_s, flyer.limit_rows)
            geometry = flight.window.scene.geometry
            east, north = geometry.frame.horizontal_from_latlon(states[:, LAT], states[:, LON])
            aircraft.append(AircraftTrack(flyer.key, True, np.column_stack([east, north, states[:, ALT]]), states,
                                          load_factor,
                                          {**extra, "beyond_limit": bool(samples[-1, 0] > flyer.limit_rows * spec.step_s)}))
        elif status == FAILED:
            aircraft.append(AircraftTrack(flyer.key, False, extra={**extra, "beyond_limit": False}))
        else:
            raise SystemExit(f"window {place}, {name}: status {status!r} in the read")
    return TrackWindow(place, tuple(aircraft), {"window_wall_s": mine["joint"]["windowWallS"]})


if __name__ == "__main__":
    raise SystemExit(main())
