"""The two-tier model's window tracks: a chosen round of a stage D campaign read on a list of any fixed window set (the
val days, the test days with ``--test``, a held-out airport's) and every commanded aircraft written as a window track
(`windows.tracks`; the user, 2026-11-18: the multi-aircraft tracks of the two-tier model in the format every method
writes, by a formal program that reads any multi-aircraft data set, calling the two-tier model's own reading and
judging).

THE READ is `ts_transformer.campaign.multi_list_read`'s, whole: the windows, how each is flown (stage D's readout, draw 0) and
judged (the landing judge while it flies, the separation judge again on the states flown), the procedure rules, a module
switched off, the test read (reader ``two_tier_windows_<list>…``, `multi_list_read.reader`; once a model, list, rules, speed
mask and switch, spent once everything is written) and the smoke. `campaign_test` runs the same read and writes its readout only.

EACH COMMANDED AIRCRAFT the model flies is its states on the 2 s data rows from its start (row 0 the start: the anchor's
and a taken-over aircraft's first predicted step t0, its own for one that joins later; `WindowResult.states` from its
Δ row ``start + given``): ``positions`` east, north, height MSL in the airport frame (in a moved window, as it was
flown), ``states`` and ``load_factor`` as the position-only judge derives them from those positions with its rows
before the start (`baseline_judge.track_states`; its mass its flight scenario's). Its ``extra`` holds the two-tier
model's own verdict and what it said: ``outcome``, ``reward``, ``go_arounds``, ``given`` (its labelled words before
t0), the loss of separation it answers for (``loss_kind``, ``other``, ``loss_step``: none but for a lost one), its
``words`` (`vocabulary` columns, a Δ row each, from its start) and the runway and go-around in force before each Δ row
from its start (``runway_rows``, −1 before any runway; ``go_around_rows``; `multi.census.words_in_force`), ``every``
2 s rows a Δ row. An aircraft it does not fly is written not flown, its outcome ``not_flown: <reason>``. A window's
``extra`` is its line (`multi_readout.window_line`) but the aircraft and their outcomes.

The order in a window: the aircraft the model flies, in the window's order, then those it does not fly (as the read's
lines hold them). The window judge (`windows.judged`) does not judge these tracks: the model judged them as it flew
(`tracks.JUDGED_BY_THE_METHOD`).

Writes into ``--out`` (new): the window tracks (``config.json``: method ``two_tier``, ``source`` the read's record,
no selection and no METAR archive, the speed as flown; ``aircraft.jsonl``, ``tracks.npz``) and, as `campaign_test`
writes them, ``windows.jsonl`` and ``readout.json``.

    ./py -m evaluation.windows.two_tier --campaign outputs/learning/POOLED/multi/<campaign id> --round <r> \\
        --windows outputs/learning/POOLED/multi/test_windows_v24_20261115 --list real --test --out <a new directory> \\
        --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile>
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

import numpy as np

from evaluation.windows.tracks import NO_WIND, TWO_TIER, AircraftTrack, TrackWindow, write_tracks
from io_utils import write_json_atomic
from labeller.test_reads import spend_test_read
from traffic_scene.grid import OBSERVATION_S, interval_rows
from ts_transformer.campaign.baseline_judge import track_states
from ts_transformer.campaign.multi_list_read import (
    NOT_FLOWN, READ_SCHEMA, ListRead, add_read_arguments, checked_read_arguments, read_list, test_shares,
)
from ts_transformer.multi.census import words_in_force

#: This program's reader in a test artefact's ledger (`multi_list_read.reader`).
READER = "two_tier_windows"
#: The fields of a window's line that its aircraft carry (module docstring).
AIRCRAFT_FIELDS = ("aircraft", "outcomes", "rewards", "go_arounds")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    add_read_arguments(parser)
    return checked_read_arguments(parser, parser.parse_args(argv))


def flight_masses(start: Any, indices: Sequence[int]) -> dict[int, float]:
    """The mass of each flight at ``indices`` (places in the split's signals) as the executor flies it: its flight
    scenario's (`Start.series_of`)."""
    return {i: float(s.scenario.initial.m) for i, s in zip(indices, start.series_of(indices), strict=True)}


def track_windows(read: ListRead) -> list[TrackWindow]:
    """Every window of ``read`` as its window tracks (module docstring), in the list's order."""
    context, split = read.context, read.context.splits[read.split_name]
    step_s = context.words.spec.step_s
    every = interval_rows(context.interval_s, step_s)
    start = int(round(OBSERVATION_S / context.interval_s))
    indices = sorted({i for window in read.windows for i in window.signal_indices})
    masses = flight_masses(split["start"], indices)
    out = []
    for window, ends, refused, line in zip(read.windows, read.ends, read.refused, read.lines, strict=True):
        geometry = window.scene.geometry
        aircraft = []
        for record, i, end in zip(window.commanded_all, window.signal_indices, ends, strict=True):
            first = start + int(end.given)                             # its start, in Δ rows
            states = np.asarray(end.states, dtype=np.float64)
            positions = states[first * every:, :3]
            executor_states, load_factor = track_states(states[:first * every, :3], positions, geometry, masses[i],
                                                        step_s)
            in_force = words_in_force(states, end.words, start, context.words, geometry, every)[first:]
            aircraft.append(AircraftTrack(record.key, True, positions, executor_states, load_factor, {
                "outcome": end.outcome, "reward": end.reward, "go_arounds": end.go_arounds, "given": int(end.given),
                "loss_kind": None if end.loss is None else end.loss.kind, "other": end.other,
                "loss_step": end.loss_step, "words": np.asarray(end.words)[int(end.given):].tolist(),
                "runway_rows": [int(r) for r, _ in in_force], "go_around_rows": [bool(g) for _, g in in_force],
                "every": every}))
        aircraft += [AircraftTrack(key, False, extra={"outcome": f"{NOT_FLOWN}: {why}"}) for key, why in refused]
        out.append(TrackWindow(line["place"], tuple(aircraft),
                               {k: v for k, v in line.items() if k not in AIRCRAFT_FIELDS and k != "place"}))
    return out


def main(argv: list[str] | None = None) -> int:
    read = read_list(parse_args(argv), READER)
    windows = track_windows(read)
    source = {"schema": READ_SCHEMA, **read.config}
    write_tracks(read.out, {"method": TWO_TIER, "source": source, "selection": None, "executor": read.config["executor"],
                            "metar_root": None, "crossing_wind": NO_WIND, "git": read.config["git"]}, windows)
    with open(read.out / "windows.jsonl", "w", encoding="utf-8") as handle:
        for line in read.lines:
            handle.write(json.dumps(line) + "\n")
    summary = {"schema": READ_SCHEMA, "readout": read.readout, "test": test_shares(read.lines)}
    write_json_atomic(read.out / "readout.json", summary)
    if read.claim is not None:
        spend_test_read(read.claim)
    cell = summary["test"]["all"]["all"]["all"]
    print(json.dumps({"out": str(read.out), "windows": cell["windows"], "aircraft": cell["aircraft"],
                      "flown": cell["flown"], "landed_share": cell["landed_share"],
                      "lost_separation_share": cell["lost_separation_share"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
