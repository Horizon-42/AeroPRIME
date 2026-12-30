"""A free-generation readout's sentences judged again with the flown speed read as a ground speed (the user, 2026-11-06).

The executor flies without wind, so its one speed is, in the world, a ground speed; the evaluation's speed gate is an
airspeed window. Here every stored sentence is flown again from the same start with its own words, refused unless it
gives its stored states (within the executor conformance's bound) and its stored outcome, timeout and go-arounds; then
the judge reads it once more with a `judge.CrossingWind`: the evaluation judges each approach crossing's speed plus the
METAR headwind at the crossing's UTC (`judge.metrics.evaluate_record`'s ``ground_speed_wind``). Only the speed gate
of an approach crossing can change: a flight ends at its crossing whatever the verdict, so the flight itself does not.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from judge.wind import WindTable
from traffic_scene.grid import parse_utc
from landing_judge import TIMEOUT, CrossingWind, outcome_of
from ts_transformer.autopilot.start import start_moved
from traffic_windows.motion import NO_MOVE
from ts_transformer.campaign.free_generation import Stored
from ts_transformer.campaign.prior_training_sets import STATE_BOUND_M, apart, step_words
from labeller.artefact import ClosedLoopSentence
from vocabulary.signals import FlightSignals
from vocabulary.words import Words
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from traffic_scene.grid import interval_rows


def row0_utc_s(signals: FlightSignals, sentence: ClosedLoopSentence, every: int) -> float:
    """The UTC of the executor's state row 0 (the first predicted step), seconds since the epoch: the flight's entry plus
    the time of its 2 s row ``first_row + start · every``."""
    row = sentence.rows.first_row + sentence.rows.start * every
    entry: datetime = parse_utc(signals.entry_time_utc)
    return entry.timestamp() + float(signals.time_s[row])


def regrade(instructions: Path, executor: Path, split: str, interval_s: float,
            sentences: Mapping[int, ClosedLoopSentence], stored: Sequence[Stored], signals: Sequence[FlightSignals],
            tables: Mapping[str, WindTable], words: Words, *, device: torch.device) -> list[dict[str, Any]]:
    """One sample's sentences (``stored``, each of its own flight) flown again and judged with the wind (module
    docstring); a row per sentence, in the order of ``stored``: the stored outcome, the outcome with the wind and, for
    an approach crossing, the evaluation's speed reading both ways. ``signals``: the split's flights by their place;
    ``tables``: the METAR table of each airport flown."""
    loop, order, _ = start_moved(instructions, split, interval_s, {s.index: sentences[s.index] for s in stored},
                                 executor, {s.index: NO_MOVE for s in stored}, most_go_arounds=MOST_GO_AROUNDS,
                                 device=device)
    by_index = {s.index: s for s in stored}
    every = interval_rows(interval_s, words.spec.step_s)
    flown = step_words(loop, [by_index[i].words for i in order], [by_index[i].positions for i in order])
    ended = np.ceil((loop.executor.done_cycle.cpu().numpy() + 1) / loop.row_cycles).astype(int)
    out = {}
    for b, index in enumerate(order):
        item, sentence = by_index[index], sentences[index]
        first = sentence.rows.start * every
        states = np.concatenate((sentence.rows.states[:first], np.array(flown[b][: ended[b] + 1])))
        distance = apart(states, item.states)
        if not distance <= STATE_BOUND_M:                  # a NaN state is refused too
            raise ValueError(f"{item.row['dataset_id']} sample {item.sample}: flown again {distance:.3g} from its "
                             f"readout's states")
        plain = loop.outcome(b)
        timed_out = plain.outcome == TIMEOUT
        if (plain.outcome, timed_out, int(loop.go_arounds[b])) != (
                item.row["outcome"], item.row["timed_out"], item.row["go_arounds"]):
            raise ValueError(f"{item.row['dataset_id']} sample {item.sample}: flown again to {plain.outcome}, the "
                             f"readout's {item.row['outcome']}")
        airport = item.row["airport"]
        wind = CrossingWind(tables[airport], row0_utc_s(signals[index], sentence, every))
        windy = outcome_of(loop.executor.take([b]).flown(), 0, loop.geometries[b], words.spec, loop.typecodes[b], wind)
        if windy.end_row != plain.end_row or (windy.outcome != plain.outcome
                                              and {windy.outcome, plain.outcome} != {"landed", "landing_failed"}):
            raise ValueError(f"{item.row['dataset_id']} sample {item.sample}: the wind moved its end "
                             f"({plain.outcome} at {plain.end_row} → {windy.outcome} at {windy.end_row})")
        row: dict[str, Any] = {"index": index, "sample": item.sample, "dataset_id": item.row["dataset_id"],
                               "airport": airport, "stratum": item.row["stratum"], "typecode": loop.typecodes[b],
                               "outcome": plain.outcome, "outcome_wind": windy.outcome}
        if windy.crossing is not None and "evaluation" in windy.crossing:
            graded, before = windy.crossing["evaluation"], plain.crossing["evaluation"]
            row.update({"speed_mps": graded["speed_mps"], "speed_bounds_mps": graded["speed_bounds_mps"],
                        "violations": before["violations"], "violations_wind": graded["violations"],
                        "speed_criterion": graded["speed_criterion"],
                        "airspeed_estimate_mps": graded["airspeed_estimate_mps"], "wind": graded["wind"]})
        out[index] = row
    return [out[s.index] for s in stored]


def tally(rows: Sequence[dict[str, Any]], sides: Mapping[int, str]) -> dict[str, Any]:
    """For each side of the prior's selection (``sides``: each flight's), airport (and "all") and stratum (and "all"):
    the sentences, the landed ones as stored and with the wind, the flights the wind turned each way, and how the wind
    was read on the approach crossings (a report used, or none within the evaluation's age limit)."""
    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        for airport in (row["airport"], "all"):
            for stratum in (row["stratum"], "all"):
                cells.setdefault((sides[row["index"]], airport, stratum), []).append(row)
    out: dict[str, Any] = {}
    for (side, airport, stratum), members in sorted(cells.items()):
        crossings = [r for r in members if "wind" in r]
        landed = sum(r["outcome"] == "landed" for r in members)
        landed_wind = sum(r["outcome_wind"] == "landed" for r in members)
        out.setdefault(side, {}).setdefault(airport, {})[stratum] = {
            "sentences": len(members), "landed": landed, "landed_wind": landed_wind,
            "landed_share": landed / len(members), "landed_share_wind": landed_wind / len(members),
            "landed_to_failed": sum(r["outcome"] == "landed" and r["outcome_wind"] == "landing_failed" for r in members),
            "failed_to_landed": sum(r["outcome"] == "landing_failed" and r["outcome_wind"] == "landed" for r in members),
            "approach_crossings": len(crossings),
            "wind_estimated": sum(r["wind"]["status"] == "estimated" for r in crossings),
            "wind_unavailable": sum(r["wind"]["status"] == "unavailable" for r in crossings),
            "headwind_ms": _spread([r["wind"]["headwind_ms"] for r in crossings if r["wind"]["status"] == "estimated"]),
        }
    return out


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    return {"min": float(a.min()), "p5": float(np.percentile(a, 5)), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}
