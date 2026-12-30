"""A position-only baseline's or the optimizer's judged track recorded as the two-tier model's flights are (the user,
2026-11-06: "baseline 的 evaluation 不要自己再写一套"), and the readouts' tally.

The track is judged by the one judge below the methods (`track_judge`: its states from the positions,
its landing outcome, its first loss of separation). The record set (`executor_records.write_batch`, the format stage A's
replay writes) holds the track from the start to the row its outcome is read at, its errors against the observed track
on the common physical-time grid (`geometry.metrics.common_physical_time_flight_metrics`). The judging moved out of this
module with architecture review 2.6 (2026-11-20).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from aerodynamic_model.common import GeodeticState
from aerodynamic_model.rollout import RolloutSample
from judge.record_writer import evaluation_record, observed_track_states, reference_evaluation_record
from landing_judge import CROSSINGS, TIMEOUT
from ts_transformer.campaign.executor_records import (
    REFERENCES_DIR, REFERENCE_EVAL_SUFFIX, ExecutorRecord, observed_series_metrics,
)
from flight_series.channels import channels_from_states, states_from_channels
from flight_series.series import FlightSeries
from ts_transformer.published_records import HORIZON_ROLLOUT, PREDICTION_POSITION
from track_judge import Judged
from flight_scenarios import flight_key

#: The schema of `baseline_evaluate`'s readout. v2 (2026-11-06): each flight's first loss of separation from the
#: recorded traffic; v1 had none.
READOUT_SCHEMA = "ts-baseline-rollout-v2"
#: The format of `optimizer_evaluate`: this format, the optimizer's replays in place of a baseline's tracks.
OPTIMIZER_READOUT_SCHEMA = "ts-optimizer-rollout-v1"
#: The record's ``source.predictionOutput`` and ``horizonMode`` of a rolled baseline.
PREDICTION_OUTPUT = PREDICTION_POSITION
HORIZON_MODE = HORIZON_ROLLOUT


@dataclass(frozen=True)
class DerivedLoadFactor:
    """A rolled track's one control: the load factor of a coordinated level turn at its turn rate."""

    load_factor: float


@dataclass(frozen=True)
class RolledTrack:
    """A rolled track's predicted rows as a record's flown path (`executor_records.FlownTrack`): ``values`` ``[n, 6]``
    the rows after the start in the series' chart channels, ``dt_s`` apart, from the series row ``anchor``."""

    anchor: int
    dt_s: float
    values: np.ndarray

    @property
    def durations_s(self) -> np.ndarray:
        return np.full(len(self.values), self.dt_s)

    @property
    def offsets_s(self) -> np.ndarray:
        return np.cumsum(self.durations_s)

    @property
    def final_time_s(self) -> float:
        return float(len(self.values) * self.dt_s)


def build_record(series: FlightSeries, judged: Judged, *, anchor: int, index: int, predictor: str, split: str,
                 row_s: float, prediction_output: str = PREDICTION_OUTPUT, horizon_mode: str = HORIZON_MODE
                 ) -> tuple[ExecutorRecord, dict[str, Any]]:
    """The record set of one judged flight (the format of `executor_records.build_record`) and its errors against the
    observed track (`executor_records.observed_series_metrics`). ``anchor``: the series row of the start. The states
    end at the row the outcome is read at (before it for a dynamics failure: no state of the failure is recorded).
    ``t = 0`` is the start; ``initial_state`` is the track's row 0 (the observed position there, its velocity by the
    central difference). ``prediction_output`` and ``horizon_mode``: the record's (a baseline's by default)."""
    end = judged.end_row - 1 if judged.outcome == "dynamics_failure" else judged.end_row
    if end < 1:
        raise ValueError(f"{series.scenario.source['flight_key']}: no predicted row before its {judged.outcome}")
    scenario = series.scenario
    rows = [GeodeticState(*map(float, row)) for row in judged.states[: end + 1]]
    offsets = np.arange(1, end + 1) * row_s
    samples = [RolloutSample(float(k * row_s), state, DerivedLoadFactor(float(judged.load_factor[k])), k)
               for k, state in enumerate(rows)]
    anchor_time = float(series.times[anchor])
    source = dict(scenario.source)
    source.update({
        "subject": "predicted", "predictor": predictor, "predictionOutput": prediction_output,
        "horizonMode": horizon_mode, "forecastPasses": 1, "predictedFinalTimeS": float(offsets[-1]),
        "durationHeadFinalTimeS": float(offsets[-1]), "truncatedAtThreshold": judged.outcome in CROSSINGS,
        "horizonCapped": judged.outcome == TIMEOUT, "projectedOntoFinal": None, "commandHook": None,
        "anchorIndex": anchor, "anchorTimeS": anchor_time, "predictionSplit": split, "stateSampleCount": end,
    })
    eval_record = evaluation_record(rows[0], scenario.target, samples, source, subject="predicted")
    observed = states_from_channels(series.times - anchor_time, series.values, series.frame, mass_kg=scenario.initial.m)
    stem = flight_key(scenario.source, index)
    eval_record["reference_file"] = f"{REFERENCES_DIR}/{stem}{REFERENCE_EVAL_SUFFIX}"
    reference = reference_evaluation_record(observed[anchor][1], scenario.target, observed[anchor:],
                                            dict(scenario.source), subject="observed")
    payload = {"source": source, "final_time_s": eval_record["final_time_s"],
               "predicted_states": list(eval_record["states"]), "observed_states": observed_track_states(observed),
               "control_segments": []}
    _, values = channels_from_states(list(zip(offsets.tolist(), rows[1:])), series.frame)
    metrics = observed_series_metrics(series, RolledTrack(anchor, row_s, values))
    return ExecutorRecord(stem=stem, eval_record=eval_record, states_payload=payload, reference_record=reference), metrics


def tally(rows: Sequence[dict[str, Any]], sides: Mapping[int, str]) -> dict[str, Any]:
    """For each side of the prior's selection (``sides``: each flight's), airport (and "all") and stratum (and "all"):
    the flights, each outcome, the landed share, the flights with a loss of separation (``separation`` not None) and
    their share, and the median and mean of ADE and FDE over the flights recorded."""
    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        for airport in (row["airport"], "all"):
            for stratum in (row["stratum"], "all"):
                cells.setdefault((sides[row["index"]], airport, stratum), []).append(row)
    out: dict[str, Any] = {}
    for (side, airport, stratum), members in sorted(cells.items()):
        outcomes: dict[str, int] = {}
        for row in members:
            outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
        recorded = [row for row in members if row["ade_m"] is not None]
        errors = {key: ({"median": float(np.median([r[key] for r in recorded])),
                         "mean": float(np.mean([r[key] for r in recorded]))} if recorded else None)
                  for key in ("ade_m", "fde_m")}
        lost = sum(row["separation"] is not None for row in members)
        out.setdefault(side, {}).setdefault(airport, {})[stratum] = {
            "flights": len(members), "outcomes": outcomes, "landed_share": outcomes.get("landed", 0) / len(members),
            "separation_lost": lost, "separation_lost_share": lost / len(members), "recorded": len(recorded), **errors}
    return out
