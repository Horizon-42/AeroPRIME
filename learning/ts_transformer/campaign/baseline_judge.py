"""A position-only baseline's rolled track judged and recorded as the two-tier model's flights are (the user,
2026-11-06: "baseline 的 evaluation 不要自己再写一套").

A rolled track (`baselines/rollout.py`) is positions only. Here it becomes executor states on the same 2 s rows:

- the chart channels (`data.channels.CHANNELS`): east, north and height above the frame's origin, and their central
  differences (one-sided at the last row), the observed rows before the start included, so row 0 (the start, observed)
  reads its observed row before and its first predicted row after;
- the states from them by the one inverse, `data.channels.states_from_channels`: latitude, longitude, height MSL, and
  the PHYSICAL velocity (the airport frame is an equirectangular chart: a chart derivative is not a speed; its transport
  factors are undone there, about 0.3 % on a north–south final), V total, ψ math-ENU, γ. A track is flown without
  wind, so V is a ground speed (the user, 2026-11-06);
- load factor: a coordinated level turn at the track's turn rate, n = √(1 + (V cos γ · ψ̇ / g)²), ψ̇ the central
  difference of ψ unwrapped (the one control the evaluation reads: its speed gate's √n);
- mass: the flight scenario's (`FlightScenario.initial.m`), held.

The judge (`judge.landing.outcome_of_track`) reads it with the executor's events and tests: R the flight's landed
runway on every row (a baseline says no runway; R is used for the judging only), G false, an approach crossing judged
by the evaluation package, its speed read as a ground speed plus the METAR headwind at the crossing's UTC
(`judge.CrossingWind`, the user, 2026-11-06). The record set (`executor_records.write_batch`, the format stage A's
replay writes) holds the track from the start to the row its outcome is read at, its errors against the observed track
on the common physical-time grid (`geometry.metrics.common_physical_time_flight_metrics`).

**Separation** (the user, 2026-11-06) is judged as stage C judges a commanded aircraft (`separation_loss`): at each Δ
step after the start, before the row the outcome is read at, the rolled aircraft and the recorded traffic of its airport
and split (`traffic_windows.scene.Scene`: every other flight's observed rows, its R and G from its labelled sentence) go to the one
judge (`traffic_windows.judge.traffic`, `commanded_loss`: JO 7110.65BB's IFR rules, C36). The rolled aircraft has R the landed
runway (in force from the step after the start, as a runway word said at the first predicted step), G false, and it is
never the leader over its threshold. The event is the first loss for which it answers. The recorded traffic does not
react to the rolled aircraft, as in stage C.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from aerodynamic_model.common import GRAVITY_MPS2, GeodeticState
from aerodynamic_model.rollout import RolloutSample
from evaluation.record_writer import evaluation_record, observed_track_states, reference_evaluation_record
from executor.frame import ALT, GAMMA, LAT, LON, MASS, PSI, SPEED
from judge.landing import CROSSINGS, TIMEOUT, CrossingWind, outcome_of_track
from ts_transformer.campaign.executor_records import (
    REFERENCES_DIR, REFERENCE_EVAL_SUFFIX, ExecutorRecord, observed_series_metrics,
)
from ts_transformer.data.channels import channels_from_states, states_from_channels
from ts_transformer.data.series import FlightSeries
from ts_transformer.published_records import HORIZON_ROLLOUT, PREDICTION_POSITION
from vocabulary.airport import AirportGeometry
from vocabulary.spec import VocabularySpec
from traffic_windows.recorded import Aircraft, AircraftAt
from traffic_windows.scene import Scene
from traffic_windows.judge import commanded_loss, joined, traffic
from vocabulary.masks.procedure import Final
from traffic_scene.runway_schedule import Separation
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


def track_states(before: np.ndarray, flown: np.ndarray, geometry: AirportGeometry, mass_kg: float,
                 row_s: float) -> tuple[np.ndarray, np.ndarray]:
    """``[T, 7]`` executor states and ``[T]`` load factors of the rows ``flown`` ``[T, 3]`` (row 0 the start), with the
    observed rows ``before`` ``[K, 3]`` ahead of it (module docstring). Positions are east, north and height MSL."""
    full = np.concatenate((np.asarray(before, dtype=np.float64), np.asarray(flown, dtype=np.float64)))
    if len(flown) < 2 or not np.isfinite(full).all():
        raise ValueError("a rolled track needs its start and a predicted row, every position finite")
    channels = np.column_stack((full[:, 0], full[:, 1], full[:, 2] - geometry.frame.alt0,
                                np.gradient(full, row_s, axis=0)))
    every = np.empty((len(full), 7))
    for row, (_, state) in enumerate(states_from_channels(np.arange(len(full)) * row_s, channels, geometry.frame,
                                                          mass_kg=mass_kg)):
        every[row, [LAT, LON, ALT, SPEED, PSI, GAMMA, MASS]] = (state.latitude, state.longitude, state.altitude,
                                                                 state.V, state.psi, state.gamma, state.m)
    turn_rate = np.gradient(np.unwrap(every[:, PSI]), row_s)
    horizontal = every[:, SPEED] * np.cos(every[:, GAMMA])
    k = len(before)
    return every[k:], np.sqrt(1.0 + (horizontal[k:] * turn_rate[k:] / GRAVITY_MPS2) ** 2)


@dataclass(frozen=True)
class Judged:
    """One rolled flight judged: its outcome, the state row it is read at, its crossing (with the evaluation's verdict
    on an approach crossing), and its states and load factors to that row."""

    outcome: str
    end_row: int
    crossing: dict[str, Any] | None
    states: np.ndarray
    load_factor: np.ndarray


def judge_track(before: np.ndarray, flown: np.ndarray, geometry: AirportGeometry, runway_index: int, mass_kg: float,
                typecode: str, spec: VocabularySpec, wind: CrossingWind) -> Judged:
    """`track_states` of a rolled track judged by `judge.outcome_of_track` (module docstring)."""
    states, load_factor = track_states(before, flown, geometry, mass_kg, spec.step_s)
    outcome, end_row, crossing = outcome_of_track(states, load_factor, spec.step_s, runway_index, geometry, spec,
                                                  typecode, wind)
    return Judged(outcome, end_row, crossing, states[: end_row + 1], load_factor[: end_row + 1])


def separation_loss(track: np.ndarray, end_row: int, key: str, runway_index: int, start_utc_s: float, scene: Scene,
                    separation: Separation, finals: Sequence[Final], every: int, row_s: float) -> dict[str, Any] | None:
    """The first loss of separation that the rolled aircraft ``key`` answers for (module docstring), None without one.

    ``track`` is ``[T, 3]`` (row 0 the start, east, north, height MSL), judged at the rows ``every``, ``2 · every``, …
    before ``end_row`` (stage C judges no aircraft at the step it ends in); ``start_utc_s`` is the UTC of row 0;
    ``scene`` holds the flight ``key`` itself (its CWT category is read there, and it is not one of the others)."""
    category = scene.flight(key).category
    for row in range(every, end_row, every):
        time_s = start_utc_s + row * row_s
        own = AircraftAt.of([Aircraft(key=key, at=tuple(track[row]), before=tuple(track[row - 1]), known=True,
                                      runway_index=runway_index, category=category, last_step=False, go_around=False)])
        aircraft = joined(own, scene.others_at(time_s, key))
        loss = commanded_loss(traffic(aircraft, scene.geometry, separation, finals, row_s), aircraft.last_step,
                              separation)
        if loss is not None:
            return {"row": row, "time_s": row * row_s, "kind": loss.kind, "relation": loss.relation,
                    "other": aircraft.keys[loss.j if loss.i == 0 else loss.i], "required_m": loss.required_m,
                    "distance_m": loss.distance_m, "vertical_m": loss.vertical_m}
    return None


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
