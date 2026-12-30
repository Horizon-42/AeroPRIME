"""The executor's flights as evaluation records: what stage A's `executor_replay` writes and the publisher's
``--executor-replay`` publishes.

A batch of flown tracks becomes the record directory the optimizer writes too, so ``./py -m evaluation --input
<dir>`` grades it against the same runway and procedure context::

    <output-dir>/
      <flight>_states.json                     the flown states, the observed track and the control segments
      <flight>_eval.json                       metadata + a states_ref to the flown states
      references/<flight>_reference_eval.json  metadata + a states_ref to the observed span
      summary.json                             the roster; the evaluation reads only the files it lists

The format is that of the one-tier record writer (archived in the thesis repository), so the fields of
the one-tier paths that an executor flight never sets are still written: `projectedOntoFinal` and `commandHook` as null;
in the summary rows the CTA and the duration-interval columns as null, the two flags `cta_from_quantiles` and
`z_from_posterior` as false.

The record shape comes from ``evaluation.record_writer``; the file suffixes and the roster row come from
``optimization/evaluation_export.py``, shared with the optimizer's batches.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import torch
from aerodynamic_model.common import GeodeticState, LoadFactorControl
from aerodynamic_model.rollout import RolloutSample

from executor.executor import Flown
from judge.landing import CROSSINGS, TIMEOUT, Outcome, Verdict, threshold_target
from ts_transformer.published_records import PREDICTION_CONTROL
from ts_transformer.data.approach_difficulty import ApproachDifficulty, approach_difficulty, difficulty_block
from ts_transformer.data.channels import channels_from_states, states_from_channels
from ts_transformer.data.series import FlightSeries
from ts_transformer.geometry.metrics import (
    RAW_KINEMATIC_METRIC_KEYS, common_physical_time_flight_metrics, raw_kinematic_metrics,
)
from ts_transformer.repo_layout import REPO_ROOT, repo_relative
from io_utils import write_json_atomic
from vocabulary.airport import AirportGeometry
import import_roots

# `evaluation_export` lives beside the optimizer. It has no casadi import, so it loads in the torch environment.
_OPT_DIR = REPO_ROOT / "optimization"
if str(_OPT_DIR) not in sys.path:
    sys.path.insert(0, str(_OPT_DIR))

from evaluation_export import (  # noqa: E402
    EVAL_SUFFIX, REFERENCE_EVAL_SUFFIX, REFERENCES_DIR, STATES_SUFFIX, summary_row,
)
from evaluation.record_writer import (  # noqa: E402
    evaluation_record, observed_track_states, reference_evaluation_record,
)
from flight_scenarios import flight_key  # noqa: E402

#: The fields of a record's ``control_segments[*]``, in order.
CONTROL_SEGMENT_FIELDS = (
    "segment_index", "start_t", "end_t", "duration_s", "thrust", "bank_rad", "load_factor",
)

#: Grid points of the common physical-time metrics (ADE, FDE, the p95 errors) of each flight.
METRIC_POINTS = 64


@dataclass(frozen=True)
class ExecutorTrack:
    """One flown flight from the series row ``anchor`` it was flown from, one sample per executor cycle.

    ``values`` [n, 6] are the flown states in the series' chart channels, ``geodetic_values`` [n, 7] the same states as
    geodetic rows, ``controls`` [n, 3] the newtons the actuators flew (thrust in N, bank, load factor). Sample ``k`` is
    at ``(k + 1) · dt_s`` after the anchor; control ``k`` acts from sample ``k − 1`` (the anchor for ``k = 0``) to
    sample ``k``.
    """

    anchor: int
    dt_s: float
    values: np.ndarray
    geodetic_values: np.ndarray
    controls: np.ndarray
    truncated_at_threshold: bool
    horizon_capped: bool

    def __post_init__(self) -> None:
        n = len(self.values)
        if n == 0 or not len(self.geodetic_values) == len(self.controls) == n:
            raise ValueError("a flown track needs at least one sample, and one geodetic row and one control per sample: "
                             f"{len(self.values)}, {len(self.geodetic_values)}, {len(self.controls)}")

    @property
    def n_steps(self) -> int:
        return len(self.values)

    @property
    def durations_s(self) -> np.ndarray:
        """The duration of each sample (and of each control segment): ``dt_s`` each."""
        return np.full(self.n_steps, self.dt_s)

    @property
    def offsets_s(self) -> np.ndarray:
        """Each sample's time after the anchor."""
        return np.cumsum(self.durations_s)

    @property
    def final_time_s(self) -> float:
        """The last sample's time after the anchor, as ``n · dt_s`` (the record's ``predictedFinalTimeS``)."""
        return float(self.n_steps * self.dt_s)


class FlownTrack(Protocol):
    """What `observed_series_metrics` reads of a flown path: its rows after the series row ``anchor`` in the series'
    chart channels, each row's time after the anchor, and its last row's (`ExecutorTrack`; a rolled baseline's
    `campaign.baseline_judge.RolledTrack`)."""

    anchor: int
    values: np.ndarray

    @property
    def durations_s(self) -> np.ndarray: ...

    @property
    def offsets_s(self) -> np.ndarray: ...

    @property
    def final_time_s(self) -> float: ...


@dataclass
class ExecutorRecord:
    """One flight's record set, ready to write."""

    stem: str
    eval_record: dict[str, Any]
    states_payload: dict[str, Any]
    reference_record: dict[str, Any]

    @property
    def source(self) -> dict[str, Any]:
        return self.states_payload["source"]

    @property
    def final_time_s(self) -> float:
        return float(self.eval_record["final_time_s"])


def build_record(series: FlightSeries, track: ExecutorTrack, *, index: int, model_name: str, horizon_mode: str,
                 split: str) -> ExecutorRecord:
    """The record set of one flown flight.

    - ``t = 0`` is the anchor row. ``initial_state`` is the observed state there, so ``states[0]`` is
      ``initial_state``, as in an optimizer record.
    - The reference is the observed track from the anchor on: the same span as the flown track. (The evaluation
      resamples both paths along their own arc length; a whole-track reference would add the span difference to the
      path deviation.)
    - ``observed_states`` in the states file is the whole observed track, the rows before the anchor at negative
      ``t``, so a viewer can draw it.
    """
    scenario = series.scenario
    mass_kg = scenario.initial.m
    anchor_time = float(series.times[track.anchor])
    # One conversion of the whole observed track; the anchor state and the reference span are slices of it.
    observed = states_from_channels(series.times - anchor_time, series.values, series.frame, mass_kg=mass_kg)
    initial_state = observed[track.anchor][1]

    source = dict(scenario.source)
    source.update({
        "subject": "predicted",
        "predictor": model_name,
        "predictionOutput": PREDICTION_CONTROL,
        "horizonMode": horizon_mode,
        "forecastPasses": 1,
        "predictedFinalTimeS": track.final_time_s,
        "durationHeadFinalTimeS": track.final_time_s,
        "truncatedAtThreshold": track.truncated_at_threshold,
        "horizonCapped": track.horizon_capped,
        "projectedOntoFinal": None,      # the one-tier fields of the format: never set for an executor flight
        "commandHook": None,
        "anchorIndex": track.anchor,
        "anchorTimeS": anchor_time,
        "predictionSplit": split,
        "stateSampleCount": track.n_steps,
    })

    controls = [LoadFactorControl(*map(float, row)) for row in track.controls]
    offsets = track.offsets_s
    # Sample k ends control segment k (the segment clock and the sample clock are the same here).
    samples = [RolloutSample(0.0, initial_state, controls[0], 0)] + [
        RolloutSample(float(t), GeodeticState(*map(float, row)), controls[k], k)
        for k, (t, row) in enumerate(zip(offsets, track.geodetic_values))
    ]
    eval_record = evaluation_record(initial_state, scenario.target, samples, source, subject="predicted")
    starts = np.concatenate(([0.0], offsets[:-1]))
    control_segments = [
        dict(zip(CONTROL_SEGMENT_FIELDS, (
            k, float(start), float(end), float(duration),
            float(control.thrust), float(control.bank_rad), float(control.load_factor),
        ), strict=True))
        for k, (start, end, duration, control) in enumerate(zip(starts, offsets, track.durations_s, controls))
    ]
    stem = flight_key(scenario.source, index)
    eval_record["reference_file"] = f"{REFERENCES_DIR}/{stem}{REFERENCE_EVAL_SUFFIX}"
    reference_record = reference_evaluation_record(initial_state, scenario.target, observed[track.anchor:],
                                                   dict(scenario.source), subject="observed")
    states_payload = {
        "source": source,
        "final_time_s": eval_record["final_time_s"],
        "predicted_states": list(eval_record["states"]),
        "observed_states": observed_track_states(observed),
        "control_segments": control_segments,
    }
    return ExecutorRecord(stem=stem, eval_record=eval_record, states_payload=states_payload,
                          reference_record=reference_record)


def executor_track(flown: Flown, index: int, verdict: Outcome | Verdict, inputs: Any,
                   series: FlightSeries, *, anchor: int = 0) -> ExecutorTrack:
    """Flight ``index``'s flown track from the series row ``anchor`` it was flown from (a replay: row 0; free
    generation: the first predicted step): the states at every cycle to the one its outcome is read at (before it, for
    a dynamics failure: no state of the failure enters the record), and what the actuators flew (the plant's lag,
    `Flown.actuators`) with the thrust fraction in newtons of the flight's ``inputs.max_thrust_n``."""
    end = verdict.end_row - 1 if verdict.outcome == "dynamics_failure" else verdict.end_row
    dt = flown.cycle_s
    states = flown.states[index, : end + 1]
    actual = flown.actuators[index, :end]
    newtons = torch.stack((actual[:, 0] * inputs.max_thrust_n[index], actual[:, 1], actual[:, 2]), dim=-1)
    offsets = np.arange(1, end + 1) * dt
    geodetic = states[1:].cpu().numpy().astype(np.float64)
    _, values = channels_from_states([(float(t), GeodeticState(*map(float, row))) for t, row in zip(offsets, geodetic)],
                                     series.frame)
    return ExecutorTrack(
        anchor=anchor, dt_s=dt, values=values, geodetic_values=geodetic,
        controls=newtons.cpu().numpy().astype(np.float64),
        truncated_at_threshold=verdict.outcome in CROSSINGS, horizon_capped=verdict.outcome == TIMEOUT)


def evaluate_records(records: Path, options: Sequence[str] = ()) -> dict[str, Any]:
    """The evaluation package run on the record directory ``records`` (its ``summary.json`` roster), with the command
    line's ``options`` (e.g. a baseline's wind), its report written beside them as ``evaluation_report.json``; returns
    the report."""
    report = records / "evaluation_report.json"
    subprocess.run([sys.executable, "-m", "evaluation", "--input", str(records), "--output", str(report), *options],
                   cwd=REPO_ROOT, env=import_roots.child_env(), check=True)
    return json.loads(report.read_text(encoding="utf-8"))


def grade_on_landed_runway(rows: Sequence[dict[str, Any]], records_dir: Path, directory: Path,
                           geometry: AirportGeometry, split: str) -> dict[str, str]:
    """The ``rows`` (each with its record's ``stem`` and the runway it crossed, ``crossed_runway``: an approach crossing
    of another runway than the observed flight's) graded again on that runway: their evaluation records in
    ``records_dir`` copied into ``directory`` with that runway and its threshold target (`judge.landing.threshold_target`,
    the landing judge's own), no reference, their states read where they are; rostered and evaluated there. Each one's
    verdict, by its stem. (Moved from `experiments.generation_records`, unchanged, 2026-11-14: `aeroviz_backend`'s
    `set_records` grades the same way.)"""
    contexts = {candidate.ident: candidate.evaluation for candidate in geometry.candidates}
    summary = json.loads((records_dir / "summary.json").read_text(encoding="utf-8"))
    by_file = {result["eval_file"]: result for result in summary["results"]}
    directory.mkdir(parents=True)
    results = []
    for row in rows:
        eval_file = f"{row['stem']}{EVAL_SUFFIX}"
        record = json.loads((records_dir / eval_file).read_text(encoding="utf-8"))
        runway = row["crossed_runway"]
        source = {**record["source"], "runway": runway,
                  "landedRunwayGrading": {"observedRunway": record["source"]["runway"], "landedRunway": runway}}
        copy = {key: value for key, value in record.items() if key != "reference_file"}
        states_file = os.path.relpath(records_dir / record["states_ref"]["file"], directory)
        copy.update(source=source, target_state=threshold_target(contexts[runway], record["target_state"]),
                    states_ref={**record["states_ref"], "file": states_file})
        (directory / eval_file).write_text(json.dumps(copy, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        results.append({**by_file[eval_file], "runway": runway, "states_file": states_file})
    write_json_atomic(directory / "summary.json", {
        "results": results, "split": split,
        "landed_runway_grading": {"records": repo_relative(records_dir),
                                  "note": "each record graded against the runway its sentence crossed, not the "
                                          "observed flight's"}})
    graded = evaluate_records(directory)
    return {trajectory["file"].removesuffix(EVAL_SUFFIX): trajectory["verdict"]
            for trajectory in graded["trajectories"]}


def observed_series_metrics(series: FlightSeries, track: FlownTrack) -> dict[str, Any]:
    """The flown track's errors against the observed track on one common physical-time grid, the raw kinematics of
    both, and the flight's approach difficulty (what the errors are read against)."""
    anchor = track.anchor
    anchor_time = float(series.times[anchor])
    anchor_values = series.values[anchor][None, ...]
    raw_metrics = {
        "predicted": raw_kinematic_metrics(anchor_values, track.values[None, ...], track.durations_s[None, ...]),
        "observed_baseline": raw_kinematic_metrics(anchor_values, series.values[anchor + 1:][None, ...],
                                                   np.diff(series.times[anchor:])[None, ...]),
    }
    future = series.supervision_times > anchor_time
    block = common_physical_time_flight_metrics(
        anchor_values=anchor_values[0],
        predicted_values=track.values,
        predicted_offsets_s=track.offsets_s,
        predicted_final_time_s=track.final_time_s,
        truth_values=series.supervision_values[future],
        truth_offsets_s=series.supervision_times[future] - anchor_time,
        true_final_time_s=float(series.supervision_times[-1] - anchor_time),
        frame=series.frame,
        points=METRIC_POINTS,
    )
    return {
        "ade_m": block["ade_m"],
        "fde_m": block["fde_m"],
        "arrival_endpoint_error_m": block["arrival_endpoint_error_m"],
        "horizontal_ade_m": block["horizontal_ade_m"],
        "cross_track_p95_m": block["cross_track_m"]["p95_abs"],
        "altitude_p95_m": block["vertical_m"]["p95_abs"],
        "n_steps": block["n_steps"],
        "coverage_ratio": block["coverage_ratio"],
        "raw_kinematics": raw_metrics,
        "true_final_time_s": block["true_final_time_s"],
        "final_time_error_s": block["final_time_error_s"],
        "difficulty": approach_difficulty(series, anchor).to_dict(),
    }


def _json_optional_metrics(value: Any) -> Any:
    """NaN → null in the optional diagnostics (a raw kinematic metric is NaN where its derivative is undefined, e.g.
    the heading of a stationary tail). Strict JSON still refuses a non-finite state, time or required metric."""
    if isinstance(value, dict):
        return {key: _json_optional_metrics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_optional_metrics(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def accuracy_block(flight_metrics: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The batch's summary of the per-flight metrics: median, mean, p95 and max of each (one very short flight can
    move the mean; the p95 shows the tail of a typical batch). Refuses a non-finite error."""
    if not flight_metrics:
        return {"flights": 0}
    time_errors = np.array([m["final_time_error_s"] for m in flight_metrics], dtype=np.float64)
    if not np.isfinite(time_errors).all():
        raise ValueError("every flight must have a finite final-time error")

    def raw_role(role: str) -> dict[str, dict[str, float]]:
        result = {}
        for key in RAW_KINEMATIC_METRIC_KEYS:
            values = np.array([row["raw_kinematics"][role][key] for row in flight_metrics], dtype=np.float64)
            values = values[np.isfinite(values)]
            result[key] = ({"count": 0, **dict.fromkeys(("median", "mean", "p95", "max"), float("nan"))}
                           if not len(values) else
                           {"count": int(len(values)), "median": float(np.median(values)),
                            "mean": float(values.mean()), "p95": float(np.percentile(values, 95)),
                            "max": float(values.max())})
        return result

    predicted_raw, observed_raw = raw_role("predicted"), raw_role("observed_baseline")
    if not all(row["n_steps"] > 0 and all(np.isfinite(row[key])
                                          for key in ("ade_m", "fde_m", "arrival_endpoint_error_m"))
               for row in flight_metrics):
        raise ValueError("every flight must have finite common-time metrics")

    def stats(key: str) -> dict[str, float]:
        values = np.array([m[key] for m in flight_metrics], dtype=np.float64)
        return {"median": float(np.median(values)), "mean": float(values.mean()),
                "p95": float(np.percentile(values, 95)), "max": float(values.max())}

    return {
        "flights": len(flight_metrics),
        "final_time_s": {"mae": float(np.abs(time_errors).mean()),
                         "p95_abs": float(np.percentile(np.abs(time_errors), 95)),
                         "mean_signed": float(time_errors.mean())},
        "ade_m": stats("ade_m"),
        "fde_m": stats("fde_m"),
        "arrival_endpoint_error_m": stats("arrival_endpoint_error_m"),
        "cross_track_p95_m": stats("cross_track_p95_m"),
        "altitude_p95_m": stats("altitude_p95_m"),
        "raw_kinematics": {
            "predicted": predicted_raw,
            "observed_baseline": observed_raw,
            # The difference of the p95 values: positive means the flown tail is rougher than the observed one.
            "delta": {key: predicted_raw[key]["p95"] - observed_raw[key]["p95"] for key in RAW_KINEMATIC_METRIC_KEYS},
        },
        # The route mix the errors were earned on: two batches' ADE without it compare two problems.
        "difficulty": difficulty_block([row["difficulty"] for row in flight_metrics]),
    }


def _nan_from_null(value: Any) -> Any:
    """`_json_optional_metrics` undone: null → NaN in the optional diagnostics."""
    if isinstance(value, dict):
        return {key: _nan_from_null(item) for key, item in value.items()}
    return math.nan if value is None else value


def row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    """A flight's metrics as `write_batch` wrote them into its summary row — what `accuracy_block` reads (the
    difficulty: the row's `ApproachDifficulty` fields; the raw kinematics with null read back as NaN)."""
    return {**{key: row[key] for key in ("ade_m", "fde_m", "arrival_endpoint_error_m", "cross_track_p95_m",
                                          "altitude_p95_m", "true_final_time_s", "final_time_error_s")},
            "n_steps": row["metric_steps"], "raw_kinematics": _nan_from_null(row["raw_kinematics"]),
            "difficulty": {field.name: row[field.name] for field in fields(ApproachDifficulty)}}


def summary_of(summary: dict[str, Any], results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """A record batch's summary (`write_batch`'s) cut to ``results``, rows of its own (e.g. one airport's): the counts
    and the accuracy block rebuilt from those rows."""
    accuracy = accuracy_block([row_metrics(row) for row in results])
    accuracy["raw_kinematics"] = _json_optional_metrics(accuracy["raw_kinematics"])
    return {**summary, "total": len(results), "solved": len(results), "failed": 0, "failure_rate": 0.0,
            "accuracy": accuracy, "results": list(results)}


def clear_stale_records(output_dir: Path) -> None:
    """Delete a previous run's record files (a smaller flight set would leave files the roster does not list)."""
    for path in list(output_dir.glob(f"*{STATES_SUFFIX}")) + list(output_dir.glob(f"*{EVAL_SUFFIX}")):
        path.unlink()
    references = output_dir / REFERENCES_DIR
    if references.is_dir():
        for path in references.glob(f"*{REFERENCE_EVAL_SUFFIX}"):
            path.unlink()


def write_batch(records: Sequence[ExecutorRecord], *, output_dir: Path, config_dict: dict[str, Any],
                flight_metrics: Sequence[dict[str, Any]], checkpoint: str | None, split: str,
                extra_summary: dict[str, Any]) -> list[Path]:
    """Write every record and the ``summary.json`` roster; return the eval-file paths.

    ``flight_metrics`` is `observed_series_metrics` of each record, in the same order. The accuracy block is built
    first, so a non-finite error refuses the batch before any file is written. ``extra_summary`` adds the caller's
    own top-level keys; a key of the format's own is refused.
    """
    if len(flight_metrics) != len(records):
        raise ValueError(f"flight_metrics has {len(flight_metrics)} entries for {len(records)} records")
    accuracy = accuracy_block(flight_metrics)
    accuracy["raw_kinematics"] = _json_optional_metrics(accuracy["raw_kinematics"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / REFERENCES_DIR).mkdir(exist_ok=True)
    clear_stale_records(out)

    def dump(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")

    written, rows = [], []
    for record, metrics in zip(records, flight_metrics):
        states_path = out / f"{record.stem}{STATES_SUFFIX}"
        eval_path = out / f"{record.stem}{EVAL_SUFFIX}"
        source = record.source
        dump(states_path, record.states_payload)
        dump(eval_path, {**record.eval_record, "states_ref": {"file": states_path.name, "key": "predicted_states"},
                         "states": []})
        dump(out / REFERENCES_DIR / f"{record.stem}{REFERENCE_EVAL_SUFFIX}",
             {**record.reference_record,
              "states_ref": {"file": f"../{states_path.name}", "key": "observed_states",
                             "start_index": int(source["anchorIndex"])},
              "states": []})
        written.append(eval_path)

        row = summary_row(source, status="solved", states_file=states_path.name, eval_file=eval_path.name,
                          final_time_s=record.final_time_s, reason=None)
        row.update({
            "predictor": source["predictor"],
            "prediction_output": source["predictionOutput"],
            "horizon_mode": source["horizonMode"],
            "forecast_passes": source["forecastPasses"],
            "horizon_capped": source["horizonCapped"],
            "predicted_final_time_s": source["predictedFinalTimeS"],
            # the one-tier columns of the format: never set for an executor flight
            "cta_s": None, "cta_offset_s": None, "cta_from_quantiles": False, "cta_quantile": None,
            "duration_quantiles_s": None, "duration_interval_s": None, "duration_interval_stratum": None,
            "duration_interval_cohort": None, "calibrated": None, "z_from_posterior": False,
            "true_final_time_s": metrics["true_final_time_s"],
            "final_time_error_s": metrics["final_time_error_s"],
            "split": split,
            "ade_m": metrics["ade_m"],
            "fde_m": metrics["fde_m"],
            "arrival_endpoint_error_m": metrics["arrival_endpoint_error_m"],
            "cross_track_p95_m": metrics["cross_track_p95_m"],
            "altitude_p95_m": metrics["altitude_p95_m"],
            "metric_steps": metrics["n_steps"],
            "raw_kinematics": _json_optional_metrics(metrics["raw_kinematics"]),
            **metrics["difficulty"],
        })
        rows.append(row)

    summary = {
        "scenarios": None,
        "mode": f"tsTransformer:{config_dict['model']}:{config_dict['horizon_mode']}:"
                f"{config_dict['prediction_output']}:{split}",
        "split": split,
        "skipped": {},
        "checkpoint": checkpoint,
        "config": config_dict,
        "total": len(rows),
        "solved": len(rows),
        "failed": 0,
        "failure_rate": 0.0,
        "accuracy": accuracy,
        "results": rows,
    }
    collisions = sorted(set(extra_summary) & set(summary))
    if collisions:
        raise ValueError(f"extra_summary would overwrite the format's own summary keys: {collisions}")
    summary.update(extra_summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return written
