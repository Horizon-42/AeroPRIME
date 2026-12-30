"""The executor's record writer (`campaign/executor_records.py`): what stage A's `executor_replay` writes.

The record starts at the anchor and its reference covers the same span (C20); a non-finite error refuses the batch
before any file is written (C15); the writer keeps its own summary keys, writes an unavailable raw metric as null and
leaves no record of a previous run behind. The flown track here is the observed track itself, sampled on the series'
own clock, so every error is finite.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from judge.records import load_records
from ts_transformer.campaign.executor_records import (
    ExecutorTrack, accuracy_block, build_record, observed_series_metrics, write_batch,
)
from ts_transformer.published_records import HORIZON_NORMALIZED
from ts_transformer.data.channels import channels_from_states, states_from_channels
from ts_transformer.geometry.metrics import RAW_KINEMATIC_METRIC_KEYS
from ts_transformer.tests.support_prediction import series as _series

ANCHOR = 10
CONFIG = {"model": "executor", "horizon_mode": HORIZON_NORMALIZED, "prediction_output": "control"}


def _track(series) -> ExecutorTrack:
    """The observed rows after ``ANCHOR``, to the end, as a flown track on the series' own (even) clock."""
    n_steps = len(series.times) - ANCHOR - 1
    dt = float(series.times[ANCHOR + 1] - series.times[ANCHOR])
    assert np.allclose(np.diff(series.times[ANCHOR:ANCHOR + n_steps + 1]), dt)
    observed = states_from_channels(series.times - series.times[ANCHOR], series.values, series.frame,
                                    mass_kg=series.scenario.initial.m)
    flown = observed[ANCHOR + 1:ANCHOR + 1 + n_steps]
    _, values = channels_from_states(flown, series.frame)
    return ExecutorTrack(
        anchor=ANCHOR, dt_s=dt, values=values,
        geodetic_values=np.array([dataclasses.astuple(state) for _, state in flown], dtype=np.float64),
        controls=np.tile([60_000.0, 0.0, 1.0], (n_steps, 1)), truncated_at_threshold=False, horizon_capped=False)


def _batch(n_flights: int = 3):
    series, _ = _series(n_flights=n_flights)
    tracks = [_track(s) for s in series]
    records = [build_record(s, t, index=i, model_name="executor", horizon_mode=HORIZON_NORMALIZED, split="train")
               for i, (s, t) in enumerate(zip(series, tracks))]
    return series, records, [observed_series_metrics(s, t) for s, t in zip(series, tracks)]


def _write(records, metrics, out: Path, **extra):
    return write_batch(records, output_dir=out, config_dict=CONFIG, flight_metrics=metrics, checkpoint=None,
                       split="train", extra_summary=extra)


def test_a_record_starts_at_the_anchor_and_its_reference_covers_the_same_span(tmp_path):
    series, records, metrics = _batch()
    _write(records, metrics, tmp_path)
    loaded = load_records(tmp_path)
    assert len(loaded) == len(series)
    record = loaded[0]
    assert record.source["anchorIndex"] == ANCHOR
    first = record.states[0]
    assert first["t"] == 0.0
    assert {key: first[key] for key in record.initial_state} == pytest.approx(record.initial_state, rel=1e-6)  # the record rounds its states
    assert len(record.states) == len(series[0].times) - ANCHOR and record.final_time_s == pytest.approx(record.states[-1]["t"])

    reference = json.loads((tmp_path / record.reference_file).read_text())
    assert reference["states_ref"]["start_index"] == ANCHOR
    states = json.loads((tmp_path / reference["states_ref"]["file"].removeprefix("../")).read_text())
    # the observed track is whole: the rows before the anchor at negative t, the anchor at 0
    assert len(states["observed_states"]) == len(series[0].times)
    assert states["observed_states"][ANCHOR]["t"] == 0.0 and states["observed_states"][0]["t"] < 0.0
    # the observed track flown again: only the supervision rows' own difference from the observed rows remains
    assert metrics[0]["ade_m"] < 10.0


def test_accuracy_block_rejects_missing_or_nonfinite_flight_metrics():
    raw = {
        "predicted": {key: 2.0 for key in RAW_KINEMATIC_METRIC_KEYS},
        "observed_baseline": {key: 1.0 for key in RAW_KINEMATIC_METRIC_KEYS},
    }
    overlap = [{"ade_m": 100.0, "fde_m": 200.0, "arrival_endpoint_error_m": 175.0, "cross_track_p95_m": 50.0,
                "altitude_p95_m": 10.0, "n_steps": 30, "true_final_time_s": 300.0, "final_time_error_s": 20.0,
                "raw_kinematics": raw},
               {"ade_m": float("nan"), "fde_m": float("nan"), "arrival_endpoint_error_m": float("nan"),
                "cross_track_p95_m": float("nan"), "altitude_p95_m": float("nan"), "n_steps": 0,
                "true_final_time_s": 400.0, "final_time_error_s": -10.0, "raw_kinematics": raw}]
    with pytest.raises(ValueError, match="finite common-time metrics"):
        accuracy_block(overlap)
    with pytest.raises(ValueError, match="finite common-time metrics"):
        accuracy_block([overlap[1]])
    with pytest.raises(ValueError, match="finite final-time error"):
        accuracy_block([dict(overlap[0], final_time_error_s=float("inf"))])


def test_accuracy_block_emits_empty_raw_metric_stats_when_all_values_are_nan():
    raw = {
        "predicted": {key: float("nan") for key in RAW_KINEMATIC_METRIC_KEYS},
        "observed_baseline": {key: float("nan") for key in RAW_KINEMATIC_METRIC_KEYS},
    }
    row = {"ade_m": 1.0, "fde_m": 2.0, "arrival_endpoint_error_m": 2.5, "cross_track_p95_m": 1.0,
           "altitude_p95_m": 1.0, "n_steps": 1, "true_final_time_s": 1.0, "final_time_error_s": 0.0,
           "raw_kinematics": raw,
           "difficulty": {"anchor_range_m": 12000.0, "remaining_path_m": 12500.0,
                          "route_tortuosity": 12500.0 / 12000.0, "anchor_cross_track_m": -40.0,
                          "established_at_anchor": True}}
    block = accuracy_block([row])
    for role in ("predicted", "observed_baseline"):
        for key in RAW_KINEMATIC_METRIC_KEYS:
            stats = block["raw_kinematics"][role][key]
            assert stats["count"] == 0
            assert all(math.isnan(stats[name]) for name in ("median", "mean", "p95", "max"))
    assert all(math.isnan(value) for value in block["raw_kinematics"]["delta"].values())


def test_a_non_finite_error_refuses_the_batch_before_any_file_is_written(tmp_path):
    _, records, metrics = _batch()
    metrics[1]["ade_m"] = float("nan")
    with pytest.raises(ValueError, match="finite common-time metrics"):
        _write(records, metrics, tmp_path)
    assert not list(tmp_path.iterdir())


def test_write_batch_refuses_metrics_that_do_not_line_up_and_a_summary_key_of_its_own(tmp_path):
    _, records, metrics = _batch()
    with pytest.raises(ValueError, match="entries for 3 records"):
        _write(records, metrics[:2], tmp_path)
    with pytest.raises(ValueError, match="overwrite the format's own summary keys"):
        _write(records, metrics, tmp_path, accuracy={})


def test_write_batch_refuses_a_non_finite_state(tmp_path):
    _, records, metrics = _batch(n_flights=1)
    records[0].states_payload["predicted_states"][0]["alt"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float values"):
        _write(records, metrics, tmp_path)


def test_write_batch_writes_an_unavailable_raw_metric_as_null(tmp_path):
    _, records, metrics = _batch(n_flights=1)
    observed_raw = metrics[0]["raw_kinematics"]["observed_baseline"]
    observed_raw["heading_consistency_p95_deg"] = float("nan")
    _write(records, metrics, tmp_path)
    text = (tmp_path / "summary.json").read_text(encoding="utf-8")
    assert "NaN" not in text
    summary = json.loads(text)
    assert summary["results"][0]["raw_kinematics"]["observed_baseline"]["heading_consistency_p95_deg"] is None
    assert summary["accuracy"]["raw_kinematics"]["observed_baseline"]["heading_consistency_p95_deg"] == {
        "count": 0, "median": None, "mean": None, "p95": None, "max": None}
    assert summary["accuracy"]["raw_kinematics"]["delta"]["heading_consistency_p95_deg"] is None


def test_a_rerun_leaves_no_record_of_the_previous_run(tmp_path):
    _, records, metrics = _batch()
    _write(records, metrics, tmp_path)
    _write(records[:1], metrics[:1], tmp_path)
    assert len(list(tmp_path.glob("*_eval.json"))) == 1
    assert len(list(tmp_path.glob("*_states.json"))) == 1
    assert len(list((tmp_path / "references").glob("*_reference_eval.json"))) == 1


def test_a_summary_cut_to_its_own_rows_rebuilds_the_accuracy_of_those_rows(tmp_path):
    from ts_transformer.campaign.executor_records import summary_of

    _, records, metrics = _batch(n_flights=3)
    metrics[0]["raw_kinematics"]["observed_baseline"]["heading_consistency_p95_deg"] = float("nan")
    _write(records, metrics, tmp_path / "all")
    summary = json.loads((tmp_path / "all" / "summary.json").read_text(encoding="utf-8"))
    # every row: the accuracy write_batch wrote, through the JSON's nulls
    assert summary_of(summary, summary["results"]) == summary
    # two rows: the accuracy write_batch writes for those two
    _write(records[1:], metrics[1:], tmp_path / "two")
    two = json.loads((tmp_path / "two" / "summary.json").read_text(encoding="utf-8"))
    cut = summary_of(summary, summary["results"][1:])
    assert (cut["total"], cut["solved"], cut["accuracy"], cut["results"]) == (
        2, 2, two["accuracy"], summary["results"][1:])
