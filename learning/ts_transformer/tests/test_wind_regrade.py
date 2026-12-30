"""A free-generation readout judged again with the flown speed read as a ground speed (`campaign.wind_regrade`): every
sentence flown again must give its stored states and outcome; only an approach crossing's speed gate may change, by the
METAR headwind at the crossing's UTC."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from datetime import timedelta

import pytest
import torch

from judge.wind import WindObservation, WindTable
from traffic_scene.grid import parse_utc
from ts_transformer.campaign.wind_regrade import regrade, row0_utc_s, tally
from labeller.artefact import load_signals
from ts_transformer.tests.test_prior_free_generation import generate
from ts_transformer.tests.test_prior_training_export import stored_of

CPU = torch.device("cpu")


def _again(tmp_path, monkeypatch, table_of):
    spy = {}
    generated, stored, words, geometry = generate(tmp_path, monkeypatch, interval_s=4.0, spy=spy)
    flight = spy["flights"][0]
    item = stored_of(generated, flight)
    item = dataclasses.replace(item, row={**item.row, "stratum": "vectored"})
    signals = load_signals(spy["directory"], "train")
    every = int(round(4.0 / words.spec.step_s))
    row0 = row0_utc_s(signals[item.index], stored, every)

    def run(changed=item, table=None):
        tables = {flight["airport"]: table if table is not None else table_of(row0, geometry)}
        return regrade(spy["directory"], tmp_path / "executor", "train", 4.0, {0: stored}, [changed], signals, tables,
                       words, device=CPU)
    return generated, item, run, row0, geometry


def _calm(row0, geometry):
    when = parse_utc("1970-01-01T00:00:00Z") + timedelta(seconds=row0)
    return WindTable("XXX", [WindObservation(when, None, 0.0, None)])


def test_a_sentence_flown_again_keeps_its_outcome(tmp_path, monkeypatch):
    """The fixture's flight reaches its time limit: no approach crossing, so the wind reads nothing and the row carries
    no speed reading. (The wind on a crossing: `test_autopilot.test_a_crossing_wind_reads_the_flown_speed_…`.)"""
    generated, item, run, row0, geometry = _again(tmp_path, monkeypatch, _calm)
    (row,) = run()
    assert row["outcome"] == row["outcome_wind"] == generated.outcome == "timeout"
    assert "wind" not in row and row["stratum"] == "vectored" and row["typecode"]


def test_a_sentence_that_does_not_give_its_readout_back_is_refused(tmp_path, monkeypatch):
    generated, item, run, row0, geometry = _again(tmp_path, monkeypatch, _calm)
    states = item.states.copy()
    states[-1, 2] += 1e-3
    with pytest.raises(ValueError, match="from its readout's states"):
        run(dataclasses.replace(item, states=states))
    other = "timeout" if generated.outcome != "timeout" else "landed"
    with pytest.raises(ValueError, match=f"the readout's {other}"):
        run(dataclasses.replace(item, row={**item.row, "outcome": other}))


def test_row_0_is_the_first_predicted_step_on_the_flights_utc_clock():
    class Rows:
        first_row, start = 3, 4

    class Sentence:
        rows = Rows()

    class Signals:
        entry_time_utc = "2026-08-12T00:00:00Z"
        time_s = [2.0 * k for k in range(40)]

    # the 2 s row 3 + 4 · 2 = 11 of the flight: 22 s after its entry
    assert row0_utc_s(Signals(), Sentence(), 2) == parse_utc("2026-08-12T00:00:22Z").timestamp()


def test_the_tally_counts_each_side_airport_and_stratum_and_the_turns_each_way():
    def row(index, airport, outcome, windy, status="estimated", headwind=1.0):
        out = {"index": index, "airport": airport, "stratum": "vectored", "outcome": outcome, "outcome_wind": windy}
        if outcome in ("landed", "landing_failed"):
            out["wind"] = {"status": status, **({"headwind_ms": headwind} if status == "estimated" else {})}
        return out
    rows = [row(0, "KAAA", "landed", "landing_failed", headwind=6.0), row(1, "KAAA", "landed", "landed"),
            row(2, "KBBB", "landing_failed", "landed", headwind=-3.0), row(3, "KBBB", "timeout", "timeout"),
            row(4, "KBBB", "landed", "landed", status="unavailable")]
    sides = {0: "inside", 1: "inside", 2: "inside", 3: "inside", 4: "outside_fault"}
    out = tally(rows, sides)
    every = out["inside"]["all"]["all"]
    assert (every["sentences"], every["landed"], every["landed_wind"]) == (4, 2, 2)
    assert (every["landed_to_failed"], every["failed_to_landed"]) == (1, 1)
    assert (every["approach_crossings"], every["wind_estimated"], every["wind_unavailable"]) == (3, 3, 0)
    assert every["headwind_ms"]["min"] == -3.0 and every["headwind_ms"]["max"] == 6.0
    assert out["inside"]["KAAA"]["vectored"]["landed_share_wind"] == 0.5
    assert out["outside_fault"]["all"]["all"]["wind_unavailable"] == 1
    assert out["outside_fault"]["all"]["all"]["headwind_ms"] is None



# ---- the runner's gates
def _runner_readout(tmp_path, monkeypatch, *, split, smoke):
    from ts_transformer.experiments import prior_wind_regrade as runner

    readout_dir = tmp_path / "readout"
    readout_dir.mkdir()
    (readout_dir / "readout.json").write_text("{}", encoding="utf-8")
    config = {"instructions": str(tmp_path / "instructions"), "executor": str(tmp_path / "executor"),
              "prior": str(tmp_path / "prior"), "split": split, "row_interval_s": 4.0, "smoke": smoke}
    monkeypatch.setattr(runner, "read_sentences", lambda directory: (config, []))
    monkeypatch.setattr(runner, "this_checkout", lambda path: Path(path))
    monkeypatch.setattr(runner, "git_state", lambda: {"head": "fixture", "dirty": False})
    monkeypatch.setattr(runner, "load_wind_tables", lambda root: pytest.fail("read the wind before the gates"))
    return runner, readout_dir


def test_the_runner_reads_a_val_readout_only_when_the_priors_val_claim_names_it(tmp_path, monkeypatch):
    runner, readout_dir = _runner_readout(tmp_path, monkeypatch, split="val", smoke=False)
    with pytest.raises(SystemExit, match="D85"):
        runner.main(["--readout", str(readout_dir), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_the_runner_judges_a_smoke_readout_only_as_a_smoke(tmp_path, monkeypatch, capsys):
    runner, readout_dir = _runner_readout(tmp_path, monkeypatch, split="select", smoke=True)
    with pytest.raises(SystemExit):
        runner.main(["--readout", str(readout_dir), "--out", str(tmp_path / "out")])
    assert "is a smoke readout" in capsys.readouterr().err
