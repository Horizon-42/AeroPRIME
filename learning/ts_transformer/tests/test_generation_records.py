"""`experiments.generation_records`: which sentences are graded again on the runway they crossed, and the counts."""

from types import SimpleNamespace

import pytest

from ts_transformer.experiments.generation_records import block, crossed_runway, inside_selection, regraded


def _row(outcome="landed", recorded=True, observed="30L", crossed="30L", verdict="pass", landed=None, ade=100.0):
    row = {"outcome": outcome, "recorded": recorded, "observed_runway": observed, "crossed_runway": crossed,
           "verdict": verdict, "ade_m": ade if recorded else None, "fde_m": 10.0 if recorded else None}
    row["regraded"] = regraded(row)
    row["verdict_landed_runway"] = landed if row["regraded"] else verdict
    return row


def test_only_a_recorded_crossing_of_another_runway_is_graded_again():
    assert regraded(_row(crossed="30R"))
    assert not regraded(_row(crossed="30L"))                    # the observed runway
    assert not regraded(_row(outcome="timeout", crossed=None))  # crossed nothing: fails on any runway
    assert not regraded(_row(recorded=False, crossed="30R"))    # no record to grade


def test_the_crossed_runway_is_the_crossings_and_none_for_other_outcomes():
    geometry = SimpleNamespace(candidates=[SimpleNamespace(ident="30L"), SimpleNamespace(ident="30R")])
    item = SimpleNamespace(row={"outcome": "landing_failed", "crossing": {"runway_index": 1}})
    assert crossed_runway(item, geometry) == "30R"
    assert crossed_runway(SimpleNamespace(row={"outcome": "ground_contact", "crossing": None}), geometry) is None


def test_the_pass_rates_count_every_sentence_and_the_errors_only_the_recorded():
    rows = [_row(), _row(crossed="30R", verdict="fail", landed="pass", ade=300.0),
            _row(outcome="dynamics_failure", recorded=False, crossed=None, verdict="not recorded")]
    out = block(rows, {"outside_fault": 1})
    assert (out["sentences"], out["recorded"], out["crossed_another_runway"]) == (3, 2, 1)
    assert out["left_out"] == {"outside_fault": 1}
    assert out["pass_rate"] == pytest.approx(1 / 3) and out["pass_rate_landed_runway"] == pytest.approx(2 / 3)
    assert out["graded_again"] == {"sentences": 1, "verdicts": {"pass": 1}}
    assert out["ade_m"]["count"] == 2 and out["ade_m"]["median"] == pytest.approx(200.0)
    assert out["outcomes"] == {"dynamics_failure": 1, "landed": 2}


def test_only_the_sentences_of_flights_inside_the_selection_are_kept_the_others_counted_by_side():
    items = [SimpleNamespace(index=i) for i in range(4)]
    sides = {0: "inside", 1: "outside_fault", 2: "inside", 3: "outside_outcome"}
    inside, left_out = inside_selection(items, sides)
    assert [item.index for item in inside] == [0, 2]
    assert left_out == {"outside_fault": 1, "outside_outcome": 1}


def test_a_sentence_on_another_runway_is_graded_on_a_copy_with_that_runways_threshold(tmp_path, monkeypatch):
    import json

    from judge.landing import threshold_target
    from ts_transformer.campaign import executor_records as runner

    # what `threshold_target` reads of the crossed runway's assessment context
    context = SimpleNamespace(threshold_lat=37.3, threshold_lon=-121.9, desired_threshold_altitude_msl_m=30.0,
                              runway_course_deg=300.0)
    geometry = SimpleNamespace(candidates=[SimpleNamespace(ident="30R", evaluation=context)])
    records = tmp_path / "records"
    records.mkdir()
    target = {"lat": 37.4, "lon": -121.95, "alt": 25.0, "V": 70.0, "psi": 0.5, "gamma": -0.05, "m": 60000.0}
    record = {"source": {"runway": "30L", "arr_airport": "KXXX"}, "target_state": target,
              "reference_file": "references/A_reference_eval.json",
              "states_ref": {"file": "A_states.json", "key": "predicted_states"}, "states": []}
    (records / "A_eval.json").write_text(json.dumps(record))
    (records / "summary.json").write_text(json.dumps({"results": [{"eval_file": "A_eval.json",
                                                                   "states_file": "A_states.json"}]}))
    graded: list = []

    def evaluate(directory):
        graded.append(directory)
        return {"trajectories": [{"file": "A_eval.json", "verdict": "pass"}]}

    monkeypatch.setattr(runner, "evaluate_records", evaluate)
    out = tmp_path / "landed" / "sample_0" / "KXXX"
    verdicts = runner.grade_on_landed_runway([{"stem": "A", "crossed_runway": "30R"}], records, out, geometry, "test")
    assert verdicts == {"A": "pass"} and graded == [out]
    copy = json.loads((out / "A_eval.json").read_text())
    assert copy["source"]["runway"] == "30R" and copy["source"]["landedRunwayGrading"] == {
        "observedRunway": "30L", "landedRunway": "30R"}
    assert copy["target_state"] == threshold_target(context, target) and "reference_file" not in copy
    assert (out / copy["states_ref"]["file"]).resolve() == (records / "A_states.json").resolve()
    (row,) = json.loads((out / "summary.json").read_text())["results"]
    assert row["runway"] == "30R" and (out / row["states_file"]).resolve() == (records / "A_states.json").resolve()


def test_a_val_readout_is_read_only_under_the_priors_written_claim(tmp_path, monkeypatch):
    from ts_transformer.experiments import generation_records as runner

    monkeypatch.setattr(runner, "holds_written_claim", lambda prior, reader, out: False)
    monkeypatch.setattr(runner, "written_claim", lambda prior, reader: None)
    runner.refuse_unclaimed_val("test", tmp_path / "prior", tmp_path / "readout")       # any other split is read
    with pytest.raises(SystemExit, match="D85"):
        runner.refuse_unclaimed_val("val", tmp_path / "prior", tmp_path / "readout")
    monkeypatch.setattr(runner, "holds_written_claim", lambda prior, reader, out: True)
    runner.refuse_unclaimed_val("val", tmp_path / "prior", tmp_path / "readout")
