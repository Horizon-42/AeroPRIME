"""The rollout records runner (`experiments/rollout_records.py`, R98): one airport's records linked with their summary
cut to them, and an airport's block counting every flight of the readout inside the selection."""

from __future__ import annotations

import json

import pytest

from ts_transformer.experiments.rollout_records import BASELINE_SCHEMA, block, grading_options, link_airport
from ts_transformer.campaign.baseline_records import OPTIMIZER_READOUT_SCHEMA
from ts_transformer.repo_layout import REPO_ROOT


def _row(airport: str, stem: str) -> dict:
    return {"arr_airport": airport.lower(), "eval_file": f"{stem}_eval.json", "states_file": f"{stem}_states.json"}


def test_an_airport_is_linked_with_the_records_of_its_flights_inside_the_selection_only(tmp_path, monkeypatch):
    import ts_transformer.experiments.rollout_records as runner

    records = tmp_path / "records"
    (records / "references").mkdir(parents=True)
    rows = [_row("KXXX", "a"), _row("KYYY", "b"), _row("KXXX", "c"), _row("KXXX", "d")]
    for stem in "abcd":
        for name in (f"{stem}_eval.json", f"{stem}_states.json", f"references/{stem}_reference_eval.json"):
            (records / name).write_text(stem, encoding="utf-8")
    summary = {"split": "test", "results": rows}
    # the cut summary is executor_records.summary_of's (its own test); here only which rows it gets
    monkeypatch.setattr(runner, "summary_of", lambda summary, results: {**summary, "results": list(results)})
    cut = link_airport(records, summary, "KXXX", {"a", "b", "c"}, tmp_path / "out")      # d: outside the selection
    assert [row["eval_file"] for row in cut["results"]] == ["a_eval.json", "c_eval.json"]
    linked = sorted(str(path.relative_to(tmp_path / "out")) for path in (tmp_path / "out").rglob("*") if path.is_symlink())
    assert linked == ["a_eval.json", "a_states.json", "c_eval.json", "c_states.json",
                      "references/a_reference_eval.json", "references/c_reference_eval.json"]
    assert (tmp_path / "out" / "a_eval.json").resolve() == (records / "a_eval.json").resolve()
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["results"] == cut["results"]


def test_the_pass_rate_counts_every_flight_inside_the_selection_and_the_others_are_counted_apart():
    rows = [{"outcome": "landed"}, {"outcome": "no_solution"}, {"outcome": "landing_failed"}, {"outcome": "landed"}]
    results = [{"ade_m": 100.0, "fde_m": 10.0}, {"ade_m": 300.0, "fde_m": 30.0}, {"ade_m": 200.0, "fde_m": 20.0}]
    report = {"trajectories": [{"verdict": "pass"}, {"verdict": "fail"}, {"verdict": "pass"}]}
    result = block(rows, results, report, {"outside_fault": 2})
    assert (result["flights"], result["recorded"], result["pass_rate"]) == (4, 3, 0.5)
    assert result["left_out"] == {"outside_fault": 2}
    assert result["outcomes"] == {"landed": 2, "landing_failed": 1, "no_solution": 1}
    assert result["verdicts"] == {"fail": 1, "pass": 2}
    assert (result["ade_m"]["median"], result["fde_m"]["count"]) == (200.0, 3)
    assert block(rows[:1], [], {"trajectories": []}, {})["ade_m"] is None


def test_a_baseline_is_graded_again_with_its_wind_and_the_optimizer_without():
    assert grading_options({"schema": BASELINE_SCHEMA, "metar_root": "data/metar"}) == [
        "--metar-root", str(REPO_ROOT / "data/metar"), "--computed-speed-is-ground-speed"]
    assert grading_options({"schema": OPTIMIZER_READOUT_SCHEMA}) == []


def _readout(tmp_path, *, schema=BASELINE_SCHEMA, smoke=False):
    readout = tmp_path / "readout"
    (readout / "records").mkdir(parents=True)
    (readout / "config.json").write_text(json.dumps({"schema": schema, "smoke": smoke}), encoding="utf-8")
    rows = [{"flight_key": "a", "airport": "KXXX", "recorded": True, "side": "inside"},
            {"flight_key": "b", "airport": "KXXX", "recorded": False, "side": "inside"}]
    (readout / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    (readout / "records" / "summary.json").write_text(json.dumps({"results": [_row("KXXX", "a")]}), encoding="utf-8")
    return readout


@pytest.mark.parametrize(("change", "message"), [
    ({"schema": "ts-prior-free-generation-v6"}, "readout, not one of"),
    ({"smoke": True}, "is a smoke readout"),
    ({"rows": True}, "are not its summary's records"),
    ({"out": True}, "exists; records are written once"),
])
def test_the_runner_refuses_another_readout_a_smoke_readout_unmatched_records_and_an_existing_out(
    tmp_path, capsys, monkeypatch, change, message,
):
    import ts_transformer.experiments.rollout_records as runner

    monkeypatch.setattr(runner, "git_state", lambda: {"dirty": False})     # a clean tree: no --smoke needed

    readout = _readout(tmp_path, schema=change.get("schema", BASELINE_SCHEMA), smoke=change.get("smoke", False))
    if change.get("rows"):           # a recorded flight the summary has no record of
        (readout / "rows.jsonl").write_text((readout / "rows.jsonl").read_text().replace("false", "true"),
                                            encoding="utf-8")
    out = tmp_path / "out"
    if change.get("out"):
        out.mkdir()
    with pytest.raises(SystemExit):
        runner.main(["--readout", str(readout), "--out", str(out)])
    assert message in capsys.readouterr().err
    assert not (out / "records").exists()


def test_the_runner_records_only_the_flights_inside_the_selection_and_counts_the_others(tmp_path, monkeypatch):
    import ts_transformer.experiments.rollout_records as runner

    monkeypatch.setattr(runner, "git_state", lambda: {"dirty": False})
    # the cut summary and today's grading have their own tests; here only which flights reach them
    monkeypatch.setattr(runner, "summary_of", lambda summary, results: {**summary, "results": list(results)})
    monkeypatch.setattr(runner, "evaluate_records", lambda directory, options: {"trajectories": [{"verdict": "pass"}]})
    readout = tmp_path / "readout"
    (readout / "records" / "references").mkdir(parents=True)
    (readout / "config.json").write_text(json.dumps({
        "schema": BASELINE_SCHEMA, "smoke": False, "metar_root": "data/metar", "model": "patchtst", "split": "test",
        "written_utc": "t", "checkpoint": "c.pt", "like": "l"}), encoding="utf-8")
    rows = [{"flight_key": "a", "airport": "KXXX", "recorded": True, "side": "inside", "outcome": "landed"},
            {"flight_key": "b", "airport": "KXXX", "recorded": False, "side": "inside", "outcome": "no_solution"},
            {"flight_key": "c", "airport": "KXXX", "recorded": True, "side": "outside_outcome", "outcome": "landed"}]
    (readout / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    for stem in "ac":
        for name in (f"{stem}_eval.json", f"{stem}_states.json", f"references/{stem}_reference_eval.json"):
            (readout / "records" / name).write_text(stem, encoding="utf-8")
    results = [{**_row("KXXX", stem), "ade_m": 100.0, "fde_m": 10.0} for stem in "ac"]
    (readout / "records" / "summary.json").write_text(json.dumps({"split": "test", "results": results}),
                                                      encoding="utf-8")
    out = tmp_path / "out"
    assert runner.main(["--readout", str(readout), "--out", str(out)]) == 0
    block_ = json.loads((out / "records.json").read_text())["airports"]["KXXX"]
    assert (block_["flights"], block_["recorded"], block_["left_out"]) == (2, 1, {"outside_outcome": 1})
    assert block_["pass_rate"] == 0.5                    # b, inside and not recorded, does not pass
    assert not list((out / "records" / "KXXX").glob("c_*"))
