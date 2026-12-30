"""The traffic batch's record plumbing: the sidecar beside each solved record, resume, the sweep, the readout."""

import json

from aerodynamic_model.common import GeodeticState, LoadFactorControl
from aerodynamic_model.rollout import RolloutSample
from aircraft.aero_params import aero_params_for_aircraft
from aircraft.aircraft_sets import A320

from evaluation import record_writer
from flight_scenarios import FlightScenario
from scenario_batch import run_batch
from scenario_replay import ScenarioOptimization
from traffic import M1_MODE
from traffic.block import BLOCK_RECORD_SCHEMA
from traffic.loop import TRAFFIC_RECORD_SCHEMA
from traffic.readout import readout

SUFFIX = "_traffic.json"
#: What an M1 run stamped that the readout reads: the records' schema (M1 is archived; its records are still read).
M1_CONFIG = {"traffic": {"schema": TRAFFIC_RECORD_SCHEMA}}
TARGET = GeodeticState(35.59, -78.49, 500.0, 80.0, 1.5, -0.05, A320.landing_mass)
SOLVES = []


def _scenario(flight_id):
    initial = GeodeticState(35.6, -78.5, 2000.0, 130.0, 1.5, -0.05, A320.mass.max_takeoff_kg)
    return FlightScenario(initial, A320, aero_params_for_aircraft(A320), {
        "id": flight_id, "icao24": "ad7f04", "landing_time_utc": "2026-06-18T21:37:36Z", "arr_airport": "KRDU",
        "runway": "05L", "target_source": "runway_threshold", "window_s": 15.0,
        "flight_key": f"{flight_id}_05L_ad7f04_20260618T213736Z"}, TARGET)


def _worker(payload):
    index, scenario, _params = payload
    SOLVES.append(scenario.source["id"])
    control = LoadFactorControl(thrust=1.0e5, bank_rad=0.0, load_factor=1.0)
    rollout = [RolloutSample(0.0, scenario.initial, control, 0), RolloutSample(10.0, TARGET, control, 0)]
    result = ScenarioOptimization(scenario.source, 10.0, [], [],
                                  evaluation=record_writer.evaluation_record(scenario.initial, TARGET, rollout,
                                                                             scenario.source, subject="optimized"))
    record = result.to_dict()
    record["sidecar"] = {"outcome": "separated", "rounds": [
        {"final_time_s": 100.0, "losses": [[1.0, "X", "in_trail", 5556.0, 4000.0, 0.0, True, True]],
         "background_losses": 1},
        {"final_time_s": 112.5, "losses": [], "background_losses": 0}],
        "starts_in_loss": {}, "uncategorised_types": ["ZZZZ"], "runways_without_faf": ["32"],
        "frame_east_error_max": 0.003,
        "solves": [{"kind": "baseline", "iaf": "IAF", "ok": False, "wallS": 4.0, "cpuS": 3.5},
                   {"kind": "baseline", "iaf": "IAF2", "ok": True, "wallS": 2.0, "cpuS": 1.5},
                   {"kind": "resolve", "iaf": "IAF2", "ok": True, "wallS": 1.0, "cpuS": 0.5, "round": 0}],
        "windowWallS": 8.0, "windowCpuS": 6.0, "kept_round": 1}
    evaluation = dict(result.evaluation)
    evaluation["states"] = []
    return (index, scenario.source["id"], record, evaluation, None)


def _run(tmp_path, scenarios, resume):
    return run_batch(scenarios, output_dir=tmp_path, worker=_worker, params={}, optimization_config=M1_CONFIG,
                     mode=M1_MODE, progress="", jobs=1, scenarios_label=None, references_dir=None,
                     resume=resume, sidecar_suffix=SUFFIX)


def test_the_sidecar_is_written_beside_the_record_and_resume_needs_it(tmp_path):
    SOLVES.clear()
    _run(tmp_path, [_scenario("AFR074")], resume=False)
    states = next(tmp_path.glob("*_states.json"))
    sidecar = tmp_path / states.name.replace("_states.json", SUFFIX)
    assert "sidecar" not in json.loads(states.read_text())
    assert json.loads(sidecar.read_text())["outcome"] == "separated"
    _run(tmp_path, [_scenario("AFR074")], resume=True)
    assert SOLVES == ["AFR074"]                                  # complete with its sidecar: resumed
    sidecar.unlink()
    _run(tmp_path, [_scenario("AFR074")], resume=True)
    assert SOLVES == ["AFR074", "AFR074"]                        # its sidecar gone: solved again


def test_the_sweep_removes_an_orphan_sidecar_and_the_readout_counts_the_roster(tmp_path):
    (tmp_path / f"OLD_05L{SUFFIX}").write_text("{}")
    _run(tmp_path, [_scenario("AFR074"), _scenario("BAW1")], resume=False)
    assert not (tmp_path / f"OLD_05L{SUFFIX}").exists()
    found = readout(tmp_path)
    assert found["windows"] == 2 and found["outcomes"] == {"separated": 2}
    assert found["re_solves"] == {1: 2}
    assert found["landing_time_change_s"]["median"] == 12.5
    assert found["windows_with_a_counted_loss"] == {"baseline": 2, "final": 0}
    assert found["uncategorised_types"] == ["ZZZZ"] and found["background_losses_at_baseline"] == 2
    assert found["runways_without_a_coded_final"] == ["32"]
    timing = found["timing"]                                   # every scenario's timed solves (design §8.5)
    assert timing["scenarios"] == 2 and timing["solves_per_scenario"] == {3: 2} and timing["failed_solve_attempts"] == 2
    assert timing["solve_wall_s"]["mean"] == 7.0 and timing["solve_cpu_s"]["median"] == 5.5
    assert timing["by_kind"]["baseline"] == {"solves": 4, "failed": 2, "wallS": 12.0, "cpuS": 10.0}
    assert timing["solved_window_wall_s"]["max"] == 8.0 and timing["unsolved_scenarios_solve_wall_s"] == {"n": 0}


def test_the_m2_readout_counts_blocks(tmp_path):
    import json
    from traffic.readout import blocks_readout
    from traffic import M2_MODE
    none = {"answered": 0, "not_answered": 0, "background": 0}
    (tmp_path / "summary.json").write_text(json.dumps({
        "mode": M2_MODE, "optimization_config": {"traffic": {"schema": BLOCK_RECORD_SCHEMA}}, "results": [], "blocks": [{
        "label": "block_00", "aircraft": 4, "scheduled": 3, "skipped_no_dynamics": 2,
        "slots": [{"flight_key": "A", "delay_s": 0.0}, {"flight_key": "B", "delay_s": 80.0},
                  {"flight_key": "D", "delay_s": 0.0}],
        "outcomes": {"A": "separated_at_baseline", "B": "separated", "D": "solve_failed",
                     "C": "BaselineFailed: ETA solve: x"},
        "final_losses": {"A": dict(none, answered=3), "B": dict(none, not_answered=1)}},
        {"label": "block_01", "aircraft": 2, "scheduled": 0, "eta_failed": 0, "slot_failed": 0, "error": "x",
         "skipped_no_dynamics": 1}]}))
    found = blocks_readout(tmp_path)
    assert found["aircraft"] == 4 and found["scheduled"] == 3 and found["failed_blocks"] == ["block_01"]
    assert found["skipped_no_dynamics"] == 3                       # every block's, a failed one's too
    assert found["delay_s"] == {"median": 0.0, "max": 80.0, "delayed_over_60s": 1}
    assert found["outcomes"] == {"separated_at_baseline": 1, "separated": 1, "solve_failed_undelayed": 1,
                                 "eta_failed": 1}
    assert found["flown_aircraft_with_a_loss_left_after_the_block"] == {"answered": 1, "not_answered": 1}



def test_a_failing_block_gives_each_aircraft_a_failed_record(monkeypatch):
    import traffic_optimization as to

    def boom(*_a, **_k):
        raise RuntimeError("casadi")
    monkeypatch.setattr(to, "fly_block", boom)
    label, flown, summary = to._fly_one_block(("block_03", [_scenario("AAA1"), _scenario("BBB2")], None, {
        "procedure_root": "r", "settings": {}, "max_duration": 1.0, "rollout_dt_s": 0.5, "solve_options": {}}))
    assert [f[3] for f in flown] == ["block failed: RuntimeError: casadi"] * 2 and summary["error"] == "RuntimeError: casadi"
    assert all(f[1]["sidecar"]["solves"] is None for f in flown)     # its solve times are lost: untimed, not 0 s
    # the shape of fly_block's summary, so every reader of `blocks` reads a failed block too
    from traffic import block
    _flown, ok = block.fly_block([], to.Traffic("KRDU", (), {}), procedure_root="r", settings=block.LoopSettings(),
                                 max_duration=1.0, rollout_dt_s=0.5, solve_options={})
    assert set(ok) <= set(summary) and summary["slots"] == [] and summary["final_losses"] == {}



def test_the_readout_refuses_a_summary_of_another_mode(tmp_path):
    import pytest
    from traffic.readout import blocks_readout
    (tmp_path / "summary.json").write_text(json.dumps({"mode": M1_MODE}))
    with pytest.raises(ValueError, match="not an M2 run"):
        blocks_readout(tmp_path)


def test_the_readouts_refuse_records_of_the_retired_schemas_by_name(tmp_path):
    """v3 records were judged under the deleted VISUAL reading (2026-11-01): never counted under an IFR label."""
    import pytest
    from traffic import M2_MODE
    from traffic.readout import blocks_readout
    (tmp_path / "summary.json").write_text(json.dumps({
        "mode": M1_MODE, "optimization_config": {"traffic": {"schema": "optimization-traffic-v3"}}, "results": []}))
    with pytest.raises(ValueError, match="'optimization-traffic-v3'"):
        readout(tmp_path)
    (tmp_path / "summary.json").write_text(json.dumps({
        "mode": M2_MODE, "optimization_config": {"traffic": {"schema": "optimization-traffic-block-v3"}}, "blocks": []}))
    with pytest.raises(ValueError, match="'optimization-traffic-block-v3'"):
        blocks_readout(tmp_path)


def test_the_readout_times_failed_scenarios_from_their_failed_sidecars_and_counts_untimed_ones_apart(tmp_path):
    from traffic.loop import failed_sidecar
    from traffic.readout import readout

    def worker(payload):
        index, scenario, _params = payload
        key = scenario.source["flight_key"]
        if scenario.source["id"] == "FAIL1":
            solves = [{"kind": "baseline", "iaf": "IAF", "ok": False, "wallS": 30.0, "cpuS": 29.0}]
            return (index, key, {"sidecar": failed_sidecar(key, "BaselineFailed: x", solves)}, None, "BaselineFailed: x")
        if scenario.source["id"] == "LOST1":
            return (index, key, {"sidecar": failed_sidecar(key, "RuntimeError: y", None)}, None, "RuntimeError: y")
        return _worker(payload)

    run_batch([_scenario("OK1"), _scenario("FAIL1"), _scenario("LOST1")], output_dir=tmp_path, worker=worker,
              params={}, optimization_config=M1_CONFIG, mode=M1_MODE, progress="", jobs=1, scenarios_label=None,
              references_dir=None, resume=False, sidecar_suffix=SUFFIX)
    assert len(list(tmp_path.glob("*" + SUFFIX))) == 3
    timing = readout(tmp_path)["timing"]
    assert timing["scenarios"] == 3 and timing["untimed_scenarios"] == ["LOST1_05L_ad7f04_20260618T213736Z"]
    assert timing["unsolved_scenarios_solve_wall_s"] == {"n": 1, "mean": 30.0, "median": 30.0, "p95": 30.0, "max": 30.0}
    assert timing["solve_wall_s"]["n"] == 2                       # the solved one and the timed failure, not the lost one


def _fixed_set(tmp_path, kinds=("real", "B")):
    """A fixed window set's file of two windows of KRDU (one of each of ``kinds``)."""
    from traffic_windows.record import FIXED_WINDOWS_SCHEMA, WindowRecord
    windows = [{"place": place, "window": WindowRecord(
        f"KRDU:{name}", 1000.0, 300.0, (f"KRDU:{name}",), (0.0,), kind, (0,),
        {} if kind == "real" else {"moved": [], "start_move": {"turn_deg": 1.0, "height_m": 0.0, "speed_scale": 1.0}},
    ).to_json()} for place, (name, kind) in enumerate(zip(("AAA1", "BBB2"), kinds))]
    path = tmp_path / "set" / "augmented.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"schema": FIXED_WINDOWS_SCHEMA, "list": "augmented", "split": "test",
                                "row_interval_s": 4.0, "instructions": str(tmp_path), "seed": 1, "windows": windows}))
    return path


def _fixed_run(monkeypatch, out, path, flown, max_iterations=10):
    """Drive the fixed mode's ``_run_fixed`` on ``path`` (fake roster, scene and block worker; threads); ``flown``
    collects the labels the worker flew."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import traffic_optimization as to
    from traffic.loop import LoopSettings
    from traffic_windows.record import WindowRecord, read_fixed_windows
    monkeypatch.setattr(to, "layer_split", lambda instructions, split, interval_s, root: (
        SimpleNamespace(signals={}, step_s=interval_s), {"KRDU": {}}))
    monkeypatch.setattr(to, "rebuilt", lambda split, record: record)
    monkeypatch.setattr(to, "optimizer_window", lambda window, signals, targets, **kw: SimpleNamespace(
        record=WindowRecord.from_json(window), label=window["anchor"].partition(":")[2],
        scenarios=[_scenario(window["anchor"].partition(":")[2])], traffic=None))
    monkeypatch.setattr(to, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(to, "limit_solver_threads", lambda: None)

    def block(payload):
        label, scenarios = payload[0], payload[1]
        flown.append(label)
        _i, _key, record, evaluation, _e = _worker((0, scenarios[0], {}))
        return label, [(scenarios[0], record, evaluation, None)], {
            "aircraft": 1, "scheduled": 1, "eta_failed": 0, "slot_failed": 0, "slots": [],
            "outcomes": {label: "separated"}, "final_losses": {}}
    monkeypatch.setattr(to, "_fly_one_block", block)
    args = SimpleNamespace(output_dir=str(out), procedure_root="root", max_duration=2000.0,
                           rollout_dt=0.5, max_iterations=max_iterations, jobs=2, joint=False)
    header, items = read_fixed_windows(path)
    config = {"traffic": {"schema": BLOCK_RECORD_SCHEMA}, "max_iterations": max_iterations}
    to._run_fixed(args, LoopSettings(step_s=4.0), config, header, items)


def test_a_fixed_run_writes_each_window_apart_and_resumes_only_the_windows_not_done(monkeypatch, tmp_path):
    """The fixed mode: each window in its own directory, marked done last; a rerun flies only the windows not done (a
    window cut off is flown again whole); other settings and a used directory without a run file are refused; the
    readout counts every window by kind and span."""
    import pytest
    import traffic_optimization as to
    from traffic.readout import fixed_readout
    path, out, flown = _fixed_set(tmp_path), tmp_path / "out", []
    _fixed_run(monkeypatch, out, path, flown)
    assert sorted(flown) == ["AAA1", "BBB2"]
    for place in (0, 1):
        directory = to.fixed_window_dir(out, place)
        assert (directory / to.FIXED_DONE_FILE).exists() and len(list(directory.glob("*" + SUFFIX))) == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["fixed_windows"] == 2 and [w["place"] for w in summary["windows"]] == [0, 1]
    found = fixed_readout(out)
    assert json.loads((out / to.FIXED_READOUT_FILE).read_text()) == found
    assert found["windows"] == 2 and found["all"]["outcomes"] == {"separated": 2}
    assert sorted(found["by_kind_and_span"]) == ["B L300", "real L300"] and found["timing"]["scenarios"] == 2
    assert found["all"]["anchor_not_flown"] == 0
    # a stop cut window 1 off before its mark: the rerun flies it alone, from an empty directory
    (to.fixed_window_dir(out, 1) / to.FIXED_DONE_FILE).unlink()
    (to.fixed_window_dir(out, 1) / "left_over.json").write_text("{}")
    flown.clear()
    _fixed_run(monkeypatch, out, path, flown)
    assert flown == ["BBB2"] and not (to.fixed_window_dir(out, 1) / "left_over.json").exists()
    with pytest.raises(SystemExit, match="other settings"):
        _fixed_run(monkeypatch, out, path, flown, max_iterations=11)
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "x").write_text("")
    with pytest.raises(SystemExit, match="new directory"):
        _fixed_run(monkeypatch, tmp_path / "used", path, flown)


def test_the_fixed_mode_refuses_a_set_of_the_test_days(monkeypatch, tmp_path, capsys):
    """A set of the test days is read by the read mode alone, with --test (it claims the read), before any window is rebuilt."""
    import sys
    import pytest
    import traffic_optimization as to
    monkeypatch.setattr(to, "layer_split", lambda *a: pytest.fail("a split was read"))
    monkeypatch.setattr(sys, "argv", ["traffic_optimization.py", "fixed", "--output-dir", str(tmp_path / "out"),
                                      "--fixed-windows", str(_fixed_set(tmp_path))])
    with pytest.raises(SystemExit):
        to.main()
    assert "the read mode reads it with --test" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_the_sample_is_seeded_bounded_per_group_and_never_commands_a_flight_twice():
    import traffic_optimization as to
    from traffic_windows.record import WindowRecord

    def rec(anchor, others=(), span=300.0, airport="KXXX"):
        keys = (f"{airport}:{anchor}", *(f"{airport}:{o}" for o in others))
        return WindowRecord(keys[0], 1000.0, span, keys, (0.0,) * len(keys), "real", (0,) * len(keys))
    records = [rec("A", ("B",)), rec("B", ("C",)), rec("C"), rec("D"), rec("E", span=600.0), rec("F", airport="KYYY")]
    sample = to.sample_windows(records, per_group=2, seed=3)
    assert sample == to.sample_windows(records, per_group=2, seed=3)
    flown = [k for r in sample for k in r.commanded]
    assert len(flown) == len(set(flown))
    groups = [(r.airport, r.span_s) for r in sample]
    assert all(groups.count(g) <= 2 for g in groups) and {("KXXX", 600.0), ("KYYY", 300.0)} <= set(groups)
