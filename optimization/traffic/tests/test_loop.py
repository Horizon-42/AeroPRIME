"""The M1 loop's control flow, on a scripted judge and a fake solver (no NLP, no data)."""

from types import SimpleNamespace

import numpy as np
import pytest

from optimization.scenario_solve import IafSearchFailed, SolveTime, timing
from optimization.traffic import loop, rules
from optimization.traffic.check import Check, Conflict

LOSS = dict(kind=rules.RADAR_OR_VERTICAL, required_m=5556.0, distance_m=4000.0, vertical_m=100.0, above=True,
            responsible=True, measure=rules.PAIR_DISTANCE, heights=True)


def _check(*conflicts):
    return Check(np.arange(0.0, 10.0), tuple(conflicts), 0)


def _run(monkeypatch, checks, *, fail_solve_at=None, max_rounds=5, baseline_error=None, fixed=None,
         recorded=("OTHER",), crash_at=None, solve_s=0.0):
    """Run the loop with ``checks`` as the judge's successive answers."""
    solves, solves_fixed = [], []

    def shortest(*_a, kind, **_k):
        if baseline_error:
            raise IafSearchFailed(baseline_error, (SolveTime(kind, "IAF", False, 2.0, 1.5),))
        return SimpleNamespace(pc="IAF", dense_times=[1.0, 2.0], decision_vector="x0", final_time=100.0,
                               attempts=(SolveTime(kind, "IAF", True, 1.0, 0.5),))



    def solve(pc, *_a, initial_guess, fixed_duration_s, extra_rows=None, **_k):
        import time
        time.sleep(solve_s)
        solves.append(initial_guess)
        solves_fixed.append(fixed_duration_s)
        if len(solves) == crash_at:
            raise RuntimeError("casadi native error")
        if len(solves) in (fail_solve_at if isinstance(fail_solve_at, set) else {fail_solve_at}):
            raise ValueError("collocation free-time optimization failed: Infeasible_Problem_Detected")
        return SimpleNamespace(pc=pc, dense_times=[1.0, 2.0], decision_vector=f"x{len(solves)}",
                               final_time=100.0 + len(solves))

    fake_ss = SimpleNamespace(
        iaf_setup=lambda scenario, root: ("target", ["IAF"], "aircraft", 60.0),
        shortest_iaf_solve=shortest, solve_iaf=solve, timing=timing, iaf_name=lambda pc: pc,
        IafSearchFailed=IafSearchFailed,
        iaf_result=lambda solve, *a, **k: SimpleNamespace(final_time_s=solve.final_time, simulator_states=[]),
    )
    window = SimpleNamespace(recorded=[SimpleNamespace(flight_key=key, lat_deg=np.array([35.0]), runway="09",
                                                       end_utc_s=100.0, liftoff_utc_s=10.0) for key in recorded],
                             flight_key="OWN", uncategorised_types=(), runways={}, runway="09", t0_utc_s=0.0,
                             rules=SimpleNamespace(threshold_clock_m=lambda _r: 0.0, speed_mps=70.0),
                             frame=SimpleNamespace(east_scale_error=lambda lats: 0.002))
    answers = iter(checks)
    monkeypatch.setattr(loop, "ss", fake_ss)
    monkeypatch.setattr(loop, "make_window", lambda *a, **k: window)
    monkeypatch.setattr(loop, "FlownTrack", SimpleNamespace(from_samples=lambda s: SimpleNamespace(lat_deg=np.array([35.0]))))
    monkeypatch.setattr(loop, "check", lambda w, f, *, step_s: next(answers))
    monkeypatch.setattr(loop, "extra_rows", lambda specs, *a, **k: specs)
    result, side, _solve = loop.fly_in_traffic(
        SimpleNamespace(), None, procedure_root="root", settings=loop.LoopSettings(max_rounds=max_rounds),
        max_duration=2000.0, rollout_dt_s=0.5, solve_options={},
        fixed_duration_s=fixed, warm=SimpleNamespace(pc="IAF", decision_vector="warm") if fixed else None)
    return result, side, (solves if fixed is None else (solves, solves_fixed))


def test_a_loss_removed_by_one_re_solve_is_separated(monkeypatch):
    result, side, solves = _run(monkeypatch, [_check(Conflict(5.0, 0, **LOSS)), _check()])
    assert side["outcome"] == loop.SEPARATED and len(side["rounds"]) == 2
    assert solves == ["x0"]                                         # warm-started from the baseline
    assert result.final_time_s == 101.0
    assert side["rounds"][0]["rows_next"][0]["family"] == "either"      # radar or vertical: no branch is chosen
    assert "branches" not in side


def test_a_loss_that_comes_back_asks_for_twice_its_margin(monkeypatch):
    loss = Conflict(5.0, 0, **LOSS)
    _result, side, solves = _run(monkeypatch, [_check(loss), _check(loss), _check()])
    assert side["outcome"] == loop.SEPARATED and len(solves) == 2
    bounds = [r["rows_next"][0]["bound"] for r in side["rounds"][:2]]
    assert bounds == pytest.approx([5556.0 * 1.01, 5556.0 * 1.02])


def test_a_moving_loss_is_unresolved_after_max_rounds(monkeypatch):
    checks = [_check(Conflict(float(t), 0, **LOSS)) for t in range(1, 5)]
    _result, side, solves = _run(monkeypatch, checks, max_rounds=2)
    assert side["outcome"] == loop.UNRESOLVED and len(solves) == 2 and len(side["rounds"]) == 3


def test_a_failed_re_solve_ends_the_window_with_the_kept_solve(monkeypatch):
    result, side, solves = _run(monkeypatch, [_check(Conflict(5.0, 0, **LOSS))], fail_solve_at=1)
    assert side["outcome"] == loop.SOLVE_FAILED and result.final_time_s == 100.0 and len(solves) == 1
    assert "Infeasible" in side["rounds"][0]["next_solve_error"]
    assert [(t["kind"], t["ok"]) for t in side["solves"]] == [("baseline", True), ("resolve", False)]


def test_a_failed_baseline_is_its_own_error(monkeypatch):
    with pytest.raises(loop.BaselineFailed, match="all 2 IAF") as failed:
        _run(monkeypatch, [], baseline_error="all 2 IAF(s) infeasible")
    assert failed.value.solves == [SolveTime("baseline", "IAF", False, 2.0, 1.5).to_json()]   # its time is kept


def test_an_aircraft_in_loss_at_the_start_gets_rows_only_after_its_first_free_instant(monkeypatch):
    at_start = [Conflict(t, 0, **LOSS) for t in (0.0, 1.0, 2.0)]
    assert loop.free_from(_check(*at_start), 1) == [3.0]
    assert loop.free_from(_check(Conflict(4.0, 0, **LOSS)), 1) == [0.0]
    _result, side, solves = _run(monkeypatch, [_check(*at_start)])
    assert side["outcome"] == loop.SEPARATED_AT_BASELINE and solves == []
    assert side["starts_in_loss"] == {"OTHER": 3.0}
    assert not any(loss[7] for loss in side["rounds"][0]["losses"])


def test_an_aircraft_in_loss_at_every_instant_is_null_in_the_sidecar(monkeypatch):
    import json
    always = [Conflict(float(t), 0, **LOSS) for t in range(10)]
    assert loop.free_from(_check(*always), 1) == [float("inf")]
    _result, side, solves = _run(monkeypatch, [_check(*always)])
    assert side["starts_in_loss"] == {"OTHER": None} and solves == []
    json.dumps(side, allow_nan=False)                       # the batch writes it so


def test_two_kinds_at_one_instant_both_get_rows_and_double_once_a_round(monkeypatch):
    trail = Conflict(5.0, 0, rules.IN_TRAIL, 5556.0, 4000.0, 100.0, True, True,
                     rules.PAIR_DISTANCE, False)
    wake = Conflict(5.0, 0, rules.AT_THRESHOLD, 9260.0, 4000.0, 100.0, True, True,
                    rules.CLOCK_GAP, False)
    _result, side, _solves = _run(monkeypatch, [_check(trail, wake), _check(trail, wake), _check()])
    first, second = side["rounds"][0]["rows_next"], side["rounds"][1]["rows_next"]
    assert sorted(r["family"] for r in first) == ["horizontal", "landing_after"]
    assert next(r["bound"] for r in first if r["family"] == "horizontal") == pytest.approx(5556.0 * 1.01)
    assert next(r["bound"] for r in second if r["family"] == "horizontal") == pytest.approx(5556.0 * 1.02)


def test_each_rounds_rows_take_the_family_of_their_kind(monkeypatch):
    vertical = dict(LOSS, distance_m=1000.0, vertical_m=250.0)
    trail = Conflict(7.0, 0, rules.IN_TRAIL, 5556.0, 4000.0, 100.0, True, True,
                     rules.PAIR_DISTANCE, False)
    _result, side, _solves = _run(monkeypatch, [_check(Conflict(5.0, 0, **vertical)), _check(trail), _check()])
    families = [sorted({r["family"] for r in rnd["rows_next"]}) for rnd in side["rounds"][:2]]
    assert families == [["either"], ["either", "horizontal"]]          # the rows accumulate


def test_at_a_fixed_time_the_baseline_is_warm_and_a_wake_loss_gets_no_row(monkeypatch):
    wake = Conflict(5.0, 0, rules.AT_THRESHOLD, 9260.0, 4000.0, 100.0, True, True,
                    rules.CLOCK_GAP, False)
    trail = Conflict(4.0, 0, rules.IN_TRAIL, 5556.0, 4000.0, 100.0, True, True,
                     rules.PAIR_DISTANCE, False)
    _result, side, (solves, fixed) = _run(monkeypatch, [_check(trail, wake), _check(wake)], fixed=300.0)
    assert solves == ["warm", "x1"] and fixed == [300.0, 300.0]       # warm baseline; every solve at the CTA
    assert [r["family"] for r in side["rounds"][0]["rows_next"]] == ["horizontal"]   # no landing_after row
    assert side["outcome"] == loop.WAKE_AT_FIXED_TIME
    rowed = {loss[2]: loss[7] for loss in side["rounds"][0]["losses"]}
    assert rowed == {rules.IN_TRAIL: True, rules.AT_THRESHOLD: False}


def test_the_window_time_holds_its_re_solves(monkeypatch):
    _result, side, _solves = _run(monkeypatch, [_check(Conflict(5.0, 0, **LOSS)), _check()], solve_s=0.05)
    resolve = [t for t in side["solves"] if t["kind"] == "resolve"]
    assert len(resolve) == 1 and resolve[0]["wallS"] >= 0.05 and side["windowWallS"] >= resolve[0]["wallS"]


def test_a_non_value_error_of_a_re_solve_propagates(monkeypatch):
    with pytest.raises(RuntimeError, match="casadi"):
        _run(monkeypatch, [_check(Conflict(5.0, 0, **LOSS)), _check()], crash_at=1)


def test_a_non_value_error_of_the_warm_slot_solve_propagates(monkeypatch):
    with pytest.raises(RuntimeError, match="casadi"):
        _run(monkeypatch, [_check()], fixed=300.0, crash_at=1)


def test_the_window_keeps_the_solve_with_the_fewest_counted_losses(monkeypatch):
    """MD14 (the user, 2026-10-06): a re-solve that makes it worse, then a failed re-solve — the record is the
    baseline (1 loss instant), not the last good solve (3)."""
    worse = [Conflict(float(t), 0, **LOSS) for t in (6.0, 7.0, 8.0)]
    result, side, _solves = _run(monkeypatch, [_check(Conflict(5.0, 0, **LOSS)), _check(*worse)], fail_solve_at={2, 3})
    assert side["outcome"] == loop.SOLVE_FAILED
    assert [r["counted_loss_instants"] for r in side["rounds"]] == [1, 3]
    assert [r["answered_loss_instants"] for r in side["rounds"]] == [1, 3]       # no MD10 exclusion here: equal
    assert side["kept_round"] == 0 and result.final_time_s == 100.0          # the baseline's record


def test_a_tie_keeps_the_earlier_solve(monkeypatch):
    same = Conflict(6.0, 0, **LOSS)
    result, side, _solves = _run(monkeypatch, [_check(Conflict(5.0, 0, **LOSS)), _check(same)], fail_solve_at={2, 3})
    assert side["kept_round"] == 0 and result.final_time_s == 100.0


def test_the_display_count_keeps_the_losses_md10_leaves_out_of_the_loop(monkeypatch):
    """A recorded aircraft in loss at the start (MD10): the loop does not count those instants, the census-like
    display count does — so "record N → first solve" compares like with like."""
    at_start = [Conflict(t, 0, **LOSS) for t in (0.0, 1.0)]
    _r, side, _s = _run(monkeypatch, [_check(*at_start), _check()])
    first = side["rounds"][0]
    assert first["answered_loss_instants"] == 2 and first["counted_loss_instants"] < 2


def test_a_release_the_record_decided_before_the_solve_gets_no_row_and_ends_the_window(monkeypatch):
    """A flown release (M2) whose roll start is before the window's start (lift-off at 10 s: 22 s before it) gets no row
    (`rows.row_spec` None): the window ends ``decided_before_solve`` with no re-solve, the loss counted."""
    release = Conflict(5.0, 0, **{**LOSS, "kind": rules.DEPARTURE_ARRIVAL, "measure": rules.RELEASE, "heights": False})
    _result, side, solves = _run(monkeypatch, [_check(release)])
    assert side["outcome"] == loop.DECIDED_BEFORE_SOLVE and solves == []
    assert side["rounds"][0]["counted_loss_instants"] == 1
