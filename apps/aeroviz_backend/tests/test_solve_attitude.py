"""The attitude a Solve answer draws its commanded aircraft in (`docs/apps/frontend/38-solve-view.md` §3, O7): the two-tier
answer joins the observed flight's attitude before the executor's first state to the executor's after it; the optimizer's
reads the bank and load factor its actuators reached."""

from __future__ import annotations

import math
from types import SimpleNamespace as Stand

import numpy as np
import pytest

import aeroviz_backend.autopilot_segment  # noqa: F401 — puts `ts_transformer` (under learning/) on the path
from aeroviz_backend.solve import optimizer_job
from aeroviz_backend.solve.engine import Edit, Line
from aircraft.aircraft_sets import A320
from traffic_scene.grid import OBSERVATION_S
from traffic_windows.motion import Move

STEP_S, INTERVAL_S, GIVEN, FIRST_ROW = 2.0, 4.0, 2, 7
#: the rows before the executor's first state: the observation, then the given rows of a taken-over aircraft
HEAD = int((OBSERVATION_S + GIVEN * INTERVAL_S) / STEP_S)


def flown_answer(observed_bank: bool) -> dict:
    line = Line.__new__(Line)
    line.context = Stand(words=Stand(spec=Stand(step_s=STEP_S)))
    line.cycle_s = 1.0
    geometry = Stand(frame=Stand(latlon_from_horizontal=lambda e, n: (n / 1e5, e / 1e5)), candidates=[Stand(ident="23R")])
    window = Stand(scene=Stand(geometry=geometry, interval_s=INTERVAL_S))
    record = Stand(key="KRDU:DAL1_23R_abc123_20260508T093339Z", first_step_s=1000.0)
    states = np.zeros((HEAD + 4, 6))                    # the loop's rows: one more than the drawn track's end
    states[:, 0] = 10.0 * np.arange(HEAD + 4)
    result = Stand(words=np.full((6, 5), -1), loss=None, given=GIVEN, states=states, crossing=None, outcome="landed",
                   go_arounds=0)
    block = {"firstRow": FIRST_ROW, "flownFromRow": HEAD,
             "track": {"rows": 3, "latDeg": [0.1, 0.2, 0.3], "lonDeg": [0.4, 0.5, 0.6], "heightMslM": [900.0, 800.0, 700.0]},
             "attitude": {"headingDeg": [200.0, 201.0, 202.0], "pathAngleDeg": [-3.0, -3.0, -3.0],
                          "bankRightDeg": [5.0, 6.0, 7.0], "attackDeg": [4.0, 4.0, 4.0]}}
    rows = np.arange(60, dtype=float)                   # the observed flight's signal rows, each value its row
    observed = {"headingDeg": 100.0 + rows, "pathAngleDeg": -0.1 * rows,
                "bankRightDeg": -rows if observed_bank else None, "attackDeg": 0.5 * rows if observed_bank else None}
    return line._flown(window, record, result, block, observed, Edit(Move(turn_deg=10.0)))


def test_the_observed_rows_take_the_observed_attitude_at_their_signal_rows_turned_by_the_edit():
    answer = flown_answer(observed_bank=True)
    attitude, signal = answer["attitude"], FIRST_ROW + np.arange(HEAD)
    assert len(answer["times"]) == len(answer["latDeg"]) == HEAD + 3
    assert all(len(values) == HEAD + 3 for values in attitude.values())
    assert attitude["headingDeg"][:HEAD] == pytest.approx(list(100.0 + signal + 10.0))
    assert attitude["bankRightDeg"][:HEAD] == pytest.approx(list(-signal))
    assert attitude["pathAngleDeg"][:HEAD] == pytest.approx(list(-0.1 * signal))
    assert attitude["headingDeg"][HEAD:] == [200.0, 201.0, 202.0]
    assert attitude["bankRightDeg"][HEAD:] == [5.0, 6.0, 7.0]
    assert answer["times"][0] == 1000.0 - OBSERVATION_S
    assert answer["startUtc"] == answer["times"][HEAD] == 1000.0 + GIVEN * INTERVAL_S
    assert answer["lonDeg"][HEAD - 1:] == pytest.approx([(HEAD - 1) * 10.0 / 1e5, 0.4, 0.5, 0.6])


def test_a_flight_with_no_airframe_on_record_is_drawn_without_bank_or_attack():
    attitude = flown_answer(observed_bank=False)["attitude"]
    assert attitude["bankRightDeg"] is None and attitude["attackDeg"] is None
    assert len(attitude["headingDeg"]) == HEAD + 3


def test_the_optimizer_draws_the_bank_and_load_factor_its_actuators_reached():
    states = [Stand(lat=35.9, lon=-78.8, alt=1000.0, V=80.0, psi=0.0, gamma=-0.05, m=60_000.0)] * 2
    controls = [{"thrust_fraction": 0.3, "bank_rad": -0.2, "load_factor": 1.1},
                {"thrust_fraction": 0.3, "bank_rad": 0.1, "load_factor": 1.0}]
    attitude = optimizer_job.drawn_attitude(states, controls, A320)
    assert attitude["headingDeg"] == [90.0, 90.0]                   # ψ 0 is east
    assert attitude["bankRightDeg"] == pytest.approx([math.degrees(0.2), -math.degrees(0.1)], abs=0.01)
    assert attitude["pathAngleDeg"] == pytest.approx([math.degrees(-0.05)] * 2, abs=0.01)
    assert attitude["attackDeg"][0] > attitude["attackDeg"][1]      # more lift asked: a higher reading
    with pytest.raises(ValueError, match="1 controls for 2 states"):
        optimizer_job.drawn_attitude(states, controls[:1], A320)


def test_each_flown_aircraft_is_drawn_with_its_own_scenarios_airframe(monkeypatch):
    """A1 (2026-11-04): every aircraft of All in traffic was drawn with the LAST built scenario's airframe."""
    drawn_with = []
    monkeypatch.setattr(optimizer_job, "drawn_attitude", lambda states, controls, airframe: drawn_with.append(airframe))
    monkeypatch.setattr(optimizer_job, "landing", lambda evaluation, contexts: ("landed", ("23R", 10.0)))
    states = [Stand(t=0.0, lat=35.0, lon=-78.0, alt=900.0)]
    answers = [optimizer_job.aircraft_answer(
        {"key": key, "trained": True, "free": False},
        Stand(dynamics=lambda _why, airframe=airframe: (airframe,)),
        Stand(simulator_states=states, evaluation={"controls": [{}]}),
        callsign=key, t0_utc=100.0, check=None, key_of=str, contexts={}) for key, airframe in (("a", "A320"), ("b", "E75L"))]
    assert drawn_with == ["A320", "E75L"]
    assert [answer["landing"] for answer in answers] == [{"runway": "23R", "utc": 110.0}] * 2
