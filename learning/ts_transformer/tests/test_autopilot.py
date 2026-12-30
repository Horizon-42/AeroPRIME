"""The executor (`autopilot/`, design docs/learning/ts_transformer/two_tier/design/vocabulary.md §5): conventions, words in force, the one-cycle
plant and the exact inverse, the laws, the judge and the replay, on synthetic states of a real airframe. (The tests of
the instruction-v3 executor are archived with it.)"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aircraft.aero_params import aero_params_for_aircraft
from judge.speed_gate import SPEED_GATE_UPPER_ADDITIVE_MS
from flight_scenarios.scenario import aircraft_for_code
from executor import inverse
from executor.inputs import FlightInputs
from labeller.flights import frame_params
from executor.frame import ALT, GAMMA, LAT, LON, MASS, PSI, SPEED as STATE_SPEED, AirportCharts
from executor.executor import config_of, cpp, read_rows
from executor.sentence import Sentences
from vocabulary.records import Instruction
from vocabulary.words import (
    ALTITUDE,
    ANGLE,
    COLUMNS,
    HEADING,
    RUNWAY,
    RUNWAY_GO_AROUND,
    SPEED,
    UNCHANGED,
    Words,
    compass_from_math_rad,
    math_rad_from_compass,
    wrap180 as np_wrap180,
)
from ts_transformer.repo_layout import REPO_ROOT
from ts_transformer.tests.support import (
    TEST_DA_M, TEST_GLIDEPATH_DEG, TEST_RUNWAY_WIDTH_M, TEST_TCH_M, TEST_VERTICAL_PATH, fly_legs, instruction_airport,
    instruction_flight, instruction_spec as spec, raised_airport, with_evaluation, with_vertical_path,
)

F64 = torch.float64
CPU = torch.device("cpu")


# ---- conventions
def test_the_state_reads_as_the_words_read_a_flight():
    geometry = instruction_airport()
    state = np.array([[[35.1, -78.3, 900.0, 100.0, math.radians(45.0), math.radians(-3.0), 60000.0]]])
    k = read_rows(state, AirportCharts.of([geometry], dtype=F64, device=CPU))
    assert float(k.track_deg) == pytest.approx(45.0) and float(k.height_m) == 900.0
    assert float(k.ground_speed_mps) == pytest.approx(100.0 * math.cos(math.radians(3.0)))
    psi = np.linspace(-7.0, 7.0, 101)                                  # the track: compass degrees, as the words read
    rows = np.repeat(state, 101, axis=1)
    rows[0, :, PSI] = psi
    track = read_rows(rows, AirportCharts.of([geometry], dtype=F64, device=CPU)).track_deg[0].numpy()
    assert np_wrap180(track - compass_from_math_rad(psi)) == pytest.approx(0.0, abs=1e-9)


# ---- words in force
def _grid():
    words = Words(spec())
    grid = np.full((6, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    grid[0] = [0, words.heading_index(180.0), words.altitude_index(1200.0), 0, words.speed_index(100.0)]
    grid[2, HEADING] = words.heading_index(90.0)            # issued at t = 4 s
    grid[3, ALTITUDE] = words.altitude_no_level_off         # issued at t = 6 s
    grid[3, ANGLE] = 3
    grid[4, RUNWAY] = RUNWAY_GO_AROUND                      # t = 8 s
    grid[5, RUNWAY] = 1                                     # t = 10 s: runway 1, which ends the go-around
    return grid


def test_each_word_takes_effect_when_it_is_said_and_stays_in_force():
    """§3.2: the runway in force R is the last candidate said, the go-around state G the runway column's last word being
    "go-around"; a heading word is its relative class (§3.3)."""
    one, words = spec(), Words(spec())
    sentences = Sentences([_grid()], words, step_s=2.0, device=CPU)
    at = [sentences.at(torch.tensor([float(t - t % 2)], dtype=F64)) for t in range(16)]
    relative = np.array([float(w.heading_rel_deg[0]) for w in at])
    assert (relative[:4] == 180.0).all() and (relative[4:] == 90.0).all()
    no_level_off = np.array([bool(w.no_level_off[0]) for w in at])
    assert not no_level_off[:6].any() and no_level_off[6:].all()
    assert float(at[0].level_m[0]) == 1200.0 and float(at[6].angle_deg[0]) == one.descent_angle_centres_deg[2]
    go_around = np.array([bool(w.go_around[0]) for w in at])
    assert not go_around[:8].any() and go_around[8:10].all() and not go_around[10:].any()
    assert [int(w.runway[0]) for w in at] == [0] * 10 + [1] * 6       # the go-around keeps R; the runway word sets it
    assert at[9].issued_step[0, RUNWAY] == 4 and at[10].issued_step[0, RUNWAY] == 5
    assert at[3].issued_step[0, HEADING] == 0 and at[4].issued_step[0, HEADING] == 2


def test_a_sentence_must_write_every_column_and_a_candidate_at_step_0():
    words = Words(spec())
    grid = _grid()
    grid[0, SPEED] = UNCHANGED
    with pytest.raises(ValueError, match="step 0 must write every column"):
        Sentences([grid], words, step_s=2.0, device=CPU)
    grid = _grid()
    grid[0, RUNWAY] = RUNWAY_GO_AROUND
    with pytest.raises(ValueError, match="a candidate in the runway column"):
        Sentences([grid], words, step_s=2.0, device=CPU)


def test_a_coarser_row_interval_holds_each_row_for_its_seconds():
    words = Words(spec())
    sentences = Sentences([_grid()], words, step_s=4.0, device=CPU)
    rows = [int(sentences.at(torch.tensor([float(t)], dtype=F64)).issued_step[0, HEADING]) for t in (0, 3.9, 8, 11.9)]
    assert rows == [0, 0, 2, 2]


def test_a_rebuilt_flight_must_be_the_one_the_signals_were_read_from(monkeypatch):
    from labeller import flights

    stored = instruction_flight(*fly_legs([(20, 0.0, 90.0, 0.0)], 90.0, 900.0, -3000.0, 0.0))
    rebuilt = {"signals": stored}
    monkeypatch.setattr(flights, "signals_from_series", lambda series, geometry: rebuilt["signals"])
    flights.require_same_flight(object(), stored, instruction_airport())
    for change, message in ((dict(typecode="B738"), "typecode"), (dict(runway="27"), "runway"),
                            (dict(altitude_m=stored.altitude_m + 0.01), "altitude_m")):
        rebuilt["signals"] = replace(stored, **change)
        with pytest.raises(ValueError, match=message):
            flights.require_same_flight(object(), stored, instruction_airport())


def test_a_flight_is_rebuilt_without_reading_its_manifests_bytes(monkeypatch, tmp_path):
    """D21 (vocabulary §7.2 #4): a rebuilt flight is the stored one row for row, whatever bytes its manifest has now;
    a build configuration other than the recorded one is refused before anything is read."""
    import json

    from labeller import flights
    from ts_transformer.data.series_settings import SeriesSettings

    stored = instruction_flight(*fly_legs([(20, 0.0, 90.0, 0.0)], 90.0, 900.0, -3000.0, 0.0), dataset_id="KXXX:a")
    (tmp_path / "signals.json").write_text(json.dumps({
        "config": {**SeriesSettings().record(), "seq_len": 30},
        "sources": [{"airport": "KXXX", "arrival_manifest_sha256": "0" * 64}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="the build configuration moved"):
        flights.rebuild_series(tmp_path, [stored])
    (tmp_path / "signals.json").write_text(json.dumps({
        "config": SeriesSettings().record(), "sources": [{"airport": "KXXX", "arrival_manifest_sha256": "0" * 64}]}),
        encoding="utf-8")
    monkeypatch.setattr(flights, "load_candidates", lambda directory: {"KXXX": instruction_airport()})
    roots = []
    monkeypatch.setattr(flights, "arrival_manifest_path", lambda airport, root: roots.append(root) or tmp_path / "moved.json")
    monkeypatch.setattr(flights, "load_flight_dicts", lambda manifests, **kwargs: [])
    series = SimpleNamespace(dataset_id="KXXX:a")
    monkeypatch.setattr(flights, "build_series", lambda flights_, config, row_start: ([series], None))
    checked = []
    monkeypatch.setattr(flights, "require_same_flight", lambda s, signals, geometry: checked.append(signals.dataset_id))
    assert flights.rebuild_series(tmp_path, [stored]) == [series] and checked == ["KXXX:a"]
    assert roots == [flights.HARVEST_ROOT]                    # no held-out artefact: the live root
    record = json.loads((tmp_path / "signals.json").read_text(encoding="utf-8"))
    record["test_opening"] = {"source": "v", "held_out": {"airport": "KXXX", "harvest_root": "held_root", "deal": {}}}
    (tmp_path / "signals.json").write_text(json.dumps(record), encoding="utf-8")
    flights.rebuild_series(tmp_path, [stored])
    assert roots[-1] == REPO_ROOT / "held_root"                  # a held-out airport's test artefact: its own root


# ---- the plant and the inverse
def _a320(states: list[list[float]]) -> tuple[FlightInputs, AirportCharts]:
    aircraft = aircraft_for_code("A320")
    aero = aero_params_for_aircraft(aircraft)
    rows = len(states)
    inputs = FlightInputs(
        initial_state=torch.tensor(states, dtype=F64),
        aero_params=torch.tensor([[aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall]] * rows,
                                 dtype=F64),
        frame_params=torch.tensor([[35.0, -78.0, 100.0, 0.0]] * rows, dtype=F64),
        max_thrust_n=torch.full((rows,), float(aircraft.engine.max_thrust_total_n), dtype=F64),
        bypass_ratio=torch.full((rows,), math.nan, dtype=F64),
    )
    return inputs, AirportCharts.of([instruction_airport()] * rows, dtype=F64, device=CPU)


def _state(track_deg: float, gamma_deg: float, speed: float = 100.0, height: float = 1500.0) -> list[float]:
    return [35.05, -78.05, height, speed, math.radians(90.0 - track_deg), math.radians(gamma_deg), 62000.0]


#: The C++ executor's parts one at a time (`cpp/bindings/module.cpp`, ``detail``).
DETAIL = cpp.detail


def _config(params, vocabulary=None) -> "cpp.Config":
    return config_of(params, Words(spec() if vocabulary is None else vocabulary))


def _words_now(*, runway=0, go_around=False, heading_rel_deg=0.0, speed_mps=math.nan, unspecified=False,
               issued_step=(0, 0, 0, 0, 0)) -> "cpp.WordsNow":
    """One flight's words in force: the given columns, level flight with no level word otherwise."""
    return cpp.WordsNow(runway=runway, go_around=go_around, heading_rel_deg=heading_rel_deg, level_m=math.nan,
                        no_level_off=False, angle_class=0, angle_deg=0.0, speed_mps=speed_mps, unspecified=unspecified,
                        issued_step=issued_step)


def _kin(inputs: FlightInputs, charts: AirportCharts, i: int) -> "cpp.detail.Kin":
    """Flight ``i``'s state as the laws read it."""
    return DETAIL.read_state(inputs.initial_state[i].tolist(), [float(charts.lat0_deg[i]), float(charts.lon0_deg[i]),
                                                                float(charts.m_per_deg_lon[i]),
                                                                float(charts.elevation_m[i])])


def test_a_dead_beat_command_from_the_plants_actuators_reaches_its_value():
    """§4.2–§4.3 (T1, T2): a dead-beat command steered from the plant's actuators brings each actuator to its wanted value
    at the cycle's end, within the plant's RK4 (0.5 s steps) against the exact lag law."""
    params = _params()
    inputs, _ = _a320([_state(45.0, -3.0, 75.0, 900.0)])
    decay = DETAIL.decays(_config(params))
    rng = np.random.default_rng(3)
    state, actual = inputs.initial_state[0].tolist(), [0.3, 0.0, 1.0]
    for _ in range(6):
        wanted = [rng.uniform(0.0, 0.6), rng.uniform(-0.3, 0.3), rng.uniform(0.9, 1.2)]
        command = [DETAIL.steer(w, a, d) for w, a, d in zip(wanted, actual, decay)]
        state, actual = DETAIL.plant_step(inputs.aero_params[0].tolist(), inputs.frame_params[0].tolist(),
                                          float(inputs.max_thrust_n[0]), params.time_constants_s, state, actual,
                                          command, params.cycle_s)
        assert actual == pytest.approx(wanted, abs=5e-4)                            # RK4 (0.5 s) against the exact law


def test_the_laws_read_the_plants_actuators():
    """D293: each cycle's load-factor command is the inverse from the actuators the plant reached at the cycle's start
    (`Flown.actuators`), exactly: no estimate of them stands between (the closed-form lag differs from the plant's RK4 by
    about 1e-4 of the change, far above the tolerance here)."""
    signals = instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, DOWNWIND_START_M, -400.0, 0.0))
    flown, _, _ = _fly_sentence(signals)
    inputs, _, charts, _ = _physics(signals, instruction_airport())
    params = _params()
    decay = DETAIL.decays(_config(params))
    aero, max_thrust = inputs.aero_params[0].tolist(), float(inputs.max_thrust_n[0])
    chart = [float(charts.lat0_deg[0]), float(charts.lon0_deg[0]), float(charts.m_per_deg_lon[0]),
             float(charts.elevation_m[0])]
    done = int(flown.done_cycle[0])
    assert done > 100
    for k in range(1, done + 1):                    # cycle 0 sets the thrust at once (no thrust to read before it)
        thrust, bank, load = flown.actuators[0, k].tolist()
        command = flown.commands[0, k].tolist()
        now = DETAIL.read_state(flown.states[0, k].tolist(), chart)
        bank_end = command[1] + (bank - command[1]) * decay[1]
        ceiling = DETAIL.load_ceiling(now, thrust, DETAIL.isa_density(now.height_m), aero, max_thrust, params.cycle_s)
        step = DETAIL.load(now, float(flown.wanted[0, k, 1]), 0.5 * (bank + bank_end), load, ceiling, decay[2])
        assert step.command == pytest.approx(command[2], abs=1e-12, rel=1e-12), k


def _drag_n(speed_mps, mass_kg, density, load_factor, aero_params):
    """The point-mass drag ``½ρV²·C_D·S`` at ``load_factor``, from the polar with its stall."""
    from aerodynamic_model.torch_dynamics import aerodynamic_coefficients

    _cl, cd, _stalled = aerodynamic_coefficients(load_factor, speed_mps, mass_kg, density, aero_params)
    return 0.5 * density * speed_mps.square() * cd * aero_params[..., 0]


def test_the_load_factor_and_the_thrust_are_the_exact_inverse_of_the_point_mass_equations():
    """§7.5 (T5), §8.3 (T4): n* at the cycle's mean bank gives γ̇*; x* at n* gives V̇* (the dynamics' own drag)."""
    from aerodynamic_model.torch_dynamics import GRAVITY_MPS2, isa_density

    params = _params()
    inputs, charts = _a320([_state(45.0, 0.0), _state(45.0, -3.0), _state(300.0, -3.0, 80.0, 900.0)])
    decay = DETAIL.decays(_config(params))
    for i, (gamma_rate, bank_mean, accel) in enumerate(((0.0, 0.2, -0.3), (math.radians(0.4), -0.1, 0.0),
                                                        (math.radians(-0.3), 0.0, 0.4))):
        now, aero = _kin(inputs, charts, i), inputs.aero_params[i].tolist()
        max_thrust, density = float(inputs.max_thrust_n[i]), DETAIL.isa_density(_kin(inputs, charts, i).height_m)
        ceiling = DETAIL.load_ceiling(now, 0.3, density, aero, max_thrust, params.cycle_s)
        load = DETAIL.load(now, gamma_rate, bank_mean, 1.0, ceiling, decay[2])
        assert not load.load_factor
        rebuilt = GRAVITY_MPS2 / now.speed_mps * (load.wanted * math.cos(bank_mean) - math.cos(now.gamma_rad))
        assert rebuilt == pytest.approx(gamma_rate, abs=1e-12)
        fraction = DETAIL.thrust_fraction(now, accel, load.wanted, density, aero, max_thrust)
        drag = float(_drag_n(torch.tensor([now.speed_mps], dtype=F64), torch.tensor([now.mass_kg], dtype=F64),
                             isa_density(torch.tensor([now.height_m], dtype=F64)), torch.tensor([load.wanted], dtype=F64),
                             inputs.aero_params[i: i + 1])[0])
        rebuilt = (fraction * max_thrust - drag) / now.mass_kg - GRAVITY_MPS2 * math.sin(now.gamma_rad)
        assert rebuilt == pytest.approx(accel, abs=1e-9)

def test_each_limit_binds_on_the_quantity_it_bounds():
    """§6.4 (T9): the bank within φ_phys = min(arccos(cos γ / n_up), the envelope's 45°), rolled at no more than p; the
    load factor in the band and under the stall; the thrust in its box (the flags of a cycle's thrust: the reference
    tracks, `conformance`)."""
    params = _params()
    config, gained = _config(params), _config(_params(bank_error_gain=2.0))
    inputs, charts = _a320([_state(90.0, 0.0), _state(90.0, 0.0, 62.0), _state(90.0, 0.0)])
    decay = DETAIL.decays(config)
    kins = [_kin(inputs, charts, i) for i in range(3)]
    ceiling = [DETAIL.load_ceiling(k, math.nan, DETAIL.isa_density(k.height_m), inputs.aero_params[i].tolist(),
                                   float(inputs.max_thrust_n[i]), params.cycle_s)       # the first cycle: speed held
               for i, k in enumerate(kins)]
    limit = [DETAIL.bank_limit_rad(k.gamma_rad, c) for k, c in zip(kins, ceiling)]
    assert limit[0] == pytest.approx(inverse.BANK_MAX_RAD)                             # fast: the envelope binds
    assert ceiling[1] < 1.0 / math.cos(inverse.BANK_MAX_RAD)                            # slow: the stall binds
    assert limit[1] == pytest.approx(math.acos(1.0 / ceiling[1]))
    roll = math.radians(params.bank_rate_deg_s)
    six = math.radians(6.0)
    for i, (k, lim) in enumerate(zip(kins, limit)):
        bank = DETAIL.bank(k, 20.0, 90.0, 0.0, lim, config, decay[1])
        assert bank.bank_cap and bank.bank_rate
        assert bank.command_rad == pytest.approx(-roll * params.bank_time_constant_s)
        held = DETAIL.bank(k, 20.0, 90.0, -lim, lim, config, decay[1])
        assert held.command_rad == pytest.approx(-lim)                                 # never past φ_phys
        # the bank's error gain (`params`, D215): the limit at most gain × |error| — the bank asked for and the
        # command after the roll alike, so a bank above it is cut at once, not rolled out at p
        cut = DETAIL.bank(k, 20.0, 3.0, -lim, lim, gained, decay[1])
        assert cut.bank_cap and abs(cut.command_rad) <= six + 1e-15
        if i != 1:                                                                     # flight 1: its stopping bank is less
            assert cut.command_rad == pytest.approx(-six)
        load = DETAIL.load(k, math.radians(20.0), 0.0, 1.0, ceiling[i], decay[2])
        assert load.load_factor and load.wanted == pytest.approx(min(ceiling[i], 2.0))
        assert DETAIL.thrust_range(math.nan, k.speed_mps, k.height_m) == (-0.2, 1.0)

# ---- the parameters
def _params(**changes):
    from executor.params import ExecutorParams
    from ts_transformer.experiments.executor_spec import ROLL_RATE_DEG_S

    base = ExecutorParams(cycle_s=1.0, bank_rate_deg_s=ROLL_RATE_DEG_S, thrust_time_constant_s=1.5,
                          bank_time_constant_s=2.0, load_time_constant_s=0.8, timeout_factor=1.5,
                          start_rule="trailing-fit-8s")
    return replace(base, **changes)


def test_the_parameters_are_checked_against_the_designs_constraints():
    one, params = spec(), _params()
    params.check(one, 2.0)
    params.check(one, 8.0)
    for change, message in ((dict(load_time_constant_s=0.1), "2.785"),        # the plant's integrator cannot hold it
                            (dict(timeout_factor=0.0), "positive"),
                            (dict(bank_time_constant_s=0.0), "positive"),
                            (dict(cycle_s=math.nan), "finite"),
                            (dict(bank_rate_deg_s=math.nan), "finite"),
                            (dict(start_rule="fit-4s"), "start rule 'fit-4s' is none of")):
        with pytest.raises(ValueError, match=message):
            replace(params, **change).check(one, 2.0)
    with pytest.raises(ValueError, match="row interval 2.5 s"):
        params.check(one, 2.5)


# ---- the lateral law
def test_the_lateral_relative_mirrors_the_labellers():
    from vocabulary.airport import relative_to_runway

    rng = np.random.default_rng(7)
    candidate = instruction_airport().candidates[0]
    e, n, track = rng.uniform(-20000, 5000, 50), rng.uniform(-9000, 9000, 50), rng.uniform(0, 360, 50)
    ours = np.array([DETAIL.relative(DETAIL.Kin(e_m=ei, n_m=ni, height_m=0.0, speed_mps=0.0, track_deg=ti,
                                                gamma_rad=0.0, ground_speed_mps=0.0, mass_kg=0.0),
                                     candidate.threshold_e_m, candidate.threshold_n_m, candidate.course_deg)
                     for ei, ni, ti in zip(e, n, track)])
    ref = relative_to_runway(e, n, track, np.zeros(50), candidate)
    assert ours[:, 0] == pytest.approx(ref.before_threshold_m) and ours[:, 1] == pytest.approx(ref.right_of_course_m)
    assert ours[:, 2] == pytest.approx(ref.track_minus_course_deg)

def test_a_heading_word_is_flown_to_arrive_when_its_lead_runs_out_and_the_bank_stops_it_exactly():
    """§6.2: the error over the time left, at least one cycle; §6.3 (T3): rolled out from φ at p_mean the track turns
    −g ln(cos φ) / (V p_mean) further — the stopping bank turns exactly the error left."""
    from aerodynamic_model.torch_dynamics import GRAVITY_MPS2

    params = _params()
    config = _config(params)
    rates = [DETAIL.word_rate(error, to_go, params.cycle_s)
             for error, to_go in ((6.0, 4.0), (6.0, 3.0), (6.0, -5.0), (20.0, 4.0), (-6.0, 0.5))]
    assert rates == pytest.approx([1.5, 2.0, 6.0, 5.0, -6.0])
    decay_bank = DETAIL.decays(config)[1]
    stop = DETAIL.stop_bank_rad(10.0, 0.0, 70.0, config, decay_bank)
    p_mean = math.radians(params.bank_rate_deg_s) * params.bank_time_constant_s * (1 - decay_bank)
    # integrate the roll-out at the constant mean rate: the track turns the 10° left
    phi, turned, dt = stop, 0.0, 1e-4
    while phi > 0.0:
        turned += GRAVITY_MPS2 * math.tan(phi) / 70.0 * dt
        phi -= p_mean * dt
    assert math.degrees(turned) == pytest.approx(10.0, rel=1e-3)

def _lateral_kin(track_deg: float) -> "cpp.detail.Kin":
    geometry = _two_runways()
    lat, lon = geometry.frame.latlon_from_horizontal(-8000.0, 0.0)
    return DETAIL.read_state([lat, lon, 900.0, 80.0, math.radians(90.0 - track_deg), 0.0, 60000.0],
                             [geometry.frame.lat0, geometry.frame.lon0, geometry.frame.m_per_deg_lon,
                              geometry.elevation_m])


def _two_runways():
    """Runway 09 (the frame's origin, course 090) and 12 (course 120.3°, off the 5° grid like KSTL's)."""
    from vocabulary.airport import AirportGeometry

    ends = [{"ident": "09", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 90.0},
            {"ident": "12", "threshold_e_m": 500.0, "threshold_n_m": -3000.0, "course_deg": 120.3}]
    return AirportGeometry.from_dict(with_evaluation({
        "code": "KXXX", "reference": {"lat": 35.0, "lon": -78.0, "elevation_m": 100.0},
        "candidates": [{**end, "elevation_m": 100.0, "length_m": 3000.0, "vertical_path": TEST_VERTICAL_PATH}
                       for end in ends], "runway_ends": ends}))


def test_a_heading_word_is_converted_with_the_course_of_r_when_heard_and_a_runway_change_does_not_turn():
    """§3.3, §5.4 (D8): a word is θ = course(R) + 5k° at the hearing; the executor keeps that absolute target, so a
    change of R alone does not turn the aircraft; the next word is converted with the new R's course."""
    from executor.lateral import runway_table

    one, words = spec(), Words(spec())
    geometry = _two_runways()
    table = runway_table(geometry, one)
    lateral = DETAIL.Lateral(_config(_params()))

    def error(relative_deg, issued, runway, track_deg, time_s):
        _, error_deg = lateral.rate(_lateral_kin(track_deg), _words_now(runway=runway, heading_rel_deg=relative_deg,
                                                                         issued_step=(0, issued, 0, 0, 0)), table, time_s)
        return error_deg, lateral.word_deg

    assert error(words.heading_relative_deg(0), 0, 0, 90.0, 0.0) == pytest.approx((0.0, 90.0))       # on R = 09's course
    # R becomes 12 (course 120.3°), the heading word unchanged: the target stays 090
    assert error(words.heading_relative_deg(0), 0, 1, 90.0, 1.0) == pytest.approx((0.0, 90.0))
    # a new word of class 0 under R = 12: its course, 120.3° — off the absolute 5° grid
    assert error(words.heading_relative_deg(0), 3, 1, 90.0, 6.0) == pytest.approx((30.3, 120.3))
    # class 70 (−10°) under 12: 110.3°, measured from the word before (a turn said word by word keeps its way)
    assert error(words.heading_relative_deg(70), 4, 1, 100.0, 8.0) == pytest.approx((10.3, 110.3))

# ---- whole flights
#: The downwind flight's runway (`_downwind`): its final flown on its open-loop words crosses about 40 m up and 106 m
#: right of the centreline — the drift the closed-loop reading corrects (vocabulary §9.6, D32), which the evaluation's
#: landing verdict (±22 m of a 15 m TCH, half a 45.72 m width) does not pass. Its published glidepath and its runway's
#: width are put where these words fly, so the tests that fly it read the judge's landing, the go-around and the
#: readout, not the drift.
DOWNWIND_TCH_M = 40.0
DOWNWIND_RUNWAY_WIDTH_M = 250.0


def downwind_airport(geometry):
    """``geometry`` with the downwind flight's published glidepath (`DOWNWIND_TCH_M`) and runway width
    (`DOWNWIND_RUNWAY_WIDTH_M`), in each candidate's vertical path and evaluation context."""
    from vocabulary.airport import VerticalPath

    moved = with_vertical_path(geometry, VerticalPath(DOWNWIND_TCH_M, TEST_GLIDEPATH_DEG, TEST_DA_M))
    return replace(moved, candidates=tuple(replace(c, evaluation=replace(c.evaluation,
                                                                         runway_width_m=DOWNWIND_RUNWAY_WIDTH_M))
                                           for c in moved.candidates))


def _physics(signals, geometry, approach=None):
    """One A320 flight flown from ``signals``' row 0: ``(inputs, runways, charts, approach speeds)`` (the A320's, or
    ``approach``)."""
    from executor.lateral import Runways
    from executor.speed import approach_speeds

    aircraft = aircraft_for_code("A320")
    aero, mass = aero_params_for_aircraft(aircraft), 62000.0
    lat, lon = geometry.frame.latlon_from_horizontal(signals.e_m[0], signals.n_m[0])
    gamma = math.atan2(signals.vertical_rate_mps[0], signals.ground_speed_mps[0])
    state = [lat, lon, signals.altitude_m[0], signals.ground_speed_mps[0] / math.cos(gamma),
             math.radians(90.0 - signals.track_deg[0]), gamma, mass]
    inputs = FlightInputs(
        initial_state=torch.tensor([state], dtype=F64),
        aero_params=torch.tensor([[aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall]], dtype=F64),
        frame_params=torch.tensor(np.array([frame_params(geometry)]), dtype=F64),           # the airport's chart (D81)
        max_thrust_n=torch.tensor([aircraft.engine.max_thrust_total_n], dtype=F64),
        bypass_ratio=torch.tensor([math.nan], dtype=F64))
    return (inputs, Runways.of([geometry], spec(), dtype=F64, device=CPU),
            AirportCharts.of([geometry], dtype=F64, device=CPU),
            torch.tensor([approach_speeds("A320") if approach is None else approach], dtype=F64))


def _said(grid, words, geometry):
    """A grid's words as instructions on its rows (`replay.sentence_on_interval`'s): a heading word's track under the
    runway in force at its row."""
    runway = grid[np.maximum.accumulate(np.where(grid[:, RUNWAY] >= 0, np.arange(len(grid)), 0)), RUNWAY]
    out = []
    for row, column in zip(*np.nonzero(grid != UNCHANGED)):
        value = int(grid[row, column])
        course = geometry.candidates[runway[row]].course_deg
        info = {"target_deg": words.heading_track_deg(value, course)} if column == HEADING else {}
        out.append(Instruction(int(column), value, int(row), "said", info))
    return out


def _fly_sentence(signals, grid=None, params=None, approach=None, reading=None):
    """Read ``signals`` with the labeller, fly its sentence (or ``grid``) from row 0 on its own rows and judge it."""
    from executor.executor import GO_AROUND_EXTRA_S, fly
    from judge.landing import judge
    from labeller.read import read_flight

    one = spec()
    words, geometry = Words(one), instruction_airport()
    params = params or _params()
    reading = read_flight(signals, geometry, one, words) if reading is None else reading
    grid = reading.words if grid is None else grid
    inputs, runways, charts, approach = _physics(signals, geometry, approach)
    rows = len(grid)
    flown = fly(inputs, Sentences([grid], words, step_s=one.step_s, device=CPU), runways, charts,
                approach, params, words, time_limit_s=torch.tensor([rows * one.step_s * params.timeout_factor], dtype=F64),
                reserve_s=GO_AROUND_EXTRA_S * int((grid[:, RUNWAY] == RUNWAY_GO_AROUND).sum()))
    verdict = judge(flown, 0, downwind_airport(geometry), _said(grid, words, geometry), one.step_s, signals, one,
                    words, HAND_TYPE)
    return flown, verdict, reading


def _turn(degrees: float, speed_mps: float, per_row_deg: float = 4.5) -> list[tuple[int, float, float, float]]:
    side = math.copysign(1.0, degrees)
    steady = int(round((abs(degrees) - 4.0 * per_row_deg) / per_row_deg))
    return [(2, side * per_row_deg / 3.0, speed_mps, 0.0), (2, side * per_row_deg * 2.0 / 3.0, speed_mps, 0.0),
            (steady, side * per_row_deg, speed_mps, 0.0),
            (2, side * per_row_deg * 2.0 / 3.0, speed_mps, 0.0), (2, side * per_row_deg / 3.0, speed_mps, 0.0)]


DOWNWIND_BASE_FINAL = [(60, 0.0, 100.0, 0.0), *_turn(-90.0, 100.0), (20, 0.0, 90.0, 0.0), *_turn(-90.0, 85.0),
                       (120, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]
#: The downwind's height, a level of the grid (the executor holds the level word, not the observed height): the final
#: from it lies on the test runway's published 3° glidepath through its 15 m TCH, inside the DA check's ±22 m (D38).
DOWNWIND_START_M = 1080.0


def _downwind():
    signals = instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, DOWNWIND_START_M, -400.0, 0.0))
    _, _, reading = _fly_sentence(signals)
    return signals, reading


def test_a_downwind_base_final_sentence_is_flown_onto_the_final_by_its_words_and_lands():
    """D2, D3: the words alone — the turn onto the final said word by word, the final held by class 0, the descent by
    "no level-off" at the class's angle — bring the aircraft to the runway, said on the sentence's own rows (the speed
    words' steps carry the observed changes of speed, D43); the DA check and the evaluation pass and every word is
    inside its envelope. Nothing captures (no such mode exists). The turns leave the flown aircraft about 106 metres
    right of the line: inside the FAS cone, the offset the closed loop corrects."""
    from executor.executor import MODES

    signals, _ = _downwind()
    flown, verdict, reading = _fly_sentence(signals)
    assert verdict.outcome == "landed" and verdict.flew_the_sentence
    # the turns' offset, pinned (a change shows): 93 m under the executor before executor design draft 5, 106 m since
    # (the lag plant, the observer and the stopping bank; still inside the FAS cone, 116 m here)
    assert verdict.crossing["cross_m"] == pytest.approx(106.0, abs=10.0)
    assert 0.0 < verdict.crossing["height_m"] < 100.0
    assert verdict.crossing["evaluation"]["verdict"] == "pass" and verdict.crossing["decision"]["passed"]
    # against the runway's real 15 m TCH and 45.72 m width the open-loop drift fails the evaluation laterally and
    # vertically: the closed loop's to correct
    from judge.landing import outcome_of

    real = outcome_of(flown, 0, instruction_airport(), spec(), HAND_TYPE)
    assert real.outcome == "landing_failed" and {"lateral", "vertical"} <= set(real.crossing["evaluation"]["violations"])
    assert real.crossing["decision"]["above_glidepath_m"] > 22.0                 # the DA check (a record) fails too
    assert set(MODES) == {"go_around", "level_captured"}
    # the 5 m/s steps, asked in one cycle at no lead (§8.2), slow faster than an A320's clean drag and thrust floor allow:
    # the thrust floor binds and is counted; no stall, no full thrust, the load factor's box at most at a push-over's
    # first cycle (a dead-beat command the box cuts, §4.3)
    assert verdict.limits["thrust_min"]["cycles"] > 0
    assert not any(verdict.limits[name]["cycles"] for name in ("thrust_max", "stall"))
    assert verdict.limits["load_factor"]["cycles"] <= 2
    assert all(h["inside"] == h["rows"] for h in verdict.words["heading"] if h["rows"])


def test_class_0_holds_the_course_and_keeps_the_offset_the_turn_left():
    """§3.3: "a word of class 0 gives no lateral correction. The aircraft keeps its lateral offset until the model says
    a word of ±5°" — on its own rows the executor's turn onto the final ends about 106 metres right of the line, and it
    stays there to the threshold, where it crosses at that offset: no law brings it back (D2, D3)."""
    from judge.landing import flown_track
    from vocabulary.airport import relative_to_runway

    signals, reading = _downwind()
    flown, verdict, _ = _fly_sentence(signals)
    geometry = instruction_airport()
    track = flown_track(flown.states[0, : verdict.end_row + 1].numpy(), geometry)
    relative = relative_to_runway(track["e"], track["n"], track["track"], track["height"], geometry.candidates[0])
    last_word = max(i.row for i in reading.instructions if i.column == HEADING)
    right = relative.right_of_course_m[last_word * 2 + 20:]           # 20 s after the last heading word (class 0)
    assert right.min() > 50.0 and right.max() - right.min() < 1.0
    assert verdict.crossing["cross_m"] == pytest.approx(right[-1], abs=1.0)


def test_no_level_off_flies_the_class_angle_without_levelling_off():
    """§5.5: "no level-off" + a descent class flies the class's nominal angle; no level is captured and no aim at a
    crossing point bends it (D3, D9)."""
    signals, reading = _downwind()
    flown, verdict, _ = _fly_sentence(signals)
    words = Words(spec())
    said = [i.row for i in reading.instructions if i.column == ALTITUDE and i.value == words.altitude_no_level_off]
    angle = [i for i in reading.instructions if i.column == ANGLE and i.row >= said[0]]
    gamma = flown.states[0, 1:, 5].numpy()
    end = verdict.end_row - 1
    steady = slice(said[0] * 2 + 15, end)
    assert gamma[steady] == pytest.approx(-math.radians(words.angle_deg(angle[0].value)), abs=1e-3)
    assert not flown.modes["level_captured"][0, steady].any()


def test_a_sentence_said_a_step_at_a_time_is_flown_as_the_whole_sentence():
    from executor.executor import Executor, fly
    from executor.sentence import Spoken

    one, geometry = spec(), instruction_airport()
    words, params = Words(one), _params()
    signals, reading = _downwind()
    grid = reading.words
    inputs, runways, charts, approach = _physics(signals, geometry)
    limit = torch.tensor([len(grid) * one.step_s * params.timeout_factor], dtype=F64)
    whole = fly(inputs, Sentences([grid], words, step_s=one.step_s, device=CPU), runways,
                charts, approach, params, words, time_limit_s=limit, reserve_s=0.0)
    executor = Executor(inputs, runways, charts, approach, params, words, step_s=one.step_s, time_limit_s=limit)
    spoken = Spoken(1, words, step_s=one.step_s, device=CPU)
    last = grid[-1:].copy()
    last[:] = UNCHANGED
    for step in range(executor.cycles // executor.step_rows + 1):
        spoken.say(grid[step: step + 1] if step < len(grid) else last)
        for _ in range(executor.step_rows):
            if executor.count < executor.cycles and not bool(executor.done.all()):
                executor.cycle(spoken.at(torch.tensor([step * one.step_s], dtype=F64)),
                               torch.tensor([executor.count * params.cycle_s], dtype=F64))
    stepped = executor.flown()
    assert torch.equal(stepped.states, whole.states) and torch.equal(stepped.done_cycle, whole.done_cycle)
    assert torch.equal(stepped.commands, whole.commands) and torch.equal(stepped.runway, whole.runway)
    with pytest.raises(ValueError, match="the step just said"):
        spoken.at(torch.tensor([0.0], dtype=F64))
    with pytest.raises(ValueError, match="step 0 must write every column"):
        Spoken(1, words, step_s=one.step_s, device=CPU).say(last)
    first = grid[:1].copy()
    first[0, RUNWAY] = RUNWAY_GO_AROUND                        # rule 1: the first step says a candidate
    with pytest.raises(ValueError, match="a candidate in the runway column"):
        Spoken(1, words, step_s=one.step_s, device=CPU).say(first)


def test_a_turn_said_word_by_word_is_flown_without_levelling():
    legs = [(30, 0.0, 100.0, 0.0), *_turn(180.0, 100.0), (20, 0.0, 100.0, 0.0), *_turn(-90.0, 100.0),
            (100, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]
    signals = instruction_flight(*fly_legs(legs, 0.0, 950.0, -400.0, 0.0))
    flown, verdict, reading = _fly_sentence(signals)
    turn = [i for i in reading.instructions if i.column == HEADING and 0 < i.row < 80]
    assert len(turn) > 25
    bank = flown.actuators[0, 1:, 1].numpy()                    # the bank flown (the commands lead it, §4.4)
    heard = flown.sentence_s[0].numpy()
    first, last = (int(np.searchsorted(heard, row * 2.0)) for row in (turn[0].row, turn[-1].row))
    assert (bank[first + 8: last] < -math.radians(5.0)).all()
    assert all(h["inside"] == h["rows"] for h in verdict.words["heading"])


def test_a_fast_turn_said_word_by_word_is_followed():
    legs = [(40, 0.0, 80.0, 0.0), *_turn(-90.0, 80.0, 6.0), (20, 0.0, 80.0, 0.0), *_turn(-90.0, 80.0, 6.0),
            (120, 0.0, 70.0, -70.0 * np.tan(np.radians(3.0)))]
    signals = instruction_flight(*fly_legs(legs, 270.0, 1110.0, -400.0, 0.0))
    _, verdict, _ = _fly_sentence(signals)
    assert all(h["inside"] == h["rows"] for h in verdict.words["heading"])


def test_descents_level_off_at_their_targets_inside_the_tubes():
    legs = [(100, 0.0, 75.0, 0.0), (80, 0.0, 75.0, -75.0 * np.tan(np.radians(2.1))), (120, 0.0, 75.0, 0.0),
            (100, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]
    signals = instruction_flight(*fly_legs(legs, 90.0, 1500.0, -400.0, 0.0))
    _, verdict, reading = _fly_sentence(signals)
    targets = [i for i in reading.instructions if i.column == ALTITUDE]
    assert len(targets) == 3 and len(verdict.words["vertical"]) == 3
    assert all(word["contained"] for word in verdict.words["vertical"])


def test_a_level_off_stops_at_its_level_without_passing_it_and_is_captured():
    """§7.3 (T8): a descent at each class's angle to a level stops at the level's height (T + E MSL), passing it below by
    at most 0.25 m (measured 0.05–0.19 m: the stop decided once a cycle), and holds it without ringing, the level
    captured once the stop begins; the actual load factor stays within the physical limit."""
    from executor.executor import fly
    from executor.lateral import Runways

    words, params = Words(spec()), _params()
    geometry = _end_airport()
    level_m = 600.0
    for angle_class in range(1, words.n_descent + 1):
        inputs, approach, grid, _ = _east_flight(geometry, 75.0, e_m=-40000.0, height_m=1000.0)
        grid[0, ALTITUDE], grid[0, ANGLE] = words.altitude_index(level_m), angle_class
        runways = Runways.of([geometry], words.spec, dtype=F64, device=CPU)
        charts = AirportCharts.of([geometry], dtype=F64, device=CPU)
        flown = fly(inputs, Sentences([grid], words, step_s=2.0, device=CPU), runways, charts,
                    torch.tensor([approach], dtype=F64), params, words, time_limit_s=torch.tensor([400.0], dtype=F64),
                    reserve_s=0.0)
        height = flown.states[0, :, 2].numpy() - geometry.elevation_m
        captured = flown.modes["level_captured"][0].numpy()
        assert height.min() >= level_m - 0.25, angle_class                  # the sampled stop's overshoot
        assert captured.any() and captured[int(np.argmax(captured)):].all()
        assert abs(height[-1] - level_m) < 0.05 and np.ptp(height[-50:]) < 0.05    # held, no ringing
        assert flown.actuators[0, :, 2].max() <= 2.0 + 1e-9
    # a climb to a level stops at it from below (the push to n_min)
    inputs, approach, grid, _ = _east_flight(geometry, 75.0, e_m=-40000.0, height_m=geometry.elevation_m + 300.0)
    grid[0, ALTITUDE], grid[0, ANGLE] = words.altitude_index(level_m), words.angle_climb
    flown = fly(inputs, Sentences([grid], words, step_s=2.0, device=CPU), Runways.of([geometry], words.spec, dtype=F64,
                                                                                         device=CPU),
                AirportCharts.of([geometry], dtype=F64, device=CPU), torch.tensor([approach], dtype=F64), params, words,
                time_limit_s=torch.tensor([600.0], dtype=F64), reserve_s=0.0)
    height = flown.states[0, :, 2].numpy() - geometry.elevation_m
    assert height.max() <= level_m + 0.25 and abs(height[-1] - level_m) < 0.05
    assert flown.modes["level_captured"][0].numpy().any()


def test_the_closed_form_stop_is_conservative_against_the_lag_model_integrated():
    """§7.3 (T7): the height a stop at the physical limit takes, integrated through the load factor's lag, is never more
    than the closed form allows — the stop angle for that height is at most the angle it was flown from — and the closed
    form's slack is under 2 m beside the cycle it adds on purpose, V Δt sin γ (without the cycle measured 0.6–1.9 m at
    1.5–4.5°, n_up 1.3 and 2: the stop starts that much early)."""
    from aerodynamic_model.torch_dynamics import GRAVITY_MPS2

    tau, speed = 0.8, 70.0
    for degrees in (1.25, 3.0):                                   # a climb stopped by pushing to n_min
        gamma, load, gain, dt = math.radians(degrees), 1.0, 0.0, 1e-3
        while gamma > 0.0:
            load += (inverse.LOAD_FACTOR_MIN - load) / tau * dt
            gamma += GRAVITY_MPS2 * (load - math.cos(gamma)) / speed * dt
            gain += speed * math.sin(max(gamma, 0.0)) * dt

        def pushed(left_m, degrees=degrees):
            return DETAIL.stop_angle(left_m, speed, math.radians(degrees), True, 0.0, 1.0, 2.0, tau, 1.0)

        cycle_m = speed * 1.0 * math.sin(math.radians(degrees))
        assert pushed(gain) <= math.radians(degrees) <= pushed(gain + 2.0 + cycle_m), degrees
    for ceiling in (2.0, 1.3):
        for degrees in (1.5, 3.0, 4.5):
            gamma, load, sink, dt = math.radians(degrees), 1.0, 0.0, 1e-3
            while gamma > 0.0:                                    # a descent (γ < 0 flown) stopped by pulling
                load += (ceiling - load) / tau * dt
                gamma -= GRAVITY_MPS2 * (load - math.cos(gamma)) / speed * dt
                sink += speed * math.sin(max(gamma, 0.0)) * dt
            def angle(left_m):
                return DETAIL.stop_angle(left_m, speed, -math.radians(degrees), False, 0.0, 1.0, ceiling, tau, 1.0)

            cycle_m = speed * 1.0 * math.sin(math.radians(degrees))
            assert angle(sink) <= math.radians(degrees) <= angle(sink + 2.0 + cycle_m), (ceiling, degrees)


def test_the_outcome_alone_is_the_verdict_s_first_layer():
    from judge.landing import outcome_of

    signals, _ = _downwind()
    flown, verdict, _ = _fly_sentence(signals)
    geometry = instruction_airport()
    ended = outcome_of(flown, 0, downwind_airport(geometry), spec(), HAND_TYPE)
    assert (ended.outcome, ended.end_row, ended.crossing, ended.limits) == (
        verdict.outcome, verdict.end_row, verdict.crossing, verdict.limits)


def test_unspecified_is_the_middle_of_the_evaluations_speed_window():
    """Executor design §8.1 (the user, 2026-10-13): "unspecified" is the middle of the evaluation's speed window, from
    the flown type's published speeds at the mass and the load factor now: the window `speed_gate_bounds` grades (a
    type with one published speed and one with two)."""
    from aircraft.reference_speeds import reference_speed
    from judge.speed_gate import speed_gate_bounds
    from executor.speed import approach_speeds

    cases = [("A320", 58000.0, 1.0), ("A320", 61000.0, 1.08), ("A320", 61000.0, 0.95), ("B190", 7000.0, 1.2)]
    middle = [DETAIL.unspecified_ias_mps(*approach_speeds(t), m, n) for t, m, n in cases]
    for (typecode, mass_kg, n), got in zip(cases, middle):
        bounds = speed_gate_bounds(reference_speed(typecode), load_factor=n, crossing_mass_kg=mass_kg)
        assert got == pytest.approx((bounds.lower_ms + bounds.upper_ms) / 2.0, rel=1e-12)
    assert approach_speeds("B190")[0] < approach_speeds("B190")[1]


def test_the_words_the_executor_refuses():
    signals, reading = _downwind()
    words = Words(spec())
    climb = reading.words.copy()
    climb[5, ALTITUDE], climb[5, ANGLE] = words.altitude_no_level_off, words.angle_climb
    with pytest.raises(ValueError, match="without a descent class"):
        _fly_sentence(signals, climb)
    unspecified = reading.words.copy()
    unspecified[5, SPEED] = words.speed_unspecified
    with pytest.raises(ValueError, match="publishes no approach speed"):
        _fly_sentence(signals, unspecified, approach=(math.nan, math.nan, math.nan))


def test_the_flight_meets_the_ground_when_told_below_the_threshold():
    words = Words(spec())
    signals, reading = _downwind()
    below = reading.words.copy()
    below[1, ALTITUDE], below[1, ANGLE] = words.altitude_index(0.0), 4
    below[2:, ALTITUDE] = UNCHANGED
    below[2:, ANGLE] = UNCHANGED
    _, grounded, _ = _fly_sentence(signals, below)
    assert grounded.outcome == "ground_contact"


# ---- the go-around (§3.2, §5.4–§5.6, D10, D27, D28)
def _go_around(grid, go, words, level_m=900.0):
    """``grid`` with "go-around" at step ``go`` — on the final, "no level-off" in force — and, by rule 6, a level above
    the aircraft and the climb in that step."""
    out = grid.copy()
    out[go, RUNWAY], out[go, ALTITUDE], out[go, ANGLE] = RUNWAY_GO_AROUND, words.altitude_index(level_m), words.angle_climb
    return out


def test_a_go_around_climbs_at_the_go_around_angle_keeps_the_heading_word_and_the_airspeed():
    """D27, D28: "go-around" with its level and its climb word climbs at the go-around angle (an A320 has the thrust for
    more than 3°: 3°), the heading word in force (class 0, R's course) stays, "unspecified" holds the airspeed the
    aircraft had at the go-around row, the flight gets 900 s more, and a crossing under G is no event."""
    from executor.executor import GO_AROUND_EXTRA_S
    from executor.vertical import GO_AROUND_MAX_RAD

    words = Words(spec())
    signals, reading = _downwind()
    go = len(reading.words) - 15                                # on the final, "no level-off" in force
    assert reading.words[go:, HEADING].tolist() == [UNCHANGED] * 15
    grid = _go_around(reading.words, go, words)
    flown, verdict, _ = _fly_sentence(signals, grid)
    gamma, speed = flown.states[0, 1:, 5].numpy(), flown.states[0, 1:, 3].numpy()
    track = compass_from_math_rad(flown.states[0, 1:, 4].numpy())
    after = int(np.argmax(flown.modes["go_around"][0].numpy()))          # the cycle that heard it
    assert after > 0 and flown.modes["go_around"][0, after:].all()
    assert gamma[after + 25: after + 90] == pytest.approx(GO_AROUND_MAX_RAD, abs=1e-3)
    assert abs(speed[after + 60] - speed[after]) < 1.0
    assert np.abs(np_wrap180(track[after: after + 90] - 90.0)).max() < 2.0
    # over the threshold under the go-around: no event; the flight flies on to its extended limit
    assert verdict.outcome == "timeout"
    assert int(flown.done_cycle[0]) + 1 == pytest.approx(len(grid) * 2.0 * 1.5 + GO_AROUND_EXTRA_S)


def test_a_go_around_on_the_base_keeps_flying_the_base():
    """D27: "go-around" said on the base leg (+90°, class 18, in force; nothing said after it) keeps that track — the
    removed law flew R's course (090) instead."""
    words = Words(spec())
    signals, reading = _downwind()
    base = words.heading_class(180.0, 90.0)
    said = int(np.nonzero(reading.words[:, HEADING] == base)[0][0])
    go = said + 8                                                  # on the base, the turn onto it done
    grid = reading.words[: go + 1].copy()
    grid = np.vstack([grid, np.full((60, len(COLUMNS)), UNCHANGED)])
    grid[go, RUNWAY] = RUNWAY_GO_AROUND
    flown, _, _ = _fly_sentence(signals, grid)
    track = compass_from_math_rad(flown.states[0, 1:, 4].numpy())
    assert np.abs(np_wrap180(track[go * 2 + 2: go * 2 + 82] - 180.0)).max() < 2.0


def test_the_go_around_angle_is_the_thrust_limited_climb_within_its_limits():
    """D28: γ_GA = min(3°, max(1.885°, γ_T)), sin γ_T = (T_max − D) / (m g) with the drag at load factor 1: 3° with ample
    thrust, γ_T itself between the limits, 1.885° when the thrust is short (the thrust limit then binds in flight)."""
    from aerodynamic_model.torch_dynamics import GRAVITY_MPS2, isa_density
    from executor.vertical import GO_AROUND_MAX_RAD, GO_AROUND_MIN_RAD

    signals, _ = _downwind()
    inputs, _, charts, _ = _physics(signals, instruction_airport())
    kin, aero = _kin(inputs, charts, 0), inputs.aero_params[0].tolist()
    state = read_rows(inputs.initial_state.numpy()[:, None], charts)
    state = type(state)(**{name: value[:, 0] for name, value in vars(state).items()})
    drag = float(_drag_n(state.speed_mps, state.mass_kg, isa_density(state.height_m), torch.ones(1, dtype=F64),
                         inputs.aero_params)[0])
    weight = kin.mass_kg * GRAVITY_MPS2
    assert DETAIL.go_around_angle_rad(kin, aero, float(inputs.max_thrust_n[0]), 1.0) == GO_AROUND_MAX_RAD
    between = drag + weight * math.sin(math.radians(2.5))                # the thrust for a steady 2.5°
    assert DETAIL.go_around_angle_rad(kin, aero, between, 1.0) == pytest.approx(math.radians(2.5), rel=1e-12)
    assert DETAIL.go_around_angle_rad(kin, aero, drag, 1.0) == GO_AROUND_MIN_RAD
    assert GO_AROUND_MIN_RAD == pytest.approx(math.atan(200.0 * 0.3048 / 1852.0))
    # the thrust limit a share of T_max (an OpenAP ceiling below it): the climb of that share of the thrust
    assert DETAIL.go_around_angle_rad(kin, aero, 2 * between, 0.5) == pytest.approx(math.radians(2.5), rel=1e-12)

def test_go_around_alone_starts_no_climb():
    """D27, rules 5 and 6: "go-around" changes no target. Said with a level in force, the level is held; "no level-off"
    in force with G (an ungrammatical sentence) is refused, never flown as a climb."""
    from vocabulary.interval import in_force

    words = Words(spec())
    signals, reading = _downwind()
    level = int(np.nonzero(reading.words[:, ALTITUDE] == words.altitude_no_level_off)[0][0]) - 5   # a level in force
    grid = reading.words.copy()
    grid[level:, ALTITUDE], grid[level:, ANGLE] = UNCHANGED, UNCHANGED
    grid[level, RUNWAY] = RUNWAY_GO_AROUND
    flown, _, _ = _fly_sentence(signals, grid)
    height = flown.states[0, 1:, 2].numpy()
    held = float(words.altitude_msl_m(int(in_force(grid)[level, ALTITUDE]), instruction_airport().elevation_m))
    assert np.abs(height[level * 2 + 30: level * 2 + 200] - held).max() < 5.0
    final = reading.words.copy()
    final[len(final) - 15, RUNWAY] = RUNWAY_GO_AROUND                  # "no level-off" in force
    with pytest.raises(ValueError, match="rules 5 and 6"):
        _fly_sentence(signals, final)
    from executor import single
    from executor.executor import GO_AROUND_EXTRA_S

    inputs, _, _, approach = _physics(signals, instruction_airport())
    executor = single.SingleExecutor(inputs, instruction_airport(), tuple(approach[0].tolist()), _params(), words,
                                     step_s=2.0, time_limit_s=len(final) * 3.0, reserve_s=GO_AROUND_EXTRA_S)
    sentence = single.Sentence(final, words, step_s=2.0)
    with pytest.raises(ValueError, match="rules 5 and 6"):
        for cycle in range(executor.cycles):
            executor.cycle(sentence.at(float(cycle - cycle % 2)), float(cycle))


def test_a_speed_word_under_a_go_around_replaces_the_held_airspeed():
    """D27: under G "unspecified" holds the airspeed of the go-around row; a speed word replaces it at any row."""
    words = Words(spec())
    signals, reading = _downwind()
    go = len(reading.words) - 15
    grid = _go_around(reading.words, go, words)
    grid[go + 5, SPEED] = words.speed_index(90.0)
    flown, _, _ = _fly_sentence(signals, grid)
    speed, gamma = flown.states[0, 1:, 3].numpy(), flown.states[0, 1:, 5].numpy()
    late = (go + 5) * 2 + 150
    assert speed[late] * math.cos(gamma[late]) == pytest.approx(90.0, abs=2.0)


def test_a_heading_word_said_at_or_after_a_go_around_is_flown():
    words = Words(spec())
    signals, reading = _downwind()

    def track_deg(grid):
        flown, _, _ = _fly_sentence(signals, grid)
        return compass_from_math_rad(flown.states[0, 1:, 4].numpy())

    def off(track, target):
        return np.abs((track - target + 180.0) % 360.0 - 180.0)

    go = len(reading.words) - 15
    after = _go_around(reading.words, go, words)
    after[go + 10, HEADING] = words.heading_class(0.0, 90.0)     # 10 steps later: left onto north
    track = track_deg(after)
    assert off(track[go * 2 + 10: (go + 10) * 2], 90.0).max() < 2.0
    assert off(track[(go + 10) * 2 + 60: (go + 10) * 2 + 80], 0.0).max() < 2.0
    assert 0.0 < track[(go + 10) * 2 + 20] < 90.0                  # turned left, the shorter way


def test_the_runway_word_after_a_go_around_ends_it_and_a_level_word_holds():
    """§3.2, §5.5: the go-around's climb word climbs at the go-around angle to its level and holds it; a runway word ends
    G, after which a climb word flies the climb class's nominal angle (D28)."""
    from executor.vertical import GO_AROUND_MAX_RAD

    words = Words(spec())
    signals, reading = _downwind()
    go = len(reading.words) - 15
    grid = _go_around(np.vstack([reading.words, np.full((200, len(COLUMNS)), UNCHANGED)]), go, words)
    grid[go + 160, RUNWAY] = 0                                            # the climb to 900 m takes ~60 steps
    grid[go + 165, ALTITUDE], grid[go + 165, ANGLE] = words.altitude_index(1260.0), words.angle_climb
    flown, _, _ = _fly_sentence(signals, grid)
    gamma, height = flown.states[0, 1:, 5].numpy(), flown.states[0, 1:, 2].numpy()
    assert flown.modes["go_around"][0, go * 2: (go + 160) * 2].all()
    assert not flown.modes["go_around"][0, (go + 160) * 2:].any()
    assert gamma[go * 2 + 20: go * 2 + 40] == pytest.approx(GO_AROUND_MAX_RAD, abs=1e-3)
    held = slice((go + 160) * 2 - 20, (go + 165) * 2)                     # the level reached, held to the next word
    level_msl = 900.0 + instruction_airport().elevation_m                  # the word 900 m above E (D58)
    assert height[held] == pytest.approx(level_msl, abs=3.0) and flown.modes["level_captured"][0, held].all()
    climbing = slice((go + 165) * 2 + 20, (go + 165) * 2 + 40)
    assert gamma[climbing] == pytest.approx(math.radians(spec().climb_angle_centre_deg), abs=1e-3)


def test_a_go_around_word_past_the_reserve_is_refused():
    from executor.executor import Executor

    words, params = Words(spec()), _params()
    signals, reading = _downwind()
    grid = reading.words.copy()
    grid[3, RUNWAY] = RUNWAY_GO_AROUND
    inputs, runways, charts, approach = _physics(signals, instruction_airport())
    executor = Executor(inputs, runways, charts, approach, params, words, step_s=2.0,
                        time_limit_s=torch.tensor([500.0], dtype=F64), reserve_s=0.0)
    sentences = Sentences([grid], words, step_s=2.0, device=CPU)
    with pytest.raises(ValueError, match="past the executor's reserve"):
        for cycle in range(10):
            executor.cycle(sentences.at(torch.tensor([float(cycle - cycle % 2)], dtype=F64)),
                           torch.tensor([float(cycle)], dtype=F64))


# ---- the judge (§5.8)
def _parallels():
    """09R (the frame's origin), 09L 1,500 m north, a crossing runway 03 whose threshold lies 2 km past 09R's, 200 m
    south of its centreline, and 27L, 09R's other end."""
    from vocabulary.airport import AirportGeometry

    ends = [{"ident": "09R", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 90.0},
            {"ident": "09L", "threshold_e_m": 0.0, "threshold_n_m": 1500.0, "course_deg": 90.0},
            {"ident": "03", "threshold_e_m": 2000.0, "threshold_n_m": -200.0, "course_deg": 30.0},
            {"ident": "27L", "threshold_e_m": 3000.0, "threshold_n_m": 0.0, "course_deg": 270.0}]
    return AirportGeometry.from_dict(with_evaluation({
        "code": "KXXX", "reference": {"lat": 35.0, "lon": -78.0, "elevation_m": 100.0},
        "candidates": [{**end, "elevation_m": 100.0, "length_m": 3000.0, "vertical_path": TEST_VERTICAL_PATH}
                       for end in ends], "runway_ends": ends}))


#: The hand-built flights' airframe and mass, and their airspeed: 5 m/s above the type's published approach speed at
#: that mass (the window's lower edge), inside the evaluation's speed window, so that a hand-built crossing reads the
#: lateral and vertical gates.
HAND_TYPE, HAND_MASS_KG = "A320", 62000.0


def _hand_states(e, n, height, track_deg, gamma_rad, geometry, speed_mps=None):
    """States ``[T, 7]`` of a hand-built flight through the airport frame's ``e``, ``n`` (m) at ``height`` (MSL m),
    on the compass track ``track_deg`` at the path angle ``gamma_rad``."""
    from aircraft.reference_speeds import reference_speed
    from geokit import KT_MS

    published = reference_speed(HAND_TYPE)
    states = np.zeros((len(e), 7))
    states[:, LAT], states[:, LON] = geometry.frame.latlon_from_horizontal(e, n)
    states[:, ALT], states[:, PSI], states[:, GAMMA] = height, math_rad_from_compass(track_deg), gamma_rad
    states[:, STATE_SPEED] = (published.approach_speed_kt * KT_MS * math.sqrt(HAND_MASS_KG / published.malw_kg) + 5.0
                              if speed_mps is None else speed_mps)
    states[:, MASS] = HAND_MASS_KG
    return states


def _judged(n_m, height_m, *, runway=0, go_around=False, track_deg=90.0, e_from=-3000.0, e_to=200.0,
            glide=False, geometry=None, speed_mps=None, load_factor=1.0, wind=None):
    """A straight flight at ``n_m`` north of 09R's centreline from ``e_from`` to ``e_to``, ``height_m`` above the
    threshold — or on the published glidepath to ``height_m`` at the threshold (``glide``) — under R = ``runway`` and
    G = ``go_around`` in every cycle, at ``speed_mps`` (`_hand_states`) and the load factor ``load_factor``, one row a
    cycle."""
    from judge.landing import LOAD_FACTOR, _outcome, flown_track

    geometry = geometry or _parallels()
    e = np.arange(e_from, e_to + 1.0, 70.0)
    height = 100.0 + (height_m + np.maximum(-e, 0.0) * math.tan(math.radians(3.0)) if glide else np.full(len(e), height_m))
    gamma = np.where(glide & (e < 0.0), -math.radians(3.0), 0.0)
    states = _hand_states(e, np.full(len(e), float(n_m)), height, track_deg, gamma, geometry, speed_mps)
    rows = len(e)
    actuators = np.zeros((rows, 3))
    actuators[:, LOAD_FACTOR] = load_factor
    return _outcome(states, actuators, 1.0, flown_track(states, geometry), np.full(rows - 1, runway),
                    np.full(rows - 1, go_around), np.zeros(rows, dtype=bool), geometry, spec(), HAND_TYPE, wind)


def test_each_outcome_on_a_hand_built_track():
    from judge.landing import CROSSINGS, OUTCOMES, runway_lateral_limit_m

    geometry, one = _parallels(), spec()
    assert runway_lateral_limit_m(geometry, 0, one) == pytest.approx(350.0 * 0.3048)
    assert set(CROSSINGS) < set(OUTCOMES)
    kind, _, crossing = _judged(-20.0, 15.0, glide=True)
    assert kind == "landed" and crossing["runway_index"] == 0 and crossing["evaluation"]["verdict"] == "pass"
    assert crossing["decision"]["passed"]                      # the DA check, a record beside the verdict
    # an approach crossing 180 m up and one 300 m off the runway (inside the screen's 750 m) end the flight; the
    # evaluation fails them (THE LANDING)
    kind, _, crossing = _judged(-5.0, 180.0)
    assert kind == "landing_failed" and crossing["evaluation"]["violations"] == ["vertical"]
    kind, _, crossing = _judged(-300.0, 20.0, glide=True)
    assert kind == "landing_failed" and crossing["evaluation"]["violations"] == ["lateral"]
    assert _judged(-1300.0, 20.0)[0] == "timeout"                         # beyond 09R's screen: no approach crossing
    kind, _, crossing = _judged(-20.0, 20.0)              # level at 20 m: never descended through the DA
    assert kind == "landed" and crossing["decision"] is None   # the evaluation reads the crossing alone
    # lined up with 09L over its threshold, R = 09R: another runway, at any height
    kind, _, crossing = _judged(1480.0, 250.0)
    assert kind == "crossed_other_runway" and crossing["runway_index"] == 1
    assert _judged(1200.0, 20.0)[0] == "timeout"                          # 300 m beside 09L is not over it
    # under R = 09L the same crossing is an approach crossing (no runway lock, D12: the judge reads R at the crossing)
    assert _judged(1480.0, 15.0, runway=1, glide=True)[0] == "landed"
    # not lined up (60° across the plane): no event
    assert _judged(-20.0, 15.0, glide=True, track_deg=30.0)[0] == "timeout"
    # down 09R past its end: 03's plane at 60° and 27L's the wrong way are no events
    assert _judged(-20.0, 15.0, glide=True, e_to=4000.0)[0] == "landed"
    assert _judged(0.0, 20.0, e_from=500.0, e_to=4000.0)[0] == "timeout"


def test_a_crossing_under_a_go_around_is_not_an_event():
    """§5.8, D33: while G is true no crossing is an event — of R (the low pass flies on) or of another candidate."""
    assert _judged(-20.0, 15.0, glide=True, go_around=True)[0] == "timeout"
    assert _judged(1480.0, 250.0)[0] == "crossed_other_runway"
    assert _judged(1480.0, 250.0, go_around=True)[0] == "timeout"


def test_the_decision_altitude_check_passes_and_fails_and_decides_no_outcome():
    """§5.8 (D3, D38): at the DA point the lateral offset inside the FAS cone and the height within ±22 m of the
    published glidepath (straight-line reference, the evaluation module's bound). The check is a record on every
    approach crossing: the outcome is the evaluation's verdict alone (the user, 2026-10-12)."""
    from vocabulary.airport import curvature_radius_m

    geometry = _parallels()
    kind, _, crossing = _judged(-20.0, 15.0, glide=True)
    decision = crossing["decision"]
    assert kind == "landed" and decision["lateral_ok"] and decision["vertical_ok"]
    # on the flat glidepath: the straight line lies d²/(2R) above it at the DA point (centimetres there; 31 m at 20 km)
    d = (TEST_DA_M - TEST_TCH_M) / math.tan(math.radians(3.0))
    radius = curvature_radius_m(geometry.frame.lat0, 90.0)
    assert decision["above_glidepath_m"] == pytest.approx(-d ** 2 / (2.0 * radius), abs=1.0)
    from vocabulary.airport import glidepath_height_m
    flat = TEST_TCH_M + 20_000.0 * math.tan(math.radians(3.0))
    assert float(glidepath_height_m(20_000.0, TEST_TCH_M, 3.0, radius)) - flat == pytest.approx(31.4, abs=0.2)
    assert decision["cone_half_width_m"] > 106.7
    # D38: the evaluation module's ±22 m — 21 m above the glidepath passes, 23 m fails
    kind, _, crossing = _judged(-20.0, TEST_TCH_M + 21.0, glide=True)
    assert kind == "landed" and crossing["decision"]["above_glidepath_m"] == pytest.approx(21.0, abs=0.1)
    kind, _, crossing = _judged(-20.0, TEST_TCH_M + 23.0, glide=True)
    assert not crossing["decision"]["vertical_ok"]
    # the check decides no outcome: 40 m right of the centreline passes it (inside the cone at the DA) and the
    # evaluation fails the crossing (beyond half the runway's width)
    kind, _, crossing = _judged(-40.0, TEST_TCH_M, glide=True)
    assert crossing["decision"]["passed"] and kind == "landing_failed"
    assert crossing["evaluation"]["violations"] == ["lateral"]
    # and the FAS cone itself at the DA distance: just inside passes, just outside fails
    from judge.landing import decision_check
    from vocabulary.airport import relative_to_runway

    cone = decision["cone_half_width_m"]
    e = np.arange(-3000.0, 1.0, 70.0)
    height = 100.0 + TEST_TCH_M + np.maximum(-e, 0.0) * math.tan(math.radians(3.0))
    # below the glidepath alike: −21 m passes, −23 m fails
    for below, ok in ((21.0, True), (23.0, False)):
        relative = relative_to_runway(e, np.full(len(e), -20.0), np.full(len(e), 90.0), height - below,
                                      geometry.candidates[0])
        checked = decision_check(relative, range(1, len(e)), geometry, 0, spec())
        assert checked["vertical_ok"] is ok and checked["above_glidepath_m"] == pytest.approx(-below, abs=0.2)
    for offset, inside in ((cone - 5.0, True), (cone + 5.0, False)):
        relative = relative_to_runway(e, np.full(len(e), -offset), np.full(len(e), 90.0), height, geometry.candidates[0])
        checked = decision_check(relative, range(1, len(e)), geometry, 0, spec())
        assert checked["lateral_ok"] is inside and checked["vertical_ok"]


def test_an_approach_crossing_is_landed_when_the_evaluation_passes_it():
    """THE LANDING (the user, 2026-10-12): an approach crossing is `landed` when `judge.metrics.evaluate_record`
    passes the flown crossing — the lateral offset in half the runway's width, the height in ±22 m of LTP + TCH, the
    speed in the flown type's published window — and `landing_failed` with the gates it failed otherwise; the judge
    adds no bound of its own."""
    kind, _, crossing = _judged(-20.0, TEST_TCH_M, glide=True)
    graded = crossing["evaluation"]
    assert kind == "landed" and graded["verdict"] == "pass" and graded["violations"] == []
    # the evaluation's offsets are the judge's crossing (one interpolation, one threshold)
    assert abs(graded["lateral_m"]) == pytest.approx(abs(crossing["cross_m"]), abs=0.01)
    assert graded["vertical_m"] == pytest.approx(crossing["height_m"] - TEST_TCH_M, abs=0.01)
    assert graded["lateral_bound_m"] == pytest.approx(TEST_RUNWAY_WIDTH_M / 2.0)
    assert graded["vertical_bounds_m"] == [-22.0, 22.0]
    assert graded["load_factor"] == 1.0
    # lateral: half the runway's width, 22.86 m
    assert _judged(-22.5, TEST_TCH_M, glide=True)[0] == "landed"
    kind, _, crossing = _judged(-23.5, TEST_TCH_M, glide=True)
    assert kind == "landing_failed" and crossing["evaluation"]["violations"] == ["lateral"]
    # vertical: ±22 m of LTP + TCH
    assert _judged(-5.0, TEST_TCH_M + 21.0, glide=True)[0] == "landed"
    kind, _, crossing = _judged(-5.0, TEST_TCH_M + 23.0, glide=True)
    assert kind == "landing_failed" and crossing["evaluation"]["violations"] == ["vertical"]
    # speed: the flown type's published window at the crossing's mass; its lower edge × √n at a load factor n above 1
    low, high = graded["speed_bounds_mps"]
    assert low < graded["speed_mps"] < high
    for speed_mps in (low - 0.5, high + 0.5):
        kind, _, crossing = _judged(-5.0, TEST_TCH_M, glide=True, speed_mps=speed_mps)
        assert kind == "landing_failed" and crossing["evaluation"]["violations"] == ["speed"]
    kind, _, crossing = _judged(-5.0, TEST_TCH_M, glide=True, speed_mps=low + 0.5, load_factor=1.2)
    assert kind == "landing_failed" and crossing["evaluation"]["violations"] == ["speed"]
    assert crossing["evaluation"]["speed_bounds_mps"][0] == pytest.approx(low * math.sqrt(1.2))


def test_the_landing_verdict_is_the_evaluations_on_the_crossing_record():
    """`landing_verdict` grades the flight's state at the interpolated crossing (the evaluation reads it as the terminal
    state), its load factor the actuators' at the start of the crossing's cycle, the flown type its speed window's."""
    from judge.landing import LOAD_FACTOR, landing_verdict

    geometry = _parallels()
    e = np.array([-3000.0, -40.0, 30.0])
    height = 100.0 + TEST_TCH_M + 4.0 + np.maximum(-e, 0.0) * math.tan(math.radians(3.0))
    states = _hand_states(e, np.full(3, -12.0), height, 91.0, -math.radians(3.0), geometry)
    actuators = np.zeros((3, 3))
    actuators[:, LOAD_FACTOR] = [1.0, 1.05, 1.3]          # the crossing's cycle starts at row 1: its load factor
    fraction = 40.0 / 70.0
    context = geometry.candidates[0].evaluation
    graded = landing_verdict(states, actuators, 2, fraction, 1.0, context, HAND_TYPE)
    assert graded["verdict"] == "pass" and graded["load_factor"] == 1.05
    assert abs(graded["lateral_m"]) == pytest.approx(12.0, abs=0.01)
    # the crossing's height, interpolated between the rows: 4 m above the path at the row before, 40 m out
    assert graded["vertical_m"] == pytest.approx(4.0 + 40.0 * math.tan(math.radians(3.0)) * (1.0 - fraction), abs=0.01)
    # another type: its own window
    other = landing_verdict(states, actuators, 2, fraction, 1.0, context, "B738")
    assert other["speed_bounds_mps"] != graded["speed_bounds_mps"]
    # a crossing the evaluation does not read at its runway's threshold (27L's, 3 km on) is refused, never graded
    with pytest.raises(ValueError, match="the evaluation reads the crossing at row 1.571 as"):
        landing_verdict(states, actuators, 2, fraction, 1.0, geometry.candidates[3].evaluation, HAND_TYPE)


def test_a_crossing_wind_reads_the_flown_speed_as_a_ground_speed_at_the_crossings_utc():
    """With a `CrossingWind` the evaluation judges the flown speed plus the METAR headwind at row 0's UTC plus the
    crossing's time; without one the verdict is the one it always was."""
    from datetime import datetime, timedelta, timezone

    from judge.speed_gate import COMPUTED_AIRSPEED_ESTIMATE_CRITERION_ID, COMPUTED_GROUND_SPEED_CRITERION_ID
    from judge.wind import WindObservation, WindTable
    from judge.landing import CrossingWind, landing_verdict

    geometry = _parallels()
    e = np.array([-3000.0, -40.0, 30.0])
    height = 100.0 + TEST_TCH_M + 4.0 + np.maximum(-e, 0.0) * math.tan(math.radians(3.0))
    states = _hand_states(e, np.full(3, -12.0), height, 91.0, -math.radians(3.0), geometry)
    actuators = np.ones((3, 3))
    fraction = 40.0 / 70.0
    context = geometry.candidates[0].evaluation
    plain = landing_verdict(states, actuators, 2, fraction, 1.0, context, HAND_TYPE)
    assert plain["verdict"] == "pass" and "wind" not in plain
    headwind = plain["speed_bounds_mps"][1] - plain["speed_mps"] + 1.0     # 1 m/s of air above the window
    row0 = datetime(2026, 8, 12, tzinfo=timezone.utc)
    crossing = row0 + timedelta(seconds=1.0 + fraction)
    table = WindTable("XXX", [WindObservation(crossing + timedelta(minutes=10), context.runway_course_deg, headwind,
                                              None)])
    windy = landing_verdict(states, actuators, 2, fraction, 1.0, context, HAND_TYPE,
                            CrossingWind(table, row0.timestamp()))
    assert windy["verdict"] == "fail" and windy["violations"] == ["speed"]
    assert windy["speed_criterion"] == COMPUTED_AIRSPEED_ESTIMATE_CRITERION_ID
    assert windy["airspeed_estimate_mps"] == pytest.approx(plain["speed_mps"] + headwind)
    assert windy["wind"]["age_s"] == pytest.approx(600.0)                  # the crossing's own UTC placed the report
    late = landing_verdict(states, actuators, 2, fraction, 1.0, context, HAND_TYPE,
                           CrossingWind(table, row0.timestamp() - 3600.0))
    assert late["verdict"] == "pass" and late["speed_criterion"] == COMPUTED_GROUND_SPEED_CRITERION_ID
    assert late["wind"]["status"] == "unavailable"
    # the judge's outcome carries the wind to the crossing: a landing becomes a failed one, at the same row
    kind, row, judged = _judged(-5.0, TEST_TCH_M, glide=True)
    assert kind == "landed"
    gusty = WindTable("XXX", [WindObservation(row0, context.runway_course_deg, 30.0, None)])
    windy_kind, windy_row, windy_judged = _judged(-5.0, TEST_TCH_M, glide=True,
                                                  wind=CrossingWind(gusty, row0.timestamp()))
    assert (windy_kind, windy_row) == ("landing_failed", row)
    assert windy_judged["evaluation"]["violations"] == ["speed"] and "wind" not in judged["evaluation"]


def test_two_events_at_one_row_follow_the_tables_order():
    """§5.8: at one row the outcome is the first in the table's order — a stall before a landing, and an approach
    crossing of R before another runway's crossing on the same row."""
    from judge.landing import _outcome, flown_track

    one, geometry = spec(), instruction_airport()
    signals, _ = _downwind()
    flown, verdict, _ = _fly_sentence(signals)
    states = flown.states[0, : verdict.end_row + 1].numpy()
    track = flown_track(states, geometry)
    last = verdict.end_row
    runway = flown.runway[0, :last].numpy()
    go_around = flown.modes["go_around"][0, :last].numpy()
    stalled = np.zeros(len(states), dtype=bool)
    actuators = flown.actuators[0, : last + 1].numpy()
    args = (downwind_airport(geometry), one, HAND_TYPE)
    assert _outcome(states, actuators, flown.cycle_s, track, runway, go_around, stalled, *args)[:2] == ("landed", last)
    stalled[last] = True
    assert (_outcome(states, actuators, flown.cycle_s, track, runway, go_around, stalled, *args)[:2]
            == ("dynamics_failure", last))
    # 09 and a runway "08" on the same threshold, 10° apart: both planes crossed lined up at one row
    from vocabulary.airport import AirportGeometry

    ends = [{"ident": "09", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 90.0},
            {"ident": "08", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 80.0}]
    twin = AirportGeometry.from_dict(with_evaluation({
        "code": "KXXX", "reference": {"lat": 35.0, "lon": -78.0, "elevation_m": 100.0},
        "candidates": [{**end, "elevation_m": 100.0, "length_m": 3000.0, "vertical_path": TEST_VERTICAL_PATH}
                       for end in ends], "runway_ends": ends}))
    kind, _, crossing = _judged(-20.0, 15.0, glide=True, geometry=twin)
    assert kind == "landed" and crossing["runway_index"] == 0
    kind, _, crossing = _judged(-20.0, 15.0, glide=True, geometry=twin, runway=1)        # R = 08: 08 first
    assert kind == "landed" and crossing["runway_index"] == 1


def test_the_judge_fails_words_the_flown_track_falls_behind():
    _, verdict, _ = _fly_sentence(_downwind()[0], params=_params(bank_rate_deg_s=0.5))
    outside = [h for h in verdict.words["heading"] if h["rows"] and h["inside"] < h["rows"]]
    assert outside and not verdict.words["all_contained"] and not verdict.flew_the_sentence


def test_a_dynamics_failure_judges_its_words_only_on_the_states_before_it():
    from judge.landing import judge

    one, words, geometry = spec(), Words(spec()), instruction_airport()
    signals, _ = _downwind()
    flown, _, reading = _fly_sentence(signals)
    failed_at = 120
    states = flown.states.clone()
    states[0, failed_at:] = float("nan")
    broken = replace(flown, states=states, done_cycle=torch.tensor([failed_at - 1]))
    verdict = judge(broken, 0, downwind_airport(geometry), _said(reading.words, words, geometry), one.step_s,
                    signals, one, words, HAND_TYPE)
    assert verdict.outcome == "dynamics_failure" and verdict.end_row == failed_at
    judged = [h for h in verdict.words["heading"] if h["rows"] > 0]
    assert judged and all(h["inside"] == h["rows"] for h in judged)


def test_a_word_the_flight_never_reached_is_not_reached():
    signals, reading = _downwind()
    _, verdict, _ = _fly_sentence(signals, params=_params(timeout_factor=0.3))
    later = [i for i in _said(reading.words, Words(spec()), instruction_airport()) if i.row * 2.0 >= verdict.end_row]
    assert later and verdict.words["not_reached"] == len(later)


def test_the_word_count_leaves_out_the_words_the_judge_did_not_judge():
    from judge.landing import Verdict
    from ts_transformer.autopilot.replay import word_results

    heading = [{"row": 0, "rows": 5, "inside": 5}, {"row": 9, "rows": 3, "inside": 2}, {"row": 12, "rows": 0, "inside": 0}]
    words = {"not_reached": 0, "heading": heading, "vertical": [{"contained": True}],
             "speed": [{"contained": False}], "all_contained": False}
    judged, not_judged = word_results(Verdict("landed", 50, None, {}, words, flown_rows=51))
    assert not_judged == 1
    assert judged == [("heading", True), ("heading", False), ("altitude", True), ("speed", False)]


# ---- speed
def test_a_speed_word_is_flown_to_arrive_when_its_lead_runs_out():
    """§8.2 (R5.5, D8, T10): a speed word is reached L_v after it is heard, the change spread over the time left, at least
    one cycle; "unspecified" is the middle of the evaluation's speed window at the mass now (its lower edge raised by √n
    above 1 g, not lowered below it) and flown as a true airspeed, at least the stall (D3); under G it holds the airspeed
    heard at the go-around; a new word restarts the clock."""
    from aerodynamic_model.torch_dynamics import GRAVITY_MPS2, ISA_RHO0_KG_M3, isa_density

    params = _params()
    speed = DETAIL.Speed(_config(params, spec(speed_lead_s=6.0)), (60.0, 66.0, 70000.0))   # low, high (m/s), MALW (kg)

    def kin(airspeed):
        return DETAIL.Kin(e_m=0.0, n_m=0.0, height_m=100.0, speed_mps=airspeed, track_deg=90.0, gamma_rad=0.0,
                          ground_speed_mps=airspeed, mass_kg=60000.0)

    aero = [122.6, 2.5, 0.02, 0.04, 0.9, 0.2]

    def rate(word_mps, issued, time_s, go_around=False, unspecified=False, load=1.0, at=kin(90.0)):
        words = _words_now(go_around=go_around, speed_mps=word_mps, unspecified=unspecified,
                           issued_step=(0, 0, 0, 0, issued))
        return speed.rate(at, words, time_s, load, aero)

    assert rate(84.0, 1, 0.0)[0] == pytest.approx(-6.0 / 6.0)               # heard now: 6 m/s over the 6 s lead
    assert rate(84.0, 1, 3.0)[0] == pytest.approx(-6.0 / 3.0)               # half the lead left
    assert rate(84.0, 1, 9.0)[0] == pytest.approx(-6.0 / params.cycle_s)    # past it: one cycle
    density = float(isa_density(torch.tensor(100.0, dtype=F64)))
    scale, true = math.sqrt(60000.0 / 70000.0), math.sqrt(ISA_RHO0_KG_M3 / density)
    for load, raised in ((1.3, math.sqrt(1.3)), (0.9, 1.0)):
        own = (60.0 * scale * raised + 66.0 * scale + SPEED_GATE_UPPER_ADDITIVE_MS) / 2.0 * true
        assert rate(math.nan, 2, 10.0, unspecified=True, load=load)[0] == pytest.approx((own - 90.0) / 6.0)
    speed.hear_go_around(kin(90.0))
    assert rate(math.nan, 2, 30.0, go_around=True, unspecified=True, at=kin(80.0))[0] == pytest.approx(10.0)  # back to 90
    stall = math.sqrt(2.0 * 60000.0 * GRAVITY_MPS2 / (density * 122.6 * 2.5))
    accel, wanted, stall_floor = rate(30.0, 3, 40.0)
    assert stall_floor and accel == pytest.approx((stall - 90.0) / 6.0, rel=1e-3)
    assert wanted == pytest.approx((30.0 - 90.0) / 6.0)

def test_a_speed_step_is_flown_at_the_thrust_box_where_the_aircraft_cannot_slow_in_one_cycle():
    """§8.2: a step of 5 m/s down, then back up, on the downwind, with no lead: the law asks the step in one cycle; an
    A320's clean drag and its thrust floor cannot make it, the thrust box binds, and the step is made in seconds."""
    from vocabulary.interval import in_force

    signals, reading = _downwind()
    grid = reading.words[:60].copy()
    held = int(in_force(grid)[10, SPEED])
    grid[10:, SPEED] = UNCHANGED
    grid[10, SPEED], grid[30, SPEED] = held - 1, held
    flown, _, _ = _fly_sentence(signals, grid)
    airspeed = flown.states[0, :, 3].numpy()
    wanted = flown.wanted[0, :, 2].numpy()
    assert wanted[20] < -4.0 and wanted[60] > 4.0                                     # rows 10 and 30: one cycle
    assert flown.limits["thrust_min"][0, 20].item() and flown.limits["thrust_max"][0, 60].item()
    start = airspeed[20]
    assert abs(airspeed[20 + 15] - (start - 5.0)) < 1.0                               # 5 m/s down within 15 s


# ---- multi-aircraft batches and the single flight
def test_a_multi_aircraft_batch_flies_each_flight_from_its_own_start_as_it_flies_alone():
    from executor.executor import Executor, fly
    from executor.lateral import Runways
    from labeller.read import read_flight

    one, geometry = spec(), instruction_airport()
    words, params = Words(one), _params()
    flights = [instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, DOWNWIND_START_M, -400.0, 0.0)),
               instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, 1180.0, -900.0, 0.0))]
    grids = [read_flight(f, geometry, one, words).words for f in flights]
    physics = [_physics(f, geometry) for f in flights]
    limits = [len(g) * one.step_s * params.timeout_factor for g in grids]
    alone = [fly(inputs, Sentences([grid], words, step_s=one.step_s, device=CPU), runways,
                 charts, approach, params, words, time_limit_s=torch.tensor([limit], dtype=F64), reserve_s=0.0)
             for (inputs, runways, charts, approach), grid, limit in zip(physics, grids, limits)]
    step_rows = int(round(one.step_s / params.cycle_s))
    start = torch.tensor([0, 7 * step_rows])
    inputs = FlightInputs(*(torch.cat([getattr(p[0], name) for p in physics]) for name in (
        "initial_state", "aero_params", "frame_params", "max_thrust_n", "bypass_ratio")))
    executor = Executor(inputs, Runways.of([geometry] * 2, one, dtype=F64, device=CPU),
                        AirportCharts.of([geometry] * 2, dtype=F64, device=CPU), torch.cat([p[3] for p in physics]),
                        params, words, step_s=one.step_s, time_limit_s=torch.tensor(limits, dtype=F64),
                        start_cycle=start)
    sentences = Sentences(grids, words, step_s=one.step_s, device=CPU)
    first = inputs.initial_state[1].clone()
    heard = torch.zeros(2, dtype=F64)
    while executor.count < executor.cycles and not bool(executor.done.all()):
        own = executor.own_cycle()
        now_s = own.clamp(min=0).to(F64) * params.cycle_s
        heard = torch.where((own % step_rows == 0) & (own >= 0), now_s, heard)
        executor.cycle(sentences.at(heard), now_s)
        if executor.count <= start[1]:
            assert torch.equal(executor.state[1], first) and not bool(executor.done[1])
    together = executor.flown()
    for j, solo in enumerate(alone):
        done = int(solo.done_cycle[0])
        assert int(together.done_cycle[j]) == done
        assert torch.equal(together.states[j, :done + 2], solo.states[0, :done + 2])
        assert torch.equal(together.runway[j, :done + 1], solo.runway[0, :done + 1])
        for name in solo.modes:
            assert torch.equal(together.modes[name][j, :done + 1], solo.modes[name][0, :done + 1]), name


def test_words_spoken_to_a_multi_aircraft_batch_count_from_each_flights_first_step():
    from executor.sentence import Spoken

    words = Words(spec())
    every = np.zeros((2, len(COLUMNS)), dtype=np.int64)
    spoken = Spoken(2, words, step_s=2.0, device=CPU, start_step=np.array([0, 2]))
    half = every.copy()
    half[1, :] = UNCHANGED
    spoken.say(half)
    spoken.say(half)
    with pytest.raises(ValueError, match="step 0 must write every column"):
        spoken.say(half)
    later = every.copy()
    later[0, :] = UNCHANGED
    spoken.say(later)
    spoken.at(torch.tensor([2 * 2.0, 0.0], dtype=F64))
    said = spoken.sentences()
    assert said.shape == (2, 3, len(COLUMNS)) and (said[1, 1:] == UNCHANGED).all() and (said[1, 0] == 0).all()


@pytest.mark.parametrize("thrust_share", [1.0, 0.32, 0.2])
def test_the_single_flight_executor_flies_what_the_batch_flies(thrust_share):
    """§12.4: `executor.single` mirrors the batch's cycle — a go-around, a runway word and "no level-off" included —
    to round-off; with all of the A320's thrust, 32 % and 20 % of it, the go-around angle 15 s after the go-around is 3°,
    between its limits and 1.885° (D28; with 20 % the climb then trades the airspeed it cannot hold until the stall
    stops it — the speed law has only the thrust, §8.2)."""
    from executor import single
    from executor.executor import GO_AROUND_EXTRA_S, fly
    from executor.vertical import GO_AROUND_MAX_RAD, GO_AROUND_MIN_RAD

    words, params, geometry = Words(spec()), _params(), instruction_airport()
    signals, reading = _downwind()
    go = len(reading.words) - 15
    grid = _go_around(np.vstack([reading.words, np.full((60, len(COLUMNS)), UNCHANGED)]), go, words)
    grid[go + 40, RUNWAY] = 0
    grid[go + 42, ALTITUDE], grid[go + 42, ANGLE] = words.altitude_no_level_off, 3
    inputs, runways, charts, approach = _physics(signals, geometry)
    inputs = replace(inputs, max_thrust_n=inputs.max_thrust_n * thrust_share)
    limit = len(grid) * 2.0 * params.timeout_factor
    batch = fly(inputs, Sentences([grid], words, step_s=2.0, device=CPU), runways, charts,
                approach, params, words, time_limit_s=torch.tensor([limit], dtype=F64), reserve_s=GO_AROUND_EXTRA_S)
    climb = float(batch.states[0, go * 2 + 15, 5])
    expected = {1.0: GO_AROUND_MAX_RAD, 0.2: GO_AROUND_MIN_RAD}
    if thrust_share in expected:
        assert climb == pytest.approx(expected[thrust_share], abs=2e-3)
    else:
        assert GO_AROUND_MIN_RAD + 2e-3 < climb < GO_AROUND_MAX_RAD - 2e-3
    executor = single.SingleExecutor(inputs, geometry, tuple(approach[0].tolist()), params, words, step_s=2.0,
                                     time_limit_s=limit, reserve_s=GO_AROUND_EXTRA_S)
    sentence = single.Sentence(grid, words, step_s=2.0)
    for cycle in range(executor.cycles):
        executor.cycle(sentence.at(float(cycle - cycle % 2)), float(cycle))
        if executor.done:
            break
    flown = executor.flown()
    done = int(batch.done_cycle[0])
    assert int(flown.done_cycle[0]) == done
    assert np.abs(flown.states[0, :done + 2, 2].numpy() - batch.states[0, :done + 2, 2].numpy()).max() < 1e-6
    assert torch.equal(flown.runway[0, :done + 1], batch.runway[0, :done + 1])
    for name in batch.modes:
        assert torch.equal(flown.modes[name][0, :done + 1], batch.modes[name][0, :done + 1]), name


# ---- the spec, the hash and the replay
def test_the_executor_spec_is_written_once_with_no_digest_of_code(tmp_path):
    import json

    from executor import spec as executor_spec

    params = _params()
    source = {"python": "3", "git": {"head": "x", "dirty": False}}
    executor_spec.write_spec(tmp_path, params, "vocabulary", {"data": {}}, source)
    loaded, record = executor_spec.load_spec(tmp_path)
    assert loaded == params and record["sha256"] == executor_spec.params_sha256(params)
    assert record["schema"] == executor_spec.EXECUTOR_SPEC_SCHEMA and record["source"] == source
    with pytest.raises(FileExistsError):
        executor_spec.write_spec(tmp_path, params, "vocabulary", {}, source)
    assert executor_spec.params_sha256(replace(params, timeout_factor=2.0)) != record["sha256"]
    stored = json.loads((tmp_path / "spec.json").read_text())
    for broken, message in (({**stored, "params": {**stored["params"], "bank_rate_deg_s": 9.0}}, "do not hash"),
                            ({**stored, "params": {k: v for k, v in stored["params"].items()
                                                   if k != "timeout_factor"}}, "missing"),
                            ({**stored, "schema": "ts-executor-spec-v9"},
                             f"is not a {executor_spec.EXECUTOR_SPEC_SCHEMA} file")):
        (tmp_path / "spec.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=message):
            executor_spec.load_spec(tmp_path)
    # D77: the start rule is a parameter of the spec; the centred fit (A33's comparison only) is no spec's — not written,
    # and not opened
    centred = replace(params, start_rule="centred-fit-15s")
    with pytest.raises(ValueError, match="start rule 'centred-fit-15s' is none of"):
        executor_spec.write_spec(tmp_path / "centred", centred, "vocabulary", {}, source)
    (tmp_path / "spec.json").write_text(json.dumps({**stored, "params": executor_spec.params_to_dict(centred),
                                                    "sha256": executor_spec.params_sha256(centred)}))
    with pytest.raises(ValueError, match="start rule 'centred-fit-15s' is none of"):
        executor_spec.load_spec(tmp_path)
    from ts_transformer.experiments import executor_spec as runner

    with pytest.raises(SystemExit):                     # the runner takes a formal rule only
        runner.main(["--instructions", str(tmp_path), "--dir", str(tmp_path / "new"), "--start-rule", "centred-fit-15s"])
    assert not (tmp_path / "new").exists()


def test_an_executor_spec_is_opened_only_against_its_own_vocabulary_and_after_both_checks(tmp_path, monkeypatch):
    """D73: `open_executor` runs the labeller's and the executor's checks every time; either refusing refuses the spec,
    by the check's own message."""
    from ts_transformer.autopilot import conformance, replay
    from executor import spec as executor_spec
    from ts_transformer.tests.support import stand_in_checks

    one = spec()
    executor_spec.write_spec(tmp_path / "spec", _params(), one.sha256, {}, {"git": {"head": "x", "dirty": False}})
    monkeypatch.setattr(replay.artefact, "load_spec", lambda directory: one)
    stand_in_checks(monkeypatch)
    # both checks read the artefact's reference: a test artefact's is its source's (C32)
    monkeypatch.setattr(replay.artefact, "reference_artefact", lambda directory: tmp_path / "source")
    labelled, flown = replay.require_conforming_labeller, conformance.require_conforming_executor
    read: list = []
    monkeypatch.setattr(replay, "require_conforming_labeller", lambda directory: read.append(directory) or labelled(directory))
    monkeypatch.setattr(conformance, "require_conforming_executor",
                        lambda executor_dir, instructions, **kw: read.append(instructions) or flown(executor_dir, instructions))
    params, record, _ = replay.open_executor(tmp_path / "spec", tmp_path / "artefact")
    assert params == _params() and set(record["checks"]) == {"labeller", "executor"}       # recorded, information
    assert read == [tmp_path / "source", tmp_path / "source"]
    for module, name, message in ((replay, "require_conforming_labeller", "the labeller reads 1 of"),
                                  (conformance, "require_conforming_executor", "the executor flies spec's")):
        def refuse(*args, message=message, **kwargs):
            raise ValueError(message)
        with monkeypatch.context() as patched:
            patched.setattr(replay, "CHECKED", {})                     # a new process: the checks run again
            patched.setattr(module, name, refuse)
            with pytest.raises(ValueError, match=message):
                replay.open_executor(tmp_path / "spec", tmp_path / "artefact")
    monkeypatch.setattr(replay.artefact, "load_spec", lambda directory: spec(heading_tolerance_deg=4.0))
    with pytest.raises(ValueError, match="measured against vocabulary"):
        replay.open_executor(tmp_path / "spec", tmp_path / "artefact")


def test_candidates_json_carries_the_harvest_s_vertical_paths_and_the_evaluation_s_contexts(tmp_path):
    """D61: each candidate's vertical path, written into `candidates.json` from the harvest's runway data (the FAA CIFP
    and the plate's minima, KRDU), is the harvest's TCH, glidepath angle and DA, and the DA check on fixed flights gives
    the same result from the file as from the geometry built from the harvest; and its assessment context (THE LANDING)
    is the evaluation's own for that runway end (`trajectory_data_process.harvest.assessment_context.contexts_for_airport`), read back from the file
    unchanged."""
    from evaluation.cli import DEFAULT_CIFP, DEFAULT_CONFIG
    from trajectory_data_process.harvest.assessment_context import contexts_for_airport
    from trajectory_data_process.harvest.airports import load_airport
    from judge.landing import decision_check
    from labeller.airport import airport_geometry
    from vocabulary.airport import relative_to_runway
    from labeller.artefact import load_candidates, write_candidates

    airport = load_airport("KRDU", config_file=DEFAULT_CONFIG, cifp_file=DEFAULT_CIFP)
    runways = tuple(airport.runways)
    guided = [r for r in runways if r.threshold_crossing_height_m is not None and r.published_glidepath_deg is not None
              and r.published_minima.vertically_guided]
    built = airport_geometry("KRDU", runways)
    write_candidates(tmp_path, {"KRDU": built})
    stored = load_candidates(tmp_path)["KRDU"]
    assert stored == built
    by_ident, contexts = {r.ident: r for r in guided}, contexts_for_airport(airport)
    for candidate in stored.candidates:
        runway, path = by_ident[candidate.ident], candidate.vertical_path
        assert (path.crossing_height_m, path.glidepath_deg, path.decision_height_m) == (
            runway.threshold_crossing_height_m, runway.published_glidepath_deg, runway.decision_height_above_threshold_m)
        assert candidate.evaluation == contexts[("KRDU", candidate.ident)]
        assert candidate.evaluation.limits().vertical_lower_m is not None       # every candidate's vertical gate decides
    checked = 0
    for index, candidate in enumerate(stored.candidates):
        course = math.radians(candidate.course_deg)
        along = np.arange(-6000.0, 1.0, 70.0)                              # a straight-in on the course, 3°, to it
        e = candidate.threshold_e_m + along * math.sin(course)
        n = candidate.threshold_n_m + along * math.cos(course)
        path = candidate.vertical_path
        height = candidate.elevation_m + path.crossing_height_m + np.maximum(-along, 0.0) * math.tan(math.radians(3.0))
        for below in (5.0, 30.0):
            relative = relative_to_runway(e, n, np.full(len(e), candidate.course_deg), height - below, candidate)
            from_file = decision_check(relative, range(1, len(e)), stored, index, spec())
            assert from_file == decision_check(relative, range(1, len(e)), built, index, spec())
            checked += from_file is not None
    assert checked == 2 * len(stored.candidates)


def test_a_flight_is_flown_on_its_own_or_a_stand_ins_dynamics_only_with_a_published_approach_speed(monkeypatch):
    from ts_transformer.autopilot import replay

    def series(resolved, dynamics):
        source = {"resolved_typecode": resolved, "dynamics_typecode": dynamics}
        return SimpleNamespace(scenario=SimpleNamespace(source=source, initial=SimpleNamespace(m=62000.0),
                                                        has_dynamics=dynamics is not None))

    assert replay.group_of(series("A320", "A320")) == replay.OWN
    assert replay.group_of(series(None, None)) == "no identified type"
    assert replay.group_of(series("GLF4", "CRJ9")) == replay.STAND_IN
    assert replay.group_of(series("PC12", None)) == "no aircraft dynamics"
    # the speed the flight reads is the flown type's (`replay.flight_approach_speeds`): only that type must publish one
    monkeypatch.setattr(replay, "approach_speeds", lambda typecode: (math.nan,) * 3 if typecode == "GLF4" else (1.0,) * 3)
    assert replay.group_of(series("GLF4", "CRJ9")) == replay.STAND_IN
    assert replay.group_of(series("CRJ9", "GLF4")) == "flown type publishes no approach speed"
    assert replay.group_of(series("GLF4", "GLF4")) == "flown type publishes no approach speed"


def _batch(signals, reading, interval_s=2.0):
    from ts_transformer.autopilot import replay

    geometry, words = instruction_airport(), Words(spec())
    sentence = replay.sentence_on_interval(reading, signals, interval_s, geometry, words)
    return replay.Batch(indices=[0], signals=[replay.from_row(signals, sentence.first_row)], observed=[signals],
                        series=[], readings=[reading],
                        sentences=[sentence], row_interval_s=interval_s, geometries=[downwind_airport(geometry)],
                        approach_speeds=[], typecodes=[HAND_TYPE], groups=[replay.OWN], drawn={})


def test_a_sentence_on_a_coarser_interval_starts_on_its_utc_grid():
    """§4.8 (D11, D25): the batch's sentence is the labelled one at 2 s; at 4 s it starts on the first row on a UTC
    multiple of 4 s, the observed flight from there."""
    signals, reading = _downwind()
    two = _batch(signals, reading).sentences[0]
    assert two.first_row == 0 and np.array_equal(two.grid, reading.words)
    assert [(i.column, i.value, i.row) for i in two.instructions] == [
        (i.column, i.value, i.row) for i in sorted(reading.instructions, key=lambda i: (i.row, i.column))]
    shifted = replace(signals, entry_time_utc="2026-06-01T11:00:02Z")
    batch = _batch(shifted, reading, 4.0)
    four = batch.sentences[0]
    assert four.first_row == 1 and len(four.grid) == len(range(1, len(reading.words), 2))
    assert batch.signals[0].e_m[0] == signals.e_m[1] and batch.signals[0].entry_time_utc == "2026-06-01T11:00:04Z"


def test_a_batch_readout_counts_what_was_flown_and_how_far_it_lies_from_the_observed_track():
    from ts_transformer.autopilot import replay

    signals, reading = _downwind()
    flown, verdict, _ = _fly_sentence(signals)
    batch = _batch(signals, reading)
    summary = replay.summary([verdict])
    judged = replay.word_results(verdict)[0]
    assert summary["outcomes"] == {"landed": 1} and summary["words_judged"] == len(judged)
    assert summary["words_inside_share"] == 1.0 and summary["words_inside_share_by_column"]["heading"] == 1.0
    assert summary["decision_checks"] == {"approach_crossings": 1, "no_da_point": 0, "passed": 1,
                                          "lateral_failed": 0, "vertical_failed": 0}
    assert summary["landing_evaluations"] == {"approach_crossings": 1, "passed": 1, "lateral_failed": 0,
                                              "vertical_failed": 0, "speed_failed": 0}
    aligned = replay.alignment(batch, flown, [verdict])
    assert aligned["mean_horizontal_distance_m"]["p50"] < 1000.0 and aligned["mean_vertical_distance_m"]["p50"] < 60.0
    landing = aligned["landing_time_minus_observed_s"]
    observed = (len(reading.words) - 1) * 2.0 + 400.0 / 75.0
    assert landing["n"] == 1 and landing["p50"] == pytest.approx(verdict.crossing["at_row"] - observed)


def test_a_replayed_flight_becomes_a_control_record_and_the_readout_reads_no_criterion():
    from ts_transformer.campaign.executor_records import executor_track
    from ts_transformer.experiments.executor_replay import readout_table

    signals, _ = _downwind()
    flown, verdict, _ = _fly_sentence(signals)
    inputs, _ = _a320([[0.0] * 7])
    series = _observed_series(instruction_airport())
    track = executor_track(flown, 0, verdict, inputs, series)
    assert track.anchor == 0 and track.n_steps == verdict.end_row == len(track.controls)
    assert track.truncated_at_threshold and not track.horizon_capped
    actual = flown.actuators[0, : track.n_steps].numpy()          # the record's newtons: what the actuators flew
    assert np.array_equal(track.controls[:, 1:], actual[:, 1:])
    assert track.controls[:, 0] == pytest.approx(actual[:, 0] * float(inputs.max_thrust_n[0]), rel=1e-15)
    base = {"airport": "KXXX", "group": "own dynamics", "stratum": "vectored", "words_not_reached": 0,
            "heading_words_not_judged": 0,
            "crossing": None, "speed_words": 2, "largest_along_m": None}
    rows = [{**base, "kind": "with go-around", "outcome": "landed", "speed_words": 4, "largest_along_m": np.float64(1500.0),
             "words": [("heading", True)] * 9 + [("altitude", False)], "observed_verdict": "pass",
             "replay_verdict": "pass",
             "crossing": {"decision": {"passed": True}, "evaluation": {"verdict": "pass", "violations": []}}},
            {**base, "kind": "without go-around", "outcome": "landing_failed", "words": None,
             "observed_verdict": "fail", "replay_verdict": "fail",
             "crossing": {"decision": None, "evaluation": {"verdict": "fail", "violations": ["lateral", "speed"]}}}]
    table = readout_table(rows, closed_loop_rows=False)
    cell = table["own dynamics"]["all"]["all"]["all"]
    assert (cell["flights"], cell["landed"], cell["words_inside"]) == (2, 0.5, 0.9)
    assert cell["words_inside_by_column"] == {"heading": 1.0, "altitude": 0.0, "speed": None}
    assert cell["decision_checks"] == {"n": 2, "no_da_point": 1, "passed": 1}
    assert cell["landing_evaluations"] == {"approach_crossings": 2, "passed": 1, "lateral_failed": 1,
                                           "vertical_failed": 0, "speed_failed": 1}
    assert table["own dynamics"]["KXXX"]["vectored"]["with go-around"]["flights"] == 1
    assert "clears" not in cell
    json.dumps(table)                                                         # numpy scalars would not write
    assert cell["along_the_path"] == {"speed_words_per_sentence": 3.0, "flights": 1,
                                      "largest_along_m": {"p50": 1500.0, "p90": 1500.0}, "farther_than_1_km": 1}


def _observed_series(geometry):
    from aerodynamic_model.coordinate_frames import ENUFrame
    from ts_transformer.data.series import FlightSeries

    candidate = geometry.candidates[0]
    lat, lon = geometry.frame.latlon_from_horizontal(candidate.threshold_e_m, candidate.threshold_n_m)
    scenario = SimpleNamespace(source={"arr_airport": "KXXX", "runway": "09", "resolved_typecode": "A320"},
                               initial=SimpleNamespace(m=62000.0),
                               target=SimpleNamespace(latitude=lat, longitude=lon, psi=0.0),
                               aircraft=SimpleNamespace(code="A320"))
    return FlightSeries(flight_id="TEST1", scenario=scenario, frame=ENUFrame(lat0=lat, lon0=lon, alt0=candidate.elevation_m),
                        times=np.zeros(1), values=np.zeros((1, 6)))


def test_draw_reads_a_seeded_permutation_until_each_airport_is_full(monkeypatch):
    from ts_transformer.autopilot import replay

    flights = [SimpleNamespace(airport="KAAA" if i % 3 else "KBBB", dataset_id=f"F{i}") for i in range(30)]
    stored = [np.full((3, len(COLUMNS)), i, dtype=np.int16) for i in range(30)]
    sentences = {"signal_index": np.arange(30), "offsets": np.arange(31) * 3,
                 "words": np.concatenate(stored), "runway_index": np.zeros(30, dtype=np.int64)}
    typecode = {i: ("A320", "A320") if i % 4 else ("CRJ7", "A320") for i in range(30)}
    geometries = {code: SimpleNamespace(code=code, candidates=(SimpleNamespace(
        ident="09", vertical_path=SimpleNamespace(crossing_height_m=15.0)),)) for code in ("KAAA", "KBBB")}
    monkeypatch.setattr(replay, "load_candidates", lambda d: geometries)
    monkeypatch.setattr(replay, "load_signals", lambda d, split: flights)
    monkeypatch.setattr(replay, "load_sentences", lambda d, split, spec: sentences)
    monkeypatch.setattr(replay, "rebuild_series", lambda d, items: [SimpleNamespace(scenario=SimpleNamespace(
        source=dict(zip(("resolved_typecode", "dynamics_typecode"), typecode[int(f.dataset_id[1:])])),
        initial=SimpleNamespace(m=60000.0), has_dynamics=True)) for f in items])
    reread = {"differ": None}
    monkeypatch.setattr(replay, "read_flight", lambda f, g, s, w: SimpleNamespace(
        words=stored[int(f.dataset_id[1:])] + (1 if f.dataset_id == reread["differ"] else 0), runway_index=0))
    monkeypatch.setattr(replay, "batch_of", lambda drawn, keep, readings, interval, words: drawn)
    one, words = spec(), Words(spec())
    first = replay.draw(Path("x"), "train", one, words, per_airport=3, seed=5, row_interval_s=2.0)
    again = replay.draw(Path("x"), "train", one, words, per_airport=3, seed=5, row_interval_s=2.0)
    assert [f.dataset_id for f in first.signals] == [f.dataset_id for f in again.signals]
    assert Counter(f.airport for f in first.signals) == {"KAAA": 3, "KBBB": 3}
    with pytest.raises(ValueError, match="too few eligible flights"):
        replay.draw(Path("x"), "train", one, words, per_airport=9, seed=5, row_interval_s=2.0)
    reread["differ"] = first.signals[0].dataset_id
    with pytest.raises(ValueError, match="differs from the stored one"):
        replay.draw(Path("x"), "train", one, words, per_airport=3, seed=5, row_interval_s=2.0)


def test_a_sentence_on_a_coarser_interval_is_flown_and_judged_on_its_own_rows():
    """§4.8: at Δ = 4 s from the first row on a UTC multiple of 4 s the executor hears a row every 4 s, and the judge
    files each word at the flown row (the data's 2 s) where it was heard: every heading word is judged."""
    from executor.executor import fly
    from judge.landing import judge

    one, words, params, geometry = spec(), Words(spec()), _params(), instruction_airport()
    signals, reading = _downwind()
    shifted = replace(signals, entry_time_utc="2026-06-01T11:00:02Z")
    batch = _batch(shifted, reading, 4.0)
    sentence, observed = batch.sentences[0], batch.signals[0]
    assert sentence.first_row == 1
    inputs, runways, charts, approach = _physics(observed, geometry)
    flown = fly(inputs, Sentences([sentence.grid], words, step_s=4.0, device=CPU), runways, charts, approach,
                params, words, time_limit_s=torch.tensor([len(sentence.grid) * 4.0 * 1.5], dtype=F64), reserve_s=0.0)
    verdict = judge(flown, 0, downwind_airport(geometry), sentence.instructions, 4.0, observed, one, words, HAND_TYPE)
    headings = [h for h in verdict.words["heading"] if h["rows"]]
    assert len(headings) == sum(i.column == HEADING for i in sentence.instructions)
    assert verdict.outcome in ("landed", "landing_failed")


def test_the_executor_levels_a_word_at_its_level_above_the_airport_elevation():
    """D58, §5.5: a level word T is flown at T + E MSL — the downwind's word at the test airport (E = 60 m) and the
    same flight 128 m higher at the airport raised to E = 188 m: one word, held 128 m apart; the single-flight executor
    holds it there too."""
    from executor import single
    from executor.executor import fly
    from labeller.read import read_flight

    one, words, params = spec(), Words(spec()), _params()
    low = instruction_airport()
    signals, reading = _downwind()
    for geometry in (low, raised_airport(low, 188.0)):
        rise = geometry.elevation_m - low.elevation_m
        moved = replace(signals, altitude_m=signals.altitude_m + rise)
        grid = read_flight(moved, geometry, one, words).words
        assert np.array_equal(grid, reading.words)
        level = words.altitude_msl_m(int(grid[0, ALTITUDE]), geometry.elevation_m)
        assert level == 1020.0 + geometry.elevation_m
        inputs, runways, charts, approach = _physics(moved, geometry)
        limit = len(grid) * 2.0 * params.timeout_factor
        flown = fly(inputs, Sentences([grid], words, step_s=2.0, device=CPU), runways, charts, approach, params, words,
                    time_limit_s=torch.tensor([limit], dtype=F64), reserve_s=0.0)
        assert flown.states[0, 10:100, 2].numpy() == pytest.approx(level, abs=0.5)      # the downwind, level
        alone = single.SingleExecutor(inputs, geometry, tuple(approach[0].tolist()), params, words, step_s=2.0,
                                      time_limit_s=limit, reserve_s=0.0)
        sentence = single.Sentence(grid, words, step_s=2.0)
        for cycle in range(100):
            alone.cycle(sentence.at(float(cycle)), float(cycle))
        assert alone.flown().states[0, 10:100, 2].numpy() == pytest.approx(level, abs=0.5)


def test_an_open_loop_replay_says_each_word_on_its_own_row():
    """D57: one word clock — a sentence at Δ = 4 s is said on its own rows: each word heard on the cycle that starts its
    row (row × 4 cycles), whatever the executor's pace."""
    from executor.executor import fly
    from judge.landing import words_said

    one, words, params, geometry = spec(), Words(spec()), _params(), instruction_airport()
    signals, reading = _downwind()
    batch = _batch(replace(signals, entry_time_utc="2026-06-01T11:00:02Z"), reading, 4.0)
    sentence, observed = batch.sentences[0], batch.signals[0]
    # a window whose middle is 60 m/s at 62 t and 1 g: slower than observed
    middle = 60.0 - SPEED_GATE_UPPER_ADDITIVE_MS / 2
    inputs, runways, charts, approach = _physics(observed, geometry, approach=(middle, middle, 62000.0))
    flown = fly(inputs, Sentences([sentence.grid], words, step_s=4.0, device=CPU), runways, charts, approach, params,
                words, time_limit_s=torch.tensor([len(sentence.grid) * 4.0 * 1.5], dtype=F64), reserve_s=0.0)
    done = int(flown.done_cycle[0])
    assert np.array_equal(flown.sentence_s[0, :done + 1].numpy(), np.arange(done + 1) * params.cycle_s)
    said = words_said(flown, 0, sentence.instructions, 4.0, one, done + 1)
    heard = [cycle for word, cycle in zip(sentence.instructions, said.cycles) if word.row * 4 <= done]
    assert heard == [word.row * 4 for word in sentence.instructions if word.row * 4 <= done] and len(heard) > 10


def test_a_multi_aircraft_batch_with_go_arounds_flies_each_as_it_flies_alone():
    """Executor design §12.4 with D10: two flights, each with a go-around and a runway word after it, staggered by 7
    steps — each flies what it flies alone, its time limit grown by its own go-around."""
    from executor.executor import GO_AROUND_EXTRA_S, Executor, fly
    from executor.lateral import Runways

    one, geometry = spec(), instruction_airport()
    words, params = Words(one), _params()
    signals, reading = _downwind()
    grids = []
    for go in (len(reading.words) - 15, len(reading.words) - 25):
        grid = _go_around(np.vstack([reading.words, np.full((60, len(COLUMNS)), UNCHANGED)]), go, words)
        grid[go + 30, RUNWAY] = 0
        grids.append(grid)
    physics = _physics(signals, geometry)
    limits = [len(g) * one.step_s * params.timeout_factor for g in grids]
    alone = [fly(physics[0], Sentences([g], words, step_s=2.0, device=CPU), physics[1],
                 physics[2], physics[3], params, words, time_limit_s=torch.tensor([limit], dtype=F64),
                 reserve_s=GO_AROUND_EXTRA_S) for g, limit in zip(grids, limits)]
    inputs = FlightInputs(*(torch.cat([getattr(physics[0], name)] * 2) for name in (
        "initial_state", "aero_params", "frame_params", "max_thrust_n", "bypass_ratio")))
    executor = Executor(inputs, Runways.of([geometry] * 2, one, dtype=F64, device=CPU),
                        AirportCharts.of([geometry] * 2, dtype=F64, device=CPU), torch.cat([physics[3]] * 2), params,
                        words, step_s=2.0, time_limit_s=torch.tensor(limits, dtype=F64),
                        start_cycle=torch.tensor([0, 14]), reserve_s=GO_AROUND_EXTRA_S)
    sentences = Sentences(grids, words, step_s=2.0, device=CPU)
    heard = torch.zeros(2, dtype=F64)
    while executor.count < executor.cycles and not bool(executor.done.all()):
        own = executor.own_cycle()
        now_s = own.clamp(min=0).to(F64) * params.cycle_s
        heard = torch.where((own % 2 == 0) & (own >= 0), now_s, heard)
        executor.cycle(sentences.at(heard), now_s)
        executor.halt(executor.done)
    together = executor.flown()
    assert executor.time_limit_s.tolist() == pytest.approx([limit + GO_AROUND_EXTRA_S for limit in limits])
    for j, solo in enumerate(alone):
        done = int(solo.done_cycle[0])
        assert int(together.done_cycle[j]) == done
        assert torch.equal(together.states[j, :done + 2], solo.states[0, :done + 2])
        for name in solo.modes:
            assert torch.equal(together.modes[name][j, :done + 1], solo.modes[name][0, :done + 1]), name


# ---- where a flight ends (D79), the bank from the first cycle (D84), the airport's chart (D81)
def _end_airport():
    """`instruction_airport` with a second candidate "09B" on 09's centreline, 3 km before its threshold, its course 10°
    off 09's (not a parallel, still lined up for a flight on 09's final, which crosses 09B's threshold plane first); the
    reference point moved 1.5 km east and 0.8 km north of 09's threshold (the airport frame's origin is no threshold)."""
    from vocabulary.airport import AirportGeometry

    geometry = instruction_airport()
    data = geometry.to_dict()
    other = {**data["candidates"][0], "ident": "09B", "threshold_e_m": -3000.0, "course_deg": 80.0}
    data["candidates"].append(other)
    data["runway_ends"].append({key: other[key] for key in ("ident", "threshold_e_m", "threshold_n_m", "course_deg")})
    for item in (*data["candidates"], *data["runway_ends"]):
        item["threshold_e_m"] -= 1500.0
        item["threshold_n_m"] -= 800.0
    return AirportGeometry.from_dict(data)


def _east_flight(geometry, speed_mps, *, e_m=-6500.0, height_m=400.0, track_deg=90.0):
    """One A320 flying east level from ``e_m`` on 09's centreline at ``height_m`` MSL: its inputs (the airport's chart,
    D81), approach speed and a sentence of one row — runway 09, its course, its level, its speed."""
    from executor.speed import approach_speeds

    words = Words(spec())
    aircraft = aircraft_for_code("A320")
    aero = aero_params_for_aircraft(aircraft)
    lat, lon = geometry.frame.latlon_from_horizontal(e_m, -800.0)                 # on 09's centreline
    inputs = FlightInputs(
        initial_state=torch.tensor([[lat, lon, height_m, speed_mps, math.radians(90.0 - track_deg), 0.0, 62000.0]],
                                   dtype=F64),
        aero_params=torch.tensor([[aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall]], dtype=F64),
        frame_params=torch.tensor(np.array([frame_params(geometry)]), dtype=F64),
        max_thrust_n=torch.tensor([aircraft.engine.max_thrust_total_n], dtype=F64),
        bypass_ratio=torch.tensor([math.nan], dtype=F64))
    grid = np.array([[0, words.heading_class(90.0, 90.0), words.altitude_index(height_m - geometry.elevation_m), 0,
                      words.speed_index(max(speed_mps, words.spec.speed_min_mps))]], dtype=np.int64)
    return inputs, approach_speeds("A320"), grid, words


def _three_ways(geometry, inputs, approach, grid, words, *, limit_s=200.0):
    """The flight flown in each of the executor's three ways, each to its end: ``{way: (done cycle, Flown)}``."""
    from executor import single
    from executor.executor import Executor, fly
    from executor.lateral import Runways

    params = _params()
    runways, charts = Runways.of([geometry], spec(), dtype=F64, device=CPU), AirportCharts.of([geometry], dtype=F64,
                                                                                            device=CPU)
    ias, limit = torch.tensor([approach], dtype=F64), torch.tensor([limit_s], dtype=F64)
    out = {}
    flown = fly(inputs, Sentences([grid], words, step_s=2.0, device=CPU), runways, charts, ias, params, words,
                time_limit_s=limit, reserve_s=0.0)
    out["batch"] = (int(flown.done_cycle[0]), flown)
    staggered = Executor(inputs, runways, charts, ias, params, words, step_s=2.0, time_limit_s=limit,
                         start_cycle=torch.tensor([3]), reserve_s=0.0)
    sentences = Sentences([grid], words, step_s=2.0, device=CPU)
    for _ in range(staggered.cycles):
        sentence_s = staggered.own_cycle().clamp(min=0).to(F64) * params.cycle_s
        staggered.cycle(sentences.at(sentence_s), sentence_s)
        if bool(staggered.done.all()):
            break
    flown = staggered.flown()
    out["staggered"] = (int(flown.done_cycle[0]), flown)
    flown, _ = single.fly(inputs, geometry, approach, grid, params, words, step_s=2.0, time_limit_s=limit_s,
                          reserve_s=0.0)
    out["single"] = (int(flown.done_cycle[0]), flown)
    return out


def test_a_crossing_of_another_candidate_and_the_stall_cut_off_end_the_flight_in_every_way():
    """D79: the executor ends a flight where the judge ends it — a lined-up crossing of another candidate with G false
    ends it at that cycle, and so does a cycle the dynamics' stall cut-off bound in — in the single-aircraft batch, the
    multi-aircraft batch and the single flight alike; the start's `Loop.step` gives it as done there."""
    from judge.landing import outcome_of
    from ts_transformer.autopilot.start import Loop

    geometry = _end_airport()
    for speed_mps, outcome in ((75.0, "crossed_other_runway"), (40.0, "dynamics_failure")):
        inputs, approach, grid, words = _east_flight(geometry, speed_mps)
        ends = _three_ways(geometry, inputs, approach, grid, words)
        cycles = {way: cycle for way, (cycle, _) in ends.items()}
        assert len(set(cycles.values())) == 1, cycles
        done = cycles["batch"]
        for way, (_, flown) in ends.items():
            ended = outcome_of(flown, 0, geometry, words.spec, HAND_TYPE)
            assert (ended.outcome, ended.end_row) == (outcome, done + 1), way      # the judge's end is the executor's
            with pytest.raises(ValueError, match="D79"):                    # an executor that flew past the end
                outcome_of(replace(flown, done_cycle=flown.done_cycle + 3), 0, geometry, words.spec, HAND_TYPE)
        if outcome == "crossed_other_runway":
            assert done == pytest.approx(2000.0 / 75.0, abs=1.5)        # at 09B's plane, 2 km on: not flown on to 09
        else:
            assert done == 0                                            # the first cycle stalls
        loop = Loop(inputs, [geometry], [approach], [HAND_TYPE], [200.0], _params(), words, interval_s=2.0,
                    most_go_arounds=0, device=CPU)
        row, steps = grid[0], 0
        while True:
            _, finished = loop.step(row[None, :])
            steps += 1
            if finished[0]:
                break
            row = np.full(5, UNCHANGED, dtype=np.int64)
        assert steps == done // 2 + 1 and loop.outcome(0).outcome == outcome


def test_a_copy_of_a_staggered_batch_flies_as_its_originals():
    """D97 (2): `Executor.take` of a multi-aircraft batch (each flight from its own cycle) — taken while one flight flies
    and one still waits for its first cycle, in the other order — flies on as the originals do, and records it alike."""
    from dataclasses import fields

    from ts_transformer.autopilot.conformance import STATE_BOUND_M
    from executor.executor import Executor
    from executor.lateral import Runways

    geometry = _end_airport()
    first, approach, first_grid, words = _east_flight(geometry, 75.0, e_m=-21500.0, height_m=1500.0)
    second, _, second_grid, _ = _east_flight(geometry, 80.0, e_m=-18000.0, height_m=1200.0)
    first_grid[0, HEADING] = words.heading_class(150.0, 90.0)                  # a turn right while the other waits
    grids = [first_grid, second_grid]
    params = _params()
    inputs = FlightInputs(**{f.name: torch.cat([getattr(first, f.name), getattr(second, f.name)])
                             for f in fields(FlightInputs)})
    executor = Executor(inputs, Runways.of([geometry] * 2, spec(), dtype=F64, device=CPU),
                        AirportCharts.of([geometry] * 2, dtype=F64, device=CPU),
                        torch.tensor([approach, (approach[0] + 6.0, approach[1] + 6.0, approach[2])], dtype=F64),  # apart
                        params, words, step_s=2.0,
                        time_limit_s=torch.tensor([120.0, 150.0], dtype=F64), start_cycle=torch.tensor([0, 9]),
                        reserve_s=0.0)

    def fly(flying: Executor, picks: list[int], cycles: int | None = None) -> None:
        sentences = Sentences([grids[i] for i in picks], words, step_s=2.0, device=CPU)
        while flying.count < flying.cycles and not bool(flying.done.all()) and (cycles is None or cycles > 0):
            sentence_s = flying.own_cycle().clamp(min=0).to(F64) * params.cycle_s
            flying.cycle(sentences.at(sentence_s), sentence_s)
            cycles = None if cycles is None else cycles - 1

    fly(executor, [0, 1], cycles=5)
    assert int(executor.own_cycle()[1]) < 0                                     # the second has not started
    copy = executor.take(torch.tensor([1, 0]))
    fly(executor, [0, 1])
    fly(copy, [1, 0])
    one, other = executor.flown(), copy.flown()
    for j, i in enumerate([1, 0]):
        assert int(one.done_cycle[i]) == int(other.done_cycle[j])
        cycles = min(one.states.shape[1], other.states.shape[1])
        assert float((one.states[i, :cycles] - other.states[j, :cycles]).abs().max()) <= STATE_BOUND_M
        assert torch.equal(one.runway[i, :min(one.runway.shape[1], other.runway.shape[1])],
                           other.runway[j, :min(one.runway.shape[1], other.runway.shape[1])])


def test_the_bank_starts_level_and_moves_at_the_roll_rate_from_the_first_cycle():
    """D84, §4.4: the bank starts at 0 and its limit and roll rate hold from the first cycle — a heading word 90° right at
    the first row rolls the ACTUAL bank (the plant's actuator) at most p in each cycle, the first included, at once, in
    the three ways to fly; the commands lead it by τ_φ ρ."""
    params = _params()
    geometry = _end_airport()
    inputs, approach, grid, words = _east_flight(geometry, 75.0, e_m=-21500.0, height_m=1500.0)
    grid[0, HEADING] = words.heading_class(180.0, 90.0)                       # turn right to south
    roll = math.radians(params.bank_rate_deg_s)
    first = roll * params.bank_time_constant_s * (1.0 - math.exp(-params.cycle_s / params.bank_time_constant_s))
    for way, (_, flown) in _three_ways(geometry, inputs, approach, grid, words, limit_s=30.0).items():
        bank = flown.actuators[0, :21, 1].numpy()
        assert bank[0] == 0.0
        assert np.abs(np.diff(bank)).max() <= roll * params.cycle_s + 1e-3, way           # RK4 against the exact lag
        assert abs(bank[1]) == pytest.approx(first, rel=1e-3), way                        # it does roll at once


def test_the_executor_inputs_hold_the_airport_s_chart_not_the_landed_runway(monkeypatch):
    """D81: the chart the dynamics integrate in is the airport reference at E — the same for flights landed on two
    runways of one airport — and no input holds the landed runway's threshold or TCH."""
    from labeller.flights import flight_inputs

    geometry = _end_airport()
    signals = instruction_flight(*fly_legs([(30, 0.0, 75.0, 0.0)], 90.0, 400.0, -5000.0, 0.0))
    aircraft = aircraft_for_code("A320")

    def series(runway):
        scenario = SimpleNamespace(dynamics=lambda purpose: (aircraft, aero_params_for_aircraft(aircraft)),
                                   initial=SimpleNamespace(m=62000.0), source={"runway": runway})
        return SimpleNamespace(dataset_id=signals.dataset_id, scenario=scenario)

    inputs = flight_inputs([series("09"), series("09B")], [signals, signals], [8, 8], [geometry, geometry],
                           "trailing-fit-8s", device=CPU)
    expected = [geometry.frame.lat0, geometry.frame.lon0, geometry.elevation_m, 0.0]
    assert inputs.frame_params.tolist() == [expected, expected]
    assert torch.equal(inputs.initial_state[0], inputs.initial_state[1])
    for c in geometry.candidates:                                      # no threshold, no threshold crossing height
        lat, lon = geometry.frame.latlon_from_horizontal(c.threshold_e_m, c.threshold_n_m)
        assert not np.isclose(inputs.frame_params[:, :2].numpy(), [lat, lon], rtol=0.0, atol=1e-5).all(axis=1).any()
        assert (inputs.frame_params[:, 2] != c.elevation_m + c.vertical_path.crossing_height_m).all()


def test_the_behaviour_check_refuses_a_law_that_reads_a_vertical_path(monkeypatch):
    """D81: the way ``moved`` (every candidate's vertical path changed, the dynamics' chart moved) flies the executor's
    flights as the single-aircraft batch does — and finds a test law that reads the threshold crossing height."""
    from ts_transformer.autopilot import conformance, replay
    from executor import lateral
    from ts_transformer.tests.test_closed_loop import _batch

    batch, _, words = _batch()
    batch.geometries = [downwind_airport(batch.geometries[0])]
    from ts_transformer.tests.support import executor_inputs

    monkeypatch.setattr(replay.Batch, "inputs", lambda self, rule, device, airframe="fleet": executor_inputs(
        self.observed[0], self.geometries[0], self.sentences[0].first_row))
    params = _params()

    def differences():
        reference = conformance.fly_batch(batch, params, words)
        moved = conformance.fly_moved(batch, params, words)
        difference = conformance.Difference(expected=1)
        for ref, result in zip(reference, moved):
            conformance.compare(ref, replace(result, verdict=ref.verdict), difference, "KXXX:test",
                                bounds_m=conformance.STATE_BOUNDS_M["moved"])
        return difference

    clean = differences()
    assert clean.passed and clean.horizontal_m < 1e-6, clean.summary()
    # The C++ executor is given no vertical path, so the test's law is a Python step before it: the heading word moved
    # by what the law reads, each cycle (`Executor.cycle`, the way every batch flies).
    from executor import executor as executor_module
    original_of, original_init, original_cycle = lateral.Runways.of.__func__, executor_module.Executor.__init__, \
        executor_module.Executor.cycle

    def of(cls, geometries, spec, *, dtype, device):
        runways = original_of(cls, geometries, spec, dtype=dtype, device=device)
        object.__setattr__(runways, "tch", torch.tensor([[c.vertical_path.crossing_height_m for c in g.candidates]
                                                         for g in geometries], dtype=dtype, device=device))
        return runways

    def init(self, inputs, runways, *args, **kwargs):
        original_init(self, inputs, runways, *args, **kwargs)
        self.read = runways.tch[:, 0] if hasattr(runways, "tch") else inputs.frame_params[:, 2]

    def reads_it(self, force, sentence_s):
        original_cycle(self, replace(force, heading_rel_deg=force.heading_rel_deg + 1e-3 * self.read), sentence_s)

    monkeypatch.setattr(lateral.Runways, "of", classmethod(of))
    monkeypatch.setattr(executor_module.Executor, "__init__", init)
    monkeypatch.setattr(executor_module.Executor, "cycle", reads_it)
    found = differences()
    assert not found.passed and "states" in str(found.mismatches), found.summary()

    # A37: a law that reads the dynamics' frame (`FlightInputs.frame_params`: the chart's origin height, which ``moved``
    # moves; before D81 it held the landed runway's threshold and TCH) is found too
    monkeypatch.setattr(lateral.Runways, "of", classmethod(original_of))
    found = differences()
    assert not found.passed and "states" in str(found.mismatches), found.summary()


def test_each_start_rule_gives_the_ground_velocity_of_a_flight_flown_straight_and_level():
    """D77: a flight at a constant ground velocity (60 m/s east, 80 m/s north, 2 m/s up: track 36.87°, compass) gives that
    velocity back by every rule — the airport frame's metres turned into metres on the ground at the row (WGS84) — and
    the start state its airspeed, math heading and path angle."""
    from geokit import METRES_PER_DEG_LAT, metres_per_deg_lon, wgs84_curvature_radii
    from labeller.flights import start_state, start_velocity
    from executor.params import FORMAL_START_RULES
    from vocabulary.signals import FlightSignals

    geometry = instruction_airport()
    frame, rows = geometry.frame, 40
    t = np.arange(rows) * 2.0
    height = 1000.0 + 2.0 * t
    lat_deg, lon_deg = [frame.lat0 + 0.05], [frame.lon0]              # 5.5 km north of the reference, then on
    for k in range(1, rows):                                          # 2 s steps on the ellipsoid at the row's height
        radius_m, radius_n = wgs84_curvature_radii(lat_deg[-1])
        lat_deg.append(lat_deg[-1] + math.degrees(80.0 * 2.0 / (radius_m + height[k - 1])))
        lon_deg.append(lon_deg[-1] + math.degrees(60.0 * 2.0 / ((radius_n + height[k - 1])
                                                                * math.cos(math.radians(lat_deg[-2])))))
    north_m = (np.array(lat_deg) - frame.lat0) * METRES_PER_DEG_LAT       # the airport frame's equirectangular metres
    east_m = (np.array(lon_deg) - frame.lon0) * metres_per_deg_lon(frame.lat0)
    signals = FlightSignals("KXXX:v", "KXXX", "09", "A320", "2026-06-01T11:00:00Z", "2026-06-01T12:00:00Z", t, east_m,
                            north_m, height, np.full(rows, 36.87), np.full(rows, 100.0), np.full(rows, 2.0))
    for rule in FORMAL_START_RULES:
        velocity = start_velocity(signals, [20, 30], rule, geometry)
        assert velocity == pytest.approx(np.array([[60.0, 80.0, 2.0]] * 2), abs=0.01), rule
        state = start_state(signals, 20, rule, geometry, 62000.0)
        assert state[3] == pytest.approx(math.sqrt(100.0 ** 2 + 2.0 ** 2), abs=0.05)
        assert math.degrees(state[4]) == pytest.approx(math.degrees(math.atan2(80.0, 60.0)), abs=0.03)    # math: from east
        assert math.degrees(state[5]) == pytest.approx(math.degrees(math.atan2(2.0, 100.0)), abs=0.03)
    with pytest.raises(ValueError, match="start rule 'fit-4s' is none of"):
        start_velocity(signals, [20], "fit-4s", geometry)



def test_the_later_settings_leave_a_spec_written_before_them_as_it_was():
    """The airframe and the bank's error gain (the user, 2026-10-31): at the old code's value they are left out of the
    spec's params, so a spec written before them keeps its sha and reads back as ``fleet`` and 0; another value is
    written and read back; a key the format does not know is refused."""
    import hashlib
    import json
    from dataclasses import asdict

    from executor import spec as executor_spec

    old = _params()
    held = executor_spec.params_to_dict(old)
    assert "airframe" not in held and "bank_error_gain" not in held
    before = {k: v for k, v in asdict(old).items() if k not in ("airframe", "bank_error_gain")}
    assert executor_spec.params_sha256(old) == hashlib.sha256(
        json.dumps(before, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert executor_spec.params_from_dict(before) == old
    new = _params(airframe="openap", bank_error_gain=2.0)
    assert executor_spec.params_to_dict(new)["airframe"] == "openap"
    assert executor_spec.params_from_dict(executor_spec.params_to_dict(new)) == new
    with pytest.raises(ValueError, match="extra"):
        executor_spec.params_from_dict({**before, "wind": 0.0})
    with pytest.raises(ValueError, match="missing"):
        executor_spec.params_from_dict({k: v for k, v in before.items() if k != "start_rule"})
    for bad, match in (({"airframe": "bada"}, "airframe"), ({"bank_error_gain": -1.0}, "error gain"),
                       ({"bank_error_gain": math.inf}, "error gain")):
        with pytest.raises(ValueError, match=match):
            _params(**bad).check(spec(), 2.0)


def _openap_inputs(inputs):
    from aircraft import openap_performance

    performance = openap_performance.performance(aircraft_for_code("A320"))
    aero = inputs.aero_params.clone()
    aero[0, 1:4] = torch.tensor([performance.cl_max, performance.cd0, performance.k], dtype=F64)
    return replace(inputs, aero_params=aero, bypass_ratio=torch.tensor([performance.bypass_ratio], dtype=F64)), \
        performance


def test_the_single_flight_executor_flies_the_openap_airframe_on_the_spec_s_thrust_floor():
    """The airframe ``openap``: the type's OpenAP polar and C_L,max in the flight's aero row and the maximum thrust
    falling with speed and height (`cpp.max_thrust_share`, the Python formula `openap_performance.max_thrust_share`),
    the floor −0.2 kept; it flies otherwise than ``fleet``; both executors refuse inputs built for the other airframe."""
    from executor import single
    from executor.executor import Executor, cpp
    from aerodynamic_model.actuators import MIN_THRUST_FRACTION

    words, geometry = Words(spec()), instruction_airport()
    signals, reading = _downwind()
    fleet_inputs, runways, charts, approach = _physics(signals, geometry)
    openap_inputs, performance = _openap_inputs(fleet_inputs)
    speeds = tuple(approach[0].tolist())
    limit = len(reading.words) * 2.0 * 1.5

    def flown(inputs, params, **kwargs):
        return single.fly(inputs, geometry, speeds, reading.words, params, words, step_s=2.0, time_limit_s=limit,
                          reserve_s=0.0, **kwargs)[0]

    ours = flown(openap_inputs, _params(airframe="openap"))
    assert (cpp.max_thrust_share(performance.bypass_ratio, 130.0, 3000.0)
            < cpp.max_thrust_share(performance.bypass_ratio, 80.0, 300.0) < 1.0)
    # openap keeps the fleet's floor and lowers only the ceiling
    for speed, height in ((80.0, 300.0), (130.0, 3000.0)):
        assert DETAIL.thrust_range(performance.bypass_ratio, speed, height) == (
            MIN_THRUST_FRACTION, cpp.max_thrust_share(performance.bypass_ratio, speed, height))
    thrust = ours.commands[0, : int(ours.done_cycle[0]) + 1, 0]
    assert float(thrust.min()) >= MIN_THRUST_FRACTION
    assert not torch.equal(ours.states, flown(fleet_inputs, _params()).states)
    with pytest.raises(ValueError, match="not built for the spec's airframe"):
        flown(openap_inputs, _params())
    with pytest.raises(ValueError, match="not built for the spec's airframe"):
        flown(fleet_inputs, _params(airframe="openap"))
    for inputs, params in ((openap_inputs, _params()), (fleet_inputs, _params(airframe="openap"))):
        with pytest.raises(ValueError, match="not built for the spec's airframe"):
            Executor(inputs, runways, charts, approach, params, words, step_s=2.0,
                     time_limit_s=torch.tensor([limit], dtype=F64))


@pytest.mark.parametrize("airframe, gain, thrust_scale", [("openap", 0.0, 1.0), ("fleet", 2.0, 1.0), ("openap", 2.0, 1.0),
                                                         ("openap", 0.0, 0.55)])
def test_the_batch_executor_flies_the_airframe_and_the_bank_gain_as_the_single_flight_does(airframe, gain,
                                                                                          thrust_scale):
    """The batch executor flies the airframe ``openap`` and the bank's error
    gain as the single-flight executor does: the same end and states within round-off — and not as without them; with
    less installed thrust (``thrust_scale``) the falling ceiling binds, in both alike."""
    from executor import single
    from executor.executor import fly

    words, geometry = Words(spec()), instruction_airport()
    signals, reading = _downwind()
    fleet_inputs, runways, charts, approach = _physics(signals, geometry)
    inputs = _openap_inputs(fleet_inputs)[0] if airframe == "openap" else fleet_inputs
    inputs = replace(inputs, max_thrust_n=inputs.max_thrust_n * thrust_scale)
    params, limit = _params(airframe=airframe, bank_error_gain=gain), len(reading.words) * 2.0 * 1.5

    def batch(inputs, params):
        return fly(inputs, Sentences([reading.words], words, step_s=2.0, device=CPU), runways, charts, approach, params,
                   words, time_limit_s=torch.tensor([limit], dtype=F64), reserve_s=0.0)

    ours = batch(inputs, params)
    alone, _ = single.fly(inputs, geometry, tuple(approach[0].tolist()), reading.words, params, words, step_s=2.0,
                          time_limit_s=limit, reserve_s=0.0)
    assert int(ours.done_cycle[0]) == int(alone.done_cycle[0])
    torch.testing.assert_close(ours.states, alone.states, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(ours.commands, alone.commands, rtol=1e-8, atol=1e-8)
    assert not torch.equal(ours.states, batch(fleet_inputs, _params()).states)
    assert torch.equal(ours.limits["thrust_max"], alone.limits["thrust_max"])
    if thrust_scale < 1.0:
        assert int(ours.limits["thrust_max"].sum()) > 0 and float(ours.commands[0, :, 0].max()) < 1.0


def test_the_bank_error_gain_caps_the_bank_the_lateral_law_asks_for():
    """The bank's error gain (D215's variants, the user 2026-10-31): above 0 the bank asked for is at most the gain ×
    the heading error; a gain no turn reaches flies as 0 does, to the bit; a small gain banks less and meets its cap."""
    from executor import single

    words, geometry = Words(spec()), instruction_airport()
    signals, reading = _downwind()
    inputs, _, _, approach = _physics(signals, geometry)
    limit = len(reading.words) * 2.0 * 1.5

    def flown(gain):
        return single.fly(inputs, geometry, tuple(approach[0].tolist()), reading.words, _params(bank_error_gain=gain),
                          words, step_s=2.0, time_limit_s=limit, reserve_s=0.0)[0]

    free, loose, tight = flown(0.0), flown(1e9), flown(0.5)
    assert torch.equal(free.states, loose.states) and torch.equal(free.commands, loose.commands)
    assert tight.commands[0, :, 1].abs().max() < free.commands[0, :, 1].abs().max()
    assert int(tight.limits["bank_cap"].sum()) > int(free.limits["bank_cap"].sum())


def test_the_flight_inputs_read_the_airframe_the_spec_names():
    """`flights.flight_inputs`: ``fleet`` is the flight's `AeroParams` row and no bypass ratio; ``openap`` the same
    row with the type's OpenAP C_L,max, C_D0 and k (wing area and stall rise kept) and its bypass ratio."""
    from aircraft import openap_performance
    from labeller.flights import flight_inputs

    geometry = _end_airport()
    signals = instruction_flight(*fly_legs([(30, 0.0, 75.0, 0.0)], 90.0, 400.0, -5000.0, 0.0))
    aircraft = aircraft_for_code("A320")
    aero = aero_params_for_aircraft(aircraft)
    scenario = SimpleNamespace(dynamics=lambda purpose: (aircraft, aero), initial=SimpleNamespace(m=62000.0),
                               source={"runway": "09"})
    item = SimpleNamespace(dataset_id=signals.dataset_id, scenario=scenario)

    def read(airframe):
        return flight_inputs([item], [signals], [8], [geometry], "trailing-fit-8s", device=CPU, airframe=airframe)

    fleet, ours = read("fleet"), read("openap")
    performance = openap_performance.performance(aircraft)
    assert fleet.aero_params[0].tolist() == [aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall]
    assert math.isnan(float(fleet.bypass_ratio[0]))
    assert ours.aero_params[0].tolist() == [aero.S, performance.cl_max, performance.cd0, performance.k,
                                            aero.stall_threshold, aero.k_stall]
    assert float(ours.bypass_ratio[0]) == performance.bypass_ratio
    assert torch.equal(ours.initial_state, fleet.initial_state) and torch.equal(ours.max_thrust_n, fleet.max_thrust_n)
    with pytest.raises(ValueError, match="airframe"):
        read("bada")
