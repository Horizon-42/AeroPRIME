"""Each flight's own executor parameters under one seed (`executor.variation`; the user, 2026-11-19): no seed flies the
spec's limits; a seed draws each flight's values below them by its key alone, the same in any batch, order, copy and
way of flying."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from executor import single
from executor.executor import GO_AROUND_EXTRA_S, Executor
from executor.frame import AirportCharts
from executor.inputs import FlightInputs
from executor.params import LATER_SETTINGS
from executor.sentence import Sentences
from executor.variation import SCALED, SLOWED, Variation, at_floor, drawn, factors, flight_params
from vocabulary.words import Words
from ts_transformer.tests.support import middle_each, middle_positions, middle_say, instruction_airport, instruction_spec
from ts_transformer.tests.test_autopilot import _downwind, _params, _physics

F64 = torch.float64


def _varied(**changes):
    return _params(**{"turn_rate_max_deg_s": 3.0, "longitudinal_accel_max_mps2": 0.61, "normal_accel_max_mps2": 1.5,
                      "thrust_up_time_constant_s": 2.7, "variation_floor": 0.7, **changes})


def test_a_flight_s_factors_are_its_seed_s_and_key_s_alone_and_inside_the_floor():
    one = factors(0.7, 7, "KXXX:a")
    assert one.shape == (len(SCALED) + len(SLOWED),) and ((0.7 <= one) & (one <= 1.0)).all()
    assert np.array_equal(one, factors(0.7, 7, "KXXX:a"))
    assert not np.array_equal(one, factors(0.7, 8, "KXXX:a"))
    assert not np.array_equal(one, factors(0.7, 7, "KXXX:b"))
    assert (factors(1.0, 7, "KXXX:a") == 1.0).all()
    with pytest.raises(ValueError, match="not a whole number >= 0"):
        factors(0.7, -1, "KXXX:a")
    with pytest.raises(ValueError, match="not a whole number >= 0"):
        factors(0.7, None, "KXXX:a")


def test_the_rates_are_scaled_the_time_constants_slowed_and_nothing_else_moves():
    params = _varied()
    factor = np.array([0.9, 0.8, 0.75, 0.7, 0.85, 0.95])
    out = drawn(params, factor)
    assert out.bank_rate_deg_s == params.bank_rate_deg_s * 0.9
    assert out.turn_rate_max_deg_s == params.turn_rate_max_deg_s * 0.8
    assert out.longitudinal_accel_max_mps2 == params.longitudinal_accel_max_mps2 * 0.75
    assert out.normal_accel_max_mps2 == params.normal_accel_max_mps2     # a comfort limit, no performance: not varied
    assert out.thrust_time_constant_s == params.thrust_time_constant_s / 0.7
    assert out.thrust_up_time_constant_s == params.thrust_up_time_constant_s / 0.7
    assert out.bank_time_constant_s == params.bank_time_constant_s / 0.85
    assert out.load_time_constant_s == params.load_time_constant_s / 0.95
    varied = set(SCALED) | set(SLOWED) | {"thrust_up_time_constant_s"}
    assert all(getattr(out, f.name) == getattr(params, f.name) for f in dataclasses.fields(params)
               if f.name not in varied)
    none = drawn(_params(), factor)               # a limit the spec does not set stays none
    assert none.turn_rate_max_deg_s == 0.0 and none.longitudinal_accel_max_mps2 == 0.0
    weakest = at_floor(replace(params, variation_floor=0.7))           # the labels' flight: every factor at the floor
    assert weakest.normal_accel_max_mps2 == params.normal_accel_max_mps2
    assert weakest.load_time_constant_s == pytest.approx(params.load_time_constant_s / 0.7)
    assert at_floor(replace(params, variation_floor=1.0)) == replace(params, variation_floor=1.0)
    out.check(instruction_spec(), 4.0)


def test_the_floor_is_a_later_setting_checked_in_its_range():
    assert LATER_SETTINGS["variation_floor"] == 1.0
    for floor in (0.0, 1.5, math.nan):
        with pytest.raises(ValueError, match="variation floor"):
            _varied(variation_floor=floor).check(instruction_spec(), 4.0)


def _fly(params, keys, *, seed, flights=None):
    """The downwind flight once per key, its words on 4 s rows, flown in one batch: ``(executor, [B, T+1, 7] states)``."""
    signals, reading = _downwind()
    words, geometry = Words(instruction_spec()), instruction_airport()
    inputs, runways, charts = _physics(signals, geometry)
    b = len(keys)
    many = FlightInputs(*(torch.cat([getattr(inputs, f.name)] * b) for f in dataclasses.fields(FlightInputs)))
    grid = reading.words[::2]
    rows = len(grid)
    limit = torch.full((b,), rows * 4.0 * params.timeout_factor, dtype=F64)
    executor = Executor(many, replace(runways, **{f.name: torch.cat([getattr(runways, f.name)] * b)
                                                  for f in dataclasses.fields(runways)}),
                        AirportCharts.of([geometry] * b, dtype=F64, device=torch.device("cpu")),
                        params, words, step_s=4.0, time_limit_s=limit,
                        reserve_s=GO_AROUND_EXTRA_S, variation=None if seed is None else Variation(seed, tuple(keys)))
    sentences = Sentences([grid] * b, middle_each([grid] * b, words), words, step_s=4.0, device=torch.device("cpu"))
    for cycle in range(executor.cycles):
        sentence_s = torch.full((b,), cycle * params.cycle_s, dtype=F64)
        executor.cycle(sentences.at(sentence_s), sentence_s)
        if bool(executor.done.all()):
            break
    return executor, executor.flown().states, (many, geometry, grid, limit)


def test_no_seed_flies_the_spec_and_a_floor_of_one_draws_nothing():
    params = _varied()
    plain, states, _ = _fly(params, ["KXXX:a"], seed=None)
    assert plain.flight_params == [params]
    _, ones, _ = _fly(replace(params, variation_floor=1.0), ["KXXX:a"], seed=7)
    _, spec_states, _ = _fly(replace(params, variation_floor=1.0), ["KXXX:a"], seed=None)
    assert torch.equal(ones, spec_states)


def test_a_flight_flies_its_own_draw_alike_in_any_batch_order_copy_and_alone():
    params = _varied()
    executor, states, (inputs, geometry, grid, limit) = _fly(params, ["KXXX:a", "KXXX:b"], seed=7)
    assert executor.flight_params == flight_params(params, 7, ["KXXX:a", "KXXX:b"])
    assert not torch.equal(states[0], states[1])             # two keys, two draws: the same words fly apart
    _, alone, _ = _fly(params, ["KXXX:b"], seed=7)
    _, swapped, _ = _fly(params, ["KXXX:b", "KXXX:a"], seed=7)
    n = alone.shape[1]
    assert torch.equal(states[1, :n], alone[0]) and torch.equal(swapped[0, :n], alone[0])
    assert executor.take([1, 0]).flight_params == executor.flight_params[::-1]
    together = Executor.together([(executor, torch.tensor([1]), 0), (executor, torch.tensor([0, 0]), 0)])
    assert together.flight_params == [executor.flight_params[i] for i in (1, 0, 0)]
    one = FlightInputs(**{f.name: getattr(inputs, f.name)[1:2] for f in dataclasses.fields(FlightInputs)})
    flown, _ = single.fly(one, geometry, grid, middle_positions(grid, Words(instruction_spec())), executor.flight_params[1], Words(instruction_spec()),
                          step_s=4.0, time_limit_s=float(limit[1]), reserve_s=GO_AROUND_EXTRA_S)
    m = min(flown.states.shape[1], n)
    assert float((flown.states[0, :m] - alone[0, :m]).abs().max()) < 1e-9


def test_a_variation_needs_one_key_per_flight():
    with pytest.raises(ValueError, match="a variation of 1 keys for 2 flights"):
        signals, _ = _downwind()
        inputs, runways, charts = _physics(signals, instruction_airport())
        Executor(FlightInputs(*(torch.cat([getattr(inputs, f.name)] * 2) for f in dataclasses.fields(FlightInputs))),
                 runways, charts, _varied(), Words(instruction_spec()), step_s=4.0,
                 time_limit_s=torch.ones(2, dtype=F64), variation=Variation(7, ("KXXX:a",)))


def test_a_campaign_s_variation_setting_reads_back_from_its_record_and_refuses_what_draws_nothing_sensible():
    """`VariationSetting` (the user 2026-11-21, a campaign's executor variation): its record reads back; a record with
    another key, a floor outside (0, 1] or a negative seed is refused; None stays None (no draw)."""
    from executor.variation import VariationSetting

    setting = VariationSetting(7, 0.7)
    assert VariationSetting.of(setting.record()) == setting and VariationSetting.of(None) is None
    assert setting.params(_params()).variation_floor == 0.7
    with pytest.raises(ValueError, match="keys"):
        VariationSetting.of({"seed": 7})
    for seed, floor in ((7, 0.0), (7, 1.5), (-1, 0.7)):
        with pytest.raises(ValueError):
            VariationSetting(seed, floor)


def test_a_campaign_record_without_the_variation_reads_as_none_and_with_it_as_the_setting():
    """`Settings.executor_variation` (and stage D's): a record written before the setting reads as None, every flight
    the spec's values (the standing permission of 2026-10-07); a recorded mapping reads as the setting."""
    from dataclasses import asdict

    from executor.variation import VariationSetting
    from ts_transformer.campaign.round_settings import Settings
    from ts_transformer.tests.test_round_loop import _settings

    before = asdict(_settings())
    del before["executor_variation"]
    assert Settings(**before).executor_variation is None
    recorded = asdict(_settings(executor_variation=VariationSetting(3, 0.7)))
    assert recorded["executor_variation"] == {"seed": 3, "floor": 0.7}
    assert Settings(**recorded).executor_variation == VariationSetting(3, 0.7)


def test_a_campaign_loop_flies_each_flight_drawn_by_its_dataset_id_under_the_setting(tmp_path, monkeypatch):
    """`Start.moved(variation=)`: each flight of the loop flies its draw under the setting's seed and floor, by its own
    dataset id (`flight_params` of the spec's values at the setting's floor); without a setting, the spec's values."""
    from executor.variation import VariationSetting
    from ts_transformer.autopilot.start import NO_MOVE, Start
    from ts_transformer.tests import test_start
    from labeller.artefact import load_signals

    interval_s = 4.0
    directory, _, _, stored, _ = test_start._artefact(tmp_path, monkeypatch, interval_s)
    start = Start(directory, "train", interval_s, tmp_path / "executor")
    setting = VariationSetting(11, 0.7)
    varied, _, _ = start.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=2, device=torch.device("cpu"),
                               variation=setting)
    plain, _, _ = start.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=2, device=torch.device("cpu"))
    key = load_signals(directory, "train")[0].dataset_id
    assert varied.executor.flight_params == flight_params(setting.params(start.params), 11, [key])
    assert plain.executor.flight_params == [start.params]
    assert varied.executor.flight_params != plain.executor.flight_params


def test_a_flight_s_values_under_a_setting_are_its_loop_s_draw_and_without_one_the_spec_s():
    """`flown_params` (the single-flight readers of a varied campaign: the backend's live window segment, `set_records`):
    the flight's values are the draw a loop of the campaign gives it (`VariationSetting.of_keys` by its key), and
    the spec's without a setting."""
    from executor.variation import VariationSetting, flown_params

    params, setting = _params(), VariationSetting(9, 0.7)
    assert flown_params(params, None, "F1") is params
    assert flown_params(params, setting, "F1") == setting.of_keys(["F0", "F1"]).flight_params(setting.params(params))[1]
    assert flown_params(params, setting, "F1") != params


def test_start_moved_flies_the_given_variation(tmp_path, monkeypatch):
    """`start_moved(variation=)` (a round's free generation): the loop's flight flies its draw by its dataset id."""
    from executor.variation import VariationSetting
    from labeller.artefact import load_signals
    from ts_transformer.autopilot.start import NO_MOVE, Start, start_moved
    from ts_transformer.tests import test_start

    directory, _, _, stored, _ = test_start._artefact(tmp_path, monkeypatch, 4.0)
    setting = VariationSetting(4, 0.7)
    loop, _, _ = start_moved(directory, "train", 4.0, {0: stored}, tmp_path / "executor", {0: NO_MOVE},
                             most_go_arounds=2, device=torch.device("cpu"), variation=setting)
    spec = Start(directory, "train", 4.0, tmp_path / "executor").params
    assert loop.executor.flight_params == [setting.flight(spec, load_signals(directory, "train")[0].dataset_id)]
