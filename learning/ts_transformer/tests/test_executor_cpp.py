"""The C++ executor (`simulation/executor/cpp/`, the module `_executor_cpp`) at its seams with the Python code: its constants header
is the generated text, its record's flag names are the Python order, it refuses a wrong shape by name, and the parts it
transcribes from Python modules outside the executor give their numbers — the OpenAP thrust ceiling, the airport frame.
Its plant flies the optimizer's casadi plant's track (`optimization/tests/test_replay_plant.py`). The executor as a whole
is checked by what it flies (`autopilot.conformance`, `tests/test_autopilot.py`). The module is built, not installed (`simulation/executor/cpp/README.md`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from aircraft import openap_performance
from executor import gen_cpp_constants
from executor.executor import LIMITS, MODES, cpp
from executor.frame import AirportCharts
from vocabulary.words import compass_from_math_rad, wrap180
from ts_transformer.tests.support import instruction_airport

F64 = torch.float64


def test_the_constants_header_is_the_generated_text():
    assert gen_cpp_constants.HEADER.read_text(encoding="utf-8") == gen_cpp_constants.render(), (
        "run ./py -m executor.gen_cpp_constants")


def test_the_module_names_the_record_flags_in_the_python_order():
    assert cpp.LIMITS == LIMITS and cpp.MODES == MODES


def _config():
    return cpp.Config(cycle_s=1.0, bank_rate_deg_s=3.0, time_constants_s=(2.0, 1.0, 1.0), bank_error_gain=0.0,
                      heading_lead_s=4.0, angle_lead_s=4.0, speed_lead_s=8.0, climb_angle_centre_deg=3.0,
                      lined_up_deg=30.0, angle_climb=5, n_descent=4)


def _words(b, issued_columns=5, runway=None):
    return cpp.WordsBatch(runway=np.zeros(b, np.int64) if runway is None else runway, go_around=np.zeros(b, bool), heading_rel_deg=np.zeros(b),
                          level_m=np.zeros(b), no_level_off=np.zeros(b, bool), angle_class=np.zeros(b, np.int64),
                          angle_deg=np.zeros(b), speed_mps=np.zeros(b), unspecified=np.ones(b, bool),
                          issued_step=np.zeros((b, issued_columns), np.int64))


def _batch_inputs(b):
    return dict(initial_state=np.zeros((b, 7)), aero_params=np.zeros((b, 6)), frame_params=np.zeros((b, 4)),
                max_thrust_n=np.ones(b), bypass_ratio=np.full(b, math.nan), charts=np.zeros((b, 4)),
                runways=np.full((b, 3, 6), np.nan), approach_speeds=np.zeros((b, 3)), time_limit_s=np.full(b, 100.0),
                start_cycle=np.zeros(b, np.int64), reserve_s=0.0)


def test_the_module_refuses_a_wrong_shape_or_start_by_name():
    assert len(_words(3)) == 3
    with pytest.raises(ValueError, match="issued_step must have the shape"):
        _words(3, issued_columns=4)
    with pytest.raises(ValueError, match="charts must have the shape"):
        cpp.Batch(_config(), **{**_batch_inputs(2), "charts": np.zeros((2, 3))})
    with pytest.raises(ValueError, match="threads must be 1 or more"):
        cpp.Batch(_config(), **_batch_inputs(2), threads=0)
    with pytest.raises(ValueError, match="start cycle is negative"):
        cpp.Batch(_config(), **{**_batch_inputs(2), "start_cycle": np.array([0, -1])})
    with pytest.raises(ValueError, match="one or more candidate runways, got none"):
        cpp.Batch(_config(), **{**_batch_inputs(2), "runways": np.zeros((2, 0, 6))})


def test_a_runway_word_outside_the_flight_s_table_is_refused_before_anything_changes():
    """`std::vector` does not check an index, so the core refuses a runway word that is not a row of the flight's table
    by name (`require_runway`): in a batch before any flight flies (flight 0's word is good, flight 1's is not, and
    flight 0 has not moved), and in a single flight before its first cycle."""
    batch = cpp.Batch(_config(), **{**_batch_inputs(2), "runways": np.zeros((2, 3, 6))})
    before = batch.states()
    for runway in (3, -1, 1_000_000):
        words = _words(2, runway=np.array([0, runway]))
        message = f"the runway word {runway} is not one of the flight's 3 candidate runways"
        with pytest.raises(ValueError, match=message):
            batch.fly_cycles(words, 2)
        with pytest.raises(ValueError, match=message):
            batch.cycle(words, np.zeros(2))
        assert batch.count == 0 and not batch.done().any()
        assert np.array_equal(batch.states(), before, equal_nan=True)
    one = {k: v[0] for k, v in _batch_inputs(1).items() if k not in ("start_cycle", "reserve_s", "charts", "runways")}
    single = cpp.Single(_config(), **one, chart=np.zeros(4), runways=np.zeros((3, 6)), reserve_s=0.0)
    with pytest.raises(ValueError, match="the runway word 3 is not one of the flight's 3 candidate runways"):
        single.cycle(cpp.WordsNow(runway=3, go_around=False, heading_rel_deg=0.0, level_m=0.0, no_level_off=False,
                                  angle_class=0, angle_deg=0.0, speed_mps=0.0, unspecified=True,
                                  issued_step=(0, 0, 0, 0, 0)), 0.0)
    assert single.count == 0


def test_the_openap_thrust_ceiling_is_the_python_formula():
    """`max_thrust_share` is a transcription of `aircraft.openap_performance.max_thrust_share` (std::pow for ``**``):
    equal to round-off over the speeds and heights flown, above 11 km included."""
    rng = np.random.default_rng(11)
    for _ in range(200):
        bypass, speed, height = rng.uniform(0.0, 12.0), rng.uniform(40.0, 260.0), rng.uniform(-100.0, 13000.0)
        assert cpp.max_thrust_share(bypass, speed, height) == pytest.approx(
            openap_performance.max_thrust_share(bypass, speed, height), rel=1e-13, abs=0.0)


def test_the_states_are_read_in_the_airport_frame_as_the_words_read_them():
    """`read_states` (`cpp/src/frame.cpp`), [B, K] each: the position in the airport frame
    (`horizontal_from_latlon`), the height, the speed, the compass track, the path angle, V cos γ and the mass."""
    geometry = instruction_airport()
    rng = np.random.default_rng(9)
    states = np.column_stack([geometry.frame.lat0 + rng.uniform(-0.3, 0.3, 12), geometry.frame.lon0 + rng.uniform(-0.3, 0.3, 12),
                              rng.uniform(0.0, 4000.0, 12), rng.uniform(60.0, 150.0, 12), rng.uniform(-4.0, 4.0, 12),
                              rng.uniform(-0.1, 0.1, 12), rng.uniform(5000.0, 80000.0, 12)])
    charts = AirportCharts.of([geometry] * 3, dtype=F64, device=torch.device("cpu"))
    chart = torch.stack([charts.lat0_deg, charts.lon0_deg, charts.m_per_deg_lon, charts.elevation_m], dim=1).numpy()
    ours = cpp.read_states(states.reshape(3, 4, 7), chart)
    e, n = geometry.frame.horizontal_from_latlon(states[:, 0], states[:, 1])
    track = compass_from_math_rad(states[:, 4])
    projected = {"e_m": e, "n_m": n}                       # the chart against the frame's own projection
    kept = {"height_m": states[:, 2], "speed_mps": states[:, 3], "gamma_rad": states[:, 5],
            "ground_speed_mps": states[:, 3] * np.cos(states[:, 5]), "mass_kg": states[:, 6]}
    assert set(ours) == {*projected, *kept, "track_deg"}
    for want, tolerance in ((projected, 1e-6), (kept, 1e-9)):
        for name, value in want.items():
            assert np.asarray(ours[name]).shape == (3, 4)
            assert np.asarray(ours[name]).ravel() == pytest.approx(value, rel=1e-12, abs=tolerance), name
    turned = wrap180(np.asarray(ours["track_deg"]).ravel() - track)
    assert turned == pytest.approx(0.0, abs=1e-9)


def test_the_speed_masks_unspecified_is_the_middle_of_the_speed_gate_as_the_law_flies_it():
    """D307: `executor.speed.unspecified_ias_mps` is the middle of the speed window at the threshold (the lower flap
    speed and the upper one plus 20 kt, both scaled by √(m / MALW)); `unspecified_tas_mps` flies it at the ISA density
    of the height; a type that publishes no approach speed has none."""
    from aerodynamic_model.torch_dynamics import ISA_RHO0_KG_M3
    from executor.speed import approach_speeds, unspecified_ias_mps, unspecified_tas_mps
    from geokit import KT_MS

    low, high, malw = approach_speeds("B738")
    assert unspecified_ias_mps("B738", malw) == pytest.approx((low + high + 20.0 * KT_MS) / 2.0)
    scale = math.sqrt(0.81)
    assert unspecified_ias_mps("B738", 0.81 * malw) == pytest.approx((low + high) * scale / 2.0 + 10.0 * KT_MS)
    assert math.isnan(unspecified_ias_mps("ZZZZ", 60_000.0))
    assert unspecified_tas_mps(70.0, 0.0) == pytest.approx(70.0)
    assert unspecified_tas_mps(70.0, 1_000.0) == pytest.approx(
        70.0 * math.sqrt(ISA_RHO0_KG_M3 / float(cpp.detail.isa_density(1_000.0))))
    assert 70.0 * 1.04 < unspecified_tas_mps(70.0, 1_000.0) < 70.0 * 1.06          # ISA: about 5 % at 1,000 m


def test_an_aircrafts_unspecified_speed_is_its_types_at_its_mass_or_at_the_maximum_landing_weight():
    """`executor.speed.UnspecifiedSpeed`, the one name the speed mask reads (executor §7, D307): at a mass given, the
    law's "unspecified" at that mass; without one (an aircraft the executor does not fly), at the type's maximum
    landing weight; none (NaN) without a type or a published approach speed; flown as the true airspeed at a height."""
    from executor.speed import UnspecifiedSpeed, approach_speeds, unspecified_ias_mps, unspecified_tas_mps

    malw = approach_speeds("B738")[2]
    assert UnspecifiedSpeed.of("B738", 0.81 * malw).ias_mps == unspecified_ias_mps("B738", 0.81 * malw)
    assert UnspecifiedSpeed.of("B738").ias_mps == unspecified_ias_mps("B738", malw)
    assert UnspecifiedSpeed.of("B738").tas_mps(900.0) == unspecified_tas_mps(unspecified_ias_mps("B738", malw), 900.0)
    for none in (UnspecifiedSpeed.of(None), UnspecifiedSpeed.of("ZZZZ"), UnspecifiedSpeed.of("ZZZZ", 60_000.0)):
        assert math.isnan(none.ias_mps) and math.isnan(none.tas_mps(500.0))
