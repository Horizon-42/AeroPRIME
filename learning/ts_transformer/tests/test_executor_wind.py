"""The executor in the wind (design `docs/wind_air_referenced_words.md` W3): the core reads the field as `wind.field`
does, the plant moves the air mass with the wind, and under ``words_frame = air`` a heading word holds a heading, a speed
word an indicated airspeed and an altitude target is reached over the ground."""

from __future__ import annotations

from datetime import datetime, timezone

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from aircraft.aero_params import aero_params_for_aircraft
from executor.executor import cpp, fly
from executor.frame import AirportCharts
from executor.in_wind import FlightWinds, grid
from executor.inputs import FlightInputs
from executor.lateral import Runways
from executor.params import ExecutorParams
from aerodynamic_model.torch_dynamics import ISA_RHO0_KG_M3, isa_density
from executor.sentence import Sentences
from flight_scenarios.scenario import aircraft_for_code
from labeller.flights import frame_params
from vocabulary.words import ALTITUDE, DESCENT, Words
from wind import field
from ts_transformer.tests.support import MIDDLE, middle_each, instruction_airport, instruction_spec as spec, uniform_wind

F64, CPU = torch.float64, torch.device("cpu")
START_UTC_S = 1_778_760_000.0
START_UTC = datetime.fromtimestamp(START_UTC_S, tz=timezone.utc).isoformat()


def _params(words_frame: str) -> ExecutorParams:
    from labeller.measure import CAPTURE_ACCEL_MPS2
    from ts_transformer.experiments.executor_spec import ROLL_RATE_DEG_S

    return ExecutorParams(cycle_s=1.0, bank_rate_deg_s=ROLL_RATE_DEG_S, thrust_time_constant_s=1.5,
                          bank_time_constant_s=2.0, load_time_constant_s=0.8, timeout_factor=1.5,
                          start_rule="trailing-fit-8s", words_frame=words_frame,
                          capture_accel_mps2=CAPTURE_ACCEL_MPS2)


def _flight(*, height_m: float = 900.0, ground_mps: float = 110.0, track_deg: float = 90.0,
            speed_word_mps: float = 110.0, level_m: float | None = None, altitude_class: int | None = None):
    """One A320 flying from 6.5 km west of the airport: its inputs and a one-row sentence (runway 09,
    heading 0 relative to its course, the level class of ``level_m`` or the class ``altitude_class``, a speed)."""
    geometry = instruction_airport()
    words = Words(spec())
    aircraft = aircraft_for_code("A320")
    aero = aero_params_for_aircraft(aircraft)
    lat, lon = geometry.frame.latlon_from_horizontal(-6500.0, -800.0)
    inputs = FlightInputs(
        initial_state=torch.tensor([[lat, lon, height_m, ground_mps, math.radians(90.0 - track_deg), 0.0, 62000.0]],
                                   dtype=F64),
        aero_params=torch.tensor([[aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall]],
                                 dtype=F64),
        frame_params=torch.tensor(np.array([frame_params(geometry)]), dtype=F64),
        max_thrust_n=torch.tensor([aircraft.engine.max_thrust_total_n], dtype=F64),
        bypass_ratio=torch.tensor([math.nan], dtype=F64))
    level = height_m - geometry.elevation_m if level_m is None else level_m
    altitude = words.level_class(words.altitude_index(level)) if altitude_class is None else altitude_class
    grid_row = np.array([[0, words.heading_class(90.0, 90.0), altitude,
                          words.speed_index(speed_word_mps)]], dtype=np.int64)
    return geometry, words, inputs, grid_row


def _fly(wind: tuple[float, float], seconds: float = 90.0, step_s: float = 2.0, **flight):
    """The flight flown under ``words_frame = air`` in a uniform ``wind`` (east, north): its states ``[T+1, 7]``."""
    geometry, words, inputs, row = _flight(**flight)
    params = _params("air")
    flown = fly(inputs, Sentences([row], middle_each([row], words), words, step_s=step_s, device=CPU),
                Runways.of([geometry], words.spec, dtype=F64, device=CPU),
                AirportCharts.of([geometry], dtype=F64, device=CPU), params, words,
                time_limit_s=torch.tensor([seconds], dtype=F64), reserve_s=0.0,
                winds=FlightWinds([uniform_wind(*wind, START_UTC)], np.array([START_UTC_S])))
    return flown.states[0].numpy()


def _ground_velocity(state: np.ndarray) -> tuple[float, float, float]:
    speed, psi, gamma = state[3], state[4], state[5]
    return speed * math.cos(gamma) * math.cos(psi), speed * math.cos(gamma) * math.sin(psi), speed * math.sin(gamma)


def test_the_core_reads_a_field_as_the_field_does_and_refuses_where_it_knows_none():
    rng = np.random.default_rng(3)
    times = np.arange(0, 3600, field.TIME_STEP_S, dtype=np.int64) + 1_000_000
    heights = np.arange(0.0, 1001.0, field.HEIGHT_STEP_M)
    east, north = rng.normal(0, 8, (len(times), len(heights))), rng.normal(0, 8, (len(times), len(heights)))
    east[5, 3] = north[5, 3] = np.nan
    zeros = np.zeros(east.shape, dtype=np.int32)
    f = field.WindField("KXXX", times, heights, east, north, zeros, np.zeros(east.shape, dtype=np.int8), zeros)
    core = grid(f)
    t = rng.uniform(times[0], times[-1], 200)
    h = rng.uniform(0.0, 1000.0, 200)
    known = f.known(t, h)
    expected = f.at(t[known], h[known])
    got = np.array([core.at(a, b) for a, b in zip(t[known], h[known])])
    np.testing.assert_allclose(got[:, 0], expected[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[:, 1], expected[1], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="no wind known"):
        core.at(float(times[5]) + 10.0, 310.0)                  # a corner unknown
    with pytest.raises(ValueError, match="no wind known"):
        core.at(float(times[0]) - 1.0, 100.0)                   # before the field


def test_the_plant_flies_the_air_mass_and_the_air_mass_moves_with_the_wind():
    """From a ground velocity G in a wind w the plant flies what it flies from G − w with no wind, moved by w."""
    geometry, _, inputs, _ = _flight()
    aero = inputs.aero_params[0].tolist()
    frame = inputs.frame_params[0].tolist()
    thrust = float(inputs.max_thrust_n[0])
    wind = (6.0, -9.0)
    ground = np.array([110.0 * math.cos(0.2), 110.0 * math.sin(0.2), 1.5])
    air = ground - np.array([*wind, 0.0])

    def state_of(v):
        horizontal = math.hypot(v[0], v[1])
        lat, lon = geometry.frame.latlon_from_horizontal(-6500.0, -800.0)
        return [lat, lon, 900.0, math.hypot(horizontal, v[2]), math.atan2(v[1], v[0]), math.atan2(v[2], horizontal),
                62000.0]

    command, actuators, seconds = [0.3, 0.2, 1.05], [0.3, 0.1, 1.0], 20.0
    plant = cpp.Plant(aero=aero, frame=frame, max_thrust_n=thrust, time_constants_s=(1.5, 2.0, 0.8),
                      thrust_up_time_constant_s=1.5)
    calm, calm_actuators = plant.step(state=state_of(air), actuators=actuators, command=command, duration_s=seconds)
    windy, windy_actuators = plant.step(state=state_of(ground), actuators=actuators, command=command,
                                        duration_s=seconds, wind=wind)
    np.testing.assert_allclose(windy_actuators, calm_actuators, rtol=0, atol=1e-12)
    # The transport rate reads the ground velocity: |w| V / R t ≈ 11 · 110 / 6.4e6 · 20 ≈ 4e-3 m/s at most.
    np.testing.assert_allclose(np.array(_ground_velocity(windy)) - [*wind, 0.0], _ground_velocity(calm), atol=5e-3)
    moved_e = (windy[1] - calm[1]) * geometry.frame.m_per_deg_lon
    moved_n = (windy[0] - calm[0]) * 111_195.0
    assert moved_e == pytest.approx(wind[0] * seconds, abs=0.5)    # the chart's scale (0.1–0.4 %) and the transport
    assert moved_n == pytest.approx(wind[1] * seconds, abs=0.5)    # rate on the ground velocity: inside 0.5 m
    assert windy[2] == pytest.approx(calm[2], abs=0.02)             # the same curvature terms: millimetres


def test_in_a_crosswind_a_heading_word_holds_the_heading_and_the_track_drifts():
    """A wind from the north (blowing south at 15 m/s) across a heading-090 word: the nose stays on 090, the path over
    the ground drifts right by asin(15 / TAS)."""
    wind = (0.0, -15.0)
    states = _fly(wind)
    ge, gn, _ = _ground_velocity(states[-1])
    ae, an = ge - wind[0], gn - wind[1]
    heading = (90.0 - math.degrees(math.atan2(an, ae))) % 360.0
    track = (90.0 - math.degrees(math.atan2(gn, ge))) % 360.0
    assert heading == pytest.approx(90.0, abs=0.3)
    assert track - heading == pytest.approx(math.degrees(math.asin(15.0 / math.hypot(ae, an))), abs=0.3)


def test_a_speed_word_is_an_indicated_airspeed_whatever_the_wind():
    """At 900 m in a 12 m/s headwind a 110 m/s word gives the true airspeed 110 · sqrt(ρ0 / ρ), and the ground speed
    12 m/s less."""
    wind = (-12.0, 0.0)
    states = _fly(wind, seconds=120.0, speed_word_mps=110.0)
    ge, gn, gu = _ground_velocity(states[-1])
    tas = math.sqrt((ge - wind[0]) ** 2 + (gn - wind[1]) ** 2 + gu ** 2)
    density = float(isa_density(torch.tensor(states[-1][2], dtype=F64)))
    assert tas == pytest.approx(110.0 * math.sqrt(ISA_RHO0_KG_M3 / density), abs=0.3)
    assert math.hypot(ge, gn) == pytest.approx(tas - 12.0, abs=0.4)


def test_an_angle_word_is_a_path_over_the_ground():
    """An angle word (the descent class at `MIDDLE`) flown into a 20 m/s headwind and in calm air: one step after it
    is heard the ground path angle is the word's (the law flies a ground path angle, `Words`, THE ANGLE LAW), so the
    air path is shallower in the headwind."""
    geometry, words, _, _ = _flight(height_m=1500.0)
    said = words.band_value(ALTITUDE, DESCENT, MIDDLE)
    for wind in ((0.0, 0.0), (-20.0, 0.0)):
        states = _fly(wind, seconds=24.0, step_s=8.0, height_m=1500.0, altitude_class=DESCENT)
        ge, gn, gu = _ground_velocity(states[16])
        ground_angle = math.degrees(math.atan2(-gu, math.hypot(ge, gn)))
        air_angle = math.degrees(math.atan2(-gu, math.hypot(ge - wind[0], gn - wind[1])))
        assert ground_angle == pytest.approx(said, abs=0.3), wind
        assert (air_angle < ground_angle - 0.1) == (wind[0] != 0.0), wind


def test_the_wind_is_given_exactly_to_an_air_referenced_executor():
    geometry, words, inputs, row = _flight()
    common = dict(time_limit_s=torch.tensor([10.0], dtype=F64), reserve_s=0.0)
    args = (inputs, Sentences([row], middle_each([row], words), words, step_s=2.0, device=CPU),
            Runways.of([geometry], words.spec, dtype=F64, device=CPU), AirportCharts.of([geometry], dtype=F64,
                                                                                         device=CPU))
    winds = FlightWinds([uniform_wind(0.0, 0.0, START_UTC)], np.array([START_UTC_S]))
    with pytest.raises(ValueError, match="every flight needs its wind field"):
        fly(*args, _params("air"), words, **common)
    with pytest.raises(ValueError, match="the flights take no wind"):
        fly(*args, _params("ground"), words, **common, winds=winds)
    with pytest.raises(ValueError, match="none of"):
        replace(_params("air"), words_frame="sky").check(words.spec, 2.0)


def test_a_field_that_ends_under_the_highest_height_the_words_can_hold_is_refused():
    """No word may fly a flight out of its field (`in_wind.require_winds`): the field reaches the airport's elevation +
    the top level and its band (`Words.highest_height_m`), or the executor refuses the flight before it flies."""
    geometry, words, inputs, row = _flight()
    whole = uniform_wind(0.0, 0.0, START_UTC)
    highest = geometry.elevation_m + words.highest_height_m
    assert whole.heights_m[-1] >= highest                                  # the fields of the tests reach it
    short = replace(whole, heights_m=whole.heights_m - (whole.heights_m[-1] - highest) - 1.0)   # its top 1 m under
    with pytest.raises(ValueError, match="ends under the highest height their words can hold"):
        fly(inputs, Sentences([row], middle_each([row], words), words, step_s=2.0, device=CPU),
            Runways.of([geometry], words.spec, dtype=F64, device=CPU),
            AirportCharts.of([geometry], dtype=F64, device=CPU), _params("air"),
            words, time_limit_s=torch.tensor([10.0], dtype=F64), reserve_s=0.0,
            winds=FlightWinds([short], np.array([START_UTC_S])))


def test_a_done_flight_that_sinks_below_the_field_does_not_stop_the_batch():
    """A batch flies on until every flight is done: a done flight descending through the ground (below the field's
    lowest height) keeps its last wind, and the other flight flies on in the field."""
    words = Words(spec())
    geometry, _, low, low_row = _flight(height_m=20.0, ground_mps=90.0, level_m=0.0)
    _, _, high, high_row = _flight(height_m=900.0)
    low.initial_state[0, 5] = math.radians(-12.0)              # diving 20 m up: no target can hold it above the field
    inputs = FlightInputs(**{name: torch.cat([getattr(low, name), getattr(high, name)])
                             for name in ("initial_state", "aero_params", "frame_params", "max_thrust_n",
                                          "bypass_ratio")})
    wind = uniform_wind(0.0, -10.0, START_UTC)
    flown = fly(inputs, Sentences([low_row, high_row], middle_each([low_row, high_row], words), words, step_s=2.0, device=CPU),
                Runways.of([geometry] * 2, words.spec, dtype=F64, device=CPU),
                AirportCharts.of([geometry] * 2, dtype=F64, device=CPU),
                _params("air"), words,
                time_limit_s=torch.tensor([3.0, 60.0], dtype=F64), reserve_s=0.0,
                winds=FlightWinds([wind, wind], np.array([START_UTC_S, START_UTC_S])))
    states = flown.states.numpy()
    assert int(flown.done_cycle[0]) <= 2 and int(flown.done_cycle[1]) == 59
    assert np.nanmin(states[0, :, 2]) < 0.0                                         # it sank below the field
    assert np.isfinite(states[1, -1]).all()


def test_the_winds_of_some_flights_are_taken_in_their_order():
    """`FlightWinds.take` (a loop's copy, a closed loop's flights flown): each flight's field and start, repeats too."""
    a, b = uniform_wind(1.0, 0.0, START_UTC), uniform_wind(0.0, 1.0, START_UTC)
    winds = FlightWinds([a, b], np.array([START_UTC_S, START_UTC_S + 60.0]))
    taken = winds.take([1, 0, 1])
    assert taken.fields == [b, a, b] and np.array_equal(taken.start_utc_s, [START_UTC_S + 60.0, START_UTC_S,
                                                                            START_UTC_S + 60.0])
