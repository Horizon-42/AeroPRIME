"""The channel contract: the round trip through the chart, the velocity seam, the frames.

Split from `test_ts_transformer.py` on 2026-09-10 (review §4.6); the one-tier config's conditioning channels and a control
model's dynamics context are archived with that config (2026-11-06).
"""

import math

import numpy as np
import pytest

import ts_transformer.data.channels as ch
import aerodynamic_model.coordinate_frames as frames
import ts_transformer.data.series as series_module
from aerodynamic_model.common import GeodeticState
from ts_transformer.data.series import build_series
from ts_transformer.data.series_settings import SeriesSettings
from ts_transformer.outputs.dynamics.context import rollout_context
from ts_transformer.data.synthetic import synthetic_arrivals
from ts_transformer.tests.support_prediction import series as _series

AIRPORT, RUNWAY = "KRDU", "05L"


def _frame() -> frames.ENUFrame:
    return frames.ENUFrame(lat0=35.8745, lon0=-78.8020, alt0=133.0)


def _state(*, lat=35.90, lon=-78.85, alt=900.0, V=90.0, psi=0.5, gamma=-0.05, m=60_000.0):
    return GeodeticState(latitude=lat, longitude=lon, altitude=alt, V=V, psi=psi,
                         gamma=gamma, m=m)


# ── Channel contract ─────────────────────────────────────────────────────────

def test_channels_round_trip_reproduces_the_original_states():
    # The forward map goes through ground speed (V*cos gamma) and the inverse recomposes
    # V from three components; the two must compose to the identity or every exported
    # trajectory carries a systematic speed/angle bias that no metric would attribute here.
    frame = _frame()
    samples = [
        (0.0, _state(psi=0.5, gamma=-0.05)),
        (2.0, _state(lat=35.91, psi=-2.9, gamma=0.02, V=110.0)),
        (4.0, _state(lat=35.92, psi=3.0, gamma=-0.10, V=70.0)),
    ]
    times, values = ch.channels_from_states(samples, frame)
    recovered = ch.states_from_channels(times, values, frame, mass_kg=60_000.0)

    for (t_in, s_in), (t_out, s_out) in zip(samples, recovered):
        assert t_out == pytest.approx(t_in)
        assert s_out.latitude == pytest.approx(s_in.latitude, abs=1e-9)
        assert s_out.longitude == pytest.approx(s_in.longitude, abs=1e-9)
        assert s_out.altitude == pytest.approx(s_in.altitude, abs=1e-9)
        assert s_out.V == pytest.approx(s_in.V, rel=1e-12)
        assert s_out.psi == pytest.approx(s_in.psi, abs=1e-12)
        assert s_out.gamma == pytest.approx(s_in.gamma, abs=1e-12)


def test_a_vertical_only_velocity_survives_the_channel_round_trip():
    """With zero ground speed the state's V·sin(gamma) is the channel's udot (gamma is not set to 0)."""
    frame = frames.ENUFrame(lat0=35.9, lon0=-78.8, alt0=100.0)
    values = np.zeros((1, len(ch.CHANNELS)))
    values[0, ch.IDX["u"]] = 500.0
    values[0, ch.IDX["udot"]] = -4.0
    (_t, state), = ch.states_from_channels(np.array([0.0]), values, frame, mass_kg=60_000.0)
    assert state.V * math.sin(state.gamma) == pytest.approx(-4.0)


def test_heading_uses_math_enu_not_compass_bearing():
    # psi = 0 must mean due EAST (math-ENU), not due north. Getting this backwards is a
    # reflection about the 45-degree line: it still produces plausible-looking tracks and
    # plausible-looking metrics, and it silently reads an aligned aircraft as a 90-degree
    # intercept. Assert the velocity channels directly, both directions. The 0.5%
    # tolerance absorbs the transport factor (a chart derivative is the physical
    # component ± ~0.3%); a swapped convention is a 100-vs-0 error, not a 0.5% one.
    frame = _frame()
    eastbound = [(0.0, _state(psi=0.0, gamma=0.0, V=100.0))]
    _, values = ch.channels_from_states(eastbound, frame)
    assert values[0, ch.IDX["edot"]] == pytest.approx(100.0, rel=5e-3)
    assert values[0, ch.IDX["ndot"]] == pytest.approx(0.0, abs=1e-9)

    northbound = [(0.0, _state(psi=math.pi / 2, gamma=0.0, V=100.0))]
    _, values = ch.channels_from_states(northbound, frame)
    assert values[0, ch.IDX["edot"]] == pytest.approx(0.0, abs=1e-9)
    assert values[0, ch.IDX["ndot"]] == pytest.approx(100.0, rel=5e-3)

    # ...and the inverse agrees EXACTLY: pure-north velocity reads back as psi = +90 deg
    # (the transport factors cancel through the round trip).
    back = ch.states_from_channels(np.array([0.0]), values, frame, mass_kg=1.0)
    assert back[0][1].psi == pytest.approx(math.pi / 2)


def test_transport_factors_are_pinned_at_the_closed_form():
    # The full-transport Jacobian from a physical ENU velocity to this chart's
    # derivatives: f_n = A/(R_M+h), f_e = A·cos(lat0)/((R_N+h)·cos(lat)). Pinned
    # against an independent evaluation of the closed form at lat=35.90, h=900 m with
    # the _frame() anchor — a regression in either radius, either cosine, or the h
    # term moves these in the 4th–6th decimal.
    frame = _frame()
    f_e, f_n = frame.chart_velocity_factors(35.90, 900.0)
    assert f_e == pytest.approx(0.9990293554373, abs=1e-10)
    assert f_n == pytest.approx(1.0031236001934, abs=1e-10)

    # Wiring: the factors land on the right axes with the state's own position.
    northbound = [(0.0, _state(psi=math.pi / 2, gamma=0.0, V=100.0))]
    _, values = ch.channels_from_states(northbound, frame)
    assert values[0, ch.IDX["ndot"]] == pytest.approx(100.0 * f_n, rel=1e-12)


def test_integrating_the_velocity_channels_reproduces_the_position_channels():
    # THE transport-consistency property (2026-07-20 finding A7): for a state sequence
    # whose (V, psi, gamma) is the true physical velocity of its own positions, the
    # velocity channels are the exact time derivatives of the position channels.
    # Generate such a sequence with explicit-Euler steps of the geodetic position
    # kinematics (lat_dot = V_north/(R_M+h) etc. — the optimizer's full-transport RHS)
    # at constant physical velocity. The chart coordinates are linear in (lat, lon,
    # alt), so each Euler step's chart displacement is EXACTLY dt times the chart
    # derivative at the step start — a forward difference against edot/ndot/udot at the
    # step's left endpoint is an identity up to float rounding. Before the fix the
    # velocity channels held the raw physical components, off by the transport factors
    # (~0.3%, i.e. ~0.3 m/s here); the tolerance is ~3000x tighter than that regression.
    from geokit import wgs84_curvature_radii

    frame = _frame()
    V, psi, gamma = 100.0, 0.9, -0.05
    ground = V * math.cos(gamma)
    v_east, v_north, v_up = ground * math.cos(psi), ground * math.sin(psi), V * math.sin(gamma)

    lat, lon, alt = 35.95, -78.90, 1200.0
    dt = 0.05
    samples = []
    for k in range(3):
        samples.append((k * dt, _state(lat=lat, lon=lon, alt=alt, V=V, psi=psi, gamma=gamma)))
        r_m, r_n = wgs84_curvature_radii(lat)
        lat_rate = math.degrees(v_north / (r_m + alt))
        lon_rate = math.degrees(v_east / ((r_n + alt) * math.cos(math.radians(lat))))
        lat, lon, alt = lat + lat_rate * dt, lon + lon_rate * dt, alt + v_up * dt

    times, values = ch.channels_from_states(samples, frame)
    for step in (0, 1):
        for position, derivative in (("e", "edot"), ("n", "ndot"), ("u", "udot")):
            forward = (values[step + 1, ch.IDX[position]] - values[step, ch.IDX[position]]) / dt
            assert forward == pytest.approx(values[step, ch.IDX[derivative]], rel=1e-6), (
                f"d({position})/dt != {derivative} at step {step}"
            )


def test_channels_place_the_frame_origin_at_the_threshold():
    # u is height above the THRESHOLD, not above the ellipsoid — so a state sitting exactly
    # at the frame anchor has all-zero position channels.
    frame = _frame()
    at_origin = [(0.0, _state(lat=frame.lat0, lon=frame.lon0, alt=frame.alt0))]
    _, values = ch.channels_from_states(at_origin, frame)
    assert values[0, ch.IDX["e"]] == pytest.approx(0.0)
    assert values[0, ch.IDX["n"]] == pytest.approx(0.0)
    assert values[0, ch.IDX["u"]] == pytest.approx(0.0)


def test_a_series_is_charted_in_the_threshold_s_enu_frame():
    enu_series, _ = _series(n_flights=1)
    assert type(enu_series[0].frame) is frames.ENUFrame
    assert rollout_context(enu_series[0], 10)["frame_params"][3] == pytest.approx(0.0)      # no chart rotation


def test_airport_enu_frame_is_anchored_at_the_airport_reference_point():
    target = _state(psi=0.73)
    reference = frames.AirportReference(
        code="KRDU", lat=35.878659, lon=-78.7873, elevation_msl_m=132.59
    )
    frame = frames.AirportENUFrame.for_airport(reference)
    assert (frame.lat0, frame.lon0, frame.alt0, frame.code) == (
        reference.lat, reference.lon, reference.elevation_msl_m, "KRDU"
    )
    # The airport chart never anchors at a state.
    with pytest.raises(TypeError, match="for_airport"):
        frames.AirportENUFrame.for_state(target)


def test_target_chart_is_exactly_the_origin_under_threshold_anchored_frames():
    # Every consumer that used to say "the origin" now measures from target_chart. Under the
    # threshold-anchored frames that must be EXACTLY (0, 0, 0) — not approximately — so the
    # refactor is bit-identical for them (x - 0.0 is x).
    series, _ = _series(n_flights=1)
    assert np.array_equal(series[0].target_chart, np.zeros(3))
    values = np.zeros((2, len(ch.CHANNELS)))
    values[1, ch.IDX["e"]], values[1, ch.IDX["n"]] = 3.0, 4.0
    assert ch.horizontal_distance_m(values, np.zeros(3)) == pytest.approx([0.0, 5.0])
    # ...and from a displaced target it is the distance to THAT point, not to the origin.
    assert ch.horizontal_distance_m(values, np.array([3.0, 4.0, 0.0])) == pytest.approx([5.0, 0.0])


def test_resample_lands_on_a_regular_grid_without_extrapolating():
    times = np.array([0.0, 1.0, 3.0, 7.5])
    values = np.tile(np.arange(len(times), dtype=float)[:, None], (1, len(ch.CHANNELS)))
    grid, resampled = ch.resample_uniform(times, values, 2.0)

    assert np.allclose(np.diff(grid), 2.0)
    assert grid[0] == 0.0
    # Never past the last real sample: 7.5s of track on a 2s grid stops at 6.0.
    assert grid[-1] == pytest.approx(6.0)
    assert len(resampled) == len(grid)


def test_resample_keeps_the_clocks_whole_multiples_on_a_moved_clock():
    """A clock zero 0.7 s after the first sample (`series.build_series`' ``row_start``): the grid starts at its zero,
    never before the first sample."""
    times = np.array([-0.7, 0.3, 2.3, 6.0])
    values = np.tile(times[:, None], (1, len(ch.CHANNELS)))
    grid, resampled = ch.resample_uniform(times, values, 2.0)
    assert grid.tolist() == [0.0, 2.0, 4.0, 6.0]
    assert np.allclose(resampled[:, 0], grid)


def test_rows_on_the_utc_steps_start_at_the_first_even_second_and_take_the_entry_with_them():
    """`series.on_utc_steps`: a flight entering 1.3 s before an even second has its first row there — its clock zero
    and its source's entry moved to it, its rows the UTC clock's even seconds; one entering on an even second is built as
    the models build it; a first row a whole step after the first sample is refused."""
    from trajectory_data_process.harvest.utc import parse_iso_utc_s

    flights = synthetic_arrivals(AIRPORT, RUNWAY, n_flights=2, seed=3)
    flights[0]["entry_time_utc"], flights[1]["entry_time_utc"] = "2026-06-01T11:00:00.700Z", "2026-06-01T11:00:04Z"
    config = SeriesSettings()
    models, _ = build_series(flights, config, airport=AIRPORT)
    steps, _ = build_series(flights, config, airport=AIRPORT, row_start=series_module.on_utc_steps(2.0))
    moved, same = steps
    assert moved.scenario.source["entry_time_utc"] == "2026-06-01T11:00:02.000Z"
    assert models[0].scenario.source["entry_time_utc"] == "2026-06-01T11:00:00.700Z"
    assert np.array_equal(moved.times, 2.0 * np.arange(len(moved.times)))
    assert parse_iso_utc_s(moved.scenario.source["entry_time_utc"]) % 2.0 == 0.0
    # the same flight, 1.3 s later along its own track: its first row lies between the models' rows 0 and 1
    assert len(moved.times) in (len(models[0].times) - 1, len(models[0].times))
    for c in (0, 1, 2):
        lo, hi = sorted((models[0].values[0, c], models[0].values[1, c]))
        assert lo - 1.0 <= moved.values[0, c] <= hi + 1.0
    assert same.scenario.source == models[1].scenario.source
    assert np.array_equal(same.times, models[1].times) and np.array_equal(same.values, models[1].values)
    with pytest.raises(ValueError, match="not within one 2 s step"):
        build_series(flights, config, airport=AIRPORT, row_start=lambda dataset_id, source: 2.0)


def test_resample_rejects_a_track_shorter_than_one_step():
    with pytest.raises(ValueError, match="too short"):
        ch.resample_uniform(np.array([0.0, 0.5]), np.zeros((2, len(ch.CHANNELS))), 4.0)
