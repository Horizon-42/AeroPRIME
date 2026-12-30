"""`build_series`' threshold crossing (contract C3): the observed crossing with and without a fitted tail, and the
terminal weight both share. (Named `test_windows.py` until 2026-11-15; the windows of stage D are `test_fixed_sets.py`,
`test_window_*.py`.)
"""

import math
from dataclasses import replace

import numpy as np
import pytest

import ts_transformer.data.channels as ch
import ts_transformer.data.series as series_module
from ts_transformer.data.series import build_series
from ts_transformer.data.series_settings import SeriesSettings

AIRPORT, RUNWAY = "KRDU", "05L"


def _fitted_tail_flight():
    """A 100 m/s northbound final ending 500 m short of its published threshold."""
    from geokit import METRES_PER_DEG_LAT, metres_per_deg_lon

    lat0, lon0, elevation = 35.0, -78.0, 100.0
    cross_m, crossing_height_m = 25.0, 17.5
    waypoints = []
    for along_m in range(-5000, 0, 500):
        time_s = (along_m + 5000) / 100.0
        height = crossing_height_m - math.tan(math.radians(3.0)) * along_m
        waypoints.append([
            time_s,
            lon0 + cross_m / metres_per_deg_lon(lat0),
            lat0 + along_m / METRES_PER_DEG_LAT,
            elevation + height,
        ])
    return {
        "id": "FIT001", "callsign": "FIT001", "type": "A320", "icao24": "abc001",
        "arr_airport": "KFIT", "runway": "36",
        "landing_time_utc": "2026-01-01T00:00:00Z",
        "altitude_source": "opensky_history_geoaltitude_m",
        "runway_target": {
            "lat": lat0, "lon": lon0, "elevation_msl_m": elevation,
            "elevation_hae_m": elevation, "hae_minus_msl_m": 0.0, "course_deg": 0.0,
            "threshold_crossing_height_m": 15.0, "published_glidepath_deg": 3.0,
            "position_source": "faa_cifp_path_point",
            "vertical_source": "faa_cifp_path_point",
        },
        "waypoints": waypoints,
    }


def _post_threshold_flight():
    """The fitted-tail fixture continued 500 m beyond the threshold."""
    from geokit import METRES_PER_DEG_LAT, metres_per_deg_lon

    flight = _fitted_tail_flight()
    lat0, lon0, elevation = 35.0, -78.0, 100.0
    cross_m, crossing_height_m = 25.0, 17.5
    along_m = 500.0
    time_s = 55.0
    height = crossing_height_m - math.tan(math.radians(3.0)) * along_m
    flight["waypoints"].append([
        time_s,
        lon0 + cross_m / metres_per_deg_lon(lat0),
        lat0 + along_m / METRES_PER_DEG_LAT,
        elevation + height,
    ])
    return flight


# ── Windowing + masking ──────────────────────────────────────────────────────


def test_observed_threshold_crossing_does_not_depend_on_a_fitted_tail(monkeypatch):
    monkeypatch.setattr(series_module, "fit_flight_final_approach", lambda _flight: None)
    config = SeriesSettings(seq_len=3, dt_s=2.0)
    series, report = build_series([_post_threshold_flight()], config, airport="KFIT")

    assert report.built == 1
    assert series[0].times[-1] == pytest.approx(48.0)
    assert series[0].supervision_times[-1] == pytest.approx(50.0)
    assert series[0].supervision_values[-1, ch.IDX["n"]] == pytest.approx(0.0, abs=1e-6)


def test_without_a_fit_only_a_crossing_on_the_final_counts():
    """Contract C3 on observed rows (code-health follow-up 14): a flight without a fit is scanned from row 1, and a
    plane pass abeam — or on the final's course line but flown across it — is not its arrival."""
    from aerodynamic_model.coordinate_frames import AirportENUFrame

    frame = AirportENUFrame(lat0=35.0, lon0=-78.0, alt0=0.0, code="KXXX")
    # runway course north (math 90°): 3 km abeam flying north through the plane, then around onto the final
    abeam = [(3_000.0, n) for n in np.arange(-2_000.0, 1_001.0, 500.0)]
    final = [(0.0, n) for n in np.arange(-3_000.0, 301.0, 300.0)]
    rows = np.array([(e, n, 500.0) for e, n in abeam + final])
    times = np.arange(len(rows)) * 10.0
    kwargs = dict(target_chart=np.zeros(3), runway_heading_rad=math.pi / 2, fitted=None)
    crossing_time, values = series_module._observed_threshold_crossing(times, rows, frame, **kwargs)
    assert crossing_time > times[len(abeam)] and values[0] == pytest.approx(0.0) and values[1] == pytest.approx(0.0)
    # the abeam pass alone never lands
    assert series_module._observed_threshold_crossing(times[: len(abeam)], rows[: len(abeam)], frame, **kwargs) is None
    # inside the cone at the threshold but flown 55° across the course: not the arrival; the same pass down the course is
    across = np.array([(-160.0, -120.0, 50.0), (-60.0, -50.0, 40.0), (40.0, 20.0, 30.0), (140.0, 90.0, 20.0)])
    along = across.copy()
    along[:, 0] = 20.0
    assert series_module._observed_threshold_crossing(times[:4], across, frame, **kwargs) is None
    assert series_module._observed_threshold_crossing(times[:4], along, frame, **kwargs) is not None


def test_observed_and_fitted_threshold_crossings_share_the_terminal_weight_contract():
    """Review 2026-09-09 A-3: the crossing used to be supervised under two contracts chosen
    by ADS-B coverage — an observed one flat at 1/C with no terminal emphasis, a fitted one
    with the terminal emphasis on position and nothing on velocity. Now the terminal emphasis
    is a property of the terminal ROW, whichever way it was obtained, and the rest of the row
    keeps its origin's own weights (measured: all six channels; extrapolated: position only).
    """
    config = SeriesSettings(seq_len=3, dt_s=2.0, fitted_tail_position_weight=0.25, fitted_terminal_position_weight=1.0)
    measured = 1.0 / len(ch.CHANNELS)
    n_position = len(ch.POSITION_IDX)

    observed, _ = build_series([_post_threshold_flight()], config, airport="KFIT")
    observed_terminal = observed[0].supervision_weights[-1]
    fitted, _ = build_series([_fitted_tail_flight()], config, airport="KFIT")
    fitted_terminal = fitted[0].supervision_weights[-1]

    # Position: each origin's own weight plus the SAME terminal emphasis.
    assert observed_terminal[:3] - measured == pytest.approx(
        config.fitted_terminal_position_weight / n_position)
    assert fitted_terminal[:3] - config.fitted_tail_position_weight / n_position == pytest.approx(
        config.fitted_terminal_position_weight / n_position)
    # Velocity: real (interpolated between two measured samples) on the observed crossing,
    # a placeholder on the fitted one.
    assert observed_terminal[3:] == pytest.approx(measured)
    assert np.all(fitted_terminal[3:] == 0.0)
    # Every other measured row is untouched by the emphasis.
    assert np.all(observed[0].supervision_weights[:-1] == pytest.approx(measured))

    # No terminal emphasis asked for: the observed crossing is a plain measured row again.
    plain = replace(config, fitted_terminal_position_weight=0.0)
    observed, _ = build_series([_post_threshold_flight()], plain, airport="KFIT")
    assert np.all(observed[0].supervision_weights[-1] == pytest.approx(measured))


