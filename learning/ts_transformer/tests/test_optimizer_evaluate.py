"""The optimizer readout's two conversions: a stored start row to a geodetic state, a replay to the executor's 2 s
rows (`experiments/optimizer_evaluate.py`)."""

import math

import numpy as np
import pytest

from geokit import wgs84_curvature_radii
from executor.frame import ALT, LAT, LON, PSI, SPEED
from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference
from ts_transformer.campaign.optimizer_tracks import track_rows
from ts_transformer.experiments.optimizer_evaluate import start_state


def straight_replay(seconds: float, dt: float, speed: float = 70.0, psi: float = 0.0, climb: float = -3.0):
    """A replay flying east (ψ = 0) along the equator at ``speed``, ``climb`` m/s, ``dt`` apart to ``seconds``."""
    meridian, normal = wgs84_curvature_radii(0.0)
    t = np.arange(0.0, seconds + 1e-9, dt)
    gamma = math.asin(climb / speed)
    horizontal = speed * math.cos(gamma) * t
    samples = np.column_stack([t, np.degrees(horizontal * math.sin(psi) / meridian),
                               np.degrees(horizontal * math.cos(psi) / normal), 1000.0 + climb * t,
                               np.full_like(t, speed), np.full_like(t, psi), np.full_like(t, gamma),
                               np.full_like(t, 60000.0)])
    return samples, np.full_like(t, 1.0)


def test_rows_interpolate_and_carry_the_last_sample_on():
    samples, load = straight_replay(9.5, 0.5)
    states, factors = track_rows(samples, load, 2.0, limit_rows=100)
    assert len(states) == 6                                  # 0, 2, …, 10 s: the first row at or after 9.5 s
    _, normal = wgs84_curvature_radii(0.0)
    east = np.radians(states[:, LON]) * normal
    assert np.allclose(np.diff(east), 2.0 * 70.0 * math.cos(math.asin(-3.0 / 70.0)), atol=1e-3)
    assert np.allclose(states[:, ALT], 1000.0 - 3.0 * np.arange(6) * 2.0, atol=1e-6)
    assert np.allclose(states[:, SPEED], 70.0) and np.allclose(factors, 1.0)


def test_rows_stop_at_the_limit_and_unwrap_the_heading():
    samples, load = straight_replay(20.0, 0.6, psi=math.pi - 0.01)    # rows fall between samples
    samples[1::2, 5] = -math.pi + 0.01                       # the heading wraps every other sample
    states, _ = track_rows(samples, load, 2.0, limit_rows=4)
    assert len(states) == 5
    assert np.all(np.abs(np.abs(states[:, PSI]) - math.pi) < 0.02)


def test_rows_refuse_a_replay_not_from_zero():
    samples, load = straight_replay(4.0, 0.5)
    samples[:, 0] += 1.0
    with pytest.raises(ValueError):
        track_rows(samples, load, 2.0, limit_rows=10)


def test_start_state_reads_compass_track_and_rates():
    frame = AirportENUFrame.for_airport(AirportReference("KRDU", 35.0, -78.0, 100.0))
    state = start_state(np.array([0.0, 0.0, 900.0, 90.0, 80.0, -4.0]), frame, 60000.0)
    assert state.latitude == pytest.approx(35.0) and state.longitude == pytest.approx(-78.0)
    assert state.psi == pytest.approx(0.0, abs=1e-12)        # compass 090° = math-ENU east
    assert state.V == pytest.approx(math.hypot(80.0, 4.0)) and state.gamma == pytest.approx(math.atan2(-4.0, 80.0))
    assert state.altitude == 900.0 and state.m == 60000.0
