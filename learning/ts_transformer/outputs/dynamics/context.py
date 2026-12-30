"""The per-flight physical context a rollout needs, read off a `FlightSeries` at an anchor: the state there, the
aircraft's aero row and installed thrust, and the chart. (A control model's context — its condition row, its box and
the lookback's implied controls — is archived with the one-tier config, 2026-11-06:
the thesis repository.)
"""

from __future__ import annotations

import numpy as np

from ts_transformer.data.channels import states_from_channels
from ts_transformer.data.series import FlightSeries


def rollout_context(series: FlightSeries, anchor: int) -> dict[str, np.ndarray]:
    """The flight's physical context at ``anchor``, what any rollout of it needs whoever commands
    it: the state there (geodetic), the airframe's aero row, the installed thrust and the chart
    the rollout integrates in."""
    scenario = series.scenario
    aircraft, aero = scenario.dynamics("a rollout")
    initial = states_from_channels(
        np.array([0.0], dtype=np.float64),
        series.values[anchor : anchor + 1],
        series.frame,
        mass_kg=float(scenario.initial.m),
    )[0][1]
    heading = float(getattr(series.frame, "heading_rad", 0.0))
    return {
        "initial_state": np.array(
            [
                initial.latitude,
                initial.longitude,
                initial.altitude,
                initial.V,
                initial.psi,
                initial.gamma,
                initial.m,
            ],
            dtype=np.float64,
        ),
        "aero_params": np.array(
            [aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall],
            dtype=np.float64,
        ),
        "max_thrust_n": np.array(float(aircraft.engine.max_thrust_total_n), dtype=np.float64),
        "frame_params": np.array(
            [series.frame.lat0, series.frame.lon0, series.frame.alt0, heading],
            dtype=np.float64,
        ),
    }
