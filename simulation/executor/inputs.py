"""A flight's physical inputs as the executor takes them: its aero row (`AeroRow`) and the batch's context
(`FlightInputs`). Built from the data by `labeller.flights.flight_inputs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch


class AeroRow(NamedTuple):
    """A flight's aero row, in the order of `FlightInputs.aero_params` (`aircraft.aero_params.AERO_ROW_FIELDS`, written by
    `AeroParams.row`)."""

    area_m2: float
    cl_max: float
    cd0: float
    k: float
    stall_threshold: float
    k_stall: float


@dataclass(frozen=True)
class FlightInputs:
    """The batch's physical context, float64, one row per flight."""

    initial_state: torch.Tensor     # [B,7] geodetic, at the row the flight is flown from
    aero_params: torch.Tensor       # [B,6]
    frame_params: torch.Tensor      # [B,4] the chart the rollout integrates in: the airport's
    max_thrust_n: torch.Tensor      # [B]
    bypass_ratio: torch.Tensor      # [B] the airframe ``openap``'s; NaN under ``fleet`` (the thrust's range fixed)
