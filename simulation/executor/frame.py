"""The dynamics' state rows and the airport charts they are read in.

The rollout carries geodetic rows ``(lat, lon, alt, V, ψ, γ, m)``
(`aerodynamic_model.torch_dynamics.STATE_NAMES`), ψ in the math convention (east 0,
counter-clockwise), so a POSITIVE bank turns LEFT. The words speak compass tracks (true north 0,
clockwise), geometric MSL heights, ground speeds, and metres in the airport frame
(`vocabulary.airport.AirportGeometry.frame`). The C++ executor reads the rows in the charts
(`cpp/src/frame.cpp`, `executor.read_rows`); this module holds the rows' columns and the charts.

No wind: the ground track is ψ and the ground speed is ``V cos γ``. The height is the geodetic row's
own altitude — the chart the rollout integrates in carries height above the threshold elevation, not
a tangent plane's up axis, so nothing here corrects for the earth's curvature.

Design: vocabulary.md §5 (D58).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from aerodynamic_model.torch_dynamics import STATE_NAMES
from vocabulary.airport import AirportGeometry
from vocabulary.terrain import CELL_M

LAT, LON, ALT, SPEED, PSI, GAMMA, MASS = (STATE_NAMES.index(name) for name in
                                          ("lat_deg", "lon_deg", "alt_m", "V", "psi", "gamma", "mass_kg"))


@dataclass(frozen=True)
class AirportCharts:
    """Each flight's airport frame, one row per flight: the same projection as
    `AirportENUFrame.horizontal_from_latlon`, read off the frame object itself, and the airport elevation E the level
    words are heights above (`AirportGeometry.elevation_m`)."""

    lat0_deg: torch.Tensor          # [B]
    lon0_deg: torch.Tensor          # [B]
    m_per_deg_lon: torch.Tensor     # [B]
    elevation_m: torch.Tensor       # [B], E (MSL m)
    #: [B] each flight's airport's ground (`ground_of`), one object per airport, shared by its flights
    grounds: tuple

    @classmethod
    def of(cls, geometries: Sequence[AirportGeometry], *, dtype: torch.dtype, device: torch.device) -> AirportCharts:
        def column(values: list[float]) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device=device)
        grounds = {code: ground_of(g) for code, g in {g.code: g for g in geometries}.items()}
        return cls(lat0_deg=column([g.frame.lat0 for g in geometries]),
                   lon0_deg=column([g.frame.lon0 for g in geometries]),
                   m_per_deg_lon=column([g.frame.m_per_deg_lon for g in geometries]),
                   elevation_m=column([g.elevation_m for g in geometries]),
                   grounds=tuple(grounds[g.code] for g in geometries))


def ground_of(geometry: AirportGeometry) -> "cpp.Ground":
    """The airport's ground the executor's terrain contact reads (`ends.terrain_contact`): its terrain grid's
    ``top_msl`` layer (`vocabulary.terrain`; refused by name where the geometry holds no grid)."""
    from executor import _executor_cpp as cpp

    grid = geometry.require_terrain()
    return cpp.Ground(np.ascontiguousarray(grid.top_msl), grid.origin_e_m, grid.origin_n_m, CELL_M)


@dataclass(frozen=True)
class Kinematics:
    """What the laws read, ``[B]`` each: position in the airport frame, geometric MSL height,
    airspeed, compass track, path angle (climbing positive), ground speed, mass."""

    e_m: torch.Tensor
    n_m: torch.Tensor
    height_m: torch.Tensor
    speed_mps: torch.Tensor
    track_deg: torch.Tensor
    gamma_rad: torch.Tensor
    ground_speed_mps: torch.Tensor
    mass_kg: torch.Tensor

