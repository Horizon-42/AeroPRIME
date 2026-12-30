"""The polar and the air in torch: the ISA density and the lift and drag coefficients with the stall, the same
expressions as the casadi model (`casadi_exprs`) and the executor's C++ plant (its constants are generated from these,
`executor.gen_cpp_constants`). The Training view's attitude reads them (`campaign/training_attitude.py`).

Geodetic state rows are ``(lat_deg, lon_deg, alt_m, V, psi, gamma, mass_kg)`` (`STATE_NAMES`).
"""

from __future__ import annotations

import torch

from aircraft.aero_params import AERO_ROW_FIELDS

from .common import GRAVITY_MPS2
from .isa import ISA_DENSITY_EXPONENT, ISA_LAPSE_K_PER_M, ISA_RHO0_KG_M3, ISA_T0_K

STATE_NAMES = ("lat_deg", "lon_deg", "alt_m", "V", "psi", "gamma", "mass_kg")


def _require_last_dim(tensor: torch.Tensor, expected: int, name: str) -> None:
    if tensor.shape[-1] != expected:
        raise ValueError(f"{name} must end in {expected} values, got shape {tuple(tensor.shape)}")


def isa_density(altitude_m: torch.Tensor) -> torch.Tensor:
    """The same simplified ISA density expression used by the CasADi model."""
    temperature = ISA_T0_K - ISA_LAPSE_K_PER_M * altitude_m
    return ISA_RHO0_KG_M3 * (temperature / ISA_T0_K).pow(ISA_DENSITY_EXPONENT)


def aerodynamic_coefficients(
    load_factor: torch.Tensor,
    speed_mps: torch.Tensor,
    mass_kg: torch.Tensor,
    density: torch.Tensor,
    aero_params: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(Cl, Cd, stalled)`` with CasADi-identical stall handling."""
    _require_last_dim(aero_params, len(AERO_ROW_FIELDS), "aero_params")
    # the aero row in `aircraft.aero_params.AERO_ROW_FIELDS`' order (a mirror: unpacked by position)
    area, cl_max, cd0, induced_k, stall_threshold, k_stall = aero_params.unbind(-1)
    cl_required = (
        load_factor * mass_kg * GRAVITY_MPS2
        / (0.5 * density * area * speed_mps.square())
    )
    ratio = cl_required / cl_max
    stalled = ratio > 1.0
    cl = torch.where(stalled, cl_max, cl_required)
    stall_fraction = torch.minimum(ratio, torch.ones_like(ratio))
    transition = ((stall_fraction - stall_threshold) / (1.0 - stall_threshold)).clamp(
        min=0.0, max=1.0
    )
    smooth = transition.square() * (3.0 - 2.0 * transition)
    stall_drag = torch.where(
        ratio > stall_threshold, smooth * k_stall, torch.zeros_like(ratio)
    )
    cd = cd0 + induced_k * cl.square() + stall_drag
    return cl, cd, stalled
