"""The ISA air every model of the repository flies in, torch-free: the constants (one definition: `torch_dynamics`, the
casadi model's mirror and the executor's generated C++ constants read them) and the density and airspeed conversion in
numpy, for readers that import no model (the labeller, `labeller.air`)."""

from __future__ import annotations

import numpy as np

ISA_T0_K = 288.15
ISA_LAPSE_K_PER_M = 0.0065
ISA_RHO0_KG_M3 = 1.225
ISA_DENSITY_EXPONENT = 4.25588


def isa_density(altitude_m: np.ndarray) -> np.ndarray:
    """The simplified ISA density at ``altitude_m`` (MSL), kg/m³: the expression of `torch_dynamics.isa_density` and
    the executor's C++ plant."""
    temperature = ISA_T0_K - ISA_LAPSE_K_PER_M * np.asarray(altitude_m, dtype=np.float64)
    return ISA_RHO0_KG_M3 * (temperature / ISA_T0_K) ** ISA_DENSITY_EXPONENT


def ias_from_tas_mps(tas_mps: np.ndarray, altitude_m: np.ndarray) -> np.ndarray:
    """True airspeeds as indicated airspeeds at ``altitude_m`` (MSL): ``· √(ρ(h) / ρ0)``, the inverse of the
    conversion the executor's speed law flies a speed word by (TAS = IAS · √(ρ0 / ρ(h)),
    `executor.speed.tas_mps`; compressibility left out, design W3)."""
    return np.asarray(tas_mps, dtype=np.float64) * np.sqrt(isa_density(altitude_m) / ISA_RHO0_KG_M3)
