import casadi as ca

from .common import GRAVITY_MPS2
from .isa import ISA_DENSITY_EXPONENT, ISA_LAPSE_K_PER_M, ISA_RHO0_KG_M3, ISA_T0_K

def clamp_expr(x, lower, upper):
    return ca.fmin(ca.fmax(x, lower), upper)

def isa_density_expr(h):
    """`isa.isa_density` as a casadi expression (the constants are `isa`'s)."""
    T_h = ISA_T0_K - ISA_LAPSE_K_PER_M * h
    return ISA_RHO0_KG_M3 * (T_h / ISA_T0_K)**ISA_DENSITY_EXPONENT

def aerodynamic_coefficients_expr(n_cmd, V, m, rho, aero_params):
    # the aero row in `aircraft.aero_params.AERO_ROW_FIELDS`' order (a mirror: unpacked by position)
    S, Cl_max, Cd0, k, stall_threshold, k_stall = aero_params[0], aero_params[1], aero_params[2], aero_params[3], aero_params[4], aero_params[5]
    Cl_req = n_cmd*m*GRAVITY_MPS2/(0.5*rho*S*V**2)
    r = Cl_req / Cl_max
    stalled = r > 1.0
    Cl = ca.if_else(stalled, Cl_max, Cl_req)  # cap Cl at Cl_max to model stall

    stall_fraction = ca.fmin(r, 1.0)
    x_stall = clamp_expr((stall_fraction - stall_threshold) / (1.0 - stall_threshold), 0.0, 1.0)
    smooth = x_stall * x_stall * (3 - 2 * x_stall)  # smooth transition for stall drag
    Cd_stall = ca.if_else(r > stall_threshold, smooth * k_stall, 0.0)  # simple stall drag model
    Cd = Cd0 + k * Cl**2 + Cd_stall

    return {
        'Cl_req': Cl_req,
        'Cl': Cl,
        'Cd': Cd,
        'r': r,
        'stalled': stalled,
    }

