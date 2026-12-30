"""Collocation schemes: the lag plant × a FITTING, on the metric-position decision state.

The DYNAMICS is the one plant of the optimizer: the point mass with three first-order actuators that the two-tier executor
flies (``aerodynamic_model.casadi_lag_dynamics``; the user's decision of 2026-11-03). The FITTING (trapezoidal /
Hermite-Simpson / rk4) is the transcription, one scheme each in :data:`_DEFECT_SCHEMES`. Pure math — no optimizer state.

The decision state of a node is ``z = (n, e, h, V, ψ, γ, a_x, φ, n_z)``: the position as METRES north and east of the
target (the metric-position normalization below), the speed and angles, and the three actuators (thrust fraction, bank,
load factor). The mass is frozen at the initial mass and appended for the RHS. The plain-geodetic, local-ENU and
re-anchored-ENU schemes of the point-mass optimizer are archived.
"""

import casadi as ca

from geokit import WGS84_A as _EARTH_RADIUS_M
from aerodynamic_model.casadi_lag_dynamics import BANK, lag_rhs
from aerodynamic_model.casadi_simulator import rk4_step_expr

# 9 optimisation states (n, e, h, V, psi, gamma, thrust fraction, bank, load factor). Mass is NOT a decision state: it
# is frozen at the initial mass for the whole solve (the RHS's m-dot is 0 anyway) — a deliberate, announced
# approximation (approach-length fuel burn is < 1% of MTOW). The first two are metric (n, e) offsets from the target —
# the frame ``approach_constraints`` reads them in (``segment_violations_from_components``).
STATE_DIM = 9
CONTROL_DIM = 3
# Indices into the decision vector (the first six are the point mass; the actuators are the plant's own columns).
_LAT, _LON, _ALT, _V, _PSI, _GAMMA = range(6)
_BANK = BANK
# Loose metric box for the position state (metres from the anchor). Generous for any TMA (~18° of latitude) but
# deliberately NOT wider: a much larger one would let IPOPT line-search across a pole, where cos(lat) → 0 blows up the
# geodetic RHS's lon_dot.
_NORMALIZED_POS_BOUND_M = 2.0e6


def hermite_simpson_defect_expr(rhs_func, x_k, x_kp1, u_k, aero_params, h):
    """Compressed Hermite-Simpson defect for ONE segment.

    With piecewise-constant control ``u_k`` over [t_k, t_{k+1}] of length
    ``h``, the segment is feasible iff this expression equals zero in
    every state component.  Only ``rhs_func`` (the continuous RHS) appears
    here — no integrator is invoked at solve time.
    """
    f_k = rhs_func(x_k, u_k, aero_params)
    f_kp1 = rhs_func(x_kp1, u_k, aero_params)

    # Hermite interpolant midpoint: a cubic polynomial whose value and
    # derivative match (x_k, f_k) and (x_{k+1}, f_{k+1}) at the segment
    # endpoints, evaluated at the centre.
    x_mid = 0.5 * (x_k + x_kp1) + (h / 8.0) * (f_k - f_kp1)
    f_mid = rhs_func(x_mid, u_k, aero_params)

    # Simpson quadrature of the interpolant, rearranged so the defect is zero
    # when the dynamics are satisfied (4th-order scheme; O(h^5) local defect).
    return x_kp1 - x_k - (h / 6.0) * (f_k + 4.0 * f_mid + f_kp1)


def trapezoidal_defect_expr(rhs_func, x_k, x_kp1, u_k, aero_params, h):
    """Trapezoidal collocation defect (state piecewise-LINEAR, 2nd order).

    The crudest of the three: the state between knots is a straight line, and
    the integral of ``f`` is approximated by the trapezoid rule using only the
    two endpoint derivatives — no interior evaluation.  Cheapest per defect,
    but needs a finer mesh for the same accuracy.
    """
    f_k = rhs_func(x_k, u_k, aero_params)
    f_kp1 = rhs_func(x_kp1, u_k, aero_params)
    return x_kp1 - x_k - (h / 2.0) * (f_k + f_kp1)


def rk4_defect_expr(rhs_func, x_k, x_kp1, u_k, aero_params, h):
    """RK4 'shooting' defect (4th order): the next knot must equal the RK4
    integral of the segment.

    This is the *integrator-as-defect* form rather than a polynomial fit:
    its discrete operator F **is** the same RK4 *scheme* the playback runs,
    so a converged solution has no scheme mismatch with playback.  A small
    step-size gap remains, though: the defect takes ONE RK4 step per
    sub-interval, while playback integrates the same scheme with a much
    finer step — so it is playback-*consistent*, not byte-for-byte exact.
    The price is a denser constraint Jacobian (the RK4 chain rule) and a
    slower solve.
    """
    return x_kp1 - rk4_step_expr(rhs_func, x_k, u_k, aero_params, h)




# --------------------------------------------------------------------------
# Metric position normalization
# --------------------------------------------------------------------------
#
# In radians, lat/lon would sit in the decision vector next to metre-scale altitude and m/s-scale speed; the position
# derivative ``lat_dot = V cos(gamma) cos(psi) / (R_M + h)`` makes the position defect rows ~7 orders of magnitude
# smaller than the altitude rows, the constraint Jacobian is badly conditioned and IPOPT can fail to converge. So the
# position is METRES from the target anchor:
#
#     x = b + c (.*) z        (elementwise)
#     n = (lat - lat_t) R                     <- north metres   (c_lat = 1/R)
#     e = (lon - lon_t) R cos(lat_t)          <- east  metres   (c_lon = 1/(R cos lat_t))
#
# with every other state unchanged (c = 1, b = 0). The dynamics is the SAME plant RHS — the defect evaluates it on the
# reconstructed physical state and scales the derivative back — so the change of variables changes no model.


def normalization_cb(target_state):
    """Per-state scale ``c`` and offset ``b`` of the metric position normalization, anchored at ``target_state`` (a
    vector whose first two entries are lat, lon in radians), such that the physical state is ``x = b + c (.*) z``.
    ``approach_constraints.TargetFrame`` MIRRORS its position entries (casadi-free; pinned bit for bit by
    ``collocation/tests/test_optimizer.py``): change them together."""
    lat_t = target_state[_LAT]
    lon_t = target_state[_LON]
    c = ca.vertcat(1.0 / _EARTH_RADIUS_M, 1.0 / (_EARTH_RADIUS_M * ca.cos(lat_t)), *([1.0] * (STATE_DIM - 2)))
    b = ca.vertcat(lat_t, lon_t, *([0.0] * (STATE_DIM - 2)))
    return c, b


def make_defect(scheme, target_state):
    """The per-interval defect ``defect(z_k, z_kp1, u, p, h)`` of ``scheme``, anchored at ``target_state``: ``z`` is a
    decision state with the mass appended, ``u`` the command, ``p`` the airframe parameters
    (``casadi_lag_dynamics.parameters``). The RHS is ``lag_rhs()``, built once and cached; the builder calls
    :func:`make_dynamics` before it makes the NLP's symbols (IPOPT is sensitive to the order symbols are created in)."""
    fitting_fn = _DEFECT_SCHEMES[scheme]
    rhs = lag_rhs()
    c, b = normalization_cb(target_state)

    def normalized_rhs(z, u, p):
        xdot = rhs(ca.vertcat(b + c * z[:STATE_DIM], z[STATE_DIM]), u, p)
        return ca.vertcat(xdot[:STATE_DIM] / c, xdot[STATE_DIM])

    return lambda z_k, z_kp1, u, p, h: fitting_fn(normalized_rhs, z_k, z_kp1, u, p, h)


def make_dynamics():
    """Build the plant RHS (cached): the first casadi construction of a solve (``make_defect``)."""
    return lag_rhs()


_DEFECT_SCHEMES = {
    "trapezoidalNormalizedFullTransport": trapezoidal_defect_expr,
    "hermiteSimpsonNormalizedFullTransport": hermite_simpson_defect_expr,
    "rk4NormalizedFullTransport": rk4_defect_expr,
}
_DEFAULT_SCHEME = "hermiteSimpsonNormalizedFullTransport"
