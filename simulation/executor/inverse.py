"""Wanted rates → the three commands, exactly, through the actuators' lag.

The laws read the plant's actuators ``a`` at the cycle's start (vocabulary D293: a real autopilot measures the bank and
the load factor). The lag law ``ȧ = (u − a) / τ`` solved in closed form over one cycle gives the dead-beat command that
steers an actuator to a wanted value ``a*`` at the cycle's end (the plant integrates the same law by RK4 at 0.5 s: the
two agree to about 1e-4 of the change)

    u = (a* − a e^(−Δt/τ)) / (1 − e^(−Δt/τ))

inside the actuator's box (a command the box cuts is recorded as its limit binding: the actuator then falls short of
``a*`` at the cycle's end). The point-mass equations (the plant's, `plant`) give the wanted values:

    bank       the lateral law's turn rate r:      φ = atan(V r / g)   (γ̇* = 0; the dynamics' sign: positive turns left)
    load       the vertical law's γ̇*:              n* = (γ̇* V / g + cos γ) / cos φ̄   (φ̄ the bank's mean over the cycle)
    thrust     the speed law's V̇*:                 x* = (m (V̇* + g sin γ) + D(V, n*)) / T_max

Thesis names (design symbols.md): φ is μ, φ̄ is μ̄, x is δ, u is a_cmd, a* is a_req, r, γ̇*, V̇* are the required rates
ψ̇_req (the dynamics' sign), γ̇_req, V̇_req, and n_up is n_up.

The drag is the plant's own (the polar at n*, `torch_dynamics.aerodynamic_coefficients`, ISA density at the geometric height), so the inverse and the
integration share one polar and nothing here is tuned.

THE LIMITS, physical or an existing model value only, each on the quantity it bounds and recorded when it binds:

1. bank — the BANK the aircraft can turn at and still hold its path: ``φ_phys = min(arccos(cos γ / n_up), φ_env)`` with
   ``n_up = min(n_max, n_stall(V_end))`` (``φ_env`` the spec's largest bank, `ExecutorParams.bank_max_deg`, at most the
   command box's 45°, `BANK_MAX_RAD`; ``V_end`` the
   airspeed the cycle ends at, predicted from the thrust now, `load_ceiling`: the load factor is steered to its value at
   the cycle's END, so the stall it must stay under is the end's); the actual bank rolls
   at most ``p`` (the command is ``φ + τ_φ ρ``, ρ the wanted roll rate within ±p), and the bank is no more than
   the bank that can still be rolled out before the heading word's error is used up (`stop_bank_rad`);
2. load factor — ``n* ∈ [n_min, n_max]`` (the command box's band), not above ``n_stall(V_end)``, and, under the spec's largest
   normal acceleration ``a_n`` (`ExecutorParams.normal_accel_max_mps2`), ``|n* cos φ̄ − cos γ| ≤ a_n / g``: the path
   angle changes at most at ``a_n / V``;
3. thrust — the thrust-fraction contract's floor and, under the executor spec's airframe, its ceiling (`thrust_range`:
   the box of `aerodynamic_model.actuators`, or OpenAP's ceiling falling with speed and height); what a limited thrust costs is
   speed rate.

THE CODE IS C++ (`cpp/src/inverse.cpp`; the functions named above are its own). This module keeps the
limits' values, which the C++ constants header is generated from (`gen_cpp_constants`).

Design: vocabulary.md §5.3.
"""

from __future__ import annotations

from aerodynamic_model.actuators import LOAD_FACTOR_BAND, MAX_BANK_RAD

#: The command box of `aerodynamic_model.actuators` (the optimizer's too; architecture review 1.9).
LOAD_FACTOR_MIN, LOAD_FACTOR_MAX = (float(n) for n in LOAD_FACTOR_BAND)
BANK_MAX_RAD = float(MAX_BANK_RAD)
#: The actuators, in the order of a command row.
THRUST, BANK, LOAD = range(3)
