"""The settings of the plant the executor flies, one control cycle at a time.

The plant is the point-mass model on the scaled transport chart with three first-order actuators (thrust as a fraction
of the static installed maximum, bank, load factor; ``ȧ = (u − a) / τ``, `aerodynamic_model.actuators`). The time
constants are the executor's parameters (`ExecutorParams.time_constants_s`), not identified from data.

The plant holds no state: each cycle is rolled from the cycle's start state and the ACTUAL actuator state the executor
hands it (what the actuators had reached), and returns both at the cycle's end (the lag by RK4 at `INTEGRATOR_DT_S`,
not the closed form the inverse steers by: the two agree to about 1e-4 of the change); the laws of the next cycle read
the actuators it returns (vocabulary D293). The end state comes back as a geodetic row and goes in as one; the two chart
conversions between them are exact inverses.

THE CODE IS C++ (`cpp/src/plant.cpp`, `Plant`). The optimizer's casadi lag plant (`aerodynamic_model.casadi_lag_dynamics`)
flies the same track on the same commands (`optimization/tests/test_replay_plant.py`), and every executor spec's
reference tracks bind what it flies (contract C33). This module keeps the constants the C++ header is generated from
(`gen_cpp_constants`) and the integrator's stability check.

Design: vocabulary.md §5.3.
"""

from __future__ import annotations

#: The integrator's step, s: RK4 steps of at most this length inside a cycle.
INTEGRATOR_DT_S = 0.5

#: Explicit RK4's stability limit on the negative real axis: on ``y' = -y/τ`` a step ``h`` is stable when
#: ``h/τ <= 2.785``. Past it the rollout gives NaN, so a shorter time constant is refused.
RK4_REAL_AXIS_STABILITY_LIMIT = 2.785

#: The scaled chart's reference units (east m, north m, up m, east, north, up velocity m/s, mass kg): fixed physical
#: units, independent of any data statistics, so the terminal area's extent, the approach height, the speeds and the
#: mass all hold order-one values in the state the plant integrates. A fixed-step RK4 is invariant to this linear
#: rescaling up to rounding.
SCALED_TRANSPORT_CHART_REFERENCE_UNITS = (10_000.0, 10_000.0, 1_000.0, 100.0, 100.0, 10.0, 100_000.0)


def require_stable_time_constants(time_constants_s: tuple[float, float, float]) -> None:
    """Refuse a time constant the integrator cannot hold: RK4 is unstable past ``h/τ = 2.785``."""
    for value in time_constants_s:
        if INTEGRATOR_DT_S > RK4_REAL_AXIS_STABILITY_LIMIT * value:
            raise ValueError(f"a time constant of {value:g} s puts the {INTEGRATOR_DT_S:g} s integrator step at "
                             f"h/tau = {INTEGRATOR_DT_S / value:.2f} > {RK4_REAL_AXIS_STABILITY_LIMIT}; explicit RK4 "
                             f"is unstable there")
