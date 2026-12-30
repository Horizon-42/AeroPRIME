"""`actual_controls` (`campaign/training_attitude.py` reads it) and the plant's integrator check
(`executor.plant.require_stable_time_constants`, which `ExecutorParams.check` calls)."""

from __future__ import annotations

import numpy as np
import pytest

from aerodynamic_model.actuators import BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S, THRUST_TIME_CONSTANT_S
from dynamics.inverse import actual_controls
from executor.executor import cpp
from executor.plant import INTEGRATOR_DT_S, RK4_REAL_AXIS_STABILITY_LIMIT, require_stable_time_constants

MAX_THRUST_N = 240_000.0
AERO = (122.6, 2.7, 0.023, 0.0334, 0.8, 0.2)
FRAME = (37.36, -121.93, 18.0, 0.0)
INITIAL_STATE = (37.55, -121.70, 1800.0, 120.0, -2.4, -0.035, 62_000.0)
HORIZON_S = 240.0
QUERY_DT_S = 2.0
#: The thrust, bank and load-factor time constants (s), the actuators' assumed ones.
TIME_CONSTANTS_S = (THRUST_TIME_CONSTANT_S, BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S)


def _flown(command: list[float], start_actuators: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Fly one held command through the executor's plant and return ``(times, geodetic states)`` on a 2 s grid."""
    state, actuators, rows = list(INITIAL_STATE), list(start_actuators), [list(INITIAL_STATE)]
    for _ in range(int(HORIZON_S / QUERY_DT_S)):
        state, actuators = cpp.detail.plant_step(list(AERO), list(FRAME), MAX_THRUST_N, TIME_CONSTANTS_S,
                                                 TIME_CONSTANTS_S[0], state,
                                                 actuators, command, QUERY_DT_S)
        state, actuators = list(state), list(actuators)
        rows.append(state)
    return np.arange(len(rows)) * QUERY_DT_S, np.array(rows)


def test_the_actual_controls_read_the_lagged_bank_off_the_states():
    """`actual_controls` reads the realised controls off the states (the Training view's attitude reads it).

    A constant command with the actuators starting away from it isolates the lag: the realised bank is then a clean
    exponential approach, checked pointwise."""
    times, states = _flown([0.2, np.deg2rad(20.0), 1.0], [0.2, 0.0, 1.0])
    realised = actual_controls(states, times, aero_params=np.array(AERO), max_thrust_n=MAX_THRUST_N)
    transient = slice(3, 12)
    expected_bank = np.deg2rad(20.0) * (1.0 - np.exp(-times / BANK_TIME_CONSTANT_S))
    np.testing.assert_allclose(realised[transient, 1], expected_bank[transient], atol=np.deg2rad(0.5))


def test_a_time_constant_past_the_rk4_stability_limit_is_refused_not_integrated():
    """Explicit RK4 on y' = -y/tau produces NaN past h/tau = 2.785, not a worse answer: the limit, not tau < h."""
    require_stable_time_constants((1.5, INTEGRATOR_DT_S, 0.8))           # h/tau = 1
    require_stable_time_constants((1.5, INTEGRATOR_DT_S / 2.0, 0.8))     # h/tau = 2: stable
    with pytest.raises(ValueError, match="explicit RK4 is unstable"):
        require_stable_time_constants((1.5, INTEGRATOR_DT_S / RK4_REAL_AXIS_STABILITY_LIMIT * 0.99, 0.8))
