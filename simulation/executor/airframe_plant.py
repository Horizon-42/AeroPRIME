"""One airframe's plant for a caller that flies its own commands (the optimizer's replay): the executor's C++ `Plant`
(`plant.py`, `cpp/src/plant.cpp`) built from an airframe (``aircraft.openap_performance.Airframe``), so that no caller
outside the executor reads the built module `_executor_cpp` or lays out its arguments (architecture review 2.9,
2026-11-20).

The chart is anchored at the origin given, unrotated (the executor's own chart, `labeller.flights.frame_params`, is
the airport reference so). The plant holds no flight state: `Plant.step(state=…, actuators=…, command=…,
duration_s=…)` gives ``(state, actuators)`` after the duration.

A separate module from `plant.py`: `gen_cpp_constants` reads `plant.py` before the C++ module is built.
"""

from __future__ import annotations

from typing import Any, Sequence

from executor import _executor_cpp as cpp


def airframe_plant(airframe: Any, origin_lat_deg: float, origin_lon_deg: float, origin_alt_m: float,
                   time_constants_s: Sequence[float], thrust_up_time_constant_s: float) -> "cpp.Plant":
    """The plant of ``airframe`` in the chart anchored at the origin, with the actuators' time constants (thrust,
    bank, load factor) and the thrust's time constant when it rises. The aero row is `AeroParams.row`."""
    return cpp.Plant(aero=airframe.aero.row(),
                     frame=[origin_lat_deg, origin_lon_deg, origin_alt_m, 0.0], max_thrust_n=airframe.max_thrust_n,
                     time_constants_s=list(time_constants_s), thrust_up_time_constant_s=thrust_up_time_constant_s)
