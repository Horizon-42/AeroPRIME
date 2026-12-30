"""The flyable envelope (`Envelope`): the limits the executor's exact inverse checks a required control against
(`simulation/executor/inverse.py`). The post-hoc flyability report that also lived here (the closed-form inversion of a
predicted track) was deleted on 2026-11-15 with no live caller; it is in git history.
"""

from __future__ import annotations

from dataclasses import dataclass

from aerodynamic_model.actuators import LOAD_FACTOR_BAND, MAX_BANK_RAD
from aircraft.aero_params import AeroParams
from aircraft.aircraft_sets import Aircraft


@dataclass(frozen=True)
class Envelope:
    """The limits a required control is tested against.

    Values come from what the optimizer already enforces, so a trajectory called flyable
    here is one the optimizer would have been allowed to produce:

    - ``max_thrust_n`` — ``aircraft.engine.max_thrust_total_n``.
    - ``max_bank_rad`` — pi/4, the optimizer's general bound (``aerodynamic_model.actuators.MAX_BANK_RAD``).
      Its *terminal* bound is much tighter (5 deg) but applies only at the threshold, so it is not a
      whole-trajectory limit.
    - ``min_load_factor`` / ``max_load_factor`` — 0.5 / 2.0, the optimizer's bounds
      (``aerodynamic_model.actuators.LOAD_FACTOR_BAND``): this project's working numbers, not
      certified aircraft limits.
    - ``Cl_max`` — from ``aero_params_for_aircraft``. This is the one genuinely
      physical limit here: ``Cl_required > Cl_max`` IS stall.
    """

    max_thrust_n: float
    cl_max: float
    max_bank_rad: float = MAX_BANK_RAD
    min_load_factor: float = LOAD_FACTOR_BAND[0]
    max_load_factor: float = LOAD_FACTOR_BAND[1]

    @classmethod
    def for_aircraft(cls, aircraft: Aircraft, aero: AeroParams) -> Envelope:
        return cls(max_thrust_n=aircraft.engine.max_thrust_total_n, cl_max=aero.Cl_max)
