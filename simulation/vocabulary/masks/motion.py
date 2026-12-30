"""How the masks predict a commanded aircraft's own motion: its largest turn rate and its speed change rate.

The speed mask (`masks.speed`) and the separation mask (`masks.separation`) predict where a commanded aircraft will be
under a word. They read the motion only from a `Motion`, which the caller gives: the values of the executor that flies
the aircraft (`executor.params.ExecutorParams.motion`). The masks are bound to no executor spec: an executor with other
limits gives other values, and the masks predict its aircraft by them (the user, 2026-11-19).

- ``turn_rate_deg_s``: the largest turn rate;
- ``bank_max_deg``: the largest bank, or 0 (none). Above 0 the turn rate is also at most that of a coordinated turn at
  this bank, ``g tan φ_max / V``, at the aircraft's present ground speed V (stated approximation: the ground speed for
  the airspeed, the present speed for the whole prediction; the executor's go-around bank cap and the wing's load
  ceiling are not predicted);
- ``accel_mps2``: the rate at which the ground speed moves toward its target.

`Motion.measured` gives the vocabulary spec's values measured from the data (p99.9 of the recorded turn rate on turning
rows and of the acceleration on transition rows, with no bank limit): what the masks read before 2026-11-19, and what an
executor that states no turn rate or acceleration limit gives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aerodynamic_model.common import GRAVITY_MPS2
from vocabulary.spec import VocabularySpec


@dataclass(frozen=True)
class Motion:
    turn_rate_deg_s: float
    bank_max_deg: float
    accel_mps2: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.turn_rate_deg_s) and self.turn_rate_deg_s > 0.0):
            raise ValueError(f"the turn rate {self.turn_rate_deg_s} °/s is not finite and positive")
        if not 0.0 <= self.bank_max_deg < 90.0:
            raise ValueError(f"the largest bank {self.bank_max_deg}° is not in [0, 90°)")
        if not (math.isfinite(self.accel_mps2) and self.accel_mps2 > 0.0):
            raise ValueError(f"the speed change rate {self.accel_mps2} m/s² is not finite and positive")

    @classmethod
    def measured(cls, spec: VocabularySpec) -> "Motion":
        """The vocabulary spec's measured values, no bank limit (module docstring)."""
        return cls(spec.turn_rate_max_deg_s, 0.0, spec.speed_accel_max_mps2)

    @property
    def bank_turn_deg_m_s2(self) -> float:
        """``g tan φ_max`` in deg·m/s² (the turn rate at the largest bank times the speed), 0 with no bank limit: what
        the C++ scene reads (`separation.cpp`, `Own.turn_rate_deg_s`)."""
        return 0.0 if self.bank_max_deg == 0.0 else math.degrees(GRAVITY_MPS2 * math.tan(math.radians(self.bank_max_deg)))

    def turn_rate_at_deg_s(self, ground_speed_mps: float) -> float:
        """The largest turn rate at a ground speed (module docstring). A mirror of `separation.cpp` (the row's
        `turn_rate`), which decides the mask; this one serves the tests."""
        if self.bank_max_deg == 0.0:
            return self.turn_rate_deg_s
        return min(self.turn_rate_deg_s, self.bank_turn_deg_m_s2 / ground_speed_mps)
