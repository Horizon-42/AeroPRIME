"""The speed law: the speed word in force as an airspeed rate; and a type's approach-speed window, which the speed masks
read.

- A ground-speed word ``V_g*`` is flown as the airspeed ``V_g* / cos γ`` (no wind); an indicated one (an
  air-referenced vocabulary) as the true airspeed ``· √(ρ0 / ρ(h))``. A go-around flies the speed word in force too
  (v9: every row has a speed word; there is no "unspecified", the pilot's own speed, any more).
- No speed is asked for below the speed floor: the stall speed at the load factor the inverse sets this cycle, times
  the spec's `ExecutorParams.speed_floor_stall_ratio` (1, the stall itself, in a spec without it).

THE RATE. A speed word says the speed one step Δ after it is heard (step targets): the law arrives on it then, the
change left spread over the time left, ``V̇* = (V* − V) / max(t_heard + Δ − t, Δt)`` — at least one cycle, the
shortest time the executor acts in; the same rule as the heading word. Nothing limits it but the thrust box
(`inverse.thrust`) and the largest longitudinal acceleration.

THE CODE IS C++ (`cpp/src/laws.cpp`, `Speed`). This module keeps the type's APPROACH-SPEED WINDOW, which the speed
masks read through ONE public name, `ApproachWindow` (training design §5): the evaluation's speed window at the
threshold (`judge.speed_gate.speed_gate_bounds`, at the aircraft's mass) at a load factor of 1, from the published approach speeds of the type
the flight is flown on (`aircraft.reference_speeds`, every number traced to its document; for a flight on a stand-in's
dynamics, the stand-in's: the evaluation reads that type, and the flight carries its mass). Its lower edge is the lower
flap configuration's speed, its upper edge the upper one's plus 20 kt; both are indicated speeds at the maximum landing
weight, scaled by ``√(m / MALW)`` to the mass ``m``, flown as the true airspeed ``· √(ρ0 / ρ(h))``. The lower edge is
the speed floor (`vocabulary.masks.speed`, rule 101), the upper edge the speed ceiling on the final (rule 106), the
middle the speed the separation mask predicts a recorded arrival at (`window_loop._targets`). The mass of a flown
aircraft is the start's (`autopilot.start.Loop.approach_window`); of an aircraft the executor does not fly (a recorded
one), the maximum landing weight.

Design: vocabulary.md §5.6 (D3, D8, D27).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aerodynamic_model.torch_dynamics import ISA_RHO0_KG_M3
from aircraft.reference_speeds import reference_speed
from executor.executor import cpp
from judge.speed_gate import speed_gate_bounds


def tas_mps(ias_mps: float, height_m: float) -> float:
    """The indicated airspeed ``ias_mps`` as the true airspeed the C++ law flies at height ``height_m``:
    ``· √(ρ0 / ρ(h))``, with the executor's own ISA density. NaN stays NaN."""
    return ias_mps * math.sqrt(ISA_RHO0_KG_M3 / cpp.detail.isa_density(height_m))


@dataclass(frozen=True)
class ApproachWindow:
    """An aircraft's approach-speed window (module docstring), indicated, m/s: ``floor_ias_mps`` its lower edge,
    ``ceiling_ias_mps`` its upper edge; both NaN when it has no type or its type publishes no approach speed."""

    floor_ias_mps: float
    ceiling_ias_mps: float

    @classmethod
    def of(cls, typecode: str | None, mass_kg: float | None = None) -> ApproachWindow:
        """The window of an aircraft of type ``typecode`` (None: no type) at mass ``mass_kg``; None: at its type's
        maximum landing weight (an aircraft the executor does not fly, whose mass is not known)."""
        reference = None if typecode is None else reference_speed(typecode)
        if reference is None:
            return cls(math.nan, math.nan)
        window = speed_gate_bounds(reference, load_factor=1.0,
                                   crossing_mass_kg=reference.malw_kg if mass_kg is None else mass_kg)
        return cls(window.lower_ms, window.upper_ms)

    @property
    def middle_ias_mps(self) -> float:
        """The middle of the window."""
        return (self.floor_ias_mps + self.ceiling_ias_mps) / 2.0

    def floor_tas_mps(self, height_m: float) -> float:
        """The lower edge as the true airspeed at height ``height_m`` (`tas_mps`); NaN stays NaN."""
        return tas_mps(self.floor_ias_mps, height_m)

    def ceiling_tas_mps(self, height_m: float) -> float:
        """The upper edge as the true airspeed at height ``height_m`` (`tas_mps`); NaN stays NaN."""
        return tas_mps(self.ceiling_ias_mps, height_m)

    def edges_mps(self, height_m: float, air: bool) -> tuple[float, float]:
        """The lower and the upper edge in a speed word's own speed: as published under an air-referenced vocabulary
        (``air``: an indicated airspeed), else as the true airspeed at height ``height_m`` (a ground speed word is
        flown as the true airspeed). The one reading of the speed masks and the closed-loop labelling."""
        if air:
            return self.floor_ias_mps, self.ceiling_ias_mps
        return self.floor_tas_mps(height_m), self.ceiling_tas_mps(height_m)

    def middle_tas_mps(self, height_m: float) -> float:
        """The middle as the true airspeed at height ``height_m`` (`tas_mps`); NaN stays NaN."""
        return tas_mps(self.middle_ias_mps, height_m)
