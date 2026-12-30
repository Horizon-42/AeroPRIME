"""The speed law: the speed value in force (the speed word) as an airspeed rate.

- A ground-speed word ``V_g*`` is flown as the airspeed ``V_g* / cos γ`` (no wind).
- "Unspecified" is the pilot's own speed: the MIDDLE of the evaluation's speed window at the threshold
  (`judge.speed_gate.speed_gate_bounds`), from the published approach speeds of the type the
  flight is flown on (`aircraft.reference_speeds`, every number traced to its document; for a flight on a stand-in's
  dynamics, the stand-in's: the evaluation reads that type, and the flight carries its mass). The window's lower edge
  is the lower flap configuration's speed, its upper edge the upper one's plus 20 kt; both are indicated speeds at the
  maximum landing weight, scaled by ``√(m / MALW)`` to the mass now, and the lower edge is raised by ``√n`` at a load
  factor above 1 (the stall speed grows with ``√n``, and the published speed is a 1 g speed: physics). The
  middle is flown as the true airspeed ``· √(ρ0 / ρ(h))``. A flight whose type publishes no approach speed cannot fly
  an "unspecified" stretch.
- While G is true, "unspecified" is the pilot's own speed in a missed approach: the airspeed the aircraft had when it
  heard the go-around, held (not checked against the regulation text). A speed word replaces it at any row.
- No speed is asked for below the stall speed at the load factor the inverse sets this cycle (the stall itself, no
  margin).

THE RATE. A speed word ("unspecified" too) says the speed a lead ``L_v`` later: the law arrives on it
then, the change left spread over the time left, ``V̇* = (V* − V) / max(t_heard + L_v − t, Δt)`` — at least one cycle,
the shortest time the executor acts in; the same rule as the heading and angle words. Nothing limits it but the thrust
box (`inverse.thrust`): no acceleration value, no distance to the threshold.

THE CODE IS C++ (`cpp/src/laws.cpp`, `Speed`, `unspecified_ias_mps`). This module keeps the type's
published approach speeds, which the executor is given per flight, and gives the speed mask the C++ law's target of
"unspecified" (training design §5, D307) through ONE public name, `UnspecifiedSpeed`: an aircraft's "unspecified" at
its mass — the maximum landing weight for an aircraft the executor does not fly (a recorded one) — as an indicated
airspeed, flown as a true airspeed at a height. The mass a flown aircraft has is the start's
(`autopilot.start.Loop.unspecified_speed`).

Design: vocabulary.md §5.6 (D3, D8, D27).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aerodynamic_model.torch_dynamics import ISA_RHO0_KG_M3
from aircraft.reference_speeds import reference_speed
from executor.executor import cpp
from geokit import KT_MS


def approach_speeds(typecode: str) -> tuple[float, float, float]:
    """The type's published approach speeds (module docstring): the lower and the upper flap configuration's,
    indicated, m/s at its maximum landing weight, and that weight, kg. NaN when the type publishes none."""
    reference = reference_speed(typecode)
    if reference is None:
        return (math.nan, math.nan, math.nan)
    return reference.approach_speed_min_kt * KT_MS, reference.approach_speed_max_kt * KT_MS, reference.malw_kg


def unspecified_ias_mps(typecode: str, mass_kg: float) -> float:
    """The indicated airspeed of "unspecified" for an aircraft of type ``typecode`` at mass ``mass_kg``: the C++ law's
    `unspecified_ias_mps` at a load factor of 1 (a straight final). NaN when the type publishes no approach speed. The
    speed mask reads it (training design §5, D307)."""
    low, high, malw = approach_speeds(typecode)
    if math.isnan(low):
        return math.nan
    return cpp.detail.unspecified_ias_mps(low, high, malw, mass_kg, 1.0)


def approach_floor_ias_mps(typecode: str, mass_kg: float) -> float:
    """The lower edge of the approach-speed window of an aircraft of type ``typecode`` at mass ``mass_kg``, indicated,
    m/s, at a load factor of 1: the lower flap configuration's published speed at the maximum landing weight scaled by
    ``√(m / MALW)``. MUST match the lower edge of the C++ law's `unspecified_ias_mps` at a load factor of 1
    (`cpp/src/laws.cpp`; the C++ module exposes only the middle). NaN when the type publishes no approach speed. The
    speed floor reads it (`vocabulary.masks.speed`, D320)."""
    low, _, malw = approach_speeds(typecode)
    return low * math.sqrt(mass_kg / malw)


def unspecified_tas_mps(ias_mps: float, height_m: float) -> float:
    """``ias_mps`` (an `unspecified_ias_mps`) as the true airspeed that the C++ law flies at height ``height_m``:
    ``· √(ρ0 / ρ(h))``, with the executor's own ISA density. NaN stays NaN."""
    return ias_mps * math.sqrt(ISA_RHO0_KG_M3 / cpp.detail.isa_density(height_m))


@dataclass(frozen=True)
class UnspecifiedSpeed:
    """An aircraft's speed under "unspecified" as the executor flies it (module docstring): ``ias_mps`` its indicated
    airspeed (`unspecified_ias_mps`), and ``floor_ias_mps`` the lower edge of the window it is the middle of
    (`approach_floor_ias_mps`; the speed floor, D320); both NaN when it has no type or its type publishes no approach
    speed."""

    ias_mps: float
    floor_ias_mps: float

    @classmethod
    def of(cls, typecode: str | None, mass_kg: float | None = None) -> UnspecifiedSpeed:
        """The "unspecified" of an aircraft of type ``typecode`` (None: no type) at mass ``mass_kg``; None: at its
        type's maximum landing weight (an aircraft the executor does not fly, whose mass is not known)."""
        if typecode is None:
            return cls(math.nan, math.nan)
        mass = approach_speeds(typecode)[2] if mass_kg is None else mass_kg
        return cls(unspecified_ias_mps(typecode, mass), approach_floor_ias_mps(typecode, mass))

    def tas_mps(self, height_m: float) -> float:
        """The true airspeed it is flown at at height ``height_m`` (`unspecified_tas_mps`); NaN stays NaN."""
        return unspecified_tas_mps(self.ias_mps, height_m)

    def floor_tas_mps(self, height_m: float) -> float:
        """The lower edge of its window as the true airspeed at height ``height_m`` (as `tas_mps`); NaN stays NaN."""
        return unspecified_tas_mps(self.floor_ias_mps, height_m)
