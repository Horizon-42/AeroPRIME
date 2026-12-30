"""Each flight's own executor parameters: the spec's limits, or a draw below them under one seed.

The user, 2026-11-19: "随机数应该是可以外部给定的 但是不要每一项一个随机数 最好做到一个随机种子 管整个执行器 并且执行器允许无
随机 那种情况下就按最大限度飞". So:

- ONE SEED, given by the caller, governs the whole executor. ``None`` is no draw: every flight flies the spec's values,
  its limits (the executor before 2026-11-20).
- A flight's draw is a function of the seed and the flight's KEY only (`flight_key`, a string the caller gives): the
  same flight under the same seed flies the same values in any batch, any order, any of the three ways to fly, and as a
  copy (`Executor.take`, `together`). Another seed gives another draw.
- Each varied value has its own FACTOR, uniform in ``[ExecutorParams.variation_floor, 1]`` (the user's choice, 0.7):
  the rates and accelerations in `SCALED` are multiplied by it, the time constants in `SLOWED` divided by it. A factor
  is at most 1, so a drawn flight is never quicker than the spec: the spec's values are the limits.
- The values the factor does not touch stay the spec's. A limit the spec does not set (0: none) stays none.
- A spec's floor of 1 (``LATER_SETTINGS``: a spec written before the floor) draws every factor as 1: a seed changes
  nothing.

The masks are to predict a flight by its own drawn values (the user, 2026-11-19): `ExecutorParams.motion` of the
flight's parameters (`Executor.flight_params`); the window loops of stages C and D read them (a campaign's
`VariationSetting`).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Mapping, Sequence

import numpy as np

from executor.params import ExecutorParams

#: The values multiplied by a flight's factor, in the order the factors are drawn: the roll rate, the largest turn rate
#: and the largest airspeed rate. The largest normal acceleration is not varied: it is BADA's passenger-comfort limit,
#: one value for every type, no aircraft's performance (the user, 2026-12-05, after varying it the same day).
SCALED = ("bank_rate_deg_s", "turn_rate_max_deg_s", "longitudinal_accel_max_mps2")
#: The time constants divided by a flight's factor, in the order the factors are drawn after `SCALED`: the thrust's
#: (both ways: `thrust_up_time_constant_s` takes the thrust's factor), the bank's and the load factor's.
SLOWED = ("thrust_time_constant_s", "bank_time_constant_s", "load_time_constant_s")


def factors(floor: float, seed: int, key: str) -> np.ndarray:
    """``[len(SCALED) + len(SLOWED)]`` one flight's factors, uniform in ``[floor, 1]``, from the seed and its key."""
    if not (isinstance(seed, (int, np.integer)) and seed >= 0):
        raise ValueError(f"the variation seed {seed!r} is not a whole number >= 0")
    digest = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng([int(seed), digest]).uniform(floor, 1.0, size=len(SCALED) + len(SLOWED))


def drawn(params: ExecutorParams, factor: np.ndarray) -> ExecutorParams:
    """The parameters of one flight flown at ``factor`` (`factors`)."""
    scaled = {name: getattr(params, name) * float(f) for name, f in zip(SCALED, factor)}
    slowed = {name: getattr(params, name) / float(f) for name, f in zip(SLOWED, factor[len(SCALED):])}
    return replace(params, **scaled, **slowed,
                   thrust_up_time_constant_s=params.thrust_up_time_constant_s / float(factor[len(SCALED)]))


def at_floor(params: ExecutorParams) -> ExecutorParams:
    """The parameters of the weakest draw: every factor at the spec's `ExecutorParams.variation_floor` (the closed loop
    of the labels flies them; the user, 2026-12-05: every drawn flight can then fly the labels)."""
    return drawn(params, np.full(len(SCALED) + len(SLOWED), params.variation_floor))


def flight_params(params: ExecutorParams, seed: int, keys: Sequence[str]) -> list[ExecutorParams]:
    """Each flight's draw, one per key (module docstring)."""
    return [drawn(params, factors(params.variation_floor, seed, key)) for key in keys]


@dataclass(frozen=True)
class Variation:
    """A batch's draw: the one seed and each flight's key, in the batch's order (module docstring)."""

    seed: int
    keys: tuple[str, ...]

    def flight_params(self, params: ExecutorParams) -> list[ExecutorParams]:
        return flight_params(params, self.seed, self.keys)


@dataclass(frozen=True)
class VariationSetting:
    """A campaign's executor variation (the user, 2026-11-21: "开随机" in training): the one ``seed`` and the ``floor``
    that replaces the executor spec's `ExecutorParams.variation_floor`. Each flight of every loop of the campaign is
    drawn under it by its own `flight_key` (its dataset id): the same flight flies the same values in every run of a
    group, every round and every readout of the campaign. A campaign's settings hold it as a mapping (`record`); None,
    the default, is no draw (every campaign before the setting)."""

    seed: int
    floor: float

    def __post_init__(self) -> None:
        if not (isinstance(self.seed, (int, np.integer)) and self.seed >= 0):
            raise ValueError(f"the variation seed {self.seed!r} is not a whole number >= 0")
        if not 0.0 < self.floor <= 1.0:
            raise ValueError(f"the variation floor {self.floor} is not in (0, 1]")

    @staticmethod
    def of(value: VariationSetting | Mapping[str, Any] | None) -> VariationSetting | None:
        """The setting a record holds (`record`; None: no draw): every field, no other key."""
        if value is None or isinstance(value, VariationSetting):
            return value
        names = {f.name for f in fields(VariationSetting)}
        if set(value) != names:
            raise ValueError(f"executor variation: the keys {sorted(names)}, not {sorted(value)}")
        return VariationSetting(**value)

    def record(self) -> dict[str, Any]:
        """The setting as a record writes it."""
        return asdict(self)

    def params(self, params: ExecutorParams) -> ExecutorParams:
        """The spec's ``params`` with this floor."""
        return replace(params, variation_floor=self.floor)

    def of_keys(self, keys: Sequence[str]) -> Variation:
        """The draw of the flights ``keys``, in that order."""
        return Variation(self.seed, tuple(keys))

    def flight(self, params: ExecutorParams, key: str) -> ExecutorParams:
        """The values the flight ``key`` flies at under this setting, of the spec's ``params`` (what a loop of the
        campaign gives that flight, `of_keys`)."""
        return self.of_keys([key]).flight_params(self.params(params))[0]


def flown_params(params: ExecutorParams, variation: VariationSetting | None, key: str) -> ExecutorParams:
    """The values the flight ``key`` flies at: the spec's ``params`` without a variation, else its draw."""
    return params if variation is None else variation.flight(params, key)
