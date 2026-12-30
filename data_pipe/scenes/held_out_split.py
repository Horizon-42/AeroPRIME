"""A held-out airport's operating days dealt into equal parts (outline D158).

A held-out airport (KAUS) is test data only; no model trains or chooses on it (the user, 2026-10-03: three equal parts,
the seed fixed). Its operating days (`day_split.harvest_operating_days` of its tracks roster — every assigned landing's
day) are grouped by half year (`half_year`: April–September, October–March; KAUS's summer and winter downloads land in
different groups, and its north-flow landings are nearly all in winter), each group's days sorted by sha256(seed:day),
the groups concatenated in `HALF_YEARS` order and dealt round-robin to the parts — so each part holds a third of each
half year, and the parts' sizes differ by at most one day. The deal is made once and committed
(`PINNED_HELD_OUT_SPLITS`); a harvest whose days differ from it is refused, never re-dealt. Since the user's order of
2026-11-09 ("kaus的数据可以都作为测试集"), a held-out airport's test artefact holds every part and records the deal
(`labeller.artefact.HELD_OUT`), so a reader can name the part of each day it reads.

Moved from `ts_transformer/data/` (branch `dev-kaus-parts`, 9e254341, never merged) unchanged but for this text: the
day deal is the scene's clock, beside `day_split`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

HELD_OUT_SPLIT_SCHEMA = "ts-held-out-split-v1"
HELD_OUT_SEED = 1337
HELD_OUT_PARTS = 3
#: The half years a held-out airport's days are grouped by, in dealing order.
HALF_YEARS = ("apr-sep", "oct-mar")
HELD_OUT_METHOD = ("operating days grouped by half year (apr-sep, oct-mar), each group sorted by sha256(seed:day), the "
                   "groups concatenated in that order and dealt round-robin to the parts")
#: The committed deal of each held-out airport.
PINNED_HELD_OUT_SPLITS = {"KAUS": Path(__file__).with_name("held_out_split_kaus_20261003.json")}


def half_year(day: str) -> str:
    """An operating day's half year (`HALF_YEARS`)."""
    return HALF_YEARS[0] if 4 <= int(day[5:7]) <= 9 else HALF_YEARS[1]


def part_name(k: int) -> str:
    return f"part_{k}"


@dataclass(frozen=True)
class HeldOutSplit:
    airport: str
    seed: int
    #: part name → its days, sorted; parts `part_1` … `part_N`, no day in two (read-only once made)
    parts: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parts", MappingProxyType({name: tuple(days) for name, days in self.parts.items()}))
        if tuple(self.parts) != tuple(part_name(k) for k in range(1, len(self.parts) + 1)):
            raise ValueError(f"a held-out split's parts are part_1 … part_N, not {tuple(self.parts)}")
        listed = [day for days in self.parts.values() for day in days]
        if len(set(listed)) != len(listed):
            raise ValueError("a day is listed in two parts")
        object.__setattr__(self, "_part_of", {day: name for name, days in self.parts.items() for day in days})

    @property
    def listed(self) -> frozenset[str]:
        return frozenset(self._part_of)

    def part_of(self, day: str) -> str:
        """The part of a listed day; a day the deal never saw is refused, never guessed."""
        if day not in self._part_of:
            raise KeyError(f"operating day {day} is not in {self.airport}'s held-out split ({len(self._part_of)} days)")
        return self._part_of[day]

    def to_dict(self) -> dict[str, Any]:
        return {"schema": HELD_OUT_SPLIT_SCHEMA, "method": HELD_OUT_METHOD, "airport": self.airport, "seed": self.seed,
                "counts": {name: len(days) for name, days in self.parts.items()},
                "half_years": {name: {h: sum(half_year(d) == h for d in days) for h in HALF_YEARS}
                               for name, days in self.parts.items()},
                "parts": {name: list(days) for name, days in self.parts.items()}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeldOutSplit":
        if data["schema"] != HELD_OUT_SPLIT_SCHEMA:
            raise ValueError(f"not a {HELD_OUT_SPLIT_SCHEMA} record: {data['schema']}")
        if data["method"] != HELD_OUT_METHOD:
            raise ValueError("the recorded held-out split was dealt by another method than this code's")
        split = cls(data["airport"], int(data["seed"]), {name: tuple(days) for name, days in data["parts"].items()})
        again = deal_held_out(split.airport, split.listed, split.seed, len(split.parts))
        if split != again or data != again.to_dict():
            raise ValueError("the recorded held-out split is not what its day list and seed deal")
        return split


def deal_held_out(airport: str, days: Iterable[str], seed: int, parts: int) -> HeldOutSplit:
    """Deal the operating days (module docstring)."""
    listed = sorted(set(days))
    if len(listed) < parts:
        raise ValueError(f"{len(listed)} operating days cannot fill {parts} parts")
    order = [day for group in HALF_YEARS
             for day in sorted((d for d in listed if half_year(d) == group),
                               key=lambda d: hashlib.sha256(f"{seed}:{d}".encode()).digest())]
    return HeldOutSplit(airport, seed, {part_name(k + 1): tuple(sorted(order[k::parts])) for k in range(parts)})


def pinned_held_out_split(airport: str) -> HeldOutSplit:
    """The committed deal of ``airport`` (`PINNED_HELD_OUT_SPLITS`)."""
    return HeldOutSplit.from_dict(json.loads(PINNED_HELD_OUT_SPLITS[airport].read_text(encoding="utf-8")))
