"""The forced go-around (`contracts.Rule.FORCED_GO_AROUND`; the user, 2026-11-21: "新增一种用于增强复飞概率的mask 在进入
最后进近时 强制飞机go around"): more go-arounds in training, so that the model learns to fly the approach after one.

- **Who.** In a training round of stage C or D each commanded aircraft of a window is drawn with the share p
  (`ForcedGoAround.share`) by the campaign's seed, the round and its flight key (`ForcedGoAround.drawn`): every run of
  the round's group alike (a group compares its runs under one condition; forced and unforced runs in one group would
  reward the unforced runs for not being forced), another draw each round (the user: "每轮重新抽"). Readouts, the val
  and test reads and the Training exports never force (the user: "只在训练里"): they are not given the drawn aircraft.
- **Where.** On its first approach only (until its first go-around, forced or its own: `ProcedureMasks.track` clears
  the draw under G), at a row where it is inside the region of its runway in force (past the FAF, inside the LPV cone:
  the user, "过 FAF 时") and before the DA point (`ProcedureMasks.forced_due`): the runway column permits only
  "go-around" where the other masks permit it (`prior.speaker`); where they do not, nothing is forced and the next row
  asks again. Past the DA point nothing is forced (rule 10's point: the go-around is decided there at the latest).
- **Mixed** (rule 105, the user 2026-11-25: "8次里一半强制"): a drawn aircraft is forced in the last `ForcedGoAround.runs`
  of its group's runs only, so that a group compares going around with going on from the same window: its forced word is
  recorded with the masks before the forcing (`prior.speaker.Speaker.forced_weight`: the loss reads the model's own
  probability of "go-around" there, as if it had said it) and weighs `ForcedGoAround.weight` in the loss
  (`post.loss`). Under rule 103 (``runs`` and ``weight`` None) every run is forced and the word is recorded as drawn.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ForcedGoAround:
    """A campaign's forced go-around (module docstring): the ``seed`` of the draw and the ``share`` p of the commanded
    aircraft drawn each round; under rule 105 (mixed) the ``runs`` of a group forced (its last draws) and the forced
    word's ``weight`` in the loss, both None under rule 103 (and in a record written before them: the standing
    permission of a new setting). A campaign's settings hold it as a mapping (`record`); None, the default, is no draw
    (every campaign before the setting, and every contract without a forced go-around)."""

    seed: int
    share: float
    runs: int | None = None
    weight: float | None = None

    def __post_init__(self) -> None:
        if not (isinstance(self.seed, (int, np.integer)) and self.seed >= 0):
            raise ValueError(f"the forced go-around's seed {self.seed!r} is not a whole number >= 0")
        if not 0.0 < self.share <= 1.0:
            raise ValueError(f"the forced go-around's share {self.share} is not in (0, 1]")
        if (self.runs is None) != (self.weight is None):
            raise ValueError("the forced go-around's runs and weight go together (rule 105), or neither (rule 103)")
        if self.runs is not None and not (isinstance(self.runs, (int, np.integer)) and self.runs >= 1):
            raise ValueError(f"the forced go-around's runs {self.runs!r} is not a whole number >= 1")
        if self.weight is not None and not 0.0 < self.weight <= 1.0:
            raise ValueError(f"the forced go-around's weight {self.weight} is not in (0, 1]")

    @property
    def mixed(self) -> bool:
        """Rule 105's form (module docstring): some runs of a group forced."""
        return self.runs is not None

    def forced_runs(self, draws: int) -> frozenset[int]:
        """The runs of a group of ``draws`` in which a drawn aircraft is forced: every run (rule 103), or the last
        ``runs`` (rule 105), refused unless fewer than ``draws``."""
        if self.runs is None:
            return frozenset(range(draws))
        if self.runs >= draws:
            raise ValueError(f"{self.runs} forced runs of a group of {draws}: a mixed group keeps runs not forced")
        return frozenset(range(draws - self.runs, draws))

    @staticmethod
    def of(value: ForcedGoAround | Mapping[str, Any] | None) -> ForcedGoAround | None:
        """The setting a record holds (`record`; None: no draw): seed and share, runs and weight under rule 105 only
        (absent: rule 103's setting), no other key."""
        if value is None or isinstance(value, ForcedGoAround):
            return value
        names = {f.name for f in fields(ForcedGoAround)}
        if not {"seed", "share"} <= set(value) <= names:
            raise ValueError(f"forced go-around: the keys {sorted(names)} (runs and weight may be absent), not "
                             f"{sorted(value)}")
        return ForcedGoAround(**value)

    def record(self) -> dict[str, Any]:
        """The setting as a record writes it: runs and weight only when given (rule 103's record as before them)."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def drawn(self, round_: int, key: str) -> bool:
        """Whether the commanded aircraft of flight ``key`` (its dataset id) is forced in round ``round_``: a function
        of the seed, the round and the key only."""
        digest = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
        return bool(np.random.default_rng([int(self.seed), int(round_), digest]).random() < self.share)
