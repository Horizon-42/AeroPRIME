"""What the reading of each primitive (column) hands to the assembly of the instruction sequence (the sentence):
instructions, and the one way a flight is refused.

Design: vocabulary.md §3.5, §3.6 (D227, D228, D229)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any


class Refused(Exception):
    """A flight the labeller will not read. ``reason`` is a fixed category (it is counted);
    ``detail`` says what was found."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass
class Instruction:
    """One word issued at one row. ``kind`` says why it was issued (it is counted in the
    readout); ``info`` carries the column's own diagnostics (targets, envelope results).

    ``measured``: the column's value the word was read from (`vocabulary.words` THE BANDS: a relative heading, a height
    above E, a speed), NaN for a class with no band; the sentence's assembly (`vocabulary.sentence`)
    turns it into the word's ``position`` in its class's band (`Words.band_position`). A word of kind `POSITION` says
    a new position under the class in force (``value`` that class)."""

    column: int
    value: int
    row: int
    kind: str
    info: dict[str, Any] = field(default_factory=dict)
    measured: float = math.nan
    position: float = math.nan

    def to_dict(self) -> dict[str, Any]:
        return {"column": self.column, "value": self.value, "row": self.row, "kind": self.kind,
                "measured": self.measured, "position": self.position, **self.info}


#: The kind of a word that says a new position under the class in force (`vocabulary.positions`).
POSITION = "position"


def said_earlier(instructions: list[Instruction], lead: int) -> list[Instruction]:
    """A column's words said ``lead`` rows before the row they were read at (a lead: the word says the value that much
    later — a step target says the value one step on): one shift for every word, so the words keep their order; a word that would
    fall before row 0 is said at row 0 (as "initial"), and of several words of one column at one row, the last read
    stands."""
    kept: dict[tuple[int, int], Instruction] = {}
    for item in instructions:
        row = max(item.row - lead, 0)
        kept[(item.column, row)] = replace(item, row=row, kind="initial" if row == 0 else item.kind)
    return list(kept.values())
