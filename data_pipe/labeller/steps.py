"""The words of one numbered column (`vocabulary.positions`), read step by step.

Each step (a row, `VocabularySpec.step_s`) reads the column's value there — a denoised series: the heading reading's
track, the speed reading's fitted speed, the vertical reading's joined line of heights — as the class whose band holds it
and the position it says there (`Words.word_of_value`). A step says a word where that class or that position differs
from the one in force (rule 7: the class in force is not said again, its position may be), or where the frame of a
heading changes (the runway in force: a heading is relative to its course); every other step says nothing. No
threshold on the value: every new value is a new position. The callers say each word one step before the row it is
read at (a step target).

Design: notes/two_tier4_offset_handover.zh.md §3 item 5 (the user, 12-04: the track is cut step by step after the lead,
each step's value is written as a class and a position).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from vocabulary.records import Refused
from vocabulary.words import Words


def step_words(values: np.ndarray, column: int, words: Words, refusal: str,
               frames: Sequence[float] | None = None) -> list[tuple[int, int, float]]:
    """``(row, class, value)`` of every step of ``values`` (the column's value at each row) that says a word (module
    docstring); ``frames`` each row's frame (a heading's course), None for a column without one. A value outside the
    column's classes is refused with ``refusal``."""
    said: list[tuple[int, int, float]] = []
    last: tuple[int, float, float] | None = None
    for row, value in enumerate(values):
        value = float(value)
        try:
            index, position = words.word_of_value(column, value)
        except ValueError as error:
            raise Refused(refusal, f"row {row}: {error}") from None
        key = (index, position, 0.0 if frames is None else float(frames[row]))
        if key != last:
            said.append((row, index, value))
            last = key
    return said
