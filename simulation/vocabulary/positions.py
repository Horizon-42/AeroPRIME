"""The positions of a sentence's words in their classes' bands (`vocabulary.words` THE BANDS).

A sentence is two grids of one shape ``[N, 4]``: the CLASSES (``grid``, int, `UNCHANGED` where a column says no class)
and the POSITIONS (``positions``, float, NaN where a column says no position). A row's cell of a numbered column
(heading, altitude, speed) says one of:

- a class and its position (both written): the value lower + p · width;
- "unchanged" and a new position: the class kept, the value moved in its band — a position said again (rule 7 keeps the
  class: its word in force is not said again, its position may be);
- "unchanged" and no position: nothing.

The runway column has no positions (NaN on every row). Row 0 says a class in every column, so every numbered column has
its position there. `check_positions` refuses a sentence that breaks one of these rules (the reason
`POSITION_REFUSAL`).

Design: notes/two_tier4_offset_handover.zh.md §3; notes/two_tier4_offset_stage_b_handover.zh.md §2.1.
"""

from __future__ import annotations

import numpy as np

from vocabulary.records import Refused
from vocabulary.words import COLUMNS, NUMBERED, RUNWAY, UNCHANGED

#: The refusal of a sentence whose positions break a rule (module docstring).
POSITION_REFUSAL = "position not permitted"
#: Two positions closer than this are one (float round-off of a value said back as its position).
SAME_POSITION = 1e-9


def no_positions(rows: int) -> np.ndarray:
    """``[rows, 4]`` positions that say nothing."""
    return np.full((rows, len(COLUMNS)), np.nan)


def positions_in_force(grid: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """``[N, 4]`` each column's position in force at each row: its last position said at or after the row of the class
    in force (NaN where the class in force has none, and before the first class)."""
    steps = np.arange(len(positions))[:, None]
    last = np.maximum.accumulate(np.where(~np.isnan(positions), steps, -1), axis=0)
    classes = np.maximum.accumulate(np.where(np.asarray(grid) != UNCHANGED, steps, 0), axis=0)
    out = np.take_along_axis(np.asarray(positions, dtype=np.float64), np.maximum(last, 0), axis=0)
    out[last < classes] = np.nan
    return out


def check_positions(grid: np.ndarray, positions: np.ndarray, *, first_row: bool = True) -> None:
    """Refuse (`Refused`, `POSITION_REFUSAL`) positions that break a rule of the module docstring. ``first_row``: row 0
    is the sentence's first (it says a class in every column); False for rows that continue a sentence (a closed loop's
    later rows, a speaker's step)."""
    grid, positions = np.asarray(grid, dtype=np.int64), np.asarray(positions, dtype=np.float64)
    if positions.shape != grid.shape:
        raise Refused(POSITION_REFUSAL, f"positions of shape {positions.shape} for words of shape {grid.shape}")
    said = ~np.isnan(positions)
    if said[:, RUNWAY].any():
        raise Refused(POSITION_REFUSAL, "a position in the runway column")
    if ((positions[said] < 0.0) | (positions[said] > 1.0)).any():
        raise Refused(POSITION_REFUSAL, "a position outside [0, 1]")
    written = grid != UNCHANGED
    missing = written[:, list(NUMBERED)] & ~said[:, list(NUMBERED)]
    if missing.any():
        row, place = (int(v) for v in np.argwhere(missing)[0])
        raise Refused(POSITION_REFUSAL, f"a class said without its position: {COLUMNS[NUMBERED[place]]} at row {row}")
    if first_row and (~written[0] & said[0]).any():
        raise Refused(POSITION_REFUSAL, "a position alone at the first row")
