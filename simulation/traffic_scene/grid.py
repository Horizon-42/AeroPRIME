"""The scene's row grid: one UTC clock for every aircraft (two-tier vocabulary D11, D25, D51).

A flight's data rows are ``step_s`` apart (2 s) from its first row on the UTC clock's whole multiples of the step
(`flight_series.series.on_utc_steps`). A scene is read on a coarser grid of rows Δ apart (``interval_s``): the
rows whose UTC second is a whole multiple of Δ. A flight's **row 0** is its first such row; its **first predicted step**
is `OBSERVATION_S` after row 0 (the prior observes 16 s of the flight before it speaks).

Both the two-tier model (`ts_transformer`) and the optimizer's multi-aircraft scenes (`optimization/
traffic`) read their windows on this grid, so the rule lives here once.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

#: The prior's observation before its first predicted step, s (vocabulary §2, `N_LOOK` = 8 rows at 2 s): every Δ divides it,
#: so the first predicted step is a Δ row at every Δ (D25).
#: Thesis: the length of the history S_obs, which ends at sample k_0; the first predicted step is i_0
#: (design symbols.md).
OBSERVATION_S = 16.0


def interval_rows(interval_s: float, step_s: float) -> int:
    """Δ as a whole number of rows; refused unless it is a positive whole number of steps that divides
    `OBSERVATION_S`."""
    rows = interval_s / step_s
    if interval_s <= 0.0 or abs(rows - round(rows)) > 1e-9:
        raise ValueError(f"a row interval of {interval_s:g} s is not a positive whole number of {step_s:g} s rows")
    looks = OBSERVATION_S / interval_s
    if abs(looks - round(looks)) > 1e-9:
        raise ValueError(f"a row interval of {interval_s:g} s does not divide the {OBSERVATION_S:g} s observation (D25)")
    return int(round(rows))


def first_interval_row(entry_time_utc: str, interval_s: float, step_s: float) -> int:
    """The first row (row 0 at ``entry_time_utc``, rows ``step_s`` apart) whose UTC second is a multiple of Δ."""
    every = interval_rows(interval_s, step_s)
    seconds = parse_utc(entry_time_utc).timestamp()
    if abs(seconds / step_s - round(seconds / step_s)) > 1e-9:
        raise ValueError(f"row 0 at {entry_time_utc} is not on the {step_s:g} s UTC grid")
    return next(row for row in range(every) if round(seconds + row * step_s) % round(interval_s) == 0)


def row0_utc_s(entry_utc_s: float, interval_s: float) -> float:
    """A flight's row 0 (UTC epoch, s) from its arrival record's entry (the first kept sample, ``entry_utc_s``): the
    first whole multiple of Δ at or after it.

    The data rows start at the first whole multiple of the step at or after the entry, and Δ is a whole number of
    steps, so the first Δ row is the first multiple of Δ at or after the entry itself — the same row that
    `first_interval_row` finds on the data rows."""
    if interval_s <= 0.0:
        raise ValueError(f"a row interval is positive, got {interval_s:g} s")
    return math.ceil(entry_utc_s / interval_s) * interval_s


def first_step_utc_s(entry_utc_s: float, interval_s: float) -> float:
    """A flight's first predicted step (UTC epoch, s): its row 0 plus `OBSERVATION_S`."""
    return row0_utc_s(entry_utc_s, interval_s) + OBSERVATION_S


def parse_utc(value: str) -> datetime:
    """A UTC time from its ISO text (``Z`` or an offset), in UTC: the clock every row of a scene and every record is
    read on. A text with no zone is refused: read as local time it would move by the machine's offset (architecture
    review 1.10)."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"UTC time {value!r} carries no timezone")
    return parsed.astimezone(timezone.utc)
