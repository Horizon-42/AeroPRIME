"""The gate of a stage B step started early (``--gate``): the campaign (`prior_plan`) writes `GO` to its stdin when its
turn comes (moved from the shared base's `io_utils`, architecture review §5: only stage B reads it)."""

from __future__ import annotations

import sys

#: The line a campaign writes to a gated step's stdin when the step's turn comes (`wait_for_turn`).
GO = "go"


def wait_for_turn(gated: bool) -> None:
    """A gated step (``--gate``) waits here for its turn: a line ``go`` on stdin from the campaign that started it early,
    so that its CPU work before this call overlaps the step before it. A step stops by name when stdin ends or gives
    another line (its campaign stopped before its turn). An ungated step goes on at once."""
    if not gated:
        return
    line = sys.stdin.readline()
    if line.strip() != GO:
        raise SystemExit(f"stopped before this step's turn: stdin gave {line!r}, not {GO!r}")
