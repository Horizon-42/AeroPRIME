"""The motion of an aircraft at a row: its ground speed, vertical rate and direction of motion from the displacement
between the 2 s row before it and the row. Only positions and heights are read, never a stored track, ground speed or
vertical rate (those are fits over 15 s centred on the row, so they read later rows). Row 0 of an aircraft has no row
before it: its motion is not known, and every value is 0.

The separation judge of a traffic window (`traffic_windows.judge`, `traffic_windows.established`) and the prior's
inputs (`ts_transformer.prior.inputs`) read this one definition.

**A moved start** (`Move`, `moved_signals`): an observed flight's rows up to its first predicted step turned about the
airport reference, shifted, raised and stretched — window B's start (`traffic_windows.kinds.moved_start_window`), which
the rule that leaves a window out judges (`traffic_windows.kinds.judged_window`), and the start of every method that
flies it (the two-tier start, `ts_transformer.autopilot.start`; the Solve view's free start).

Design: prior.md §2, §7 (D23, D24); post_training.md §3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from vocabulary.signals import ROW_FIELDS, FlightSignals


class Motion(NamedTuple):
    """The motion of rows (module docstring): ``ground_speed_mps``, ``vertical_rate_mps``, ``track_deg`` (compass),
    ``known`` (False at an aircraft's row 0) and the velocity east and north (``east_mps``, ``north_mps``: the
    post-training's edge features), each ``[rows]``; every value 0 where the motion is not known."""

    ground_speed_mps: np.ndarray
    vertical_rate_mps: np.ndarray
    track_deg: np.ndarray
    known: np.ndarray
    east_mps: np.ndarray
    north_mps: np.ndarray


def motion(at: np.ndarray, before: np.ndarray, known: np.ndarray, step_s: float) -> Motion:
    """The motion of rows from their states ``at`` and the states of the 2 s row before each (``before``; both ``[rows,
    3]``: e, n, height), where ``known`` (row 0 of an aircraft has none: its motion is 0). The one definition of motion:
    the separation judge of a traffic window, the prior's inputs and a loop's other aircraft read it."""
    de, dn, dh = (at - before).T
    known = np.asarray(known, dtype=bool)
    return Motion(np.where(known, np.hypot(de, dn) / step_s, 0.0), np.where(known, dh / step_s, 0.0),
                  np.where(known, np.degrees(np.arctan2(de, dn)) % 360.0, 0.0), known,
                  np.where(known, de / step_s, 0.0), np.where(known, dn / step_s, 0.0))


@dataclass(frozen=True)
class Move:
    """A moved start: a flight's observed rows up to its first predicted step turned
    about the airport reference by ``turn_deg`` (compass, clockwise: a bearing β becomes β + δ), raised by ``height_m``,
    and their displacements from the first predicted step's row stretched by ``speed_scale`` (1 + κ) — positions and
    heights alike, so the speed the start rule reads scales and the path angle is kept. The
    flight's time limit stays its own. `NO_MOVE` moves nothing.

    ``shift_east_m`` and ``shift_north_m`` move the turned rows on the ground in the airport frame. The track does not
    change. With the shift, the start's position and heading are set apart: turn the rows to the new heading, then shift
    them to the new position (the Solve view's free start). The default is no shift."""

    turn_deg: float = 0.0
    height_m: float = 0.0
    speed_scale: float = 1.0
    shift_east_m: float = 0.0
    shift_north_m: float = 0.0

    @classmethod
    def of(cls, move) -> "Move":
        """The move of a window's start as the window keeps it (`traffic_windows.recorded.StartMove`: a turn, a
        height and a speed scale, no shift)."""
        return cls(move.turn_deg, move.height_m, move.speed_scale)

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.turn_deg, self.height_m, self.speed_scale, self.shift_east_m,
                                              self.shift_north_m)) or self.speed_scale <= 0:
            raise ValueError(f"a move is finite with a positive speed scale, got {self}")


NO_MOVE = Move()


def turned_about_reference(e, n, turn_deg: float):
    """Airport-frame positions ``(e, n)`` turned by ``turn_deg`` about the frame's origin, clockwise seen from above (a
    heading turns by the same angle): a `Move`'s turn. Works element-wise on numpy arrays."""
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    return e * c + n * s, n * c - e * s


def moved_positions(e, n, h, row: int, move: Move):
    """Airport-frame positions ``(e, n)`` and heights ``h`` (numpy arrays of one flight's rows) moved by ``move``
    (`Move`): turned about the frame's origin (the airport reference) and shifted, raised, then stretched about row
    ``row`` by the speed scale. A part of the move that is zero is not applied. The one form of a move's positions: the
    layer's moved record (`moved_signals`) and the optimizer's moved start (`optimization/traffic/layer_window.py`)."""
    if move.turn_deg:
        e, n = turned_about_reference(e, n, move.turn_deg)
    if move.shift_east_m or move.shift_north_m:
        e, n = e + move.shift_east_m, n + move.shift_north_m
    if move.height_m:
        h = h + move.height_m
    if move.speed_scale != 1.0:
        e, n, h = (v[row] + move.speed_scale * (v - v[row]) for v in (e, n, h))
    return e, n, h


def moved_signals(signals: FlightSignals, row: int, move: Move) -> FlightSignals:
    """The observed flight to its 2 s row ``row`` (the first predicted step: no later row is kept) moved by ``move``
    (`Move`): positions turned about the airport frame's origin (the airport reference) and shifted, heights
    raised, then both stretched about row ``row``; the data plane's fits (track, ground speed, vertical rate) turned and
    scaled alike (positions: `moved_positions`). A part of the move that is zero is not applied, so `NO_MOVE` keeps
    every row bit for bit."""
    kept = replace(signals, **{name: getattr(signals, name)[: row + 1] for name in ROW_FIELDS})
    e, n, h = moved_positions(*(np.array(getattr(kept, name), dtype=np.float64)
                                for name in ("e_m", "n_m", "altitude_m")), row, move)
    track, ground, vertical = (np.array(getattr(kept, name), dtype=np.float64)
                               for name in ("track_deg", "ground_speed_mps", "vertical_rate_mps"))
    if move.turn_deg:
        track = track + move.turn_deg                     # unwrapped along time, as the field is
    if move.speed_scale != 1.0:
        ground, vertical = ground * move.speed_scale, vertical * move.speed_scale
    return replace(kept, e_m=e, n_m=n, altitude_m=h, track_deg=track, ground_speed_mps=ground,
                   vertical_rate_mps=vertical)
