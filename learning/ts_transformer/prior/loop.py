"""The inputs of a row in a closed loop: the one function with which a loop of the speaker (the policy that draws the
instructions) reads its next instruction step (Δ row) — free generation, and the post-training's loops of several
aircraft.

From each aircraft's kinematic states on the data's 2 s rows (`labeller.artefact.STATE_COLUMNS`: the state at the
row and the 2 s row before it) and the speaker's instructions in force (`inputs.Heard`), `LoopRows` gives the inputs
of the row (`batch.RowTensors`, through the prior's one input function, `inputs.state_inputs`; no landings) and the
position the procedure masks and the reach of a step read (`speaker.Position`, the height above the airport elevation E,
the path angle). An instruction
sequence of the artefact gives the same rows through `inputs.sentence_rows` (the tests compare them bit for bit).

**Join ticks.** The aircraft of a loop may join it at their own ticks (a tick is one Δ step of the closed loop on the
loop's clock): at tick t, aircraft b's inputs are those of its own row t − j_b, at its own seconds; an aircraft that has
not joined (t < j_b) has no row present. With every join tick 0, the rows are the rows without join ticks, bit for bit.

**Given rows.** An aircraft airborne at t0 and taken over K rows after its first predicted step has K given rows from
it: a given row's inputs are those of an observed row (the caller gives its record's state) with the instructions in
force from the given words (the speaker's, which heard them); its first is marked as the first predicted step; it is
not asked (no loss reads it). With every K 0, the rows are the rows without given rows, bit for bit.

Design: prior.md §2, §7 (D96, D206); multi_control.md §6 (D150, D186, D188, D232).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from vocabulary.airport import AirportGeometry
from labeller.artefact import STATE_COLUMNS
from ts_transformer.prior.batch import RowTensors, row_tensors
from ts_transformer.prior.inputs import Heard, reads_wind, row_winds, state_inputs
from wind.field import WindField
from ts_transformer.prior.speaker import Position

#: The columns of a state row that the inputs read: the position and the MSL height.
POSITION = [STATE_COLUMNS.index(name) for name in ("e_m", "n_m", "height_m")]
#: The column of a state row that the procedure masks' rule 4 reads besides the position: the ground speed.
GROUND_SPEED = STATE_COLUMNS.index("ground_speed_mps")
TRACK = STATE_COLUMNS.index("track_deg")
#: The vertical rate: with the ground speed, the path angle the reach of a step reads (`speaker.Reach`).
VERTICAL_RATE = STATE_COLUMNS.index("vertical_rate_mps")


class LoopRows:
    """The inputs of each Δ row of a batch of aircraft in a loop (module docstring). For each aircraft: its airport's
    geometry; ``start`` the first predicted step's Δ row of each aircraft's own rows, one for the batch; ``join_ticks``
    each aircraft's join tick (module docstring), every aircraft's 0 when not given; ``given`` each aircraft's given
    rows K (module docstring), every aircraft's 0 when not given; ``winds`` and ``row0_utc_s``, given exactly when the
    variant reads the wind (`inputs.reads_wind`): each aircraft's airport's wind field and the UTC epoch of its own row 0
    (a row reads the wind of its own recorded time, `inputs.row_winds`; a row before the aircraft joins, not present,
    reads its row 0's). A row's state inputs are computed for the aircraft of
    each airport at once (`state_inputs` on several rows, one each); each row's numbers are those of the row alone
    (elementwise numpy, the same bits for one row as for many: the tests compare them)."""

    def __init__(self, geometries: Sequence[AirportGeometry], start: int, *, variant: str, interval_s: float,
                 step_s: float, device: torch.device, join_ticks: np.ndarray | None = None,
                 given: np.ndarray | None = None, winds: Sequence[WindField] | None = None,
                 row0_utc_s: np.ndarray | None = None) -> None:
        self.geometries = list(geometries)
        count = len(self.geometries)
        if reads_wind(variant) != (winds is not None) or (winds is None) != (row0_utc_s is None):
            raise ValueError(f"variant {variant!r}: the winds and the row-0 times are given exactly when it reads the "
                             f"wind")
        if winds is not None and (len(winds) != count or np.shape(row0_utc_s) != (count,)
                                  or any(w.airport != g.code for w, g in zip(winds, self.geometries))):
            raise ValueError(f"one wind field of its airport and one row-0 time for each of the {count} aircraft")
        self.winds = None if winds is None else list(winds)
        self.row0_utc_s = None if row0_utc_s is None else np.asarray(row0_utc_s, dtype=np.float64)
        if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
            raise ValueError(f"the first predicted step is one Δ row for the batch, got {start!r}")
        self.start = int(start)
        ticks = np.zeros(count, dtype=np.int64) if join_ticks is None else np.asarray(join_ticks)
        if ticks.shape != (count,) or ticks.dtype.kind not in "iu" or (ticks < 0).any():
            raise ValueError(f"a join tick is a whole number >= 0 for each of the {count} aircraft, got {join_ticks!r}")
        self.join_ticks = ticks.astype(np.int64)
        rows = np.zeros(count, dtype=np.int64) if given is None else np.asarray(given)
        if rows.shape != (count,) or rows.dtype.kind not in "iu" or (rows < 0).any():
            raise ValueError(f"given rows are a whole number >= 0 for each of the {count} aircraft, got {given!r}")
        self.given = rows.astype(np.int64)
        self.variant, self.interval_s, self.step_s, self.device = variant, interval_s, step_s, device
        self.elevations = np.array([g.elevation_m for g in self.geometries])
        # the aircraft of each airport (one geometry and one wind field), in their order: their state inputs and their
        # winds computed at once
        airports: dict[tuple[int, int], list[int]] = {}
        for b, geometry in enumerate(self.geometries):
            airports.setdefault((id(geometry), id(self.winds[b]) if self.winds is not None else 0), []).append(b)
        self._airports = [np.array(group) for group in airports.values()]

    def __call__(self, t: int, at: np.ndarray, before: np.ndarray, known: np.ndarray | bool,
                 heard: Sequence[Heard]) -> tuple[RowTensors, Position]:
        """The inputs of tick ``t`` of every aircraft (its own Δ row t − j, module docstring) at its states ``at`` [B,
        6] (`STATE_COLUMNS`), ``before`` [B, 6] its 2 s row before, ``known`` whether that row is one of its own (row 0
        has no motion), ``heard`` its words in force (the speaker's); and the positions the procedure masks read. An
        aircraft that has not joined gets a row not present, from the finite states the caller gives it."""
        count = len(self.geometries)
        known = np.broadcast_to(np.asarray(known, dtype=bool), (count,))
        own_row = t - self.join_ticks                       # each aircraft's own Δ row
        own, candidates = [None] * count, [None] * count
        for group in self._airports:
            wind = None
            if self.winds is not None:
                wind = row_winds(self.winds[group[0]], self.row0_utc_s[group],
                                 np.maximum(own_row[group], 0) * self.interval_s, at[group, POSITION[2]])
            o, c = state_inputs(at[group][:, POSITION], before[group][:, POSITION], known[group],
                                self.geometries[group[0]], self.variant, self.step_s, wind)
            for k, b in enumerate(group):
                own[b], candidates[b] = o[k], c[k]
        words = [h.inputs(float(r * self.interval_s)) for h, r in zip(heard, own_row)]
        tensors = row_tensors(own_row * self.interval_s, np.stack(own), candidates,
                              np.array([w[0] for w in words]), np.array([w[1] for w in words]),
                              np.stack([w[2] for w in words]), np.stack([w[3] for w in words]),
                              np.stack([w[4] for w in words]), np.stack([w[5] for w in words]), own_row == self.start,
                              own_row >= self.start + self.given, self.device, present=own_row >= 0)
        # the path angle, descending positive, as the closed-loop reading computes it (`autopilot.closed_loop`)
        path_angle = -np.degrees(np.arctan2(at[:, VERTICAL_RATE], at[:, GROUND_SPEED]))
        return tensors, Position(at[:, POSITION[0]], at[:, POSITION[1]], at[:, POSITION[2]] - self.elevations,
                                 at[:, GROUND_SPEED], np.ascontiguousarray(path_angle, dtype=np.float64),
                                 track_deg=np.ascontiguousarray(at[:, TRACK], dtype=np.float64))

    def select(self, indices: Sequence[int], device: torch.device | None = None) -> LoopRows:
        """The rows of the aircraft ``indices`` (repeats permitted), in that order, with their join ticks and given
        rows: a copy's (`Speaker.copy`); its rows' tensors on ``device`` (this one's when not given)."""
        indices = list(indices)
        return LoopRows([self.geometries[i] for i in indices], self.start, variant=self.variant,
                        interval_s=self.interval_s, step_s=self.step_s, device=self.device if device is None else device,
                        join_ticks=self.join_ticks[indices], given=self.given[indices],
                        winds=None if self.winds is None else [self.winds[i] for i in indices],
                        row0_utc_s=None if self.row0_utc_s is None else self.row0_utc_s[indices])

    @staticmethod
    def together(parts: Sequence[tuple[LoopRows, Sequence[int], int]], device: torch.device) -> LoopRows:
        """The rows of aircraft of several loops as one loop's (a speaking loop's flights together): ``parts`` each
        rows, its aircraft (repeats permitted) and the ticks its clock moves later by, its join ticks with it; each
        aircraft's own rows (and given rows) the same rows. On ``device``."""
        index = [list(aircraft) for _, aircraft, _ in parts]
        first = parts[0][0]
        ticks = np.concatenate([rows.join_ticks[i] + shift for (rows, _, shift), i in zip(parts, index)])
        winds = None if first.winds is None else [rows.winds[b] for (rows, _, _), i in zip(parts, index) for b in i]
        row0 = None if first.row0_utc_s is None else np.concatenate([rows.row0_utc_s[i]
                                                                     for (rows, _, _), i in zip(parts, index)])
        return LoopRows([rows.geometries[b] for (rows, _, _), i in zip(parts, index) for b in i], first.start,
                        variant=first.variant, interval_s=first.interval_s, step_s=first.step_s, device=device,
                        join_ticks=ticks, given=np.concatenate([rows.given[i] for (rows, _, _), i in zip(parts, index)]),
                        winds=winds, row0_utc_s=row0)
