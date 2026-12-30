"""The census of the traffic windows of the multi-aircraft post-training (stage D): the losses of separation on a
window's steps (`window_losses`, read by the multi-aircraft readout and its Training export) — at each Δ step from the anchor's first
predicted step to the last row of its last commanded aircraft, every loss of the judge (`traffic_windows.judge.step_losses`,
IFR) that holds a commanded aircraft, by pair:

- ``commanded_commanded``: two commanded aircraft, each answering when the rules make it responsible;
- ``commanded_answers``: a commanded and a recorded aircraft, the commanded one responsible;
- ``records_kept``: a commanded and a recorded aircraft, only the recorded one responsible, and the two records kept
  their separation at that step (the same pair judged on the records), or the commanded one is window B's anchor,
  which has no record of its own: the loop charges the commanded aircraft;
- ``recorded_only``: as the last, the records also losing it at that step: it earns nothing and costs nothing
  (under the setting ``recorded_losses`` ``by_rules``; under ``commanded`` the loop charges it,
  `traffic_windows.answering.every_recorded_loss`).

On the records themselves (`on_records`) every loss is the records', so ``records_kept`` is never counted there.

The positions of the commanded aircraft are a caller's (`Positions`): their records (moved, in a compressed window),
or the states the window loop flew them (`loop_positions`), judged to the end of those states. A window's counts are
the steps with a loss of each pair. The windows with aircraft taken over (airborne at t0):
`takeover_summary`, their commanded and taken-over aircraft and those left recorded at t0 (the runner
`multi_window_census`).

Design: multi_control.md §3.1, §5, §6.5 (D145, D146, D232, D272); outline.md (D7); prior.md (D23); frontend.md (D177,
D178).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import numpy as np

from traffic_scene.runway_schedule import Separation
from traffic_scene.separation import Loss
from traffic_scene.grid import OBSERVATION_S
from vocabulary.grammar import apply
from vocabulary.words import ALTITUDE, Words
from traffic_windows.answering import (
    PAIRS, Positions, answers, classify, has_record, judged_step, losses_on_records, over_of,
)
from traffic_windows.multi import first_step_rows
from traffic_windows.recorded import Aircraft, AircraftAt, rows_position_at
from traffic_windows.scene import Window
from vocabulary.masks.procedure import Final

@dataclass
class WindowCount:
    """One window's losses of separation (module docstring), filled by `window_losses`."""

    #: by pair: the steps judged with a loss of that pair
    loss_steps: dict[str, int] = field(default_factory=lambda: {pair: 0 for pair in PAIRS})
    steps: int = 0


def words_in_force(grid: np.ndarray, positions: np.ndarray, start: int, words: Words, geometry: Any
                   ) -> list[tuple[int, bool]]:
    """An aircraft's runway and go-around in force (`vocabulary.grammar.apply` along its words and their positions;
    runway −1 before any) before the words of each Δ row from its row 0 to its last said row, and after the last: the
    words said to it from its first predicted step (Δ row ``start``), ``positions`` theirs (``[M, 4]``, NaN none)."""
    state, in_force = None, []
    for q in range(start + len(grid) + 1):                        # before the words of each Δ row, and after the last
        in_force.append((state.runway, state.go_around) if state is not None else (-1, False))
        if start <= q < start + len(grid):
            state = apply(state, grid[q - start], words, len(geometry.candidates),
                          float(positions[q - start, ALTITUDE]))
    return in_force


def flown_positions(window: Window, flown: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, int, int | None]],
                    words: Words) -> Positions:
    """The commanded aircraft at the states they flew — for each, in the window's order, its states on the 2 s rows
    from its row 0 (`labeller.artefact.STATE_COLUMNS`), the words said to it from its first predicted step and their
    positions (`words_in_force`), the Δ row of that step and its landed runway (None unless the executor ended it
    `landed`) — each at its own row 0 in the window (moved, in a compressed window), its R and G those of its words in force before the row
    (`vocabulary.grammar.apply` along its words: R only from the row after its first predicted step). An aircraft
    that landed is judged once more as the window loop judges it (`window_loop.WindowLoop._judged`): at the first
    step at or after its last row, over its threshold at its last state on its landed runway."""
    geometry, interval, step_s = window.scene.geometry, window.scene.interval_s, words.spec.step_s
    every = int(round(interval / step_s))
    tables = []
    for record, (states, grid, said_at, start, landed) in zip(window.commanded_all, flown, strict=True):
        in_force = words_in_force(grid, said_at, start, words, geometry)
        # the step at which a landed aircraft is judged over its threshold: the first at or after its last row
        over = None if landed is None else -(-(len(states) - 1) // every) * every
        tables.append((record, states, in_force, landed, over))
    end_s = max(record.first_step_s - OBSERVATION_S + (len(states) - 1 if over is None else over) * step_s
                for record, states, _, _, over in tables)

    def at(member: int, time_s: float):
        record, states, in_force, landed, over = tables[member]
        r = int(round((time_s - (record.first_step_s - OBSERVATION_S)) / step_s))
        if r == over:
            return Aircraft(key=record.key, at=tuple(states[-1, :3]), before=tuple(states[-2, :3]), known=True,
                            runway_index=landed, category=record.category, last_step=True, go_around=False)
        if r < 0 or r >= len(states) or (over is not None and r > over):
            return None
        runway, go_around = in_force[min(r // every, len(in_force) - 1)]
        before = tuple(states[r - 1, :3]) if r else (0.0, 0.0, 0.0)
        return Aircraft(key=record.key, at=tuple(states[r, :3]), before=before, known=r > 0, runway_index=runway,
                        category=record.category, last_step=False, go_around=go_around)

    def position_at(member: int, time_s: float):
        # As `WindowLoop._position_at`: before its row 0 its record; a landed aircraft is not in the air after its
        # last row (None: its judging step `over` can fall after that row, and a departure's roll start within that
        # step then asks for it, `WindowLoop._position_at`'s ended).
        record, states, _, landed, _ = tables[member]
        row0_s = record.first_step_s - OBSERVATION_S
        if time_s < row0_s:
            return record.position_at(time_s)
        if landed is not None and time_s > row0_s + (len(states) - 1) * step_s:
            return None
        return rows_position_at(states[:, 0], states[:, 1], row0_s, step_s, time_s, record.key)

    return Positions(at, end_s, False, position_at)


def loop_positions(window: Window, ends: Sequence, start: int, words: Words) -> Positions:
    """The commanded aircraft of ``window`` at the states the window loop flew them (``ends``: their `WindowResult`s,
    in the window's order; ``start`` the Δ rows to a first predicted step), as the loop judges them
    (`window_loop.WindowLoop._landed`, `_judged`): `flown_positions` of each one's states and words, and its landed
    runway (one that landed is judged once more over its threshold in every window, as a recorded one but for the
    threshold rules on it: `traffic_windows.answering.answers`). The positions the multi-aircraft readout and its
    Training export hand the census (`judged_steps`)."""
    return flown_positions(window, [(e.states, e.words, e.positions, start,
                                     int(e.crossing["runway_index"]) if e.crossing is not None else None)
                                    for e in ends], words)


@dataclass(frozen=True)
class StepLoss:
    """A loss of a judged step that holds a commanded aircraft: its pair as `classify` reads it (``recorded_only``
    before the records are read: `window_losses` splits off ``records_kept``), its two aircraft's keys and the judge's
    loss."""

    pair: str
    keys: tuple[str, str]
    loss: Loss


@dataclass(frozen=True)
class JudgedStep:
    """A step of a window at which a commanded aircraft is in the air: the judged set (its commanded aircraft first),
    the count of its commanded ones and its losses that hold a commanded aircraft, in the judge's order."""

    step: int
    aircraft: AircraftAt
    commanded: int
    losses: tuple[StepLoss, ...]


def judged_steps(window: Window, positions: Positions, separation: Separation, finals: Sequence[Final], step_s: float
                 ) -> Iterator[JudgedStep]:
    """The census's step loop (module docstring): each Δ step of ``window`` from the anchor's first predicted step to
    the end of ``positions`` at which a commanded aircraft is in the air, with its losses that hold one — a commanded
    aircraft that landed (`flown_positions`) judged over its threshold counts as recorded but for the threshold rules
    on it (`traffic_windows.answering.answers`). The readout's census
    (`window_losses`) and the Training export's losses both read it."""
    interval = window.scene.interval_s
    first = int(first_step_rows(window)[0])
    last = int(round((positions.end_s - window.step0_s) / interval))
    for step in range(first, last + 1):
        judged = judged_step(window, positions, step, separation, finals, step_s)
        if judged is None:
            continue
        aircraft, commanded, losses = judged
        over = over_of(aircraft, commanded)                         # a landed one (flown_positions)
        found = []
        for loss in losses:
            pair = classify(loss, commanded, over)
            if pair is not None:
                found.append(StepLoss(pair, (aircraft.keys[loss.i], aircraft.keys[loss.j]), loss))
        yield JudgedStep(step, aircraft, commanded, tuple(found))


def settled_losses(window: Window, judged: JudgedStep, records: bool, separation: Separation,
                   finals: Sequence[Final], step_s: float) -> list[tuple[StepLoss, str]]:
    """The losses of a judged step (`judged_steps`) each with its pair settled (module docstring): a loss of
    ``recorded_only`` stays one where the same pair loses separation on the records at that step, else it is of
    ``records_kept`` (window B's anchor always); ``records``: the positions are the records themselves (every loss the
    records')."""
    kept_on_records = None
    out = []
    for item in judged.losses:
        pair = item.pair
        if pair == "recorded_only" and not records:                    # the same pair on the records, at that step
            over = over_of(judged.aircraft, judged.commanded)
            mine = next(k for k in (item.loss.i, item.loss.j)                  # the held commanded one
                        if answers(item.loss, k, judged.commanded, over))
            if not has_record(window, judged.aircraft.keys[mine]):
                pair = "records_kept"                                  # window B's anchor
            else:
                if kept_on_records is None:
                    kept_on_records = losses_on_records(window, judged.step, separation, finals, step_s)
                if frozenset(item.keys) not in kept_on_records:
                    pair = "records_kept"
        out.append((item, pair))
    return out


def window_losses(window: Window, positions: Positions, separation: Separation, finals: Sequence[Final], step_s: float,
                  count: WindowCount) -> None:
    """The losses of ``window``'s steps into ``count`` (module docstring; `judged_steps`, `settled_losses`), its
    commanded aircraft at ``positions``, to the end of those positions."""
    for judged in judged_steps(window, positions, separation, finals, step_s):
        count.steps += 1
        for pair in {pair for _, pair in settled_losses(window, judged, positions.records, separation, finals,
                                                         step_s)}:
            count.loss_steps[pair] += 1


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"n": 0}
    return {"n": int(len(values)), "mean": float(values.mean()), "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)), "max": float(values.max())}


def takeover_summary(windows: Sequence[Window], recorded: Sequence[Counter]) -> dict[str, Any]:
    """The census of ``windows`` with aircraft taken over, each with its aircraft in the air at t0 left recorded by
    reason (`windows.aligned`): the commanded aircraft a window, the taken-over ones a window, the given rows of each
    taken-over aircraft, a window's steps before t0 (its loop's ticks before the anchor's row 0: what the given rows
    cost), the sum of its commanded aircraft squared (a batch's bound) and the aircraft left recorded at t0 by reason
    (their count and the windows with one). No criterion."""
    given = [w.given_rows() for w in windows]
    return {"windows": len(windows),
            "commanded": _quantiles([len(g) for g in given]),
            "taken_over": _quantiles([int(np.count_nonzero(g)) for g in given]),
            "given_rows": _quantiles([int(k) for g in given for k in g if k]),
            "steps_before_t0": _quantiles([int(w.join_steps()[0]) for w in windows]),
            "commanded_squared": _quantiles([len(g) ** 2 for g in given]),
            "recorded_at_t0": {why: {"aircraft": sum(r[why] for r in recorded),
                                     "windows": sum(r[why] > 0 for r in recorded)}
                               for why in sorted({why for r in recorded for why in r})}}
