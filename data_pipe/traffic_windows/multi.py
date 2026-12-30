"""The traffic windows of several commanded aircraft (rules 2–7 of the window rules, architecture plan step 4): which
aircraft are commanded, which are taken over, and which are replayed from their records. Every rule reads the data
alone: whether a flight may be commanded (rule 1, `traffic_windows.commandable`), its record and the shared separation
judge. Which of the commanded aircraft a method flies is the method's own (the two-tier model's:
`ts_transformer.campaign.flyable`).

**A window** is an anchor aircraft — a flight that may be commanded, in its real window (`traffic_windows.scene
.commandable_windows`) — and every other flight of the same airport and split that may be commanded and whose row 0 is
in [the anchor's row 0, the anchor's row 0 + L) (L the span T_w): its commanded aircraft (`traffic_windows.scene.Window
.joined`, each joining at its own row 0 on the window's steps). Every other flight of the airport and split in the air
at a step is recorded: a surrounding aircraft replayed from its record. With L = 0 a window is a real window of one
commanded aircraft. A window is drawn from each flight as anchor (`window_of`).

**A compressed window** (`compressed`): each commanded aircraft other than the anchor moved earlier, its offset from
the anchor's row 0 multiplied by c (c drawn uniformly in [c_min, 1]) and rounded to a whole Δ; its record moves with it
(its rows, its row 0, its first predicted step); the recorded aircraft do not move.

**Left out** (`left_out`, the rule of one commanded aircraft applied to each): a window in which a commanded aircraft,
on its record at its first predicted step with no runway in force, loses separation that it answers for (the rules)
against the records of every other aircraft of the window — its other commanded aircraft on their records (moved, in a
compressed window) and its recorded aircraft. A stated limit: in a method's loop the earlier aircraft fly the method's
states, so an aircraft can still open inside a loss that they made.

The kind of a window (`Drawn.kind`, `REAL` or `COMPRESSED`, with its c) is the rule ``"d146"``'s own: the window it
holds is a real window (`traffic_windows.kind_names.REAL`) with its commanded aircraft joined.

**Windows aligned with the kinds of one commanded aircraft** (`aligned`; the campaign rule ``"d232"``,
`ALIGNED_WINDOWS`; the windows above are the rule ``"d146"``, `SPAN_WINDOWS`; `RULES`). A window is one of the kinds
(real, A, D, B, compressed; `traffic_windows.kinds`) built from its anchor's real window, and its commanded aircraft are
chosen on that kind's scene, each as the scene replays it (moved, in a compressed window or window D): t0 the anchor's
first predicted step, the anchor; every flight that may be commanded whose row 0 is in [the anchor's row 0, + L) (rule
3: it joins at its row 0); and every flight that may be commanded whose row 0 is before the anchor's and that is in the
air at t0 with a row after it (rule 4: it is taken over at t0, `traffic_windows.scene.Window.given_rows`; the user,
2026-11-15: an aircraft whose last row is t0 crosses its threshold within the first step and has nothing to fly).
Every other aircraft is recorded (rule 5): one that enters after the span, one that may not be commanded
(`NOT_COMMANDABLE`; window A's inserted flight is one: its key is its own), and one whose last row is t0
(`LANDS_AT_T0`). The aircraft in the air at t0 whose row 0 is before the anchor's and that stay
recorded are counted. **Left out** (`left_out`, rule 7): as above, a taken-over aircraft judged at t0 on its record,
its recorded runway in force and its G cleared (G is the method's from t0).

Design: multi_control.md §3.1, §6.5 (D146, D150, D232); post_training.md (D113).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from traffic_scene.runway_schedule import Separation
from traffic_scene.separation import Loss
from traffic_scene.grid import OBSERVATION_S
from traffic_windows.recorded import AircraftAt
from traffic_windows.kind_names import REAL
from traffic_windows.scene import Joined, Scene, Window
from traffic_windows.judge import answered_loss, scene_aircraft, scene_position_at, step_losses, traffic
from vocabulary.masks.procedure import Final

#: The kinds of a multi-aircraft window (module docstring; how many of each are drawn is chosen outside this module).
REAL_KIND, COMPRESSED = "real", "compressed"
KINDS = (REAL_KIND, COMPRESSED)
#: The rules of a campaign's windows (module docstring; `campaign.multi_settings.MultiSettings.windows`).
SPAN_WINDOWS, ALIGNED_WINDOWS = "d146", "d232"
#: The spans L of stage D's windows, s (thesis T_w, design symbols.md): every campaign's, the test windows', the
#: census' and the Solve view's (architecture review 3.5: one definition).
SPANS_S = (300.0, 600.0, 1200.0)
RULES = (SPAN_WINDOWS, ALIGNED_WINDOWS)
#: Why an aircraft in the air at t0 whose row 0 is before the anchor's stays recorded: it may not be commanded (rule 1,
#: module docstring).
NOT_COMMANDABLE = "not_commandable"
#: Why an aircraft in the air at t0 whose row 0 is before the anchor's stays recorded: its last row is t0 (rule 4,
#: module docstring).
LANDS_AT_T0 = "lands_at_t0"


@dataclass(frozen=True)
class Drawn:
    """A window of stage D: the window (its commanded aircraft joined), its kind and its c (1 for a real window)."""

    window: Window
    kind: str
    c: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in KINDS or not 0.0 < self.c <= 1.0 or (self.kind == REAL_KIND) != (self.c == 1.0):
            raise ValueError(f"a window of stage D is {KINDS[0]} (c 1) or {KINDS[1]} (c in (0, 1)), not "
                             f"{self.kind} c {self.c}")


class Anchors:
    """Real windows of one commanded aircraft of one split, by airport in the order of their row 0 (then their place in
    the signals). Of every flight that may be commanded (`traffic_windows.scene.commandable_windows`): what `window_of`
    and `aligned` draw the commanded aircraft of a window from (`signal_of`); of a method's anchors only (e.g.
    `campaign.flyable.flyable_anchors`): the anchors it iterates."""

    def __init__(self, windows: Sequence[Window]) -> None:
        if any(w.kind != REAL or w.joined for w in windows):
            raise ValueError("the anchors of a traffic window are real windows of one commanded aircraft")
        self.by_airport: dict[str, list[Window]] = {}
        for window in windows:
            self.by_airport.setdefault(window.scene.geometry.code, []).append(window)
        for items in self.by_airport.values():
            items.sort(key=lambda w: (w.row0_s, w.signal_index))
        self.row0_s = {code: np.array([w.row0_s for w in items]) for code, items in self.by_airport.items()}
        #: each flight that may be commanded, by its key: its place in the split's signals (`aligned`)
        self.signal_of = {w.commanded.key: w.signal_index for w in windows}

    def window_of(self, anchor: Window, span_s: float) -> Window:
        """``anchor``'s window of span ``span_s`` (L, s; module docstring): every other flight of its airport and split
        that may be commanded whose row 0 is in [the anchor's row 0, + L), in the order of their row 0."""
        if span_s < 0.0:
            raise ValueError(f"a window's span is not negative, got {span_s:g} s")
        code = anchor.scene.geometry.code
        items, row0 = self.by_airport[code], self.row0_s[code]
        low, high = np.searchsorted(row0, anchor.row0_s, side="left"), np.searchsorted(row0, anchor.row0_s + span_s,
                                                                                         side="left")
        joined = tuple(Joined(w.commanded, w.signal_index) for w in items[low:high]
                       if w.signal_index != anchor.signal_index)
        return replace(anchor, joined=joined, span_s=float(span_s))


def compressed(window: Window, rng: np.random.Generator, c_min: float) -> Drawn:
    """``window`` compressed (module docstring): c drawn uniformly in [``c_min``, 1), each commanded aircraft after the
    anchor moved to its offset × c, rounded to a whole Δ."""
    if not 0.0 < c_min < 1.0:
        raise ValueError(f"c_min is in (0, 1), got {c_min:g}")
    c = float(rng.uniform(c_min, 1.0))
    interval = window.scene.interval_s
    moved = []
    for item in window.joined:
        offset = int(round((item.record.first_step_s - window.first_step_s) / interval))
        shift = (int(round(offset * c)) - offset) * interval
        moved.append(Joined(item.record.shifted(shift, interval), item.signal_index, shift_s=shift))
    return Drawn(replace(window, joined=tuple(moved)), COMPRESSED, c)


def aligned(window: Window, span_s: float, signal_of: Mapping[str, int]) -> tuple[Window, Counter]:
    """The aligned window of span ``span_s`` (L, s) on the scene of ``window``, one of the kinds built from its anchor's
    real window (module docstring): its commanded aircraft other than the anchor — the flights that may be commanded
    (``signal_of``: `Anchors.signal_of`, by key their place in the split's signals) — in the order of their row 0, then
    their place in the signals, each with its record as the scene replays it (G cleared) and its shift there. Returns
    the window and, by reason, the aircraft in the air at t0 whose row 0 is before the anchor's that stay recorded. A
    departure or ``other`` aircraft is recorded traffic, never commanded and never counted here."""
    if span_s < 0.0:
        raise ValueError(f"a window's span is not negative, got {span_s:g} s")
    if window.joined or window.span_s:
        raise ValueError(f"{window.commanded.key}: D232's window is chosen on a window of one commanded aircraft")
    scene, t0 = window.scene, window.first_step_s
    base = scene if isinstance(scene, Scene) else scene.base          # the records before a kind moved them
    chosen, recorded = [], Counter()
    for flight in scene.between(t0, t0 + span_s):                     # in the air at some time of [t0, t0 + L]
        if flight.key == window.commanded.key or not flight.arrival or flight.first_step_s >= t0 + span_s:
            continue
        index = signal_of.get(flight.key)                             # None: it may not be commanded
        if flight.first_step_s < t0 and flight.end_s <= t0:
            recorded[LANDS_AT_T0] += 1                                # its last row is t0: nothing to take over (rule 4)
        elif index is not None:
            chosen.append((flight, index))                            # joins (rule 3), or taken over at t0 (rule 4)
        elif flight.first_step_s < t0:
            recorded[NOT_COMMANDABLE] += 1                            # in the air at t0 and recorded (rule 5)
    chosen.sort(key=lambda item: (item[0].first_step_s, item[1]))
    joined = tuple(Joined(replace(f, go_around=np.zeros_like(f.go_around)), index,
                          shift_s=f.first_step_s - base.flight(f.key).first_step_s) for f, index in chosen)
    return replace(window, joined=joined, span_s=float(span_s)), recorded


def commanded_at(window: Window, time_s: float, *, without: int | None = None) -> AircraftAt:
    """The window's commanded aircraft in the air at ``time_s`` on their records (moved, in a compressed window), in
    their order, but the ``without``-th."""
    interval = window.scene.interval_s
    return AircraftAt.of([record.at_step(time_s, interval) for k, record in enumerate(window.commanded_all)
                          if k != without and record.start_s <= time_s <= record.end_s])


def opening_loss(window: Window, member: int, separation: Separation, finals: Sequence[Final], step_s: float
                 ) -> Loss | None:
    """The loss of separation that the window's commanded aircraft ``member`` answers for at its start, on its record,
    against the records of every other aircraft of the window (module docstring): at its first predicted step with no
    runway in force, or at t0 with its recorded runway for a taken-over aircraft; None without one."""
    record = window.commanded_all[member]
    time_s = max(record.first_step_s, window.first_step_s)
    step = int(round((time_s - window.step0_s) / window.scene.interval_s))
    own = AircraftAt.of([record.at_step(time_s, window.scene.interval_s)])      # R in force only after its first step
    others = scene_aircraft(window.others_at(step), commanded_at(window, time_s, without=member))
    aircraft = scene_aircraft(own, others)
    scene = traffic(aircraft, window.scene.geometry, separation, finals, step_s, time_s=time_s,
                    position_at=scene_position_at(window.scene, window.commanded_all))
    return answered_loss(step_losses(scene, aircraft.last_step, separation, window.scene.judge), 0)


def left_out(window: Window, separation: Separation, finals: Sequence[Final], step_s: float) -> list[int]:
    """The commanded aircraft of ``window`` that open inside a loss they answer for (module docstring): the window is
    left out of the draw when any does."""
    return [k for k in range(len(window.commanded_all))
            if opening_loss(window, k, separation, finals, step_s) is not None]


def first_step_rows(window: Window) -> np.ndarray:
    """``[commanded]`` each commanded aircraft's first predicted step on the window's steps."""
    return window.join_steps() + int(round(OBSERVATION_S / window.scene.interval_s))


def span_key(span_s: float) -> str:
    """A span's name in the records (its seconds, ``"600"``)."""
    return f"{span_s:g}"
