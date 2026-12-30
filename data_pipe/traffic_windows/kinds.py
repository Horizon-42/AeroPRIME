"""The augmented traffic windows: a flight inserted from another time (window A), the aircraft next ahead moved
(window D), the commanded aircraft's start moved (window B) and the scene compressed toward the commanded aircraft;
each shift is a whole number of Δ (the instruction step, 4 s). The full text: `scene`'s module docstring, "A window".

**The ranges of the kinds** (`A_LANDING_SHIFT_S` … `FURTHER_C_MIN`) have one definition here: every method's draw and
the test set read them. `kind_window` draws a window of a kind from a real window with them. The kinds' names and the
kind a window is recorded as (`kind_of`): `traffic_windows.kind_names`.

**Window B is judged on its moved start** (`judged_window`): the rule that leaves a window out (`traffic_windows.multi
.left_out`, rule 7 of the window rules) reads the commanded aircraft's observed rows to its first predicted step moved
as its start moves them (`moved_commanded`, `traffic_windows.motion.moved_signals`).

Design: post_training.md §2, §8 (D113, D231); multi_control.md §3.1, §6 (D146, D232, D259); the architecture plan,
step 4.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from traffic_scene.runway_schedule import Separation
from vocabulary.words import wrap180
from traffic_windows.motion import Move, moved_signals
from traffic_windows.recorded import Recorded, StartMove, recorded
from traffic_windows.runways import approach_clock_m
from traffic_windows.kind_names import (
    COMPRESSED, COMPRESSED_C_MIN, FURTHER, FURTHER_C_MIN, INSERTED, INSERTED_SUFFIX, LEADER_MOVED, MOVED_START, REAL,
    RECORDED_KINDS,
)
from traffic_windows.scene import CompressedScene, MovedScene, Scene, Window

#: The shifts of windows A and D: A, a flight landing more than `A_APART_S` from the commanded flight's recorded
#: landing, inserted to land within `A_LANDING_SHIFT_S` of it; D, the aircraft ahead moved by a whole number of Δ within
#: `D_SHIFT_S`, never 0.
A_LANDING_SHIFT_S = (-180.0, 180.0)
A_APART_S = 3_600.0
#: With ``a_without_opposite`` (stage D's campaign setting, D306): window A draws no flight whose landed runway's course
#: differs from the course of the commanded flight's recorded runway by more than this, deg. 135 leaves out the
#: reciprocal runways (180°) and keeps the crossing ones (KRDU 32 against 05/23: 90°; KSTL 06/24 against 11/29 and the
#: 12s/30s: 60° or 120°).
A_OPPOSITE_DEG = 135.0
D_SHIFT_S = (-120.0, 120.0)
#: The ranges of window B's moved start: a turn about the airport reference within ±`B_TURN_DEG`, a change of height
#: within ±`B_HEIGHT_M`, a speed scale within 1 ± `B_SPEED_SCALE`.
B_TURN_DEG, B_HEIGHT_M, B_SPEED_SCALE = 15.0, 300.0, 0.1
#: The compressed window's c and the windows compressed further: `traffic_windows.kind_names` (`COMPRESSED_C_MIN`,
#: `FURTHER`, `FURTHER_C_MIN`).


def next_ahead(window: Window, separation: Separation, time_s: float | None = None) -> str | None:
    """The key of the aircraft next ahead of the commanded one on the approach clock at ``time_s`` (its first predicted
    step when None), on its recorded runway or a runway separated as one (`Separation.one_runway`), each on its record;
    None without one. Only an arrival is ever ahead (a departure or ``other`` aircraft has no runway)."""
    time_s = window.first_step_s if time_s is None else time_s
    geometry = window.scene.geometry
    own = window.commanded
    row = own.row_at(time_s)
    mine = float(approach_clock_m(separation, geometry, own.runway_index, own.e_m[row], own.n_m[row]))
    ident = geometry.candidates[own.runway_index].ident
    best, best_along = None, math.inf
    for other in window.scene.in_air(time_s):
        if other.key == own.key or not other.arrival or not separation.one_runway(ident, geometry.candidates[other.runway_index].ident):
            continue
        r = other.row_at(time_s)
        along = float(approach_clock_m(separation, geometry, other.runway_index, other.e_m[r], other.n_m[r]))
        if mine < along < best_along:
            best, best_along = other.key, along
    return best


def grid_shift_s(rng: np.random.Generator, low_s: float, high_s: float, interval_s: float, *, nonzero: bool) -> float:
    """A shift drawn uniformly from the whole numbers of Δ in [``low_s``, ``high_s``] (0 left out when ``nonzero``)."""
    steps = np.arange(math.ceil(low_s / interval_s), math.floor(high_s / interval_s) + 1)
    if nonzero:
        steps = steps[steps != 0]
    if not len(steps):
        raise ValueError(f"no whole number of {interval_s:g} s rows in [{low_s:g}, {high_s:g}] s")
    return float(rng.choice(steps)) * interval_s


def inserted_window(window: Window, rng: np.random.Generator, *, landing_shift_s: tuple[float, float],
                    apart_s: float, opposite_deg: float | None = None) -> Window | None:
    """Window A from ``window``: one flight of its scene whose recorded landing is more than ``apart_s`` from the
    commanded flight's, drawn uniformly, inserted with its record shifted so that its landing falls the drawn
    ``landing_shift_s`` (a whole number of Δ) from the commanded flight's recorded landing. With ``opposite_deg``
    (D306), a flight whose landed runway's course differs from the course of the commanded flight's recorded runway by
    more than ``opposite_deg`` is not drawn; None, the default: any runway. None when no flight is left. Only an
    arrival is drawn (a departure or ``other`` aircraft has no landing). The ranges are proposals, not decided
    values."""
    if not apart_s > 0.0:
        raise ValueError(f"window A inserts a flight of another time: apart_s {apart_s:g} s must be positive")
    if opposite_deg is not None and not 0.0 < opposite_deg < 180.0:
        raise ValueError(f"window A's opposite course: opposite_deg {opposite_deg:g} must be in (0, 180)")
    if window.kind != REAL:
        raise ValueError(f"window A is drawn from a real window, not from a window {window.kind}")
    if window.scene.span_s is not None:
        raise ValueError("window A draws its flight from the whole scene: not from a held one (`scene.Held`)")
    scene, own = window.scene, window.commanded
    far = scene.arrival & (np.abs(scene.landing_s - own.landing_s) > apart_s)     # the commanded flight is never in it
    if opposite_deg is not None:
        courses = np.array([c.course_deg for c in scene.geometry.candidates])
        far &= np.abs(wrap180(courses[scene.runway_index] - courses[own.runway_index])) <= opposite_deg
    pool = np.flatnonzero(far)
    if not len(pool):
        return None
    source = scene.flights[int(pool[int(rng.integers(len(pool)))])]
    offset = grid_shift_s(rng, *landing_shift_s, scene.interval_s, nonzero=False)
    shift = own.landing_s - source.landing_s + offset
    return inserted(window, source.key, round(shift / scene.interval_s) * scene.interval_s)


def inserted(window: Window, source: str, shift_s: float) -> Window:
    """Window A from the real ``window``: its scene's flight ``source`` inserted with its record shifted by ``shift_s``
    (a whole number of Δ), under its own key with `INSERTED_SUFFIX` (`inserted_window` draws the two)."""
    scene = window.scene
    moved = scene.flights[scene.index[source]].shifted(shift_s, scene.interval_s, key=source + INSERTED_SUFFIX)
    return replace(window, kind=INSERTED, scene=MovedScene(scene, added=(moved,)), moved=((moved.key, shift_s),))


def leader_moved_window(window: Window, separation: Separation, rng: np.random.Generator, *,
                        shift_s: tuple[float, float]) -> Window | None:
    """Window D from ``window``: the aircraft next ahead on the approach clock at the first predicted step
    (`next_ahead`) with its record shifted by a whole number of Δ drawn in ``shift_s`` (never 0). None without one. The
    range is a proposal, not a decided value."""
    if window.kind != REAL:
        raise ValueError(f"window D is drawn from a real window, not from a window {window.kind}")
    leader = next_ahead(window, separation)
    if leader is None:
        return None
    return leader_moved(window, leader, grid_shift_s(rng, *shift_s, window.scene.interval_s, nonzero=True))


def leader_moved(window: Window, leader: str, shift_s: float) -> Window:
    """Window D from the real ``window``: its scene's flight ``leader`` with its record shifted by ``shift_s`` (a whole
    number of Δ; `leader_moved_window` finds the one and draws the other)."""
    scene = window.scene
    moved = scene.flights[scene.index[leader]].shifted(shift_s, scene.interval_s)
    return replace(window, kind=LEADER_MOVED, scene=MovedScene(scene, replaced={leader: moved}),
                   moved=((leader, shift_s),))


def moved_start_window(window: Window, rng: np.random.Generator, *, turn_deg: float, height_m: float,
                       speed_scale: float) -> Window:
    """Window B from the real ``window``: its commanded aircraft's start moved by a turn drawn uniformly in
    [−``turn_deg``, ``turn_deg``], a height in [−``height_m``, ``height_m``] and a speed scale in
    [1 − ``speed_scale``, 1 + ``speed_scale``]. The ranges are proposals, not decided values. Whether
    it opens inside a loss of separation is read where its loop is started (the moved start is the start's)."""
    if window.kind != REAL:
        raise ValueError(f"window B is drawn from a real window, not from a window {window.kind}")
    if not (turn_deg >= 0.0 and height_m >= 0.0 and 0.0 <= speed_scale < 1.0):
        raise ValueError("the ranges of a moved start are non-negative, the speed's less than 1")
    move = StartMove(float(rng.uniform(-turn_deg, turn_deg)), float(rng.uniform(-height_m, height_m)),
                     float(rng.uniform(1.0 - speed_scale, 1.0 + speed_scale)))
    return moved_start(window, move)


def moved_start(window: Window, move: StartMove) -> Window:
    """Window B from the real ``window``: its commanded aircraft's start moved by ``move`` (`moved_start_window` draws
    it)."""
    if window.kind != REAL:
        raise ValueError(f"window B is built from a real window, not from a window {window.kind}")
    return replace(window, kind=MOVED_START, start_move=move)


def compressed_window(window: Window, rng: np.random.Generator, *, c_min: float, c_max: float = 1.0) -> Window:
    """The compressed window from the real ``window``: c drawn uniformly in [``c_min``, ``c_max``) (``c_max`` 1: the
    windows of the post-training with one commanded aircraft; below 1: the windows of the multi-aircraft post-training
    compressed further), every other flight of its scene moved toward its commanded aircraft (`CompressedScene`).
    The draw leaves it out when it opens inside a loss of separation, as for every kind."""
    if window.kind != REAL or not isinstance(window.scene, Scene):
        raise ValueError(f"a compressed window is drawn from a real window, not from a window {window.kind}")
    if not 0.0 < c_min < c_max <= 1.0:
        raise ValueError(f"c_min is in (0, c_max) and c_max in (c_min, 1], got {c_min:g} and {c_max:g}")
    return compressed_by(window, float(rng.uniform(c_min, c_max)))


def compressed_by(window: Window, c: float) -> Window:
    """The compressed window from the real ``window`` at ``c`` (`compressed_window` draws it): every other flight of its
    scene moved toward its commanded aircraft (`CompressedScene`)."""
    if window.kind != REAL or not isinstance(window.scene, Scene):
        raise ValueError(f"a compressed window is built from a real window, not from a window {window.kind}")
    return replace(window, kind=COMPRESSED, scene=CompressedScene(window.scene, window.first_step_s, c))


def kind_window(kind: str, window: Window, rng: np.random.Generator, separation: Separation, *,
                a_without_opposite: bool = False) -> Window | None:
    """A window of ``kind`` (one of `RECORDED_KINDS`) built from the real ``window`` with the ranges above and the
    numbers ``rng``; None where the kind admits none (A without a flight far enough from it, D without an aircraft
    ahead). With ``a_without_opposite`` (D306), window A draws no flight landing against the commanded flight's
    direction (`A_OPPOSITE_DEG`); False, the default: any flight."""
    if kind == REAL:
        return window
    if kind == INSERTED:
        return inserted_window(window, rng, landing_shift_s=A_LANDING_SHIFT_S, apart_s=A_APART_S,
                               opposite_deg=A_OPPOSITE_DEG if a_without_opposite else None)
    if kind == LEADER_MOVED:
        return leader_moved_window(window, separation, rng, shift_s=D_SHIFT_S)
    if kind == MOVED_START:
        return moved_start_window(window, rng, turn_deg=B_TURN_DEG, height_m=B_HEIGHT_M, speed_scale=B_SPEED_SCALE)
    if kind == COMPRESSED:
        return compressed_window(window, rng, c_min=COMPRESSED_C_MIN)
    if kind == FURTHER:
        return compressed_window(window, rng, c_min=FURTHER_C_MIN, c_max=COMPRESSED_C_MIN)
    raise ValueError(f"a window's kind is one of {RECORDED_KINDS}, not {kind!r}")


def moved_commanded(window: Window, signals, step_s: float) -> Recorded:
    """Window B's commanded aircraft on its moved record: its observed rows (``signals``, its `FlightSignals`) to its
    first predicted step moved as the start moves them (`Move.of` the window's move; no later row is kept) — what the
    rule that leaves out a window opening inside a loss of separation judges at its first predicted step."""
    anchor = window.commanded.row_at(window.first_step_s)
    moved = moved_signals(signals, anchor, Move.of(window.start_move))
    rows = len(moved.time_s)
    return recorded(moved, window.scene.geometry, window.scene.interval_s, step_s, np.zeros(rows, dtype=bool),
                    window.commanded.runway_said[:rows], lambda _: window.commanded.category)


def judged_window(window: Window, signals, step_s: float) -> Window:
    """``window`` as the rule that leaves a window out judges it (module docstring): window B with its commanded
    aircraft's moved start (`moved_commanded`, from its signals: ``signals`` by key), every other window as it is."""
    if window.kind != MOVED_START:
        return window
    return replace(window, commanded=moved_commanded(window, signals[window.commanded.key], step_s))
