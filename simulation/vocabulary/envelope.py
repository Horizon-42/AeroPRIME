"""The allowed region (envelope) of each instruction — one implementation for the labeller's checks and the executor's
landing judge.

Pure functions over numpy arrays; every angle in degrees (compass for tracks, descending
positive for path angles), every length in metres.

Design: vocabulary.md §3.3–§3.6.
"""

from __future__ import annotations

import math

import numpy as np

from aerodynamic_model.common import GRAVITY_MPS2
from vocabulary.words import wrap180


# ---- heading
def heading_word_rows(word_rows: list[int], lead_rows: int, end_row: int) -> list[tuple[int, int]]:
    """The rows each heading word is judged on, ``(first, stop)``: a word said at row ``r`` says where the track is
    ``lead_rows`` later, so it is judged from ``r + lead_rows`` to the next word's row plus the lead, never at or past
    ``end_row`` (the end of the sentence, or of the flight judged); empty when the lead passes it."""
    rows = []
    for row, following in zip(word_rows, [*word_rows[1:], None]):
        first = row + lead_rows
        stop = end_row if following is None else min(following + lead_rows, end_row)
        rows.append((first, max(first, stop)))
    return rows


def heading_words_inside(track_deg, words: list[tuple[int, float]], lead_rows: int, end_row: int,
                         tolerance_deg: float) -> list[dict[str, int]]:
    """Each heading word ``(row, target)`` against the track: over its rows (`heading_word_rows`), how many lie within
    ``tolerance_deg`` of its target (circular difference)."""
    track = np.asarray(track_deg)
    out = []
    for (row, target), (first, stop) in zip(words, heading_word_rows([r for r, _ in words], lead_rows, end_row)):
        inside = np.abs(wrap180(track[first:stop] - target)) <= tolerance_deg
        out.append({"row": row, "rows": int(stop - first), "inside": int(inside.sum())})
    return out


# ---- turns
def bank_deg_from_turn_rate(turn_rate_deg_s, ground_speed_mps):
    """The coordinated bank that turns at this rate at this speed."""
    rate = np.radians(np.asarray(turn_rate_deg_s))
    return np.degrees(np.arctan(np.abs(rate) * np.asarray(ground_speed_mps) / GRAVITY_MPS2))


# ---- approach
def corridor_half_width_m(before_threshold_m, half_width_m: float, widening_deg: float):
    """The corridor's half width at each distance before the threshold (angular: it widens outward)."""
    return half_width_m + np.maximum(np.asarray(before_threshold_m), 0.0) * math.tan(math.radians(widening_deg))


def corridor(right_of_course_m, track_minus_course_deg, before_threshold_m, half_width_m: float, widening_deg: float,
             course_tolerance_deg: float) -> np.ndarray:
    """The capture corridor (the labeller's capture row): before the threshold, within the (widening) half width of the extended
    centreline, and aligned with the course within the tolerance."""
    width = corridor_half_width_m(before_threshold_m, half_width_m, widening_deg)
    return ((np.asarray(before_threshold_m) >= 0.0)
            & (np.abs(np.asarray(right_of_course_m)) <= width)
            & (np.abs(np.asarray(track_minus_course_deg)) <= course_tolerance_deg))


# ---- vertical
def vertical_tube(distance_m, start_altitude_m: float, target_m: float, due_distance_m: float,
                  tolerance_m: float, *, angle_deg: float | None) -> tuple[np.ndarray, np.ndarray]:
    """``(lower, upper)`` altitude along the path from the row a target is said at (``distance_m`` from it), each
    widened by ``tolerance_m``. An angle class (``angle_deg`` the angle said, descending positive): up to the due point
    (``due_distance_m`` on) between the start altitude and the target (the height its angle reaches there), after it the
    line through the target at the angle said (`checks.tube_bounds`; the angle held after its step, `executor.vertical`
    THE ANGLE LAW). A level class (``angle_deg`` None): between the start altitude and the target all along — the
    executor captures the target with no due point and holds it (`laws.hpp` THE CAPTURE)."""
    s = np.asarray(distance_m, dtype=np.float64)
    if angle_deg is None:
        return (np.full(s.shape, min(start_altitude_m, target_m) - tolerance_m),
                np.full(s.shape, max(start_altitude_m, target_m) + tolerance_m))
    on = target_m - math.tan(math.radians(angle_deg)) * (s - due_distance_m)
    low = np.where(s <= due_distance_m, min(start_altitude_m, target_m), on)
    high = np.where(s <= due_distance_m, max(start_altitude_m, target_m), on)
    return low - tolerance_m, high + tolerance_m


def level_band(altitude_m, target_m: float, tolerance_m: float) -> np.ndarray:
    return np.abs(np.asarray(altitude_m) - target_m) <= tolerance_m


# ---- speed
def speed_band(speed_mps, target_mps: float, tolerance_mps: float) -> np.ndarray:
    return np.abs(np.asarray(speed_mps) - target_mps) <= tolerance_mps


def speed_transition_ok(speed_mps, target_mps: float, tolerance_mps: float) -> bool:
    """Transition: the speed moves monotonically toward the target (backing off at most the
    tolerance) and never passes it by more than the tolerance."""
    speed = np.asarray(speed_mps, dtype=np.float64)
    if len(speed) == 0:
        return True
    direction = 1.0 if target_mps >= speed[0] else -1.0
    progress = (speed - speed[0]) * direction
    total = (target_mps - speed[0]) * direction
    backing = np.maximum.accumulate(progress) - progress
    return bool(np.max(backing) <= tolerance_mps and np.max(progress) <= total + tolerance_mps)
