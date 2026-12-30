"""What a word allows, checked on a flown or observed path: the smoothed signals a reading looks at (`smooth`), each speed
word's span (`span_checks`) and each altitude word's tube (`tube_bounds`, `tube_checks`).

The labeller checks its sentences with them and the landing judge checks a flown sentence with them, so a word means
the same in both. Moved here from the labeller (`labeller.read`, `.speed`, `.vertical`) on 2026-11-11
(architecture step 2): the shared environment holds what a word means.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from vocabulary import envelope
from vocabulary.piecewise import moving_average
from vocabulary.reach import ramp_height_m
from vocabulary.records import Instruction
from vocabulary.signals import FlightSignals
from vocabulary.spec import VocabularySpec
from vocabulary.words import ALTITUDE, SPEED, Words

@dataclass
class Smoothed:
    track_deg: np.ndarray
    altitude_m: np.ndarray
    ground_speed_mps: np.ndarray
    distance_m: np.ndarray


def smooth(signals: FlightSignals, spec: VocabularySpec) -> Smoothed:
    speed = moving_average(signals.ground_speed_mps, spec.rows(spec.speed_smoothing_s))
    dt = np.diff(signals.time_s)
    distance = np.concatenate(([0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * dt)))
    return Smoothed(
        track_deg=moving_average(signals.track_deg, spec.rows(spec.track_smoothing_s)),
        altitude_m=moving_average(signals.altitude_m, spec.rows(spec.altitude_smoothing_s)),
        ground_speed_mps=speed,
        distance_m=distance,
    )


def word_value(word: Instruction, words: Words) -> float:
    """The value a word says: its class at its position (an assembled sentence's word, `labeller.sentence.assemble`,
    or `replay.instructions_of`)."""
    if math.isnan(word.position):
        raise ValueError(f"a {word.column} word at row {word.row} without its position: judge an assembled sentence")
    return words.band_value(word.column, word.value, word.position)


def span_checks(instructions: list[Instruction], speed: np.ndarray, spec: VocabularySpec, words: Words, *,
                every: int) -> list[dict[str, Any]]:
    """Each speed word's span, from where it is due (one step, ``every`` rows, after it is said: step targets) to where
    the next one is: a monotone transition to the target, then the band. Run on the assembled sentence, so a word the
    assembly dropped is not judged. A word due past the last row is not judged."""
    last = len(speed)
    ordered = sorted((item for item in instructions if item.column == SPEED), key=lambda item: item.row)
    firsts = [min(item.row + every, last) for item in ordered]
    ends = firsts[1:] + [last]
    results = []
    for word, first, end in zip(ordered, firsts, ends):
        target = word_value(word, words)      # the speed the word says (its position)
        if first >= end:
            continue
        span = speed[first: end]
        inside = envelope.speed_band(span, target, spec.speed_tolerance_mps)
        arrival = int(np.argmax(inside)) if inside.any() else len(span)
        transition_ok = envelope.speed_transition_ok(span[: arrival + 1], target, spec.speed_tolerance_mps)
        accel = np.abs(np.diff(span[: arrival + 1])) / spec.step_s if arrival > 0 else np.zeros(0)
        after = inside[arrival:]
        results.append({
            "row": word.row, "first_row": first, "rows": end - first, "target_mps": target, "arrival_rows": arrival,
            "cut_before_arrival": arrival >= len(span),
            "transition_ok": transition_ok,
            "accel_ok": bool(len(accel) == 0 or accel.max() <= spec.speed_accel_max_mps2),
            "band_rows": int(len(after)), "band_inside": int(np.count_nonzero(after)),
            # a span the next word cuts before the target is reached is judged on its transition alone
            "contained": bool(transition_ok and after.all()),
        })
    return results


@dataclass(frozen=True)
class Ramp:
    """The executor's angle law, which an angle word's tube reads on a flown track (`tube_bounds`): the track's smoothed
    ground speed at each row (m/s) and the rows' interval (s)."""
    ground_speed_mps: np.ndarray
    row_s: float


def tube_bounds(instructions: list[Instruction], distance: np.ndarray, altitude: np.ndarray,
                spec: VocabularySpec, words: Words, *, every: int, ramp: Ramp | None
                ) -> list[tuple[Instruction, int, int, np.ndarray, np.ndarray]]:
    """Each altitude word's tube, row by row: ``(word, first, end, lower, upper)`` over rows ``first..end-1`` — from the
    row it is said at to the row the next altitude word is said at (the last word: to the last row) — read by the
    altitude law (`executor.vertical`, notes/two_tier4_offset_stage_b_handover.zh.md §2.2; `envelope.vertical_tube`):
    an angle word's T is the height its angle reaches one step (``every`` rows) after it is said, from the height at the
    word's row: on a flown track (``ramp``) as the executor's angle law flies it — the path angle taken linearly from
    the track's own at the word's row (from the row before it to it) to the angle said over the step
    (`vocabulary.reach.ramp_height_m`; the user, 2026-12-07); on an observed track (``ramp`` None: no executor flew
    it) straight. The tolerance is that of the level nearest the word's row — the
    grid's lowest or top level beyond it: a flown track may leave the grid; until then the height lies between the
    height at the word's row and T; after it, while no new word is said, on the line at the angle said. A level target
    has no due row:
    the height lies between the height at the word's row and T all along (the executor captures T and holds it,
    `laws.hpp` THE CAPTURE). The margin is the word's own
    (`Words.altitude_tolerance_m`). A word said at or past the last row has no tube. The one reading of an altitude
    word's tube: the labeller's checks and the landing judge read it from here."""
    last = len(altitude)
    said = sorted((i for i in instructions if i.column == ALTITUDE), key=lambda item: item.row)
    ends = [item.row for item in said[1:]] + [last]
    tubes = []
    for word, end in zip(said, ends):
        if word.row >= end:
            continue
        due = min(word.row + every, last - 1)
        start, due_m = float(altitude[word.row]), float(distance[due] - distance[word.row])
        if words.is_level_class(word.value):
            target, tolerance = word_value(word, words), words.altitude_tolerance_m(word.value)
        else:   # the angle's height one step on, within the tolerance of the level nearest the word's row
            angle = word_value(word, words)
            if ramp is None:
                target = start - due_m * math.tan(math.radians(angle))
            else:
                before = max(word.row - 1, 0)
                after = max(word.row, before + 1)
                flown = math.degrees(math.atan2(float(altitude[before] - altitude[after]),
                                                float(distance[after] - distance[before])))
                target = float(ramp_height_m(start, float(ramp.ground_speed_mps[word.row]), flown, angle,
                                             (due - word.row) * ramp.row_s))
            nearest = min(max(start, float(words.altitude_levels[0])), float(words.altitude_levels[-1]))
            tolerance = float(words.altitude_tolerances[words.altitude_index(nearest)])
        low, high = envelope.vertical_tube(distance[word.row: end] - distance[word.row], start, target, due_m,
                                           tolerance, angle_deg=None if words.is_level_class(word.value)
                                           else word_value(word, words))
        tubes.append((word, word.row, end, low, high))
    return tubes


def tube_checks(instructions: list[Instruction], distance: np.ndarray, altitude: np.ndarray,
                spec: VocabularySpec, words: Words, *, every: int, ramp: Ramp | None) -> list[dict[str, Any]]:
    """Each altitude word's span, checked against its tube (`tube_bounds`, ``ramp`` its). Run on the assembled
    sentence, so a word the assembly dropped is not judged."""
    results = []
    for word, first, end, low, high in tube_bounds(instructions, distance, altitude, spec, words, every=every,
                                                                    ramp=ramp):
        span = altitude[first: end]
        inside = int(np.count_nonzero((span >= low) & (span <= high)))
        results.append({"row": word.row, "first_row": first, "rows": end - first, "inside": inside,
                        "contained": inside == end - first, "level_m": word_value(word, words),
                        "tube_width_end_m": float(high[-1] - low[-1])})
    return results
