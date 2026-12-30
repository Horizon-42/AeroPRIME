"""What a word allows, checked on a flown or observed path: the smoothed signals a reading looks at (`smooth`), each speed
word's span (`span_checks`) and each altitude word's tube (`tube_bounds`, `tube_checks`).

The labeller checks its sentences with them and the landing judge checks a flown sentence with them, so a word means
the same in both. Moved here from the labeller (`labeller.read`, `.speed`, `.vertical`) on 2026-11-11
(architecture step 2): the shared environment holds what a word means.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from vocabulary import envelope
from vocabulary.piecewise import moving_average
from vocabulary.records import Instruction
from vocabulary.signals import FlightSignals
from vocabulary.spec import VocabularySpec
from vocabulary.words import ALTITUDE, ANGLE, ANGLE_LEVEL, SPEED, Words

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


def span_checks(instructions: list[Instruction], speed: np.ndarray, spec: VocabularySpec, words: Words) -> list[dict[str, Any]]:
    """Each speed word's span, from where it arrives (``speed_lead_s`` after it is said, `labeller.speed`'s docstring) to where the
    next one does: a monotone transition to the target, then the band. Run on the assembled sentence, so a word the
    assembly dropped is not judged. A word that arrives past the last row is not judged."""
    lead, last = spec.rows_exact(spec.speed_lead_s), len(speed)
    ordered = sorted((item for item in instructions if item.column == SPEED), key=lambda item: item.row)
    firsts = [min(item.row + lead, last) for item in ordered]
    ends = firsts[1:] + [last]
    results = []
    for word, first, end in zip(ordered, firsts, ends):
        target = words.speed_mps(word.value)
        if target is None or first >= end:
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


def tube_bounds(instructions: list[Instruction], distance: np.ndarray, altitude: np.ndarray,
                spec: VocabularySpec, words: Words) -> list[tuple[Instruction, int, int, np.ndarray, np.ndarray]]:
    """Each altitude word's tube, row by row: ``(word, first, end, lower, upper)`` over rows ``first..end-1`` — from
    where the word arrives, ``angle_lead_s`` after it is said (`labeller.vertical`'s docstring), to where the next one does —
    re-anchored at every angle word arriving inside the span (the angle in force where the word arrives anchors its
    start), its margin the word's own (`Words.altitude_tolerance_m`). A word that arrives past the last row has no tube.
    The one reading of an altitude word's tube: the labeller's checks and the landing judge read it from here."""
    lead, last = spec.rows_exact(spec.angle_lead_s), len(altitude)

    def arrived(item: Instruction) -> Instruction:
        return replace(item, row=min(item.row + lead, last))

    said = sorted((i for i in instructions if i.column == ALTITUDE), key=lambda item: item.row)
    altitude_words = [arrived(item) for item in said]
    angle_words = sorted((arrived(i) for i in instructions if i.column == ANGLE), key=lambda item: item.row)
    ends = [item.row for item in altitude_words[1:]] + [last]
    tubes = []
    for told, word, end in zip(said, altitude_words, ends):
        if word.row >= end:
            continue
        target, tolerance = words.altitude_level_m(word.value), words.altitude_tolerance_m(word.value)
        anchors = [a for a in angle_words if word.row <= a.row < end]
        before = [a for a in angle_words if a.row < word.row]
        if not anchors or anchors[0].row != word.row:
            anchors.insert(0, Instruction(ANGLE, before[-1].value, word.row, "in force"))
        lows, highs = [], []
        for anchor, stop in zip(anchors, [a.row for a in anchors[1:]] + [end]):
            rows = slice(anchor.row, stop)
            if anchor.value == ANGLE_LEVEL:
                lows.append(np.full(stop - anchor.row, target - tolerance))
                highs.append(np.full(stop - anchor.row, target + tolerance))
            else:
                low, high = envelope.vertical_tube(distance[rows] - distance[anchor.row], float(altitude[anchor.row]),
                                                   target, words.angle_bounds(anchor.value), tolerance)
                lows.append(low)
                highs.append(high)
        tubes.append((told, word.row, end, np.concatenate(lows), np.concatenate(highs)))
    return tubes


def tube_checks(instructions: list[Instruction], distance: np.ndarray, altitude: np.ndarray,
                spec: VocabularySpec, words: Words) -> list[dict[str, Any]]:
    """Each altitude word's span, checked against its tube (`tube_bounds`). Run on the assembled
    sentence, so a word the assembly dropped is not judged."""
    results = []
    for word, first, end, low, high in tube_bounds(instructions, distance, altitude, spec, words):
        span = altitude[first: end]
        inside = int(np.count_nonzero((span >= low) & (span <= high)))
        results.append({"row": word.row, "first_row": first, "rows": end - first, "inside": inside,
                        "contained": inside == end - first,
                        "level_m": words.altitude_level_m(word.value), "tube_width_end_m": float(high[-1] - low[-1])})
    return results
