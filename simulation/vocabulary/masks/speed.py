"""The speed floor and the speed ceiling: feasibility masks on the speed primitive (the speed column), the rules
``SPEED_FLOOR`` (101) and ``SPEED_CEILING`` (106) of a mask contract (`vocabulary.masks.contracts`), applied by the
speaking loop (`campaign.speaking_loop`) to every aircraft that says its row.

Both read the aircraft's approach-speed window (`executor.speed.ApproachWindow`: the evaluation's speed window at the
threshold at a load factor of 1, at its mass), flown as the true airspeed at its present height. A speed word of a
ground-referenced vocabulary is a ground speed, flown as the airspeed ``V_g / cos γ`` (no wind); one of an
air-referenced vocabulary is an indicated airspeed, compared with the window as published (design
`docs/wind_air_referenced_words.md` W6; the caller gives the edge in the words' own speed). The floor never masks
"unchanged"; the ceiling masks it only where the word in force is above the edge. A type that publishes no approach
speed has no window (nothing masked).

- **The floor** (rule 101), everywhere: no speed word below the window's lower edge plus `SPEED_FLOOR_MARGIN_MPS`.
  Why: below the window the executor flies down to its own speed floor (the stall speed itself under a spec without a
  floor ratio, `ExecutorParams.speed_floor_stall_ratio`), and a climb then stalls. The margin (the user, 2026-12-01):
  a word just above the edge is flown up to 0.7 m/s under it at the threshold (the executor's tracking, the judge's
  load factor above 1), and the judge's speed gate fails it — 26 of the 76 landing failures of v29's closed loop on
  select at 2 s without the margin.
- **The ceiling** (rule 106, the user 2026-12-01), on the final: inside the region of the runway in force (inside its
  FAF and its LPV cone, `masks.procedure.Final.inside`) and out of a go-around, no speed word above the window's upper
  edge, and no "unchanged" while the word in force is above it (the user, 2026-12-01: the ceiling acts on the speed in
  force too, so a word said before the final above the edge is replaced on it; a row its caller holds to "unchanged",
  a silent aircraft's, keeps it). Why: the prior has no type input, and
  every row now has a speed word (v9, no "unspecified"): the judge's speed gate at the threshold is the window, so on
  the final a word above it is a landing failure. Before the final (the arrival, the descent) and in a go-around
  nothing is masked.
- **The target** (rule 107, the user 2026-12-07): rules 101 and 106 test a class's speed, the middle of its band; the
  speed flown is the class's speed moved by its position in the band, up to half a step (2.5 m/s). Rule 107 keeps that
  target within the same floor (plus its margin) and, where the ceiling binds, the same ceiling: `speed_target_part`
  gives the part of the band the speaker draws a new position in, and a position held outside it is said again. Why:
  on the select days under approach-v9, 68 of the 73 landing failures over the window's upper edge said a class at
  or below the ceiling and a position that took the target over it (the angle-words prior, 2026-12-07).

The speed masks on the aircraft ahead (the rules ``crossing`` and ``least-gap``) were deleted on 2026-11-20 (the user:
the separation mask is the one mask of the traffic).

Design: training.md §5; prior.md §4; vocabulary.md §6.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from vocabulary.grammar import InForce, column_words
from vocabulary.masks.procedure import Final
from vocabulary.words import SPEED, UNCHANGED, Words


#: How far above the window's lower edge the lowest permitted speed word is, m/s (the floor, module docstring).
SPEED_FLOOR_MARGIN_MPS = 1.0


def speed_floor_checks(floors_mps: np.ndarray, words: Words, n_candidates: int) -> np.ndarray:
    """``[K, words]`` the speed words (`grammar.column_words` order) the floor permits to K aircraft whose floors, in
    the words' own speed, are ``floors_mps`` ``[K]`` (the window's lower edge): "unchanged" and each word at or above
    the floor plus `SPEED_FLOOR_MARGIN_MPS`; every word where the floor is NaN (module docstring)."""
    targets = _word_mps(words, n_candidates)[None, :]
    return np.isnan(targets) | ~(targets < np.asarray(floors_mps, dtype=np.float64)[:, None] + SPEED_FLOOR_MARGIN_MPS)


def speed_ceiling_checks(ceilings_mps: np.ndarray, in_force_mps: np.ndarray, words: Words,
                         n_candidates: int) -> np.ndarray:
    """``[K, words]`` the speed words the ceiling permits to K aircraft whose ceilings, in the words' own speed, are
    ``ceilings_mps`` ``[K]`` and whose speed words in force are ``in_force_mps`` ``[K]`` (the same speed): each word at
    or below the ceiling, and "unchanged" while the word in force is at or below it; every word where the ceiling is NaN
    (no window, or not on the final: module docstring)."""
    ceilings = np.asarray(ceilings_mps, dtype=np.float64)[:, None]
    word_mps = _word_mps(words, n_candidates)
    targets = np.where(np.isnan(word_mps), np.asarray(in_force_mps, dtype=np.float64)[:, None], word_mps[None, :])
    return np.isnan(ceilings) | ~(targets > ceilings)


def ceiling_binds(before: InForce | None, finals: Sequence[Final], e_m: float, n_m: float) -> bool:
    """Whether the ceiling binds an aircraft at ``(e_m, n_m)`` whose words in force before its row are ``before``
    (None: its first step) under its airport's ``finals`` (module docstring): out of a go-around and inside the region
    of the final of its runway in force."""
    return (before is not None and not before.go_around
            and bool(finals[before.runway].inside(np.array(e_m), np.array(n_m))))


def with_silent_rows(ceiling: np.ndarray, caller: np.ndarray) -> np.ndarray:
    """The ceiling's mask ``ceiling`` joined to the caller's speed mask ``caller`` (both ``[K, words]``): a row the
    caller holds to "unchanged" alone (a silent aircraft's) keeps "unchanged" (module docstring)."""
    ceiling = ceiling.copy()
    ceiling[~caller[:, 1:].any(axis=1), 0] = True
    return ceiling & caller


def target_bounds(floors_mps: np.ndarray, ceilings_mps: np.ndarray, caller: np.ndarray | None) -> np.ndarray:
    """``[K, 2]`` the speed bounds rule 107 gives the speaker: each aircraft's floor and ceiling (``[K]`` each, NaN where
    one does not bind), both NaN on a row the caller's speed mask ``caller`` (``[K, words]``, None: none) holds to
    "unchanged" alone — a silent aircraft keeps its speed target, as `with_silent_rows` keeps its word under rule 106."""
    bounds = np.column_stack((floors_mps, ceilings_mps))
    if caller is None:
        return bounds
    return np.where(~caller[:, 1:].any(axis=1)[:, None], np.nan, bounds)


def bounded_speed_word(word: int, floor_mps: float, ceiling_mps: float, words: Words) -> int:
    """The speed word ``word`` held within the floor (the window's lower edge ``floor_mps``, the margin added as
    `speed_floor_checks` adds it) and the ceiling ``ceiling_mps`` (both in the words' own speed; NaN: no bound): ``word``
    itself where both permit it, else the permitted word nearest it — the masks' own tests, so the labels keep
    exactly what generation permits (the closed-loop labelling, `autopilot.closed_loop`, THE SPEED BOUNDS). Refused
    when no word is permitted."""
    permitted = (speed_floor_checks(np.array([floor_mps]), words, 1)[0]
                 & speed_ceiling_checks(np.array([ceiling_mps]), np.array([math.nan]), words, 1)[0])
    places = column_words(SPEED, words, 1)
    speeds = [k for k in places[permitted] if k != UNCHANGED]
    if not speeds:
        raise ValueError(f"no speed word between the floor {floor_mps:.1f} m/s and the ceiling {ceiling_mps:.1f} m/s")
    if word in speeds:
        return word
    return int(min(speeds, key=lambda k: abs(words.speed_mps(int(k)) - words.speed_mps(word))))


def bounded_speed_value(value_mps: float, floor_mps: float, ceiling_mps: float, words: Words) -> tuple[int, float]:
    """The speed word, class and position, that says the speed ``value_mps`` within the floor (``floor_mps`` plus
    `SPEED_FLOOR_MARGIN_MPS`) and the ceiling (``ceiling_mps``; NaN where none binds: off the final) — the closed-loop
    labelling's (THE SPEED BOUNDS). The class is `bounded_speed_word` of the class holding the value (the user,
    2026-12-04):
    - off the final the position is the value's in the class's band (at its nearer edge where the class was moved),
      as the data has it, kept at or above the floor plus its margin (rule 107's part, `speed_target_part`: the user,
      2026-12-07 — the data's position left 655 of 179,553 select rows at 8 s off the final below it, by 0.45 m/s
      median, 2.29 m/s at most, which the speaker could not say);
    - on the final (the ceiling binds) the speed said is the middle of the window [floor, ceiling], whatever the data
      (the speed at the threshold is the evaluation's window, and a label as steady as possible is best — not the data
      held at an edge: the data held at the floor's margin left the 2 s closed loop's airspeed 0.1–1.5 m/s under the
      window at the threshold in 325 of 461 select flights), its position kept inside the bounds.
    So a label's speed lies where rule 107 lets the speaker say it. Refused when the bounds leave no class."""
    if math.isnan(ceiling_mps):
        index = bounded_speed_word(words.word_of_value(SPEED, value_mps)[0], floor_mps, ceiling_mps, words)
        low, high = speed_target_part(np.array([index]), np.array([floor_mps]), np.array([math.nan]), words)
        return index, min(max(words.band_position(SPEED, index, value_mps), float(low[0])), float(high[0]))
    if math.isnan(floor_mps):
        raise ValueError("on the final the speed window has a floor: its middle is said")
    low = floor_mps + SPEED_FLOOR_MARGIN_MPS
    if low > ceiling_mps:
        raise ValueError(f"no speed between the floor {floor_mps:.1f} m/s and the ceiling {ceiling_mps:.1f} m/s")
    held = (floor_mps + ceiling_mps) / 2
    index = bounded_speed_word(words.word_of_value(SPEED, held)[0], floor_mps, ceiling_mps, words)
    lower, width = float(words.lower[SPEED][index]), float(words.width[SPEED][index])
    inside = (min(max((low - lower) / width, 0.0), 1.0), min(max((ceiling_mps - lower) / width, 0.0), 1.0))
    return index, min(max(words.band_position(SPEED, index, held), inside[0]), inside[1])


def speed_target_part(classes: np.ndarray, floors_mps: np.ndarray, ceilings_mps: np.ndarray,
                      words: Words) -> tuple[np.ndarray, np.ndarray]:
    """``([K] low, [K] high)``: the part of the band of each speed class ``classes`` ``[K]`` whose target lies at or
    above the floor plus `SPEED_FLOOR_MARGIN_MPS` and at or below the ceiling (``floors_mps``, ``ceilings_mps`` ``[K]``,
    in the words' own speed; NaN: that bound does not bind), in positions [0, 1] (rule 107, module docstring). A part
    the bounds leave empty is the band's point nearest them (the floor's edge where both bind: the classes rule 101
    permits lie at or above it)."""
    lower, width = words.lower[SPEED][classes], words.width[SPEED][classes]
    low = np.clip(np.nan_to_num((np.asarray(floors_mps) + SPEED_FLOOR_MARGIN_MPS - lower) / width, nan=0.0), 0.0, 1.0)
    high = np.clip(np.nan_to_num((np.asarray(ceilings_mps) - lower) / width, nan=1.0), 0.0, 1.0)
    return low, np.maximum(high, low)


def _word_mps(words: Words, n_candidates: int) -> np.ndarray:
    """Each speed word's target in `grammar.column_words` order: NaN for "unchanged" (place 0)."""
    return np.array([math.nan if w == UNCHANGED else words.speed_mps(int(w))
                     for w in column_words(SPEED, words, n_candidates)])
