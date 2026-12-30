"""Which flights may be commanded in a traffic window (rule 1 of the window rules, architecture plan step 4).

The rule is decided first, from the data alone, before any window is built and before any method flies. A flight that
may not be commanded stays in its scene as traffic, replayed from its record. A flight that may be commanded is
offered to every method; a method that cannot fly it counts it as its own failure (the user, 2026-11-13).

A flight may not be commanded when one of these holds. They are read in this order, and the first one found is the
flight's reason:

1. **The labeller refused its track.** The refusal is one of `labeller.read.TRACK_REFUSALS`, which read the track
   alone. A refusal of `labeller.read.VOCABULARY_REFUSALS` (a word out of range, a rule of the grammar) is a limit of
   the vocabulary, not of the flight: such a flight may be commanded. A refusal in neither set is refused by name.
2. **Its track has an impossible step** (`impossible_step`). Two consecutive stored rows are further apart than an
   aircraft flies in one step: a climb or descent faster than `MAX_VERTICAL_RATE_MPS`, or a ground speed above
   `MAX_GROUND_SPEED_MPS`. Such a step is a fault of the reception (an altitude spike over several samples, a position
   jump) that the harvest's read-time altitude repair does not remove.
3. **Its airframe cannot be flown** (`flight_scenarios.scenario.airframe_refusal`, the rule the published observed
   baseline also applies). Its type is not identified (`NO_TYPE`), or no flight model flies the type (`NO_FLIGHT_MODEL`).

The artefact's signals hold only tracks of at least one window (120 s), so every flight's first predicted step (16 s
after its row 0 on the window's grid) lies inside its record: no rule here reads the length of a track.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from flight_scenarios.scenario import airframe_refusal
from labeller.artefact import labeller_refusals
from labeller.read import TRACK_REFUSALS, VOCABULARY_REFUSALS
from vocabulary.signals import FlightSignals

#: The fastest climb or descent between two stored rows, m/s (about 11 800 ft/min). A transport aircraft on approach
#: descends at most about 30 m/s; the fastest accepted flight of instruction artefact v24 (train and select, 99.9th
#: percentile) moves 30.7 m/s.
MAX_VERTICAL_RATE_MPS = 60.0
#: The highest ground speed between two stored rows, m/s: above every subsonic airliner's ground speed with a tail
#: wind. The fitted ground speed of the accepted flights of v24 is at most 185 m/s (99.9th percentile).
MAX_GROUND_SPEED_MPS = 400.0

#: The reason of a flight with an impossible step (rule 2).
IMPOSSIBLE_STEP = "impossible step"

def impossible_step(signals: FlightSignals) -> bool:
    """Whether two consecutive stored rows of the flight are further apart than an aircraft flies in one step
    (module docstring, rule 2)."""
    step_s = np.diff(np.asarray(signals.time_s, dtype=np.float64))
    horizontal = np.hypot(np.diff(signals.e_m), np.diff(signals.n_m)) / step_s
    vertical = np.abs(np.diff(signals.altitude_m)) / step_s
    return bool((horizontal > MAX_GROUND_SPEED_MPS).any() or (vertical > MAX_VERTICAL_RATE_MPS).any())


def not_commandable(signals: Sequence[FlightSignals], labeller_refusals: Mapping[str, str]) -> dict[str, str]:
    """The reason of each flight of ``signals`` that may not be commanded, by its key (module docstring); a flight that
    may be commanded is not in it. ``labeller_refusals``: the labeller's reason for each flight it refused, by key
    (`labeller.artefact.labeller_refusals`)."""
    outside = set(labeller_refusals) - {s.dataset_id for s in signals}
    if outside:
        raise ValueError(f"a labeller refusal names a flight outside the signals: {sorted(outside)[:3]}")
    unknown = set(labeller_refusals.values()) - TRACK_REFUSALS - VOCABULARY_REFUSALS
    if unknown:
        raise ValueError(f"labeller refusals of neither the track nor the vocabulary: {sorted(unknown)}")
    reasons = {}
    for flight in signals:
        refused = labeller_refusals.get(flight.dataset_id)          # None: the labeller read the flight
        if refused in TRACK_REFUSALS:
            reasons[flight.dataset_id] = refused
        elif impossible_step(flight):
            reasons[flight.dataset_id] = IMPOSSIBLE_STEP
        elif (why := airframe_refusal(flight.typecode)) is not None:
            reasons[flight.dataset_id] = why
    return reasons


def split_not_commandable(directory: Path, split: str, signals: Sequence[FlightSignals], *, whole: bool = True
                          ) -> dict[str, str]:
    """`not_commandable` of the split's ``signals`` (`labeller.artefact.load_signals`) of the instruction artefact
    ``directory``, with the labeller's refusals read from it (`labeller.artefact.labeller_refusals`). ``whole`` False:
    ``signals`` are some of the split's flights (a held scene's, `scene.Held`), the refusals of the others left out."""
    refusals = labeller_refusals(directory, split)
    if not whole:
        held = {s.dataset_id for s in signals}
        refusals = {key: why for key, why in refusals.items() if key in held}
    return not_commandable(signals, refusals)
