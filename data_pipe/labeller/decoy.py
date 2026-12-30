"""The decoy runway (design notes/two_tier4_offset_handover.zh.md §3b): a share of the flights is first told a runway
other than the one it lands on, and switched to its own before it joins the final. The flight flown is the same; the
sentence says a change of runway, so that a speaker learns to say one.

1. WHO. A flight with no go-around, with a runway in use (2) and a window to switch in (3); of those, the share
   `VocabularySpec.decoy_share`, by a draw seeded with the flight's `flight_key` (the same flight reads the same way
   every time). The reason a flight takes none is counted (`REASONS`).
2. THE RUNWAYS IN USE. The runways other arrivals of the airport landed on within `decoy_window_s` of the flight's
   landing (the harvest's arrivals roster, `data_roots.arrival_manifest_path`; a roster record's runway and landing
   time), but the flight's own, a runway that is no candidate, and one whose course is more than
   `decoy_direction_limit_deg` from the flight's own runway's (the other direction of operation). One of them is drawn,
   each alike. They are written once per artefact (`labeller.decoy_roster`, by `instruction_spec` beside the spec), so
   every reader of the artefact (the labelling, the replay, its conformance) reads the same.
3. THE SWITCH. Its row is drawn, each alike, from `earliest_switch_row` (after the first predicted step on every Δ grid)
   to `decoy_margin_s` before the CUTOFF: the earliest of the landing approach's capture row, the row the first final
   descent is said at (`VerticalReading.final_descent_rows`) and the first row inside the own runway's final (`masks.procedure.Final.inside`, where the final speed ceiling
   binds, mask rule 106) — each read under the runway in force.
4. ONE SWITCH, to the runway landed on. Before it the heading words are read under the decoy's course (the labeller
   reads them under the runway in force at each row); without positions the switch says no heading word (the executor
   keeps its track); with positions the switch's row says the heading in the new runway's frame, as every row does
   (`labeller.steps`).
5. A decoy the sentence cannot say is dropped and the flight is labelled as without one, the reason counted: a flight
   inside the decoy's final before the switch (the decoy's procedure masks would bind), or a sentence the grammar
   refuses (`labeller.read`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from traffic_scene.grid import OBSERVATION_S
from vocabulary.airport import AirportGeometry
from vocabulary.spec import VocabularySpec

#: Why a flight takes no decoy, in the order they are tested (module docstring); `ADDED` where it takes one.
ADDED, GO_AROUND, NO_RUNWAY_IN_USE, NO_WINDOW, NOT_DRAWN = "added", "go-around", "no runway in use", "no window", \
    "not drawn"
ON_DECOY_FINAL = "inside the decoy's final"
#: A sentence the grammar refused with the decoy: this prefix and the grammar's reason.
REFUSED = "refused: "
REASONS = (ADDED, GO_AROUND, NO_RUNWAY_IN_USE, NO_WINDOW, NOT_DRAWN, ON_DECOY_FINAL)


def flight_key(dataset_id: str) -> str:
    """A labelled flight's `flight_key` (``<airport>:<flight_key>``)."""
    return dataset_id.split(":", 1)[1]


def earliest_switch_row(step_s: float) -> int:
    """The first 2 s row a switch may be said at: after the first predicted step on every Δ grid (a Δ divides the
    prior's observation of `OBSERVATION_S`, so the first Δ row is at most Δ − step after row 0, and the first
    predicted step `OBSERVATION_S` after it)."""
    return int(round((2.0 * OBSERVATION_S - step_s) / step_s)) + 1


@dataclass(frozen=True)
class Decoy:
    """A flight's decoy: the candidate said at row 0, and the row its own runway is said at."""

    runway: int
    row: int


def drawn(dataset_id: str) -> np.ndarray:
    """The flight's three draws in [0, 1) (take, runway, row), seeded with its `flight_key`."""
    seed = int.from_bytes(hashlib.sha256(flight_key(dataset_id).encode()).digest()[:8], "little")
    return np.random.default_rng(seed).random(3)


def place(dataset_id: str, runways: Sequence[int], go_around: bool, cutoff_row: int,
          spec: VocabularySpec) -> tuple[Decoy | None, str]:
    """The flight's decoy and the reason (module docstring items 1–3), from its runways in use, whether it has a
    go-around and its cutoff row."""
    take, which, where = drawn(dataset_id)
    first, last = earliest_switch_row(spec.step_s), cutoff_row - spec.rows_exact(spec.decoy_margin_s)
    if go_around:
        return None, GO_AROUND
    if not runways:
        return None, NO_RUNWAY_IN_USE
    if last < first:
        return None, NO_WINDOW
    if take >= spec.decoy_share:
        return None, NOT_DRAWN
    return Decoy(int(runways[int(which * len(runways))]), first + int(where * (last - first + 1))), ADDED


_FINALS: dict[str, tuple[Any, ...]] = {}


def finals_of(geometry: AirportGeometry) -> tuple[Any, ...]:
    """The airport's finals (`labeller.procedure.airport_finals`), read once a process."""
    if geometry.code not in _FINALS:
        from labeller.procedure import airport_finals
        _FINALS[geometry.code] = airport_finals(geometry)
    return _FINALS[geometry.code]


def first_inside(geometry: AirportGeometry, runway: int, e_m: np.ndarray, n_m: np.ndarray) -> int | None:
    """The first row inside the final of candidate ``runway`` (`Final.inside`), None where none is."""
    rows = np.flatnonzero(finals_of(geometry)[runway].inside(e_m, n_m))
    return int(rows[0]) if len(rows) else None


def decoy_record(decoy: Decoy | None, reason: str, before_threshold_m: np.ndarray, time_s: np.ndarray,
                 landing_s: float) -> dict[str, Any]:
    """The decoy as a reading's check records it: the reason, and an added one's runway, row, and the switch's
    distance before the threshold and time before the landing."""
    if decoy is None:
        return {"reason": reason}
    return {"reason": reason, "runway": decoy.runway, "row": decoy.row,
            "before_threshold_m": float(before_threshold_m[decoy.row]),
            "before_landing_s": float(landing_s - time_s[decoy.row])}
