"""Scenes: the aircraft of one airport at one anchor time. Torch-free.

Who is in a scene must depend on the past only. A flight is a MEMBER of the scene at anchor time τ when it has
``history_rows`` rows up to and including τ. A member is SCORED when it also has ``future_rows`` rows after τ.

- MAIFormer reads every member: the other aircraft it attends to are chosen by their history alone. If membership asked
  for a full future, the presence of a neighbour would tell the model that it still flies 120 s later (for example,
  that the aircraft ahead goes around instead of landing).
- The loss reads the scored members only. Their future rows are the targets.
- The single-aircraft models run on each member alone; only the scored members' outputs are read.

A scene exists when at least one member is scored. Two kinds of flight-anchors are not scored, and
`SceneIndex.summary` counts both:

- in the air at a scene's τ with fewer than ``history_rows`` rows: not a member (it has just entered the area);
- a member without a whole future: context only (it lands, or its track ends, inside the horizon).

The neighbours are the artefact's flights only: eligible arrivals that landed. Departures and other traffic are absent.

The index holds every anchor on the step grid. Training reads one phase of a coarser stride per epoch
(`SceneIndex.phase`); evaluation reads all anchors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ts_transformer.baselines.tracks import PositionTracks


@dataclass(frozen=True)
class SceneIndex:
    """Scenes in (airport, anchor time) order. The members of scene ``s`` are
    ``scene_offsets[s]:scene_offsets[s + 1]``: each one a flight, the row of its anchor and whether it is scored."""

    airport_codes: tuple[str, ...]
    scene_airport: np.ndarray       # [S] int32, index into airport_codes
    scene_anchor_utc_s: np.ndarray  # [S] int64
    scene_offsets: np.ndarray       # [S + 1] int64
    member_flight: np.ndarray       # [M] int32, index into the tracks
    member_anchor_row: np.ndarray   # [M] int32, the anchor's row in that flight
    member_scored: np.ndarray       # [M] bool, the member has a whole future
    step_s: float
    history_short_flight_anchors: int   # in the air at a scene's τ, too few rows for a history

    @property
    def n_scenes(self) -> int:
        return len(self.scene_airport)

    @property
    def member_counts(self) -> np.ndarray:
        return np.diff(self.scene_offsets)

    def phase(self, stride_rows: int, phase: int) -> np.ndarray:
        """The scenes whose anchor step number ``τ / step_s`` is ``phase`` modulo ``stride_rows``.

        The step number is the same for every airport, so a phase keeps whole scenes."""
        steps = np.round(self.scene_anchor_utc_s / self.step_s).astype(np.int64)
        return np.flatnonzero(steps % stride_rows == phase % stride_rows)

    def summary(self) -> dict[str, Any]:
        members = self.member_counts
        return {
            "scenes": int(self.n_scenes),
            "scored_agent_windows": int(self.member_scored.sum()),
            "context_only_members": int((~self.member_scored).sum()),
            "flights_scored": int(len(np.unique(self.member_flight[self.member_scored]))),
            "members_per_scene": {"mean": float(members.mean()) if len(members) else 0.0,
                                  "max": int(members.max()) if len(members) else 0},
            "history_short_flight_anchors_not_in_scenes": int(self.history_short_flight_anchors),
        }


def build_scenes(tracks: PositionTracks, history_rows: int, future_rows: int) -> SceneIndex:
    """Every scene of ``tracks``: one per airport and UTC anchor time with at least one scored member."""
    counts = tracks.row_counts
    airport_codes = tuple(sorted(set(tracks.airports)))
    airport_of = np.array([airport_codes.index(a) for a in tracks.airports], dtype=np.int32)
    step = tracks.step_s

    # Member rows k: history_rows − 1 ≤ k ≤ rows − 1. Scored rows: also k ≤ rows − 1 − future_rows.
    first_member = history_rows - 1
    member_counts = np.maximum(counts - first_member, 0)
    flight = np.repeat(np.arange(tracks.n_flights, dtype=np.int32), member_counts)
    starts = np.repeat(np.cumsum(member_counts) - member_counts, member_counts)
    anchor_row = (np.arange(len(flight)) - starts + first_member).astype(np.int32)
    scored = anchor_row <= counts[flight] - 1 - future_rows
    anchor_utc = tracks.first_row_utc_s[flight] + np.round(anchor_row * step).astype(np.int64)
    airport = airport_of[flight]

    order = np.lexsort((flight, anchor_utc, airport))
    flight, anchor_row, scored, anchor_utc, airport = (
        a[order] for a in (flight, anchor_row, scored, anchor_utc, airport))
    new_group = np.ones(len(flight), dtype=bool)
    new_group[1:] = (airport[1:] != airport[:-1]) | (anchor_utc[1:] != anchor_utc[:-1])
    group = np.cumsum(new_group) - 1

    # Keep the groups with a scored member.
    keep_group = np.zeros(int(group[-1]) + 1 if len(group) else 0, dtype=bool)
    keep_group[group[scored]] = True
    keep = keep_group[group]
    flight, anchor_row, scored, anchor_utc, airport = (
        a[keep] for a in (flight, anchor_row, scored, anchor_utc, airport))
    heads = np.flatnonzero(new_group[keep])

    return SceneIndex(
        airport_codes=airport_codes,
        scene_airport=airport[heads].astype(np.int32),
        scene_anchor_utc_s=anchor_utc[heads],
        scene_offsets=np.append(heads, len(flight)).astype(np.int64),
        member_flight=flight,
        member_anchor_row=anchor_row,
        member_scored=scored,
        step_s=step,
        history_short_flight_anchors=_flight_anchors_in_air(tracks, airport_of, anchor_utc, airport) - len(flight),
    )


def _flight_anchors_in_air(tracks: PositionTracks, airport_of: np.ndarray, member_utc: np.ndarray,
                           member_airport: np.ndarray) -> int:
    """Flight-anchors in the air at a scene's (airport, τ): every row of every flight at such a time and airport."""
    counts = tracks.row_counts
    flight = np.repeat(np.arange(tracks.n_flights), counts)
    row = np.arange(int(counts.sum())) - np.repeat(tracks.offsets[:-1], counts)
    row_utc = tracks.first_row_utc_s[flight] + np.round(row * tracks.step_s).astype(np.int64)
    # One int64 key per (airport, UTC second): UTC seconds stay far below 2**40.
    row_keys = airport_of[flight].astype(np.int64) << 40 | row_utc
    scene_keys = np.unique(member_airport.astype(np.int64) << 40 | member_utc)
    return int(np.isin(row_keys, scene_keys).sum())
