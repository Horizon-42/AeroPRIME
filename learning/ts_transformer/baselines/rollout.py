"""A baseline rolled forward from a flight's start (the user, 2026-11-06).

A rolled flight starts where the two-tier model's free generation starts it: at its first predicted step, a row of its
track with ``history_rows`` observed rows up to it (the prior's 16 s observation). Each step the model predicts
``future_rows`` rows from the flight's last ``history_rows`` rows; the predicted rows are appended, and the next step's
history is again the last ``history_rows`` rows, so after the first step it holds predicted rows. The flight is rolled
until it has ``rows`` predicted rows (its time limit, the caller's).

The other aircraft (MAIFormer) are the recorded traffic: at each step's anchor time τ, the members are the split's
other flights at the same airport with ``history_rows`` observed rows up to τ (`scenes.py`'s membership: by the past
only), each with its observed rows. They are never rolled, and none of their rows after τ is read. The single-aircraft
models read the flight alone.

Torch is used for the model only; the positions are metres in `config.VARIATES` order, put into the model's frame
(`frame.py`; the runway frame: each aircraft's landed runway, `PositionTracks.runways`) at each step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from ts_transformer.baselines.config import BaselineConfig
from ts_transformer.baselines.frame import decode, encode
from ts_transformer.baselines.tracks import PositionTracks


@dataclass(frozen=True)
class Subject:
    """One flight to roll: ``flight`` its index in the tracks, ``start_row`` the row of its first predicted step in its
    track, ``rows`` the predicted rows wanted."""

    flight: int
    start_row: int
    rows: int


@dataclass(frozen=True)
class Traffic:
    """Every row of every flight of a split, keyed by (airport, UTC second) for the members of a scene at a time."""

    keys: np.ndarray        # [R] int64, sorted: airport index << 40 | UTC second
    flight: np.ndarray      # [R] int64
    row: np.ndarray         # [R] int64, the row in its flight
    airport_codes: tuple[str, ...]

    @classmethod
    def of(cls, tracks: PositionTracks) -> Traffic:
        counts = tracks.row_counts
        codes = tuple(sorted(set(tracks.airports)))
        airport_of = np.array([codes.index(a) for a in tracks.airports], dtype=np.int64)
        flight = np.repeat(np.arange(tracks.n_flights, dtype=np.int64), counts)
        row = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(tracks.offsets[:-1], counts)
        utc = tracks.first_row_utc_s[flight] + np.round(row * tracks.step_s).astype(np.int64)
        keys = airport_of[flight] << 40 | utc          # UTC seconds stay far below 2**40
        order = np.argsort(keys, kind="stable")
        return cls(keys[order], flight[order], row[order], codes)

    def members(self, airport: str, utc_s: int, history_rows: int, without: int) -> tuple[np.ndarray, np.ndarray]:
        """The flights in the air at ``airport`` at ``utc_s`` with ``history_rows`` rows up to it, but ``without``, and
        the row of ``utc_s`` in each."""
        key = self.airport_codes.index(airport) << 40 | int(utc_s)
        lo, hi = np.searchsorted(self.keys, [key, key + 1])
        flight, row = self.flight[lo:hi], self.row[lo:hi]
        keep = (row >= history_rows - 1) & (flight != without)
        return flight[keep], row[keep]


def _history(tracks: PositionTracks, flight: int, row: int, history_rows: int) -> np.ndarray:
    start = int(tracks.offsets[flight]) + row
    return tracks.positions[start - history_rows + 1: start + 1]


@torch.no_grad()
def roll(model: nn.Module, config: BaselineConfig, tracks: PositionTracks,
         subjects: Sequence[Subject], *, traffic: Traffic | None, device: torch.device,
         batch_flights: int = 256) -> list[np.ndarray]:
    """Each subject's predicted rows ``[rows, 3]`` (metres), in the order of ``subjects`` (module docstring).

    ``traffic`` is the split's recorded traffic for MAIFormer, None for a single-aircraft model. Refused: a subject
    without ``history_rows`` observed rows up to its start, or a model and traffic that do not belong together."""
    if (traffic is None) == config.reads_scene:
        raise ValueError(f"{config.model}: the recorded traffic is read by MAIFormer, and only by it")
    h, s = config.history_rows, config.future_rows
    for subject in subjects:
        if subject.start_row < h - 1 or subject.start_row >= tracks.row_counts[subject.flight] or subject.rows < 1:
            raise ValueError(f"{tracks.dataset_ids[subject.flight]}: no {h} observed rows up to row "
                             f"{subject.start_row}, or no row to predict")
    model.eval()
    step_s = round(s * tracks.step_s)
    out: list[np.ndarray] = []
    for first in range(0, len(subjects), batch_flights):
        part = subjects[first: first + batch_flights]
        flown = [list(_history(tracks, p.flight, p.start_row, h)) for p in part]
        starts_utc = [int(tracks.first_row_utc_s[p.flight]) + round(p.start_row * tracks.step_s) for p in part]
        steps = [-(-p.rows // s) for p in part]
        for k in range(max(steps)):
            active = [j for j, n in enumerate(steps) if n > k]
            scenes, scene_flights = [], []
            for j in active:
                own = np.asarray(flown[j][-h:], dtype=np.float64)
                p = part[j]
                if traffic is None:
                    scenes.append([own])
                    scene_flights.append([p.flight])
                    continue
                flights, rows = traffic.members(tracks.airports[p.flight], starts_utc[j] + k * step_s, h, p.flight)
                scenes.append([own, *(_history(tracks, f, r, h) for f, r in zip(flights.tolist(), rows.tolist()))])
                scene_flights.append([p.flight, *flights.tolist()])
            n_max = max(len(scene) for scene in scenes)
            history_m = np.zeros((len(scenes), n_max, h, 3), dtype=np.float64)
            runways = np.zeros((len(scenes), n_max, tracks.runways.shape[1]), dtype=np.float64)
            mask = np.zeros((len(scenes), n_max), dtype=bool)
            for b, (scene, of) in enumerate(zip(scenes, scene_flights)):
                history_m[b, : len(scene)] = np.stack(scene)
                runways[b, : len(scene)] = tracks.runways[of]
                mask[b, : len(scene)] = True
            history, _ = encode(history_m, None, mask, runways, frame=config.frame, scene=config.reads_scene)
            predicted = model(torch.from_numpy(history).to(device), torch.from_numpy(mask).to(device))
            metres = decode(predicted.double().cpu().numpy(), history_m, runways, frame=config.frame)[:, 0]  # [B, s, 3]
            for b, j in enumerate(active):
                flown[j].extend(metres[b])
        out += [np.asarray(f[h:], dtype=np.float64)[: p.rows] for f, p in zip(flown, part)]
    return out
