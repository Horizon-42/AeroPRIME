"""Scenes as padded tensors.

A batch holds ``B`` scenes padded to the largest member count ``N`` among them (`scenes.py`).

- ``member_mask[b, i]``: a real member. The models read members only; padded slots carry zeros.
- ``score_mask[b, i]``: a member with a whole future. The loss reads these only. A context-only member's
  future rows past the end of its track are zeros, and nothing reads them.

The values are the frame's (`frame.py`): the history, the future as displacements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

from ts_transformer.baselines.frame import encode
from ts_transformer.baselines.scenes import SceneIndex
from ts_transformer.baselines.tracks import PositionTracks


@dataclass(frozen=True)
class SceneBatch:
    history: torch.Tensor      # [B, N, history_rows, 3] the frame's inputs, the anchor last
    future: torch.Tensor       # [B, N, future_rows, 3] the frame's displacements after the anchor
    member_mask: torch.Tensor  # [B, N] bool, the model's input mask
    score_mask: torch.Tensor   # [B, N] bool, the loss's mask; a subset of member_mask
    airport: torch.Tensor      # [B] int, index into SceneIndex.airport_codes

    def to(self, device: torch.device) -> SceneBatch:
        return SceneBatch(*(t.to(device, non_blocking=True) for t in
                            (self.history, self.future, self.member_mask, self.score_mask, self.airport)))


class SceneBatcher:
    """Builds `SceneBatch`es from one split's tracks and scenes in ``frame`` (`frame.encode`; ``scene``: one origin a
    scene in the relative frame)."""

    def __init__(self, tracks: PositionTracks, index: SceneIndex, history_rows: int, future_rows: int, *, frame: str,
                 scene: bool):
        self.index = index
        self.frame = frame
        self._runways = tracks.runways
        self.history_rows = history_rows
        self.future_rows = future_rows
        self.scene = scene
        self._positions = tracks.positions
        self._flight_start = tracks.offsets[:-1]
        self._flight_last = tracks.offsets[1:] - 1
        # Row offsets of a window relative to its anchor: −(history_rows − 1) … future_rows.
        self._window = np.arange(-(history_rows - 1), future_rows + 1, dtype=np.int64)

    def batch(self, scenes: np.ndarray) -> SceneBatch:
        """The scenes ``scenes`` (indices into the index), in that order."""
        index = self.index
        counts = index.member_counts[scenes]
        n_max = int(counts.max())
        members = np.concatenate([np.arange(index.scene_offsets[s], index.scene_offsets[s + 1]) for s in scenes])
        flights = index.member_flight[members]
        rows = (self._flight_start[flights] + index.member_anchor_row[members])[:, None] + self._window[None, :]
        # A context-only member's window runs past its last row: read the last row there, then zero it.
        past_end = rows > self._flight_last[flights][:, None]
        windows = self._positions[np.where(past_end, self._flight_last[flights][:, None], rows)]   # [M, h + s, 3]

        # Scatter the members into the padded [B, N] layout.
        slot = np.arange(len(members)) - np.repeat(np.cumsum(counts) - counts, counts)
        scene_of = np.repeat(np.arange(len(scenes)), counts)
        padded = np.zeros((len(scenes), n_max, *windows.shape[1:]), dtype=np.float64)
        padded[scene_of, slot] = windows
        runways = np.zeros((len(scenes), n_max, self._runways.shape[1]), dtype=np.float64)
        runways[scene_of, slot] = self._runways[flights]
        outside = np.zeros((len(scenes), n_max, windows.shape[1]), dtype=bool)
        outside[scene_of, slot] = past_end
        member_mask = np.zeros((len(scenes), n_max), dtype=bool)
        member_mask[scene_of, slot] = True
        score_mask = np.zeros((len(scenes), n_max), dtype=bool)
        score_mask[scene_of, slot] = index.member_scored[members]

        h = self.history_rows
        history, future = encode(padded[:, :, :h], padded[:, :, h:], member_mask, runways, frame=self.frame,
                                 scene=self.scene)
        future[outside[:, :, h:]] = 0.0
        return SceneBatch(
            history=torch.from_numpy(history),
            future=torch.from_numpy(future),
            member_mask=torch.from_numpy(member_mask),
            score_mask=torch.from_numpy(score_mask),
            airport=torch.from_numpy(index.scene_airport[scenes].astype(np.int64)),
        )

    def batches(self, scenes: np.ndarray, batch_scenes: int) -> Iterator[SceneBatch]:
        """``scenes`` in consecutive groups of ``batch_scenes``."""
        for start in range(0, len(scenes), batch_scenes):
            yield self.batch(scenes[start: start + batch_scenes])
