"""The baselines' frames. Torch-free. `BaselineConfig.frame` chooses one.

**relative** (the user, 2026-11-06: relative coordinates, as close to the two-tier model as is simple, and no runway).
No model reads an absolute horizontal position. The two-tier prior has none either (prior D5). In the airport frame's
east and north a model can learn where the training flights went: MAIFormer's select loss rose in every epoch from the
first (2026-11-06, ``maiformer_v24_20261106``: 6.4e-4 at epoch 0, 9.0e-3 at epoch 10).

- **Inputs.** East and north are taken relative to an origin:
  - a single-aircraft model: the aircraft's own last observed position;
  - MAIFormer: one origin for the scene, the mean of its members' last observed positions, so that the aircraft keep
    their places relative to each other.

  The height is the observed height MSL. It is not relative, because the height above the ground decides the descent.
  No runway and no airport value is read.
- **Outputs.** Each predicted row is the aircraft's displacement from its own last observed row, in all three variates.

**runway** (the user, 2026-11-07: a baseline that knows the runway; an ORACLE, because the landed runway is known only
after the flight, and the two-tier prior chooses its runway itself). Each aircraft is in the frame of its own LANDED
runway (`tracks.RUNWAY_FIELDS`):

- **Inputs.** Three variates: metres before the threshold along the runway's course (negative past it), metres right of
  the extended centreline, and the height above the threshold elevation. They are absolute in that frame: the position
  relative to the runway is the information the frame gives. A single-aircraft model whose variates are read one by one
  (PatchTST) gets it in each variate. MAIFormer's members are each in their own runway's frame.
- **Outputs.** Each predicted row is the aircraft's displacement from its own last observed row, in its runway frame;
  `decode` turns it back to east, north and height MSL.

**Scale.** Every value is divided by `POSITION_SCALE_M`, 1 km, the prior's scale of a distance (prior D204). It is one
scale for the three variates, so that the loss gives a metre of error the same weight in every direction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ts_transformer.baselines.config import FRAMES, VARIATES

#: The unit of every model value, metres.
POSITION_SCALE_M = 1000.0
_HORIZONTAL = slice(0, 2)
#: The rule each frame stores in a checkpoint (`frame_record`).
_RULES = {"relative": "relative-v1", "runway": "runway-v1"}


def frame_record(frame: str) -> dict[str, Any]:
    """The frame as a checkpoint stores it; a checkpoint with another frame is refused."""
    return {"variates": list(VARIATES), "position_scale_m": POSITION_SCALE_M, "rule": _RULES[frame]}


def _axes(runways: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unit vectors (east, north) along each runway's course and to its right, ``[..., 2]`` each."""
    course = np.radians(np.asarray(runways, dtype=np.float64)[..., 2])
    along = np.stack([np.sin(course), np.cos(course)], axis=-1)
    right = np.stack([np.cos(course), -np.sin(course)], axis=-1)
    return along, right


def to_runway(positions_m: np.ndarray, runways: np.ndarray) -> np.ndarray:
    """``positions_m`` ``[B, N, T, 3]`` (east, north, height MSL) in each aircraft's runway frame: before the
    threshold, right of the centreline, above the threshold elevation. ``runways`` is ``[B, N, 4]``
    (`tracks.RUNWAY_FIELDS`)."""
    runways = np.asarray(runways, dtype=np.float64)
    along, right = (a[:, :, None, :] for a in _axes(runways))
    offset = np.asarray(positions_m, dtype=np.float64)[..., _HORIZONTAL] - runways[:, :, None, :2]
    return np.stack([-(offset * along).sum(-1), (offset * right).sum(-1),
                     positions_m[..., 2] - runways[:, :, None, 3]], axis=-1)


def encode(history_m: np.ndarray, future_m: np.ndarray | None, member_mask: np.ndarray, runways: np.ndarray, *,
           frame: str, scene: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """The model values of a padded batch in ``frame`` (module docstring).

    ``history_m`` is ``[B, N, L, 3]`` and ``future_m`` is ``[B, N, S, 3]`` (or None) in metres. ``member_mask`` is
    ``[B, N]``; ``runways`` is ``[B, N, 4]``, each member's landed runway (`tracks.RUNWAY_FIELDS`; read by the runway
    frame only). ``scene`` is True for a model that reads the scene (one origin a scene in the relative frame). Padded
    slots are zero."""
    history_m = np.asarray(history_m, dtype=np.float64)
    member = np.asarray(member_mask, dtype=bool)
    if frame == "runway":
        history = to_runway(history_m, runways)
        future = None if future_m is None else to_runway(future_m, runways) - history[:, :, -1:, :]
    elif frame == "relative":
        last = history_m[:, :, -1, :]                                                    # [B, N, 3]
        if scene:
            counts = member.sum(axis=1, keepdims=True)
            if np.any(counts == 0):
                raise ValueError("a scene without a member")
            mean = (last[:, :, _HORIZONTAL] * member[..., None]).sum(axis=1, keepdims=True) / counts[..., None]
            origin = np.broadcast_to(mean, last[:, :, _HORIZONTAL].shape)
        else:
            origin = last[:, :, _HORIZONTAL]
        history = history_m.copy()
        history[..., _HORIZONTAL] -= origin[:, :, None, :]
        future = None if future_m is None else np.asarray(future_m, dtype=np.float64) - last[:, :, None, :]
    else:
        raise ValueError(f"frame must be one of {FRAMES}, not {frame!r}")
    history = np.where(member[:, :, None, None], history / POSITION_SCALE_M, 0.0).astype(np.float32)
    if future is None:
        return history, None
    return history, np.where(member[:, :, None, None], future / POSITION_SCALE_M, 0.0).astype(np.float32)


def decode(predicted: np.ndarray, history_m: np.ndarray, runways: np.ndarray, *, frame: str) -> np.ndarray:
    """The predicted rows ``[B, N, S, 3]`` in metres (east, north, height MSL): the model's displacements, in
    ``frame`` (the runway frame: of each member's runway ``runways`` ``[B, N, 4]``), added to each aircraft's last
    observed row of ``history_m`` ``[B, N, L, 3]``."""
    last = np.asarray(history_m, dtype=np.float64)[:, :, -1, None, :]
    moved = np.asarray(predicted, dtype=np.float64) * POSITION_SCALE_M
    if frame == "runway":
        along, right = (a[:, :, None, :] for a in _axes(runways))
        horizontal = -moved[..., 0:1] * along + moved[..., 1:2] * right
        moved = np.concatenate([horizontal, moved[..., 2:3]], axis=-1)
    elif frame != "relative":
        raise ValueError(f"frame must be one of {FRAMES}, not {frame!r}")
    return moved + last
