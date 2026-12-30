"""Fit, select and store one baseline. The same loop trains all three models.

- Loss: the mean squared error of the future displacements in the relative frame (`frame.py`, km), averaged over the
  scored members of a batch (each counts once, whatever its scene size).
- Optimiser: Adam; the learning rate × ``lr_step_factor`` every ``lr_step_epochs`` epochs (the paper's schedule).
- Each epoch trains one phase of the anchor stride (`SceneIndex.phase`), in a shuffled scene order.
- After each epoch the select split's loss is read on every 2 s anchor: the same mean squared error, one
  step of 8 rows from the observed history. The epoch with the lowest select loss is kept. The run stops after
  ``patience_epochs`` epochs without a lower one, or at ``max_epochs``. The select loss is the training objective, not
  an evaluation: a baseline is evaluated by its rollout to the threshold, judged by the evaluation package
  (`experiments/baseline_evaluate.py`).

The val split is not read here (`experiments/baseline_evaluate.py` reads it once).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from ts_transformer.baselines.batches import SceneBatch, SceneBatcher
from ts_transformer.baselines.config import BaselineConfig
from ts_transformer.baselines.models import build_model, parameter_count
from ts_transformer.baselines.frame import frame_record
from ts_transformer.baselines.scenes import SceneIndex, build_scenes
from ts_transformer.baselines.tracks import PositionTracks

#: v3 (2026-11-06): the relative frame (`frame.py`); v2 read the airport frame through a z-score of the train rows.
CHECKPOINT_SCHEMA = "ts-baseline-checkpoint-v3"


@dataclass
class SplitData:
    """One split's tracks, scenes and batcher."""

    tracks: PositionTracks
    index: SceneIndex
    batcher: SceneBatcher

    @classmethod
    def build(cls, tracks: PositionTracks, config: BaselineConfig) -> SplitData:
        if abs(tracks.step_s - config.step_s) > 1e-9:
            raise ValueError(f"tracks are on a {tracks.step_s} s grid, the config on {config.step_s} s")
        index = build_scenes(tracks, config.history_rows, config.future_rows)
        if index.n_scenes == 0:
            raise ValueError("no scene: no flight covers a whole window")
        return cls(tracks, index, SceneBatcher(tracks, index, config.history_rows, config.future_rows,
                                               frame=config.frame, scene=config.reads_scene))

    def for_model(self, config: BaselineConfig) -> SplitData:
        """The same tracks and scenes, batched in the frame of ``config``'s model (`frame.encode`)."""
        return SplitData(self.tracks, self.index, SceneBatcher(self.tracks, self.index, config.history_rows,
                                                               config.future_rows, frame=config.frame,
                                                               scene=config.reads_scene))


def resolve_device(spec: str) -> torch.device:
    """``"auto"`` is cuda when available, else cpu; any other value is passed to torch."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def masked_mse(predicted: torch.Tensor, observed: torch.Tensor, score_mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the scored members' rows and variates."""
    return ((predicted - observed) ** 2)[score_mask].mean()


@torch.no_grad()
def select_loss(model: nn.Module, data: SplitData, config: BaselineConfig, device: torch.device) -> float:
    """`masked_mse` over every scene of ``data``: the mean over every scored member's rows and variates, each scored
    member counted once (the batches' means weighted by their scored members)."""
    model.eval()
    total, members = 0.0, 0
    for batch in data.batcher.batches(np.arange(data.index.n_scenes), config.batch_scenes):
        batch = batch.to(device)
        n = int(batch.score_mask.sum())
        total += float(masked_mse(model(batch.history, batch.member_mask), batch.future, batch.score_mask)) * n
        members += n
    return total / members


def largest_batch_scenes(index: SceneIndex, batch_scenes: int) -> np.ndarray:
    """The ``batch_scenes`` scenes with the most members: the costliest batch a run can draw."""
    return np.argsort(-index.member_counts, kind="stable")[:batch_scenes]


def measure_step(model: nn.Module, optimiser: torch.optim.Optimizer, batch: SceneBatch,
                 device: torch.device) -> dict[str, float]:
    """One training step on ``batch``: its time and, on CUDA, the peak memory it allocated.

    The step changes the weights; the caller uses a model it throws away or accepts one extra step."""
    model.train()
    batch = batch.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    loss = masked_mse(model(batch.history, batch.member_mask), batch.future, batch.score_mask)
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    out = {"seconds": time.perf_counter() - start}
    if device.type == "cuda":
        out["peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    return out


def fit(config: BaselineConfig, train: SplitData, select: SplitData,
        device: torch.device, log: Callable[[str], None] = print) -> tuple[nn.Module, dict[str, Any]]:
    """Train ``config.model``; return the selected model and the run's record (epochs, selection, data counts)."""
    if any(data.batcher.scene != config.reads_scene or data.batcher.frame != config.frame for data in (train, select)):
        raise ValueError(f"{config.model}: the data are batched in another model's frame")
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = build_model(config).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    schedule = torch.optim.lr_scheduler.StepLR(optimiser, step_size=config.lr_step_epochs,
                                               gamma=config.lr_step_factor)
    log(f"{config.model}: {parameter_count(model):,} parameters on {device}")

    best = {"epoch": -1, "select_loss": float("inf"), "state": None}
    epochs: list[dict[str, Any]] = []
    for epoch in range(config.max_epochs):
        model.train()
        scenes = train.index.phase(config.stride_rows, epoch)
        scenes = scenes[rng.permutation(len(scenes))]
        loss_sum, agents, start = 0.0, 0, time.perf_counter()
        for batch in train.batcher.batches(scenes, config.batch_scenes):
            batch = batch.to(device)
            loss = masked_mse(model(batch.history, batch.member_mask), batch.future, batch.score_mask)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            n = int(batch.score_mask.sum())
            loss_sum += float(loss.detach()) * n
            agents += n
        lr = optimiser.param_groups[0]["lr"]
        schedule.step()
        train_seconds = time.perf_counter() - start

        scored = select_loss(model, select, config, device)
        row = {"epoch": epoch, "phase": epoch % config.stride_rows, "train_loss": loss_sum / agents,
               "train_agents": agents, "learning_rate": lr, "train_seconds": train_seconds, "select_loss": scored}
        epochs.append(row)
        improved = scored < best["select_loss"]
        if improved:
            best = {"epoch": epoch, "select_loss": scored, "state": copy.deepcopy(model.state_dict())}
        log(f"epoch {epoch:3d}  loss {row['train_loss']:.6f}  select loss {scored:.6f}  "
            f"{train_seconds:6.1f} s{'  *' if improved else ''}")
        if epoch - best["epoch"] >= config.patience_epochs:
            log(f"stop: no lower select loss for {config.patience_epochs} epochs")
            break

    model.load_state_dict(best["state"])
    record = {
        "parameters": parameter_count(model),
        "selected_epoch": best["epoch"],
        "select_loss": best["select_loss"],
        "epochs": epochs,
        "data": {"train": train.index.summary(), "select": select.index.summary()},
    }
    return model, record


def save_checkpoint(path: Path, config: BaselineConfig, model: nn.Module, record: dict[str, Any],
                    data_identity: dict[str, Any]) -> None:
    torch.save({"schema": CHECKPOINT_SCHEMA, "config": config.to_dict(), "frame": frame_record(config.frame),
                "state_dict": model.state_dict(), "record": record, "data_identity": data_identity}, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[BaselineConfig, nn.Module, dict[str, Any]]:
    """The stored model, in evaluation mode; the payload is returned for its record and data identity."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError(f"{path} is not a {CHECKPOINT_SCHEMA} file")
    config = BaselineConfig.from_dict(payload["config"])
    if payload["frame"] != frame_record(config.frame):
        raise ValueError(f"{path} was trained in the frame {payload['frame']}, not {frame_record(config.frame)}")
    model = build_model(config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return config, model, payload
