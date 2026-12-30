"""Measure what a baseline run costs at its formal size, before it runs: memory and time per epoch.

For each model on the real train and select scenes:

- the costliest training step (the ``batch_scenes`` scenes with the most members): its time and peak GPU memory;
- the mean time of ``--batches`` training steps on random batches of one epoch's phase, times the epoch's batch count;
- the mean time of ``--batches`` select batches without gradients, times the select batch count;
- the process's peak host memory (``ru_maxrss``) after the data are built.

It trains throw-away models only and writes one JSON file. It reads no val.

    python learning/run_ts.py baseline_profile --artefact outputs/learning/POOLED/instruction_language/v24_20261101 \\
        --out /tmp/baseline_profile.json
"""

from __future__ import annotations

import argparse
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch

from ts_transformer.baselines.config import MODELS, BaselineConfig
from ts_transformer.baselines.models import build_model, parameter_count
from ts_transformer.baselines.tracks import data_identity, load_tracks, runway_table
from ts_transformer.baselines.training import (
    SplitData, largest_batch_scenes, measure_step, resolve_device,
)
from labeller.artefact import labelled_flights, load_candidates
from io_utils import utc_now, write_json_atomic


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--artefact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new JSON file")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batches", type=int, default=20, help="timed batches per measurement")
    parser.add_argument("--batch-scenes", type=int, default=BaselineConfig.batch_scenes)
    return parser.parse_args(argv)


def _host_peak_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20   # ru_maxrss is KiB on Linux


@torch.no_grad()
def _eval_seconds(model: torch.nn.Module, data: SplitData, scenes: np.ndarray, device: torch.device) -> float:
    """One select batch: its build, its copy to the device and the forward pass."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    batch = data.batcher.batch(scenes).to(device)
    model(batch.history, batch.member_mask)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def profile_model(config: BaselineConfig, train: SplitData, select: SplitData, device: torch.device,
                  n_batches: int, rng: np.random.Generator) -> dict[str, float]:
    model = build_model(config).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    costliest = measure_step(model, optimiser, train.batcher.batch(
        largest_batch_scenes(train.index, config.batch_scenes)), device)

    phase = train.index.phase(config.stride_rows, 0)
    epoch_batches = math.ceil(len(phase) / config.batch_scenes)
    measure_step(model, optimiser, train.batcher.batch(phase[: config.batch_scenes]), device)   # warm-up
    steps = []
    for _ in range(n_batches):
        scenes = rng.choice(phase, size=min(config.batch_scenes, len(phase)), replace=False)
        build_start = time.perf_counter()
        batch = train.batcher.batch(scenes)
        build = time.perf_counter() - build_start
        steps.append(build + measure_step(model, optimiser, batch, device)["seconds"])

    select_batches = math.ceil(select.index.n_scenes / config.batch_scenes)
    evals = [_eval_seconds(model, select, rng.choice(select.index.n_scenes, size=min(
        config.batch_scenes, select.index.n_scenes), replace=False), device) for _ in range(n_batches)]

    epoch_train_s = float(np.mean(steps)) * epoch_batches
    epoch_select_s = float(np.mean(evals)) * select_batches
    out = {
        "parameters": parameter_count(model),
        "costliest_step_seconds": costliest["seconds"],
        "mean_step_seconds": float(np.mean(steps)),
        "train_batches_per_epoch": epoch_batches,
        "select_batches": select_batches,
        "epoch_train_seconds": epoch_train_s,
        "epoch_select_seconds": epoch_select_s,
        "epoch_seconds": epoch_train_s + epoch_select_s,
        "max_epochs_hours": (epoch_train_s + epoch_select_s) * config.max_epochs / 3600,
    }
    if device.type == "cuda":
        out["costliest_peak_gib"] = costliest["peak_gib"]
    del model, optimiser
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    device = resolve_device(args.device)
    base = BaselineConfig(model=args.models[0], batch_scenes=args.batch_scenes)
    started = time.perf_counter()
    kept = {split: labelled_flights(args.artefact, split) for split in ("train", "select")}
    runways = runway_table(load_candidates(args.artefact))
    train_tracks = load_tracks(args.artefact, "train", base.step_s, kept["train"], runways)
    train = SplitData.build(train_tracks, base)
    select = SplitData.build(load_tracks(args.artefact, "select", base.step_s, kept["select"], runways), base)
    data_seconds = time.perf_counter() - started
    print(f"data built in {data_seconds:.0f} s; host peak {_host_peak_gib():.2f} GiB")
    print(f"train {train.index.summary()}\nselect {select.index.summary()}")

    rng = np.random.default_rng(base.seed)
    models = {}
    for name in args.models:
        config = BaselineConfig(model=name, batch_scenes=args.batch_scenes)
        models[name] = profile_model(config, train.for_model(config), select.for_model(config), device,
                                     args.batches, rng)
        print(name, models[name], flush=True)
    write_json_atomic(args.out, {
        "schema": "ts-baseline-profile-v1", "written_utc": utc_now(), "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_threads": torch.get_num_threads(), "data_identity": data_identity(args.artefact, kept),
        "data_build_seconds": data_seconds, "host_peak_gib": _host_peak_gib(),
        "scenes": {"train": train.index.summary(), "select": select.index.summary()},
        "config": base.to_dict(), "models": models,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
