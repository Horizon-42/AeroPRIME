"""Train one position-only baseline (PatchTST, iTransformer or MAIFormer) on an instruction artefact's train split.

Reads the train and select splits only (`baselines/`). Before the first epoch, one training step on the costliest
batch (the scenes with the most members) runs on the device; on CUDA the run refuses to start when that step's peak
memory does not fit in the free GPU memory with a 10 % margin.

Writes into a NEW directory: ``checkpoint.pt`` (the selected epoch), ``record.json`` (config, data identity, epochs,
the selected epoch's select loss, the preflight) and ``log.txt``.

    python learning/run_ts.py baseline_train --model maiformer \\
        --artefact outputs/learning/POOLED/instruction_language/v24_20261101 \\
        --out outputs/learning/POOLED/baselines/<name>
"""

from __future__ import annotations

import argparse
import time
from dataclasses import fields
from pathlib import Path

import torch

from ts_transformer.baselines.config import MODELS, BaselineConfig
from ts_transformer.baselines.frame import frame_record
from ts_transformer.baselines.models import build_model
from ts_transformer.baselines.tracks import data_identity, load_tracks, runway_table
from ts_transformer.baselines.training import (
    SplitData, fit, largest_batch_scenes, measure_step, resolve_device, save_checkpoint,
)
from labeller.artefact import labelled_flights, load_candidates
from io_utils import utc_now, write_json_atomic

#: The free GPU memory a run keeps beyond its measured peak.
GPU_MARGIN = 0.10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--artefact", type=Path, required=True, help="an instruction artefact directory")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--device", default="auto", help="auto (cuda when available), cpu or cuda[:i]")
    # Every other BaselineConfig field is a flag named after it.
    for field in fields(BaselineConfig):
        if field.name in ("model", "decoder_widths"):
            continue
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)
    return parser.parse_args(argv)


def preflight(config: BaselineConfig, train: SplitData, device: torch.device) -> dict[str, float]:
    """One step on the costliest batch with a throw-away model; refuses a CUDA run that would not fit."""
    model = build_model(config).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scenes = largest_batch_scenes(train.index, config.batch_scenes)
    result = measure_step(model, optimiser, train.batcher.batch(scenes), device)
    result["largest_scene_members"] = int(train.index.member_counts[scenes].max())
    del model, optimiser
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info(device)
        result["free_gib_after"] = free / 2**30
        if result["peak_gib"] > free / 2**30 * (1.0 - GPU_MARGIN):
            raise SystemExit(f"refused: the costliest batch needs {result['peak_gib']:.2f} GiB, "
                             f"{free / 2**30:.2f} GiB of GPU memory is free")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a baseline run writes a new directory")
    values = {f.name: getattr(args, f.name) for f in fields(BaselineConfig) if f.name not in ("model", "decoder_widths")}
    config = BaselineConfig(model=args.model, **values)
    device = resolve_device(args.device)

    started = time.perf_counter()
    kept = {split: labelled_flights(args.artefact, split) for split in ("train", "select")}
    runways = runway_table(load_candidates(args.artefact))
    train_tracks = load_tracks(args.artefact, "train", config.step_s, kept["train"], runways)
    train = SplitData.build(train_tracks, config)
    select = SplitData.build(load_tracks(args.artefact, "select", config.step_s, kept["select"], runways), config)

    # The directory is made only after the data have loaded, so a failed load leaves nothing that refuses a rerun.
    args.out.mkdir(parents=True)
    log_file = (args.out / "log.txt").open("a", encoding="utf-8")

    def log(line: str) -> None:
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"data: train {train.index.summary()}")
    log(f"data: select {select.index.summary()}")

    checked = preflight(config, train, device)
    log(f"preflight: {checked}")
    model, record = fit(config, train, select, device, log)

    identity = data_identity(args.artefact, kept)
    save_checkpoint(args.out / "checkpoint.pt", config, model, record, identity)
    write_json_atomic(args.out / "record.json", {
        "schema": "ts-baseline-record-v2", "written_utc": utc_now(), "config": config.to_dict(),
        "data_identity": identity, "frame": frame_record(config.frame), "preflight": checked,
        "device": str(device), "wall_seconds": time.perf_counter() - started, **record,
    })
    log(f"selected epoch {record['selected_epoch']}: select loss {record['select_loss']:.6f}")
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
