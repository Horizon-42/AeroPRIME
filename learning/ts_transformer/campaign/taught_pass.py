"""The taught pass of a stage C round (`Settings.teach_lr`; the user 2026-12-28): after the round's GRPO pass, the landed
sentences of its hard windows are teacher-forced. A shared module, not a runner.

- **The windows**: those given added runs (`Settings.failed_extra_draws`, ``failed_extra_landed``) that landed in some
  run, read from the round's groups files (`post.branches.taught_sentences`).
- **The loss**: `post.loss.taught_step`; every window has the same weight. The pull is the campaign's (its
  ``kl_weight`` and its KL reference).
- **The updates**: `Settings.update_groups` windows each, in an order of the pass's own numbers; the last may hold
  fewer. The gradient is clipped to ``clip_norm``.
- **The optimizer**: a new AdamW each round at ``teach_lr`` for every parameter, under the campaign's weight decay and
  decay scope. It keeps nothing between rounds, so the checkpoint has no new part and a resume is exact.

Design: training.md §5 (the taught pass).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from ts_transformer.campaign.round_pass import file_number, pass_orders
from ts_transformer.campaign.round_settings import Settings
from ts_transformer.post.branches import Group, taught_samples, taught_sentences
from ts_transformer.post.loss import Samples, clipped_step, taught_step
from ts_transformer.prior.model import Prior
from ts_transformer.prior.train import decay_groups


def taught_windows(directory: Path, settings: Settings, rng: np.random.Generator) -> Iterator[Samples]:
    """Each taught window of the round's groups files as its samples, on the CPU: the files in an order drawn by
    ``rng``, the groups of a file too."""
    files = sorted(directory.glob("groups_*.pt"), key=file_number)
    for f in rng.permutation(len(files)):
        groups: list[Group] = torch.load(files[int(f)], weights_only=False)
        for g in rng.permutation(len(groups)):
            sentences = taught_sentences(groups[int(g)], settings.continuations)
            if sentences:
                yield taught_samples(sentences, groups[int(g)].branch, torch.device("cpu"))


def taught_pass(model: Prior, reference: Prior, directory: Path, settings: Settings, rng: np.random.Generator
                ) -> dict[str, Any]:
    """The taught pass over the groups files of ``directory`` (module docstring), the pull toward ``reference``. ``rng``:
    the round's pass numbers; this pass takes the ones after its GRPO passes' (`pass_orders`). Its record: the windows,
    the sentences, the updates and, with an update, the means of the negative log-probability and of the pull a row, the
    gradient's norm before the clip (mean and largest) and the share of the updates clipped."""
    optimizer = torch.optim.AdamW(decay_groups(model, [{"params": list(model.parameters())}], settings.decay_scope),
                                  lr=settings.teach_lr, weight_decay=settings.weight_decay)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    counts = {"windows": 0, "sentences": 0}
    updates: list[tuple[float, float, float, bool]] = []

    def update(windows: list[Samples]) -> None:
        optimizer.zero_grad(set_to_none=True)
        nll, kl = taught_step(model, reference, windows, settings.kl_weight)
        norm, clipped = clipped_step(optimizer, parameters, settings.clip_norm)
        updates.append((float(nll), float(kl), float(norm), clipped))
        counts["windows"] += len(windows)
        counts["sentences"] += sum(len(w.counted) for w in windows)

    held: list[Samples] = []
    for window in taught_windows(directory, settings, pass_orders(rng, settings.epochs + 1)[-1]):
        held.append(window)
        if len(held) == settings.update_groups:
            update(held)
            held = []
    if held:
        update(held)
    if not updates:
        return {**counts, "updates": 0}
    nll, kl, norms, clipped = (np.array(column, dtype=np.float64) for column in zip(*updates))
    return {**counts, "updates": len(updates), "nll": float(nll.mean()), "kl": float(kl.mean()),
            "grad_norm_mean": float(norms.mean()), "grad_norm_max": float(norms.max()),
            "grad_clipped_share": float(clipped.mean())}
