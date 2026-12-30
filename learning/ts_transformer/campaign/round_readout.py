"""The selection readout of a round (step 5 of a round in `campaign_train`): its traffic windows, each read with the same
random numbers in every round, and the outcomes counted by airport.

Design: post_training.md §2 (D113); multi_control.md §5 (D249).
"""

from __future__ import annotations


from collections import Counter
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ts_transformer.campaign.round_settings import BY_RULE, Context, Settings, batch_loop
from ts_transformer.campaign.round_speak import require_stage
from ts_transformer.campaign.window_result import WindowResult
from traffic_windows.scene import Window
from traffic_windows.judge import opens_inside_loss
from ts_transformer.prior.model import Prior

if TYPE_CHECKING:
    from ts_transformer.campaign.round_loop import Stage
    from ts_transformer.campaign.speaker_workers import Speakers


# ---- the selection readout
def readout_numbers(seed: int, place: int, draw: int = 0, member: int | None = None) -> np.random.Generator:
    """The random numbers of the selection readout's window ``place``: the same every round (the readout compares the
    rounds' models on the same windows and numbers). Draw 0 is the readout's; the ceiling readout (`campaign_ceiling`)
    reads each window again with draws 1, 2, …. ``member``: stage D's commanded aircraft of the window (its own
    numbers, `multi_readout.readout_numbers`); None: stage C's one aircraft. The one key scheme of both stages."""
    return np.random.default_rng([seed, 1 << 30, place, *(() if member is None else (member,)),
                                  *(() if draw == 0 else (draw,))])


def selection_windows(context: Context, settings: Settings, split: str = "select") -> list[Window]:
    """The selection readout's windows (module docstring, step 5): at most ``select_per_airport`` real windows of each
    airport of the select days (``split``; the val days for `campaign_validation`, drawn alike), drawn once with the seed
    from those that do not open inside a loss of separation."""
    rng = np.random.default_rng([settings.select_seed, 1 << 31])
    out = []
    for mine in readout_pool(context, split).values():
        out += [mine[int(i)] for i in sorted(rng.choice(len(mine), min(settings.select_per_airport, len(mine)),
                                                        replace=False))]
    return out


def readout_pool(context: Context, split: str) -> dict[str, list[Window]]:
    """Each airport's real windows of ``split`` that do not open inside a loss of separation, in airport order: what
    the readout's windows are drawn from."""
    windows, separations = context.splits[split]["windows"], context.separations
    return {code: [w for w in windows if w.scene.geometry.code == code
                   and not opens_inside_loss(w, separations[code], context.finals[code], context.words.spec.step_s)]
            for code in sorted(context.geometries)}


def selection_read(model: Prior, context: Context, windows: Sequence[Window], settings: Settings,
                   speakers: Speakers | None, *, stage: Stage, split: str, draw: int = 0
                   ) -> tuple[list[list[int]], list[Any]]:
    """The batches of the readout of ``windows`` (`selection_readout`; of any stage, ``settings`` its settings): their
    places and, for each, what ``stage``'s `Stage.read_batch` gives with the numbers of ``draw`` (0: the readout's; a
    later draw, the ceiling readout's), read here or by ``speakers`` (refused unless they run ``stage``) on the
    stage's devices of the readout (`Stage.readout_devices`; `BY_RULE` is refused by name without ``speakers``)."""
    require_stage(speakers, stage)
    devices = stage.readout_devices(settings)
    if devices == BY_RULE and speakers is None:
        raise ValueError("a readout by the rule (D249) is read by speaking workers on both devices, not here")
    places = stage.batches(windows, settings)
    read = (speakers.read(model, windows, places, split, draw, devices) if speakers is not None else
            [stage.read_batch(model, context, windows, p, settings, split, draw) for p in places])
    return places, read


def read_batch(model: Prior, context: Context, windows: Sequence[Window], places: Sequence[int], settings: Settings,
               split: str, draw: int = 0) -> list[WindowResult]:
    """A batch of the selection readout (the windows at ``places``): their first pass, each with its own numbers
    (`readout_numbers` of ``draw``), its ends, each with its margin shortfall under the campaign's
    ``shortfall_margin`` (none at 0; it changes no end)."""
    return batch_loop(model, context, split, [windows[p] for p in places],
                      shortfall_margin=settings.shortfall_margin).run(
        [readout_numbers(settings.select_seed, p, draw) for p in places])


def counted_ends(windows: Sequence[Window], places: Sequence[Sequence[int]], read: Sequence[Sequence[WindowResult]]
                 ) -> dict[str, Any]:
    """The selection readout's record: the ends of the batches at ``places`` (``read``, in batch order) by airport."""
    counted: dict[str, dict[str, Any]] = {}
    for batch, ends in zip(places, read, strict=True):
        for window, end in zip((windows[p] for p in batch), ends, strict=True):
            c = counted.setdefault(window.scene.geometry.code, {"windows": 0, "reward_sum": 0.0, "outcomes": Counter(),
                                                                "speed_mask_rows": 0, "faulty_steps": 0,
                                                                "losses_reading_fault": 0})
            c["windows"] += 1
            c["reward_sum"] += end.reward
            c["outcomes"][end.outcome] += 1
            c["speed_mask_rows"] += end.speed_mask_rows
            c["faulty_steps"] += end.faulty_steps
            c["losses_reading_fault"] += end.loss_reads_fault
    return {code: {**c, "outcomes": dict(c["outcomes"]), "reward_mean": c["reward_sum"] / c["windows"]}
            for code, c in sorted(counted.items())}
