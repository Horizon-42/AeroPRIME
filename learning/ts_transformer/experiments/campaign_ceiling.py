"""The ceiling readout: how many select windows a model lands at all when it speaks each of them many times.

The readout reads select days only, never val. A campaign of stage C or D, by its format (`STAGES`): each stage's parts
(`ceiling.CeilingStage`), so that no logic is written twice for the two stages.

THE READ: each model of a campaign (``--models``: ``start``, the model the campaign starts from, or a round number, that
round's checkpoint) reads the traffic windows of the selection readout (the stage's `Stage.selection`) ``--draws``
times. Each draw is a first pass with no branch (`round_readout.selection_read`). Draw 0 uses the readout's own uniform
random numbers, so draw 0 of a round is that round's selection readout: the runner checks it against the round's
``round.json`` before the other draws, and refuses by name where it differs. Draw d uses its own random numbers
(`readout_numbers` of the stage with ``draw=d``). A row is one commanded aircraft of a window (stage C has one commanded
aircraft in a window, so the row is the window). For each row the runner keeps the outcome and the reward of every draw.

For each model, ``model_<model>.json`` (written when its draws end) gives, in all and by airport:

- of the rows, the share landed in at least one of the first n draws (n = 1, 2, 4, …, N);
- the mean of the best reward among the first n draws;
- the outcomes counted, the rows never landed, and the rows lost to separation in every draw;
- the share landed and lost to separation in the best draw of each window among its first n (`best_draws`: the draw
  with the most rows landed, the first of those). A policy that gave all its aircraft the instructions of one draw
  reaches this share; the share landed in at least one draw counts each aircraft at its own best draw. For stage C the
  two curves are the same.

``summary.json`` at the end gives the curve of each model and how the rows never landed overlap between the models.
Where a curve flattens, sampling the model reaches no more: this is a lower bound of the ceiling of the setting
(another policy might give instructions that sampling never draws). The readout applies no criterion.

No conformance check runs here (they run at the campaign's start, in the tests and by `conformance`). The runner
reads the recorded paths of the campaign as this checkout
reads them (`inputs_here`). It needs a clean tree unless ``--smoke``, and writes into a new directory.
``--temperature`` (D287) is the speakers' temperature of every draw (1, the default: the model's own distribution; away
from 1 draw 0 is not the round's readout and is not checked). ``--speak-workers`` reads the batches in worker processes (`Speakers.read`). The ends are the same as in one process,
and each batch runs on the device that the stage's readout uses (`Stage.readout_devices`). Stage C's is its speak
device: ``--device`` is refused unless it is the one the campaign's rounds recorded (``round.json`` ``speak_device``;
`ceiling.speak_device_refused`; another device can end a borderline window otherwise). Stage D's readout is read by
its rule (D249): its workers are sized from the campaign's profiles as the campaign's are (``--profile``, and
``--cpu-profile`` where the rule gives the CPU batches; `multi_process.profiled_speakers`), the fit in ``config.json``.

STAGE D's parts: a round's model (`multi_round.round_model`) or its start (`Stage.start`); each commanded aircraft its
own numbers of each run (`multi_readout.readout_numbers`); run 0 of a round checked against its ``round.json``
(`multi_readout.selection_summed`), all but its landing times (`multi_readout.TIMING_KEYS`: the ceiling reads none,
and a readout before `3b8a8551` holds them counted from another start). A row is a commanded aircraft of a window; of each window, its best run too
(`ceiling.best_draws`). Its files' format is `MULTI_CEILING_SCHEMA`, so that a reader of stage C's ceiling refuses them
by name.

    python learning/run_ts.py campaign_ceiling --campaign outputs/learning/POOLED/post/<campaign id> --models start 6 13 \\
        --draws 32 --out <a new directory> [--speak-workers 4]
    python learning/run_ts.py campaign_ceiling --campaign outputs/learning/POOLED/multi/<campaign id> --models start 47 \\
        --draws 8 --out <a new directory> --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile>

Design: outline.md (D85); vocabulary.md (D69); post_training.md (D104); multi_control.md (D146, D191, D212, D232, D235,
D249). Manual: docs/learning/ts_transformer/reference/runners.md (R64, R77).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ts_transformer.campaign.ceiling import (
    CEILING_SCHEMA, MULTI_CEILING_SCHEMA, SPEAK_DEVICE_WORKERS, CeilingStage, CeilingWorkers, readout,
)
from ts_transformer.campaign.multi_process import add_worker_arguments, profiled_speakers, workers_refused
from ts_transformer.campaign.multi_readout import TIMING_KEYS, selection_summed
from ts_transformer.campaign.multi_round import round_model as multi_round_model, stage_d
from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA, multi_settings_of
from ts_transformer.campaign.round_loop import STAGE_C, round_model, settings_of
from ts_transformer.campaign.round_readout import counted_ends
from ts_transformer.campaign.round_settings import CAMPAIGN_SCHEMA
from data_roots import repo_path


def _stage_d_model(context: Any, settings: Any, campaign: Path, round_: int | None) -> Any:
    """The model of ``campaign`` after round ``round_``, or at its start (None: `Stage.start`), in eval mode."""
    if round_ is None:
        return stage_d().start(context, settings)[0].eval()
    return multi_round_model(context, settings, campaign, round_)


def _here(path: Path | None) -> Path | None:
    return None if path is None else repo_path(path)


#: Stage C's workers: on the campaign's speak device alone (`ceiling.SPEAK_DEVICE_WORKERS`); the profiles are stage D's.
STAGE_C_WORKERS = replace(SPEAK_DEVICE_WORKERS, refused=lambda args, settings, campaign, done: (
    "--profile and --cpu-profile size stage D's workers: a campaign of stage C has none"
    if args.profile is not None or args.cpu_profile is not None
    else SPEAK_DEVICE_WORKERS.refused(args, settings, campaign, done)))
#: Stage D's workers: its readout is read by the rule (D249), by workers sized from the campaign's profiles as the
#: campaign's are (`multi_process.profiled_speakers`), refused as the campaign's (`multi_process.workers_refused`).
STAGE_D_WORKERS = CeilingWorkers(
    refused=lambda args, settings, campaign, done: workers_refused(
        args.speak_workers, settings.cpu_batches, args.profile, args.cpu_profile, torch.device(args.device)),
    forked=lambda args: True,
    open=lambda context, settings, inputs, stage, args, device: profiled_speakers(
        context, settings, inputs, stage, args.speak_workers, device, device, _here(args.profile),
        _here(args.cpu_profile)))


#: Each stage's parts, by the format of its campaigns: stage C's window has one commanded aircraft (its row); stage D's
#: read of a window is its aircraft's ends and what the readout sums.
STAGES = {CAMPAIGN_SCHEMA: CeilingStage(CEILING_SCHEMA, settings_of, lambda settings: STAGE_C, round_model,
                                        lambda end: [end], counted_ends, STAGE_C_WORKERS),
          MULTI_CAMPAIGN_SCHEMA: CeilingStage(MULTI_CEILING_SCHEMA, multi_settings_of, lambda settings: stage_d(),
                                              _stage_d_model, lambda part: part[0], selection_summed,
                                              STAGE_D_WORKERS, TIMING_KEYS)}


def main(argv: list[str] | None = None) -> int:
    return readout(argv, STAGES, __doc__.splitlines()[0], add_worker_arguments)


if __name__ == "__main__":
    raise SystemExit(main())
