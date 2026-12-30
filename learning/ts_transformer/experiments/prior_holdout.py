"""Choose the size and the learning rate of the prior (Tier-1) on one holdout, as one campaign.

For each configuration of the prior (`prior_choice.CONFIGURATIONS`) the campaign finds its own learning rate by a range
test, makes two runs (two seeds) on the train days of every airport scored on the select days, and writes the choice.

THE STEPS, in order (each a runner of the prior, run as its own process, its output in its own directory):

1. Each configuration's learning-rate range test (`prior_train --lr-range-steps`, `RANGE`: from the initial weights,
   the learning rate rising exponentially; its choice a tenth of the learning rate at the smallest smoothed loss,
   `train.range_choice`) → ``<configuration>/lr_range/lr_range.json``.
2. Each configuration's run at the first seed, on every airport (no held-out airport), at its range test's learning
   rate with the cosine schedule over `MAX_EPOCHS` epochs (`train.SCHEDULES`; every epoch trained, the state of the
   best select epoch kept) → ``<configuration>/s<seed>``. Its score: its best epoch's select loss per step.
3. Each configuration again at the second seed with the same values.

Then ``choice.json``: each configuration's own seed scale is the absolute difference between its two seeds' scores; a
configuration is within when its first-seed score is within twice ITS OWN seed scale of the best first-seed score (the
user 2026-12-05, again 12-06: the sizes compared each with their own seed noise, not one scale shared by all); the
configuration chosen has the fewest parameters among those within. Every run reads the selection `landed` and one variant: ``--variant`` (default `full`,
`prior_select`; `wind` for an air-referenced artefact, design `docs/wind_air_referenced_words.md` W5). The
campaign makes no readout of the val days: the one val read of the chosen run is the stage's, made after.

The campaign is that of `prior_campaign` in all but its plan and its record (`HOLDOUT_SCHEMA`: the configurations it
runs, in their order, and its settings): the behaviour check before each step, steps started early, a clean checkout,
resumable (see the docstring of that module). ``--smoke N``: each run on N sentences of each airport and split,
`SMOKE_EPOCHS` epochs, the range test whole (a shorter one stops before its loss turns and is refused, `chosen_rate`);
no result.

    python learning/run_ts.py prior_holdout --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --executor outputs/learning/POOLED/executor/<its spec> --row-interval-s 4 --configurations A B C D E \\
        --out outputs/learning/POOLED/prior/<campaign id>

Design: prior.md §5 (D40, D108); outline.md (D85).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from ts_transformer.campaign.prior_plan import CONFIGURATION_FLAGS, Child, Step, hold, open_campaign, run_campaign
from ts_transformer.campaign.prior_choice import (
    CONFIGURATIONS,
    recorded_train_config,
    SELECTION,
    SHAPE_FIELDS,
    TRAIN_FIELDS,
    VARIANT,
    configuration_values,
)
from io_utils import utc_now, write_json_atomic
from ts_transformer.prior.batch import VARIANTS
from ts_transformer.prior.checkpoint import readable_identity
from ts_transformer.repo_layout import git_state
from data_roots import repo_path

#: The format of a holdout campaign's ``campaign.json``: `prior_campaign`'s record, the configurations and settings; v2:
#: every configuration at both seeds (no ``second_seed_count``).
HOLDOUT_SCHEMA = "ts-prior-holdout-v2"
#: The format of ``choice.json``: v2, each configuration's own seed scale (``seed_scales``).
CHOICE_SCHEMA = "ts-prior-holdout-choice-v2"
#: The range test: its steps and the ends of its learning rates. The upper end is that of fastai (``lr_find``: 10): at
#: 10⁻² the smoothed loss still fell at the last step (on the smoke's sample); on all of train, the smallest smoothed
#: loss of configuration A was at 3·10⁻².
RANGE = {"steps": 300, "low": 1e-6, "high": 10.0}
#: The epochs of each run under the cosine schedule.
MAX_EPOCHS = 120
#: A smoke's epochs.
SMOKE_EPOCHS = 2


def settings(smoke: bool, variant: str) -> dict[str, Any]:
    """The values the campaign's plan reads of its own (recorded at its start, refused otherwise on a resume)."""
    return {"range": dict(RANGE), "max_epochs": SMOKE_EPOCHS if smoke else MAX_EPOCHS, "schedule": "cosine",
            "variant": variant}


def chosen_rate(campaign: Path, configuration: str) -> float:
    """A configuration's range test's choice; refused when the smallest smoothed loss is at its last step: the test's
    upper end, not the loss, would decide the learning rate (widen ``RANGE["high"]``)."""
    path = campaign / configuration / "lr_range" / "lr_range.json"
    written = json.loads(path.read_text(encoding="utf-8"))
    if written["minimum_at_last_step"]:
        raise SystemExit(f"{path}: the smallest smoothed loss is at the test's last step ({written['at_learning_rate']:g});"
                         " its upper end decides the choice; stopped")
    return float(written["chosen_learning_rate"])


def run_step(campaign: Path, record: dict[str, Any], configuration: str, seed: int, device: str) -> Step:
    """A configuration's run at ``seed`` (step 2 or 3)."""
    own = record["holdout"]
    sample = ("--sample", str(record["smoke"]["sample"])) if record["smoke"] is not None else ()
    out = campaign / configuration / f"s{seed}"
    return Step(f"{configuration}/s{seed}", "prior_train",
                ("--instructions", record["instructions"], "--executor", record["executor"],
                 "--row-interval-s", f"{record['row_interval_s']:g}", "--variant", own["variant"], "--selection", SELECTION,
                 "--seed", str(seed), "--device", device, *CONFIGURATION_FLAGS[configuration],
                 "--learning-rate", repr(chosen_rate(campaign, configuration)), "--schedule", own["schedule"],
                 "--max-epochs", str(own["max_epochs"]), "--patience", str(own["max_epochs"]), *sample,
                 "--out", str(out)),
                out, out / "procedure_masks.json", early=True)       # `prior_train`'s last file


def score(campaign: Path, record: dict[str, Any], configuration: str, seed: int) -> dict[str, Any]:
    """A run's score (its best epoch's select loss per step), its parameters, epochs and time; refused unless the run
    is the one its name says (shape, training values, seed, learning rate, schedule, selection, variant, smoke)."""
    run = campaign / configuration / f"s{seed}"
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    own = record["holdout"]
    values = configuration_values(configuration)
    expected = {**{k: values[k] for k in SHAPE_FIELDS}, **{k: values[k] for k in TRAIN_FIELDS}, "seed": seed,
                "learning_rate": chosen_rate(campaign, configuration), "schedule": own["schedule"],
                "max_epochs": own["max_epochs"], "patience": own["max_epochs"]}
    recorded = {**{k: config["model_config"][k] for k in SHAPE_FIELDS},
                **{k: recorded_train_config(config, run)[k] for k in (*TRAIN_FIELDS, "seed")}}
    if (recorded != expected or config["model_config"]["variant"] != own["variant"]
            or config["identity"]["selection"]["rule"] != SELECTION or config["run"]["held_out"] is not None
            or (config["sample"] is not None) != (record["smoke"] is not None)):
        raise ValueError(f"{run}: not the run {configuration} at seed {seed} of this campaign ({recorded})")
    best = history["epochs"][history["best_epoch"] - 1]
    loss = float(best["select_loss_per_step"])
    if not math.isfinite(loss):
        raise ValueError(f"{run}: the select loss is {loss}, not a finite score")
    return {"score": loss, "best_epoch": history["best_epoch"], "epochs": len(history["epochs"]),
            "seconds": sum(row["seconds"] for row in history["epochs"]), "parameters": int(config["parameters"]),
            "identity": config["identity"]}


def plan(campaign: Path, record: dict[str, Any], device: str) -> list[Step]:
    """Every step the campaign holds so far (module docstring): the runs only once their range tests are done, the
    second seeds only once every first-seed run is."""
    own, first, second = record["holdout"], record["seeds"][0], record["seeds"][1]
    sample = ("--sample", str(record["smoke"]["sample"])) if record["smoke"] is not None else ()
    steps = []
    for c in record["configurations"]:
        out = campaign / c / "lr_range"
        steps.append(Step(f"{c}/lr_range", "prior_train",
                          ("--instructions", record["instructions"], "--executor", record["executor"],
                           "--row-interval-s", f"{record['row_interval_s']:g}", "--variant", own["variant"],
                           "--selection", SELECTION, "--seed", str(first), "--device", device,
                           *CONFIGURATION_FLAGS[c], "--lr-range-steps", str(own["range"]["steps"]),
                           "--lr-range-low", repr(own["range"]["low"]), "--lr-range-high", repr(own["range"]["high"]),
                           *sample, "--out", str(out)),
                          out, out / "lr_range.json", early=True))
    if not all(step.done.exists() for step in steps):
        return steps
    steps += [run_step(campaign, record, c, first, device) for c in record["configurations"]]
    if not all(step.done.exists() for step in steps):
        return steps
    steps += [run_step(campaign, record, c, second, device) for c in record["configurations"]]
    return steps


def choice(campaign: Path, record: dict[str, Any]) -> dict[str, Any]:
    """``choice.json`` (module docstring); refused unless every run read the same data."""
    first, second = record["seeds"]
    runs = {c: {seed: score(campaign, record, c, seed) for seed in (first, second)} for c in record["configurations"]}
    identities = [run.pop("identity") for seeds in runs.values() for run in seeds.values()]
    if any(identity != identities[0] for identity in identities):
        raise ValueError(f"{campaign}: its runs read other data")
    scales = {c: abs(seeds[first]["score"] - seeds[second]["score"]) for c, seeds in runs.items()}
    best = min(seeds[first]["score"] for seeds in runs.values())
    within = [c for c in record["configurations"] if runs[c][first]["score"] <= best + 2.0 * scales[c]]
    chosen = min(within, key=lambda c: runs[c][first]["parameters"])
    ranges = {c: {k: v for k, v in json.loads((campaign / c / "lr_range" / "lr_range.json").read_text(encoding="utf-8"))
                  .items() if k != "rows"} for c in record["configurations"]}
    return {"schema": CHOICE_SCHEMA, "written_utc": utc_now(), "smoke": record["smoke"], "seeds": [first, second],
            "settings": record["holdout"], "identity": readable_identity(identities[0]), "lr_range": ranges,
            "runs": {c: {str(seed): run for seed, run in seeds.items()} for c, seeds in runs.items()},
            "seed_scales": scales, "best_score": best, "within": within, "chosen": chosen,
            "chosen_run": str(campaign / chosen / f"s{first}")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True)
    parser.add_argument("--row-interval-s", type=float, required=True)
    parser.add_argument("--configurations", nargs="+", required=True, choices=sorted(CONFIGURATIONS))
    parser.add_argument("--out", type=Path, required=True, help="the campaign's directory (new, or one to resume)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=VARIANT,
                        help=f"the candidate-feature set every run reads (`prior.batch.VARIANTS`; default {VARIANT!r}, "
                             "`wind` adds each candidate's headwind and crosswind and needs an air-referenced artefact)")
    parser.add_argument("--smoke", type=int, default=None, metavar="N",
                        help="SMOKE: every step at a small size, N sentences of each airport and split (no result)")
    args = parser.parse_args(argv)
    if len(set(args.configurations)) != len(args.configurations) or len(args.configurations) < 2:
        parser.error(f"--configurations {args.configurations}: each once, at least two")
    instructions, executor, campaign = (repo_path(path)
                                        for path in (args.instructions, args.executor, args.out))
    git = git_state()
    if git["dirty"] and args.smoke is None:
        parser.error("the tree has uncommitted changes; a campaign runs from one commit on a clean checkout")
    lock = hold(campaign, parser)  # noqa: F841 — held while this process lives
    record = open_campaign(campaign, instructions, executor, args.row_interval_s, git, args.smoke,
                           schema=HOLDOUT_SCHEMA, own_inputs={"configurations": list(args.configurations),
                                                              "holdout": settings(args.smoke is not None, args.variant)})
    run_campaign(campaign, record, args.device, Child, lambda line: print(f"{utc_now()} {line}", flush=True),
                 git_state, steps_of=plan)
    out = campaign / "choice.json"
    if not out.exists():
        written = choice(campaign, record)
        write_json_atomic(out, written)
        print(json.dumps({"chosen": written["chosen"], "seed_scales": written["seed_scales"],
                          "scores": {c: round(seeds[str(record["seeds"][0])]["score"], 4)
                                     for c, seeds in written["runs"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
