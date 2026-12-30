"""Stage B's choice of the prior's configuration (pre-training): the configurations, an arm's name and score, the
configuration that a campaign's folds choose and the record of the choice.

Design: prior.md §5 (D24, D39, D40, D75, D108).
"""

from __future__ import annotations

import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping, Sequence

from io_utils import utc_now
from ts_transformer.prior.model import PriorConfig
from ts_transformer.campaign.record_fields import init_fields, require_fields
from ts_transformer.prior.train import TrainConfig


#: The format of ``campaign.json``: the answer of the behaviour check with its settings (the code on the disk's) and
#: each step's commit (no commit of the campaign compared); the configurations of `CHOICE` only, lettered by width, then
#: depth; the variant `full` given as a setting, no variant step.
CAMPAIGN_SCHEMA = "ts-prior-campaign-v5"


#: The format of a choice's file: the letters of the configurations by width, then depth; the start is C.
CHOICE_SCHEMA = "ts-prior-choice-v2"


#: The configurations of the choice: their values that differ from configuration C (`PriorConfig`'s and
#: `TrainConfig`'s defaults; every head 32 wide, the feed-forward 4 times d_model); `prior_campaign` gives them to
#: `prior_train` as its flags of the same names. The letters go by the width, then the depth: A, C and E differ in the
#: width alone, B, C and D in the depth alone. C with dropout 0.2 and weight decay 0.05 is not run: in an earlier
#: campaign it scored as C.
CONFIGURATIONS = {
    "A": {"d_model": 128, "heads": 4, "feedforward": 512},
    "B": {"layers": 2},
    "C": {},
    "D": {"layers": 8},
    "E": {"d_model": 256, "heads": 8, "feedforward": 1024},
}


#: The configurations the choice is made between: A scored worst, by 21 seed scales, on v12 (an earlier campaign, where
#: it was named B). A, B and D run in the size comparison only (`prior_sizes`).
CHOICE = ("C", "E")


#: The configuration also run at the second seed (the seed scale): the start, whose values are the defaults.
SECOND_SEED = "C"


#: The values a fold's run records of its shape and training, each its arm's: configuration C's but those its
#: configuration sets (the seed is the arm's own, checked apart).
SHAPE_FIELDS = ("d_model", "layers", "heads", "feedforward", "dropout", "rope_base")


TRAIN_FIELDS = tuple(f.name for f in fields(TrainConfig) if f.name != "seed")


def recorded_train_config(config: Mapping[str, Any], run: Path) -> Mapping[str, Any]:
    """A run's recorded training values (``config.json``'s ``train_config``), every field from the record: one written
    before a field existed is refused by name (`record_fields`)."""
    require_fields(init_fields(TrainConfig), config["train_config"], f"{run}: the training values")
    return config["train_config"]


#: The selection rule every run of the campaign trains under: the one definition (`prior_campaign` reads it).
SELECTION = "landed"


#: The variant every run of the campaign trains: the one definition (`prior_campaign` reads it). The variant
#: `constants` is not run: on v12 it scored worse than `full` by 6 seed scales, and a runway constant is an airport
#: identity.
VARIANT = "full"


def configuration_values(configuration: str) -> dict[str, Any]:
    """A configuration's shape and training values (`SHAPE_FIELDS`, `TRAIN_FIELDS`): configuration C's, those of
    `CONFIGURATIONS` changed."""
    defaults = {f.name: f.default for f in fields(PriorConfig) if f.name in SHAPE_FIELDS}
    defaults.update({f.name: f.default for f in fields(TrainConfig) if f.name in TRAIN_FIELDS})
    unknown = set(CONFIGURATIONS[configuration]) - set(defaults)
    if unknown:
        raise ValueError(f"configuration {configuration} sets {sorted(unknown)}, no value of a run's shape or training")
    return {**defaults, **CONFIGURATIONS[configuration]}


def arm_name(configuration: str, variant: str, seed: int) -> str:
    """A campaign's directory of one arm: its configuration, variant and seed."""
    return f"{configuration}_{variant}_s{seed}"


def arm_score(campaign: Path, configuration: str, variant: str, seed: int, airports: Sequence[str], *,
              smoke: bool = False) -> dict[str, Any]:
    """An arm's score (module docstring) from its folds' ``held_out.json``, with each fold's loss, its parameters and
    the data identity its runs read; refused unless every fold is complete and is the fold it is named, of its arm
    (module docstring), and a smoke run (a sample of the sentences) exactly when the campaign is a smoke."""
    arm = arm_name(configuration, variant, seed)
    expected = configuration_values(configuration)
    folds, parameters, identities = {}, set(), []
    for airport in airports:
        run = campaign / arm / airport
        if not (run / "held_out.json").exists():
            raise ValueError(f"{run}: the fold is not complete (no held_out.json)")
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        held_out = json.loads((run / "held_out.json").read_text(encoding="utf-8"))
        if config["run"]["held_out"] != airport or held_out["airport"] != airport:
            raise ValueError(f"{run}: a fold of {config['run']['held_out']}, not {airport}")
        if (config["sample"] is not None) != smoke:
            raise ValueError(f"{run}: a {'formal' if config['sample'] is None else 'smoke'} run in a "
                             f"{'smoke' if smoke else 'formal'} campaign")
        trained = recorded_train_config(config, run)
        recorded = {**{k: config["model_config"][k] for k in SHAPE_FIELDS}, **{k: trained[k] for k in TRAIN_FIELDS}}
        if (recorded != expected or config["model_config"]["variant"] != variant
                or config["train_config"]["seed"] != seed or config["identity"]["selection"]["rule"] != SELECTION):
            raise ValueError(f"{run}: not a fold of {arm} (variant {config['model_config']['variant']}, seed "
                             f"{config['train_config']['seed']}, {recorded}, selection "
                             f"{config['identity']['selection']['rule']})")
        loss = float(held_out["loss_per_step"])
        if not math.isfinite(loss):
            raise ValueError(f"{run}: the held-out loss is {loss}, not a finite score")
        folds[airport] = loss
        parameters.add(int(config["parameters"]))
        identities.append(config["identity"])
    if len(parameters) != 1:
        raise ValueError(f"{campaign / arm}: its folds have {sorted(parameters)} parameters, not one shape")
    if any(identity != identities[0] for identity in identities):
        raise ValueError(f"{campaign / arm}: its folds read other data")
    return {"score": sum(folds.values()) / len(folds), "folds": folds, "parameters": parameters.pop(),
            "identity": identities[0]}


def seed_scale(scores: Mapping[str, Mapping[str, Any]], seeds: Sequence[int]) -> float:
    """The absolute difference between configuration C's scores at the two seeds."""
    first, second = (scores[arm_name(SECOND_SEED, VARIANT, seed)]["score"] for seed in seeds)
    return abs(first - second)


def choose_configuration(scores: Mapping[str, Mapping[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    """The chosen configuration: the fewest parameters among those within twice the seed scale of the best."""
    scale = seed_scale(scores, seeds)
    candidates = {c: scores[arm_name(c, VARIANT, seeds[0])] for c in CHOICE}
    best = min(item["score"] for item in candidates.values())
    within = [c for c in CHOICE if candidates[c]["score"] <= best + 2.0 * scale]
    chosen = min(within, key=lambda c: candidates[c]["parameters"])
    return {"seed_scale": scale, "best_score": best, "within": within, "chosen": chosen}


def campaign_record(campaign: Path) -> dict[str, Any]:
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] != CAMPAIGN_SCHEMA:
        raise ValueError(f"{campaign} is a {record['schema']} campaign, not {CAMPAIGN_SCHEMA}")
    return record


def select(campaign: Path) -> dict[str, Any]:
    """The choice of the configuration on ``campaign`` (module docstring), as its file holds it."""
    record = campaign_record(campaign)
    seeds, airports = record["seeds"], record["airports"]
    arms = [(c, VARIANT, seeds[0]) for c in CHOICE] + [(SECOND_SEED, VARIANT, seeds[1])]
    scores = {arm_name(*arm): arm_score(campaign, *arm, airports, smoke=record["smoke"] is not None) for arm in arms}
    identities = [item.pop("identity") for item in scores.values()]
    if any(identity != identities[0] for identity in identities):
        raise ValueError(f"{campaign}: its arms read other data")
    return {"schema": CHOICE_SCHEMA, "step": "configuration", "written_utc": utc_now(), "smoke": record["smoke"],
            "seeds": list(seeds), "airports": list(airports), "arms": scores, **choose_configuration(scores, seeds)}
