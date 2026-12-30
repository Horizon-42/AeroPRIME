"""Run the prior's size comparison: given configurations on the five folds at the first seed, beside a campaign.

The configurations come from `prior_choice.CONFIGURATIONS`. Each fold is a training run, then its free generation at
its held-out airport, made as the folds of the stage B campaign it stands beside are (`prior_plan.fold_steps`: the
artefact, executor and row interval given, the variant, selection, stop and free generation of the code); no second
seed, no choice, no base model. Their folds stand beside that campaign's configurations C and E in the paper's size
table.

BESIDE ITS CAMPAIGN (``--beside``): the numbers stand beside that campaign's once the code is shown to behave as that
campaign's code did. At its start the size campaign is refused by name unless, against the campaign it stands beside:

- its artefact, executor (by their directory names: each is written once) and row interval are those campaign's;
- its behaviour check gives that campaign's start answer (`prior_behaviour`) but for the settings' configurations
  (`beside_differences`): this code defines A, B and D too; the ones both define must be the same;
- the identity of its data (`prior.source.artefact_identity`, what `prior_train` writes in each fold) is that of the
  campaign's configuration C (`BESIDE_ARM`), in every entry but those `IDENTITY_NOT_COMPARED` names: the folds beside
  hold a digest of the landings that no run reads and that is neither written nor compared now.

The identity is kept in the record, and ``sizes.json`` is refused unless every arm read it.

The campaign is `prior_campaign`'s in all but its plan and its record (`SIZES_SCHEMA`: the configurations it runs, in
their order): the behaviour check before each step, the steps started early, a clean checkout, resumable (that
module's docstring). When every step is done it writes ``sizes.json`` (`SCORES_SCHEMA`): each configuration's arm as
`prior_choice.arm_score` reads it (every fold complete and its arm's; its score, folds and parameters) and the data
identity they all read. No criterion is applied.

    python learning/run_ts.py prior_sizes --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --executor outputs/learning/POOLED/executor/<its spec> --row-interval-s 4 --configurations A B \\
        --beside outputs/learning/POOLED/prior/prior_b21_20261014 --out outputs/learning/POOLED/prior/<campaign id>

Design: prior.md §5 (D63, D108); outline.md (D7).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ts_transformer.campaign.prior_plan import (
    Child, Step, fold_steps, hold, open_campaign, run_behaviour, run_campaign,
)
from ts_transformer.campaign.prior_choice import (
    CAMPAIGN_SCHEMA, CONFIGURATIONS, SELECTION, VARIANT, arm_name, arm_score,
)
from io_utils import utc_now, write_json_atomic
from ts_transformer.prior.source import artefact_identity
from ts_transformer.repo_layout import REPO_ROOT, git_state

#: The format of a size campaign's ``campaign.json``: `prior_campaign`'s record and the configurations it runs.
SIZES_SCHEMA = "ts-prior-sizes-v1"
#: The format of ``sizes.json``.
SCORES_SCHEMA = "ts-prior-sizes-scores-v1"
#: The configuration of the campaign it stands beside whose folds' data the arms must read.
BESIDE_ARM = "C"
#: The entries of that campaign's data identity that are not compared (no run reads them; they are not written now).
IDENTITY_NOT_COMPARED = ("landings",)


def beside_record(beside: Path) -> dict[str, Any]:
    """The start record of the campaign a size campaign stands beside (a `prior_campaign` campaign)."""
    record = json.loads((beside / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] != CAMPAIGN_SCHEMA:
        raise SystemExit(f"{beside} is a {record['schema']} campaign, not {CAMPAIGN_SCHEMA}")
    return record


def beside_inputs(beside: dict[str, Any], instructions: Path, executor: Path, interval_s: float) -> list[str]:
    """The inputs that differ from the campaign it stands beside: the artefact and the executor by their directory
    names, the row interval."""
    differ = [name for name, here, there in (("instructions", instructions.name, Path(beside["instructions"]).name),
                                             ("executor", executor.name, Path(beside["executor"]).name),
                                             ("row_interval_s", interval_s, beside["row_interval_s"])) if here != there]
    return differ


def beside_differences(answer: dict[str, Any], beside: dict[str, Any]) -> list[str]:
    """What of a behaviour check's ``answer`` differs from ``beside`` (the start answer of the campaign it stands
    beside): every part, the settings' configurations compared on those both define."""
    def comparable(item: dict[str, Any], configurations: set[str]) -> dict[str, Any]:
        settings = {**item["settings"], "configurations": {c: f for c, f in item["settings"]["configurations"].items()
                                                           if c in configurations}}
        return {**item, "settings": settings}

    both = set(answer["settings"]["configurations"]) & set(beside["settings"]["configurations"])
    here, there = comparable(answer, both), comparable(beside, both)
    return sorted(k for k in set(here) | set(there) if here.get(k) != there.get(k))


def identity_differences(identity: dict[str, Any], beside: dict[str, Any]) -> list[str]:
    """The entries in which the data ``identity`` of a size campaign differs from ``beside`` (the identity of the
    beside campaign's C), the entries of `IDENTITY_NOT_COMPARED` left out."""
    there = {k: v for k, v in beside.items() if k not in IDENTITY_NOT_COMPARED}
    return sorted(k for k in set(identity) | set(there) if identity.get(k) != there.get(k))


def plan(campaign: Path, record: dict[str, Any], device: str) -> list[Step]:
    """The 5 folds of each configuration of the record, in its order, at the first seed."""
    seed = record["seeds"][0]
    return [step for c in record["configurations"] for step in fold_steps(campaign, record, c, seed, device)]


def scores(campaign: Path, record: dict[str, Any]) -> dict[str, Any]:
    """``sizes.json``: each configuration's arm as `prior_choice.arm_score` reads it; refused unless every arm read
    the data identity of the record (the one checked at the start against the beside campaign's C)."""
    seed, smoke = record["seeds"][0], record["smoke"] is not None
    arms = {arm_name(c, VARIANT, seed): arm_score(campaign, c, VARIANT, seed, record["airports"], smoke=smoke)
            for c in record["configurations"]}
    for name, item in arms.items():
        if item.pop("identity") != record["identity"]:
            raise ValueError(f"{campaign}: its arm {name} read other data than the campaign's start")
    return {"schema": SCORES_SCHEMA, "written_utc": utc_now(), "smoke": record["smoke"], "seed": seed,
            "airports": list(record["airports"]), "beside": record["beside"], "identity": record["identity"],
            "arms": arms}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True)
    parser.add_argument("--row-interval-s", type=float, required=True)
    parser.add_argument("--configurations", nargs="+", required=True, choices=sorted(CONFIGURATIONS),
                        help="§5's configurations this campaign runs, in this order")
    parser.add_argument("--beside", type=Path, required=True,
                        help="the prior_campaign campaign whose numbers these stand beside (module docstring)")
    parser.add_argument("--out", type=Path, required=True, help="the campaign's directory (new, or one to resume)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", type=int, default=None, metavar="N",
                        help="SMOKE: every step at a small size, N sentences of each airport and split (no result)")
    args = parser.parse_args(argv)
    if len(set(args.configurations)) != len(args.configurations):
        parser.error(f"--configurations {args.configurations} names a configuration twice")
    instructions, executor, campaign, beside = (path if path.is_absolute() else REPO_ROOT / path
                                                for path in (args.instructions, args.executor, args.out, args.beside))
    there = beside_record(beside)
    differ = beside_inputs(there, instructions, executor, args.row_interval_s)
    if differ:
        parser.error(f"{beside} was run with other {differ}; a size campaign stands beside it on its inputs")
    identity = artefact_identity(instructions, args.row_interval_s, SELECTION)
    reference = arm_score(beside, BESIDE_ARM, VARIANT, there["seeds"][0], there["airports"])["identity"]
    differ = identity_differences(identity, reference)
    if differ:
        parser.error(f"the data differ from those {beside}'s {BESIDE_ARM} read, in {differ}")

    def checked(path: str) -> dict[str, Any]:
        answer = run_behaviour(path)
        differ = beside_differences(answer, there["behaviour"])
        if differ:
            raise SystemExit(f"the prior's code behaves otherwise than at {beside}'s start ({differ} differ on the fixed "
                             "inputs of `prior_behaviour`, D108); stopped")
        return answer

    git = git_state()
    if git["dirty"] and args.smoke is None:
        parser.error("the tree has uncommitted changes; a campaign runs from one commit on a clean checkout")
    lock = hold(campaign, parser)  # noqa: F841 — held while this process lives
    record = open_campaign(campaign, instructions, executor, args.row_interval_s, git, args.smoke, behaviour=checked,
                           schema=SIZES_SCHEMA, own_inputs={"configurations": list(args.configurations),
                                                            "beside": str(beside), "identity": identity})
    run_campaign(campaign, record, args.device, Child, lambda line: print(f"{utc_now()} {line}", flush=True),
                 git_state, steps_of=plan)
    out = campaign / "sizes.json"
    if not out.exists():
        written = scores(campaign, record)
        write_json_atomic(out, written)
        print(json.dumps({"sizes": {arm: round(item["score"], 4) for arm, item in written["arms"].items()}}),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
