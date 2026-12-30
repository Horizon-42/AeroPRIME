"""Choose the prior's configuration from a campaign's cross-validation folds, by the rule fixed before the runs.

The rule is applied to a campaign's fold runs (`experiments/prior_campaign.py`) and the result is written as a choice.

- **The score** of an arm (a configuration, the variant `VARIANT` and a seed, on the 5 folds) is the mean, over its
  folds, of the per-step loss on the held-out airport's select days (each fold's ``held_out.json``).
- **The seed scale** is the absolute difference between the scores of configuration C at the two seeds.
- **The configuration** (after the folds of every configuration of `CHOICE` at the first seed and of C at the second):
  among those whose score is within twice the seed scale of the best, the one with the fewest parameters
  (`choice_configuration.json`).

A fold is read only when it is complete and of the campaign: its held-out airport the fold's; its variant, seed, shape
and training values its arm's (`CONFIGURATIONS`, the rest configuration C's: `PriorConfig`'s and `TrainConfig`'s
defaults); its instruction sequences the selection `landed`; its held-out loss finite; every fold of one arm with one
number of parameters, every run of the campaign of one data identity. No criterion on the readouts of the folds is
applied: they are not read here.

    python learning/run_ts.py prior_select --campaign <a prior_campaign directory>

Design: prior.md §5, §12 (D39, D40, D75); outline.md (D7).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


from ts_transformer.campaign.prior_choice import select
from io_utils import write_json_atomic
from ts_transformer.repo_layout import REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args(argv)
    campaign = args.campaign if args.campaign.is_absolute() else REPO_ROOT / args.campaign
    out = campaign / "choice_configuration.json"
    if out.exists():
        parser.error(f"{out} exists; a choice is made once")
    choice = select(campaign)
    write_json_atomic(out, choice)
    print(json.dumps({"step": "configuration", "chosen": choice["chosen"], "seed_scale": choice["seed_scale"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
