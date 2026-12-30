"""Run the cross-validation of the prior (Tier-1) and the base model as one campaign.

The campaign makes the 15 training runs of the folds and the training run of the base model (the pre-trained prior),
from one commit on a clean checkout, one at a time on the GPU. It makes the readouts of each fold, the choice between
the steps, and the base model with its one validation readout.

THE STEPS, in order (each a runner of the prior, run as its own process, its output in its own directory):

1. Configurations C and E (`prior_choice.CHOICE`), the first seed, each on the 5 folds (leave one airport out):
   `prior_train --held-out <airport>`, then the fold's free generation at its held-out airport
   (`prior_free_generation --split select`, `FREE_GENERATION` flights × samples).
2. Configuration C (`SECOND_SEED`), the second seed, on the 5 folds, each with its free generation.
   → `prior_select` (the configuration).
3. The base: the chosen configuration on all five airports (`prior_train`, no held-out airport), then its one
   validation readout: `prior_validation` and `prior_free_generation --split val`.

Every training run reads the instruction sequences (sentences) of the selection `landed` with the variant `full`
(`prior_choice.VARIANT`). The campaign applies no criterion to the readouts: the user reads them.

ONE BEHAVIOUR. The campaign runs on a clean checkout. At its start it runs the behaviour check of the prior's code on
fixed inputs (`prior_behaviour`, in its own process: two steps of training on a fixed synthetic set and some
instruction steps drawn with fixed random numbers, on the CPU with one thread; the campaign's settings, `settings`, as
the code on the disk sets them). It records the answer in ``campaign.json`` and refuses it unless its settings are those
that this process plans with. A resume runs the check again; an answer that differs, bit for bit, stops the campaign
by name. The check runs once a process, not before each step (the user, 2026-11-16: the code of a campaign on a clean
checkout does not change between its steps). So do the conformance checks of the labeller, the executor and the closed
loop (`conformance`, in its own process); the steps run none. The commit of each step is recorded as information and never compared: results of different code are
comparable once the code is shown to behave the same on fixed inputs, never by an equal commit. A resume with other
inputs is refused by name.

SMOKE (``--smoke N``): every step at a small size, to check the chain on the formal artefact before the campaign.
Each training run reads a random sample of N sentences of each airport and split (`prior_train --sample`), each free
generation flies `SMOKE_FLIGHTS` flights, and every runner is told that it is a smoke. A smoke may run from a tree with
changes. Its numbers are no result: the record says so, and `prior_select` reads only the folds of a smoke campaign.

STEPS STARTED EARLY, so that the GPU never waits for the CPU work of a step. While a step runs, the next `AHEAD` steps
of the plan that may start early (`Step.early`: the training run of a fold and its free generation; never a reader of
the val days) are started with ``--gate``. A training run makes its data on the CPU. Then each waits for its turn (`io_utils.wait_for_turn`) before it uses the
device, reads the output of an earlier step or writes a file. Their turns come in the plan's order, each when the step
before it has ended: one step at a time on the GPU, and every result as from a step started at its turn. A stopped
campaign stops the steps that it started early; such a step wrote nothing, and a resume starts it again.

RESUMABLE. A step is done when its own last file is there (`Step.done`); a run is never repeated. A step's directory
without that file is a step that a crash or a kill left: it is moved aside as ``<dir>.aborted-<UTC>``, the move
recorded in ``campaign.json``, and the step runs again. Each step's output goes to ``logs/<step>.log``.

    python learning/run_ts.py prior_campaign --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --executor outputs/learning/POOLED/executor/<its spec> --row-interval-s 4 \\
        --out outputs/learning/POOLED/prior/<campaign id>

Design: prior.md §5, §12 (D39, D40, D41, D75, D108); vocabulary.md (D69, D73); outline.md (D7).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ts_transformer.campaign.prior_plan import Child, hold, open_campaign, run_campaign
from io_utils import utc_now
from ts_transformer.repo_layout import REPO_ROOT, git_state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True)
    parser.add_argument("--row-interval-s", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the campaign's directory (new, or one to resume)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", type=int, default=None, metavar="N",
                        help="SMOKE: every step at a small size, N sentences of each airport and split (no result)")
    args = parser.parse_args(argv)
    instructions, executor, campaign = (path if path.is_absolute() else REPO_ROOT / path
                                        for path in (args.instructions, args.executor, args.out))
    git = git_state()
    if git["dirty"] and args.smoke is None:
        parser.error("the tree has uncommitted changes; a campaign runs from one commit on a clean checkout")
    lock = hold(campaign, parser)  # noqa: F841 — held while this process lives
    record = open_campaign(campaign, instructions, executor, args.row_interval_s, git, args.smoke)
    run_campaign(campaign, record, args.device, Child, lambda line: print(f"{utc_now()} {line}", flush=True),
                 git_state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
