"""The Training export of a campaign of stage C or D: for each airport, a set of traffic windows for the frontend's
Training view, the stage by the campaign's format.

One export for both stages (`campaign.window_training_export`: the draw's arguments, each round's model flying the
windows, the set and its index entry); each stage gives its own parts (`StageExport`): stage C's (`STAGE_C`: one
commanded aircraft, windows of the kinds asked) and stage D's (`multi_training_export.STAGE_D`: every arrival of the
window commanded, the selection readout's real windows, the losses no commanded aircraft answered drawn too). The module
docstrings there say which windows, which rounds, how they are flown, the checks and what is written.

    python learning/run_ts.py campaign_training_export --campaign outputs/learning/POOLED/post/<campaign id> \\
        --rounds start 45 --split select --per-airport 10 --kinds real A D B --set-id <id> --name "<name>"
    python learning/run_ts.py campaign_training_export --campaign outputs/learning/POOLED/multi/<campaign id> \\
        --rounds 15 --split select --per-airport 10 --set-id <id> --name "<name>"
    python learning/run_ts.py campaign_training_export --campaign <a campaign> --rounds start 8 --split select \\
        --windows <a window_list directory>/list.json --set-id <id> --name "<name>"

Design: post_training.md §8, §9; multi_control.md (D145, D232); frontend.md §5.7, §8. Manual: docs/learning/ts_transformer/reference/runners.md
(R95).
"""

from __future__ import annotations

import argparse

from ts_transformer.campaign.multi_training_export import STAGE_D
from ts_transformer.campaign.window_training_export import STAGE_C, add_arguments, export_sets

#: Each stage's export, by the format of its campaigns.
STAGES = {stage.campaign_schema: stage for stage in (STAGE_C, STAGE_D)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    add_arguments(parser)
    return export_sets(parser, parser.parse_args(argv), STAGES)


if __name__ == "__main__":
    raise SystemExit(main())
