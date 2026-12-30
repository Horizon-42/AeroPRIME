"""The command line of a campaign of stage C or D: the arguments that both stages share (`add_shared_arguments`), and
stage C's own with its settings (`add_stage_c_arguments`, `stage_c_settings`). Stage D's own are
`multi_round.add_arguments`.

A required setting that every campaign so far has held takes that value as its default (the user, 2026-11-06); the
settings' fields stay required, so a record always holds the value.

Design: post_training.md §8 (D100, D168, D169, D190, D191, D221, D231); multi_control.md §10.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT

from ts_transformer.campaign.round_settings import C_KEPT, GRPO, PASS_DRAWS_ON, Settings
from ts_transformer.post.branches import CONTINUATIONS
from ts_transformer.post.loss import DATA_WEIGHT
from traffic_windows.kind_names import COMPRESSED, WINDOW_KINDS
from ts_transformer.prior.cache import FRONT_ATTENTIONS
from vocabulary.masks.procedure import PROCEDURE_RULES
from vocabulary.masks.speed import SPEED_MASKS

#: The weight decay and the data term's sentences of an update: every campaign's.
WEIGHT_DECAY = 0.01
DATA_SENTENCES = 64

#: Stage C's windows of a batch, select windows of each airport, traffic shape (the token network's hidden width and
#: the attention's heads) and the seed of the selection readout (C10's): every campaign's.
BATCH_WINDOWS = 64
C_SELECT_PER_AIRPORT = 200
TRAFFIC_HIDDEN, TRAFFIC_HEADS = 64, 4
C_SELECT_SEED = 1337


def add_window_counts(parser: argparse.ArgumentParser) -> None:
    """The windows of each kind in a round (`traffic_windows.kind_names.WINDOW_KINDS`): ``--windows-<kind>``, each
    required but the compressed windows' (default 0: a round without them)."""
    for kind in WINDOW_KINDS:
        if kind == COMPRESSED:
            parser.add_argument(f"--windows-{kind}", type=int, default=0,
                                help="the compressed windows of a round (D231; default 0)")
        else:
            parser.add_argument(f"--windows-{kind.lower()}", type=int, required=True,
                                help=f"the windows of kind {kind} of a round (D100)")


def window_counts(args: argparse.Namespace) -> dict[str, int]:
    """The windows of each kind in a round, as `add_window_counts`' arguments give them."""
    return {kind: getattr(args, f"windows_{kind.lower()}") for kind in WINDOW_KINDS}


def add_shared_arguments(parser: argparse.ArgumentParser, *, select_per_airport: int, front_attention: str) -> None:
    """The inputs and the settings of a campaign that stages C and D share; ``select_per_airport`` and
    ``front_attention``: the stage's default (every campaign of the stage has held it)."""
    parser.add_argument("--prior", type=Path, required=True, help="the base: a prior_train run's directory")
    parser.add_argument("--instructions", type=Path, required=True, help="the labelled instruction artefact")
    parser.add_argument("--executor", type=Path, required=True, help="the directory of the artefact's executor spec")
    parser.add_argument("--windows", type=Path, required=True,
                        help="stage C's census (post_windows), whose conformance/edges.npz is the edge reference (D104)")
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT,
                        help="the CIFP procedures of the finals (prior §7 item 6)")
    parser.add_argument("--start-campaign", type=Path,
                        help="start from a round of this campaign, with --start-round (stage C: a campaign of stage C; "
                             "stage D: of stage C or D, D164, D218); left out: the base")
    parser.add_argument("--start-round", type=int, help="the round of --start-campaign whose weights the campaign starts "
                                                        "from")
    parser.add_argument("--rounds", type=int, required=True)
    add_window_counts(parser)
    parser.add_argument("--continuations", type=int, default=CONTINUATIONS, help="D221: the draws of a window (K)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prior-lr", type=float, required=True)
    parser.add_argument("--traffic-lr", type=float, required=True, help="the traffic modules' own (§2 item 5)")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY,
                        help=f"(default {WEIGHT_DECAY:g}, every campaign's)")
    parser.add_argument("--update-groups", type=int, required=True, help="the groups of an update")
    parser.add_argument("--select-per-airport", type=int, default=select_per_airport,
                        help=f"the selection readout's windows of each airport (default {select_per_airport}, every "
                             f"campaign's of the stage)")
    parser.add_argument("--front-attention", choices=FRONT_ATTENTIONS, default=front_attention,
                        help=f"D190 (2): how a window's copies read the front they hold once (copied: bit for bit; "
                             f"merged: no copy; default {front_attention}, every campaign's of the stage)")
    parser.add_argument("--clip-norm", type=float,
                        help="D168, D219: each update's gradient clipped to this norm (default: not clipped)")
    parser.add_argument("--epochs", type=int, default=1,
                        help="D169, D243: the passes over a round's groups, each in its own order (default: one)")
    parser.add_argument("--cpu-batches", type=int, default=0,
                        help="D191: of every --cpu-period batches by index, the first this many on the CPU workers")
    parser.add_argument("--cpu-period", type=int, default=1, help="D191: the rule's period, batches")
    parser.add_argument("--gpu-squares", type=int, default=0,
                        help="a batch whose sum of commanded aircraft squared reaches this is spoken on the speak device "
                             "(default 0: off)")
    parser.add_argument("--procedure-rules", choices=PROCEDURE_RULES, default=PROCEDURE_RULES[0],
                        help="the procedure masks' rules (vocabulary.masks.procedure.PROCEDURE_RULES): final 1-3 (default, "
                             "every campaign's before it), lpv-cone 1-4, full 1-6 (the legs before the FAF), final-go-around "
                             "1-3, 7-8 (the go-around and the approach after it), final-intercept-go-around 1-3, 7-9 "
                             "(and the 30 deg interception angle before the join), final-intercept-da 1-3, 8-11, 13 "
                             "(no straight run to the MAP after a go-around; go-around only before the DA point), "
                             "final-intercept-missed: final-intercept-da and rule 14 (under the missed approach "
                             "altitude a go-around climbs straight)")
    parser.add_argument("--speed-mask", choices=SPEED_MASKS, default=SPEED_MASKS[0],
                        help="the speed mask's rule (vocabulary.masks.speed.SPEED_MASKS): crossing (default, "
                             "every campaign's before it: the gap at the leader's crossing, beyond 5 NM), least-gap "
                             "(the least gap to the crossing at every distance, every word predicted), "
                             "ifr-separation (the separation mask in its place, and the speed floor; with "
                             "--procedure-rules final-intercept-missed only)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--speak-workers", type=int, default=1,
                        help="processes that speak a round's batches in parallel (Speakers; the same results)")
    parser.add_argument("--speak-device",
                        help="the speaking workers' device (default: --device); e.g. cpu beside a pass on cuda (D180)")
    parser.add_argument("--shared-speaking", action="store_true",
                        help="claim each batch before speaking it, so that helpers on other machines sharing the "
                             "campaign's directory (campaign_helper) speak the batches they claim (Context."
                             "speaking_holder; the same batches). Default: off, every batch spoken here")
    parser.add_argument("--pass-draws-on", choices=PASS_DRAWS_ON, default=PASS_DRAWS_ON[0],
                        help="where the pass builds its next update while the device runs this one (Context.pass_draws_on; "
                             "the same updates): cpu (default; each piece moved to --device at its step — an 8 GB "
                             "GPU holds no second packed update) or device (on --device: faster where the GPU holds "
                             "two updates, e.g. a rented 24 GB one)")


def add_stage_c_arguments(parser: argparse.ArgumentParser) -> None:
    """Stage C's own settings (`stage_c_settings`)."""
    parser.add_argument("--data-sentences", type=int, default=DATA_SENTENCES,
                        help=f"the data term's sentences of an update (default {DATA_SENTENCES}, every campaign's)")
    parser.add_argument("--batch-windows", type=int, default=BATCH_WINDOWS,
                        help=f"the windows flown in one batch (default {BATCH_WINDOWS}, every campaign's)")
    parser.add_argument("--traffic-hidden", type=int, default=TRAFFIC_HIDDEN,
                        help=f"the Traffic Attention's token network width (default {TRAFFIC_HIDDEN}, every campaign's)")
    parser.add_argument("--traffic-heads", type=int, default=TRAFFIC_HEADS,
                        help=f"the Traffic Attention's heads (default {TRAFFIC_HEADS}, every campaign's)")
    parser.add_argument("--select-seed", type=int, default=C_SELECT_SEED,
                        help=f"the seed of the selection readout's windows and numbers (default {C_SELECT_SEED}, C10's)")
    parser.add_argument("--data-weight", type=float, default=DATA_WEIGHT,
                        help="the data term's weight in each update (default: the code's before the setting; 0: read "
                             "without a gradient)")


def stage_c_settings(args: argparse.Namespace, start: dict[str, Any] | None) -> Settings:
    """Stage C's settings of `add_shared_arguments`' and `add_stage_c_arguments`' ``args`` with the start ``start``:
    standard GRPO and the one value left of each setting of an archived design (`round_settings.C_KEPT`)."""
    return Settings(rounds=args.rounds, per_kind=window_counts(args), batch_windows=args.batch_windows,
                    continuations=args.continuations, seed=args.seed, prior_lr=args.prior_lr,
                    traffic_lr=args.traffic_lr, weight_decay=args.weight_decay, update_groups=args.update_groups,
                    data_sentences=args.data_sentences, select_per_airport=args.select_per_airport,
                    traffic_hidden=args.traffic_hidden, traffic_heads=args.traffic_heads, start=start, method=GRPO,
                    select_seed=args.select_seed, clip_norm=args.clip_norm, epochs=args.epochs,
                    front_attention=args.front_attention, cpu_batches=args.cpu_batches, cpu_period=args.cpu_period,
                    gpu_squares=args.gpu_squares, data_weight=args.data_weight, procedure_rules=args.procedure_rules,
                    speed_mask=args.speed_mask,
                    **C_KEPT)
