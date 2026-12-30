"""What a post-training campaign is: its constants, its settings (`Settings`), what every round reads (`Context`,
`open_context`) and the traffic-window loop of a batch (`batch_loop`).

Design: vocabulary.md §6 (D73, D111); prior.md §7 (D119); post_training.md §2 (D29, D36, D37, D76, D94, D103, D114,
D132, D157, D162, D168, D169, D171, D173, D231); multi_control.md §3.1, §4 (D146, D150, D190, D191, D221, D232,
D236, D249, D253).
"""

from __future__ import annotations


import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ts_transformer.autopilot.start import Start

from traffic_windows.motion import NO_MOVE, Move
from ts_transformer.campaign.grpo_round import HEATED
from ts_transformer.campaign.window_loop import LoopInputs, WindowLoop
from labeller.air import AirportWinds
from labeller.artefact import closed_loop_sentences, load_spec, signals_flights
from labeller.faults import faulty_of
from vocabulary.masks.contracts import DEFAULT_CONTRACT, MaskContract, Rule, contract
from vocabulary.masks.forced import ForcedGoAround
from vocabulary.masks.terrain import with_lookahead
from executor.variation import VariationSetting
from traffic_windows.traffic_levels import ARRIVALS_ONLY, RecordedTraffic
from traffic_windows.answering import BY_RULES, recorded_losses_of
from vocabulary.words import Words
from ts_transformer.multi.spacing import RECORD, WASTE_REFERENCES
from ts_transformer.post.branches import EQUAL, GROUP_WEIGHTS, EasyWindows, SHORTFALL_PER_RECORD, SHORTFALL_SCALES, SHORTFALL_SECONDS, SPREAD
from ts_transformer.post.fault_census import fault_rows
from ts_transformer.post.conformance import census_edges
from ts_transformer.post.loss import DATA_WEIGHT, KL_WEIGHT, START_RECORDED, START_SCORES
from traffic_windows.runways import airport_separation
from traffic_windows.kind_names import COMPRESSED, INSERTED, LEADER_MOVED, MOVED_START, REAL
from traffic_windows.scene import Held, Window, commandable_windows, scenes_of
from traffic_windows.commandable import split_not_commandable
from ts_transformer.campaign.flyable import flyable_anchors
from ts_transformer.prior.cache import FRONT_ATTENTIONS, MERGED
from ts_transformer.prior.checkpoint import OpenedPrior, open_prior
from ts_transformer.prior.model import Prior
from ts_transformer.prior.train import DECAY_SCOPES, DECAY_WEIGHTS
from labeller.procedure import airport_finals
from ts_transformer.prior.source import ArtefactSource, artefact_winds
from ts_transformer.prior.speaker import MOST_GO_AROUNDS


CAMPAIGN_SCHEMA = "ts-post-train-v1"


POST_CHECKPOINT_SCHEMA = "ts-post-checkpoint-v2"


#: The kinds of window of a round, in the order the draw builds them (`draw_round`): the compressed windows last, so
#: that a round without them draws every other window with the same random numbers as a round with them.
KINDS = (REAL, INSERTED, LEADER_MOVED, MOVED_START, COMPRESSED)


#: How a round trains (`Settings.method`): standard GRPO (each window's runs one group, the clipped surrogate).
GRPO = "grpo"


METHODS = (GRPO,)


#: The archived methods: branch groups, the landed instruction sequences and the value function, refused by name.
ARCHIVE = "not in this repository"


ARCHIVED_METHODS = ("branch", "landed", "value")


#: The interval of the branch points of branch training, s: the value of the archived ``branch_every_s`` that every
#: campaign records.
BRANCH_EVERY_S = 120.0


#: The settings of designs that later ones replaced, archived 2026-11-06 (the user: no campaign since mid-October used
#: them). The fields stay, as every campaign records them; a campaign holds the one value left (`require_kept`).
SUPERSEDED = "not in this repository"


#: Stage C's one value left of each such setting: none since the group weight came back (the user 2026-11-25: `EQUAL`
#: for the mixed forced go-around, so that a group tied but for the forced runs' 0.9 is not scaled up to ±1).
C_KEPT: dict[str, Any] = {}

#: How a campaign started from a round of another takes that round's traffic modules (`Settings.start_traffic`): `KEPT`,
#: every weight of the round; `NEW`, the round's prior alone, with new zero-output Traffic Attention modules (a new set
#: of traffic features, post-edges-v2: the round's modules read another input).
KEPT, NEW = "kept", "new"
START_TRAFFIC = (KEPT, NEW)
#: The model the KL term pulls toward (`Settings.kl_reference`; the user 2026-12-17): `BASE`, the base model (no
#: traffic module); `START`, the campaign's start model (`round_loop.campaign_start`, with its traffic modules).
BASE, START = "base", "start"
KL_REFERENCES = (BASE, START)
#: How a campaign gives the margin shortfall (`Settings.shortfall_credit`, `MultiSettings.shortfall_credit`): `TIED`, a
#: term of tied groups, one number a sentence (D301); `ROWS`, in every group, row by row (D325,
#: `post.branches.row_shortfall`).
TIED, ROWS = "tied", "rows"
SHORTFALL_CREDITS = (TIED, ROWS)
#: The order of a pass's groups files (`Settings.update_order`, `MultiSettings.update_order`; `round_pass.update_pairs`):
#: `DRAWN`, in the order their batches were drawn, which is kind after kind of window (`round_draw.draw_windows`,
#: `multi_draw.draw_windows`), so that a round's updates run in blocks of one kind; `SHUFFLED`, in an order the pass's
#: numbers draw, so that the kinds alternate every few updates. Each file's groups are shuffled in both.
DRAWN, SHUFFLED = "drawn", "shuffled"
UPDATE_ORDERS = (DRAWN, SHUFFLED)


#: The paths among a campaign's inputs (``campaign.json``), read as this checkout reads them (`inputs_here`).
INPUT_PATHS = ("prior", "instructions", "executor", "windows", "procedure_root")


@dataclass(frozen=True)
class CampaignPaths:
    """A campaign's input paths (`INPUT_PATHS`, in that order): the base (stage B's prior), the instruction artefact,
    the executor spec, the window census and the procedure data. `of` reads them from a campaign's inputs as this
    checkout reads them (`round_loop.inputs_here`); a campaign's own launch builds them from its arguments and records
    them (`recorded`). The census's edge reference is `edges_reference` (`post.conformance.census_edges`)."""

    prior: Path
    instructions: Path
    executor: Path
    windows: Path
    procedure_root: Path

    @classmethod
    def of(cls, inputs: Mapping[str, Any]) -> "CampaignPaths":
        """The paths of a campaign's ``inputs`` (``campaign.json``'s, as `round_loop.inputs_here` gives them)."""
        return cls(*(Path(inputs[key]) for key in INPUT_PATHS))

    @property
    def edges_reference(self) -> Path:
        return census_edges(self.windows)

    def recorded(self) -> dict[str, str]:
        """The paths as a campaign's ``inputs`` record them, in `INPUT_PATHS`' order."""
        return {key: str(getattr(self, key)) for key in INPUT_PATHS}


#: where the pass builds its next update (`Context.pass_draws_on`): the CPU (the first, the default) or the device.
PASS_DRAWS_ON = ("cpu", "device")


#: The reader's name in the claim of a campaign's val read (the one read of the val days; `campaign_validation`'s, named
#: here so that a raise of the rounds is refused once the claim is made).
CLAIM_READER = "post_validation"


def require_kept(settings: Any, kept: Mapping[str, Any]) -> None:
    """Refuse by name a setting of an archived design (`SUPERSEDED`): ``kept`` holds the one value left of each."""
    changed = {key: getattr(settings, key) for key, value in kept.items() if getattr(settings, key) != value}
    if changed:
        raise ValueError(f"{changed}: the settings of designs replaced later, archived ({SUPERSEDED}); only {dict(kept)}")


def require_forced(settings: Any, draws: int | None = None) -> None:
    """The forced go-around (`Settings.forced_go_around`, `MultiSettings.forced_go_around`) is given exactly when the
    campaign's mask contract has one (`MaskContract.forced`: rule 103 or 105), in its form (``runs`` and ``weight``
    exactly under rule 105), its forced runs fewer than a group's ``draws`` (stage C's continuations; None: a stage
    without the mixed form, which refuses rule 105); refused by name otherwise."""
    forced, rule = settings.forced_go_around, settings.masks.forced
    if (forced is not None) != (rule is not None):
        raise ValueError(f"forced_go_around {forced} goes with a mask contract that has a forced go-around (rule 103 "
                         f"or 105), and the contract {settings.mask_contract} " + ("has" if rule else "has not") + " one")
    if forced is None:
        return
    if forced.mixed != (rule == Rule.FORCED_GO_AROUND_MIXED):
        raise ValueError(f"forced_go_around {forced}: runs and weight are given under rule 105 and only there (the "
                         f"contract {settings.mask_contract} has rule {int(rule)})")
    if forced.mixed:
        if draws is None:
            raise ValueError(f"the mixed forced go-around (rule 105) is built for stage C only: {settings.mask_contract}")
        forced.forced_runs(draws)                  # fewer forced runs than a group's


def require_shared(settings: Any) -> None:
    """The checks that stage C's `Settings` and stage D's `MultiSettings` share, each the same for both: a start is a
    round of a campaign, an archived method is refused by name, at least one pass a round, the front attention one of
    `FRONT_ATTENTIONS`, the device rule's CPU batches within their period, `gpu_squares` 0 or more, the decay scope one
    of `prior.train.DECAY_SCOPES`."""
    if settings.start is not None and set(settings.start) != {"campaign", "round", "checkpoint_sha256"}:
        raise ValueError(f"a start is its campaign, round and checkpoint_sha256, not {sorted(settings.start)}")
    if settings.method in ARCHIVED_METHODS:
        raise ValueError(f"method {settings.method!r} is archived ({ARCHIVE})")
    if settings.epochs < 1:
        raise ValueError(f"epochs {settings.epochs}: at least one pass a round")
    if settings.front_attention not in FRONT_ATTENTIONS:
        raise ValueError(f"front_attention {settings.front_attention!r} is none of {FRONT_ATTENTIONS}")
    if not 0 <= settings.cpu_batches <= settings.cpu_period or settings.cpu_period < 1:
        raise ValueError(f"cpu_batches {settings.cpu_batches} of every cpu_period {settings.cpu_period}: a period of 1 "
                         f"or more, at most its batches on the CPU")
    if settings.gpu_squares < 0:
        raise ValueError(f"gpu_squares {settings.gpu_squares}: 0 (off) or more")
    if settings.decay_scope not in DECAY_SCOPES:
        raise ValueError(f"decay_scope {settings.decay_scope!r} is none of {DECAY_SCOPES}")


def require_update_order(settings: Any) -> None:
    """The order of the pass's groups files (`Settings.update_order`, `MultiSettings.update_order`) is one of
    `UPDATE_ORDERS`; refused by name otherwise."""
    if settings.update_order not in UPDATE_ORDERS:
        raise ValueError(f"update_order {settings.update_order!r} is none of {UPDATE_ORDERS}")


def require_start_scores(settings: Any) -> None:
    """How the pass start scores the words drawn (`Settings.start_scores`, `MultiSettings.start_scores`) is one of
    `post.loss.START_SCORES`; `START_RECORDED` not with the mixed forced go-around (rule 105: a forced word is drawn
    from the forced mask, its record keeps the lawful one, so the two log-probabilities differ); refused by name
    otherwise."""
    if settings.start_scores not in START_SCORES:
        raise ValueError(f"start_scores {settings.start_scores!r} is none of {START_SCORES}")
    if settings.start_scores == START_RECORDED and settings.forced_go_around is not None \
            and settings.forced_go_around.mixed:
        raise ValueError(f"start_scores {START_RECORDED!r} with the mixed forced go-around (rule 105): a forced word's "
                         f"recorded probability is the forced mask's, its record the lawful one's")


def require_tied_terms(settings: Any, *, read: bool) -> None:
    """The checks of the spacing waste's and the margin shortfall's settings that stage C's `Settings` and stage D's
    `MultiSettings` share: no weight or margin negative, a waste reference of `WASTE_REFERENCES`, a cap above 0 or
    None, a shortfall weight above 0 only with a shortfall margin. ``read``: whether the campaign's batch records hold
    the terms' sums (stage D's `multi_settings.reversals_read`: not with points' values; stage C's always); a weight
    above 0 is refused without it."""
    if settings.waste_weight < 0.0 or settings.waste_weight and not read:
        raise ValueError(f"waste_weight {settings.waste_weight:g} (D277): not negative, and above 0 only with no "
                         f"value_depths_s")
    if settings.waste_margin < 0.0:
        raise ValueError(f"waste_margin {settings.waste_margin:g} (D282): not negative")
    if settings.waste_reference not in WASTE_REFERENCES:
        raise ValueError(f"waste_reference {settings.waste_reference!r} (D298) is none of {WASTE_REFERENCES}")
    if settings.waste_cap is not None and not settings.waste_cap > 0.0:
        raise ValueError(f"waste_cap {settings.waste_cap:g} (D298): above 0, or None")
    if settings.shortfall_margin < 0.0:
        raise ValueError(f"shortfall_margin {settings.shortfall_margin:g} (D301): not negative")
    if (settings.shortfall_weight < 0.0 or settings.shortfall_weight
            and not (read and settings.shortfall_margin)):
        raise ValueError(f"shortfall_weight {settings.shortfall_weight:g} (D301): not negative, and above 0 only with "
                         f"no value_depths_s and a shortfall_margin above 0")
    if settings.shortfall_scale not in SHORTFALL_SCALES or (settings.shortfall_scale == SHORTFALL_PER_RECORD
                                                            and not settings.shortfall_margin):
        raise ValueError(f"shortfall_scale {settings.shortfall_scale!r}: one of {SHORTFALL_SCALES}, "
                         f"{SHORTFALL_PER_RECORD!r} only with a shortfall_margin above 0")
    if settings.group_weight not in GROUP_WEIGHTS:
        raise ValueError(f"group_weight {settings.group_weight!r} is none of {GROUP_WEIGHTS}")
    if settings.shortfall_credit not in SHORTFALL_CREDITS:
        raise ValueError(f"shortfall_credit {settings.shortfall_credit!r} is none of {SHORTFALL_CREDITS}")
    if settings.shortfall_credit == ROWS and not (settings.shortfall_margin and settings.group_weight == EQUAL):
        raise ValueError(f"shortfall_credit {ROWS!r} (D325) only with a shortfall_margin above 0 and the group "
                         f"weight {EQUAL!r}, not {settings.shortfall_margin:g} and {settings.group_weight!r}")


@dataclass(frozen=True, kw_only=True)
class Settings:
    """What a campaign is: everything a resume must find the same.

    A default is what a new campaign takes, the newest design; a record without a field is refused by name and the
    field is added to it explicitly (`record_fields`, `round_loop.settings_of`)."""

    rounds: int
    per_kind: dict[str, int]
    batch_windows: int
    continuations: int
    seed: int
    prior_lr: float
    traffic_lr: float
    weight_decay: float
    update_groups: int
    data_sentences: int
    select_per_airport: int
    traffic_hidden: int
    traffic_heads: int
    #: The model the campaign starts from (`campaign_start`): None, the base model with zero-output Traffic Attention
    #: modules; or a round of another campaign on the same base — ``campaign`` (its directory, repo-relative),
    #: ``round`` and ``checkpoint_sha256`` (the bytes it started from).
    start: dict[str, Any] | None
    #: How a round trains (`METHODS`): `GRPO` (each window drawn ``continuations`` times, its runs one group).
    method: str
    #: The seed of the selection readout's windows and random numbers (`selection_windows`, `read_batch`), apart from
    #: the campaign's: a campaign started from a round takes another seed and still reads the select windows and
    #: numbers of its source (the first stage C campaign's: 1337, as its seed).
    select_seed: int
    #: The norm each update's gradient is clipped to before the optimizer's step (`post.loss.passes`), or None:
    #: not clipped.
    clip_norm: float | None = None
    #: The surrogate's dual clip c (`post.loss.update_step`, as stage D's `MultiSettings.dual_clip`): a word of negative
    #: advantage counts at most c times its advantage, however far its ratio has risen; None: none. Stage C since the
    #: user 2026-12-08 (the positions in GRPO: a position's ratio rose to 1.6e14 in round 1 of the first campaign).
    dual_clip: float | None = None
    #: The passes over a round's groups (`post.loss.passes`), each in its own order.
    epochs: int = 1
    #: The settings of the archived branch method (`ARCHIVE`): every campaign records them, so they stay here, and
    #: only their values without branch points (False, `BRANCH_EVERY_S`) are accepted.
    segment_only: bool = False
    branch_every_s: float = BRANCH_EVERY_S
    #: The settings of the archived value method (`ARCHIVE`): every campaign records them, so they stay
    #: here, and only their values without a value function (None, None, False, None) are accepted.
    value_lr: float | None = None
    value_warmup: int | None = None
    advantage_centering: bool = False
    value_epochs: int | None = None
    #: how a window's copies (GRPO's runs flown together) read the front of the speaker's cache that they hold once
    #: (`FRONT_ATTENTIONS`): `MERGED`, read once for them all (a sum's last bits may move; the user 2026-11-28);
    #: `COPIED`, copied back a layer at a time (every campaign's of stage C before).
    front_attention: str = MERGED
    #: of every ``cpu_period`` batches of a round, by index, the first ``cpu_batches`` drawn by the CPU speaking workers
    #: (`batch_device`), the others on the speak device; the selection readout on the speak device alone, every round
    #: alike. A resume may change it, as it may change the rounds (`RESUME_MAY_CHANGE`). The default: every batch on the
    #: speak device.
    cpu_batches: int = 0
    cpu_period: int = 1
    #: a batch whose `window_squares` reach this number is drawn on the speak device whatever the rule gives it
    #: (`batch_kinds`); a resume may change it as the rule. The default 0: no batch moved.
    gpu_squares: int = 0
    #: each group's weight in the pass (`round_pass.group_scale`): `SPREAD` (GRPO's division by the rewards' standard
    #: deviation; every campaign from 2026-10-18 to 2026-11-25) or `EQUAL` (as they are: the user 2026-11-25, with the
    #: mixed forced go-around); the default `EQUAL`, the old code's
    group_weight: str = EQUAL
    #: the data term's weight in each update (`post.loss.update_step`; as stage D's `MultiSettings.data_weight`): at 0
    #: the term is read without a gradient. The default `DATA_WEIGHT`.
    data_weight: float = DATA_WEIGHT
    #: the mask contract of the campaign's window loops, by name (`vocabulary.masks.contracts`; as stage D's
    #: `MultiSettings.mask_contract`): every reader of the campaign flies under it (`masks`). Required; a record before
    #: the contracts holds the mask groups ``masks`` and reads as their contract (`contracts.settings_record`, the
    #: user 2026-11-21).
    mask_contract: str
    #: which kinds of recorded aircraft the campaign's scenes hold (`traffic_windows.traffic_levels`; as stage D's
    #: `MultiSettings.recorded_traffic`): every reader of the campaign's windows reads them. The default `ARRIVALS_ONLY`, every
    #: campaign's before 2026-11-20; a record without it reads as it (the standing permission of 2026-10-07).
    recorded_traffic: RecordedTraffic = ARRIVALS_ONLY
    #: the executor variation of every loop of the campaign (`executor.variation.VariationSetting`; as stage D's
    #: `MultiSettings.executor_variation`). The default None: every flight the spec's values, every campaign's before
    #: 2026-11-21; a record without it reads as it (the standing permission of 2026-10-07).
    executor_variation: VariationSetting | None = None
    #: the forced go-around of the campaign's training rounds (`vocabulary.masks.forced.ForcedGoAround`), given exactly
    #: when the mask contract has a forced go-around (rule 103 or 105). The default None: no aircraft forced, every campaign's before
    #: 2026-11-21; a record without it reads as it (the standing permission of 2026-10-07).
    forced_go_around: ForcedGoAround | None = None
    #: who answers for a loss with a recorded aircraft (`traffic_windows.answering.RECORDED_LOSSES`; as stage D's
    #: `MultiSettings.recorded_losses`): every loop of the campaign flies under it (`Context.recorded_losses`). The
    #: default `BY_RULES`, every campaign's before 2026-11-22; a record without it reads as it (the standing permission
    #: of 2026-10-07).
    recorded_losses: str = BY_RULES
    #: the weight of the pull to the base (the KL term) in each update (`post.loss.update_step`; as stage D's
    #: `MultiSettings.kl_weight`). The default `KL_WEIGHT`, every campaign's before 2026-11-22; a record without it
    #: reads as it (the standing permission of 2026-10-07).
    kl_weight: float = KL_WEIGHT
    #: the weight of that pull on the rows of the easy windows (`post.loss`, "The pull of the easy windows"; the user
    #: 2026-12-30), and the landed runs of its ``continuations`` runs from which a window is easy (`Settings.easy`).
    #: Such a window's group is then trained on without an advantage too. The weight's default None: ``kl_weight`` on
    #: every row, every campaign's before.
    kl_easy_weight: float | None = None
    kl_easy_landed: int = 7
    #: how the campaign takes its start's traffic modules (`START_TRAFFIC`; `round_loop.campaign_start`), given `NEW`
    #: only with a ``start``. The default `KEPT`, every campaign's before 2026-11-23; a record without it reads as it
    #: (the standing permission of 2026-10-07).
    start_traffic: str = KEPT
    #: the margin k of the margin shortfall, a share of the separation minimum (as stage D's
    #: `MultiSettings.shortfall_margin`, D301): every training loop counts each commanded aircraft's shortfall under
    #: 1 + k (`window_loop`'s module docstring). The default 0: none counted, every campaign's before 2026-11-23; a
    #: record without it reads as it (the standing permission of 2026-10-07).
    shortfall_margin: float = 0.0
    #: the weight λ_m of the margin shortfall of a group whose rewards are all the same
    #: (`post.branches.Group.shortfall_advantages`; as stage D's `MultiSettings.shortfall_weight`), above 0 only with a
    #: ``shortfall_margin``. The default 0: none, as ``shortfall_margin``.
    shortfall_weight: float = 0.0
    #: the weight λ_waste of the spacing waste of a group whose rewards are all the same and whose aircraft landed in
    #: every draw (`post.branches.Group.waste_advantages`; as stage D's `MultiSettings.waste_weight`, D277). The default
    #: 0: none, as ``shortfall_margin``.
    waste_weight: float = 0.0
    #: the spacing waste's margin, reference and cap (`multi.spacing`; as stage D's `MultiSettings.waste_margin`,
    #: ``waste_reference``, ``waste_cap``: D282, D298). The defaults 0, `RECORD`, None: the waste every campaign's
    #: groups held before 2026-11-23, as ``shortfall_margin``.
    waste_margin: float = 0.0
    waste_reference: str = RECORD
    waste_cap: float | None = None
    #: how the margin shortfall is given (`SHORTFALL_CREDITS`; D325): `ROWS` only with a ``shortfall_margin`` and the
    #: group weight `EQUAL`. The default `TIED`, every campaign's before 2026-11-26; a record without it reads as it (the
    #: standing permission of 2026-10-07).
    shortfall_credit: str = TIED
    #: the unit of a sentence's margin shortfall in its group (`post.branches.SHORTFALL_SCALES`; as stage D's
    #: `MultiSettings.shortfall_scale`): `SHORTFALL_PER_RECORD` only with a ``shortfall_margin``. The default
    #: `SHORTFALL_SECONDS`, every campaign's before 2026-11-28; a record without it reads as it (the standing permission
    #: of 2026-10-07).
    shortfall_scale: str = SHORTFALL_SECONDS
    #: the runs added to a round's window whose commanded aircraft failed in every one of its ``continuations`` runs
    #: (as stage D's `MultiSettings.failed_extra_draws`, D290; `grpo_round.sampled_round`): the added runs join the
    #: window's group. The default 0: none, every campaign's before 2026-11-27; a record without it reads as it (the
    #: standing permission of 2026-10-07).
    failed_extra_draws: int = 0
    #: the speakers' temperature of the runs added to a failed window (`grpo_round.sampled_round`'s
    #: ``failed_extra_temperature``; the loss weighs their words by it, `post.loss`, "Words drawn at a temperature"):
    #: other than 1 only with ``failed_extra_draws``. The default 1: the model's own distribution, every campaign's
    #: before 2026-12-12 (the user: a window failed in every run is landed by runs at 2).
    failed_extra_temperature: float = 1.0
    #: a window is given the added runs when a commanded aircraft landed in at most this many of its
    #: ``continuations`` runs (`grpo_round.sampled_round`'s ``failed_extra_landed``; the user 2026-12-18, "只对难窗口多加跑"):
    #: below ``continuations``, above 0 only with ``failed_extra_draws``. The default 0: failed in every run, every
    #: campaign's before 2026-12-18.
    failed_extra_landed: int = 0
    #: the columns the runs added to a failed window draw at ``failed_extra_temperature``, by name
    #: (`grpo_round.HEATED`; the others at 1): some only at a temperature other than 1. The default "all": every
    #: column, every campaign's before 2026-12-13 (the user: the heading and speed words alone).
    failed_extra_heated: str = "all"
    #: the weight λ_s of the success term (`post.loss`, "The success term"; the user 2026-12-17, "成功样本蒸馏"): the
    #: negative log-probability of each landed sentence of a group that landed in no more than ``distil_share`` of its
    #: runs (`post.branches.distil_marks`), not clipped. Above 0 only with words drawn at 1 (``failed_extra_temperature``
    #: 1) and no forced go-around. The default 0: none, every campaign's before 2026-12-17.
    distil_weight: float = 0.0
    #: the largest share of its runs a group may land in for its landed sentences to be the success term's (above 0,
    #: at most 1). The default 0.25 (the user 2026-12-17).
    distil_share: float = 0.25
    #: the model the KL term pulls toward (`KL_REFERENCES`), `START` only with a ``start``. The default `BASE`, every
    #: campaign's before 2026-12-17.
    kl_reference: str = BASE
    #: the hard list (`hard_list.hard_list_setting`: the file's ``path`` and ``sha256``) and the windows of each kind that
    #: a round draws from it, beside its ``per_kind`` (`round_draw.draw_with_hard`; the user 2026-12-28): given together.
    #: The default None: none, every campaign's before 2026-12-28.
    hard_list: dict[str, str] | None = None
    hard_per_kind: dict[str, int] | None = None
    #: the learning rate of the taught pass after a round's pass (`taught_pass`; the user 2026-12-28): the landed
    #: sentences of the windows given added runs, teacher-forced. Above 0 only with ``failed_extra_draws``, words drawn
    #: at 1 (``failed_extra_temperature`` 1), no forced go-around and no success term. The default 0: no such pass,
    #: every campaign's before 2026-12-28.
    teach_lr: float = 0.0
    #: the order of the pass's groups files (`UPDATE_ORDERS`; `round_pass.update_pairs`). The default `DRAWN`, every
    #: campaign's before 2026-11-28; a record without it reads as it (the standing permission of 2026-10-07).
    update_order: str = DRAWN
    #: the parameters the weight decay shrinks (`prior.train.DECAY_SCOPES`; `round_loop.start_model`): `DECAY_WEIGHTS`,
    #: no bias, norm gain or embedding table (the user 2026-11-28; every campaign's before: `DECAY_ALL`).
    decay_scope: str = DECAY_WEIGHTS
    #: how the pass start scores the words drawn (`post.loss.START_SCORES`; `post.loss.PassStart.scores`):
    #: `START_RECORDED`, the speaker's own log-probabilities (the user 2026-11-28; not with rule 105: give `START_READ`,
    #: its model read again, every campaign's before).
    start_scores: str = START_RECORDED
    #: at ``data_weight`` 0, whether the data term is still read in each update, without a gradient, as a readout of
    #: how the model says the real sentences (the pass record's ``data``). False (the user 2026-11-28): not read, no
    #: batch of the data drawn, no forward, the record without ``data`` (as stage D's); every campaign before read it.
    #: Above ``data_weight`` 0 the data term is a term of the loss and is read either way.
    data_readout: bool = False

    def __post_init__(self) -> None:
        contract(self.mask_contract)                 # a name no contract has is refused here
        if self.start_traffic not in START_TRAFFIC or (self.start_traffic == NEW and self.start is None):
            raise ValueError(f"start_traffic {self.start_traffic!r}: one of {START_TRAFFIC}, {NEW!r} only with a start")
        recorded_losses_of(self.recorded_losses)
        if not self.kl_weight >= 0.0:
            raise ValueError(f"kl_weight {self.kl_weight:g}: 0 or more")
        if self.kl_easy_weight is None and self.kl_easy_landed != Settings.kl_easy_landed:
            raise ValueError(f"kl_easy_landed {self.kl_easy_landed}: only with kl_easy_weight")
        if self.kl_easy_weight is not None and not (self.kl_easy_weight >= 0.0 and
                                                    self.failed_extra_landed < self.kl_easy_landed
                                                    <= self.continuations):
            raise ValueError(f"kl_easy_weight {self.kl_easy_weight:g}: 0 or more, with kl_easy_landed "
                             f"{self.kl_easy_landed} above failed_extra_landed {self.failed_extra_landed} and at most "
                             f"continuations {self.continuations}")
        require_tied_terms(self, read=True)
        object.__setattr__(self, "recorded_traffic", RecordedTraffic.of(self.recorded_traffic))
        object.__setattr__(self, "executor_variation", VariationSetting.of(self.executor_variation))
        object.__setattr__(self, "forced_go_around", ForcedGoAround.of(self.forced_go_around))
        require_forced(self, self.continuations)
        if COMPRESSED not in self.per_kind:      # a record without the compressed kind reads as no compressed windows
            object.__setattr__(self, "per_kind", {**self.per_kind, COMPRESSED: 0})
        if set(self.per_kind) != set(KINDS) or min(self.per_kind.values()) < 0 or not any(self.per_kind.values()):
            raise ValueError(f"a count of each kind of window {KINDS}, none negative, not all zero")
        if min(self.rounds, self.batch_windows, self.continuations, self.update_groups, self.data_sentences,
               self.select_per_airport) <= 0:
            raise ValueError("rounds, batch windows, continuations, groups an update, data sentences and select windows "
                             "are positive")
        require_shared(self)
        if self.method not in METHODS:
            raise ValueError(f"method {self.method!r} is none of {METHODS}")
        if (self.segment_only, self.branch_every_s) != (False, BRANCH_EVERY_S):
            raise ValueError(f"segment_only and branch_every_s are the archived branch method's ({ARCHIVE})")
        if (self.value_lr, self.value_warmup, self.advantage_centering, self.value_epochs) != (None, None, False, None):
            raise ValueError(f"value_lr, value_warmup, advantage_centering and value_epochs are the archived value "
                             f"method's ({ARCHIVE})")
        if self.method == GRPO and self.continuations < 2:
            raise ValueError(f"with method {GRPO!r}: continuations (the draws of a window) at least 2, not "
                             f"{self.continuations}")
        if self.clip_norm is not None and not self.clip_norm > 0:
            raise ValueError(f"clip_norm {self.clip_norm} is positive, or None (not clipped)")
        if self.dual_clip is not None and not self.dual_clip > 1:
            raise ValueError(f"dual_clip {self.dual_clip}: above 1, or None (no dual clip)")
        require_kept(self, C_KEPT)
        if self.group_weight == SPREAD and self.forced_go_around is not None and self.forced_go_around.mixed:
            raise ValueError(f"the group weight {SPREAD!r} with the mixed forced go-around (rule 105): a group tied but "
                             f"for the forced runs' weight would be scaled up to ±1 (the user 2026-11-25: {EQUAL!r})")
        if self.failed_extra_draws < 0:
            raise ValueError(f"failed_extra_draws {self.failed_extra_draws} (D290): not negative")
        if not 0 <= self.failed_extra_landed < self.continuations or self.failed_extra_landed and \
                not self.failed_extra_draws:
            raise ValueError(f"failed_extra_landed {self.failed_extra_landed}: 0 or more, below continuations "
                             f"{self.continuations}, and above 0 only with failed_extra_draws")
        if not self.failed_extra_temperature > 0.0 or self.failed_extra_temperature != 1.0 and \
                not self.failed_extra_draws:
            raise ValueError(f"failed_extra_temperature {self.failed_extra_temperature:g}: above 0, and other than 1 "
                             f"only with failed_extra_draws")
        if self.failed_extra_heated not in HEATED or self.failed_extra_heated != "all" and \
                self.failed_extra_temperature == 1.0:
            raise ValueError(f"failed_extra_heated {self.failed_extra_heated!r}: one of {sorted(HEATED)}, other than "
                             f"'all' only at a failed_extra_temperature other than 1")
        if not self.distil_weight >= 0.0 or not 0.0 < self.distil_share <= 1.0:
            raise ValueError(f"distil_weight {self.distil_weight:g} (0 or more) and distil_share {self.distil_share:g} "
                             f"(above 0, at most 1)")
        if self.distil_weight > 0.0 and (self.failed_extra_temperature != 1.0 or self.forced_go_around is not None):
            raise ValueError(f"distil_weight {self.distil_weight:g}: the success term reads words drawn at 1 only, not "
                             f"with failed_extra_temperature {self.failed_extra_temperature:g} or a forced go-around")
        if (self.hard_list is None) != (self.hard_per_kind is None):
            raise ValueError("hard_list and hard_per_kind go together: a list and the windows drawn from it")
        if self.hard_per_kind is not None and (set(self.hard_per_kind) != set(KINDS)
                                               or min(self.hard_per_kind.values()) < 0
                                               or not any(self.hard_per_kind.values())):
            raise ValueError(f"hard_per_kind {self.hard_per_kind}: a count of each kind of window {KINDS}, none "
                             f"negative, not all zero")
        if not self.teach_lr >= 0.0:
            raise ValueError(f"teach_lr {self.teach_lr:g}: 0 (no taught pass) or more")
        if self.teach_lr > 0.0 and (not self.failed_extra_draws or self.failed_extra_temperature != 1.0
                                    or self.forced_go_around is not None or self.distil_weight > 0.0):
            raise ValueError(f"teach_lr {self.teach_lr:g}: only with failed_extra_draws at failed_extra_temperature 1, "
                             f"no forced go-around and distil_weight 0")
        if self.kl_reference not in KL_REFERENCES or (self.kl_reference == START and self.start is None):
            raise ValueError(f"kl_reference {self.kl_reference!r}: one of {KL_REFERENCES}, {START!r} only with a start")
        if self.failed_extra_draws and self.forced_go_around is not None and self.forced_go_around.mixed:
            raise ValueError(f"failed_extra_draws {self.failed_extra_draws} (D290) with the mixed forced go-around (rule "
                             f"105): whether an added run is forced is not decided")
        if not self.data_weight >= 0:
            raise ValueError(f"data_weight {self.data_weight}: 0 (the data term read without a gradient) or more")
        require_update_order(self)
        require_start_scores(self)

    @property
    def easy(self) -> EasyWindows | None:
        """Which windows are easy for the pull (``kl_easy_weight``, ``kl_easy_landed``); None: one weight of it."""
        return None if self.kl_easy_weight is None else EasyWindows(self.continuations, self.kl_easy_landed)

    @property
    def masks(self) -> MaskContract:
        """The mask contract the campaign's loops apply (``mask_contract``)."""
        return contract(self.mask_contract)


@dataclass(kw_only=True)
class Context:
    """What every round reads: the artefact and the executor spec, the base, the airports' rules and each split's
    windows with what flying them reads (``splits``: "train" and "select", each a mapping of ``windows``, ``sentences``,
    ``flights``, ``signals`` by key, ``faults`` and ``start``, its opened `Start`), and the data term's sentences
    (``data``)."""

    instructions: Path
    executor: Path
    edges_reference: Path
    device: torch.device
    words: Words
    interval_s: float
    base: Prior
    base_identity: dict[str, Any]
    geometries: Mapping[str, Any]
    finals: Mapping[str, Any]
    splits: Mapping[str, Mapping[str, Any]]
    data: Sequence[Any]
    #: a formal campaign's context (`open_context`'s ``formal``): a start from a smoke campaign is refused
    formal: bool = False
    #: the runs of standard GRPO flown in one loop (`grpo_round.sampled_round`'s ``draws_together``; stage D's
    #: ``--draws-together``, a process option: the runs are the same at any value). One: one loop a run.
    draws_together: int = 1
    #: the rows of the points' copies (points' values) flown in one loop at most (`grpo_round.sampled_round`'s
    #: ``copy_rows``; stage D's ``--copy-rows``, a process option: the values are the same at any value). None: all a
    #: run's copies in one loop.
    copy_rows: int | None = None
    #: the speakers' temperature in a readout's window loops (`batch_loop`; prior D121: the logits divided by it); 1, the
    #: default: the model's own distribution, as every campaign reads it. Only the ceiling readout sets another
    #: (`campaign_ceiling --temperature`, multi-aircraft control D287); the speaking of a round does not read it.
    readout_temperature: float = 1.0
    #: the mask contract of every window loop of the context (`LoopInputs.masks`): the campaign's setting
    #: (`Settings.masks`, `MultiSettings.masks`), given to `open_context`
    masks: MaskContract = DEFAULT_CONTRACT
    #: the recorded traffic of the context's scenes (`split_data`): the campaign's setting (`Settings.recorded_traffic`,
    #: `MultiSettings.recorded_traffic`), given to `open_context`
    recorded_traffic: RecordedTraffic = ARRIVALS_ONLY
    #: who answers for a loss with a recorded aircraft in every loop of the context (`LoopInputs.recorded_losses`):
    #: the campaign's setting (`Settings.recorded_losses`, `MultiSettings.recorded_losses`), given to `open_context`
    recorded_losses: str = BY_RULES
    #: the executor variation of every loop of the context (`Start.moved`): the campaign's setting
    #: (`Settings.executor_variation`, `MultiSettings.executor_variation`), given to `open_context`
    variation: VariationSetting | None = None
    #: the estimate of a piece's GPU memory that stage D's pass packs its pieces by (`MultiSettings.piece_gib`): its
    #: profile's fit as recorded (`memory_measure.piece_memory_fit`, `multi_process.profiled_fit`), a measure of this
    #: GPU; None: none fitted (a campaign without ``piece_gib``)
    piece_memory: Mapping[str, Any] | None = None
    #: where the pass builds the next update while the device runs this one (`round_pass.pass_parts`, `prefetched`; a
    #: process option, the updates are the same): "cpu", each piece moved to `device` at its step (`post.loss.Samples.to`;
    #: D316 ran out of an 8 GB GPU with two packed updates on it), or "device" (`campaign_train --pass-draws-on`)
    pass_draws_on: str = PASS_DRAWS_ON[0]
    #: shared speaking (`round_speak` module docstring): this process's name as the holder of the batches it claims
    #: (`round_speak.CAMPAIGN_HOLDER` for a campaign, `campaign_train --shared-speaking`; a helper's machine name,
    #: `campaign_helper`); None: no claims, every batch spoken here (every campaign's before it). A process option: the
    #: batches are the same whoever speaks them.
    speaking_holder: str | None = None

    @property
    def variant(self) -> str:
        return self.base.config.variant

    @functools.cached_property
    def winds(self) -> AirportWinds | None:
        """The artefact's wind fields when the base reads the wind (`prior.source.artefact_winds`), None
        otherwise."""
        return artefact_winds(self.instructions, self.words.spec, self.variant)

    @functools.cached_property
    def separations(self) -> dict[str, Any]:
        """Each airport's arrival minima (`airport_separation`), built once."""
        return {code: airport_separation(g) for code, g in self.geometries.items()}

    def loop_inputs(self, split: str) -> LoopInputs:
        """What flying the windows of ``split`` reads (`window_loop.LoopInputs`): the split's sentences, flights and
        faults, and the context's airports, vocabulary, interval, variant, edge reference and device."""
        data = self.splits[split]
        return LoopInputs(sentences=data["sentences"], flights=data["flights"], geometries=self.geometries,
                          finals=self.finals, words=self.words, interval_s=self.interval_s, variant=self.variant,
                          edges_reference=self.edges_reference, faults=data["faults"], device=self.device,
                          masks=self.masks, winds=self.winds, recorded_losses=self.recorded_losses)

    def start_loop(self, split: str, windows: Sequence[Window]):
        """The ``start_loop`` of `sampled_round`: the flights of ``windows`` started with their windows' moves (window
        B's moved start). The start goes through the split's opened `Start` (what `start_moved` gives, read once); a
        window's other commanded aircraft start unmoved at their join steps, an aircraft taken over after its given
        rows."""
        data = self.splits[split]
        sentences = data["sentences"]
        moves = {w.signal_index: Move.of(w.start_move) for w in windows}
        moves.update({i: NO_MOVE for w in windows for i in w.signal_indices[1:]})
        joins = {i: int(step) for w in windows for i, step in zip(w.signal_indices, w.join_steps())}
        given = {i: int(k) for w in windows for i, k in zip(w.signal_indices, w.given_rows())}
        several, taken = any(w.joined for w in windows), any(given.values())

        def started(flights: Sequence[int]):
            ticks = {"join_ticks": {i: joins[i] for i in flights}} if several else {}
            if taken:
                ticks["given"] = {i: given[i] for i in flights}
            return data["start"].moved({i: sentences[i] for i in flights}, {i: moves[i] for i in flights},
                                       most_go_arounds=MOST_GO_AROUNDS,
                                       device=self.device, variation=self.variation,
                                       **ticks)

        return started


def batch_loop(model: Prior, context: Context, split: str, batch: Sequence[Window], **options: Any) -> WindowLoop:
    """The window loop of the windows ``batch`` of ``split`` (`WindowLoop.started`: the context's start, the split's
    sentences, flights and faults), its speaker at the context's `Context.readout_temperature`; ``options`` the loop's
    other keywords."""
    return WindowLoop.started(model, context.start_loop(split, batch), batch, context.loop_inputs(split),
                              temperature=context.readout_temperature, **options)


def split_data(instructions: Path, split: str, words: Words, interval_s: float, geometries: Mapping[str, Any],
               executor: Path, *, another_executor: bool = False,
               recorded_traffic: RecordedTraffic = ARRIVALS_ONLY, held: Held | None = None) -> dict[str, Any]:
    """A split's real windows that the two-tier model flies (``windows``: those whose anchor holds a closed-loop
    sentence, `campaign.flyable.flyable_anchors`), the real windows of every flight that may be commanded
    (``commandable``: the traffic windows' anchors, `traffic_windows.scene.commandable_windows`), the labelled
    instruction sequences (closed-loop sentences, by place in the signals), flights (by place), signals by key, each
    airport's fault rows by flight key and its start opened by the executor spec in ``executor`` (`Start`;
    ``another_executor``: its portability read). ``recorded_traffic``: the kinds of recorded aircraft of the scenes.
    ``held``: None (the default), every flight of the split; else the held scene ``held`` alone
    (`traffic_windows.scene.Held`: one window's flights, each at its place in the split's signals, and nothing of the
    others read)."""
    start = Start(instructions, split, interval_s, executor, another_executor=another_executor,
                  places=None if held is None else held.places)
    signals = start.signals                                 # read once, by the start
    scenes = scenes_of(signals, instructions, split, words.spec, interval_s, geometries, traffic=recorded_traffic,
                       held=held)
    faults: dict[str, dict[str, frozenset[int]]] = {code: {} for code in scenes}
    for index, found in faulty_of(signals).items():
        faults[signals[index].airport][signals[index].dataset_id] = fault_rows(found)
    refused = split_not_commandable(instructions, split, list(signals.values()), whole=held is None)
    commandable = commandable_windows(scenes, signals, refused)
    sentences = closed_loop_sentences(instructions, split, interval_s, words.spec,
                                      places=None if held is None else held.places)
    records = signals_flights(instructions, split)
    return {"windows": flyable_anchors(commandable, sentences), "commandable": commandable, "sentences": sentences,
            "flights": {i: records[i] for i in signals},
            "signals": {s.dataset_id: s for s in signals.values()}, "faults": faults,
            "start": start}


def open_context(paths: CampaignPaths, device: torch.device, *, formal: bool, masks: MaskContract, recorded_losses: str,
                 data: bool = True,
                 splits: Sequence[str] = ("train", "select"), another_executor: bool = False,
                 recorded_traffic: RecordedTraffic = ARRIVALS_ONLY, variation: VariationSetting | None = None,
                 held: Held | None = None) -> Context:
    """The context of a campaign (its input ``paths``): the base opened (`open_prior`: its artefact, Δ, selection and procedure masks) on
    ``device`` in eval mode (the KL term, the pull to the base, reads it beside the model, `start_model`'s copy of
    it), the finals of its procedure data, the ``splits`` (the campaign's: train and select; none for
    `campaign_validation`, which adds val after its claim), and the data term's labelled instruction sequences (none for a
    caller that trains nothing, ``data`` False: the export of the Training view, the validation readout). ``formal``
    (a formal campaign and its validation readout): the base must be stage B's formal base (`require_formal_base`).
    ``masks``: the campaign's mask contract (`Context.masks`; a runner that reads no campaign: the default).
    ``recorded_traffic``: the campaign's recorded traffic (`Context.recorded_traffic`; the default: arrivals only).
    ``recorded_losses``: the campaign's setting (`Context.recorded_losses`; required: a reader of a campaign flies
    under its own, a runner that reads no campaign names `BY_RULES`).
    ``variation``: the campaign's executor variation (`Context.variation`; the default: none).
    ``another_executor``: ``paths.executor`` is not the one that flew the artefact's closed-loop
    sentences (a portability read, `Start`).
    ``held``: None (the default), every airport of the base and every flight of the splits; else the held scene
    ``held`` (`traffic_windows.scene.Held`) of one split alone (``splits`` that one): its airport's geometry and finals,
    its flights (`split_data`'s ``held``), for a reader that flies one window (the case library's export)."""
    instructions, executor, procedure_root = paths.instructions, paths.executor, paths.procedure_root
    prior = open_prior(paths.prior, instructions, procedure_root=procedure_root)
    if formal:
        require_formal_base(prior)
    words = Words(load_spec(instructions))
    if held is not None and (held.airport not in prior.geometries or len(splits) != 1):
        raise ValueError(f"a held scene of {held.airport} is of one split and an airport of the base "
                         f"{sorted(prior.geometries)}, not of the splits {list(splits)}")
    kept = prior.geometries if held is None else {held.airport: prior.geometries[held.airport]}
    # rule 16's look-ahead tables, built here once, before any speaker is forked (they share them)
    geometries = with_lookahead(kept) if Rule.TERRAIN_TABLE in masks else kept
    source = ArtefactSource(instructions, prior.interval_s, prior.checkpoint.model.config.variant, prior.selection)
    sentences = [s for code in sorted(prior.geometries) for s in source.sentences("train", code)] if data else []
    if data and not sentences:
        raise ValueError(f"no train sentence in the base's selection {prior.selection!r}: no data term (D36, D76)")
    return Context(instructions=instructions, executor=executor, edges_reference=paths.edges_reference, device=device,
                   words=words, interval_s=prior.interval_s, base=prior.checkpoint.model.to(device).eval(),
                   base_identity=prior.checkpoint.identity, geometries=geometries,
                   finals={code: airport_finals(g, root=procedure_root) for code, g in geometries.items()},
                   splits={split: split_data(instructions, split, words, prior.interval_s, geometries, executor,
                                             another_executor=another_executor, recorded_traffic=recorded_traffic,
                                             held=held)
                           for split in splits},
                   data=sentences, formal=formal, masks=masks, recorded_traffic=recorded_traffic, variation=variation,
                   recorded_losses=recorded_losses_of(recorded_losses))


def require_formal_base(prior: OpenedPrior) -> None:
    """The base of a formal campaign and of its validation readout is stage B's formal base — refused by name when
    its run held an airport out (a fold) or trained on a sample of the sentences (a smoke prior), the fields stage B's
    own validation readout checks (``config.json``'s run, the checkpoint's run)."""
    held_out, sample = prior.config["run"]["held_out"], prior.checkpoint.run["sample"]
    if held_out is not None:
        raise SystemExit(f"{prior.directory} is a fold (held out {held_out}), not stage B's formal base (D132)")
    if sample is not None:
        raise SystemExit(f"{prior.directory} is a smoke prior ({sample['per_airport_and_split']} sentences of each "
                         f"airport and split), not stage B's formal base (D132)")


# ---- the readout's devices
#: The devices of a selection readout's batches: `ON_SPEAK_DEVICE`, every batch on the speak device's workers, or
#: `BY_RULE`, each batch on the workers of the device that the campaign's rule gives it by its place (`batch_kinds`),
#: as a round's batches are drawn. Each rule reads a window on the same device every round while the rule is the same,
#: but for a CPU batch past the CPU's last level, which is read again on the speak device (`speaker_workers.Speakers`).
ON_SPEAK_DEVICE, BY_RULE = "speak", "rule"


READOUT_DEVICES = (ON_SPEAK_DEVICE, BY_RULE)
