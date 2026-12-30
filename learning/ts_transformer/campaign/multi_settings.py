"""What a campaign of stage D (the multi-aircraft post-training) is: its formats, its settings (`MultiSettings`) and
the rules by which a record's settings are read.

Design: post_training.md §2 (D157, D168, D169); multi_control.md §10 (D141, D142, D143, D146, D152, D153, D164, D182,
D190, D191, D192, D195, D200, D212, D217, D218, D219, D220, D221, D232, D234, D236, D243, D249, D250, D256, D259, D260,
D265, D268, D274, D301, D302).
"""

from __future__ import annotations


import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


from ts_transformer.campaign.record_fields import init_fields, require_fields
from ts_transformer.campaign.round_loop import RULE
from ts_transformer.campaign.round_settings import (
    ARCHIVE, BY_RULE, DRAWN, GRPO, ON_SPEAK_DEVICE, ROWS, TIED, require_forced, require_kept, require_shared, require_tied_terms,
    require_start_scores, require_update_order,
)
from traffic_windows.kind_names import COMPRESSED_C_MIN, FURTHER
from ts_transformer.multi.credit import CONFLICT, WINDOW
from ts_transformer.multi.spacing import RECORD
from traffic_windows.multi import SPAN_WINDOWS, ALIGNED_WINDOWS, span_key
from ts_transformer.post.branches import SHORTFALL_SECONDS, SPREAD
from ts_transformer.post.loss import DATA_WEIGHT, KL_WEIGHT, START_RECORDED
from traffic_windows.kind_names import WINDOW_KINDS
from ts_transformer.prior.cache import MERGED
from ts_transformer.prior.train import DECAY_WEIGHTS
from vocabulary.masks.contracts import MaskContract, contract, settings_record
from executor.variation import VariationSetting
from vocabulary.masks.forced import ForcedGoAround
from traffic_windows.traffic_levels import ARRIVALS_ONLY, RecordedTraffic
from traffic_windows.answering import BY_RULES, recorded_losses_of


#: The formats of stage D's campaign and checkpoints: version 2 of the model (Joint Control Attention, which reads the
#: other commanded aircraft's hidden states), without the token part of the instructions in force of version 1.
MULTI_CAMPAIGN_SCHEMA = "ts-multi-train-v3"


MULTI_CHECKPOINT_SCHEMA = "ts-multi-checkpoint-v4"


#: A format of stage D that no code reads any more, and why (refused by name).
RETIRED_CAMPAIGN_SCHEMAS = {
    "ts-multi-train-v1": "version 1, with its token part (D152), archived 2026-11-04",
    "ts-multi-train-v2": "version 2 with stage D's token part, which version 2 no longer has (D265, 2026-11-02)"}


#: The reader's name in the claim of a campaign's val read (the validation readout of stage D).
MULTI_CLAIM_READER = "multi_validation"


#: The copies of a window at each point of the points' values (`MultiSettings.value_continuations`).
VALUE_CONTINUATIONS = 4


#: How a round of stage D trains (`MultiSettings.method`): standard GRPO; branch training is archived (`ARCHIVE`).
MULTI_METHODS = (GRPO,)


#: The settings of stage D's archived methods (`ARCHIVE`): branch training and its grid, the backward search and its
#: points' values, the screen draws (a window drawn again only where its first runs differ) and the on-policy steps.
#: Every campaign records them, so they stay in `MultiSettings`, and only these values (none of those methods run) are
#: accepted.
ARCHIVED_SETTINGS = {"branching": "grid", "branch_every_s": 120.0, "segment_only": False, "search_points": 8,
                     "judged_after_s": 60.0, "fine_point": True, "common_cut": False, "point_values": False,
                     "screen_draws": 0, "on_policy_batches": 0}


#: The window samples of stage D's pass (`MultiSettings.window_samples`).
PER_AIRCRAFT, PER_WINDOW = "per_aircraft", "per_window"
WINDOW_SAMPLES = (PER_AIRCRAFT, PER_WINDOW)


#: Stage D's one value left of each setting of an archived design (`round_settings.SUPERSEDED`; the user, 2026-11-06):
#: the windows aligned with stage C's kinds (D232; D146's windows of the spans archived), the conflict credit (D234; the
#: window's reward archived), the selection readout by the device rule (D249; every batch on the speak device
#: archived), each group's advantages divided by its rewards' spread (its equal weight, and D195's minority side,
#: archived) and no bound on a batch's sum of commanded aircraft squared (never used). The fields' defaults are the
#: archived values, so a record without one is refused by name. No data term (the user, 2026-11-17: weight 0 since
#: D253, read only as a readout, then deleted): its weight and its sentences an update, unread, keep the value every
#: campaign of this format records. No later-loss term (D280: replaced by the margin shortfall D301, its weight 0 from
#: D303 on; deleted, the user 2026-11-24): its weight keeps 0, the value of every campaign since D303 (one with
#: another, D291–D300, is refused by name).
D_KEPT = {"windows": ALIGNED_WINDOWS, "credit": CONFLICT, "readout_devices": BY_RULE,
          "batch_squares": [], "data_weight": 0.0, "data_sentences": 64, "late_weight": 0.0}


@dataclass(frozen=True, kw_only=True)
class MultiSettings:
    """What a campaign of stage D is: everything a resume must find the same (only the rounds may be raised).

    A default is what a new campaign takes, the newest design; a record without a field is refused by name and the
    field is added to it explicitly (`record_fields`, `multi_settings_of`)."""

    rounds: int
    per_kind: dict[str, int]
    #: the spans T_w of the windows, s, increasing (each kind's count in equal parts of them, `span_counts`)
    spans_s: list[float]
    c_min: float
    #: the most commanded aircraft (rows) of a batch of each span, in the order of `spans_s` (`span_batches`)
    batch_rows: list[int]
    continuations: int
    seed: int
    prior_lr: float
    traffic_lr: float
    weight_decay: float
    update_groups: int
    data_sentences: int
    select_per_airport: int
    #: the start: round ``round`` of stage C's campaign ``campaign`` (repository-relative; or of stage D's campaign,
    #: `multi_start_of`) and its checkpoint's ``checkpoint_sha256`` (`round_loop.start_of`); or None: the base model
    #: with zero-output Traffic Attention modules of the shape `traffic_hidden`, `traffic_heads`
    #: (`round_loop.traffic_model`)
    start: dict[str, Any] | None
    #: `ARCHIVED_SETTINGS` (as are ``branch_every_s``, ``segment_only``, ``search_points``, ``judged_after_s``,
    #: ``fine_point``, ``common_cut``, ``point_values``, ``screen_draws`` and ``on_policy_batches`` below)
    branching: str = "grid"
    #: how a window's copies (GRPO's runs flown together, the copies at the points of the points' values) read the
    #: front of the speaker's cache that they hold once (`FRONT_ATTENTIONS`): `MERGED`, the default (no copy; a sum's
    #: last bits may move), or `COPIED`
    front_attention: str = MERGED
    #: of every ``cpu_period`` batches of a round, by index, the first ``cpu_batches`` drawn by the CPU speaking workers
    #: (`round_speak.batch_device`), the others on the speak device, the selection readout as `readout_devices` gives; a
    #: resume may change it unless the readout is read by the rule (`round_loop.RESUME_MAY_CHANGE`); the default every
    #: batch on the speak device
    cpu_batches: int = 0
    cpu_period: int = 1
    #: the data term's weight and (``data_sentences``) its sentences an update: no data term (`D_KEPT`)
    data_weight: float = DATA_WEIGHT
    #: each group's weight in the pass (`round_pass.group_scale`; as stage C's `Settings.group_weight`): `SPREAD`, every
    #: campaign's before 2026-11-28 (each records it; until then its one value left), or `EQUAL`, which the margin
    #: shortfall row by row (``shortfall_credit`` `ROWS`) takes; the default `SPREAD`, the value every record holds
    group_weight: str = SPREAD
    #: the largest sum of commanded aircraft squared of a batch of each span: its one value left (`D_KEPT`)
    batch_squares: list[int] = field(default_factory=list)
    #: a batch whose sum of commanded aircraft squared reaches this is spoken on the speak device
    #: (`round_settings.Settings.gpu_squares`, `round_speak.batch_kinds`); a resume may change it (with profiles of the
    #: new rule, `multi_process.PROFILED_SETTINGS`); the default 0: off
    gpu_squares: int = 0
    #: the most commanded aircraft (rows) of a batch spoken on the speak device, of each span in the order of `spans_s`:
    #: the batches of `batch_rows` that the rule gives the speak device merged up to these (`span_batches`; the user,
    #: 2026-11-17: CPU batches small, GPU batches large); kept on a resume. The default []: no merge
    gpu_batch_rows: list[int] = field(default_factory=list)
    #: the Traffic Attention shape of a start from the base (`TrafficConfig`: the token network's hidden width and the
    #: attention's heads), given with ``start`` None only; a start from a round of stage C takes its campaign's shape
    #: (the default None)
    traffic_hidden: int | None = None
    traffic_heads: int | None = None
    branch_every_s: float = 120.0
    segment_only: bool = False
    #: the heads of the Joint Control Attention module beside each layer's Traffic Attention
    #: (`multi.joint.JointConfig`), required; None (the archived version 1 of the model) is refused by name
    joint_heads: int | None = None
    search_points: int = 8
    judged_after_s: float = 60.0
    fine_point: bool = True
    common_cut: bool = False
    #: each update's gradient clipped to this norm (as stage C's `clip_norm`, `post.loss.passes`; None: not clipped);
    #: the surrogate's dual clip c > 1 (`post.loss.update_step`; None: none); the seed of the readout's windows and
    #: numbers, in place of `seed` (`readout_seed`; stage C's `round_settings.Settings.select_seed`; None: `seed`)
    clip_norm: float | None = None
    dual_clip: float | None = None
    select_seed: int | None = None
    point_values: bool = False
    #: how a round trains (`MULTI_METHODS`): `GRPO` (each window drawn `continuations` times from its start, each
    #: commanded aircraft one group of its runs, `grpo_round.sampled_round`); the default `"branch"` is archived and
    #: refused by name
    method: str = "branch"
    #: the rule of the windows: `ALIGNED_WINDOWS` (stage C's kinds, `traffic_windows.kind_names.WINDOW_KINDS`, with
    #: stage C's ranges and its c_min `COMPRESSED_C_MIN`; the aircraft airborne at t0 taken over,
    #: `traffic_windows.multi.aligned`); and the credit of an instruction sequence: `CONFLICT`, the aircraft's own
    #: reward and its conflict partners' (`multi.credit.conflict_rewards`). Their one value left (`D_KEPT`).
    windows: str = SPAN_WINDOWS
    credit: str = WINDOW
    #: with `GRPO` only: the depths of the points before each loss of separation, s (`point_values.Values`), and the
    #: copies of a window at each point; empty, the default: no point, with the copies at their default
    value_depths_s: list[float] = field(default_factory=list)
    value_continuations: int = VALUE_CONTINUATIONS
    #: the passes over a round's samples (as stage C's `epochs`, `round_pass.train_pass`), each in its own order; 1, the
    #: default: one pass
    epochs: int = 1
    #: the devices of the selection readout's batches: `BY_RULE`, each batch on the device of the campaign's rule
    #: (`round_speak.batch_kinds`; a resume keeps the rule, `require_rule_kept`), the one value left (`D_KEPT`); every
    #: read of the campaign's readout reads by it (`Stage.readout_devices`)
    readout_devices: str = ON_SPEAK_DEVICE
    screen_draws: int = 0
    on_policy_batches: int = 0
    #: the windows of a round compressed further (`FURTHER`), in equal parts of the spans as every kind
    #: (`kind_counts`); 0, the default: none
    compressed_further: int = 0
    #: in a campaign it goes with (`reversals_read`): the weight λ_rev of the heading and angle reversals of a group whose
    #: rewards are all the same (`post.branches.Group.reversal_advantages`); 0, the default: none
    #: Thesis: λ_smooth.
    reversal_weight: float = 0.0
    #: in a campaign it goes with (`reversals_read`): the weight λ_waste of the spacing waste (s, `multi.spacing`) of a group
    #: whose rewards are all the same (`post.branches.Group.waste_advantages`, D277); 0, the default: none
    #: Thesis: λ_cap.
    waste_weight: float = 0.0
    #: the margin k above the minimum spacing that wastes nothing, a share of the minimum (`multi.spacing`, D282); 0, the
    #: default: none (D277 as built)
    waste_margin: float = 0.0
    #: what the spacing waste is measured against, one of `multi.spacing.WASTE_REFERENCES` (D298); the default `RECORD`:
    #: the aircraft's record and its leader (D277), every campaign's before it
    waste_reference: str = RECORD
    #: the cap c of the gap's part of the spacing waste, a share of the minimum (`multi.spacing`, D298); None, the
    #: default: none, every campaign's before it
    waste_cap: float | None = None
    #: the weight λ_late of the later-loss term (D280), deleted: its one value left (`D_KEPT`)
    #: Thesis: λ_surv (design symbols.md).
    late_weight: float = 0.0
    #: in a campaign it goes with (`reversals_read`): the weight λ_m of the margin shortfall (shares of the minimum
    #: times s, `window_loop`'s module docstring) of a group whose rewards are all the same
    #: (`post.branches.Group.shortfall_advantages`, D301); 0, the default: none
    shortfall_weight: float = 0.0
    #: the margin k of the margin shortfall, a share of the separation minimum: a pair's margin below 1 + k is charged
    #: to the aircraft responsible (D301); 0, the default: none counted, every campaign's before it. A weight goes with
    #: a margin above 0
    shortfall_margin: float = 0.0
    #: the weight of the pull to the base (the KL term) in each update (`post.loss.update_step`, D297); the default
    #: `post.loss.KL_WEIGHT`, every campaign's before it
    kl_weight: float = KL_WEIGHT
    #: the speakers' temperature of a round's runs (D288; `grpo_round.sampled_round`): the loss reads the words at 1 and
    #: weighs each by its truncated importance weight (`post.loss`, "Words drawn at a temperature"); the readouts speak
    #: at 1. 1, the default: the model's own distribution, no weight
    speak_temperature: float = 1.0
    #: the runs added to a round's window with a commanded aircraft failed in every one of its ``continuations`` runs
    #: (D290; `grpo_round.sampled_round`); 0, the default: none
    failed_extra_draws: int = 0
    #: the most windows of the round before that a round flies again after its own draw: the ones of that round's own
    #: draw with a commanded aircraft that did not land in one of its runs (D302; `multi_replay.replayed_windows`); 0,
    #: the default: none, every campaign's before it
    replay_windows: int = 0
    #: window A draws no flight landing against the commanded flight's direction
    #: (`traffic_windows.kinds.A_OPPOSITE_DEG`, D306); False, the default: any flight of the airport, every campaign's
    #: before it
    a_without_opposite: bool = False
    #: the windows of a memory piece of an update in the pass (`post.loss.Samples.pieces`); 1, the default: a piece a
    #: window
    windows_per_piece: int = 1
    #: the pieces of an update packed by their estimated GPU memory (`post.loss.Samples.packed`), each within this many
    #: GiB (the estimate the profile fitted, `campaign.memory_measure.piece_memory_fit`; with `windows_per_piece` 1),
    #: the windows of every group of the update together since 2026-11-17 (`round_pass.update_pairs`); the gradient is
    #: the same to float rounding. None, the default: `windows_per_piece` windows a piece
    piece_gib: float | None = None
    #: a groups file's groups past its last full update go first into the next file's updates
    #: (`round_pass.update_pairs`), so that a group's weight does not grow up to `update_groups` times in a short
    #: update; False, the default: each file's last update may hold fewer
    carry_groups: bool = False
    #: the mask contract of the campaign's window loops, by name (`vocabulary.masks.contracts`; as stage C's
    #: `Settings.mask_contract`): every reader of the campaign flies under it (`masks`). Required; a record before
    #: the contracts holds the mask groups ``masks`` and reads as their contract (`contracts.settings_record`, the
    #: user 2026-11-21).
    mask_contract: str
    #: which kinds of recorded aircraft the campaign's scenes hold (`traffic_windows.traffic_levels`; as stage C's
    #: `Settings.recorded_traffic`): every reader of the campaign's windows reads them. The default `ARRIVALS_ONLY`, every
    #: campaign's before 2026-11-20; a record without it reads as it (the standing permission of 2026-10-07).
    recorded_traffic: RecordedTraffic = ARRIVALS_ONLY
    #: the executor variation of every loop of the campaign (`executor.variation.VariationSetting`; as stage C's
    #: `Settings.executor_variation`). The default None: every flight the spec's values, every campaign's before
    #: 2026-11-21; a record without it reads as it (the standing permission of 2026-10-07).
    executor_variation: VariationSetting | None = None
    #: the forced go-around of the campaign's training rounds (`vocabulary.masks.forced.ForcedGoAround`), given exactly
    #: when the mask contract has `Rule.FORCED_GO_AROUND`. The default None: no aircraft forced, every campaign's before
    #: 2026-11-21; a record without it reads as it (the standing permission of 2026-10-07).
    forced_go_around: ForcedGoAround | None = None
    #: who answers for a loss with a recorded aircraft (`traffic_windows.answering.RECORDED_LOSSES`; as stage C's
    #: `Settings.recorded_losses`). The default `BY_RULES`, every campaign's before 2026-11-22; a record without it
    #: reads as it (the standing permission of 2026-10-07).
    recorded_losses: str = BY_RULES
    #: how the margin shortfall is given (`round_settings.SHORTFALL_CREDITS`; as stage C's `Settings.shortfall_credit`,
    #: D325): `ROWS` only with a ``shortfall_margin``, the group weight `EQUAL` and no points' values. The default
    #: `TIED`, every campaign's before 2026-11-28; a record without it reads as it (the standing permission of
    #: 2026-10-07).
    shortfall_credit: str = TIED
    #: the unit of a sentence's margin shortfall in its group (`post.branches.SHORTFALL_SCALES`; as stage C's
    #: `Settings.shortfall_scale`). The default `SHORTFALL_SECONDS`, every campaign's before 2026-11-28; a record
    #: without it reads as it (the standing permission of 2026-10-07).
    shortfall_scale: str = SHORTFALL_SECONDS
    #: the order of the pass's groups files (`round_settings.UPDATE_ORDERS`; as stage C's `Settings.update_order`). The
    #: default `DRAWN`, every campaign's before 2026-11-28; a record without it reads as it (the standing permission of
    #: 2026-10-07).
    update_order: str = DRAWN
    #: the parameters the weight decay shrinks (`prior.train.DECAY_SCOPES`; as stage C's `Settings.decay_scope`).
    decay_scope: str = DECAY_WEIGHTS
    #: the window samples of the pass (`WINDOW_SAMPLES`; `round_pass.update_pairs`' ``whole_windows``): `PER_AIRCRAFT`,
    #: one window sample for each aircraft's sentence, its own rows counted, so that a window of n commanded aircraft is
    #: read and written n times; `PER_WINDOW`, one for each window and run, every aircraft's rows counted, with
    #: ``piece_gib`` only (the gradient the same to float rounding; an update takes whole windows). A new campaign's
    #: command line takes `PER_WINDOW` when it gives ``piece_gib``, otherwise `PER_AIRCRAFT` (the user 2026-11-28;
    #: `multi_round.settings_from`); the field's default is the one valid without ``piece_gib``.
    window_samples: str = PER_AIRCRAFT
    #: how the pass start scores the words drawn (as stage C's `Settings.start_scores`; the user 2026-11-28).
    start_scores: str = START_RECORDED

    def __post_init__(self) -> None:
        contract(self.mask_contract)                 # a name no contract has is refused here
        recorded_losses_of(self.recorded_losses)
        object.__setattr__(self, "recorded_traffic", RecordedTraffic.of(self.recorded_traffic))
        object.__setattr__(self, "executor_variation", VariationSetting.of(self.executor_variation))
        object.__setattr__(self, "forced_go_around", ForcedGoAround.of(self.forced_go_around))
        require_forced(self)
        require_kept(self, D_KEPT)
        if (set(self.per_kind) != set(WINDOW_KINDS) or min(self.per_kind.values()) < 0
                or not any(self.per_kind.values())):
            raise ValueError(f"a count of each kind of window {WINDOW_KINDS}, none negative, not all zero")
        if self.c_min != COMPRESSED_C_MIN:
            raise ValueError(f"D232's compressed window is stage C's: c_min {COMPRESSED_C_MIN:g}, not {self.c_min:g}")
        if not self.spans_s or list(self.spans_s) != sorted(set(self.spans_s)) or self.spans_s[0] <= 0.0:
            raise ValueError(f"spans L above 0 s and increasing, not {self.spans_s} s (L = 0 is stage C's window, not "
                             f"one of stage D's spans)")
        if len(self.batch_rows) != len(self.spans_s):
            raise ValueError(f"a batch's rows for each span, not {self.batch_rows} for {self.spans_s}")
        if self.gpu_batch_rows and (self.cpu_batches == 0 or len(self.gpu_batch_rows) != len(self.spans_s) or any(
                gpu < rows for gpu, rows in zip(self.gpu_batch_rows, self.batch_rows))):
            raise ValueError(f"gpu_batch_rows {self.gpu_batch_rows}: one for each span, none below batch_rows "
                             f"{self.batch_rows}, with a rule that gives the CPU batches (cpu_batches above 0)")
        if min(self.rounds, *self.batch_rows, self.continuations, self.update_groups, self.select_per_airport) <= 0:
            raise ValueError("rounds, batch rows, continuations, groups an update and select windows are positive")
        require_shared(self)
        shape = (self.traffic_hidden, self.traffic_heads)
        if (self.start is None and (None in shape or min(shape) <= 0)) or (self.start is not None
                                                                          and shape != (None, None)):
            raise ValueError(f"a traffic shape (traffic_hidden, traffic_heads) {shape}: positive with a start from the "
                             f"base, none with a start from a round of stage C (its campaign's shape, D164)")
        archived = {key: getattr(self, key) for key in ARCHIVED_SETTINGS}
        if archived != ARCHIVED_SETTINGS:
            changed = sorted(key for key, value in archived.items() if value != ARCHIVED_SETTINGS[key])
            raise ValueError(f"{changed}: the archived methods' settings ({ARCHIVE}); only {ARCHIVED_SETTINGS}")
        if self.joint_heads is None:
            raise ValueError("joint_heads none: version 1, archived 2026-11-04")
        if self.joint_heads <= 0:
            raise ValueError(f"joint_heads {self.joint_heads}: positive")
        if self.clip_norm is not None and not self.clip_norm > 0:
            raise ValueError(f"clip_norm {self.clip_norm}: positive, or none (not clipped)")
        if self.dual_clip is not None and not self.dual_clip > 1:
            raise ValueError(f"dual_clip {self.dual_clip}: above 1, or none (no dual clip)")
        if self.method not in MULTI_METHODS:
            raise ValueError(f"method {self.method!r} is none of {MULTI_METHODS}")
        if self.compressed_further < 0:
            raise ValueError(f"compressed_further {self.compressed_further} (D259): not negative")
        if self.windows_per_piece < 1:
            raise ValueError(f"windows_per_piece {self.windows_per_piece} (D268): 1 or more")
        if self.piece_gib is not None and not (self.piece_gib > 0 and self.windows_per_piece == 1):
            raise ValueError(f"piece_gib {self.piece_gib}: above 0, with windows_per_piece 1 (one rule of the pieces)")
        if self.reversal_weight < 0.0 or self.reversal_weight and not reversals_read(self):
            raise ValueError(f"reversal_weight {self.reversal_weight:g} (D260): not negative, and above 0 only with no "
                             f"value_depths_s")
        require_tied_terms(self, read=reversals_read(self))
        if self.shortfall_credit == ROWS and self.value_depths_s:
            raise ValueError(f"shortfall_credit {ROWS!r} (D325) goes without the points' values (value_depths_s "
                             f"{self.value_depths_s})")
        require_update_order(self)
        require_start_scores(self)
        if self.window_samples not in WINDOW_SAMPLES or self.window_samples == PER_WINDOW and self.piece_gib is None:
            raise ValueError(f"window_samples {self.window_samples!r}: one of {WINDOW_SAMPLES}, {PER_WINDOW!r} only with "
                             f"piece_gib")
        if self.replay_windows < 0:
            raise ValueError(f"replay_windows {self.replay_windows} (D302): not negative")
        if self.failed_extra_draws < 0 or self.failed_extra_draws and self.value_depths_s:
            raise ValueError(f"failed_extra_draws {self.failed_extra_draws} (D290): not negative, and above 0 only with "
                             f"no value_depths_s")
        if not self.kl_weight >= 0.0:
            raise ValueError(f"kl_weight {self.kl_weight:g} (D297): not negative")
        if not self.speak_temperature > 0.0:
            raise ValueError(f"speak_temperature {self.speak_temperature:g} (D288): above 0")
        if self.continuations < 2:
            raise ValueError(f"continuations (the draws of a window, D221) at least 2, not {self.continuations}")
        if self.value_depths_s and (list(self.value_depths_s) != sorted(set(self.value_depths_s))
                                    or self.value_depths_s[0] <= 0.0 or self.value_continuations < 1):
            raise ValueError(f"value_depths_s (D236): above 0 s and increasing, with a copy or more, not "
                             f"{self.value_depths_s} s and {self.value_continuations}")
        if not self.value_depths_s and self.value_continuations != VALUE_CONTINUATIONS:
            raise ValueError(f"value_continuations {self.value_continuations} goes with value_depths_s (D236)")

    @property
    def masks(self) -> MaskContract:
        """The mask contract the campaign's loops apply (``mask_contract``)."""
        return contract(self.mask_contract)

    @property
    def readout_seed(self) -> int:
        """The seed of the selection readout's windows and numbers (`selection_windows`, `read_batch`):
        `select_seed`, or `seed` where it is None."""
        return self.seed if self.select_seed is None else self.select_seed


def kind_counts(settings: MultiSettings) -> dict[str, int]:
    """Each kind's windows of a round: `MultiSettings.per_kind` in the order of
    `traffic_windows.kind_names.WINDOW_KINDS`, then the windows compressed further (`FURTHER`) where the campaign has
    them (none: no `FURTHER` key, so a campaign without them keeps its records and identity)."""
    further = {FURTHER: settings.compressed_further} if settings.compressed_further else {}
    return {**{kind: settings.per_kind[kind] for kind in WINDOW_KINDS}, **further}


def span_counts(settings: MultiSettings) -> dict[str, dict[str, int]]:
    """Each kind's windows of a round (`kind_counts`) in equal parts of the spans, by kind and span (`span_key`):
    its count divided by the spans, the remainder one each to the first spans."""
    n = len(settings.spans_s)
    return {kind: {span_key(span): count // n + (k < count % n) for k, span in enumerate(settings.spans_s)}
            for kind, count in kind_counts(settings).items()}


def reversals_read(settings: MultiSettings) -> bool:
    """Whether a campaign's batch records hold the sums of the reversals, the spacing wastes and the margin shortfalls
    (`speak_batch`), and a reversal, waste or shortfall weight goes with it: no points' values."""
    return not settings.value_depths_s


def multi_settings_of(record: dict[str, Any]) -> MultiSettings:
    """A campaign's settings as its ``campaign.json`` records them, refused unless it is a campaign of stage D
    (`MULTI_CAMPAIGN_SCHEMA`; a retired format by name)."""
    require_not_retired(record)
    if record["schema"] != MULTI_CAMPAIGN_SCHEMA:
        raise ValueError(f"a {record['schema']} campaign, not {MULTI_CAMPAIGN_SCHEMA}")
    settings = settings_record(record["inputs"]["settings"])
    require_fields(init_fields(MultiSettings), settings, "a stage D campaign's settings")
    return MultiSettings(**settings)


def require_rule_kept(out: Path, settings: MultiSettings) -> None:
    """A resume keeps the rule of the batches' devices (`round_loop.RULE`): the readout is read by it (`BY_RULE`), so
    each window of the readout is read on the same device in every round; refused by name otherwise. A new campaign
    passes."""
    path = out / "campaign.json"
    if not path.exists():
        return
    held = multi_settings_of(json.loads(path.read_text(encoding="utf-8")))
    changed = [name for name in RULE if getattr(held, name) != getattr(settings, name)]
    if changed:
        raise SystemExit(f"{out}: its readout is read by the rule (D249); a resume keeps the rule, not other "
                         f"{', '.join(changed)}")


def require_not_retired(record: Mapping[str, Any]) -> None:
    """Refuse a campaign record of a retired format of stage D by name (`RETIRED_CAMPAIGN_SCHEMAS`)."""
    if record["schema"] in RETIRED_CAMPAIGN_SCHEMAS:
        raise ValueError(f"a {record['schema']} campaign: {RETIRED_CAMPAIGN_SCHEMAS[record['schema']]}")
