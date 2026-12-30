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
from ts_transformer.campaign.window_loop import LoopInputs, WindowLoop
from labeller.artefact import closed_loop_sentences, load_spec, signals_flights
from labeller.faults import faulty_flights
from vocabulary.masks.speed import CROSSING, require_speed_mask
from vocabulary.words import Words
from ts_transformer.post.branches import EQUAL, SPREAD
from ts_transformer.post.fault_census import fault_rows
from ts_transformer.post.loss import DATA_WEIGHT
from traffic_windows.runways import airport_separation
from traffic_windows.kind_names import COMPRESSED, INSERTED, LEADER_MOVED, MOVED_START, REAL
from traffic_windows.scene import Window, commandable_windows, scenes_of
from traffic_windows.commandable import split_not_commandable
from ts_transformer.campaign.flyable import flyable_anchors
from ts_transformer.prior.cache import COPIED, FRONT_ATTENTIONS
from ts_transformer.prior.checkpoint import OpenedPrior, open_prior
from ts_transformer.prior.model import Prior
from labeller.procedure import airport_finals
from ts_transformer.prior.source import ArtefactSource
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


#: Stage C's one value left of each such setting: each group's advantages divided by its rewards' standard deviation
#: (`post.branches.SPREAD`, GRPO's; their equal weight archived).
C_KEPT = {"group_weight": SPREAD}


#: The paths among a campaign's inputs (``campaign.json``), read as this checkout reads them (`inputs_here`).
INPUT_PATHS = ("prior", "instructions", "executor", "windows", "procedure_root")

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


def require_shared(settings: Any) -> None:
    """The checks that stage C's `Settings` and stage D's `MultiSettings` share, each the same for both: a start is a
    round of a campaign, an archived method is refused by name, at least one pass a round, the front attention one of
    `FRONT_ATTENTIONS`, the device rule's CPU batches within their period, `gpu_squares` 0 or more."""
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


@dataclass(frozen=True, kw_only=True)
class Settings:
    """What a campaign is: everything a resume must find the same.

    A setting with a default was added after campaigns were recorded: its default is the code's behaviour before it,
    and a record written without it reads as that default (`SETTINGS_ADDED`)."""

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
    #: (`FRONT_ATTENTIONS`): `COPIED`, copied back a layer at a time; `MERGED`, read once for them all (a sum's last
    #: bits may move).
    front_attention: str = COPIED
    #: of every ``cpu_period`` batches of a round, by index, the first ``cpu_batches`` drawn by the CPU speaking workers
    #: (`batch_device`), the others on the speak device; the selection readout on the speak device alone, every round
    #: alike. A resume may change it, as it may change the rounds (`RESUME_MAY_CHANGE`). The default: every batch on the
    #: speak device.
    cpu_batches: int = 0
    cpu_period: int = 1
    #: a batch whose `window_squares` reach this number is drawn on the speak device whatever the rule gives it
    #: (`batch_kinds`); a resume may change it as the rule. The default 0: no batch moved.
    gpu_squares: int = 0
    #: each group's weight in the pass: `SPREAD` (GRPO's division by the rewards' standard deviation), the one value
    #: left (`C_KEPT`); the default `EQUAL` (as they are), archived, so a record without it is refused by name
    group_weight: str = EQUAL
    #: the data term's weight in each update (`post.loss.update_step`; as stage D's `MultiSettings.data_weight`): at 0
    #: the term is read without a gradient. The default `DATA_WEIGHT`.
    data_weight: float = DATA_WEIGHT
    #: the procedure masks' rules of the campaign's window loops (`vocabulary.masks.procedure.PROCEDURE_RULES`; as stage D's
    #: `MultiSettings.procedure_rules`): every reader of the campaign flies under them. "final", the default: rules 1–3,
    #: every campaign's before them
    procedure_rules: str = "final"
    #: the speed mask's rule of the campaign's window loops (`vocabulary.masks.speed.SPEED_MASKS`; as stage D's
    #: `MultiSettings.speed_mask`): every reader of the campaign flies under it. `CROSSING`, the default: every
    #: campaign's before D307
    speed_mask: str = CROSSING

    def __post_init__(self) -> None:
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
        require_kept(self, C_KEPT)
        if not self.data_weight >= 0:
            raise ValueError(f"data_weight {self.data_weight}: 0 (the data term read without a gradient) or more")
        require_speed_mask(self.speed_mask, self.procedure_rules)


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
    #: the procedure masks' rules of every window loop of the context (`LoopInputs.procedure_rules`): the campaign's
    #: setting (`Settings.procedure_rules`, `MultiSettings.procedure_rules`), given to `open_context`
    procedure_rules: str = "final"
    #: the speed mask's rule of every window loop of the context (`LoopInputs.speed_mask`): the campaign's setting
    #: (`Settings.speed_mask`, `MultiSettings.speed_mask`), given to `open_context`
    speed_mask: str = CROSSING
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
                          procedure_rules=self.procedure_rules, speed_mask=self.speed_mask)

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
                                       device=self.device,
                                       **ticks)

        return started


def batch_loop(model: Prior, context: Context, split: str, batch: Sequence[Window], **options: Any) -> WindowLoop:
    """The window loop of the windows ``batch`` of ``split`` (`WindowLoop.started`: the context's start, the split's
    sentences, flights and faults), its speaker at the context's `Context.readout_temperature`; ``options`` the loop's
    other keywords."""
    return WindowLoop.started(model, context.start_loop(split, batch), batch, context.loop_inputs(split),
                              temperature=context.readout_temperature, **options)


def split_data(instructions: Path, split: str, words: Words, interval_s: float, geometries: Mapping[str, Any],
               executor: Path) -> dict[str, Any]:
    """A split's real windows that the two-tier model flies (``windows``: those whose anchor holds a closed-loop
    sentence, `campaign.flyable.flyable_anchors`), the real windows of every flight that may be commanded
    (``commandable``: the traffic windows' anchors, `traffic_windows.scene.commandable_windows`), the labelled
    instruction sequences (closed-loop sentences, by place in the signals), flights, signals by key, each airport's
    fault rows by flight key and its start opened by the executor spec in ``executor`` (`Start`)."""
    start = Start(instructions, split, interval_s, executor)
    signals = start.signals                                 # read once, by the start
    scenes = scenes_of(signals, instructions, split, words.spec, interval_s, geometries)
    faults: dict[str, dict[str, frozenset[int]]] = {code: {} for code in geometries}
    for index, found in faulty_flights(instructions, split).items():
        faults[signals[index].airport][signals[index].dataset_id] = fault_rows(found)
    commandable = commandable_windows(scenes, signals, split_not_commandable(instructions, split, signals))
    sentences = closed_loop_sentences(instructions, split, interval_s, words.spec)
    return {"windows": flyable_anchors(commandable, sentences), "commandable": commandable, "sentences": sentences,
            "flights": dict(enumerate(signals_flights(instructions, split))),
            "signals": {s.dataset_id: s for s in signals}, "faults": faults,
            "start": start}


def open_context(prior_dir: Path, instructions: Path, executor: Path, edges_reference: Path, device: torch.device,
                 procedure_root: Path, *, formal: bool, procedure_rules: str, speed_mask: str, data: bool = True,
                 splits: Sequence[str] = ("train", "select")) -> Context:
    """The context of a campaign: the base opened (`open_prior`: its artefact, Δ, selection and procedure masks) on
    ``device`` in eval mode (the KL term, the pull to the base, reads it beside the model, `start_model`'s copy of
    it), the finals of its procedure data, the ``splits`` (the campaign's: train and select; none for
    `campaign_validation`, which adds val after its claim), and the data term's labelled instruction sequences (none for a
    caller that trains nothing, ``data`` False: the export of the Training view, the validation readout). ``formal``
    (a formal campaign and its validation readout): the base must be stage B's formal base (`require_formal_base`).
    ``procedure_rules``: the campaign's procedure rules
    (`Context.procedure_rules`; a runner that reads no campaign: "final"). ``masks.speed``: the campaign's speed mask's
    rule (`Context.speed_mask`)."""
    prior = open_prior(prior_dir, instructions, procedure_root=procedure_root)
    if formal:
        require_formal_base(prior)
    words = Words(load_spec(instructions))
    source = ArtefactSource(instructions, prior.interval_s, prior.checkpoint.model.config.variant, prior.selection)
    sentences = [s for code in sorted(prior.geometries) for s in source.sentences("train", code)] if data else []
    if data and not sentences:
        raise ValueError(f"no train sentence in the base's selection {prior.selection!r}: no data term (D36, D76)")
    return Context(instructions=instructions, executor=executor, edges_reference=edges_reference, device=device,
                   words=words, interval_s=prior.interval_s, base=prior.checkpoint.model.to(device).eval(),
                   base_identity=prior.checkpoint.identity, geometries=prior.geometries,
                   finals={code: airport_finals(g, root=procedure_root) for code, g in prior.geometries.items()},
                   splits={split: split_data(instructions, split, words, prior.interval_s, prior.geometries, executor)
                           for split in splits},
                   data=sentences, formal=formal, procedure_rules=procedure_rules, speed_mask=speed_mask)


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
