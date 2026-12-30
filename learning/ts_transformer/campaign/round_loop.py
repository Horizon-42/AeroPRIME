"""The round of a post-training campaign: it runs the rounds of a campaign (draw the traffic windows, draw the runs of
each window from the policy, train, read out) and keeps the campaign's checkpoints, identity, start and resume. A
module shared by the runners of stages C and D, not a runner.

It holds the stage (`Stage`; stage C's `STAGE_C`), the drawing of a round's runs in one process (`speak_round`), the
selection readout of a round (`selection_readout`) and the campaign (`run_campaign`: its checkpoint and identity, its
start, its resume). The steps of a round are in their own modules: the settings and inputs `round_settings`, the draw
of the windows `round_draw`, a batch drawn and its record `round_speak`, the training pass `round_pass`, the readout's
windows and reads `round_readout`. The speakers (the policies that draw instructions) in worker processes are in
`speaker_workers`; stage C's runner is `campaign_train`. "The module docstring" and its steps, which the docstrings name,
are `campaign_train`'s: the steps of a round.

Design: post_training.md §2, §4, §8, §9 (D29, D94, D157, D162, D168, D185, D214, D221, D231, D258);
multi_control.md §7 (D146, D149, D164, D191, D194, D195, D249, D268); outline.md §5.
"""

from __future__ import annotations


import copy
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.campaign.hard_list import hard_windows_of
from ts_transformer.campaign.memory_measure import pass_memory
from ts_transformer.campaign.round_draw import batches, draw_round, draw_with_hard
from ts_transformer.campaign.round_pass import pass_seed, train_pass
from ts_transformer.campaign.record_fields import init_fields, require_fields
from ts_transformer.campaign.round_readout import counted_ends, read_batch, selection_read, selection_windows
from ts_transformer.campaign.round_settings import (
    BASE, CAMPAIGN_SCHEMA, CLAIM_READER, NEW, ROWS, START_RECORDED, Context, INPUT_PATHS, ON_SPEAK_DEVICE, POST_CHECKPOINT_SCHEMA,
    Settings,
)
from ts_transformer.campaign.round_speak import (
    Elsewhere, batch_kinds, batch_record_path, clear_rollouts, done_batches, elsewhere_records, gpu_used, launch_of,
    require_stage, speak_batch, spoken_batch,
)
from ts_transformer.campaign.taught_pass import taught_pass
from ts_transformer.campaign.window_result import WindowResult, shortfall_readout, turns_readout
from io_utils import file_sha256, utc_now, write_json_atomic
from traffic_windows.kind_names import COMPRESSED, INSERTED, INSERTED_SUFFIX, LEADER_MOVED, MOVED_START, REAL
from traffic_windows.kinds import compressed_by, inserted, leader_moved, moved_start
from traffic_windows.recorded import StartMove
from traffic_windows.scene import Window
from ts_transformer.post.branches import EasyWindows
from ts_transformer.post.traffic_attention import TrafficConfig, add_traffic_attention, load_prior, parameter_groups
from ts_transformer.prior.checkpoint import validation_claim
from ts_transformer.prior.model import Prior
from ts_transformer.prior.train import decay_groups
from vocabulary.masks.contracts import held_by_checkpoint, settings_record
from ts_transformer.repo_layout import git_state, repo_relative, this_checkout

if TYPE_CHECKING:
    from ts_transformer.campaign.speaker_workers import Speakers


#: The checkpoint formats whose identity lists each round's windows (`round.json` ``windows``), each with the format
#: that replaced it, whose identity holds only the count of its rounds (the lists made 129 MB of a 147 MB stage D
#: checkpoint, the start's identity nested in each). A stored identity of an old format is read as the newer one, with
#: the count of the list in place of the list (`held_identity`). Stage D's pair is a MIRROR of
#: `multi_settings.MULTI_CHECKPOINT_SCHEMA` (it imports this module).
LISTED_ROUNDS = {"ts-post-checkpoint-v1": POST_CHECKPOINT_SCHEMA, "ts-multi-checkpoint-v3": "ts-multi-checkpoint-v4"}


@dataclass(frozen=True)
class Stage:
    """A stage's parts of a campaign's round (stage D builds on stage C through these): the model at the start and its
    optimizer, the identity of a round's checkpoint, the draw of a round's windows (and what it counted), the drawing of
    a round's runs (its runs, its groups written; its record), the selection readout's windows and its readout, the
    record of a window in the round's record (which the identity holds: a later stage's record names its commanded
    aircraft and their shifts) and what a speaking worker runs of a batch. `run_campaign` is the round's skeleton;
    `STAGE_C` is stage C's campaign."""

    #: the model of the stage's shape and a new optimizer (what a resume and a speaking worker load a state into), and
    #: the model a new campaign starts from with a new optimizer (stage C's: `campaign_start`, the base with zero-output
    #: traffic modules or a round of another campaign)
    start_model: Callable[[Context, Settings], tuple[Prior, torch.optim.Optimizer]]
    start: Callable[[Context, Settings], tuple[Prior, torch.optim.Optimizer]]
    identity: Callable[[Context, Settings, Path, int], dict[str, Any]]
    #: a round's windows and the draw's record; the last argument: the campaign's directory (None: a draw outside a
    #: campaign), which only a draw that reads the round before reads (stage D's replayed windows, `multi_replay`)
    draw: Callable[[Context, Settings, int, Path | None], tuple[list[Window], dict[str, Any]]]
    #: the speaking and the readout of a round, each given the stage itself (``stage=``: its batch speaker and reader
    #: drive the one-process mode, and its workers are refused unless they run it)
    speak: Callable[..., dict[str, Any]]
    selection: Callable[[Context, Settings, str], list[Window]]
    readout: Callable[..., dict[str, Any]]
    record: Callable[[Window], dict[str, Any]]
    #: a batch of a round spoken (its draws, its groups written: ``(model, context, windows, places, settings,
    #: round, directory, k)``, `speak_batch`'s) and a batch of a readout read (``(model, context, windows, places,
    #: settings, split, draw)``, `read_batch`'s, run 0 by default): what a speaking worker runs (`Speakers`)
    speak_batch: Callable[[Prior, Context, Sequence[Window], Sequence[int], Settings, int, Path, int], dict[str, Any]]
    read_batch: Callable[[Prior, Context, Sequence[Window], Sequence[int], Settings, str, int], list[WindowResult]]
    #: a round's windows in batches (`batches` of the stage's batch size: stage C's ``batch_windows``, stage D's rows)
    batches: Callable[[Sequence[Window], Settings], list[list[int]]]
    #: the kind of device of each batch of `batches` (``(windows, places, settings, speak)``, ``speak`` the speak
    #: device's kind): the rule's, `batch_kinds` of the settings' rule unless the stage names another (stage D's)
    kinds: Callable[[Sequence[Window], Sequence[Sequence[int]], Settings, str], list[str]] = (
        lambda windows, places, settings, speak: batch_kinds(windows, places, settings.cpu_batches,
                                                             settings.cpu_period, settings.gpu_squares, speak))
    #: the pass of a round (``(model, context, optimizer, directory, settings, rng)``) and this process's
    #: memory in one update of it (``(context, settings, directory, stage)``): `train_pass` and `pass_memory_of`,
    #: unless the stage names others (`STAGE_C`: its gradient clip)
    train: Callable[..., dict[str, Any]] = lambda *args, **kwargs: train_pass(*args, **kwargs)
    pass_memory: Callable[..., dict[str, Any] | None] = lambda context, settings, directory, stage: pass_memory_of(
        context, settings, directory, stage,
        tied=(0.0, settings.waste_weight, settings.shortfall_weight, settings.shortfall_credit == ROWS),
        easy=settings.easy)
    #: the devices of a campaign's selection readout (`READOUT_DEVICES`), which every read of it reads by
    #: (`selection_read`): stage C's, the speak device; stage D's, its setting
    readout_devices: Callable[[Settings], str] = lambda settings: ON_SPEAK_DEVICE


def _stage_c_draw(context: Context, settings: Settings, round_: int) -> tuple[list[Window], dict[str, Any]]:
    """Stage C's draw of round ``round_``: `draw_round`, or with a hard list `draw_with_hard`."""
    rng = np.random.default_rng([settings.seed, round_])
    if settings.hard_list is None:
        return draw_round(context, settings.per_kind, rng)
    return draw_with_hard(context, settings.per_kind, settings.hard_per_kind,
                          hard_windows_of(settings.hard_list, formal=context.formal), rng)


def _stage_c_train(model: Prior, context: Context, optimizer: torch.optim.Optimizer, directory: Path,
                   settings: Settings, rng: np.random.Generator) -> dict[str, Any]:
    """Stage C's step 4: the pass of the round (`train_pass`) and, with a ``teach_lr``, the taught pass after it
    (`taught_pass`), its record under ``taught``."""
    reference = kl_reference(context, settings)
    passed = train_pass(
        model, context, optimizer, directory, settings, rng, clip_norm=settings.clip_norm, epochs=settings.epochs,
        dual_clip=settings.dual_clip, data_weight=settings.data_weight, kl_weight=settings.kl_weight,
        data_term=settings.data_weight > 0 or settings.data_readout, waste_weight=settings.waste_weight,
        shortfall_weight=settings.shortfall_weight, shortfall_rows=settings.shortfall_credit == ROWS,
        start_recorded=settings.start_scores == START_RECORDED, distil_weight=settings.distil_weight,
        distil_share=settings.distil_share if settings.distil_weight > 0 else None, kl_reference=reference,
        kl_easy_weight=settings.kl_easy_weight, easy=settings.easy)
    if settings.teach_lr == 0.0:
        return passed
    return {**passed, "taught": taught_pass(model, context.base if reference is None else reference, directory,
                                            settings, rng)}


def _stage_c_readout(model: Prior, context: Context, windows: Sequence[Window], settings: Settings,
                     speakers: Speakers | None, *, stage: Stage, turns: dict[str, Any],
                     shortfall: dict[str, Any]) -> dict[str, Any]:
    return selection_readout(model, context, windows, settings, speakers=speakers, stage=stage, turns=turns,
                             shortfall=shortfall)


#: Stage C's campaign (module docstring): its parts of a round, each read from this module when it is called (as the
#: campaign read them before the stage existed: a caller or a test that replaces one replaces it here too).
STAGE_C = Stage(start_model=lambda context, settings: start_model(context, settings),
                start=lambda context, settings: campaign_start(context, settings),
                identity=lambda context, settings, out, rounds: identity(context, settings, out, rounds),
                draw=lambda context, settings, round_, campaign=None: _stage_c_draw(context, settings, round_),
                speak=lambda *args, stage, launch: speak_round(*args, stage=stage, launch=launch),
                selection=lambda context, settings, split: selection_windows(context, settings, split),
                readout=lambda *args, stage, turns, shortfall: _stage_c_readout(*args, stage=stage, turns=turns,
                                                                                  shortfall=shortfall),
                record=lambda window: window_record(window),
                speak_batch=lambda *args: speak_batch(*args), read_batch=lambda *args: read_batch(*args),
                batches=lambda windows, settings: batches(windows, settings.batch_windows),
                train=lambda *args: _stage_c_train(*args))


def kl_reference(context: Context, settings: Settings) -> Prior | None:
    """The model stage C's KL term pulls toward (`Settings.kl_reference`): None for `BASE` (the pass takes the base);
    for `START`, the campaign's start model (`campaign_start`), frozen, in eval mode. Read again at each round's pass
    (one checkpoint), so a resumed campaign pulls toward the same model. Built with the random generators forked: the
    start's build seeds them (`traffic_model`), and the pass reads the round's own seed (`pass_seed`)."""
    if settings.kl_reference == BASE:
        return None
    with torch.random.fork_rng(devices=[context.device] if context.device.type == "cuda" else []):
        model = campaign_start(context, settings)[0].eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def speak_round(model: Prior, context: Context, windows: Sequence[Window], settings: Settings, round_: int,
                directory: Path, speakers: Speakers | None = None, *, stage: Stage = STAGE_C,
                launch: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Step 3 of a round (module docstring): every batch not done is drawn by ``stage``'s `Stage.speak_batch` (stage
    C's `speak_batch`: its runs and its informative groups), here or by ``speakers`` (the same files and records: a
    batch reads only its windows' own random numbers; refused unless they run ``stage``), each closed by its record
    (`spoken_batch`; ``launch``: this launch's time and commit); the batches that an earlier launch drew are read back
    (`done_batches`); the records of the batches done and drawn are summed in batch order: each count, the list of
    windows that differed, the outcomes (each count of outcomes by name). Under standard GRPO the counts
    ``spoken_again`` (every window of the batch) and ``differed`` (none) say nothing of the round: they are fields of
    branch training, kept in the record's format (`BranchRound`)."""
    require_stage(speakers, stage)
    launch = launch_of() if launch is None else launch
    places = stage.batches(windows, settings)
    speak = (speakers.device if speakers is not None else context.device).type

    kinds = stage.kinds(windows, places, settings, speak)
    if speakers is None and any(kind != speak for kind in kinds):
        raise ValueError("a rule that speaks batches on the CPU beside another device needs CPU speaking workers "
                         "(Speakers(cpu_workers=); D191)")
    done = done_batches(directory, windows, places, stage)
    if done:
        commits = sorted({json.loads(batch_record_path(directory, k).read_text(encoding="utf-8"))["launch"]["commit"]
                          for k in done})
        print(f"round {round_}: {len(done)} of {len(places)} batches read back, spoken at {commits}; this launch at "
              f"{launch['commit']} (D185: a changed code restarts the round or keeps them after a behaviour check)",
              flush=True)
    # the batches of the longest span first: the last batches of a round are then the short ones and the workers end
    # near together; the pass reads the groups by batch index, not by this order
    todo = sorted((k for k in range(len(places)) if k not in done),
                  key=lambda k: -windows[places[k][0]].span_s)
    def drawn(batches: list[int]) -> dict[int, Any]:
        return dict(zip(batches, speakers.speak(model, windows, places, round_, directory, batches, launch)
                        if speakers is not None else
                        [spoken_batch(stage, model, context, windows, places[k], settings, round_, directory, k, launch)
                         for k in batches]))

    spoken = drawn(todo)
    # shared speaking (`round_speak` module docstring): the batches other holders claimed, read as they are written;
    # those of a helper whose heartbeat stopped are spoken here
    elsewhere = [k for k in todo if isinstance(spoken[k], Elsewhere)]
    while elsewhere:
        got, back = elsewhere_records(directory, windows, places, stage, elsewhere)
        spoken |= got | (drawn(back) if back else {})
        elsewhere = [k for k in todo if isinstance(spoken[k], Elsewhere)]
    parts = [done[k] if k in done else spoken[k] for k in range(len(places))]
    record: dict[str, Any] = {"batches": len(parts)}
    counted: dict[str, Counter] = {"outcomes": Counter()}      # the outcomes (and GRPO's over its runs) by name
    for part in parts:
        for key, value in part.items():
            if isinstance(value, dict):
                counted.setdefault(key, Counter()).update(value)
            else:
                record[key] = record[key] + value if key in record else value
    return {**record, "windows": len(windows), **{key: dict(c) for key, c in counted.items()}}


def pass_memory_of(context: Context, settings: Settings, directory: Path, stage: Stage = STAGE_C, *,
                   windows_per_piece: int = 1, piece_gib: float | None = None, data_term: bool = True,
                   tied: tuple[float, float, float, bool], easy: EasyWindows | None = None) -> dict[str, Any] | None:
    """This process's GPU memory in one update of the pass (`memory_measure.pass_memory`: forward and backward on the
    `Settings.update_groups` longest groups written in ``directory`` with the data term's instruction sequences, and on
    one group — the longest, the widest and the densest alone: an update runs in memory pieces of one group each, so
    its peak is its largest piece's): its peak (the CUDA context and the most the allocator held in any update
    measured) and what it holds after; None on the CPU.
    Refused by name when the update did not form (fewer groups written than an update takes) or ran out of memory.
    APPROXIMATION, stated: the groups of one batch (a round's longest may need more; the archived `post_profile` measured that
    bound); the optimizer's state (twice the parameters) is not in it. ``stage``: its model at the start (the stage's
    speakers measured the groups). ``windows_per_piece``, ``piece_gib``: the pass's (`update_pairs`); with
    ``piece_gib``, the pieces' memory fitted on the way (``piece_memory``, `memory_measure.piece_memory_fit`).
    ``data_term`` False: without the data term (stage D's pass). ``tied``: the pass's weights of a group whose rewards
    are all the same (reversals, waste, shortfall), each 0 where the stage has none, and stage C's the shortfall row by
    row (D325): `post.branches.samples`' arguments after the scale. ``easy``: stage C's `Settings.easy`."""
    if context.device.type != "cuda":
        return None

    device = context.device
    model, optimizer = stage.start_model(context, settings)
    measured = pass_memory(model, context, directory, settings, sorted({1, settings.update_groups}),
                           windows_per_piece=windows_per_piece, piece_gib=piece_gib, data_term=data_term, tied=tied,
                           easy=easy)
    update = measured["updates"][str(settings.update_groups)]
    if update == "fewer groups held":
        raise SystemExit(f"the pass's memory is not measured (O15): the measured batch wrote "
                         f"{measured['groups_written']} groups, an update takes {settings.update_groups}")
    if update == "out of memory":
        raise SystemExit(f"an update of the pass ({settings.update_groups} groups) ran out of the GPU's memory beside "
                         f"one speaking worker (O15)")
    peaks = [u["gpu_peak_reserved_gib"] for u in measured["updates"].values() if isinstance(u, dict)]
    peak = gpu_used() - torch.cuda.memory_reserved(device) + int(max(peaks) * (1 << 30))
    del model, optimizer
    torch.cuda.empty_cache()
    return {"peak": peak, "now": gpu_used(), "groups": measured["groups_written"],
            "piece_memory": measured["piece_memory"]}


def selection_readout(model: Prior, context: Context, windows: Sequence[Window], settings: Settings,
                      split: str = "select", speakers: Speakers | None = None, *, stage: Stage = STAGE_C,
                      turns: dict[str, Any] | None = None, shortfall: dict[str, Any] | None = None) -> dict[str, Any]:
    """Step 5 of a round: one run of each select window, its ends by airport (module docstring); the same readout of
    ``split``'s windows (`campaign_validation`: the val days). Its batches are read here (``stage``'s `Stage.read_batch`,
    stage C's `read_batch`), or by ``speakers`` (the same ends, summed here in batch order; one process is the reference
    mode; refused unless they run ``stage``). ``turns``, when given, gets the turns of the same ends (`turns_readout`:
    how often heading and bank turn back), apart from the readout, so that the readouts of earlier rounds stay
    comparable; ``shortfall``, when given, their margin shortfalls likewise (`shortfall_readout`)."""
    places, read = selection_read(model, context, windows, settings, speakers, stage=stage, split=split)
    if turns is not None:
        turns.update(turns_readout((windows[p].scene.geometry.code, end)
                                   for batch, ends in zip(places, read, strict=True)
                                   for p, end in zip(batch, ends, strict=True)))
    if shortfall is not None:
        shortfall.update(shortfall_readout((windows[p].scene.geometry.code, end)
                                           for batch, ends in zip(places, read, strict=True)
                                           for p, end in zip(batch, ends, strict=True)))
    return counted_ends(windows, places, read)


# ---- the campaign
def window_record(window: Window) -> dict[str, Any]:
    """A window by its commanded flight, its kind, its start time, the flights it moved and its start's move; a
    compressed window also by its compression factor c (no other kind of window has the field)."""
    record = {"flight": window.commanded.key, "kind": window.kind, "row0_s": window.row0_s,
              "moved": [list(m) for m in window.moved], "start_move": asdict(window.start_move)}
    return {**record, "compression": window.compression} if window.kind == COMPRESSED else record


def window_of_record(record: Mapping[str, Any], real: Window) -> Window:
    """The window of ``record`` (`window_record`'s, as a round's ``round.json`` lists its windows) built from ``real``,
    the real window of its commanded flight, by its kind's builder (`traffic_windows.kinds`: the flight inserted, the
    leader moved, the start moved, the scene compressed) with the record's values: the window the round drew, without
    the round's draw. Refused by name unless ``real`` is a real window of the record's flight and start, and unless
    `window_record` gives the record back."""
    if real.kind != REAL or (real.commanded.key, real.row0_s) != (record["flight"], record["row0_s"]):
        raise ValueError(f"{real.commanded.key} at {real.row0_s:g} s ({real.kind}) is not the real window of {record}")
    kind = record["kind"]
    if kind == REAL:
        window = real
    elif kind in (INSERTED, LEADER_MOVED):
        (key, shift_s), = record["moved"]
        window = (inserted(real, key.removesuffix(INSERTED_SUFFIX), shift_s) if kind == INSERTED
                  else leader_moved(real, key, shift_s))
    elif kind == MOVED_START:
        window = moved_start(real, StartMove(**record["start_move"]))
    elif kind == COMPRESSED:
        window = compressed_by(real, record["compression"])
    else:
        raise ValueError(f"a window record's kind is one of {(REAL, INSERTED, LEADER_MOVED, MOVED_START, COMPRESSED)}, "
                         f"not {kind!r}")
    if window_record(window) != dict(record):
        raise ValueError(f"the window built from {record} records as {window_record(window)}")
    return window


def identity(context: Context, settings: Settings, out: Path, rounds: int) -> dict[str, Any]:
    """A post-trained checkpoint's identity after ``rounds`` rounds: its format, the base model's identity, the
    mask contract it draws under, the shape of Traffic Attention, the seed and the count of its rounds (each round's
    windows are in its ``round.json``)."""
    return {"schema": POST_CHECKPOINT_SCHEMA, "base": context.base_identity, "mask_contract": settings.mask_contract,
            "traffic": TrafficConfig(settings.traffic_hidden, settings.traffic_heads).to_dict(), "seed": settings.seed,
            "rounds": rounds}


def held_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """A stored checkpoint's identity as today's formats read it: one of a format that listed each round's windows
    (`LISTED_ROUNDS`) in the newer format, with the count of its rounds; a start's identity in it (stage D's ``start``)
    read the same way. A start from the base has no format and no rounds (`multi_round.start_identity`)."""
    out = dict(identity)
    if "schema" in out and out["schema"] in LISTED_ROUNDS:
        out.update(schema=LISTED_ROUNDS[out["schema"]], rounds=len(out["rounds"]))
    if "start" in out:
        out["start"] = held_identity(out["start"])
    return out


def done_rounds(out: Path) -> int:
    """The rounds done: round 0, 1, … each with its checkpoint (the last file a round writes)."""
    r = 0
    while (out / f"round_{r}" / "checkpoint.pt").exists():
        r += 1
    return r


def inputs_here(inputs: Mapping[str, Any], main: Path | None = None) -> dict[str, Any]:
    """A campaign's inputs with each recorded path (`INPUT_PATHS`) as this checkout reads it (`this_checkout`, the rule
    of the Training exports; ``main``, the main checkout they were recorded under, where it is not this machine's), so
    that a campaign recorded in a worktree, or on another machine, can be read from another checkout."""
    return {**inputs, **{key: str(this_checkout(inputs[key], main=main)) for key in INPUT_PATHS}}


def start_here(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """``inputs`` with its start campaign (``settings.start.campaign``, a recorded path) as this checkout names it
    (`this_checkout`, then repository-relative), so that a resume compares a start recorded at another place or before
    the data move with the one it is given."""
    start = inputs["settings"]["start"]
    if start is None:
        return dict(inputs)
    return {**inputs, "settings": {**inputs["settings"],
                                   "start": {**start, "campaign": repo_relative(this_checkout(start["campaign"]))}}}


#: The settings a resume may change: the rounds (`RESUME_MAY_CHANGE`; see `open_campaign`) and the rule of the batches
#: drawn on the CPU (a speed choice: each batch's record holds its device).
RULE = ("cpu_batches", "cpu_period", "gpu_squares")


#: The learning rates a resume may change: from the round the resume starts, each optimizer group's rate is its
#: setting's (`campaign_model`).
LEARNING_RATES = ("prior_lr", "traffic_lr")


#: The memory pieces of the pass that a resume may change (windows per piece, the packing's budget): the gradient is
#: the same to float rounding, the memory is the profile's (a profiled setting); a settings type without them (stage
#: C's) has none to change.
PIECES = ("windows_per_piece", "piece_gib")


RESUME_MAY_CHANGE = ("rounds", *RULE, *LEARNING_RATES, *PIECES)


def but_resumable(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """The inputs with the settings a resume may change left out (`RESUME_MAY_CHANGE`)."""
    return {**inputs, "settings": {k: v for k, v in inputs["settings"].items() if k not in RESUME_MAY_CHANGE}}


def open_campaign(out: Path, inputs: dict[str, Any], git: dict[str, Any], checks: Any, *,
                  schema: str = CAMPAIGN_SCHEMA, reader: str = CLAIM_READER,
                  settings_type: Callable[..., Any] = Settings, restart_round: bool = False) -> dict[str, Any]:
    """``campaign.json``: a new campaign's, or a resume's. A resume is refused unless its inputs are the record's — the
    recorded paths as this checkout reads them (`inputs_here`), the recorded settings as ``settings_type`` reads them (every
    field from the record, `record_fields.require_fields`), the settings a resume may change left out
    (`RESUME_MAY_CHANGE`) — and its rounds at least the record's, or exactly the rounds done (the campaign then ends
    there, a round left half done kept as it is); more rounds raise the record's count, its paths kept as recorded, and
    are refused once the campaign's val read is claimed (`campaign_validation`), spent or not; a changed rule of the CPU's
    batches is the record's from then on. Each resume adds its entry: the time, the commit, the checks, the paths it
    read, the rounds and the rule before and after it and whether it restarted the round left half done. A round left
    half done (its directory without its checkpoint) keeps the batches it drew (`done_batches`), or with
    ``restart_round`` is moved aside as ``round_<r>.aborted-<UTC>``. A stage's own campaign gives its format
    (``schema``), the reader of its val read's claim (``reader``) and its settings (``settings_type``); stage C's by
    default."""
    path = out / "campaign.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["schema"] != schema:
            raise SystemExit(f"{out}: a {record['schema']} campaign, not {schema}")
        recorded, asked = inputs_here(record["inputs"]), inputs_here(inputs)
        require_fields(init_fields(settings_type), settings_record(recorded["settings"]), f"{path}: the settings")
        recorded = start_here({**recorded, "settings": asdict(settings_type(**recorded["settings"]))})
        asked = start_here(asked)
        if but_resumable(recorded) != but_resumable(asked):
            raise SystemExit(f"{out}: a campaign of other inputs or settings; a resume takes the same, its rounds or more")
        before, after = recorded["settings"]["rounds"], asked["settings"]["rounds"]
        if after < before and after != done_rounds(out):
            raise SystemExit(f"{out}: a campaign of {before} rounds, {done_rounds(out)} done; a resume may raise the "
                             f"rounds or lower them to the rounds done (D258), not to {after}")
        if after > before and validation_claim(out, reader) is not None:
            raise SystemExit(f"{out}: its val read is claimed ({validation_claim(out, reader)}); its rounds are not "
                             f"raised after it (P47)")
        left = out / f"round_{done_rounds(out)}"
        if left.exists() and restart_round:
            aborted = left.with_name(f"{left.name}.aborted-{utc_now().replace(':', '')}")
            left.rename(aborted)
            record["aborted"].append(aborted.name)
        record["inputs"]["settings"]["rounds"] = after
        rule = [[held["settings"][name] for name in RULE] for held in (recorded, asked)]
        if rule[0] != rule[1]:                       # a record without the rule left as it was while it holds
            record["inputs"]["settings"].update(zip(RULE, rule[1]))
        rates = [[held["settings"][name] for name in LEARNING_RATES] for held in (recorded, asked)]
        if rates[0] != rates[1]:
            record["inputs"]["settings"].update(zip(LEARNING_RATES, rates[1]))
        pieces = {name: {"before": recorded["settings"][name], "after": asked["settings"][name]}
                  for name in PIECES if name in asked["settings"]}          # the settings type's own
        record["inputs"]["settings"].update({name: held["after"] for name, held in pieces.items()})
        record["resumed"].append({"utc": utc_now(), "git": git, "checks": checks,
                                  "inputs": {key: asked[key] for key in INPUT_PATHS},
                                  "rounds": {"before": before, "after": after},
                                  "rule": {"before": rule[0], "after": rule[1]},
                                  "learning_rates": {"before": rates[0], "after": rates[1],
                                                     "from_round": done_rounds(out)},
                                  "pieces": {**pieces, "from_round": done_rounds(out)},
                                  "restart_round": restart_round})
        write_json_atomic(path, record)
        return record
    if out.exists():
        raise SystemExit(f"{out} exists and holds no campaign")
    out.mkdir(parents=True)
    record = {"schema": schema, "started_utc": utc_now(), "inputs": inputs, "git": git, "checks": checks,
              "aborted": [], "resumed": []}
    write_json_atomic(path, record)
    return record


def traffic_model(context: Context, seed: int, traffic: TrafficConfig) -> Prior:
    """The base model with zero-output Traffic Attention modules of shape ``traffic``, their other weights drawn from
    ``seed`` (so a campaign is the same from its start), on the context's device, in eval mode. Stage C's start
    (`start_model`) and stage D's start from the base (`multi_round.stage_d`) use it."""
    model = copy.deepcopy(context.base)
    torch.manual_seed(seed)
    add_traffic_attention(model, traffic)
    return model.to(context.device).eval()


def start_model(context: Context, settings: Settings) -> tuple[Prior, torch.optim.Optimizer]:
    """The model at the start (`traffic_model` of the campaign's seed and traffic shape) and its optimizer."""
    model = traffic_model(context, settings.seed, TrafficConfig(settings.traffic_hidden, settings.traffic_heads))
    return model, torch.optim.AdamW(decay_groups(model, parameter_groups(model, settings.prior_lr, settings.traffic_lr),
                                                 settings.decay_scope), weight_decay=settings.weight_decay)


def round_done(campaign: Path, round_: int) -> bool:
    """Whether round ``round_`` of ``campaign`` is done: its checkpoint (the last file a round writes) is there. A start
    needs only its own round: the rounds before it, and the sources of the source, were checked when they were made."""
    return round_ >= 0 and (campaign / f"round_{round_}" / "checkpoint.pt").exists()


def start_checkpoint(start: Mapping[str, Any]) -> Path:
    """The checkpoint a campaign's ``start`` names (`Settings.start`), in this checkout."""
    return this_checkout(start["campaign"]) / f"round_{start['round']}" / "checkpoint.pt"


def source_campaign(campaign: Path, round_: int, *, formal: bool) -> dict[str, Any]:
    """The record of the campaign a start comes from, refused by name unless it is a campaign of stage C
    (`CAMPAIGN_SCHEMA`) with round ``round_`` done and, for a formal campaign (``formal``), not a smoke one."""
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] != CAMPAIGN_SCHEMA:
        raise ValueError(f"{campaign} is a {record['schema']} campaign, not {CAMPAIGN_SCHEMA}")
    if formal and record["inputs"]["smoke"]:
        raise ValueError(f"{campaign} is a smoke campaign: a formal campaign does not start from it")
    if not round_done(campaign, round_):
        raise ValueError(f"{campaign} holds no checkpoint of round {round_}")
    return record


def start_of(campaign: Path, round_: int, *, formal: bool) -> dict[str, Any]:
    """The setting of a start from round ``round_`` of ``campaign`` (`Settings.start`): the campaign as this
    checkout names it (repository-relative), the round and its checkpoint's sha256; the source's rules
    (`source_campaign`) refused by name first."""
    source_campaign(campaign, round_, formal=formal)
    return {"campaign": repo_relative(this_checkout(campaign)), "round": round_,
            "checkpoint_sha256": file_sha256(campaign / f"round_{round_}" / "checkpoint.pt")}


def round_start(context: Context, start: Mapping[str, Any], seed: int) -> tuple[Prior, dict[str, Any]]:
    """Round ``start["round"]`` of the campaign ``start["campaign"]`` opened as a start, in eval mode, with its
    identity — refused by name unless the checkpoint's
    bytes are the recorded ones, the source's rules hold (`source_campaign`: a formal campaign, ``context.formal``,
    from a formal one), its identity is of this base, under its campaign's mask contract, with its campaign's traffic shape,
    after that round, and the new campaign's ``seed`` is not its source's (so that its rounds draw new windows). Stage C's
    start of a campaign (`campaign_start`) and stage D's start call it."""
    state, held, source = _start_state(context, start, seed, traffic=True)
    model, _ = start_model(context, source)
    model.load_state_dict(state["model"])
    return model.eval(), held


def _start_state(context: Context, start: Mapping[str, Any], seed: int, *, traffic: bool
                 ) -> tuple[dict[str, Any], dict[str, Any], Settings]:
    """The checkpoint a start names (its state), its identity and its campaign's settings, refused by name as
    `round_start` says; ``traffic`` False: the traffic shape and features are not compared (the start's prior alone is
    taken, `Settings.start_traffic` `NEW`)."""
    path = start_checkpoint(start)
    if file_sha256(path) != start["checkpoint_sha256"]:
        raise ValueError(f"{path}: not the checkpoint the campaign started from (its sha256 is not the recorded one)")
    source = settings_of(source_campaign(this_checkout(start["campaign"]), start["round"], formal=context.formal))
    state = torch.load(path, weights_only=False, map_location=context.device)
    held = held_identity(state["identity"])
    expected = {"schema": POST_CHECKPOINT_SCHEMA, "base": context.base_identity}
    if traffic:
        expected["traffic"] = TrafficConfig(source.traffic_hidden, source.traffic_heads).to_dict()
    if ({k: held[k] for k in expected} != expected or not held_by_checkpoint(held, source.masks)
            or held["rounds"] != start["round"] + 1):
        raise ValueError(f"{path}: a checkpoint of another base, masks, traffic shape or round than the start's")
    if held["seed"] == seed:
        raise ValueError(f"{path}: its campaign's seed is {seed}; a campaign from a round takes another seed, so that its "
                         f"rounds draw new windows (D162)")
    return state, held, source


def campaign_start(context: Context, settings: Settings) -> tuple[Prior, torch.optim.Optimizer]:
    """The model a campaign starts from and a new optimizer: the base model with zero-output Traffic Attention modules
    (``settings.start`` None), or the weights of a round of another campaign (``settings.start``, `round_start`), also
    refused by name unless its traffic shape is this campaign's; with ``settings.start_traffic`` `NEW`, that round's
    prior alone, with the new zero-output modules of the campaign's seed (`traffic_attention.load_prior`), so that the
    start speaks as the round's prior with no traffic. The optimizer starts afresh, and the KL term pulls toward the base,
    or with `Settings.kl_reference` `START` toward this start (`kl_reference`)."""
    model, optimizer = start_model(context, settings)
    if settings.start is None:
        return model, optimizer
    if settings.start_traffic == NEW:
        state, _, _ = _start_state(context, settings.start, settings.seed, traffic=False)
        load_prior(model, state["model"])          # in place: the optimizer holds these parameters, with no state yet
        return model, optimizer
    source, held = round_start(context, settings.start, settings.seed)
    if held["traffic"] != TrafficConfig(settings.traffic_hidden, settings.traffic_heads).to_dict():
        raise ValueError(f"{start_checkpoint(settings.start)}: a checkpoint of another base, masks, traffic shape or round "
                         f"than the start's (its traffic shape is not this campaign's)")
    model.load_state_dict(source.state_dict())     # in place: the optimizer holds these parameters, with no state yet
    return model, optimizer


def settings_of(record: Mapping[str, Any]) -> Settings:
    """A campaign's settings as its ``campaign.json`` records them, every field from the record
    (`record_fields.require_fields`)."""
    settings = settings_record(record["inputs"]["settings"])
    require_fields(init_fields(Settings), settings, "a stage C campaign's settings")
    return Settings(**settings)


def round_model(context: Context, settings: Settings, out: Path, round_: int | None) -> Prior:
    """The model of campaign ``out`` after round ``round_`` (its checkpoint), or at its start (None: `campaign_start`),
    in eval mode; a checkpoint is refused unless its identity is this campaign's on this base, under its mask contract
    (`contracts.held_by_checkpoint`)."""
    if round_ is None:
        return campaign_start(context, settings)[0].eval()
    model, _ = start_model(context, settings)
    state = torch.load(out / f"round_{round_}" / "checkpoint.pt", weights_only=False, map_location=context.device)
    held = held_identity(state["identity"])
    expected = {"schema": POST_CHECKPOINT_SCHEMA, "base": context.base_identity,
                "traffic": TrafficConfig(settings.traffic_hidden, settings.traffic_heads).to_dict(),
                "seed": settings.seed}
    if ({k: held[k] for k in expected} != expected or not held_by_checkpoint(held, settings.masks)
            or held["rounds"] != round_ + 1):
        raise ValueError(f"{out}/round_{round_}: a checkpoint of another base, masks, traffic shape, seed or round")
    model.load_state_dict(state["model"])
    return model.eval()


def campaign_model(out: Path, context: Context, settings: Settings, stage: Stage = STAGE_C
                   ) -> tuple[Prior, torch.optim.Optimizer]:
    """The model and optimizer that campaign ``out``'s next round starts from: a new campaign's the stage's start
    (`Stage.start`), a resumed one's its last checkpoint loaded into the stage's model (`Stage.start_model`), each
    optimizer group's rate then its setting's (`LEARNING_RATES`: a resume may change them; the same rates leave the
    state as loaded)."""
    first = done_rounds(out)
    model, optimizer = stage.start_model(context, settings) if first else stage.start(context, settings)
    if first:
        state = torch.load(out / f"round_{first - 1}" / "checkpoint.pt", weights_only=False, map_location=context.device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rates = {"prior": settings.prior_lr, "traffic": settings.traffic_lr}
        for group in optimizer.param_groups:
            group["lr"] = rates[group["name"]]
    return model, optimizer


def run_campaign(out: Path, settings: Settings, context: Context, speakers: Speakers | None = None,
                 stage: Stage = STAGE_C) -> None:
    """The rounds not yet done (module docstring), each closed by its checkpoint; the runs drawn by ``speakers`` when
    given (`Speakers`, refused unless they run ``stage``); ``stage``'s parts of a round (stage C's, `STAGE_C`): a new
    campaign starts from the stage's start (`Stage.start`), a resumed one loads its last checkpoint into the stage's
    model (`Stage.start_model`). A round's runs are all drawn first, then the training pass runs."""
    require_stage(speakers, stage)
    first = done_rounds(out)
    model, optimizer = campaign_model(out, context, settings, stage)
    select = stage.selection(context, settings, "select")
    launch = launch_of()
    for round_ in range(first, settings.rounds):
        directory = out / f"round_{round_}"
        directory.mkdir(exist_ok=round_ == first)          # a round left half done keeps its done batches
        if round_:
            clear_rollouts(out / f"round_{round_ - 1}")    # the newest round's rollouts kept (`round_speak`)
        windows, drawn = stage.draw(context, settings, round_, out)
        context.splits["train"]["start"].release()        # a round's flights kept, not the campaign's
        if speakers is not None and context.device.type == "cuda":
            torch.cuda.empty_cache()      # the speakers share the GPU: the memory this process cached in the last pass
        spoken = stage.speak(model, context, windows, settings, round_, directory, speakers, stage=stage, launch=launch)
        spoken_utc = utc_now()
        torch.manual_seed(pass_seed(settings.seed, round_))                        # the data term's dropout
        passed = stage.train(model, context, optimizer, directory, settings,
                             np.random.default_rng([settings.seed, round_, 1]))
        passed_utc = utc_now()
        if speakers is not None and context.device.type == "cuda":
            torch.cuda.empty_cache()     # the memory of the pass, before the speakers read
        turns: dict[str, Any] = {}
        shortfall: dict[str, Any] = {}
        readout = stage.readout(model, context, select, settings, speakers, stage=stage, turns=turns,
                                shortfall=shortfall)
        written = sorted(directory.glob("groups_*.pt"))
        record = {
            "round": round_, "git": git_state(), "finished_utc": utc_now(), "draw": drawn,
            # information: when the drawing and the pass ended (the readout ended at ``finished_utc``)
            "spoken_utc": spoken_utc, "passed_utc": passed_utc,
            "speak_workers": speakers.workers if speakers is not None else 1,         # information (`Speakers`)
            "speak_device": str(speakers.device if speakers is not None else context.device),      # information
            "cpu_workers": speakers.cpu_workers if speakers is not None else 0,       # information
            "windows": [stage.record(w) for w in windows], "speaking": spoken,
            "groups_bytes": sum(p.stat().st_size for p in written), "pass": passed, "selection_readout": readout,
            "turns_readout": turns, "shortfall_readout": shortfall}
        write_json_atomic(directory / "round.json", record)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "identity": stage.identity(context, settings, out, round_ + 1)}, directory / "checkpoint.pt")
        for path in written:                                # read by this round's pass only; their size is recorded
            path.unlink()
        for path in directory.glob("claim_*"):              # shared speaking's claims (`round_speak.claimed`)
            path.unlink()
        print(json.dumps({"round": round_, "pass": passed,
                          "readout": {code: r["reward_mean"] for code, r in readout.items()}}), flush=True)
