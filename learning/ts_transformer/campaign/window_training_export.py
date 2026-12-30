"""The Training export of stages C and D: for each airport, a set of traffic windows for the Training view of the frontend.

One export for both stages (the runner `campaign_training_export` picks the stage by the campaign's format). This module
holds what the stages share — the draw's arguments, the flight of each round's model through the window loop, the
window's payload, the set and its index entry (`export_sets`) — and stage C's parts (`STAGE_C`); a stage gives its own
parts through `StageExport` (stage D's: `multi_training_export.STAGE_D`). Stage C is the post-training with one
commanded aircraft, stage D commands every arrival of the window. For each airport the export writes a set of traffic
windows of recorded traffic that the Training view reads. A window holds:

- the head of the commanded flight (as stage A gives it: its observed track, its open-loop instruction sequence and its
  labelled closed-loop sequence at the campaign's Δ, `training_sets.split_flights`);
- the surrounding aircraft, replayed from their records over the window, each with its kind: a recorded arrival or,
  in a campaign at the level ``departures``, a recorded departure (`traffic_payload`);
- for each chosen round of a post-training campaign, the instruction sequence (sentence) that its model drew for the
  commanded aircraft, flown: its instructions and the probability of each in the distribution it was drawn from, its
  flown track and attitude, outcome and crossing, its reward and the rows where the speed mask acted;
- the end of the window: its losses of separation, each with its two aircraft, the aircraft that is responsible and
  the minimum it broke, and the steps at which a surrounding aircraft read a faulty point.

Beside the sets, the airport's procedure file (`campaign.training_procedure`), which the view draws for every set:
written where there is none, refused where it holds another.

The window format is shared by stages C and D (`post.training_files`): its commanded aircraft are a list, of one in a
stage C window. A window of several (the synthetic fixture of the frontend) is written with the sentence of each
aircraft, the row from which it is silent (`silent_row`) and the losses of the window once for each pair
(`round_end_payload`); each aircraft flies with its own uniform random numbers (`member_numbers`).

WHICH WINDOWS (stage C; stage D's: `multi_training_export`). ``--per-airport`` real windows of each airport of
``--split`` (train or select; the val days are read only by a planned readout), drawn once with ``--seed`` from those
that do not open inside a loss of separation. For each, the windows of ``--kinds`` are built from it (A, D, B:
`traffic_windows.kinds.kind_window`, with the census's ranges); a kind of which the window admits none, or one that
opens inside a loss, is left out and counted. Every round flies the same windows with the same random numbers
(`round_readout.readout_numbers`), so that the rounds stand side by side. Or ``--windows`` (a window list,
`post.window_lists`): the windows of the list in place of the draw (refused with ``--per-airport`` or ``--kinds``). Each
listed window is found by its identity among the campaign's select windows that a list can name (`StageExport.find`: in
stage C, the real windows that do not open inside a loss; a list of another stage or split is refused by name), whatever
selection the list was read from; a window not found there is left out and named in the set. Each window flies with the
random numbers of ``--seed`` and its place in the list (the numbers of the drawn set), so that one list and seed give
each window the same numbers in every campaign. The cohort of the set is ``drawn`` or ``listed`` (the list's path,
sha256, sentence and count, the seed, and the windows of the airport not found).

WHICH ROUNDS. ``--rounds``: ``start`` (the model at the start, `round_loop.campaign_start`: the base model with Traffic
Attention modules of zero output, or the round of another campaign that it starts from; the set names it by
``model.settings.start``) and the numbers of rounds whose checkpoint the campaign holds (`round_loop.round_model`,
refused for another base, other masks or another traffic shape).

THE SENTENCE IS THE EXPORT'S OWN READOUT: the windows are flown here (`WindowLoop`), and what is written comes from that
flight: the instructions, and the executor's record on the 2 s rows (the landing judge's outcome and crossing for a
flight that the executor was done with; a window ended at a loss of separation is drawn to the end of the row it ended
in). The live executor flies the segment of an instruction again from the same start and must give the same states
(the backend's test). The speaker's per-row records that the stage B sets carry (the probability of "go-around", the
blocked instructions) are not written: in the stage B loop, a window ended by its caller has none.

CHECKS: no conformance check runs here (they run at the campaign's start, in the tests and by `conformance`).

WRITES a set ``<root>/<airport>/training/<set-id>/sample.json`` and its entry in the stage's index
(``<root>/<airport>/training/index_post_v5.json`` for stage C, ``index_multi_v3.json`` for stage D;
`post.training_files`); refused when the set exists. Every airport is built before any is written. From a clean tree
(the set records the commit) unless ``--smoke``; a smoke campaign gives only a smoke set.

A set names no speed readout.

Design: post_training.md §8, §9 (D29, D30, D93, D104, D113, D114, D162, D176, D231); multi_control.md (D141, D144,
D145, D166, D232); frontend.md §5.7, §8 (D156); prior.md (D127); vocabulary.md (D69, D73); outline.md §6.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.autopilot.closed_loop import open_closed_loop
from landing_judge import TIMEOUT, FlownWind
from ts_transformer.campaign.training_procedure import procedure_text, require_procedure, write_procedure
from ts_transformer.campaign.round_draw import batches
from traffic_windows.kinds import judged_window, kind_window
from ts_transformer.campaign.round_loop import inputs_here, round_model, settings_of
from ts_transformer.campaign.round_readout import readout_numbers, readout_pool
from ts_transformer.campaign.round_settings import (CAMPAIGN_SCHEMA, KINDS, POST_CHECKPOINT_SCHEMA, CampaignPaths, Context,
                                                   open_context)
from ts_transformer.campaign.training_flights import crossing_payload, last_state_cycle
from ts_transformer.campaign.training_sets import (
    FORMATS, ChangedFlight, airport_head, events, flown_sentence, runway_hae_minus_msl_m, split_flights,
)
from ts_transformer.campaign.window_loop import WindowLoop
from ts_transformer.campaign.window_result import WindowResult
from labeller import training_files as stage_a_files
from vocabulary.spec import READING_RULE
from vocabulary.words import Words
from io_utils import file_sha256
from ts_transformer.post.loss import CLIP
from ts_transformer.post import training_files as files
from traffic_windows.recorded import NO_START_MOVE, StartMove
from traffic_windows.kind_names import COMPRESSED, INSERTED_SUFFIX, MOVED_START, REAL
from traffic_windows.scene import Window
from traffic_windows.judge import opens_inside_loss
from traffic_windows.traffic_levels import ARRIVALS, DEPARTURES, RecordedTraffic
from trajectory_data_process.identity import ARRIVAL, DEPARTURE
from ts_transformer.post.window_lists import ListedWindow, WindowList, read_window_list
from ts_transformer.prior.checkpoint import CHECKPOINT_SCHEMA, run_config, trained_settings
from ts_transformer.prior.model import Prior
from vocabulary.masks.contracts import add_contract_argument, contract_given
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from data_roots import PUBLISHED_AIRPORTS_ROOT, repo_path
from ts_transformer.repo_layout import git_state, repo_relative, this_checkout

#: The splits a set is exported from (the val days are read only by a planned readout).
SPLITS = ("train", "select")
#: The model at the start of a campaign, as ``--rounds`` names it.
START = "start"
#: The levels of recorded traffic the Training view draws (the user, 2026-11-22): the arrivals, and the departures in a
#: grey of their own. The level ``all`` is refused: its ``other`` tracks are not drawn (the user set it aside,
#: `recorded_traffic_kinds.md` §3 item 1).
DRAWN_LEVELS = (ARRIVALS, DEPARTURES)
#: The kinds of recorded aircraft a window's traffic holds (`traffic_payload`), as the set writes them.
DRAWN_KINDS = (ARRIVAL, DEPARTURE)


# ---- the windows
def chosen_windows(context: Context, split: str, airport: str, per_airport: int, kinds: Sequence[str], seed: int
                   ) -> tuple[list[Window], dict[str, Any]]:
    """The airport's windows (module docstring): ``per_airport`` real windows drawn with ``seed`` from those of
    ``split`` that do not open inside a loss, and for each the windows of ``kinds`` built from it, in that order;
    and the count of what the draw left out."""
    data, separation, finals = context.splits[split], context.separations[airport], context.finals[airport]
    step_s = context.words.spec.step_s
    pool = [w for w in data["windows"] if w.scene.geometry.code == airport
            and not opens_inside_loss(w, separation, finals, step_s)]
    picked = sorted(np.random.default_rng([seed, 1 << 29]).permutation(len(pool))[:per_airport])
    out: list[Window] = []
    left_out: Counter = Counter()
    for place in picked:
        real = pool[int(place)]
        rng = np.random.default_rng([seed, 1 << 28, int(place)])
        for kind in kinds:
            window = kind_window(kind, real, rng, separation)
            if window is None or opens_inside_loss(judged_window(window, data["signals"], step_s), separation, finals,
                                                   step_s):
                left_out[kind] += 1
            else:
                out.append(window)
    return out, {"pool": len(pool), "real": len(picked), "leftOut": dict(left_out)}


# ---- flying a round's model
def sentence_payload(loop: WindowLoop, b: int, result: WindowResult, first_row: int, executed: Any, aero: np.ndarray,
                     reference: Any, words: Words) -> dict[str, Any]:
    """The sentence of the commanded aircraft of row ``b`` as the Training view draws it (module docstring): its
    instructions, their events and their probabilities (`training_files.word_probabilities`; null in a given row), the
    block of a flown sentence (`training_sets.flown_sentence`: the executor's record on the 2 s rows from the first
    generated step — for a taken-over aircraft from the end of its given rows, ``flownFromRow`` — its attitude, outcome,
    crossing and the envelopes of its instructions), its reward, the row from which it is silent (`silent_row`) and the
    rows where the speed mask acted. ``reference``: the commanded
    flight's observed signals (its identity)."""
    closed = loop.speaking.loop
    geometry = closed.geometries[b]
    first = loop.speaking.start
    # the executor flies an aircraft from its first generated step; a taken-over one from the end of its given rows
    flown_from = (first + result.given) * loop.every
    if not loop.speaking.ended[b]:
        # the executor was done with it — a silent aircraft too (it was responsible for a loss and flew on to an end of
        # its own): the judge's outcome, end and crossing (its reward stays the loop's: 0 for that loss)
        judged = closed.outcome(b)
        outcome = judged.outcome
        last = last_state_cycle(judged.outcome, judged.end_row)
        crossing = crossing_payload(judged, executed, b, geometry)
        end_cycle = int(judged.end_row)
    else:                       # its caller ended it at its loss (stage C's window), or halted it silent: its row's end
        outcome = result.outcome
        last = (len(result.states) - flown_from - 1) * closed.row_cycles
        crossing, end_cycle = None, last
    # unrounded: the live segment is checked against it within the executor's bound;
    # the envelopes read the sentence the executor heard (`Spoken`): from its start, after the given rows (its sentence
    # time 0 there), a taken-over aircraft's first step written over the words in force after them
    heard = closed.spoken.sentences()[b, : len(result.words) - result.given]
    heard_at = closed.spoken.positions()[b, : len(result.words) - result.given]
    block = flown_sentence(executed, b, geometry, reference, heard, heard_at, closed.interval_s, aero[b], words,
                           outcome=outcome, end_cycle=end_cycle, last_cycle=last, crossing=crossing,
                           flown_wind=FlownWind.of(closed.winds, b))
    return {
        "rows": len(result.words), "words": result.words.astype(int).tolist(),
        "events": events(result.words, None, geometry, words),
        "wordProbability": stage_a_files.word_probabilities(result.word_probability, result.words),
        "firstRow": first_row, "startRow": first,
        "flownFromRow": flown_from, **block, "timedOut": outcome == TIMEOUT,
        "goArounds": int(result.go_arounds), "reward": float(result.reward),
        "silentFromRow": silent_row(result, int(loop.speaking.loop.join_ticks[b]), first),
        "speedMaskRows": int(result.speed_mask_rows)}


def silent_row(result: WindowResult, join: int, start: int) -> int | None:
    """The row of an aircraft's sentence (from its first generated step) from which it is silent (it was responsible for
    a loss and its window flew on, the model saying only "unchanged" to it): the row of the tick of its loss, ``join``
    its join tick and ``start`` the Δ rows to its first generated step; None when it was not silent (no loss, or its
    loss ended the window there: a stage C window of one commanded aircraft)."""
    if result.loss_step is None:
        return None
    row = result.loss_step - join - start
    return row if row < len(result.words) else None


def round_end_payload(results: Sequence[WindowResult], keys: Sequence[str], window: Window) -> dict[str, Any]:
    """Window ``window``'s end in a round, from its commanded aircraft's ends (``results``, their ``keys``, in the
    window's order): its losses of separation — those that its commanded aircraft are responsible for (at most one in a
    stage C window of one), one entry for each pair and step with every commanded aircraft responsible for it, each
    costing the window reward W (the reward of a responsible aircraft is 0) — each with its step and time from the
    window's row 0, its two aircraft, the minimum it broke and whether the other aircraft read a faulty point near it;
    and the steps at which a surrounding aircraft read a faulty point."""
    losses: dict[tuple[int, frozenset[str]], dict[str, Any]] = {}
    for key, result in zip(keys, results, strict=True):
        if result.loss is None:
            continue
        pair = (int(result.loss_step), frozenset((key, result.other)))
        if pair in losses:
            losses[pair]["answering"].append(key)
            losses[pair]["readsFault"] = losses[pair]["readsFault"] or bool(result.loss_reads_fault)
            continue
        losses[pair] = {
            "step": int(result.loss_step), "timeS": round(window.step_s(result.loss_step) - window.step0_s, 3),
            "aircraft": [key, result.other], "answering": [key],
            "kind": result.loss.kind, "relation": result.loss.relation, "requiredM": round(result.loss.required_m, 1),
            "distanceM": round(result.loss.distance_m, 1), "verticalM": round(result.loss.vertical_m, 1),
            "wakeKnown": bool(result.loss.wake_known), "readsFault": bool(result.loss_reads_fault), "costsW": True}
    return {"losses": list(losses.values()), "faultySteps": int(results[0].faulty_steps)}


def member_numbers(seed: int, place: int, member: int) -> np.random.Generator:
    """The uniform random numbers of commanded aircraft ``member`` of window ``place``: those of the anchor are the
    selection readout's (`round_readout.readout_numbers`, as for a stage C window of one); those of a later member are
    the stage D readout's (the same function with ``member``)."""
    return readout_numbers(seed, place) if member == 0 else readout_numbers(seed, place, member=member)


@dataclass(frozen=True)
class Flying:
    """How a stage's set flies its windows (`fly_round`): its batches of the windows' places, each commanded aircraft's
    numbers (window place, member), the window loop's options and a window's end in a round
    (the loop, its window w of the batch, the window, its commanded aircraft's ends in its order → the payload)."""

    batches: Callable[[Sequence[Window]], list[list[int]]]
    numbers: Callable[[int, int], np.random.Generator]
    options: Mapping[str, Any]
    end: Callable[[WindowLoop, int, Window, Sequence[WindowResult]], dict[str, Any]]


#: Each commanded aircraft's numbers in a set: (the window's place in the set, the aircraft's in the window) → numbers.
Numbers = Callable[[int, int], np.random.Generator]


def stage_c_flying(batch_windows: int, numbers: Numbers) -> Flying:
    """Stage C's flying (module docstring): `round_draw.batches` of ``batch_windows`` rows, the set's ``numbers``, stage
    C's loop (no options) and `round_end_payload` (the losses that its commanded aircraft are responsible for)."""
    return Flying(batches=lambda windows: batches(windows, batch_windows), numbers=numbers, options={},
                  end=lambda flown, w, window, ends: round_end_payload(
                      ends, [flown.records[b].key for b in flown.members[w]], window))


def fly_round(model: Prior, context: Context, split: str, windows: Sequence[Window], flying: Flying
              ) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]], list[np.ndarray]]:
    """Every window flown by ``model`` (module docstring) as ``flying`` gives (`Flying`: its batches, which command each
    flight once, each aircraft's fixed numbers, the loop's options, a window's end): each window's commanded aircraft's
    sentence payloads (in the window's order), its end and the observed rows before the first generated step the start
    gave its anchor (window B's moved, `start_moved`), in the order of ``windows``."""
    data, inputs = context.splits[split], context.loop_inputs(split)
    out: dict[int, list[dict[str, Any]]] = {}
    ends: dict[int, dict[str, Any]] = {}
    starts: dict[int, np.ndarray] = {}
    for places in flying.batches(windows):
        batch = [windows[p] for p in places]
        loop, order, observed = context.start_loop(split, batch)(sorted(i for w in batch for i in w.signal_indices))
        # the speaker's temperature the readouts' (`round_settings.batch_loop`)
        flown = WindowLoop(model, loop, order, batch, inputs, observed=observed,
                           temperature=context.readout_temperature, **flying.options)
        results = flown.run([flying.numbers(places[int(flown.window_of[b])], int(flown.member_of[b]))
                             for b in range(len(flown.order))])
        executed = loop.executor.flown()
        aero = loop.executor.inputs.aero_params.cpu().numpy()
        for w, (place, window, rows) in enumerate(zip(places, batch, flown.members, strict=True)):
            out[place] = [sentence_payload(flown, b, results[b], data["sentences"][flown.order[b]].rows.first_row,
                                           executed, aero, data["signals"][flown.records[b].key], context.words)
                          for b in rows]
            ends[place] = flying.end(flown, w, window, [results[b] for b in rows])
            starts[place] = observed[window.signal_index]
    return ([out[p] for p in range(len(windows))], [ends[p] for p in range(len(windows))],
            [starts[p] for p in range(len(windows))])


# ---- the window's traffic
def traffic_payload(window: Window, end_s: float, hae_minus_msl_m: dict[str, float]) -> list[dict[str, Any]]:
    """The other aircraft of ``window`` from its row 0 to ``end_s`` (UTC epoch s), each on its record's 2 s rows in that
    span: its key, its kind (`DRAWN_KINDS`: a recorded arrival or departure; an ``other`` track is refused by name), its
    role (``recorded``; ``inserted``, window A's; ``moved``, window D's, with its shift), its runway (an arrival's landing
    runway, a departure's departure runway) and category, its runway's HAE − MSL (``hae_minus_msl_m``: every runway's,
    `runway_hae_minus_msl_m`), its landing (none for a departure) and its positions with the times from the window's
    row 0."""
    geometry = window.scene.geometry
    shifts = dict(window.moved)
    out = []
    commanded = {record.key for record in window.commanded_all}
    for flight in window.scene.between(window.step0_s, end_s):
        if flight.key in commanded:
            continue
        if flight.kind not in DRAWN_KINDS:
            raise ValueError(f"{flight.key}: the Training view draws the recorded kinds {DRAWN_KINDS} only, not a "
                             f"{flight.kind} (recorded_traffic_kinds.md S8)")
        times = flight.start_s + flight.step_s * np.arange(len(flight.e_m))
        kept = (times >= window.step0_s) & (times <= end_s)
        lat, lon = geometry.frame.latlon_from_horizontal(flight.e_m[kept], flight.n_m[kept])
        arrival = flight.kind == ARRIVAL
        runway = geometry.candidates[flight.runway_index].ident if arrival else flight.departure_runway
        role = ("inserted" if flight.key.endswith(INSERTED_SUFFIX) else "moved" if flight.key in shifts
                else "recorded")
        out.append({"key": flight.key, "kind": flight.kind, "role": role, "shiftS": shifts.get(flight.key),
                    "runway": runway, "category": flight.category, "haeMinusMslM": hae_minus_msl_m[runway],
                    "landingS": round(flight.landing_s - window.step0_s, 3) if arrival else None,
                    "tS": stage_a_files.rounded(times[kept] - window.step0_s, 3),
                    "eM": stage_a_files.rounded(flight.e_m[kept], 1), "nM": stage_a_files.rounded(flight.n_m[kept], 1),
                    "latDeg": stage_a_files.rounded(lat, 7), "lonDeg": stage_a_files.rounded(lon, 7),
                    "heightMslM": stage_a_files.rounded(flight.height_m[kept], 1)})
    return out


def start_move_payload(move: StartMove) -> dict[str, float]:
    """A commanded aircraft's start move as the set writes it (unrounded: the live executor moves the start with it
    again): window B's anchor's its window's, every other one's none."""
    return {"turnDeg": move.turn_deg, "heightM": move.height_m, "speedScale": move.speed_scale}


def start_payload(window: Window, observed: np.ndarray) -> dict[str, Any] | None:
    """Window B's observed rows before its first generated step as its start moved them (``observed``: `start_moved`'s,
    `STATE_COLUMNS` on the 2 s rows from the sentence's first row) — what the view draws in place of the head's observed
    track there; None for every other window (its start is the head's)."""
    if window.kind != MOVED_START:
        return None
    lat, lon = window.scene.geometry.frame.latlon_from_horizontal(observed[:, 0], observed[:, 1])
    return {"rows": len(observed), "eM": stage_a_files.rounded(observed[:, 0], 1),
            "nM": stage_a_files.rounded(observed[:, 1], 1), "latDeg": stage_a_files.rounded(lat, 7),
            "lonDeg": stage_a_files.rounded(lon, 7), "heightMslM": stage_a_files.rounded(observed[:, 2], 1)}


def window_payload(window: Window, rounds: Sequence[str | int], said: Sequence[Sequence[dict[str, Any]]],
                   ends: Sequence[dict[str, Any]], observed: np.ndarray, hae_minus_msl_m: dict[str, float],
                   step_s: float) -> dict[str, Any]:
    """A window as the set holds it: its kind and c (none: stage C's windows are not compressed), its
    commanded aircraft in the order they join (``said``: each round's sentences of them) — each one's ``datasetId``
    (its head is the set's flight of that id), its join offset from the window's row 0 (the first one's row 0,
    `step0_s`: the anchor's unless an aircraft is taken over; none moved in time), its first generated step on the
    window's clock, its start move (window B's anchor: its moved observed rows, `start_payload`) and each round's
    sentence —, the recorded aircraft moved in time (window D), the traffic to the last row any of them
    flew in any round, and each round's end (`round_end_payload`)."""
    members = window.commanded_all
    end_s = max(record.first_step_s + (len(s[m]["track"]["eM"]) - 1) * step_s
                for s in said for m, record in enumerate(members))
    joins = window.join_steps()
    # in the order they join (the anchor first among those joining with it): the window's row 0 is its first one's
    # (`step0_s`; the anchor's unless an aircraft is taken over, D232)
    order = sorted(range(len(members)), key=lambda m: (joins[m], m))
    aircraft = [{"datasetId": members[m].key, "joinS": round(float(joins[m]) * window.scene.interval_s, 3),
                 "shiftS": None, "firstStepS": round(members[m].first_step_s - window.step0_s, 3),
                 "startMove": start_move_payload(window.start_move if m == 0 else NO_START_MOVE),
                 "movedStart": start_payload(window, observed) if m == 0 else None,
                 "rounds": [{"round": r, **s[m]} for r, s in zip(rounds, said)]}
                for m in order]
    return {"kind": window.kind, "c": None, "commanded": aircraft,
            "moved": [[key, shift] for key, shift in window.moved],
            "traffic": traffic_payload(window, end_s, hae_minus_msl_m),
            "rounds": [{"round": r, **e} for r, e in zip(rounds, ends)]}


# ---- one airport, the set
@dataclass(frozen=True)
class WindowSet:
    """`window_set`'s answer: the heads of the commanded flights, the windows as the set holds them, the places (in
    the windows given) of the windows kept, and the commanded flights that today's executor flies otherwise than their
    stored closed-loop sentence (`training_sets.changed_flight`), whose windows are left out (D305)."""

    flights: list[dict[str, Any]]
    windows: list[dict[str, Any]]
    kept: list[int]
    changed: list[ChangedFlight]


def window_set(context: Context, split: str, windows: Sequence[Window], rounds: Sequence[str | int],
               model_of: Callable[[str | int], Prior], flying: Flying, params: Any, hae_minus_msl_m: dict[str, float]
               ) -> WindowSet:
    """``windows`` flown by each round's model (``model_of``) as ``flying`` gives: the heads of their commanded flights
    (stage A's, `split_flights`) and the windows as the set holds them (`window_payload`). A window with a commanded
    flight that today's executor flies otherwise than its stored closed-loop sentence has no head to draw: it is left
    out before any round flies (its place not among ``kept``), the flight named (D305)."""
    ids = sorted({record.key for w in windows for record in w.commanded_all})
    found = split_flights(context.instructions, split, ids, (context.interval_s,), params, context.words,
                          device=context.device)
    left = {c.dataset_id for c in found.changed}
    kept = [k for k, w in enumerate(windows) if not left & {record.key for record in w.commanded_all}]
    flying_windows = [windows[k] for k in kept]
    numbers = flying.numbers
    # each window keeps the numbers of its place in the windows given (a drawn set's place, a listed set's)
    flying = replace(flying, numbers=lambda place, member: numbers(kept[place], member))
    flown = [fly_round(model_of(r), context, split, flying_windows, flying) for r in rounds]
    said = [payloads for payloads, _, _ in flown]
    ends = [round_ends for _, round_ends, _ in flown]
    observed = flown[0][2]                      # the start's rows: the same for every round (the move is the window's)
    used = {record.key for w in flying_windows for record in w.commanded_all}
    heads = [head for head in found.payloads if head["datasetId"] in used]
    for head in heads:
        head["haeMinusMslM"] = hae_minus_msl_m[head["runway"]]
    step_s = context.words.spec.step_s
    return WindowSet(heads, [window_payload(w, rounds, [s[k] for s in said], [e[k] for e in ends], observed[k],
                                            hae_minus_msl_m, step_s) for k, w in enumerate(flying_windows)],
                     kept, found.changed)


def campaign_training(record: Mapping[str, Any], stages: Mapping[str, "StageExport"]) -> dict[str, Any]:
    """How a campaign (a ``campaign.json`` ``record`` of one of the ``stages``) trained, for the Training view's
    comparison of the models (frontend AV64): its stage, its settings as its stage reads them (every field from the
    record, `record_fields`), and the loss's weights that are not all settings: the clip ε of the
    ratio (`post.loss.CLIP`, every campaign's) and the KL term's weight (`StageExport.kl_weight`). A campaign of
    another format is refused by name. The view draws the levels `DRAWN_LEVELS` of recorded traffic: a campaign of the
    level ``all`` is refused by name (design `recorded_traffic_kinds.md` S8). The settings hold the level
    (``recorded_traffic``)."""
    if record["schema"] not in stages:
        raise ValueError(f"a {record['schema']} campaign, not one of {sorted(stages)}")
    stage = stages[record["schema"]]
    settings = stage.settings_of(record)
    refuse_undrawn(settings.recorded_traffic)
    return {"stage": stage.stage, "settings": asdict(settings),
            "loss": {"clip": CLIP, "kl_weight": stage.kl_weight(settings)}}


def refuse_undrawn(traffic: RecordedTraffic) -> None:
    """Refuse by name a level of recorded traffic the Training view does not draw (`DRAWN_LEVELS`)."""
    if traffic.level not in DRAWN_LEVELS:
        raise SystemExit(f"the Training view draws recorded traffic at the levels {DRAWN_LEVELS} only; recorded_traffic "
                         f"{traffic.level!r} is not built for it (recorded_traffic_kinds.md S8)")


def base_block(prior: Path) -> dict[str, Any]:
    """The base model under a campaign (its ``prior``, as this checkout reads it), for the Training view's comparison
    of the models (frontend AV64): where it is, its checkpoint's sha256 (what a prior set names it by,
    `prior_training_sets.model_block`) and its settings (`prior.checkpoint.trained_settings`)."""
    return {"prior": repo_relative(prior), "checkpointSha256": file_sha256(prior / "checkpoint.pt"),
            "settings": trained_settings(run_config(prior))}


def model_training(record: Mapping[str, Any], prior: Path, stages: Mapping[str, "StageExport"]) -> dict[str, Any]:
    """The parts of a set's model that say how its models trained (frontend AV64): the campaign's settings and loss
    (`campaign_training`; its stage is the set's), its start's campaign's (None: it starts from the base; else that
    campaign's directory and `campaign_training`) and the base model's (`base_block`)."""
    own = campaign_training(record, stages)
    start = own["settings"]["start"]
    start_campaign = None if start is None else this_checkout(start["campaign"])
    return {"settings": own["settings"], "loss": own["loss"],
            "startCampaign": None if start_campaign is None else {
                "campaign": repo_relative(start_campaign),
                **campaign_training(json.loads((start_campaign / "campaign.json").read_text(encoding="utf-8")), stages)},
            "base": base_block(prior)}


#: Stage C's campaign and checkpoint formats, as a set names them (stage D's export gives its own).
CAMPAIGN_FORMATS = {"postCheckpoint": POST_CHECKPOINT_SCHEMA, "campaign": CAMPAIGN_SCHEMA}


def sample_of(set_id: str, context: Context, airport: str, hae_minus_msl_m: dict[str, float], source: dict[str, Any],
              model: dict[str, Any], cohort: dict[str, Any], cycle_s: float, flights: list[dict[str, Any]],
              windows: list[dict[str, Any]], campaign_formats: Mapping[str, str] = CAMPAIGN_FORMATS) -> dict[str, Any]:
    """A set's sample: its head (formats — the stage's campaign and checkpoint, ``campaign_formats`` —, source, the
    model, cohort, vocabulary, the airport frame, the candidates with their HAE − MSL), its flights (stage A's heads)
    and its windows. The procedure's limits are the airport's file of every set (`campaign.training_procedure`)."""
    geometry = context.geometries[airport]
    return {"schema": files.SAMPLE_SCHEMA, "setId": set_id, "airport": airport, "readingRule": READING_RULE,
            "formats": {**FORMATS, "checkpoint": CHECKPOINT_SCHEMA, **campaign_formats},
            "source": source, "model": model, "cohort": cohort,
            **airport_head(geometry, hae_minus_msl_m, context.words, cycle_s),
            "flights": flights, "windows": windows}


#: The Training files of each stage (one format; the stage decides the index file).
STAGE_FILES = {"C": files.FILES, "D": files.MULTI_FILES}


def index_entry(stage: str, set_id: str, name: str, sample: dict[str, Any]) -> dict[str, Any]:
    """A set of ``stage`` as its airport's index lists it, under the ``name`` its exporter gave it (a listed set's title
    says so)."""
    model, cohort = sample["model"], sample["cohort"]
    windows = "listed windows" if cohort["form"] == "listed" else "windows"
    return {"id": set_id, "name": name, "kind": files.SET_KIND, "readingRule": READING_RULE,
            "title": f"{windows} · rounds {', '.join(str(r) for r in model['rounds'])} · Δ "
                     f"{model['rowIntervalS']:g} s · {cohort['split']}",
            "file": f"{set_id}/{files.SAMPLE_FILE}", "windows": len(sample["windows"]),
            "flights": len(sample["flights"]), "formats": sample["formats"], "model": model, "cohort": cohort,
            "source": sample["source"]}


@dataclass(frozen=True)
class StageExport:
    """What a stage gives the shared export of window sets (`export_sets`): its stage (C or D: its index,
    `STAGE_FILES`), its campaign's schema and formats, its settings from a campaign record, an airport's drawn windows
    and the counts of their draw (context, settings, split, airport, ``--per-airport``, ``--kinds``, ``--seed``), a
    round's model (context, settings, campaign directory, round), its flying with given numbers (context, settings,
    `Numbers`), the numbers of a set (settings, ``--seed``: by a window's place in the set or the list), how a listed
    window is found (context, settings → (airport, identity) → the campaign's select window of that identity, or
    None), a window's identity and the selection's fields as a window list names them
    (`post.window_lists`), the cohort's sentence on the draw."""

    stage: str
    campaign_schema: str
    campaign_formats: Mapping[str, str]
    settings_of: Callable[[Mapping[str, Any]], Any]
    windows: Callable[..., tuple[list[Window], dict[str, Any]]]
    model_of: Callable[[Context, Any, Path, str | int], Prior]
    flying: Callable[[Context, Any, Numbers], Flying]
    drawn_numbers: Callable[[Any, int], Numbers]
    find: Callable[[Context, Any], Callable[[str, Mapping[str, Any]], Window | None]]
    #: the KL term's weight its rounds trained with, from its settings (stage C's and stage D's setting ``kl_weight``)
    kl_weight: Callable[[Any], float]
    identity: Callable[[Window], dict[str, Any]]
    selection_fields: Callable[[Any], dict[str, Any]]
    drawn_from: str


#: A drawn set's windows an airport and a set's seed when the arguments do not say (``--per-airport``, ``--seed``; stage
#: C's ``--kinds`` real): ``--per-airport`` and ``--kinds`` are refused with ``--windows``, so they have no argparse
#: default.
DRAWN_PER_AIRPORT, DRAWN_SEED = 10, 1337

#: The kinds a drawn set can hold (``--kinds``): not the compressed windows (a Training set of them was not asked
#: for).
SET_KINDS = tuple(kind for kind in KINDS if kind != COMPRESSED)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments of the export, the same for both stages (``--kinds`` taken for stage C only: the sets of stage D
    are of real windows, `export_sets`; ``--windows`` a window list)."""
    parser.add_argument("--campaign", type=Path, required=True, help="the campaign's directory")
    parser.add_argument("--rounds", nargs="+", required=True, help=f"{START!r} and/or round numbers")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--set-id", required=True)
    stage_a_files.add_set_name_argument(parser)
    parser.add_argument("--root", type=Path, default=PUBLISHED_AIRPORTS_ROOT)
    parser.add_argument("--airports", nargs="+", default=None,
                        help="a drawn set: default every airport of the artefact (a listed set: the list's)")
    parser.add_argument("--windows", type=Path, default=None,
                        help="a window list (`window_list`'s list.json, ts-window-list-v1), in place of the draw (D176)")
    parser.add_argument("--per-airport", type=int, default=None, help=f"a drawn set: default {DRAWN_PER_AIRPORT}")
    parser.add_argument("--kinds", nargs="+", choices=SET_KINDS, default=None,
                        help=f"a drawn set of stage C: default {REAL}")
    parser.add_argument("--seed", type=int, default=None, help=f"the set's numbers (and a drawn set's draw): default {DRAWN_SEED}")
    parser.add_argument("--device", default="cpu")
    add_contract_argument(parser, reader=True)   # the contract the set's models speak under: the campaign's, or one named
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")


def listed_windows(parser: argparse.ArgumentParser, stage: StageExport, listed: WindowList, split: str,
                   find: Callable[[str, Mapping[str, Any]], Window | None]
                   ) -> tuple[list[tuple[int, Window]], list[ListedWindow]]:
    """The windows of a window list, each found by its airport and identity (``find``), with its place in the list, in
    the list's order; and the listed windows not found. Refused by name for a list of another stage or split; the
    selection that the list was read from is not compared."""
    if listed.stage != stage.stage:
        parser.error(f"the window list is of stage {listed.stage}, the campaign of stage {stage.stage}")
    if listed.split != split:
        parser.error(f"the window list names {listed.split} windows, the set is of {split} windows")
    found, missing = [], []
    for k, item in enumerate(listed.windows):
        window = find(item.airport, item.identity)
        if window is None:
            missing.append(item)
        else:
            found.append((k, window))
    return found, missing


def export_sets(parser: argparse.ArgumentParser, args: argparse.Namespace, stages: Mapping[str, StageExport]) -> int:
    """A campaign's window sets (module docstring), its stage the one of ``stages`` that its format names (refused by
    name for another format), every airport built before any is written, into the stage's index: of drawn windows, or
    of a window list's (``--windows``), each flown with the numbers of the set's seed and its place in the set (drawn)
    or in the list (listed)."""
    campaign = repo_path(args.campaign)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] not in stages:
        parser.error(f"{campaign} is a {record['schema']} campaign, not one of {sorted(stages)}")
    stage = stages[record["schema"]]
    if stage.stage != "C" and args.kinds is not None:
        parser.error(f"--kinds: the sets of stage {stage.stage} are of real windows")
    stage_files = STAGE_FILES[stage.stage]
    # a listed set's windows and airports are the list's: the draw's arguments and --airports go without it
    drawn_args = {"--airports": args.airports, "--per-airport": args.per_airport,
                  **({"--kinds": args.kinds} if stage.stage == "C" else {})}
    if args.windows is not None and any(value is not None for value in drawn_args.values()):
        parser.error(f"--windows names the set's windows: refused with "
                     f"{', '.join(name for name, value in drawn_args.items() if value is not None)}")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; a Training set is exported from a commit")
    if record["inputs"]["smoke"] and not args.smoke:
        parser.error(f"{campaign} is a smoke campaign: only a --smoke set is made from it")
    rounds = [r if r == START else int(r) for r in args.rounds]
    # the campaign's paths as this checkout reads them (a campaign run in the main checkout, exported from a worktree)
    inputs = inputs_here(record["inputs"])
    paths = CampaignPaths.of(inputs)
    params, opened, words = open_closed_loop(paths.instructions, paths.executor)
    settings = stage.settings_of(record)
    # the models may speak under another mask contract than they trained under (the user, 2026-11-14): its name recorded
    # as the set's model.procedureMasks, the campaign's in model.settings
    settings = replace(settings, mask_contract=contract_given(args, settings.masks).name)
    context = open_context(paths, torch.device(args.device), masks=settings.masks, variation=settings.executor_variation,
                           recorded_traffic=settings.recorded_traffic, recorded_losses=settings.recorded_losses,
                           formal=False, data=False)
    seed = DRAWN_SEED if args.seed is None else args.seed
    listed_by_airport: dict[str, list[tuple[int, Window]]] = {}
    missing_by_airport: dict[str, list[dict[str, Any]]] = {}
    if args.windows is not None:
        list_path = repo_path(args.windows)
        listed = read_window_list(list_path)
        found, missing = listed_windows(parser, stage, listed, args.split, stage.find(context, settings))
        for place, window in found:
            listed_by_airport.setdefault(window.scene.geometry.code, []).append((place, window))
        for item in missing:
            missing_by_airport.setdefault(item.airport, []).append(dict(item.identity))
        print(f"the list's windows: {len(found)} found among the campaign's select windows, {len(missing)} not "
              f"found{''.join(f'; {a}: {ids}' for a, ids in sorted(missing_by_airport.items()))}", flush=True)
        if not found:
            parser.error("no window of the list is among the campaign's select windows")
        airports = sorted(listed_by_airport)
        listed_numbers = stage.drawn_numbers(settings, seed)
        listed_cohort = {"form": "listed", "split": args.split, "list": repo_relative(list_path),
                         "sha256": file_sha256(list_path), "chose": listed.chose,
                         "listCount": len(listed.windows), "seed": seed}
    else:
        airports = args.airports or sorted(context.geometries)
        per_airport = DRAWN_PER_AIRPORT if args.per_airport is None else args.per_airport
        kinds = (args.kinds or [REAL]) if stage.stage == "C" else [REAL]
    signals_record = json.loads((paths.instructions / "signals.json").read_text(encoding="utf-8"))
    existing = {airport: stage_files.read_index(args.root / airport / "training", airport, args.set_id)
                for airport in airports}
    model = {"campaign": repo_relative(campaign), "rounds": rounds, "rowIntervalS": context.interval_s,
             "mostGoArounds": MOST_GO_AROUNDS, "procedureMasks": settings.mask_contract,
             **model_training(record, paths.prior, stages)}
    source = {"campaign": repo_relative(campaign), "campaignGit": record["git"], "campaignSmoke": inputs["smoke"],
              "instructions": repo_relative(paths.instructions), "executor": repo_relative(paths.executor),
              "specSha256": words.spec.sha256, "executorSpecSha256": opened["sha256"],
              "git": git, "smoke": args.smoke, "device": args.device}
    started = time.perf_counter()
    built = {}
    for airport in airports:
        hae = runway_hae_minus_msl_m(signals_record["runway_ends_from"], context.geometries[airport])
        if args.windows is not None:
            places = [place for place, _ in listed_by_airport[airport]]
            chosen = [window for _, window in listed_by_airport[airport]]
            numbers: Numbers = lambda k, member, places=places: listed_numbers(places[k], member)
            cohort = {**listed_cohort, "windows": len(chosen), "notFound": missing_by_airport.get(airport, [])}
        else:
            chosen, drawn = stage.windows(context, settings, args.split, airport, per_airport, kinds, seed)
            numbers = stage.drawn_numbers(settings, seed)
            cohort = {"form": "drawn", "split": args.split, "perAirport": per_airport, "kinds": kinds, "seed": seed,
                      "windows": len(chosen), **drawn, "drawnFrom": stage.drawn_from}
        built_set = window_set(context, args.split, chosen, rounds,
                               lambda r: stage.model_of(context, settings, campaign, r),
                               stage.flying(context, settings, numbers), params, hae)
        # the windows held, and the commanded flights whose windows were left out as today's executor flies their
        # stored closed-loop sentence otherwise (D305)
        cohort |= {"windows": len(built_set.kept),
                   "changedByExecutor": [c.to_json() for c in built_set.changed]}
        flights, windows = built_set.flights, built_set.windows
        sample = sample_of(args.set_id, context, airport, hae, source, model, cohort, params.cycle_s, flights, windows,
                           stage.campaign_formats)
        entry = index_entry(stage.stage, args.set_id, args.name, sample)
        built[airport] = (entry, stage_a_files.serialise(sample), procedure_text(context.finals[airport]))
        print(f"{airport}: {len(windows)} windows, {len(flights)} flights, {len(built[airport][1]) / 1e6:.1f} MB, "
              f"{time.perf_counter() - started:.0f}s", flush=True)
    for airport, (entry, _, procedure) in built.items():          # every airport writable before any is written
        stage_files.require_writable(args.root / airport / "training", airport, entry, existing[airport])
        require_procedure(args.root / airport / "training", procedure)
    for airport, (entry, text, procedure) in built.items():
        print(f"→ {write_procedure(args.root / airport / 'training', procedure)}")
        print(f"→ {stage_files.write_set(args.root / airport / 'training', airport, entry, text, existing[airport])}")
    return 0


def stage_c_find(context: Context) -> Callable[[str, Mapping[str, Any]], Window | None]:
    """Stage C's listed window by its airport and identity: among the airport's real select
    windows that do not open inside a loss (`round_readout.readout_pool`, what every selection readout draws from), or
    None."""
    by_identity = {(code, window.commanded.key, window.row0_s, window.kind): window
                   for code, pool in readout_pool(context, "select").items() for window in pool}
    return lambda airport, identity: by_identity.get((airport, identity["flight"], identity["row0_s"],
                                                      identity["kind"]))


#: Stage C's export (module docstring).
STAGE_C = StageExport(
    stage="C", campaign_schema=CAMPAIGN_SCHEMA, campaign_formats=CAMPAIGN_FORMATS, settings_of=settings_of,
    windows=lambda context, settings, split, airport, per_airport, kinds, seed: chosen_windows(
        context, split, airport, per_airport, kinds, seed),
    model_of=lambda context, settings, campaign, r: round_model(context, settings, campaign, None if r == START else int(r)),
    flying=lambda context, settings, numbers: stage_c_flying(settings.batch_windows, numbers),
    drawn_numbers=lambda settings, seed: lambda place, member: member_numbers(seed, place, member),
    find=lambda context, settings: stage_c_find(context),
    kl_weight=lambda settings: settings.kl_weight,
    identity=lambda window: {"flight": window.commanded.key, "row0_s": window.row0_s, "kind": window.kind},
    selection_fields=lambda settings: {"select_seed": settings.select_seed, "per_airport": settings.select_per_airport},
    drawn_from="a seeded draw of the airport's real windows that do not open inside a loss (D113)")

