"""Stage D's parts of the Training export of traffic windows (`window_training_export`, one export for stages C and D):
for each airport, a set of windows in which every arrival of the window's span is commanded, which the frontend's
Training view reads in stage D, listed in the airport's stage D index (``training/index_multi_v3.json``).

WHICH WINDOWS. The campaign's selection readout windows of ``--split`` (`multi_readout.selection_windows`: of each
airport, its real aligned windows of each span, the aircraft airborne at t0 taken over, D232), and of each airport
``--per-airport`` of them drawn once with ``--seed``; or a window list's (``--windows``: each window found by its anchor
flight, row 0 and span among the readout's select windows, `stage_d_find`). Every round flies the same windows with the
same numbers — `multi_readout.readout_numbers` of ``--seed``, the window's place in the set (a listed set: in the list)
and the aircraft's in the window — so the rounds stand side by side.

WHICH ROUNDS. ``--rounds``: ``start`` (the campaign's start, `multi_round.stage_d().start`: the base or a round of stage
C with the Joint Control Attention at zero output, or a round of stage D) and the numbers of rounds whose checkpoint the
campaign holds (`multi_round.round_model`).

HOW THEY ARE FLOWN. As the selection readout flies them (`multi_readout.read_batch`): stage D's window loop
(`multi_draw.loop_options`: its rule of who answers a loss, D145, and the joint input), its batches by span
(`multi_draw.span_batches`). A window's losses of a round: the ones its commanded aircraft answer for (the loop's,
`window_training_export.round_end_payload`, costing W), and every other loss that holds a commanded aircraft at the
states they flew, as the readout's census judges them (`multi.census.judged_steps` on `multi.census.loop_positions`) —
answered by none (D145), costing nothing, drawn dashed: an answered loss at the step it was answered, a pair's
unanswered run of steps once, at its first step (`round_end`).

Design: multi_control.md (D145, D146, D166, D232); frontend.md §5.7, §8 (F4); post_training.md (D176 (3)).
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ts_transformer.campaign.multi_draw import loop_options, span_batches
from ts_transformer.campaign.multi_readout import readout_numbers, readout_window_of, selection_windows
from ts_transformer.campaign.multi_round import round_model, stage_d
from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA, MULTI_CHECKPOINT_SCHEMA, multi_settings_of
from ts_transformer.campaign.round_settings import Context
from ts_transformer.campaign.window_loop import WindowLoop
from ts_transformer.campaign.window_result import WindowResult
from ts_transformer.campaign.window_training_export import (
    START, Flying, Numbers, StageExport, round_end_payload,
)
from ts_transformer.multi.census import judged_steps, loop_positions
from traffic_windows.multi import left_out
from ts_transformer.post.fault_census import STEPS_BEFORE_EVENT
from traffic_windows.scene import Window
from ts_transformer.post.window_lists import identity_of


def chosen_windows(context: Context, settings: Any, split: str, airport: str, per_airport: int, seed: int
                   ) -> tuple[list[Window], dict[str, Any]]:
    """The airport's windows (module docstring): ``per_airport`` of the campaign's readout windows of ``split`` at
    ``airport``, drawn once with ``seed`` (in their order), and the counts of the draw."""
    pool = [w for w in selection_windows(context, settings, split) if w.scene.geometry.code == airport]
    picked = sorted(np.random.default_rng([seed, 1 << 29]).permutation(len(pool))[:per_airport])
    return [pool[int(p)] for p in picked], {"pool": len(pool), "real": len(picked), "leftOut": {}}


def stage_d_find(context: Context, settings: Any) -> Callable[[str, Mapping[str, Any]], Window | None]:
    """Stage D's listed window by its airport and identity (post-training D176 (3)): the anchor of that flight and row 0
    among the select anchors, its real window of the span as the readout builds it (`multi_readout.readout_window_of`)
    — of a span the campaign reads and not left out —, or None."""
    anchors, window_of = readout_window_of(context, settings, "select")
    by_identity = {(code, anchor.commanded.key, anchor.row0_s): anchor
                   for code, items in anchors.by_airport.items() for anchor in items}

    def find(airport: str, identity: Mapping[str, Any]) -> Window | None:
        anchor = by_identity.get((airport, identity["flight"], identity["row0_s"]))
        if anchor is None or identity["span_s"] not in settings.spans_s:
            return None
        window = window_of(anchor, identity["span_s"])
        if left_out(window, context.separations[airport], context.finals[airport], context.words.spec.step_s):
            return None
        return window
    return find


def round_end(context: Context, flown: WindowLoop, w: int, window: Window, ends: Sequence[WindowResult]
              ) -> dict[str, Any]:
    """Window ``w``'s end in a round (module docstring): one entry for each loss a commanded aircraft answered (the
    loop's, at the step it answered it), and one for each run of a pair's loss over successive steps that no commanded
    aircraft answered at any of its steps — the census's losses holding a commanded aircraft at the states they flew,
    as the readout judges them (`multi_readout.window_losses_of`) —, at the run's first step, answered by none and
    costing nothing; a run holding an answered step is that answer's, never written again (a loss that starts while its
    responsible aircraft is still observed, D145, or goes on after its aircraft went silent); each with whether its
    aircraft read a faulty point near it (D114: the loop's `WindowLoop.fault_readings`)."""
    keys = [flown.records[b].key for b in flown.members[w]]
    out = round_end_payload(ends, keys, window)
    answered = {(loss["step"], frozenset(loss["aircraft"])) for loss in out["losses"]}
    reading = flown.fault_readings(w)
    code = window.scene.geometry.code
    runs: list[list[tuple[int, Any]]] = []
    last: dict[frozenset[str], list[tuple[int, Any]]] = {}
    positions = loop_positions(window, ends, flown.speaking.start, context.words)
    for judged in judged_steps(window, positions, context.separations[code], context.finals[code],
                               context.words.spec.step_s):
        for item in judged.losses:
            key = frozenset(item.keys)
            run = last.get(key)
            if run is None or run[-1][0] != judged.step - 1:
                run = []
                runs.append(run)
                last[key] = run
            run.append((judged.step, item))
    unanswered = []
    for run in runs:
        if any((step, frozenset(item.keys)) in answered for step, item in run):
            continue
        step, item = run[0]
        loss = item.loss
        unanswered.append({
            "step": step, "timeS": round(window.step_s(step) - window.step0_s, 3), "aircraft": list(item.keys),
            "answering": [], "kind": loss.kind, "relation": loss.relation, "requiredM": round(loss.required_m, 1),
            "distanceM": round(loss.distance_m, 1), "verticalM": round(loss.vertical_m, 1),
            "wakeKnown": bool(loss.wake_known),
            "readsFault": any(key in reading.get(s, frozenset()) for key in item.keys
                              for s in range(step - STEPS_BEFORE_EVENT, step + 1)),
            "costsW": False})
    return {**out, "losses": sorted(out["losses"] + unanswered, key=lambda loss: loss["step"])}


def stage_d_flying(context: Context, settings: Any, numbers: Numbers) -> Flying:
    """Stage D's flying (module docstring), with the set's ``numbers``."""
    return Flying(batches=lambda windows: span_batches(windows, settings), numbers=numbers, options=loop_options(context),
                  end=lambda flown, w, window, ends: round_end(context, flown, w, window, ends))


#: Stage D's export (module docstring).
STAGE_D = StageExport(
    stage="D", campaign_schema=MULTI_CAMPAIGN_SCHEMA,
    campaign_formats={"multiCheckpoint": MULTI_CHECKPOINT_SCHEMA, "campaign": MULTI_CAMPAIGN_SCHEMA},
    settings_of=multi_settings_of,
    windows=lambda context, settings, split, airport, per_airport, kinds, seed: chosen_windows(
        context, settings, split, airport, per_airport, seed),
    model_of=lambda context, settings, campaign, r: (stage_d().start(context, settings)[0].eval() if r == START
                                                     else round_model(context, settings, campaign, int(r))),
    flying=stage_d_flying,
    drawn_numbers=lambda settings, seed: lambda place, member: readout_numbers(seed, place, member),
    find=stage_d_find,
    kl_weight=lambda settings: settings.kl_weight,
    identity=partial(identity_of, "D"),                     # what a stage D window list writes
    # the seed that orders the readout's windows (`multi_readout.selection_windows`)
    selection_fields=lambda settings: {"select_seed": settings.readout_seed,
                                       "per_airport": settings.select_per_airport, "spans_s": list(settings.spans_s)},
    drawn_from="a seeded draw of the airport's selection readout windows (real, aligned, of every span: D166, D232)")
