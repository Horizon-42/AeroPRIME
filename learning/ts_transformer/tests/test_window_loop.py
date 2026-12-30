"""Stage C, C4: the window loop (post-training §2 items 1–3, §8 C4; D29–D31, D91, D93, D105, D110) — on the synthetic
artefact of one flight that free generation's tests use (A26's test artefact)."""

from __future__ import annotations

import copy
import math
from dataclasses import astuple, replace

import numpy as np
import pytest
import torch

from final_approach.fas_geometry import fas_course_geometry
from executor.inputs import FlightInputs
from landing_judge import OUTCOMES
from ts_transformer.autopilot.start import start_moved
from traffic_windows.motion import NO_MOVE, Move
from ts_transformer.campaign import window_loop
from ts_transformer.campaign.free_generation import speak_and_fly
from ts_transformer.campaign.speaking_loop import SpeakingLoop, flight_numbers
from ts_transformer.campaign.window_loop import LOST_SEPARATION, LoopInputs, WindowLoop
from traffic_windows.answering import BY_RULES, COMMANDED
from labeller.artefact import load_candidates, load_spec, signals_flights
from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED
from ts_transformer.post.conformance import reference_steps, write_edge_reference
from ts_transformer.post.reward import GO_AROUND_FACTOR, LANDED, reward
from traffic_windows.kind_names import INSERTED, INSERTED_SUFFIX
from traffic_windows.scene import MovedScene, airport_scenes
from ts_transformer.post.traffic_attention import TrafficConfig, add_traffic_attention, traffic_modules
from ts_transformer.prior.inputs import own_flight_key
from ts_transformer.prior.model import Prior, PriorConfig
from vocabulary.masks.contracts import APPROACH_V9, DEFAULT_CONTRACT
from vocabulary.masks.procedure import Final, ProcedureRules
from ts_transformer.tests.support import (MISSED_M, holding_altitude, V9_FORCED_GO_AROUND_NO_SEPARATION,
                                          V9_FULL_NO_GO_AROUND_NO_SEPARATION, V9_NO_SEPARATION)
from ts_transformer.prior.speaker import MOST_GO_AROUNDS, NUMBERS_PER_ROW
from ts_transformer.tests import test_start
from ts_transformer.tests.post_support import two_tier_windows

CPU = torch.device("cpu")

DELTA = 4.0


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """`window_setup` for a test."""
    return window_setup(tmp_path, monkeypatch)


def window_setup(tmp_path, monkeypatch):
    """A26's one-flight artefact: its window (no other aircraft), the finals, a prior and an edge reference written for
    the test. The prior is untrained and holds its altitude band (`holding_altitude`)."""
    directory, words, batch, stored, _ = test_start._artefact(tmp_path, monkeypatch, DELTA)
    # A26's stand-in gives the start state of the artefact's flight whatever flight it is given; a window B moves it,
    # so the start of a closed loop here reads the flight given (its moved rows)
    from ts_transformer.autopilot import start as start_module
    from ts_transformer.tests.support import executor_inputs

    monkeypatch.setattr(start_module, "flight_inputs", lambda series, flights, anchors, airports, rule, device, airframe="fleet":
                        FlightInputs(*(t.to(device) for t in astuple(
                            executor_inputs(flights[0], airports[0], anchors[0], rule=rule)))))
    flights = {0: signals_flights(directory, "train")[0]}
    geometries = load_candidates(directory)
    geometry = geometries[flights[0]["airport"]]
    key = own_flight_key(flights[0])
    finals = {geometry.code: tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                                   for k, c in enumerate(geometry.candidates))}
    spec = load_spec(directory)
    scenes, signals = airport_scenes(directory, "train", spec, DELTA, geometries)
    windows = two_tier_windows(directory, "train", spec, DELTA, scenes, signals)
    reference = tmp_path / "edges.npz"
    write_edge_reference(reference, reference_steps(windows, np.random.default_rng(1337), finals, spec.step_s),
                         geometries, spec.step_s, windows[0].scene.judge.name)
    torch.manual_seed(0)
    base = holding_altitude(Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4,
                                                         feedforward=64))).eval()

    def moved_loop(move, device=CPU):
        return start_moved(directory, "train", DELTA, {0: stored}, tmp_path / "executor", {0: move},
                           most_go_arounds=MOST_GO_AROUNDS, device=device)

    return dict(directory=directory, words=words, stored=stored, flights=flights, geometries=geometries,
                geometry=geometry, finals=finals, windows=windows, reference=reference, base=base,
                moved_loop=moved_loop, key=key, batch=batch)


def _with_module(base, weights=True):
    model = copy.deepcopy(base)
    add_traffic_attention(model, TrafficConfig(hidden=16, heads=4))
    if weights:
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for module in traffic_modules(model):
                for p in module.parameters():
                    p.copy_(torch.randn(p.shape, generator=generator) * 0.3)
    return model.eval()


def _window_loop(s, model, windows, faults=None, masks=DEFAULT_CONTRACT, recorded_losses=BY_RULES, **options):
    """The window loop of ``windows`` under the mask groups ``masks`` (by default every group on) and the setting
    ``recorded_losses``."""
    loop, order, observed = s["moved_loop"](Move.of(windows[0].start_move))
    return WindowLoop(model, loop, order, windows, LoopInputs(sentences={0: s["stored"]}, flights=s["flights"],
                      geometries=s["geometries"], finals=s["finals"], words=s["words"], interval_s=DELTA,
                      variant="full", edges_reference=s["reference"], faults={s["geometry"].code: faults or {}},
                      device=CPU, masks=masks, recorded_losses=recorded_losses), observed=observed, **options)


def test_a_window_loop_speaks_under_its_inputs_mask_contract(setup):
    """`LoopInputs.masks` (the campaign's setting, `Context.loop_inputs`) reaches the window loop's speaker and its
    separation mask: the procedure rules are those of its contract (`ProcedureRules.of`), and a contract without the
    separation mask leaves no separation context."""
    s = setup
    model = _with_module(s["base"])
    full = V9_FULL_NO_GO_AROUND_NO_SEPARATION
    on = _window_loop(s, model, s["windows"], masks=full)
    assert on.speaking.speaker.procedure.rules == ProcedureRules.of(full, DELTA)
    assert on.speaking.speaker.procedure.rules.heading_horizon_s is not None
    default = _window_loop(s, model, s["windows"])
    assert default.speaking.speaker.procedure.rules == ProcedureRules.of(DEFAULT_CONTRACT, DELTA)
    assert default.separation and default.separation_contexts
    off = _window_loop(s, model, s["windows"], masks=V9_NO_SEPARATION)
    assert not off.separation and not off.separation_contexts


def test_the_separation_mask_acts_only_with_other_aircraft(setup):
    """the separation group: a window without other aircraft flies the same words and states with the group on or off
    (nothing is ever lost), its rows by tier counted 0, and none counted with the group off; with the flight itself
    inserted 120 s ahead the window flies to its end, its rows acted on are counted by tier, and the first predicted step
    is never masked."""
    from vocabulary.masks.separation import FALLBACK, TIERS

    s = setup
    model = _with_module(s["base"])
    (a,) = _window_loop(s, model, s["windows"], masks=APPROACH_V9).run([flight_numbers(7, 0, 0)])
    (b,) = _window_loop(s, model, s["windows"], masks=V9_NO_SEPARATION).run([flight_numbers(7, 0, 0)])
    assert np.array_equal(a.words, b.words) and np.array_equal(a.states, b.states)
    assert a.speed_mask_rows == 0 and a.separation_tier_rows == (0,) * len(TIERS) and b.separation_tier_rows == ()
    (window,) = s["windows"]
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    ahead = replace(window, kind=INSERTED, moved=((key, -120.0),),
                    scene=MovedScene(window.scene, added=(own.shifted(-120.0, DELTA, key=key),)))
    (result,) = _window_loop(s, model, [ahead]).run([flight_numbers(7, 0, 0)])
    assert len(result.separation_tier_rows) == len(TIERS) and min(result.separation_tier_rows) >= 0
    acted = sum(result.separation_tier_rows[: TIERS.index(FALLBACK)])
    assert result.speed_mask_rows == acted > 0 and acted + result.separation_tier_rows[-1] <= len(result.words) - 1


def test_a_window_without_other_aircraft_is_free_generation_bit_for_bit(setup):
    """D29, §2 item 1: the same flight, the same random numbers, the same bound — the same words and states, bit for bit,
    whatever the traffic module's weights."""
    s = setup
    assert len(s["windows"]) == 1 and not len(s["windows"][0].others_at(10))
    loop, order, observed = s["moved_loop"](NO_MOVE)
    (free,) = speak_and_fly(s["base"], loop, order, {0: s["stored"]}, observed, s["flights"], s["geometries"],
                            s["finals"], s["words"], interval_s=DELTA,
                            variant="full", numbers=[flight_numbers(7, 0, 0)], device=CPU)
    windows = _window_loop(s, _with_module(s["base"]), s["windows"])
    (window,) = windows.run([flight_numbers(7, 0, 0)])
    assert np.array_equal(window.words, free.words) and np.array_equal(window.states, free.states)
    assert window.outcome == free.outcome and window.go_arounds == free.go_arounds and window.loss is None
    assert window.speed_mask_rows == 0
    # the speaker's probabilities too, bit for bit: free generation's loop as `speak_and_fly` runs it
    loop, order, observed = s["moved_loop"](NO_MOVE)
    speaking = SpeakingLoop(s["base"], loop, order, {0: s["stored"]}, observed, s["flights"], s["geometries"],
                            s["finals"], s["words"], interval_s=DELTA, variant="full", device=CPU)
    numbers = flight_numbers(7, 0, 0)
    while speaking.observing:
        speaking.observe()
    while speaking.alive.any():
        speaking.step(np.stack([numbers.random(NUMBERS_PER_ROW)]))
    assert np.array_equal(np.stack(speaking.speaker.drawn_probability),
                          np.stack(windows.speaking.speaker.drawn_probability))


def test_a_pinned_runway_is_the_only_candidate_its_flight_says(setup, monkeypatch):
    """The Solve view's pinned runway (2026-11-02): a pinned flight's runway column permits only its candidate,
    "go-around" and "unchanged" (the column read here with three candidates); an unpinned loop's masks are as before
    (the speed column alone, all permitted), and a pinned loop on the artefact's one candidate says what the unpinned one says. A pin for
    a flight not in the loop, or for no candidate of its airport, is refused."""
    s = setup
    model = _with_module(s["base"])

    def loop_of(pinned):
        loop, order, observed = s["moved_loop"](NO_MOVE)
        return WindowLoop(model, loop, order, s["windows"], LoopInputs(
            sentences={0: s["stored"]}, flights=s["flights"], geometries=s["geometries"], finals=s["finals"],
            words=s["words"], interval_s=DELTA, variant="full", edges_reference=s["reference"],
            faults={s["geometry"].code: {}}, device=CPU), observed=observed, pinned_runways=pinned)

    free, pinned = (loop_of(p).run([flight_numbers(7, 0, 0)])[0] for p in (None, {0: 0}))
    assert np.array_equal(free.words, pinned.words) and np.array_equal(free.states, pinned.states)
    plain = loop_of(None)
    speed = np.ones((1, plain.speed_words), dtype=bool)
    assert plain._masks().keys() == {SPEED}
    masks = loop_of({0: 0})._masks()
    assert masks.keys() == {SPEED, RUNWAY} and masks[RUNWAY][0].tolist() == [True, True, True]
    # an airport of three candidates: only candidate 0 besides "unchanged" and "go-around"
    masks = window_loop.caller_masks(speed, np.array([False]), np.array([0]), s["words"], 3)
    assert masks.keys() == {SPEED, RUNWAY} and masks[RUNWAY][0].tolist() == [True, True, True, False, False]
    # a silent row: only "unchanged" in every column, and every column given; the other row as before
    speed2 = np.ones((2, plain.speed_words), dtype=bool)
    speed2[1, 1] = False
    masks = window_loop.caller_masks(speed2, np.array([True, False]), np.array([-1, 0]), s["words"], 3)
    assert masks.keys() == set(range(len(COLUMNS)))
    for c, mask in masks.items():
        assert mask[0].tolist() == (window_loop.column_words(c, s["words"], 3) == UNCHANGED).tolist()
    assert masks[SPEED][1].tolist() == speed2[1].tolist()
    assert masks[RUNWAY][1].tolist() == [True, True, True, False, False]
    for wrong, why in (({1: 0}, "not in the loop"), ({0: len(s["geometry"].candidates)}, "not a candidate")):
        with pytest.raises(ValueError, match=why):
            loop_of(wrong)


def test_a_loss_of_separation_that_the_commanded_aircraft_answers_for_ends_its_window(setup):
    """D93, D30: the flight itself, inserted 8 s ahead (window A), is lost separation with at the first row flown; the
    window ends there with reward 0, and the other aircraft is named."""
    s = setup
    (window,) = s["windows"]
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    ahead = replace(window, kind=INSERTED, moved=((key, -8.0),),
                    scene=MovedScene(window.scene, added=(own.shifted(-8.0, DELTA, key=key),)))
    loop = _window_loop(s, _with_module(s["base"]), [ahead])
    (result,) = loop.run([flight_numbers(7, 0, 0)])
    start_row = s["stored"].rows.start
    assert result.outcome == LOST_SEPARATION and result.reward == 0.0 and result.other == key
    assert result.loss_step == start_row + 1 and 0 in result.loss.responsible
    assert len(result.words) == 1                                   # the one row said before the loss
    assert result.states.shape[0] == (start_row + 1) * loop.every + 1


def test_a_loss_only_the_recorded_follower_answers_for_ends_the_window_under_the_setting_commanded(setup,
                                                                                                  monkeypatch):
    """The setting ``recorded_losses`` (the user, 2026-11-22): the flight itself, inserted 8 s behind (window A), loses
    separation with the commanded aircraft at the first row flown; the judge is made to name the recorded follower
    alone responsible (as on a final). Under ``by_rules`` (stage C's rule) the commanded aircraft answers for nothing
    and flies on; under ``commanded`` it answers, and its window ends there."""
    from dataclasses import replace as replace_fields

    from ts_transformer.campaign import window_loop
    judged = window_loop.step_judged
    monkeypatch.setattr(window_loop, "step_judged", lambda *a: (lambda pairs, found: (pairs, [
        replace_fields(loss, responsible=(max(loss.i, loss.j),)) for loss in found]))(*judged(*a)))
    s = setup
    (window,) = s["windows"]
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    behind = replace(window, kind=INSERTED, moved=((key, 8.0),),
                     scene=MovedScene(window.scene, added=(own.shifted(8.0, DELTA, key=key),)))
    model = _with_module(s["base"])
    (rules,) = _window_loop(s, model, [behind]).run([flight_numbers(7, 0, 0)])
    (charged,) = _window_loop(s, model, [behind], recorded_losses=COMMANDED).run([flight_numbers(7, 0, 0)])
    start_row = s["stored"].rows.start
    assert charged.outcome == LOST_SEPARATION and charged.reward == 0.0 and charged.other == key
    assert charged.loss_step == start_row + 1 and charged.loss.responsible == (1,)      # the recorded follower alone
    assert rules.outcome != LOST_SEPARATION and rules.loss is None and len(rules.words) > len(charged.words)


def test_d301_a_loss_charges_the_whole_band_from_its_step_to_the_end_of_the_aircrafts_record(setup):
    """D301: with a margin k the aircraft lost separation with at its first row flown (window A, 8 s ahead) is charged
    1 + k for that step and for the time from the step to the end of its record; a larger k charges more; with k = 0
    (the default) the loop counts nothing, and the words and the outcome are the same; a negative k is refused."""
    s = setup
    (window,) = s["windows"]
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    ahead = replace(window, kind=INSERTED, moved=((key, -8.0),),
                    scene=MovedScene(window.scene, added=(own.shifted(-8.0, DELTA, key=key),)))
    model = _with_module(s["base"])
    (plain,) = _window_loop(s, model, [ahead]).run([flight_numbers(7, 0, 0)])
    assert plain.shortfall is None and plain.shortfall_rows is None
    for k in (0.2, 0.5):
        loop = _window_loop(s, model, [ahead], shortfall_margin=k)
        (result,) = loop.run([flight_numbers(7, 0, 0)])
        left = loop.records[0].end_s - ahead.step_s(result.loss_step)
        assert result.outcome == LOST_SEPARATION and left > 0.0
        assert result.shortfall == pytest.approx((1.0 + k) * (DELTA + left))
        assert np.array_equal(result.words, plain.words) and result.loss_step == plain.loss_step
        # D325: the whole charge on the row whose words were flown into the step of the loss, the rows to its event
        assert len(result.shortfall_rows) == result.loss_step
        assert np.flatnonzero(result.shortfall_rows).tolist() == [result.loss_step - 1]
        assert result.shortfall_rows.sum() == pytest.approx(result.shortfall)
    with pytest.raises(ValueError, match="shortfall_margin -0.1: not negative"):
        _window_loop(s, model, [ahead], shortfall_margin=-0.1)


def test_a_rows_record_time_runs_from_its_first_drawn_row_to_its_record_s_end():
    """`WindowLoop.record_s` (the margin shortfall per record time, the user 2026-11-28): from the row's first drawn
    row — the loop's first predicted step after its join and, for a taken-over aircraft, its given rows — to the end of
    its record, on the window's ticks; a record that ends at or before that row is refused by name."""
    from types import SimpleNamespace

    window = SimpleNamespace(step_s=lambda tick: 100.0 + 4.0 * tick)
    loop = SimpleNamespace(speaking=SimpleNamespace(start=3, given=np.array([0, 5])), joins=np.array([0, 2]),
                           records=[SimpleNamespace(end_s=200.0), SimpleNamespace(end_s=200.0)])
    assert WindowLoop.record_s(loop, 0, window) == 200.0 - (100.0 + 4.0 * 3)
    assert WindowLoop.record_s(loop, 1, window) == 200.0 - (100.0 + 4.0 * (3 + 5 + 2))
    loop.records[1] = SimpleNamespace(end_s=140.0)
    with pytest.raises(ValueError, match="its record ends 0 s after its first predicted step"):
        WindowLoop.record_s(loop, 1, window)


def test_d301_a_step_charges_the_largest_shortfall_of_the_pairs_the_aircraft_answers_for(setup, monkeypatch):
    """D301 on a window whose judged pairs are given (aircraft 0 the commanded one; no pair lost): at each judged step
    the aircraft is charged, for one instruction step, the largest (1 + k) − margin of the pairs inside the band that
    it is in and answers for by the loop's rule; a pair it does not answer for, a pair of two other aircraft and a pair
    outside the band charge nothing; the copies of a loop flown together carry each its own sum."""
    from traffic_scene.separation import IN_TRAIL, PAIR_DISTANCE, Judged

    def pair(i, j, margin):
        return Judged(i, j, IN_TRAIL, "same", 1_000.0, 1_000.0 * margin, 0.0, (i,), True, PAIR_DISTANCE, False,
                      False, margin)

    pairs = [pair(0, 1, 1.05), pair(0, 2, 1.15), pair(1, 2, 1.01), pair(0, 3, 1.3)]
    monkeypatch.setattr(window_loop, "step_judged", lambda scene, over, separation, judge: (pairs, []))
    s = setup
    (window,) = s["windows"]
    model = _with_module(s["base"])
    for answered, share in (({1, 2}, 0.15), ({2}, 0.05), (set(), 0.0), ({3}, 0.0)):
        asked = []

        def answering(window, step, loss, judged, commanded, answered=answered, asked=asked):
            asked.append((step, loss.i, loss.j))
            return (0,) if loss.j in answered else ()

        loop = _window_loop(s, model, [window], shortfall_margin=0.2, answering=answering)
        (result,) = loop.run([flight_numbers(7, 0, 0)])
        steps = sorted({step for step, _, _ in asked})
        assert len(steps) >= 2 and {(i, j) for _, i, j in asked} == {(0, 1), (0, 2)}    # in the band and its own only
        assert result.shortfall == pytest.approx(len(steps) * DELTA * share)
        # D325: each step's charge on the row before the one flown to, summing to the shortfall
        assert result.shortfall_rows.sum() == pytest.approx(result.shortfall)
        if share:
            assert np.flatnonzero(result.shortfall_rows).tolist() == [step - 1 for step in steps]
    loop = _window_loop(s, model, [window], shortfall_margin=0.2, answering=lambda *args: (0,))
    while loop.speaking.observing:
        loop.observe()
    for _ in range(3):
        loop.step(np.stack([flight_numbers(7, 0, 0).random(NUMBERS_PER_ROW)]))
    twice = loop.copy([0, 0])
    assert np.array_equal(twice.shortfall, np.repeat(loop.shortfall, 2)) and loop.shortfall[0] > 0.0
    held = dict(loop.shortfall_rows[0])
    twice.step(np.stack([flight_numbers(7, 0, d).random(NUMBERS_PER_ROW) for d in (1, 2)]))
    assert np.allclose(twice.shortfall, loop.shortfall[0] + DELTA * 0.15)
    assert dict(loop.shortfall_rows[0]) == held                     # each copy charges its own rows (D325)
    assert all(sum(rows.values()) == pytest.approx(total) for rows, total in zip(twice.shortfall_rows, twice.shortfall))
    assert twice.shortfall_margin == 0.2 and loop.shortfall[0] == pytest.approx(3 * DELTA * 0.15)


def test_rows_that_ended_leave_the_loop_and_every_row_flies_as_it_would_have(setup, monkeypatch):
    """`WindowLoop.finish`: once `LEAVE_SHARE` of the rows held are no longer flown they leave the speaker and the
    executor (`_leave_ended`); each row's end, words, states and samples are those of a loop where none leaves. Two
    rows lose separation at their first row flown (an aircraft 8 s ahead, as in
    `test_d301_a_loss_charges_the_whole_band_from_its_step_to_the_end_of_the_aircrafts_record`), four fly to their end."""
    s = setup
    (window,) = s["windows"]
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    ahead = replace(window, kind=INSERTED, moved=((key, -8.0),),
                    scene=MovedScene(window.scene, added=(own.shifted(-8.0, DELTA, key=key),)))
    model = _with_module(s["base"])

    def flown(share):
        monkeypatch.setattr(window_loop, "LEAVE_SHARE", share)
        parts = []
        for w, copies in ((ahead, 2), (window, 4)):
            alone = _window_loop(s, model, [w])
            while alone.speaking.observing:
                alone.observe()
            parts.append((alone, [0] * copies))
        loop = WindowLoop.together(parts, CPU, None)
        ends = loop.finish([flight_numbers(11, 0, d) for d in range(6)])
        return loop, ends

    kept, kept_ends = flown(2.0)                                         # none ever leaves
    left, left_ends = flown(0.25)
    assert [e.outcome == LOST_SEPARATION for e in kept_ends] == [True, True, False, False, False, False]
    assert not kept.speaking.left and sorted(left.speaking.left) == [0, 1]         # the lost rows left the loop
    for k, (a, b) in enumerate(zip(kept_ends, left_ends, strict=True)):
        assert a.outcome == b.outcome and a.loss_step == b.loss_step and kept.end_step(k) == left.end_step(k)
        assert np.array_equal(a.words, b.words) and np.array_equal(a.states, b.states)
    for (sa, _, ta), (sb, _, tb) in zip(kept.samples("train"), left.samples("train"), strict=True):
        assert np.array_equal(sa.time_s, sb.time_s) and all(np.array_equal(x, y) for x, y in zip(ta, tb, strict=True))


def test_the_reward_table():
    """§2 item 2, D30."""
    assert reward(LANDED, 0, False) == 1.0
    assert reward(LANDED, 2, False) == pytest.approx(GO_AROUND_FACTOR ** 2)
    assert reward(LANDED, 0, True) == 0.0                                # a loss of separation
    for other in OUTCOMES[1:]:
        assert reward(other, 0, False) == 0.0
    assert LANDED == OUTCOMES[0]                                         # the mirror of the judge's literal


def test_the_window_loop_reads_no_time_limit():
    """Vocabulary D90: the loop's end is the executor's; nothing here names the time limit."""
    source = open(window_loop.__file__, encoding="utf-8").read()
    assert "time_limit" not in source and "timed_out" not in source



def test_a_window_reports_the_faulty_points_its_recorded_aircraft_read(setup):
    """D114: the steps at which a recorded aircraft reads a faulty point, and whether the loss's other aircraft reads
    one at the event or in the 2 Δ before it — an inserted aircraft keeps its source's faults under its own key."""
    s = setup
    (window,) = s["windows"]
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    copy_ahead = own.shifted(-8.0, DELTA, key=key)
    ahead = replace(window, kind=INSERTED, moved=((key, -8.0),), scene=MovedScene(window.scene, added=(copy_ahead,)))
    clean = _window_loop(s, _with_module(s["base"]), [ahead]).run([flight_numbers(7, 0, 0)])[0]
    assert clean.outcome == LOST_SEPARATION and clean.faulty_steps == 0 and not clean.loss_reads_fault
    event = window.step_s(clean.loss_step)
    row = int(round((event - copy_ahead.start_s) / copy_ahead.step_s))
    marked = _window_loop(s, _with_module(s["base"]), [ahead], faults={own.key: frozenset({row})})
    (result,) = marked.run([flight_numbers(7, 0, 0)])
    assert result.loss_step == clean.loss_step and result.loss_reads_fault and result.faulty_steps == 1
    far_row = row - 9                       # 18 s before the event: read inside the window, not in the 2 Δ before it
    assert far_row - 1 >= int(round((window.row0_s - copy_ahead.start_s) / copy_ahead.step_s))
    early = _window_loop(s, _with_module(s["base"]), [ahead], faults={own.key: frozenset({far_row})})
    (far,) = early.run([flight_numbers(7, 0, 0)])
    assert far.faulty_steps == 1 and not far.loss_reads_fault                 # read once, but not near the event
    # C26: the public reading gives what the results counted — the step read, by the inserted aircraft's key, at the
    # event for the marked row and 9 rows (more than 2 Δ) before it for the far one; nothing else, and read-only
    for loop, end, at in ((marked, result, clean.loss_step), (early, far, None)):
        readings = loop.fault_readings(0)
        steps = [step for step, keys in readings.items() if keys]
        assert len(steps) == end.faulty_steps == 1 and readings[steps[0]] == frozenset({key})
        assert (steps[0] == at) if at is not None else steps[0] < clean.loss_step - 2
        with pytest.raises(TypeError):
            readings[0] = frozenset()                                    # type: ignore[index]
    assert not any(_window_loop(s, _with_module(s["base"]), [ahead]).fault_readings(0).values())     # none read yet



def test_a_zero_move_starts_from_the_stored_rows_bit_for_bit(setup):
    """C9: the start without a move gives back the sentence's stored observed rows, bit for bit; a window flown
    through it says and flies what free generation does (the first test above runs that path)."""
    s = setup
    _, _, observed = s["moved_loop"](NO_MOVE)
    rows = s["stored"].rows
    assert np.array_equal(observed[0], rows.states[: len(observed[0])])
    assert Move.of(s["windows"][0].start_move) == NO_MOVE


def test_window_b_speaks_from_its_moved_observed_rows_and_reads_no_runway_before_its_first_step(setup):
    """C9: the prior reads the moved observed rows that the start gives back; D23 holds (no runway in force for the
    commanded aircraft at any observed row)."""
    from traffic_windows.kinds import moved_start_window

    s = setup
    (window,) = s["windows"]
    moved = moved_start_window(window, np.random.default_rng(1), turn_deg=15.0, height_m=300.0, speed_scale=0.1)
    _, _, observed = s["moved_loop"](Move.of(moved.start_move))
    loop = _window_loop(s, _with_module(s["base"]), [moved])
    assert np.array_equal(loop.speaking.observed[0], observed[0])
    assert not np.array_equal(observed[0], s["stored"].rows.states[: len(observed[0])])
    while loop.speaking.observing:
        assert loop._own(0).runway_index == -1                            # D23: nothing said, no runway in force
        loop.observe()
    plain = _window_loop(s, _with_module(s["base"]), [window])
    while plain.speaking.observing:
        plain.observe()
    for each in (loop, plain):                                              # one row said: a sentence to read
        each.step(np.full((1, NUMBERS_PER_ROW), 0.5))
    (moved_rows,), (plain_rows,) = loop.speaking.sentences("train"), plain.speaking.sentences("train")
    start = s["stored"].rows.start
    assert not np.array_equal(moved_rows.own[:start], plain_rows.own[:start])   # its inputs are the moved rows'



def test_window_bs_moved_record_is_the_starts_moved_rows(setup):
    """C9, D113: the record the draw judges window B on (`moved_commanded`) holds, before its first predicted step, the
    observed rows the start gives back, and its first predicted step's row; its category is the window's."""
    from traffic_windows.kinds import moved_commanded
    from labeller.artefact import load_signals
    from traffic_windows.kinds import moved_start_window

    s = setup
    (window,) = s["windows"]
    moved = moved_start_window(window, np.random.default_rng(2), turn_deg=15.0, height_m=300.0, speed_scale=0.1)
    _, _, observed = s["moved_loop"](Move.of(moved.start_move))
    (signals,) = load_signals(s["directory"], "train")
    record = moved_commanded(moved, signals, s["words"].spec.step_s)
    first_row = s["stored"].rows.first_row
    rows = slice(first_row, first_row + len(observed[0]))
    assert np.array_equal(np.column_stack((record.e_m[rows], record.n_m[rows], record.height_m[rows])), observed[0][:, :3])
    assert record.category == window.commanded.category and record.row_at(moved.first_step_s) == len(record.e_m) - 1


def test_a_row_the_executor_refuses_leaves_the_windows_records_as_they_were(setup, monkeypatch):
    """Vocabulary D80, prior §7 items 3 and 7: a row the executor refuses leaves the shared step as it was, and the window's
    own records — its tokens for the loss and its separation-mask count — as they were too: they are kept only with the
    row (the separation mask made to count every row as acted on, so a count of a refused row would show)."""
    from ts_transformer.autopilot.start import RowRefused

    s = setup
    loop = _window_loop(s, _with_module(s["base"]), s["windows"])
    columns = window_loop.WindowLoop._separation_columns

    def every_row_acted(self, ticks):
        masks, acted, tiers, go_arounds = columns(self, ticks)
        return masks, np.ones_like(acted), tiers, go_arounds

    monkeypatch.setattr(window_loop.WindowLoop, "_separation_columns", every_row_acted)
    while loop.speaking.observing:
        loop.observe()
    row = np.stack([flight_numbers(7, 0, 0).random(NUMBERS_PER_ROW)])
    tokens, counted, t = [len(x) for x in loop._tokens], loop.speed_mask_rows.copy(), loop.speaking.t

    def refuse(words, positions):
        raise RowRefused("refused for the test", "test")

    monkeypatch.setattr(loop.speaking.loop, "step", refuse)
    with pytest.raises(RowRefused):
        loop.step(row)
    assert [len(x) for x in loop._tokens] == tokens and np.array_equal(loop.speed_mask_rows, counted)
    assert loop.speaking.t == t
    monkeypatch.undo()
    monkeypatch.setattr(window_loop.WindowLoop, "_separation_columns", every_row_acted)
    loop.step(row)                                                     # the same row, kept: recorded once
    assert [len(x) for x in loop._tokens] == [n + 1 for n in tokens] and loop.speed_mask_rows.tolist() == [1]


def test_the_go_around_rule_forces_a_due_go_around(setup, monkeypatch):
    """under the separation group, a window where no go-around is due counts none; with every row's
    go-around due (`runway_masks` replaced by one that finds it due everywhere), each row after the
    first predicted step is forced (its runway word "go-around") or, where "go-around" is not permitted, not masked
    in any column (no tier, no fallback counted); the forced rows are exactly the rows that say "go-around"."""
    s = setup
    model = _with_module(s["base"])
    (window,) = s["windows"]
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    ahead = replace(window, kind=INSERTED, moved=((key, -120.0),),
                    scene=MovedScene(window.scene, added=(own.shifted(-120.0, DELTA, key=key),)))
    (a,) = _window_loop(s, model, [ahead]).run([flight_numbers(7, 0, 0)])
    assert a.final_go_around_rows == (0, 0)
    from vocabulary.masks import separation as sm

    def every_row_due(checks, rows, permitted, later, height_m):
        # the speaker hands over the later masks under the runway word "unchanged", a row each
        assert sorted(later) == [HEADING, ALTITUDE, SPEED] and all(len(m) == len(permitted) for m in later.values())
        assert len(height_m) == len(permitted)
        out, states = np.ones_like(permitted, dtype=bool), np.full(len(permitted), sm.GO_AROUND_NOT_DUE)
        for k in rows:
            if permitted[k, 1]:                             # "go-around", the runway column's second word
                out[k] = False
                out[k, 1] = True
                states[k] = sm.GO_AROUND_FORCED
            else:
                states[k] = sm.GO_AROUND_NOT_PERMITTED
        return out, states

    monkeypatch.setattr(window_loop, "runway_masks", every_row_due)
    (c,) = _window_loop(s, model, [ahead]).run([flight_numbers(7, 0, 0)])
    forced, not_permitted = c.final_go_around_rows
    said = int((np.asarray(c.words)[:, RUNWAY] == RUNWAY_GO_AROUND).sum())
    assert forced > 0 and not_permitted > 0 and said == forced
    assert forced + not_permitted == len(c.words) - 1
    assert sum(c.separation_tier_rows) == forced


def test_the_masks_predict_each_commanded_aircraft_by_its_own_executor_values(setup):
    """The user, 2026-11-19: the masks read each flight's own drawn values (`executor.variation`). Each commanded row
    takes the motion of its executor parameters (set here on the loop's executor, after its batch was built: only what
    the masks read is checked); a recorded aircraft is predicted by the executor spec's. Each row's view reading its
    own: `test_post_window_multi.py`."""
    from dataclasses import replace

    from executor.variation import drawn

    s = setup
    loop, order, observed = s["moved_loop"](Move.of(s["windows"][0].start_move))
    params = replace(loop.params, turn_rate_max_deg_s=3.0, longitudinal_accel_max_mps2=0.61, bank_max_deg=30.0)
    loop.executor.flight_params = [drawn(params, np.full(6, 0.75 + 0.05 * b)) for b in range(len(order))]
    window = WindowLoop(_with_module(s["base"]), loop, order, s["windows"], LoopInputs(
        sentences={0: s["stored"]}, flights=s["flights"], geometries=s["geometries"], finals=s["finals"],
        words=s["words"], interval_s=DELTA, variant="full", edges_reference=s["reference"],
        faults={s["geometry"].code: {}}, device=CPU), observed=observed)
    spec = s["words"].spec
    assert window.motions == [p.motion(spec) for p in loop.executor.flight_params]
    assert window.motions[0].accel_mps2 == pytest.approx(0.61 * 0.75)
    assert window.recorded_motion == loop.params.motion(spec)


def test_the_window_loop_gives_its_drawn_flights_to_the_speaker_and_counts_their_forced_rows(setup):
    """The forced go-around (`vocabulary.masks.forced`, the user 2026-11-21): under a contract with it, a loop not given
    drawn flights flies as under the contract without it and counts no row; a loop's drawn flight is the speaker's drawn
    aircraft (the rule itself: `test_prior_speaker`), and its result counts the rows its speaker forced and those not
    permitted, each forced row saying "go-around" with the masks' probability 1. Drawn flights under a contract without
    the rule are refused."""
    from vocabulary.masks.contracts import MaskContract

    s = setup
    model = _with_module(s["base"])

    def loop_of(masks: MaskContract, forced=()):
        loop, order, observed = s["moved_loop"](NO_MOVE)
        return WindowLoop(model, loop, order, s["windows"], LoopInputs(
            sentences={0: s["stored"]}, flights=s["flights"], geometries=s["geometries"], finals=s["finals"],
            words=s["words"], interval_s=DELTA, variant="full", edges_reference=s["reference"],
            faults={s["geometry"].code: {}}, device=CPU, masks=masks), observed=observed, forced_go_around=forced)

    plain = loop_of(V9_NO_SEPARATION).run([flight_numbers(7, 0, 0)])[0]
    undrawn = loop_of(V9_FORCED_GO_AROUND_NO_SEPARATION).run([flight_numbers(7, 0, 0)])[0]
    assert np.array_equal(plain.words, undrawn.words) and np.array_equal(plain.states, undrawn.states)
    assert plain.forced_go_around_rows == () and undrawn.forced_go_around_rows == (0, 0)
    loop = loop_of(V9_FORCED_GO_AROUND_NO_SEPARATION, forced={0, 99})      # 99: no flight of this loop
    assert loop.speaking.speaker.procedure.forced.tolist() == [True]
    (forced,) = loop.run([flight_numbers(7, 0, 0)])
    rows = loop.speaking._forced[0]
    assert forced.forced_go_around_rows == (sum(f for f, _ in rows), sum(r for _, r in rows))
    assert all(forced.words[r, RUNWAY] == RUNWAY_GO_AROUND and loop.speaking._probability[0][r] == 1.0
               for r, (f, _) in enumerate(rows) if f)
    with pytest.raises(ValueError, match="no forced go-around"):
        loop_of(V9_NO_SEPARATION, forced={0})


def test_under_the_mixed_forced_go_around_a_loop_s_forced_flights_take_the_word_s_weight(setup):
    """Rule 105 (the user 2026-11-25): a loop given forced flights takes the forced word's weight and gives it its
    speaker (`Speaker.forced_weight`), whose forced rows still say "go-around"; a weight without forced flights, or
    under rule 103, or none with forced flights under rule 105 is refused; a loop with no forced flight is as rule 103's
    with none."""
    from vocabulary.masks.contracts import MaskContract, Rule

    # rule 103's stage C contract with rule 105 in its place (the fixture's airport has no terrain tables)
    MIXED = MaskContract("mixed", tuple(sorted({*V9_FORCED_GO_AROUND_NO_SEPARATION.rules,
                                                Rule.FORCED_GO_AROUND_MIXED} - {Rule.FORCED_GO_AROUND})))
    s = setup
    model = _with_module(s["base"])

    def loop_of(masks: MaskContract, forced=(), weight=None):
        loop, order, observed = s["moved_loop"](NO_MOVE)
        return WindowLoop(model, loop, order, s["windows"], LoopInputs(
            sentences={0: s["stored"]}, flights=s["flights"], geometries=s["geometries"], finals=s["finals"],
            words=s["words"], interval_s=DELTA, variant="full", edges_reference=s["reference"],
            faults={s["geometry"].code: {}}, device=CPU, masks=masks), observed=observed, forced_go_around=forced,
            forced_weight=weight)

    loop = loop_of(MIXED, forced={0}, weight=0.5)
    assert loop.speaking.speaker.forced_weight == 0.5 and loop.speaking.speaker.procedure.forced.tolist() == [True]
    (flown,) = loop.run([flight_numbers(7, 0, 0)])
    assert all(flown.words[r, RUNWAY] == RUNWAY_GO_AROUND for r, (f, _) in enumerate(loop.speaking._forced[0]) if f)
    assert loop_of(MIXED).speaking.speaker.forced_weight is None
    for wrong in (dict(masks=MIXED, forced={0}), dict(masks=MIXED, weight=0.5),
                  dict(masks=V9_FORCED_GO_AROUND_NO_SEPARATION, forced={0}, weight=0.5)):
        with pytest.raises(ValueError, match="weight"):
            loop_of(**wrong)
