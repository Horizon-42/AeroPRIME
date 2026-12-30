"""Stage C's window loop generalised for windows of several commanded aircraft (post-training §9 item 8;
multi-aircraft control D144–D148, D150, D152): on A26's synthetic flight (the fixture of `test_window_loop`), a
window whose anchor is the flight and whose other commanded aircraft are copies of it under their own keys, each
joining the loop a few ticks behind it (one stored sentence, one start state: the executor reads no absolute time)."""

from __future__ import annotations

from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ts_transformer.tests.support import FLOWN_TOLERANCE_M
from executor.inputs import FlightInputs
from ts_transformer.autopilot.start import Loop
from traffic_scene.judge_rules import IFR_ARRIVALS
from traffic_scene.separation import DEPARTURE_ROLL_S
from traffic_windows.motion import NO_MOVE
from ts_transformer.campaign import window_loop
from ts_transformer.campaign.speaking_loop import flight_numbers
from ts_transformer.campaign.window_loop import LOST_SEPARATION, LoopInputs, WindowLoop
from vocabulary.masks.contracts import DEFAULT_CONTRACT, Group, MaskContract, Rule, rules_of
from vocabulary.words import COLUMNS, UNCHANGED
from ts_transformer.post.edges import TOKEN_FEATURES
from ts_transformer.post.reward import LANDED
from traffic_windows.scene import Joined, Window
from ts_transformer.prior.cache import CACHE_STEP_ROWS, COPIED, MERGED
from ts_transformer.prior.speaker import ABSENT, MOST_GO_AROUNDS, NUMBERS_PER_ROW, SAID
from ts_transformer.tests import test_start
from ts_transformer.tests.test_window_loop import CPU, DELTA, _with_module, setup  # noqa: F401

#: The join steps of the window's commanded aircraft: the anchor, a copy 30 s behind it, one 60 s behind.
JOINS = (0, 8, 15)
#: A contract without the general group (no speed floor).
NO_GENERAL = MaskContract("no-general", rules_of(Group.FINAL, Group.GO_AROUND, Group.SEPARATION))


#: Heights of both ways for `WindowLoop._row_check` that bound no altitude target its row could say (m above E, the
#: speaker's aircraft as index; `speaker.ColumnMasks`): the tests below read which partners count, not the altitude
#: words.
ANY_HEIGHT = (np.zeros(64), np.full(64, 20_000.0), np.zeros(64), np.full(64, 20_000.0))


def _utc_text(time_s):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(time_s, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _inputs(s, parts):
    """What flying the synthetic window reads (`window_loop.LoopInputs`)."""
    return LoopInputs(sentences=parts["sentences"], flights=parts["flights"], geometries=s["geometries"],
                      finals=s["finals"], words=s["words"], interval_s=DELTA, variant="full",
                      edges_reference=s["reference"], faults={s["geometry"].code: {}}, device=CPU)


def _multi(s, joins=JOINS, shifts=None):
    """A window of ``len(joins)`` commanded aircraft (the anchor and copies joining ``joins`` steps after it; with
    ``shifts``, copy k recorded ``joins[k] − shifts[k]`` steps after the anchor and moved ``shifts[k]`` steps earlier, a
    compressed window's), its flights, sentences and observed rows, and ``loop_of(model, **options)``: its window
    loop."""
    shifts = [0] * len(joins) if shifts is None else list(shifts)
    (window,) = s["windows"]
    anchor = window.commanded
    flights, sentences, observed = {}, {}, {}
    _, _, observed0 = s["moved_loop"](NO_MOVE)
    joined = []
    for k, step in enumerate(joins):
        recorded_step = step - shifts[k]                            # its record's row 0 before the move
        record = anchor if k == 0 else anchor.shifted(step * DELTA, DELTA, key=f"{anchor.key}+c{k}")
        flights[k] = {**s["flights"][0], "dataset_id": record.key,
                      "entry_time_utc": _utc_text(_utc_s(s["flights"][0]["entry_time_utc"]) + recorded_step * DELTA)}
        sentences[k], observed[k] = s["stored"], observed0[0]
        if k:
            joined.append(Joined(record, k, shift_s=shifts[k] * DELTA))
    multi = replace(window, joined=tuple(joined))
    code = s["geometry"].code
    one, _, _ = s["moved_loop"](NO_MOVE)
    inputs, limit = one.executor.inputs, float(one.executor.time_limit_s[0])

    def start(chosen):
        """The start of a closed loop of the flights ``chosen`` (`sampled_round`'s ``start_loop``): copies of the flight,
        each at its join step."""
        count = len(chosen)
        many = FlightInputs(**{f.name: getattr(inputs, f.name).expand(count, *getattr(inputs, f.name).shape[1:]).clone()
                               for f in fields(FlightInputs)})
        loop = Loop(many, [s["geometry"]] * count, ["A320"] * count, [limit] * count,
                    test_start._params(), s["words"], interval_s=DELTA, most_go_arounds=MOST_GO_AROUNDS, device=CPU,
                    join_ticks=np.array([joins[i] for i in chosen]))
        return loop, list(chosen), {i: observed[i] for i in chosen}

    def loop_of(model, masks=DEFAULT_CONTRACT, **options):
        loop, order, seen = start(list(range(len(joins))))
        return WindowLoop(model, loop, order, [multi], LoopInputs(sentences=sentences, flights=flights,
                          geometries=s["geometries"], finals=s["finals"], words=s["words"], interval_s=DELTA,
                          variant="full", edges_reference=s["reference"], faults={code: {}}, device=CPU,
                          masks=masks), observed=seen, **options)

    loop_of.parts = dict(start=start, sentences=sentences, flights=flights)
    return multi, loop_of


def _utc_s(text):
    from traffic_windows.recorded import utc_s

    return utc_s(text)


def _numbers(count):
    return [flight_numbers(7, 0, k) for k in range(count)]


def test_a_follower_that_answers_for_its_loss_is_silent_and_flies_on_until_the_window_ends(setup):
    """D144, D145: the copies join on the anchor's path behind it; at the tick a copy joins it is in its observed rows
    and answers for nothing, while the anchor, said, answers the loss (neither established: both responsible) and
    becomes silent — reward 0, `LOST_SEPARATION`, "unchanged" in every column from its next row, flown on its words in
    force, never answering again; the next copy answers at its own said rows; the window ends when every commanded
    aircraft is done or silent (here all silent, the last when it is first said), the silent ones halted then."""
    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    results = loop.run(_numbers(len(JOINS)))
    assert len(results) == len(JOINS) and loop.silent.all()
    start = loop.speaking.start
    anchor = results[0]
    assert anchor.outcome == LOST_SEPARATION and anchor.reward == 0.0 and anchor.loss_step == JOINS[1]
    assert anchor.other == loop.records[1].key                     # the copy that joined, in its observed rows
    for b, result in enumerate(results):
        assert result.outcome == LOST_SEPARATION and result.loss is not None and result.index == b
        own = result.loss_step - JOINS[b]                            # its own row of the loss
        assert own >= start + 1                                      # answered only once it was said
        said = loop.speaking.said(b)
        assert (said[own - start:] == UNCHANGED).all()               # silent from the row after it answered
        assert loop.end_step(b) == own
    assert results[2].loss_step - JOINS[2] == start + 1             # the last copy, at its first row said
    assert not loop.speaking.alive.any() and loop.speaking.ended.all()


def test_each_aircraft_reads_the_others_of_its_window_once_they_have_joined(setup):
    """D150: a commanded aircraft's tokens hold its window's other commanded aircraft from the tick they join (an
    absent one is never a token), each with the edge features only (the token part of D152 is archived)."""
    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]).eval())
    numbers = _numbers(len(JOINS))
    while loop.speaking.alive.any() and loop.speaking.t < JOINS[2] + 6:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    assert not len(s["windows"][0].others_at(10))                  # the synthetic window has no recorded aircraft
    tokens = loop._tokens
    for b, join in enumerate(JOINS):
        assert len(tokens[b]) == loop.speaking.t - join                # its own rows only
        for r, row in enumerate(tokens[b]):
            joined = sum(1 for c, j in enumerate(JOINS) if c != b and j <= join + r)
            assert row.shape[1] == len(TOKEN_FEATURES) and len(row) <= joined, (b, r)
        assert len(tokens[b][0]) == sum(1 for c, j in enumerate(JOINS) if c != b and j <= join)


def test_the_rows_the_executor_ends_landed_go_to_the_judge(setup, monkeypatch):
    """Multi-aircraft control D147, stage D's requests item 7: a commanded aircraft that the executor ends `landed` goes
    to the judge at its threshold (`_judged`), a silent one too, in any window (stage C's too: the user 2026-11-23, the
    threshold rules on it); one that ends otherwise does not."""
    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    crossing = {"at_row": 37.5, "runway_index": 0, "cross_m": 0.0, "height_m": 15.0}
    monkeypatch.setattr(loop.speaking.loop, "outcome", lambda b: SimpleNamespace(outcome=LANDED, crossing=crossing))
    assert loop._landed(np.array([True, False, False])) == [0]
    loop.silent[1] = True
    assert loop._landed(np.array([False, True, False])) == [1]
    monkeypatch.setattr(loop.speaking.loop, "outcome", lambda b: SimpleNamespace(outcome="timeout", crossing=None))
    assert loop._landed(np.array([False, False, True])) == []


def test_a_copy_of_a_window_of_several_aircraft_says_and_flies_what_it_does(setup, monkeypatch):
    """D94 with several commanded aircraft: a copy of the window taken while its last aircraft has not joined, flown on
    with the same numbers, says and flies what the original does, aircraft by aircraft; it reads the recorded aircraft
    the original computed at each step, never computing them again (code review §8.1)."""
    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    numbers = _numbers(len(JOINS))
    for _ in range(JOINS[2] - 2):
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    assert loop.speaking.roles()[2] == ABSENT
    states = [n.bit_generator.state for n in numbers]
    copy = loop.copy([0, 0])
    assert copy.members == [[0, 1, 2], [3, 4, 5]] and copy.window_of.tolist() == [0, 0, 0, 1, 1, 1]
    original = loop.finish(numbers)
    twins = [np.random.default_rng() for _ in range(6)]
    for k, twin in enumerate(twins):
        twin.bit_generator.state = states[k % 3]
    computed = []
    others_at = Window.others_at
    monkeypatch.setattr(Window, "others_at", lambda window, step: computed.append(step) or others_at(window, step))
    copied = copy.finish(twins)
    assert computed == [] and copy._recorded is loop._recorded and loop._recorded
    for k in range(6):
        a, b = copied[k], original[k % 3]
        assert np.array_equal(a.words, b.words) and a.outcome == b.outcome and a.loss_step == b.loss_step
        assert np.allclose(a.states, b.states, rtol=0.0, atol=FLOWN_TOLERANCE_M)


@pytest.mark.parametrize("attention", [COPIED, MERGED])
def test_a_windows_copies_hold_their_front_once_and_say_and_fly_what_each_taken_alone_does(setup, attention):
    """Multi-aircraft control D190 (2): K copies of the window taken together hold the speaker's rows written so far
    once (a front for each of its aircraft; of their own rows only the room), and flown on, each on numbers of its own
    (they part at once), say and fly what the same copies each taken alone do: the same words (no draw near a boundary
    here) and the states within §6.4's float tolerance (`FLOWN_TOLERANCE_M`: the positions drawn from the prior's
    float32 outputs differ by the batch's last bits, `COPIED` too). Each writes its own rows: the front stays as it
    was."""
    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]), attention=attention)
    numbers = _numbers(len(JOINS))
    while loop.speaking.t < JOINS[2] + 3:
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if said else np.zeros(NUMBERS_PER_ROW)
                            for n, said in zip(numbers, loop.speaking.said_now())]))
    k = 3
    shared, alone = loop.copy([0] * k), [loop.copy([0]) for _ in range(k)]
    fronts = []
    for p in shared.speaking.speaker.memory.layers:
        assert p.start == p.rows and p.front.keys.shape[0] == len(JOINS) and p.keys.shape[2] == CACHE_STEP_ROWS
        fronts.append(p.front.keys.clone())
    assert all(a.speaking.speaker.memory.layers[0].front is None for a in alone)

    def held(past):                                                      # the bytes of keys and values a cache holds
        tensors = [p.keys for p in past] + [p.values for p in past] + \
            [x for p in past if p.front is not None for x in (p.front.keys, p.front.values)]
        return sum(x.numel() * x.element_size() for x in tensors)

    rows, row = loop.speaking.speaker.memory.layers[0].rows, held(alone[0].speaking.speaker.memory.layers) // (
        len(JOINS) * (loop.speaking.speaker.memory.layers[0].rows + CACHE_STEP_ROWS))
    assert held(shared.speaking.speaker.memory.layers) == (len(JOINS) * rows + k * len(JOINS) * CACHE_STEP_ROWS) * row
    assert sum(held(a.speaking.speaker.memory.layers) for a in alone) == k * len(JOINS) * (rows + CACHE_STEP_ROWS) * row

    def streams(j):
        return [flight_numbers(8 + j, 0, m) for m in range(len(JOINS))]

    together = shared.finish([n for j in range(k) for n in streams(j)])
    assert all(torch.equal(p.front.keys, f) for p, f in zip(shared.speaking.speaker.memory.layers, fronts))
    for j, copy in enumerate(alone):
        for x, y in zip(together[j * len(JOINS):(j + 1) * len(JOINS)], copy.finish(streams(j))):
            assert np.array_equal(x.words, y.words) and x.outcome == y.outcome and x.loss_step == y.loss_step
            assert np.allclose(x.states, y.states, rtol=0.0, atol=FLOWN_TOLERANCE_M)
    assert any(len({together[j * len(JOINS) + m].words.tobytes() for j in range(k)}) > 1
               for m in range(len(JOINS)))                                # the copies parted


def test_windows_of_loops_at_different_ticks_flown_together_say_and_fly_what_each_does_alone(setup):
    """D188: copies of the window taken at two ticks (the last aircraft not yet joined in the first) flown together in
    one loop, each window at its own tick (its origin the ticks it is behind), then joined again without one window and
    once more alone (the ticks before any of its aircraft joined left out): each window says and flies what its copy
    flown alone does, aircraft by aircraft, and reads its own ticks."""
    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    numbers = _numbers(len(JOINS))

    def step(loop, streams):
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if said else np.zeros(NUMBERS_PER_ROW)
                            for n, said in zip(streams, loop.speaking.said_now())]))

    def twins(states):
        out = [np.random.default_rng() for _ in states]
        for twin, state in zip(out, states):
            twin.bit_generator.state = state
        return out

    early, late = JOINS[2] - 2, JOINS[2] + 5
    while loop.speaking.t < early:
        step(loop, numbers)
    a, a_numbers = loop.copy([0]), [n.bit_generator.state for n in numbers]
    while loop.speaking.t < late:
        step(loop, numbers)
    b, b_numbers = loop.copy([0]), [n.bit_generator.state for n in numbers]
    together = WindowLoop.together([(a, [0]), (b, [0, 0])], CPU, None)
    assert together.speaking.t == late and together.origins.tolist() == [late - early, 0, 0]
    assert together.speaking.join_ticks.tolist() == [late - early + j for j in JOINS] + list(JOINS) * 2
    streams = twins(a_numbers) + twins(b_numbers) + twins(b_numbers)
    for _ in range(3):
        step(together, streams)
    kept = [0, 2]                                         # window 1 leaves: its aircraft and numbers with it
    together = WindowLoop.together([(together, kept)], CPU, None)
    streams = streams[:3] + streams[6:]
    for _ in range(4):
        step(together, streams)
    alone = WindowLoop.together([(together, [0])], CPU, None)  # its origin, the ticks before its aircraft joined, left out
    assert alone.origins.tolist() == [0] and alone.speaking.t == early + 7
    first = alone.finish(streams[:3])
    second = together.copy([1]).finish(streams[3:])
    for flown, reference in ((first, a.finish(twins(a_numbers))), (second, b.finish(twins(b_numbers)))):
        for x, y in zip(flown, reference):
            assert np.array_equal(x.words, y.words) and x.outcome == y.outcome and x.loss_step == y.loss_step
            assert np.allclose(x.states, y.states, rtol=0.0, atol=FLOWN_TOLERANCE_M)


def test_a_callers_rule_of_who_answers_is_asked_with_the_windows_commanded_aircraft_first(setup):
    """D145's place (post-training §9 item 3): the loop asks the caller's rule, for each loss of a window, which of its
    commanded aircraft answer, with the judged set holding the commanded aircraft still flown first; a rule that
    answers nothing leaves every aircraft spoken."""
    s = setup
    _, loop_of = _multi(s)
    asked, held = [], []

    def nobody(window, step, loss, aircraft, commanded):
        (loop,) = held
        # the judged step: the row flown to (the loop's tick after its step), of this window
        assert step == loop.speaking.t and window is loop.windows[0]
        asked.append((step, commanded, aircraft.keys[:commanded]))
        return ()

    loop = loop_of(_with_module(s["base"]), answering=nobody)
    held.append(loop)
    loop.run(_numbers(len(JOINS)))
    assert asked and not loop.silent.any()
    keys = [r.key for r in loop.records]
    for step, commanded, held in asked:
        assert list(held) == [k for k in keys if k in held] and commanded == len(held)


def test_the_window_loop_refuses_a_loop_not_started_at_the_windows_join_steps(setup):
    """D150: the loop's join ticks must be the windows' join steps, and every flight of the loop one window's."""
    s = setup
    multi, _ = _multi(s)
    with pytest.raises(ValueError, match="join ticks are not the windows' join steps"):
        _start_wrong(s, multi)


def _start_wrong(s, multi):
    one, order, observed = s["moved_loop"](NO_MOVE)
    loop = one.copy([0, 0, 0])                                     # every join tick 0
    return WindowLoop(s["base"], loop, [0, 1, 2], [multi], LoopInputs(sentences={k: s["stored"] for k in range(3)},
                      flights={}, geometries=s["geometries"], finals=s["finals"], words=s["words"], interval_s=DELTA,
                      variant="full", edges_reference=s["reference"], faults={}, device=CPU), observed={})


def test_a_compressed_windows_moved_aircraft_reads_its_inputs_at_its_moved_time(setup):
    """Multi-aircraft control D146, §6.3 item 2: in a compressed window a commanded aircraft moved earlier by its shift
    joins at its moved row 0; its states and words are those of the window without the move, joined at the same
    tick."""
    s = setup
    shift = -4                                                      # recorded 4 steps later, moved 4 steps earlier
    _, plain_of = _multi(s)
    _, moved_of = _multi(s, shifts=(0, shift, 0))
    plain, moved = plain_of(_with_module(s["base"])), moved_of(_with_module(s["base"]))
    a, b = plain.run(_numbers(len(JOINS))), moved.run(_numbers(len(JOINS)))
    for x, y in zip(a, b):
        assert np.array_equal(x.words, y.words) and np.array_equal(x.states, y.states) and x.outcome == y.outcome


def test_another_commanded_aircrafts_token_is_its_state_at_the_tick(setup):
    """D152, D148, review_guide §5 (an aircraft reads the others at step t or before): a commanded aircraft's token of
    another commanded aircraft is the edge features of that aircraft's state at the same tick — the state it is flown
    from in that row, never a later one."""
    from ts_transformer.post.edges import tokens
    from traffic_windows.judge import scene_aircraft  # noqa: F401  (the scene's order: recorded, then commanded)
    from traffic_windows.recorded import AircraftAt

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    numbers = _numbers(len(JOINS))
    checked = 0
    while loop.speaking.alive.any() and loop.speaking.t < JOINS[2] + 3:
        t = loop.speaking.t
        joined = loop.speaking.joined()
        owns = {b: AircraftAt.of([loop._own(b)]) for b in range(len(JOINS)) if joined[b] and loop.speaking.alive[b]}
        said_now = loop.speaking.said_now()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if said else np.zeros(NUMBERS_PER_ROW)
                            for n, said in zip(numbers, said_now)]))
        for b, own in owns.items():
            others = [owns[c] for c in owns if c != b]
            if not others:
                continue
            from traffic_windows.judge import concat_aircraft as _concat

            from traffic_windows.judge import joined as joined_set, traffic

            g, w = loop.geometries[b], loop.window_of[b]
            window = loop.windows[w]
            scene = traffic(joined_set(own, _concat(others)), g, loop.separations[g.code], loop.finals[b], loop.step_s,
                            time_s=window.step_s(t - int(loop.origins[w])), position_at=loop._position_at(w))
            expected = tokens(own, _concat(others), g, loop.separations[g.code], scene, window.scene.judge,
                              loop.step_s)
            assert np.array_equal(loop._tokens[b][t - JOINS[b]], expected), (t, b)
            checked += 1
    assert checked >= 5


def test_a_row_no_longer_flown_is_not_in_the_air_for_a_later_departures_release(setup, monkeypatch):
    """A row no longer flown (its states end, the window's clock goes on: `_alone`) is not in the air after its last
    state: the release of a departure that rolls later binds nothing (+inf), as for a landed arrival; a row still
    flown is never asked after its last state (refused, the lookup's rule)."""
    from traffic_windows.recorded import Aircraft, AircraftAt

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]), answering=lambda *args: ())
    numbers = _numbers(len(JOINS))
    while loop.speaking.t < JOINS[2] + 8:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    joined = loop.speaking.joined() & loop.speaking.alive
    lone = [b for b in loop.members[0] if joined[b] and loop.speaking.held[b]]
    assert lone
    later = loop.speaking.t + 30                                    # the window's clock 30 ticks after the rows' end
    step = later - int(loop.origins[0])
    (threshold,) = s["geometry"].candidates
    own = loop._own(lone[0])
    departure = AircraftAt.of([Aircraft("DEP", tuple(np.add(own.at, (900.0, 900.0, 300.0))),
                                        tuple(np.add(own.before, (900.0, 900.0, 300.0))), True, -1, "F", False, False,
                                        threshold.ident, 5.0, "departure")])
    monkeypatch.setattr(loop, "_recorded_at", lambda w, t: departure)
    roll_s = loop.windows[0].step_s(step) - 5.0 - DEPARTURE_ROLL_S
    key = loop.records[lone[0]].key
    with pytest.raises(ValueError, match="has no row at"):
        loop._position_at(0)(key, roll_s)
    assert loop._position_at(0, ended=lone)(key, roll_s) is None
    scenes = []
    real = window_loop.traffics
    monkeypatch.setattr(window_loop, "traffics", lambda *a, **k: (scenes.extend(real(*a, **k)), scenes)[1])
    found = loop._alone(later, [SimpleNamespace(rows=[])], joined)
    assert sorted(found) == sorted(lone) and all(found[b].shape == (1, len(TOKEN_FEATURES)) for b in lone)
    (scene,) = scenes
    said = [k for k, b in enumerate(lone) if loop._own(b).runway_index >= 0]
    assert said and np.isinf(scene.before_at_roll_m[len(lone), said]).all()     # the departure's release: not in the air


def test_a_commanded_leader_that_landed_is_judged_once_over_its_threshold(setup, monkeypatch):
    """Stage D's requests item 7 (the user, 2026-10-07): at the row after a commanded aircraft lands, the judge sees it
    once more, after the commanded aircraft still flown, over its threshold (`last_step`) at its last state flown on its
    landed runway, counted among the commanded aircraft — so the wake minimum at the threshold behind it is judged as
    behind a recorded leader (here a heavy leader and its follower 30 s behind: a loss at the threshold, the follower
    responsible); the loop gives the judge its window's landed rows."""
    from dataclasses import replace as dc_replace

    from traffic_scene.separation import AT_THRESHOLD
    from traffic_windows.recorded import Aircraft, AircraftAt
    from traffic_windows.judge import step_losses

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]), answering=lambda *args: ())
    numbers = _numbers(len(JOINS))
    while loop.speaking.t < JOINS[2] + 8:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    crossing = {"at_row": 40.0, "runway_index": 0, "cross_m": 0.0, "height_m": 15.0}
    monkeypatch.setattr(loop.speaking.loop, "outcome", lambda b: SimpleNamespace(outcome=LANDED, crossing=crossing))
    loop.records[0] = dc_replace(loop.records[0], category="B")                # a heavy leader
    g = s["geometry"]
    (threshold,) = g.candidates
    course = np.radians(90.0 - threshold.course_deg)                            # math ENU of the course

    def on_final(behind_m):                                                     # a point on the final, MSL
        e, n = threshold.threshold_e_m - behind_m * np.cos(course), threshold.threshold_n_m - behind_m * np.sin(course)
        return e, n, threshold.elevation_m + 15.0 + behind_m * np.tan(np.radians(3.0))

    flown = loop.speaking.states(0).copy()
    flown[-2, :3], flown[-1, :3] = on_final(150.0), on_final(-10.0)            # the leader's last two rows: over it
    real_states = loop.speaking.states
    monkeypatch.setattr(loop.speaking, "states", lambda b: flown if b == 0 else real_states(b))
    tick = loop._new_ticks({0: loop.speaking.t}, loop.speaking.joined() & loop.speaking.alive)[0]
    # the release's lookup (judge_rules.md §5): now, a commanded row is where the loop has it
    now = loop.windows[0].step_s(tick.t)
    assert len(tick.rows) == 3
    for b in tick.rows[1:]:
        assert loop._position_at(0)(loop.records[b].key, now) == pytest.approx(loop._own(b).at[:2])
    owns = [AircraftAt.of([Aircraft(loop.records[b].key, on_final(d), on_final(d + 150.0), True, 0, "F", False, False)])
            for b, d in ((1, 2_000.0), (2, 9_000.0))]
    # a recorded departure 20 s after its lift-off (the release between it and the landed one crosses the parts)
    recorded = AircraftAt.of([Aircraft("REC", on_final(30_000.0), on_final(30_150.0), True, -1, "F", False, False,
                                       threshold.ident, 20.0, "departure")])
    aircraft = window_loop.scene_aircraft(window_loop.concat_aircraft(owns), recorded)       # the tick of these
    at = dict(time_s=loop.windows[0].step_s(tick.t), position_at=loop._position_at(0))
    gone = window_loop._Tick(tick.t, [1, 2], recorded, aircraft, window_loop.separation_traffic(
        aircraft, g, loop.separations[g.code], loop.finals[1], loop.step_s, **at))
    judged, scene, commanded = loop._judged(gone, [0])
    whole = window_loop.separation_traffic(judged, g, loop.separations[g.code], loop.finals[1], loop.step_s, **at)
    for name in ("e_m", "n_m", "height_m", "along_m", "track_minus_course_deg", "right_of_course_m", "established",
                 "before_at_roll_m"):
        assert np.array_equal(getattr(scene, name), getattr(whole, name), equal_nan=name != "established")   # D189 (1)
    assert not np.isnan(scene.before_at_roll_m[3, :3]).any()                   # the landed one's too
    assert scene.runway == whole.runway and scene.category == whole.category
    keys = [loop.records[b].key for b in (1, 2, 0)] + ["REC"]                  # the recorded aircraft last
    assert list(judged.keys) == keys and judged.last_step.tolist() == [False, False, True, False] and commanded == 3
    assert np.array_equal(judged.at[2], flown[-1, :3]) and judged.runway_index[2] == 0
    found = step_losses(scene, judged.last_step, loop.separations[g.code], IFR_ARRIVALS)
    at = [x for x in found if x.kind == AT_THRESHOLD]
    assert [(x.i, x.j, x.responsible) for x in at] == [(2, 0, (0,))]           # the follower behind it answers
    assert loop._judged(tick, []) == (tick.aircraft, tick.scene, len(tick.rows))
    # a window with no commanded aircraft flown any more (stage C's after its landing): the landed one and the recorded
    alone, alone_scene, alone_commanded = loop._judged(window_loop._Tick(tick.t, [], recorded, recorded, None), [0])
    assert list(alone.keys) == [loop.records[0].key, "REC"] and alone.last_step.tolist() == [True, False]
    assert alone_commanded == 1 and np.isfinite(alone_scene.before_at_roll_m[1, 0])
    # the loop's step: its window's landed rows to the judge, and the rule of who answers given the judged set with
    # the landed aircraft at its place after the commanded ones still flown, counted among them
    from traffic_scene.separation import CLOCK_GAP, Loss

    asked, answered = [], []
    monkeypatch.setattr(loop, "_landed", lambda done: [0])
    real = loop._judged
    monkeypatch.setattr(loop, "_judged", lambda tick, landed: (asked.append(list(landed)), real(tick, landed))[1])
    still = len([b for b in range(len(JOINS)) if loop.speaking.joined()[b] and loop.speaking.alive[b]])
    monkeypatch.setattr(window_loop, "step_judged", lambda scene, last, separation, judge: (
        [], [Loss(0, still, AT_THRESHOLD, "same", 1.0, 0.5, 0.0, (0,), True, CLOCK_GAP, False)]))
    loop.answering = lambda window, step, loss, aircraft, commanded: (answered.append((aircraft.keys, commanded)), ())[1]
    roles = loop.speaking.roles()
    loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                        for n, r in zip(numbers, roles)]))
    assert asked == [[0]]
    assert answered and all(keys[still] == loop.records[0].key and commanded == still + 1 for keys, commanded in answered)
    # the user 2026-11-23: a landed one answers for a threshold rule's loss on it (J14), stage C's rule asked: its loss
    from traffic_scene.separation import ARRIVAL_BEHIND_DEPARTURE, FROM_THRESHOLD

    j14 = Loss(still, still - 1, ARRIVAL_BEHIND_DEPARTURE, "same", 2_000.0, 300.0, 0.0, (still, still - 1), True,
               FROM_THRESHOLD, False)
    monkeypatch.setattr(window_loop, "step_judged", lambda scene, last, separation, judge: ([], [j14]))
    loop.answering = window_loop.responsible
    assert loop.loss[0] is None and not loop.silent[0]
    roles = loop.speaking.roles()
    loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                        for n, r in zip(numbers, roles)]))
    assert loop.loss[0] is j14 and loop.silent[0]


def test_scenes_of_one_airport_computed_together_are_each_the_scene_computed_alone(setup):
    """`traffic_windows.judge.traffics`: scenes of one airport computed in one call (their aircraft's values in one array
    for each candidate runway) are each the `traffic` of that scene alone, field by field: scenes that differ in their
    aircraft, their order, a runway in force and a go-around."""
    from traffic_windows.judge import SceneAt, traffic, traffics

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    numbers = _numbers(len(JOINS))
    while loop.speaking.t < JOINS[2] + loop.speaking.start:            # the last aircraft at its first predicted step
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    tick = loop._new_ticks({0: loop.speaking.t}, loop.speaking.joined() & loop.speaking.alive)[0]
    whole = tick.aircraft
    assert (whole.runway_index >= 0).sum() >= 2, whole.runway_index
    turned = whole.take(list(reversed(range(len(whole)))))
    turned = replace(turned, go_around=np.where(np.arange(len(turned)) == 0, ~turned.go_around, turned.go_around),
                     runway_index=np.where(np.arange(len(turned)) == 1, -1, turned.runway_index))
    some = whole.take([1, 0])
    g = loop.windows[0].scene.geometry
    time_s, position_at = loop.windows[0].step_s(tick.t), loop._position_at(0)
    scenes = [SceneAt(a, g, loop.separations[g.code], loop.finals[0], time_s, position_at) for a in (whole, turned, some)]
    for scene, together in zip(scenes, traffics(scenes, loop.step_s)):
        alone = traffic(scene.aircraft, g, scene.separation, scene.finals, loop.step_s, time_s=time_s,
                        position_at=position_at)
        for field in fields(alone):
            a, b = getattr(together, field.name), getattr(alone, field.name)
            if isinstance(b, np.ndarray):
                assert np.array_equal(a, b, equal_nan=True), field.name
            else:
                assert a == b, field.name


def test_a_rows_scene_is_computed_once_a_tick_and_the_samples_of_chosen_rows_are_theirs(setup, monkeypatch):
    """D181 (59), D189 (1): at a tick of three aircraft flown, one scene is computed, the window's (for its judge, kept
    for the next row), and each row's view, for its speed-word mask (the third aircraft's: the first two are silent by
    then) and its tokens alike, is that scene reordered; (58) the samples of chosen
    rows (repeats permitted) are those rows' samples of every row, bit for bit, padded to the rows of the row said
    most of all."""
    from ts_transformer.experiments.window_behaviour import Digest as _Digest

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    numbers = _numbers(len(JOINS))

    def step():
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))

    while loop.speaking.t < JOINS[2] + loop.speaking.start:            # the last aircraft at its first predicted step
        step()
    assert (loop.speaking.roles() == SAID).all() and loop.speaking.alive.all() and not loop.silent[2]
    real, scenes = window_loop.traffics, []
    monkeypatch.setattr(window_loop, "traffics", lambda found, *a, **k: (scenes.extend(found), real(found, *a, **k))[1])
    step()
    assert len(scenes) == 1
    monkeypatch.setattr(window_loop, "traffics", real)
    loop.finish(numbers)
    every, chosen = loop.samples("train"), [2, 1, 2]     # without row 0, said the most: padded to its rows
    for sample, b in zip(loop.samples("train", chosen), chosen):
        a, c = _Digest(), _Digest()
        a.sentence(*sample)
        c.sentence(*every[b])
        assert a.hash.digest() == c.hash.digest()
    assert len(every[0][0].time_s) > max(len(every[b][0].time_s) for b in (1, 2))      # the padding is tested


def test_each_rows_tokens_and_each_aircrafts_rate_are_its_own(setup):
    """D189 (1), (3), the user 2026-11-19: at ticks of three commanded aircraft flown with a recorded one, the tokens of
    every pair of the window computed at once are each row's, equal bit for bit to the tokens called for that row alone
    (the reference: the function itself, no code kept beside it); and the speed change rates the separation mask
    predicts the window's aircraft with are each aircraft's own (`WindowLoop._accel`: a commanded row its own executor
    values, a recorded aircraft the executor spec's)."""
    from ts_transformer.post.edges import tokens
    from traffic_windows.recorded import Aircraft, AircraftAt
    from traffic_windows.judge import scene_aircraft, traffic
    from traffic_windows.motion import motion

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    # each row its own speed change rate (a randomized executor's flights differ): each reads its own
    loop.motions = [replace(m, accel_mps2=0.3 + 0.05 * b) for b, m in enumerate(loop.motions)]
    numbers = _numbers(len(JOINS))
    g = s["geometry"]
    separation, finals = loop.separations[g.code], loop.finals[0]
    checked = 0
    while loop.speaking.alive.any() and loop.speaking.t < JOINS[2] + 12:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
        tick = loop._ticks(loop.speaking.t)[0]
        if tick is None or len(tick.rows) < 2:
            continue
        owns = [tick.aircraft.take([k]) for k in range(len(tick.rows))]      # each commanded aircraft
        recorded = AircraftAt.of([Aircraft("REC", tuple(owns[0].at[0] + [900.0, 900.0, 300.0]),
                                           tuple(owns[0].before[0] + [900.0, 900.0, 300.0]), True, -1, "F", False,
                                           False)])
        aircraft = scene_aircraft(window_loop.concat_aircraft(owns), recorded)
        moving = motion(aircraft.at, aircraft.before, aircraft.known, loop.step_s)
        scene = traffic(aircraft, g, separation, finals, loop.step_s, time_s=loop.windows[0].step_s(tick.t),
                        position_at=loop._position_at(0))
        tick = window_loop._Tick(tick.t, tick.rows, recorded, aircraft, scene, moving, None,
                                 loop._accel(tick.rows, aircraft))
        np.testing.assert_array_equal(tick.accel_mps2, [*(loop.motions[c].accel_mps2 for c in tick.rows),
                                                        loop.recorded_motion.accel_mps2])
        judge = loop.windows[0].scene.judge
        together = window_loop.window_tokens(tick.aircraft, len(tick.rows), g, loop.pairs[g.code], tick.moving,
                                             tick.scene, judge)
        for k, b in enumerate(tick.rows):
            others = [o for c, o in zip(tick.rows, owns) if c != b]
            other = scene_aircraft(recorded, window_loop.concat_aircraft(others))
            alone = traffic(scene_aircraft(owns[k], other), g, separation, finals, loop.step_s,
                            time_s=loop.windows[0].step_s(tick.t), position_at=loop._position_at(0))
            assert np.array_equal(together[k], tokens(owns[k], other, g, separation, alone, judge, loop.step_s))
            checked += 1
    assert checked >= 6


def test_under_the_separation_group_each_aircraft_heads_for_its_target(setup, monkeypatch):
    """D307: under the separation group a commanded aircraft's target is its speed word in force, in a go-around too
    (the executor flies it there; before its first word: the middle of its flown type's window at its mass, as the true
    airspeed at its height), a recorded arrival's the middle of its type's window at its maximum landing mass
    (`Recorded.typecode`); none (NaN: its present speed held) for a recorded aircraft without a type or in a
    go-around."""
    from traffic_windows.judge import scene_aircraft
    from traffic_windows.recorded import Aircraft, AircraftAt
    from executor.frame import MASS
    from executor.speed import ApproachWindow, tas_mps

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    words = s["words"]
    mass = float(loop.speaking.loop.executor.inputs.initial_state[0, MASS])
    windows = loop.speaking.approach_windows
    assert windows == [ApproachWindow.of("A320", mass)] * len(JOINS)
    numbers = _numbers(len(JOINS))
    while loop.speaking.alive.any() and loop.speaking.t < JOINS[2] + 2:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    tick = loop._ticks(loop.speaking.t)[0]
    assert len(tick.rows) == len(JOINS)
    for k, b in enumerate(tick.rows):                   # the commanded aircraft: their words in force, in a go-around too
        said, height = loop.speaking.in_force(b), float(tick.aircraft.at[k, 2])
        wanted = windows[b].middle_tas_mps(height) if said is None else words.speed_mps(int(said.speed))
        assert tick.targets[k] == pytest.approx(wanted)

    def aircraft_with(key, go_around):
        owns = [tick.aircraft.take([k]) for k in range(len(tick.rows))]      # each commanded aircraft
        recorded = AircraftAt.of([Aircraft(key, tuple(owns[0].at[0] + [900.0, 900.0, 300.0]),
                                           tuple(owns[0].before[0] + [900.0, 900.0, 300.0]), True, -1, "M",
                                           False, go_around)])
        return recorded, scene_aircraft(window_loop.concat_aircraft(owns), recorded)

    types = {"B738": "B738", "NONE": None, "DEPARTURE": "B738"}
    monkeypatch.setattr(loop, "windows", [SimpleNamespace(scene=SimpleNamespace(
        flight=lambda key: SimpleNamespace(typecode=types[key], arrival=key != "DEPARTURE")))])
    _, aircraft = aircraft_with("B738", False)
    targets = loop._targets(0, tick.rows, aircraft)
    height = float(aircraft.at[-1, 2])
    assert targets[-1] == pytest.approx(tas_mps(ApproachWindow.of("B738").middle_ias_mps, height))
    assert np.isnan(loop._targets(0, tick.rows, aircraft_with("NONE", False)[1])[-1])
    assert np.isnan(loop._targets(0, tick.rows, aircraft_with("B738", True)[1])[-1])
    # a recorded departure or other aircraft: no approach-speed target, its present speed held (recorded_traffic)
    assert np.isnan(loop._targets(0, tick.rows, aircraft_with("DEPARTURE", False)[1])[-1])


def test_the_loop_marks_the_commanded_partners_established_only(setup, monkeypatch):
    """Under the separation group the other commanded aircraft of a row out of a go-around are
    ``established_only`` (and, with no loss answered, none ``either``); a row in a go-around has every partner
    ``either`` and none ``established_only``. (No loss answered, so that every aircraft speaks on with the others
    joined; the window has no recorded aircraft: the next test reads one.)"""
    from vocabulary.masks import separation as sm

    s = setup
    _, loop_of = _multi(s)
    taken = sm.Partners.take
    seen = set()

    def take(self, index, either, established, roll):
        seen.add((tuple(np.asarray(either, dtype=bool).tolist()), tuple(np.asarray(established, dtype=bool).tolist())))
        return taken(self, index, either, established, roll)

    monkeypatch.setattr(sm.Partners, "take", take)
    loop_of(_with_module(s["base"]),
            answering=lambda *a: ()).run(_numbers(len(JOINS)))
    assert any(any(established) for _, established in seen)
    for either, established in seen:
        assert (all(established) and not any(either)) or (all(either) and not any(established))


def test_a_recorded_partner_is_not_established_only_and_a_commanded_one_is(setup, monkeypatch):
    """The rule (`WindowLoop._row_check`): at a tick of commanded aircraft flown with a recorded one, each row's partners
    under the separation group, out of a go-around, are ``established_only`` exactly where they are commanded
    (a place in the judged set before the recorded aircraft) — never the recorded one."""
    from traffic_windows.judge import scene_aircraft, traffic
    from traffic_windows.motion import motion
    from traffic_windows.recorded import Aircraft, AircraftAt
    from vocabulary.masks import separation as sm

    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]), answering=lambda *a: ())
    numbers = _numbers(len(JOINS))
    g = s["geometry"]
    seen = []
    taken = sm.Partners.take

    def take(self, index, either, established, roll):
        seen.append((list(index), np.asarray(established, dtype=bool).tolist()))
        return taken(self, index, either, established, roll)

    while loop.speaking.alive.any() and loop.speaking.t < JOINS[2] + 12:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
        tick = loop._ticks(loop.speaking.t)[0]
        if tick is None or len(tick.rows) < 2:
            continue
        owns = [tick.aircraft.take([k]) for k in range(len(tick.rows))]
        recorded = AircraftAt.of([Aircraft("REC", tuple(owns[0].at[0] + [900.0, 900.0, 300.0]),
                                           tuple(owns[0].before[0] + [900.0, 900.0, 300.0]), True, -1, "F", False,
                                           False)])
        aircraft = scene_aircraft(window_loop.concat_aircraft(owns), recorded)
        moving = motion(aircraft.at, aircraft.before, aircraft.known, loop.step_s)
        scene = traffic(aircraft, g, loop.separations[g.code], loop.finals[0], loop.step_s,
                        time_s=loop.windows[0].step_s(tick.t), position_at=loop._position_at(0))
        tick = window_loop._Tick(tick.t, tick.rows, recorded, aircraft, scene, moving,
                                 np.full(len(aircraft.keys), np.nan),     # every present speed held
                                 loop._accel(tick.rows, aircraft))
        with monkeypatch.context() as patch:
            patch.setattr(sm.Partners, "take", take)
            inside = list(loop.speaking.inside)
            for b in tick.rows:         # a row with words in force (`_separation_masks`'s rows), out of a go-around
                in_force = loop.speaking.speaker.in_force[inside.index(b)]
                if in_force is not None and not in_force.go_around:
                    loop._row_check(inside.index(b), b, UNCHANGED, [tick], None, ANY_HEIGHT)
        if not seen:
            continue
        n = len(tick.rows)
        for index, established in seen:
            assert len(index) == n and index[0] == n                      # the recorded aircraft first
            assert established == [c < n for c in index]
        break
    assert seen


def test_under_rule_104_the_mask_reads_the_windows_judge_and_where_the_row_was_at_a_departures_roll_start(
        setup, monkeypatch):
    """Rule 104 (`Rule.SEPARATION_AS_JUDGED`; design judge_rules.md §6): the loop's mask context reads the windows'
    judge contract and judges a row's pairs only before its crossing (``as_judged``); a row's recorded departure within
    its minute is given where the row was at the departure's roll start (`_position_at`, the judge's release), another
    aircraft nothing."""
    from traffic_windows.judge import scene_aircraft, traffic
    from traffic_windows.motion import motion
    from traffic_windows.recorded import Aircraft, AircraftAt
    from traffic_scene.separation import DEPARTURE_ROLL_S
    from vocabulary.masks import separation as sm

    s = setup
    _, loop_of = _multi(s)
    as_judged = MaskContract("as-judged", rules_of(Group.FINAL, Group.GO_AROUND, Rule.SEPARATION_AS_JUDGED))
    loop = loop_of(_with_module(s["base"]), masks=as_judged, answering=lambda *a: ())
    (context,) = loop.separation_contexts.values()
    assert context.judge == loop.windows[0].scene.judge and context.as_judged
    assert not next(iter(loop_of(_with_module(s["base"]), answering=lambda *a: ())
                         .separation_contexts.values())).as_judged
    numbers = _numbers(len(JOINS))
    g = s["geometry"]
    seen = []
    taken = sm.Partners.take

    def take(self, index, either, established, roll):
        seen.append((list(index), list(roll)))
        return taken(self, index, either, established, roll)

    while loop.speaking.alive.any() and loop.speaking.t < JOINS[2] + 12:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
        tick = loop._ticks(loop.speaking.t)[0]
        if tick is None or not tick.rows:
            continue
        owns = [tick.aircraft.take([k]) for k in range(len(tick.rows))]
        offset = [900.0, 900.0, 300.0]
        recorded = AircraftAt.of([
            Aircraft("DEP", tuple(owns[0].at[0] + offset), tuple(owns[0].before[0] + offset), True, -1, "F", False,
                     False, g.candidates[0].ident, 0.0, "departure"),
            Aircraft("OLD", tuple(owns[0].at[0] - offset), tuple(owns[0].before[0] - offset), True, -1, "F", False,
                     False, g.candidates[0].ident, 70.0, "departure")])
        aircraft = scene_aircraft(window_loop.concat_aircraft(owns), recorded)
        moving = motion(aircraft.at, aircraft.before, aircraft.known, loop.step_s)
        now = loop.windows[0].step_s(tick.t)
        if loop._position_at(0)(loop.records[tick.rows[0]].key, now - DEPARTURE_ROLL_S) is None:
            continue                                                    # the roll start before the row's record
        scene = traffic(aircraft, g, loop.separations[g.code], loop.finals[0], loop.step_s, time_s=now,
                        position_at=loop._position_at(0))
        tick = window_loop._Tick(tick.t, tick.rows, recorded, aircraft, scene, moving,
                                 np.full(len(aircraft.keys), np.nan), loop._accel(tick.rows, aircraft))
        with monkeypatch.context() as patch:
            patch.setattr(sm.Partners, "take", take)
            inside = list(loop.speaking.inside)
            for b in tick.rows:
                in_force = loop.speaking.speaker.in_force[inside.index(b)]
                if in_force is not None and not in_force.go_around:
                    loop._row_check(inside.index(b), b, UNCHANGED, [tick], None, ANY_HEIGHT)
                    row = b
                    break
        if not seen:
            continue
        index, roll = seen[0]
        n = len(tick.rows)
        assert index[:2] == [n, n + 1]                                  # the recorded aircraft first
        expected = loop._position_at(0)(loop.records[row].key, now - DEPARTURE_ROLL_S)
        assert expected is not None and roll[0] == expected
        assert roll[1] is None and all(r is None for r in roll[2:])
        break
    assert seen


def _spoken_speed_masks(monkeypatch):
    """The speed column's mask each row of a loop is drawn under (`Speaker.say`'s ``caller``, which `Speaker.speak`
    calls too), by row: a list filled as the loop speaks (None: no speed mask given)."""
    from ts_transformer.prior.speaker import Speaker
    from vocabulary.words import SPEED

    seen, real = [], Speaker.say

    def spy(self, row, at, roles, numbers, caller=None, *a, **k):
        mask = (caller or {}).get(SPEED)
        seen.append(None if mask is None else mask.copy())
        return real(self, row, at, roles, numbers, caller, *a, **k)

    monkeypatch.setattr(Speaker, "say", spy)
    return seen


def test_under_the_general_group_each_drawn_row_is_masked_below_its_types_window_at_its_height(setup, monkeypatch):
    """under the general group the speed mask of each drawn row is exactly `masks.speed.speed_floor_checks` of the
    A320's window lower edge (at its mass) as the true airspeed at the row's height — "unchanged" and the
    values at or above it permitted, the values below it masked; a row not drawn has every word."""
    from aerodynamic_model.torch_dynamics import ISA_RHO0_KG_M3
    from executor.executor import cpp
    from executor.frame import MASS
    from executor.speed import ApproachWindow
    from ts_transformer.campaign.speaking_loop import SpeakingLoop
    from ts_transformer.tests.support import V9_NO_CEILING
    from vocabulary.masks.speed import speed_floor_checks

    s = setup
    _, loop_of = _multi(s)
    words = s["words"]
    floored, heights = SpeakingLoop._speed_floor, []

    def floor(self, held, said_now, at_now):
        heights.append({k: float(at_now[b, 2]) for k, b in enumerate(held) if said_now[b]})
        return floored(self, held, said_now, at_now)

    monkeypatch.setattr(SpeakingLoop, "_speed_floor", floor)
    seen = _spoken_speed_masks(monkeypatch)
    loop = loop_of(_with_module(s["base"]), V9_NO_CEILING, answering=lambda *a: ())     # the floor, no ceiling
    low = ApproachWindow.of("A320", float(loop.speaking.loop.executor.inputs.initial_state[0, MASS])).floor_ias_mps
    loop.run(_numbers(len(JOINS)))
    assert len(seen) == len(heights) and any(heights)
    for speed, rows in zip(seen, heights):
        for k in range(len(speed)):
            if k not in rows:
                assert speed[k].all()
                continue
            tas = low * np.sqrt(ISA_RHO0_KG_M3 / cpp.detail.isa_density(rows[k]))
            assert np.array_equal(speed[k], speed_floor_checks(np.array([tas]), words, 1)[0])
            assert not speed[k].all()


def test_rule_107_gives_the_speaker_each_row_s_floor_and_ceiling_and_a_contract_without_it_none(setup, monkeypatch):
    """Rule 107 (the user 2026-12-07): under approach-v10 the speaker is given, at each row, the speed bounds
    ``[floor, ceiling]`` of rules 101 and 106 of that row (each flight's, NaN where one does not bind); a contract
    without rule 107 (v9 without its ceiling) gives none."""
    from ts_transformer.campaign.speaking_loop import SpeakingLoop
    from ts_transformer.prior.speaker import Speaker
    from ts_transformer.tests.support import V9_NO_CEILING
    from vocabulary.masks.contracts import APPROACH_V10

    s = setup
    _, loop_of = _multi(s)
    floored, ceiled, real = SpeakingLoop._speed_floor, SpeakingLoop._speed_ceiling, Speaker.say
    edges, given = [], []

    def floor(self, *a):
        out = floored(self, *a)
        edges.append([out[1]])
        return out

    def ceiling(self, *a):
        out = ceiled(self, *a)
        edges[-1].append(out[1])
        return out

    def spy(self, *a, speed_bounds=None, **k):
        given.append(None if speed_bounds is None else speed_bounds.copy())
        return real(self, *a, speed_bounds=speed_bounds, **k)

    monkeypatch.setattr(SpeakingLoop, "_speed_floor", floor)
    monkeypatch.setattr(SpeakingLoop, "_speed_ceiling", ceiling)
    monkeypatch.setattr(Speaker, "say", spy)
    loop_of(_with_module(s["base"]), APPROACH_V10, answering=lambda *a: ()).run(_numbers(len(JOINS)))
    assert given and len(given) == len(edges)
    for bounds, (floors, ceilings) in zip(given, edges):
        np.testing.assert_array_equal(bounds, np.column_stack((floors, ceilings)))
    assert any((~np.isnan(b[:, 0])).any() for b in given)
    given.clear()
    loop_of(_with_module(s["base"]), V9_NO_CEILING, answering=lambda *a: ()).run(_numbers(len(JOINS)))
    assert given and all(b is None for b in given)


def test_the_general_group_off_masks_no_speed_word(setup, monkeypatch):
    """The speed floor is `Rule.SPEED_FLOOR`: a contract without it masks no row's speed word."""
    s = setup
    _, loop_of = _multi(s)
    seen = _spoken_speed_masks(monkeypatch)
    loop_of(_with_module(s["base"]), masks=NO_GENERAL, answering=lambda *a: ()).run(_numbers(len(JOINS)))
    assert seen and all(speed is None or speed.all() for speed in seen)


def test_an_aircraft_in_a_go_around_answers_for_every_pair_with_the_commanded_aircraft(setup, monkeypatch):
    """under the separation group, a row whose runway word leaves its aircraft in a go-around answers for
    every pair — each other commanded aircraft ``either`` and none ``established_only``; the same row out of a
    go-around keeps the pairs (each commanded partner ``established_only``, none ``either``)."""
    from vocabulary.masks import separation as sm
    from vocabulary.words import RUNWAY_GO_AROUND

    s = setup
    _, loop_of = _multi(s)
    taken = sm.Partners.take
    loop = loop_of(_with_module(s["base"]), answering=lambda *a: ())
    numbers = _numbers(len(JOINS))
    checked = 0
    while loop.speaking.alive.any() and loop.speaking.t < JOINS[2] + 12 and not checked:
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
        tick = loop._ticks(loop.speaking.t)[0]
        if tick is None or len(tick.rows) < 2:
            continue
        inside = list(loop.speaking.inside)
        for b in tick.rows:
            k = inside.index(b)
            in_force = loop.speaking.speaker.in_force[k]
            if in_force is None or in_force.go_around:
                continue
            for word, in_go_around in ((RUNWAY_GO_AROUND, True), (UNCHANGED, False)):
                seen = []
                with monkeypatch.context() as patch:
                    patch.setattr(sm.Partners, "take", lambda self, index, either, established, roll, seen=seen:
                                  seen.append((np.asarray(either, bool).tolist(),
                                               np.asarray(established, bool).tolist()))
                                  or taken(self, index, either, established, roll))
                    loop._row_check(k, b, word, [tick], None, ANY_HEIGHT)
                (either, established), = seen
                assert either == [in_go_around] * len(either)
                assert established == [not in_go_around] * len(established)
                checked += 1
    assert checked >= 2                 # one row, in a go-around and out of it
