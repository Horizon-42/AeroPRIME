"""Stage D, MC2 and MC3: stage D's rules of the window loop and of branch training (multi-aircraft control §2, §3; D141–
D145, D148; `traffic_windows/answering.py`, `multi/credit.py`) — on the synthetic flights of stage C's
scene tests and the synthetic windows of stage C's and stage D's loop tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ts_transformer.campaign.grpo_round import Rules, sampled_round, stage_c_rules
from traffic_windows.motion import Move
from ts_transformer.campaign.window_loop import LoopInputs
from ts_transformer.experiments.window_behaviour import Digest as _Digest
from labeller.artefact import load_candidates
from vocabulary.grammar import column_words
from vocabulary.masks.contracts import Group, MaskContract, rules_of
from vocabulary.words import ALTITUDE, SPEED, UNCHANGED
from ts_transformer.multi import credit
from ts_transformer.multi.credit import window_reward
from traffic_windows.answering import Answering, losses_on_records
from ts_transformer.post import edges
from ts_transformer.post.branches import landed_numbers
from ts_transformer.post.edges import TOKEN_FEATURES
from traffic_windows.recorded import AircraftAt
from traffic_windows.runways import airport_separation
from traffic_windows.scene import airport_scenes
from traffic_windows.judge import scene_aircraft, scene_position_at, step_losses, traffic
from ts_transformer.prior.speaker import NUMBERS_PER_ROW, SAID
from ts_transformer.tests.post_support import (
    categories, finals, scene_artefact, straight_in, train_noon, two_tier_windows,
)
from ts_transformer.tests.support import POINT_VALUES_TOLERANCE, POSITION_TOLERANCE, INSTRUCTION_STEP_S
from ts_transformer.tests.test_grpo_round import _ahead
from ts_transformer.tests.test_post_window_multi import JOINS, _inputs, _multi, _numbers
from ts_transformer.tests.test_window_loop import CPU, DELTA, _with_module, setup  # noqa: F401

#: The observed rows before a first predicted step at Δ = 4 s.
START = 4


# ---- D145: who answers for a loss with a recorded aircraft
@pytest.fixture
def stream(tmp_path):
    """Four train flights onto 09: b 40 s behind a (the records lose separation), d 120 s behind c (they keep it)."""
    flights = {"train": [straight_in("KXXX:a", train_noon(0.0)), straight_in("KXXX:b", train_noon(40.0)),
                         straight_in("KXXX:c", train_noon(1000.0)), straight_in("KXXX:d", train_noon(1120.0))]}
    spec = scene_artefact(tmp_path / "art", flights, interval_s=DELTA)
    geometries = load_candidates(tmp_path / "art")
    scenes, signals = airport_scenes(tmp_path / "art", "train", spec, DELTA, geometries, categories)
    windows = two_tier_windows(tmp_path / "art", "train", spec, DELTA, scenes, signals)
    geometry = geometries["KXXX"]
    return windows, geometry, airport_separation(geometry), finals(geometry)


def _judged(window, step, own, geometry, separation, fin):
    """The loop's judged set of a window of one commanded aircraft at ``step``, the commanded one at ``own`` (its
    `Aircraft`), and its losses."""
    aircraft = scene_aircraft(AircraftAt.of([own]), window.others_at(step))
    scene = traffic(aircraft, geometry, separation, fin, INSTRUCTION_STEP_S, time_s=window.step_s(step),
                    position_at=scene_position_at(window.scene, window.commanded_all))
    return aircraft, step_losses(scene, aircraft.last_step, separation, window.scene.judge)


def test_a_loss_only_the_recorded_aircraft_answers_for_is_the_commanded_ones_where_the_records_kept_their_separation(
        stream):
    """D145, §2.4: of a loss between a commanded and a recorded aircraft that only the recorded follower is responsible
    for, the commanded aircraft answers when the two records kept their separation at that step (c flown 20 s ahead of
    its follower d, whose records are 120 s apart), and nobody answers when the records also lose it (a on its record,
    b 40 s behind); a loss that the commanded aircraft is responsible for is its own, as in stage C."""
    windows, geometry, separation, fin = stream
    a, _, c, _ = windows
    answering = Answering({geometry.code: separation}, {geometry.code: fin}, INSTRUCTION_STEP_S)
    own = a.commanded.at_step(a.step_s(60), DELTA)._replace(last_step=False)
    aircraft, (loss,) = _judged(a, 60, own, geometry, separation, fin)
    assert loss.responsible == (1,)                                     # the recorded follower alone
    assert frozenset(aircraft.keys) in losses_on_records(a, 60, separation, fin, INSTRUCTION_STEP_S)
    assert answering(a, 60, loss, aircraft, 1) == ()                    # the records lose it too: nothing for W
    d = next(r for r in c.scene.flights if r.key == "KXXX:d")
    step = 76
    assert c.commanded.start_s <= c.step_s(step) <= c.commanded.end_s     # both records in the air at the step
    ahead = d.at_step(c.step_s(step) + 20.0, DELTA)._replace(key=c.commanded.key, last_step=False)
    aircraft, (loss,) = _judged(c, step, ahead, geometry, separation, fin)
    assert loss.responsible == (1,) and losses_on_records(c, step, separation, fin, INSTRUCTION_STEP_S) == frozenset()
    assert answering(c, step, loss, aircraft, 1) == (0,)                # the model made it: the commanded one answers
    both = type(loss)(*[(0, 1) if f == "responsible" else getattr(loss, f) for f in loss.__dataclass_fields__])
    assert answering(c, step, both, aircraft, 1) == (0,)
    assert answering(a, 60, both, aircraft, 1) == (0,)                  # its own, whatever the records did


def test_window_b_anchor_answers_for_a_loss_the_records_also_have(stream):
    """D272 (the user, 2026-11-03): window B's anchor has no record after its first predicted step, so it answers for a
    loss that only the recorded aircraft is responsible for, even where its unmoved record loses it too."""
    from dataclasses import replace

    from traffic_windows.recorded import StartMove
    from traffic_windows.kind_names import MOVED_START

    windows, geometry, separation, fin = stream
    a = windows[0]
    b = replace(a, kind=MOVED_START, start_move=StartMove(turn_deg=5.0))
    answering = Answering({geometry.code: separation}, {geometry.code: fin}, INSTRUCTION_STEP_S)
    own = a.commanded.at_step(a.step_s(60), DELTA)._replace(last_step=False)
    aircraft, (loss,) = _judged(a, 60, own, geometry, separation, fin)
    assert loss.responsible == (1,)
    assert answering(a, 60, loss, aircraft, 1) == ()                    # its record loses it too
    assert answering(b, 60, loss, aircraft, 1) == (0,)                  # moved: it answers
    # the census agrees with the loop: a's loss on its flown positions is the records', b's is its anchor's
    from ts_transformer.multi.census import WindowCount, window_losses
    from traffic_windows.answering import Positions, on_records

    counts = {}
    for name, window in (("a", a), ("b", b)):
        records = on_records(window)
        count = WindowCount()
        window_losses(window, Positions(records.at, records.end_s, False, records.position_at), separation, fin,
                      INSTRUCTION_STEP_S, count)
        counts[name] = count.loss_steps
    assert counts["a"]["recorded_only"] > 0 and counts["a"]["records_kept"] == 0
    assert counts["b"]["records_kept"] > 0 and counts["b"]["recorded_only"] == 0


def test_two_commanded_aircraft_answer_by_the_rules_alone(stream):
    """D145, §2.4: a loss of two commanded aircraft is answered by each responsible one; the records are not read."""
    windows, geometry, separation, fin = stream
    answering = Answering({geometry.code: separation}, {geometry.code: fin}, INSTRUCTION_STEP_S)
    a = windows[0]
    own = a.commanded.at_step(a.step_s(60), DELTA)._replace(last_step=False)
    aircraft, (loss,) = _judged(a, 60, own, geometry, separation, fin)
    assert answering(a, 60, loss, aircraft, 2) == (1,)                  # b counted as commanded: it is responsible
    assert answering.records(a, 60) is answering.records(a, 60)          # judged once a step


def test_under_the_setting_commanded_every_loss_with_a_recorded_aircraft_is_the_commanded_ones(stream):
    """The setting ``recorded_losses`` ``commanded`` (the user, 2026-11-22), over stage D's and stage C's rules: a loss
    that only the recorded follower is responsible for, the records losing it too (a at step 60), is the commanded
    one's; a loss of two commanded aircraft keeps the rule's answer; a commanded aircraft over its threshold counts as
    a recorded one; another value of the setting is refused by name."""
    from dataclasses import replace as replace_fields

    from ts_transformer.campaign.window_loop import responsible
    from traffic_windows.answering import every_recorded_loss, recorded_losses_of

    windows, geometry, separation, fin = stream
    a = windows[0]
    stage_d_rule = Answering({geometry.code: separation}, {geometry.code: fin}, INSTRUCTION_STEP_S)
    own = a.commanded.at_step(a.step_s(60), DELTA)._replace(last_step=False)
    aircraft, (loss,) = _judged(a, 60, own, geometry, separation, fin)
    assert loss.responsible == (1,)
    for rule in (stage_d_rule, responsible):
        assert rule(a, 60, loss, aircraft, 1) == ()                     # by the rules: nobody
        assert every_recorded_loss(rule)(a, 60, loss, aircraft, 1) == (0,)
        assert every_recorded_loss(rule)(a, 60, loss, aircraft, 2) == rule(a, 60, loss, aircraft, 2) == (1,)
    over = replace_fields(aircraft, last_step=np.array([True, False]))
    assert every_recorded_loss(responsible)(a, 60, loss, over, 1) == ()
    assert every_recorded_loss(stage_d_rule)(a, 60, loss, over, 2) == (1,)    # the landed one: as a recorded one
    with pytest.raises(ValueError, match="recorded_losses 'none'"):
        recorded_losses_of("none")


# ---- D152: stage D's token part
def _stepped(loop, numbers, until):
    """Step ``loop`` to tick ``until`` (or its end), each row said with its own numbers; before each step, the silent
    rows, each row's last altitude and speed words said (None before any), and the rows joined and flown."""
    seen = {}
    while loop.speaking.alive.any() and loop.speaking.t < until:
        t = loop.speaking.t
        last = {}
        for b in range(len(loop.order)):
            said = loop.speaking.said(b)
            last[b] = None if not len(said) else [
                next((int(w) for w in said[::-1, c] if w != UNCHANGED), None) for c in (ALTITUDE, SPEED)]
        flown = [b for b in range(len(loop.order)) if loop.speaking.joined()[b] and loop.speaking.alive[b]]
        seen[t] = (loop.silent.copy(), last, flown)
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    return seen


def test_a_change_of_one_aircrafts_words_at_its_first_predicted_step_leaves_the_scene_up_to_that_step(setup):
    """D23, D31, D148 with several commanded aircraft (§3.2): the words that copy 1 says at its first predicted step
    (its speed word forced to two permitted values; the synthetic airport has one runway, so its R is the same in both)
    leave every aircraft's inputs and tokens at the rows up to that step the same, bit for bit. Its R is in force in the others' tokens of it only from the row after that
    step: no relation of the runways before it, one after."""
    s = setup
    c, tick = 1, JOINS[1] + START                                      # copy 1's first predicted step, a loop tick
    relation = [TOKEN_FEATURES.index(name) for name in edges.RELATIONS]
    runs = []
    for pick in (0, -1):
        _, loop_of = _multi(s)
        model = _with_module(s["base"])
        # nobody silent: the scene stays whole; the general group off, so that no speed floor takes a forced word away
        loop = loop_of(model.eval(), masks=MaskContract("no-general", rules_of(Group.FINAL, Group.GO_AROUND, Group.SEPARATION)), answering=lambda *args: ())
        real = loop._masks

        def forced(loop=loop, real=real, pick=pick):
            masks = dict(real())
            if loop.speaking.t == tick:
                mask = masks[SPEED].copy()
                allowed = np.flatnonzero(mask[c] & (column_words(SPEED, loop.words, 1) != UNCHANGED))
                assert len(allowed) >= 2
                mask[c] = False
                mask[c, allowed[pick]] = True
                masks[SPEED] = mask
            return masks

        loop._masks = forced
        _stepped(loop, _numbers(len(JOINS)), JOINS[2] + START + 1)          # every aircraft said: its sentence
        runs.append(loop)
    one, other = runs
    assert one.speaking.said(c)[0, SPEED] != other.speaking.said(c)[0, SPEED]
    for b, join in enumerate(JOINS):
        upto = tick - join + 1                                           # its rows up to the tick, inclusive
        if upto <= 0:
            continue
        x, y = one._tokens[b][:upto], other._tokens[b][:upto]
        assert len(x) == len(y) == upto and all(np.array_equal(p, q) for p, q in zip(x, y)), b
        rows_x, rows_y = one.speaking.sentences("train")[b], other.speaking.sentences("train")[b]
        for name in ("time_s", "own", "candidates", "runway_in_force", "go_around", "heading_in_force",
                     "words_in_force", "since"):
            assert np.array_equal(getattr(rows_x, name)[:upto], getattr(rows_y, name)[:upto]), (b, name)
    anchor = one._tokens[0]                                             # the anchor's token of copy 1 (its only other)
    assert all(len(anchor[t]) == 1 and not anchor[t][0, relation].any() for t in range(JOINS[1], tick + 1))
    assert anchor[tick + 1][0, relation].sum() == 1.0                    # R in force from the row after


# ---- D141: the window's reward
def test_the_windows_reward_is_the_sum():
    assert window_reward([1.0, 0.9, 0.0]) == 1.9 and window_reward([0.81]) == 0.81


def test_stage_ds_numbers_are_each_aircrafts_own():
    """§3.3: each aircraft's own stream (the seed, the round, the window's place, its place in the window)."""
    def draws(rng):
        return rng.random(5)

    assert np.array_equal(draws(credit.first_numbers(1, 2, 3, 0)), draws(credit.first_numbers(1, 2, 3, 0)))
    assert not np.array_equal(draws(credit.first_numbers(1, 2, 3, 0)), draws(credit.first_numbers(1, 2, 3, 1)))


def _round_c(s, model, windows, rules, loop_options=None):
    """`sampled_round` of stage C's windows of one commanded aircraft (`test_grpo_round._round`), under ``rules``."""
    return sampled_round(model, lambda flights: s["moved_loop"](Move.of(windows[0].start_move)), windows, [0],
                         LoopInputs(sentences={0: s["stored"]}, flights=s["flights"], geometries=s["geometries"],
                         finals=s["finals"], words=s["words"], interval_s=DELTA, variant="full",
                         edges_reference=s["reference"], faults={s["geometry"].code: {}}, device=CPU), split="train",
                         draws=2, rules=rules, loop_options=loop_options)


def _round_digest(round_):
    digest = _Digest()
    for result in round_.first:
        digest.result(result)
    digest.add(round_.spoken_again, round_.differed, len(round_.groups))
    for group in round_.groups:
        digest.add(group.window, group.branch, group.varied, group.informative)
        for sentence in group.sentences:
            digest.sentence(sentence.rows, sentence.permitted, sentence.tokens)
            digest.add(sentence.reward, sentence.until)
    return digest.hash.hexdigest()


def test_with_one_commanded_aircraft_stage_ds_rules_give_stage_cs_groups(setup):
    """D149, MC3: with one commanded aircraft in a window, stage D's reward and its rule of who answers give stage C's
    round bit for bit (stage D's numbers replaced by stage C's: the only part that differs by design, §3.3) — on
    window A (lost at its first row) and the real window (its time limit), each with its groups."""
    s = setup
    model = _with_module(s["base"])
    (window,) = s["windows"]
    stage_d = {**credit.rules(1337, 0), "draw": lambda place, member, d: landed_numbers(1337, 0, place, d)}
    answering = Answering({s["geometry"].code: airport_separation(s["geometry"])},
                          {s["geometry"].code: s["finals"][s["geometry"].code]}, s["words"].spec.step_s)
    for chosen in (_ahead(window), window):
        c_round = _round_c(s, model, [chosen], stage_c_rules(1337, 0))
        d_round = _round_c(s, model, [chosen], Rules(**stage_d), {"answering": answering})
        assert _round_digest(c_round) == _round_digest(d_round) and d_round.groups    # not vacuous: groups


# ---- D221: standard GRPO
def _sampled_multi(s, model, multi, parts, rules, draws=2, conflict_credit=False):
    return sampled_round(model, parts["start"], [multi], [5], _inputs(s, parts), split="train", draws=draws,
                         rules=rules, conflict_credit=conflict_credit)


def test_d221_stage_ds_draws_are_each_aircrafts_own_and_draw_0_its_first_sentences():
    draws = [credit.draw_numbers(1, 2, 3, m, d).random(5) for m in range(2) for d in range(3)]
    assert np.array_equal(draws[0], credit.first_numbers(1, 2, 3, 0).random(5))
    assert np.array_equal(draws[3], credit.first_numbers(1, 2, 3, 1).random(5))
    assert len({tuple(x) for x in draws}) == len(draws)
    assert not np.array_equal(credit.draw_numbers(1, 2, 3, 0, 1).random(5), credit.draw_numbers(1, 2, 4, 0, 1).random(5))


@pytest.mark.parametrize("joins", [(0, 8, 15), (0, 30, 60)])
def test_d221_a_grpo_round_draws_every_commanded_aircraft_again_and_gives_each_one_group(setup, joins):
    """D221 on a window of three commanded aircraft: each draw asks every aircraft its numbers of the draw, and draw 0's
    ends are the first; each aircraft one group (its place `varied`, its branch point its first predicted
    step), a sentence for each draw in which it said a row, with that draw's W (the sum) and its own event of that draw
    as its bound."""
    s = setup
    multi, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    fields = credit.rules(1337, 0)
    asked = []

    def draw(place, member, d):
        asked.append((place, member, d))
        return fields["draw"](place, member, d)

    model = _with_module(s["base"])
    found = _sampled_multi(s, model, multi, parts, Rules(**{**fields, "draw": draw}), draws=3)
    assert sorted(asked) == [(5, m, d) for m in range(3) for d in range(3)]
    assert found.spoken_again == [5] and found.differed == []
    expected = {m: [] for m in range(3)}
    for d in range(3):                                  # each draw alone, on its own numbers
        loop = loop_of(model)
        ends = loop.run([fields["draw"](5, m, d) for m in range(3)])
        if d == 0:
            assert [(r.outcome, r.reward, r.words.tolist()) for r in found.first] == [
                (r.outcome, r.reward, r.words.tolist()) for r in ends]
        start = loop.speaking.start
        for m in range(3):
            expected[m].append((sum(r.reward for r in ends), loop.end_step(m),
                                ends[m].words[:loop.end_step(m) - start].tolist()))     # its words to its event
    groups = {g.varied: g for g in found.groups}
    assert sorted(groups) == [0, 1, 2]
    for m, group in groups.items():
        assert group.window == 5 and group.branch == start
        assert [(x.reward, x.until, x.rows.targets[start:x.until].tolist()) for x in group.sentences] == expected[m]


def test_d221_an_aircraft_that_says_no_row_in_a_draw_has_no_sentence_there(setup, monkeypatch):
    """D221: a draw in which a commanded aircraft ends at its first predicted step (its `WindowLoop.end_step` the
    start; here made so for the third aircraft in every draw) gives it no sentence, so with fewer than two sentences it
    gives no group; the other aircraft's groups are as before."""
    from ts_transformer.campaign import window_loop

    s = setup
    multi, loop_of = _multi(s)
    parts = loop_of.parts
    rules = Rules(**credit.rules(1337, 0))
    model = _with_module(s["base"])
    before = _sampled_multi(s, model, multi, parts, rules, draws=2)
    own = window_loop.WindowLoop.end_step
    monkeypatch.setattr(window_loop.WindowLoop, "end_step",
                        lambda loop, b: int(loop.speaking.start) if int(loop.member_of[b]) == 2 else own(loop, b))
    after = _sampled_multi(s, model, multi, parts, rules, draws=2)
    assert sorted(g.varied for g in before.groups) == [0, 1, 2] and sorted(g.varied for g in after.groups) == [0, 1]
    for a, b in zip(before.groups[:2], after.groups):
        assert [(x.reward, x.until) for x in a.sentences] == [(x.reward, x.until) for x in b.sentences]


def test_d234_conflict_partners_are_the_commanded_aircraft_of_a_loss_in_any_draw_both_ways():
    """D234: an aircraft's conflict partners are the other commanded aircraft of a loss that it or the other answered
    for, in any draw; a recorded aircraft (a key not commanded) gives none; a draw of another size is refused."""
    keys = ["a", "b", "c", "d"]
    others = [[None, "a", None, None],                  # draw 0: b answers for a loss with a
              [None, None, "rec", None],                # draw 1: c answers for a loss with a recorded aircraft
              ["d", None, None, None]]                  # draw 2: a answers for a loss with d
    assert credit.conflict_partners(keys, others) == [frozenset({1, 3}), frozenset({0}), frozenset(), frozenset({0})]
    assert credit.conflict_partners(keys, [[None] * 4]) == [frozenset()] * 4
    with pytest.raises(ValueError, match="not the window's 4"):
        credit.conflict_partners(keys, [[None] * 3])


def test_d234_conflict_rewards_add_each_partners_own_reward_in_the_same_draw():
    """D234: each aircraft's reward in a draw is its own r plus its partners' r in that draw; an aircraft without a
    partner keeps its own r; the partners are the same in every draw."""
    rewards = np.array([[0.0, 1.0, 1.0],
                        [1.0, 1.0, 0.0],
                        [1.0, 0.9, 1.0]])
    partners = [frozenset({1}), frozenset({0}), frozenset()]
    assert credit.conflict_rewards(rewards, partners).tolist() == [[1.0, 2.0, 1.0], [1.0, 2.0, 1.0], [1.0, 0.9, 1.0]]
    with pytest.raises(ValueError, match="a partner set for each aircraft"):
        credit.conflict_rewards(rewards, partners[:2])


def _distinct_rewards(monkeypatch, current):
    """Each end's reward made 10 d + m + 1 (draw d from ``current``, the loop's member m), so that every draw and every
    aircraft has a reward of its own (the synthetic windows' aircraft all end with 0)."""
    from ts_transformer.campaign import window_loop

    run = window_loop.WindowLoop.run
    monkeypatch.setattr(window_loop.WindowLoop, "run", lambda loop, numbers: [
        replace(end, reward=10.0 * current["d"] + int(loop.member_of[b]) + 1) for b, end in enumerate(run(loop, numbers))])


def _r(d, m):
    return 10.0 * d + m + 1


@pytest.mark.parametrize("joins", [(0, 8, 15), (0, 30, 60)])
def test_d234_a_grpo_round_with_the_conflict_credit_gives_each_sentence_its_own_and_its_partners_reward(setup, joins,
                                                                                                       monkeypatch):
    """D234 on a window of three commanded aircraft (each end's reward made its own, `_distinct_rewards`): the
    partners are read from every draw's ends (the keys of the window's aircraft and, for each draw, the other aircraft
    of each one's loss), and each sentence takes its own r plus its partners' r in its draw in place of W; here
    aircraft 0 and 1 are made partners. The bounds and the words are those of the window credit; the record counts the
    groups with a partner."""
    s = setup
    multi, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    fields = credit.rules(1337, 0)
    current = {}

    def draw(place, member, d):
        current["d"] = d
        return fields["draw"](place, member, d)

    rules = Rules(**{**fields, "draw": draw})
    model = _with_module(s["base"])
    _distinct_rewards(monkeypatch, current)
    window = _sampled_multi(s, model, multi, parts, rules, draws=3)
    seen = []

    def partners(keys, others):
        seen.append((list(keys), [list(draw) for draw in others]))
        return [frozenset({1}), frozenset({0}), frozenset()]

    monkeypatch.setattr(credit, "conflict_partners", partners)
    found = _sampled_multi(s, model, multi, parts, rules, draws=3, conflict_credit=True)
    others = []
    for d in range(3):                                  # each draw alone, on its own numbers
        loop = loop_of(model)
        ends = loop.run([draw(5, m, d) for m in range(3)])
        others.append([r.other for r in ends])
        keys = [loop.records[b].key for b in range(3)]
    assert seen == [(keys, others)]
    assert found.partnered_groups == 2 and window.partnered_groups == 0
    assert len(window.groups) == len(found.groups) == 3
    for a, b in zip(window.groups, found.groups):
        assert a.varied == b.varied
        assert [x.reward for x in a.sentences] == [_r(d, 0) + _r(d, 1) + _r(d, 2) for d in range(3)]       # W
        own = [_r(d, b.varied) for d in range(3)]
        partner = [_r(d, 1 - b.varied) for d in range(3)] if b.varied < 2 else [0.0] * 3
        assert [x.reward for x in b.sentences] == [o + p for o, p in zip(own, partner)]
        assert [(x.until, x.rows.targets.tolist()) for x in a.sentences] == [
            (x.until, x.rows.targets.tolist()) for x in b.sentences]


def test_d234_a_sentence_takes_its_own_draws_rewards_and_a_silent_draw_still_pays_the_partner(setup, monkeypatch):
    """D234's draw alignment (each end's reward made its own, `_distinct_rewards`): aircraft 1 says no row in draw 0
    (its `WindowLoop.end_step` made the start there), so its group holds its sentences of draws 1 and 2 and each takes
    that draw's rewards; its own r of draw 0 still counts in its partner's (aircraft 0's) sentence of draw 0."""
    from ts_transformer.campaign import window_loop

    s = setup
    multi, loop_of = _multi(s)
    parts = loop_of.parts
    fields = credit.rules(1337, 0)
    current = {}

    def draw(place, member, d):
        current["d"] = d
        return fields["draw"](place, member, d)

    rules = Rules(**{**fields, "draw": draw})
    model = _with_module(s["base"])
    _distinct_rewards(monkeypatch, current)
    own_step = window_loop.WindowLoop.end_step
    monkeypatch.setattr(window_loop.WindowLoop, "end_step",
                        lambda loop, b: int(loop.speaking.start) if (int(loop.member_of[b]) == 1 and current["d"] == 0)
                        else own_step(loop, b))
    monkeypatch.setattr(credit, "conflict_partners", lambda keys, others: [frozenset({1}), frozenset({0}), frozenset()])
    found = _sampled_multi(s, model, multi, parts, rules, draws=3, conflict_credit=True)
    groups = {g.varied: g for g in found.groups}
    assert sorted(groups) == [0, 1, 2]
    assert [x.reward for x in groups[1].sentences] == [_r(d, 0) + _r(d, 1) for d in (1, 2)]
    assert [x.reward for x in groups[0].sentences] == [_r(d, 0) + _r(d, 1) for d in range(3)]
    assert [x.reward for x in groups[2].sentences] == [_r(d, 2) for d in range(3)]


def test_d236_the_points_are_the_depths_before_each_loss_after_the_first_predicted_step_and_their_numbers_their_own():
    """D236: a draw's points are each depth before each loss, after the first predicted step, once each and increasing;
    no loss gives no point. A copy's numbers are its own: not a draw's, and different for each draw, point and copy."""
    from ts_transformer.post.branches import Sentence

    assert credit.value_ticks([20, 30], [2, 8, 16], 10) == [12, 14, 18, 22, 28]
    assert credit.value_ticks([12], [2], 10) == [] and credit.value_ticks([], [2], 0) == []
    assert credit.value_ticks([20, 22], [2, 4], 0) == [16, 18, 20]
    drawn = [credit.value_numbers(1, 2, 3, 0, d, t, k).random(5) for d in range(2) for t in (4, 5) for k in range(2)]
    drawn += [credit.draw_numbers(1, 2, 3, 0, 1).random(5)]
    assert len({tuple(x) for x in drawn}) == len(drawn)
    with pytest.raises(ValueError, match="points increasing"):
        Sentence(None, None, [], 1.0, points=(2, 1), values=(0.0, 0.0))
    with pytest.raises(ValueError, match="a value each"):
        Sentence(None, None, [], 1.0, points=(1, 2), values=(0.0,))


def test_d236_a_sentence_with_points_takes_its_advantage_segment_by_segment_summing_to_its_grpo_advantage():
    """D236: before the earliest point that point's value less the group's mean, between two points the later value less
    the earlier, from the latest point on the reward less its value; one row of each segment sums to the reward less
    the mean (GRPO's advantage without points)."""
    from ts_transformer.post.branches import Segmented

    segmented = Segmented(0.5, (3, 6), (0.25, 1.0), 2.0)
    advantages = segmented.advantages(9)
    assert advantages.tolist() == [-0.25] * 3 + [0.75] * 3 + [1.0] * 3
    assert advantages[0] + advantages[3] + advantages[6] == pytest.approx(2.0 - 0.5)
    assert segmented.advantages(4).tolist() == [-0.25] * 3 + [0.75]


def _copy_reward(d, t, n, m):
    """A copy's end reward in the D236 tests: its draw d, point t, copy n and member m each move it."""
    return 100.0 + 1000.0 * d + t + 10.0 * n + m


@pytest.mark.parametrize(("joins", "later_points"), [((0, 8, 15), False), ((0, 20, 40), True)])
def test_d236_a_grpo_round_with_the_points_values_credits_each_sentence_by_its_points_copies(setup, joins, later_points,
                                                                                          monkeypatch):
    """D236 on a window of three commanded aircraft with the conflict credit (aircraft 0 and 1 made partners): after
    each draw the points are the depths before each loss (`credit.value_ticks`); at each point the window is copied K
    times, every commanded aircraft of each copy on its own numbers (`Values.numbers`); each sentence holds the points
    between its first said row and its event (its own rows), each valued by the mean over the copies of its own and its
    partners' copy rewards; its advantages in the loss's samples are `Segmented`'s. The draws' rewards and the record
    counts follow; no window differs. With joins 20 and 40 a later aircraft has points (``later_points``): its points
    are on its own rows."""
    from ts_transformer.campaign import window_loop
    from ts_transformer.campaign.point_values import Values
    from ts_transformer.post.branches import Segmented, samples

    s = setup
    multi, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    fields = credit.rules(1337, 0)
    current = {}

    def draw(place, member, d):
        current["d"] = d
        return fields["draw"](place, member, d)

    asked = []

    def numbers(place, member, d, tick, k):
        asked.append((place, member, d, tick, k))
        return credit.value_numbers(1337, 0, place, member, d, tick, k)

    finish, copy = window_loop.WindowLoop.finish, window_loop.WindowLoop.copy
    together = window_loop.WindowLoop.together
    # marks on the loops themselves (an id is reused once a loop is freed): a copy's tick, a joint loop's windows

    def copying_at(loop, windows, device=None):
        out = copy(loop, windows, device)
        out.copied_at = int(loop.speaking.t)            # each copy loop: the tick it was copied at
        return out

    def flown_together(parts, device, room, spent=None):
        out = together(parts, device, room, spent)
        if len(parts) == 1 and parts[0][0] is spent:    # a loop rebuilt as itself (`WindowLoop._leave_ended`)
            vars(out).update({mark: getattr(spent, mark) for mark in ("copied_at", "joined") if hasattr(spent, mark)})
            return out
        out.joined = [(loop.copied_at, n) for loop, windows in parts for n in windows]   # each window's tick and copy
        return out

    def finished(loop, sources):
        ends = finish(loop, sources)
        # a points' copy (made at a point, after the first predicted step) is flown in the joint loop only; a run is
        # flown on a copy of the batch's loop made before its first predicted step (this test's own draws on no copy)
        assert hasattr(loop, "joined") or getattr(loop, "copied_at", 0) <= int(loop.speaking.start)
        return [replace(end, reward=_copy_reward(current["d"], *loop.joined[int(loop.window_of[b])],
                                                 int(loop.member_of[b])) if hasattr(loop, "joined")
                        else _r(current["d"], int(loop.member_of[b])))
                for b, end in enumerate(ends)]

    monkeypatch.setattr(window_loop.WindowLoop, "copy", copying_at)
    monkeypatch.setattr(window_loop.WindowLoop, "together", staticmethod(flown_together))
    monkeypatch.setattr(window_loop.WindowLoop, "finish", finished)
    monkeypatch.setattr(credit, "conflict_partners", lambda keys, others: [frozenset({1}), frozenset({0}), frozenset()])
    rules = Rules(**{**fields, "draw": draw})
    model = _with_module(s["base"])
    found = sampled_round(model, parts["start"], [multi], [5], _inputs(s, parts), split="train", draws=3, rules=rules,
                          conflict_credit=True, values=Values((DELTA, 2 * DELTA), 2, numbers))
    partners = {0: [1], 1: [0], 2: []}
    expected, ticks_of, joined_points = {m: [] for m in range(3)}, [], []
    for d in range(3):                                  # each draw alone, on its own numbers
        loop = loop_of(model)
        ends = loop.run([draw(5, m, d) for m in range(3)])
        start = int(loop.speaking.start)
        ticks = credit.value_ticks([e.loss_step for e in ends if e.loss_step is not None], [1, 2], start)
        ticks_of.append(ticks)
        for m in range(3):
            if loop.end_step(m) <= start:
                continue
            join, first, end = int(loop.joins[m]), start + int(loop.speaking.given[m]), loop.end_step(m)
            mine = [t for t in ticks if first < t - join < end]
            value = [np.mean([_copy_reward(d, t, n, m) + sum(_copy_reward(d, t, n, p) for p in partners[m])
                              for n in range(2)]) for t in mine]
            expected[m].append((tuple(t - join for t in mine), value, _r(d, m) + sum(_r(d, p) for p in partners[m])))
            joined_points.append(bool(mine) and join > 0)
    assert sum(len(t) for t in ticks_of) > 0 and any(joined_points) == later_points
    assert sorted(asked) == sorted((5, m, d, t, k) for d in range(3) for t in ticks_of[d] for k in range(2)
                                   for m in range(3))
    assert (found.value_windows, found.value_points, found.value_copies, found.value_differed) == (
        sum(bool(t) for t in ticks_of), sum(len(t) for t in ticks_of), 2 * sum(len(t) for t in ticks_of), 0)
    groups = {g.varied: g for g in found.groups}
    assert found.valued_sentences == sum(bool(p) for m in expected for p, _, _ in expected[m]) > 0
    for m, group in groups.items():
        assert [(x.points, list(x.values), x.reward) for x in group.sentences] == [
            (p, pytest.approx(v), r) for p, v, r in expected[m]]
        batch = samples([group], CPU)
        mean = float(np.mean([x.reward for x in group.sentences]))
        for i, x in enumerate(group.sentences):
            rows = (Segmented(mean, x.points, x.values, x.reward).advantages(batch.advantage.shape[1]) if x.points
                    else np.full(batch.advantage.shape[1], x.reward - mean))
            assert np.allclose(batch.advantage[i].numpy(), rows * batch.counted[i].numpy())


def test_d236_a_window_whose_second_speaking_differs_keeps_no_point_and_is_counted(setup, monkeypatch):
    """D236's check: where D94's check finds a window's second speaking different from its draw, that draw's points are
    left out (no sentence holds one, no point or copy counted) and the draw is counted as differed."""
    from ts_transformer.campaign import point_values
    from ts_transformer.campaign.point_values import Values

    s = setup
    multi, loop_of = _multi(s)
    parts = loop_of.parts
    rules = Rules(**credit.rules(1337, 0))
    model = _with_module(s["base"])

    def sampled():
        return sampled_round(model, parts["start"], [multi], [5], _inputs(s, parts), split="train", draws=3,
                             rules=rules,
                             values=Values((DELTA, 2 * DELTA), 2, lambda *key: credit.value_numbers(1337, 0, *key)))

    kept = sampled()
    assert kept.value_windows > 0 and kept.valued_sentences > 0 and kept.value_differed == 0
    monkeypatch.setattr(point_values, "_differed", lambda first, second, again, last, places: [0])
    found = sampled()
    assert (found.value_windows, found.value_points, found.value_copies, found.valued_sentences) == (0, 0, 0, 0)
    assert found.value_differed == kept.value_windows
    assert not any(x.points for g in found.groups for x in g.sentences)
    assert [[x.reward for x in g.sentences] for g in found.groups] == [[x.reward for x in g.sentences]
                                                                        for g in kept.groups]


def test_d236_a_second_speaking_on_other_numbers_differs_and_its_points_are_left_out(setup):
    """D94's check in D236 (`point_values._differed`) on the real loop: where the second speaking draws other numbers
    than its draw (each call of the rules' draw a fresh stream), the words said before a point differ, so the draw is
    counted as differed and keeps no point; every draw with points is either kept or differed."""
    from ts_transformer.campaign.point_values import Values

    s = setup
    multi, loop_of = _multi(s)
    parts = loop_of.parts
    calls = []

    def draw(place, member, d):
        calls.append((place, member, d))
        return np.random.default_rng([1337, place, member, d, len(calls)])     # never the same stream twice

    found = sampled_round(_with_module(s["base"]), parts["start"], [multi], [5],
                          _inputs(s, parts), split="train",
                          draws=3,
                          rules=Rules(reward=lambda results: window_reward([r.reward for r in results]), draw=draw),
                          values=Values((DELTA, 2 * DELTA), 2, lambda *key: credit.value_numbers(1337, 0, *key)))
    assert found.value_differed > 0 and found.value_windows + found.value_differed <= 3
    if found.value_windows == 0:
        assert found.valued_sentences == 0 and not any(x.points for g in found.groups for x in g.sentences)


#: The largest difference of a float the draws flown together may give (`_same`): a loop of more rows runs the
#: prior and its executor in a larger batch, whose last bits differ; the positions drawn from the prior's float32
#: outputs differ by them (`support.POSITION_TOLERANCE`) and the states and inputs after them (measured 2026-12-06 on
#: `test_multi_joint`'s D239 draws: 1.5e-6 in the own inputs).
FLOAT_BOUND = POSITION_TOLERANCE


def _same(a, b, where="value", most=None):
    """Two values equal part by part: dataclasses and named tuples field by field, sequences and mappings item by item,
    integer and boolean arrays exactly, float arrays and tensors within `FLOAT_BOUND` (NaN where the other is NaN), floats
    exactly. ``most``: a one-item list that keeps the largest float difference seen."""
    import dataclasses

    import torch

    assert type(a) is type(b), where
    if isinstance(a, torch.Tensor):
        _same(a.detach().cpu().numpy(), b.detach().cpu().numpy(), where, most)
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype, where
        if a.dtype.kind == "f":
            assert (np.isnan(a) == np.isnan(b)).all(), where
            gap = float(np.nanmax(np.abs(a - b), initial=0.0))
            assert gap <= FLOAT_BOUND, (where, gap)
            if most is not None:
                most[0] = max(most[0], gap)
        else:
            assert np.array_equal(a, b), where
    elif dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            _same(getattr(a, f.name), getattr(b, f.name), f"{where}.{f.name}", most)
    elif isinstance(a, tuple) and hasattr(a, "_fields"):
        for name in a._fields:
            _same(getattr(a, name), getattr(b, name), f"{where}.{name}", most)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for k, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{k}]", most)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            _same(a[k], b[k], f"{where}[{k!r}]", most)
    else:
        assert a == b, where


@POINT_VALUES_TOLERANCE
@pytest.mark.parametrize("joins", [(0, 8, 15), (0, 30, 60)])
def test_grpo_draws_flown_together_are_the_draws_flown_one_loop_each(setup, joins):
    """``draws_together`` (`Context.draws_together`): the draws of standard GRPO flown 2 and 3 at a time in one loop
    (a remainder of 1 among 4 draws) say and fly what one loop a draw does — the same first ends, outcomes, groups (each
    sentence's words, records, reward, points and values; its floats within `FLOAT_BOUND`) — with the conflict credit and the points' values (D236), on
    windows of three commanded aircraft that join at different ticks."""
    from ts_transformer.campaign.point_values import Values

    s = setup
    multi, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    model = _with_module(s["base"])
    found = {}
    for together in (1, 2, 3):
        found[together] = sampled_round(
            model, parts["start"], [multi], [5], _inputs(s, parts), split="train", draws=4,
            rules=Rules(**credit.rules(1337, 0)), conflict_credit=True,
            values=Values((DELTA, 2 * DELTA), 2, lambda *key: credit.value_numbers(1337, 0, *key)),
            draws_together=together)
    alone = found[1]
    assert alone.value_points > 0 and alone.groups
    for together in (2, 3):
        other = found[together]
        assert [(e.outcome, e.reward, e.loss_step) for e in other.first] == [
            (e.outcome, e.reward, e.loss_step) for e in alone.first]
        assert (other.draw_outcomes, other.partnered_groups) == (alone.draw_outcomes, alone.partnered_groups)
        assert (other.value_windows, other.value_points, other.value_copies, other.value_differed,
                other.valued_sentences) == (alone.value_windows, alone.value_points, alone.value_copies,
                                            alone.value_differed, alone.valued_sentences)
        assert [[(x.reward, x.points, x.values) for x in g.sentences] for g in other.groups] == [
            [(x.reward, x.points, x.values) for x in g.sentences] for g in alone.groups]
        most = [0.0]
        _same(other.groups, alone.groups, "groups", most)          # every sentence's rows, records and tokens
        print(f"draws together {together}: largest float difference {most[0]:.2g}")


def test_grpo_draws_together_below_one_is_refused(setup):
    s = setup
    multi, loop_of = _multi(s)
    parts = loop_of.parts
    with pytest.raises(ValueError, match="draws together"):
        sampled_round(_with_module(s["base"]), parts["start"], [multi], [5], _inputs(s, parts), split="train",
                      draws=4, rules=Rules(**credit.rules(1337, 0)), draws_together=0)


def _two_windows(s):
    """A batch of two windows whose commanded flights interleave in the signals' order: window A the anchor (flight 0)
    and a copy joining 8 steps after it (flight 2), window B a copy of the anchor's path under its own key (flight 1)
    and a copy joining 15 steps after it (flight 3). Their loop's rows are in the flights' order, A, B, A, B, not window
    by window. Its parts as `_multi`'s ``loop_of.parts``."""
    from dataclasses import fields

    from executor.inputs import FlightInputs
    from ts_transformer.autopilot.start import Loop
    from traffic_windows.motion import NO_MOVE
    from traffic_windows.scene import Joined
    from ts_transformer.prior.speaker import MOST_GO_AROUNDS
    from ts_transformer.tests import test_start
    from ts_transformer.tests.test_post_window_multi import _utc_s, _utc_text

    (window,) = s["windows"]
    anchor = window.commanded
    joins = {0: 0, 1: 0, 2: 8, 3: 15}
    records = {k: anchor if k == 0 else anchor.shifted(step * DELTA, DELTA, key=f"{anchor.key}+c{k}")
               for k, step in joins.items()}
    _, _, observed0 = s["moved_loop"](NO_MOVE)
    flights = {k: {**s["flights"][0], "dataset_id": records[k].key,
                   "entry_time_utc": _utc_text(_utc_s(s["flights"][0]["entry_time_utc"]) + step * DELTA)}
               for k, step in joins.items()}
    sentences = {k: s["stored"] for k in joins}
    observed = {k: observed0[0] for k in joins}
    a = replace(window, joined=(Joined(records[2], 2),))
    b = replace(window, commanded=records[1], signal_index=1, joined=(Joined(records[3], 3),))
    one, _, _ = s["moved_loop"](NO_MOVE)
    inputs, limit = one.executor.inputs, float(one.executor.time_limit_s[0])

    def start(chosen):
        count = len(chosen)
        many = FlightInputs(**{f.name: getattr(inputs, f.name).expand(count, *getattr(inputs, f.name).shape[1:]).clone()
                               for f in fields(FlightInputs)})
        loop = Loop(many, [s["geometry"]] * count, ["A320"] * count, [limit] * count,
                    test_start._params(), s["words"], interval_s=DELTA, most_go_arounds=MOST_GO_AROUNDS, device=CPU,
                    join_ticks=np.array([joins[i] for i in chosen]))
        return loop, list(chosen), {i: observed[i] for i in chosen}

    return [a, b], dict(start=start, sentences=sentences, flights=flights)


@pytest.mark.xfail(strict=True, reason="notes/two_tier4_offset_stage_b_handover.zh.md §5, the D236 point values: "
                                      "a continuous p differs in its last bits with the batch size (it passed under the "
                                      "Kumaraswamy head by chance of the draws, 12-08)")
def test_grpo_draws_flown_together_keep_each_window_and_draw_in_a_batch_of_interleaved_windows(setup):
    """``draws_together`` on a batch of two windows whose rows interleave (`_two_windows`): 4 draws flown 3 at a time
    (a remainder of 1) say and fly what one loop a draw does — draw 0's ends in the batch's own row order, each window's
    groups with each draw's numbers — with the conflict credit and the points' values (D236)."""
    from ts_transformer.campaign.point_values import Values

    s = setup
    windows, parts = _two_windows(s)
    model = _with_module(s["base"])
    found = {}
    for together in (1, 3):
        found[together] = sampled_round(
            model, parts["start"], windows, [5, 6], _inputs(s, parts), split="train", draws=4,
            rules=Rules(**credit.rules(1337, 0)), conflict_credit=True,
            values=Values((DELTA, 2 * DELTA), 2, lambda *key: credit.value_numbers(1337, 0, *key)),
            draws_together=together)
    alone, other = found[1], found[3]
    assert len(alone.first) == 4 and {g.window for g in alone.groups} == {5, 6}
    assert alone.value_points > 0
    assert [(e.index, e.outcome, e.reward, e.loss_step) for e in other.first] == [
        (e.index, e.outcome, e.reward, e.loss_step) for e in alone.first]
    assert [e.index for e in alone.first] == [0, 1, 2, 3]              # the batch's own loop: the flights' order
    assert (other.draw_outcomes, other.partnered_groups) == (alone.draw_outcomes, alone.partnered_groups)
    assert (other.value_windows, other.value_points, other.value_copies, other.value_differed,
            other.valued_sentences) == (alone.value_windows, alone.value_points, alone.value_copies,
                                        alone.value_differed, alone.valued_sentences)
    _same(other.groups, alone.groups, "groups")


def test_d236_copies_flown_in_loops_of_bounded_rows_give_the_values_of_one_loop(setup):
    """``copy_rows`` (D239, `Context.copy_rows`): D236's copies held in the host's memory and flown in loops of at most
    that many rows (1: each point's copies alone; 12: three points of 4 rows together) give the same groups, points and
    values as all of a draw's copies in one loop, on the interleaved batch of `_two_windows`, with the draws flown
    together."""
    from ts_transformer.campaign.point_values import Values

    s = setup
    windows, parts = _two_windows(s)
    model = _with_module(s["base"])
    found = {}
    for rows in (None, 1, 12):
        found[rows] = sampled_round(
            model, parts["start"], windows, [5, 6], _inputs(s, parts), split="train", draws=4,
            rules=Rules(**credit.rules(1337, 0)), conflict_credit=True,
            values=Values((DELTA, 2 * DELTA), 2, lambda *key: credit.value_numbers(1337, 0, *key)), draws_together=2,
            copy_rows=rows)
    alone = found[None]
    assert alone.value_points > 1 and alone.valued_sentences > 0
    for rows in (1, 12):
        other = found[rows]
        assert (other.value_windows, other.value_points, other.value_copies, other.value_differed,
                other.valued_sentences) == (alone.value_windows, alone.value_points, alone.value_copies,
                                            alone.value_differed, alone.valued_sentences)
        _same(other.groups, alone.groups, "groups")


def test_the_copies_parts_are_consecutive_and_bounded():
    from ts_transformer.campaign.point_values import _parts

    assert _parts([3, 2, 4, 1], None) == [[0, 1, 2, 3]]
    assert _parts([3, 2, 4, 1], 5) == [[0, 1], [2, 3]]
    assert _parts([3, 2, 4, 1], 3) == [[0], [1], [2], [3]]          # a point of more rows than the bound: alone
    assert _parts([], 4) == []
