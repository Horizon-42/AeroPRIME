"""Stage C, C6: branch training (post-training §2 item 9, §8 C6; D37, D94) — on A26's one-flight synthetic artefact (the
fixture of `test_window_loop`)."""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from ts_transformer.autopilot.conformance import STATE_BOUND_M as EXECUTOR_BOUND_M
from ts_transformer.campaign import grpo_round
from ts_transformer.campaign.grpo_round import stage_c_rules
from ts_transformer.campaign.point_values import same_prefix
from traffic_windows.motion import Move
from ts_transformer.campaign.window_loop import LANDED, LOST_SEPARATION, LoopInputs
from vocabulary.words import COLUMNS
from ts_transformer.multi.spacing import LEADER, RECORD, window_wastes
from ts_transformer.post.branches import STATE_BOUND_M, Group, Sentence, first_numbers, landed_numbers, samples
from ts_transformer.post.edges import TOKEN_FEATURES
from ts_transformer.post.loss import passes
from traffic_windows.kind_names import INSERTED, INSERTED_SUFFIX
from traffic_windows.scene import MovedScene
from ts_transformer.post.traffic_attention import parameter_groups
from ts_transformer.tests.test_window_loop import CPU, DELTA, _window_loop, _with_module, setup  # noqa: F401


def _round(s, model, windows, continuations=3, round_=0, places=(0,), rules=None, waste_margin=0.0,
           waste_reference=RECORD, waste_cap=None, failed_extra_draws=0, **options):
    """Stage C's batch of ``windows`` by standard GRPO (D221), ``continuations`` draws a window."""
    return grpo_round.sampled_round(
        model, lambda flights: s["moved_loop"](Move.of(windows[0].start_move)), windows, list(places),
        LoopInputs(sentences={0: s["stored"]}, flights=s["flights"], geometries=s["geometries"], finals=s["finals"],
        words=s["words"], interval_s=DELTA, variant="full", edges_reference=s["reference"],
        faults={s["geometry"].code: {}}, device=CPU), split="train", draws=continuations,
        rules=stage_c_rules(1337, round_) if rules is None else rules, waste_margin=waste_margin,
        waste_reference=waste_reference, waste_cap=waste_cap, failed_extra_draws=failed_extra_draws, **options)


def _ahead(window):
    """The window with the flight itself inserted 8 s ahead (window A): lost at its first row flown."""
    own = window.scene.flights[0]
    key = own.key + INSERTED_SUFFIX
    return replace(window, kind=INSERTED, moved=((key, -8.0),),
                   scene=MovedScene(window.scene, added=(own.shifted(-8.0, DELTA, key=key),)))


def test_the_numbers():
    a, b = first_numbers(1, 2, 3).random(5), first_numbers(1, 2, 3).random(5)
    assert np.array_equal(a, b) and not np.array_equal(a, first_numbers(1, 2, 4).random(5))
    assert STATE_BOUND_M == EXECUTOR_BOUND_M                          # the mirror of the executor's bound


def test_a_continuation_with_the_first_sentences_numbers_says_and_flies_the_first_sentence(setup):
    """D94, D37 item 4: the state copied (`WindowLoop.copy`, as GRPO's draws together and D236's points copy it),
    continued with the first sentence's numbers."""
    s = setup
    model = _with_module(s["base"])
    first = _window_loop(s, model, s["windows"])
    (result,) = first.run([first_numbers(1337, 0, 0)])
    second = _window_loop(s, model, s["windows"])
    numbers = first_numbers(1337, 0, 0)
    while second.speaking.observing:
        second.observe()
    branch = second.speaking.start + 6
    while second.speaking.t < branch and second.speaking.alive.any():
        second.step(np.stack([numbers.random(len(COLUMNS))]))
    assert second.speaking.alive.all(), "the first sentence is longer than the branch point"
    (again,) = second.copy([0]).finish([copy.deepcopy(numbers)])
    assert np.array_equal(again.words, result.words) and again.outcome == result.outcome
    assert same_prefix(again.states, result.states, len(result.states), STATE_BOUND_M)
    assert second.speaking.t == branch                                 # the loop copied is unchanged


def test_the_executor_flies_the_same_states_with_and_without_gradients(setup):
    """D37 item 6."""
    s = setup
    model = _with_module(s["base"])
    out = []
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            (result,) = _window_loop(s, model, s["windows"]).run([first_numbers(1337, 0, 0)])
        out.append(result)
    assert np.array_equal(out[0].words, out[1].words) and np.array_equal(out[0].states, out[1].states)


def test_a_round_gives_a_group_of_each_windows_draws_and_their_samples(setup):
    s = setup
    model = _with_module(s["base"])
    round_ = _round(s, model, [_ahead(s["windows"][0])])
    (first,) = round_.first
    assert first.reward == 0.0 and round_.spoken_again == [0] and round_.differed == []
    start = s["stored"].rows.start
    (group,) = round_.groups
    assert group.branch == start and len(group.continuations) == 2
    assert np.array_equal(group.first.rows.targets[start:], first.words)
    # every sentence lost: no gradient — a group whose rewards are all the same gives no sample
    assert not group.informative
    # D280: each sentence's time to its loss, from the first predicted step to the step of the loss (a stage C window:
    # its aircraft joins at step 0), the same in every draw here, so no later-loss term
    assert first.outcome == LOST_SEPARATION and first.loss_step > start
    assert [x.lost_s for x in group.sentences] == [(first.loss_step - start) * DELTA] * 3
    assert group.late_advantages(0.01) is None
    with pytest.raises(ValueError, match="no informative group"):
        samples(round_.groups, CPU)
    # rewards that differ: the advantage, on the rows from the first predicted step only
    rewarded = replace(group, continuations=(replace(group.continuations[0], reward=1.0), group.continuations[1]))
    batch = samples([rewarded], CPU)
    assert batch.counted.shape[0] == 3
    assert (~batch.counted[:, :start]).all() and batch.counted[:, start].all()
    expected = torch.tensor([0.0, 1.0, 0.0]) - 1.0 / 3.0
    assert torch.allclose(batch.advantage[:, start], expected)
    assert (batch.advantage[~batch.counted] == 0).all()
    assert torch.equal(samples([rewarded], CPU, scale=0.25).advantage, batch.advantage * 0.25)    # D221: a group's weight
    # the samples go through the loss of C7
    optimizer = torch.optim.AdamW(parameter_groups(model, prior_lr=1e-4, traffic_lr=1e-3))
    data = batch.rows
    ((parts,),) = passes(model, s["base"], optimizer, [[([batch], data)]])
    assert torch.isfinite(parts.loss)


def test_a_windows_numbers_are_keyed_by_its_place_in_the_round(setup):
    """D94: a round's windows are flown in several batches; each draws by its place in the round, not in its batch."""
    s = setup
    model = _with_module(s["base"])
    drawn = []
    real = stage_c_rules(1337, 0)
    rules = replace(real, draw=lambda place, member, d: drawn.append(place) or real.draw(place, member, d))
    round_ = _round(s, model, [_ahead(s["windows"][0])], places=(7,), rules=rules)
    assert set(drawn) == {7} and round_.spoken_again == [7] and [g.window for g in round_.groups] == [7]
    with pytest.raises(ValueError, match="place in the round"):
        _round(s, model, [_ahead(s["windows"][0])], places=(7, 8))


def _three_sentences(seed=4):
    """Three sentences of `test_post_loss`'s words, every row from its first predicted step said, and a builder of a
    `Sentence` of one of them with a reward and a bound."""
    from ts_transformer.tests.test_post_loss import FIRST, LENGTH, WORDS, _base, _spoken, _trained
    from ts_transformer.tests.support import prior_sentence

    rng = np.random.default_rng(seed)
    rows = [prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(3)]
    _, permitted, _, _ = _spoken(_trained(_base()))
    tokens = [np.zeros((0, len(TOKEN_FEATURES)), dtype=np.float32)] * LENGTH

    def sentence(i, reward, until=None):
        return Sentence(rows[i], permitted.select([i]), tokens, reward, until)

    return FIRST, LENGTH, sentence


def test_an_aircraft_ended_at_its_first_predicted_step_before_a_row_flown_has_its_observed_rows():
    """Stage D's branch copy (MC6, 2026-10-09): in a loop of later joins there is no observe phase, so an aircraft the
    copy ends at its first predicted step has flown no row; its states are its observed rows, two-dimensional."""
    import numpy as np

    from ts_transformer.campaign.speaking_loop import SpeakingLoop

    loop = object.__new__(SpeakingLoop)
    loop.observed = np.arange(2 * 3 * 6, dtype=float).reshape(2, 3, 6)
    loop.start, loop.every, loop.given = 1, 3, np.zeros(2, dtype=np.int64)    # 3 observed rows, none given (D232)
    loop._flown = [[], [np.ones(6), np.ones(6) * 2]]
    loop.alive, loop.ended = np.array([False, False]), np.array([True, True])
    loop.left = {}                                        # neither has left the loop (S6)
    assert np.array_equal(loop.states(0), loop.observed[0])
    assert loop.states(1).shape == (5, 6) and np.array_equal(loop.states(1)[3:], [[1.0] * 6, [2.0] * 6])


# ---- D221: standard GRPO
def test_d221_a_grpo_round_speaks_each_window_from_its_start_and_gives_one_group_of_its_draws(setup):
    """D221 on the real window (its time limit): draw 0 the first sentence's numbers, draw d each window alone on P49's
    numbers of draw d; the window's group: its branch point the first predicted step,
    a sentence a draw in order with that draw's reward; every window spoken again, none differed; the outcomes of every
    draw counted."""
    s = setup
    model = _with_module(s["base"])
    (window,) = s["windows"]
    found = _round(s, model, [window], continuations=3)
    (first,) = found.first
    (reference,) = _window_loop(s, model, [window]).run([first_numbers(1337, 0, 0)])
    assert np.array_equal(first.words, reference.words) and first.outcome == reference.outcome
    assert found.spoken_again == [0] and found.differed == []
    (group,) = found.groups
    start = s["stored"].rows.start
    assert (group.window, group.varied, group.branch, len(group.sentences)) == (0, 0, start, 3)
    outcomes = []
    for d, sentence in enumerate(group.sentences):
        loop = _window_loop(s, model, [window])
        (alone,) = loop.run([landed_numbers(1337, 0, 0, d)])
        assert np.array_equal(sentence.rows.targets[start:], alone.words) and sentence.reward == alone.reward
        assert sentence.until is None                                   # stage C's: its rows end at its event
        assert sentence.reversals == alone.turns.heading_reversals + alone.turns.angle_reversals      # D260
        geometry = s["geometry"]
        assert [sentence.waste_s] == window_wastes(window, [alone.crossing if alone.outcome == LANDED else None],
                                                   loop.separations[geometry.code], geometry,
                                                   loop.speaking.loop.params.cycle_s, margin=0.0,
                                                   reference=RECORD, cap=None)                     # D277
        assert (sentence.waste_s is None) == (alone.outcome != LANDED)
        assert sentence.lost_s == ((loop.end_step(0) - loop.speaking.start) * window.scene.interval_s
                                   if alone.outcome == LOST_SEPARATION else None)                  # D280
        outcomes.append(alone.outcome)
    assert found.draw_outcomes == dict(Counter(outcomes))


def test_d221_a_grpo_groups_draws_take_their_reward_less_the_groups_mean_from_the_first_predicted_step(setup):
    """D221: the group's advantage is each draw's reward less the mean of its draws, on every row from the first
    predicted step (none before); its samples go through the loss of C7."""
    s = setup
    model = _with_module(s["base"])
    (window,) = s["windows"]
    rewards = iter([1.0, 0.0, 0.5])                                   # the window's reward of draws 0, 1, 2
    rules = replace(stage_c_rules(1337, 0), reward=lambda results: next(rewards))
    (group,) = _round(s, model, [window], continuations=3, rules=rules).groups
    assert [x.reward for x in group.sentences] == [1.0, 0.0, 0.5] and group.informative
    batch = samples([group], CPU)
    start = s["stored"].rows.start
    assert (~batch.counted[:, :start]).all() and batch.counted[:, start].all()
    assert torch.allclose(batch.advantage[:, start], torch.tensor([0.5, -0.5, 0.0]))
    optimizer = torch.optim.AdamW(parameter_groups(model, prior_lr=1e-4, traffic_lr=1e-3))
    ((parts,),) = passes(model, s["base"], optimizer, [[([batch], batch.rows)]])
    assert torch.isfinite(parts.loss)


def test_d260_a_tied_group_gives_its_reversals_less_their_mean_times_minus_the_weight_and_no_other_group_does():
    """D260: a group whose rewards are all the same and above 0 and whose sentences' reversals differ gives each
    sentence −β times its reversals less the group's mean, on every row from its branch point; a group whose rewards
    differ gives its advantage as before, the reversals left out; a group of rewards 0, of equal reversals or at β 0
    gives nothing; a tied sentence without its reversals is refused by name."""
    first_step, _, sentence = _three_sentences()

    def group(rewards, reversals):
        made = [replace(sentence(i, reward), reversals=count) for i, (reward, count) in enumerate(zip(rewards,
                                                                                                    reversals))]
        return Group(0, first_step, made[0], tuple(made[1:]))

    tied = group([0.9, 0.9, 0.9], [0, 2, 4])
    assert not tied.informative and np.allclose(tied.reversal_advantages(0.1), [0.2, 0.0, -0.2])
    batch = samples([tied], CPU, reversal_weight=0.1)
    assert (~batch.counted[:, :first_step]).all() and batch.counted[:, first_step].all()
    assert torch.allclose(batch.advantage[:, first_step], torch.tensor([0.2, 0.0, -0.2]))
    differ = group([1.0, 0.0, 0.5], [0, 2, 4])
    assert differ.reversal_advantages(0.1) is None
    assert torch.equal(samples([differ], CPU, reversal_weight=0.1).advantage, samples([differ], CPU).advantage)
    for none in (group([0.0, 0.0, 0.0], [0, 2, 4]), group([1.0, 1.0, 1.0], [2, 2, 2])):
        assert none.reversal_advantages(0.1) is None
        with pytest.raises(ValueError, match="no informative group"):
            samples([none], CPU, reversal_weight=0.1)
    with pytest.raises(ValueError, match="no informative group"):
        samples([tied], CPU)
    with pytest.raises(ValueError, match="without its reversals"):
        Group(0, first_step, sentence(0, 1.0), (sentence(1, 1.0),)).reversal_advantages(0.1)


def test_d277_a_tied_group_gives_its_wastes_less_their_mean_beside_its_reversals_and_no_other_group_does():
    """D277: a group whose rewards are all the same and above 0, whose aircraft landed in every sentence and whose
    wastes differ gives each sentence −β_w times its waste less the group's mean, added to D260's reversal term where
    that applies too; a group whose rewards differ, of rewards 0, with a sentence not landed, of equal wastes or at β_w 0
    gives no waste term."""
    first_step, _, sentence = _three_sentences()

    def group(rewards, wastes, reversals=(0, 0, 0)):
        made = [replace(sentence(i, reward), waste_s=waste, reversals=count)
                for i, (reward, waste, count) in enumerate(zip(rewards, wastes, reversals))]
        return Group(0, first_step, made[0], tuple(made[1:]))

    tied = group([1.0, 1.0, 1.0], [0.0, 30.0, 60.0])
    assert np.allclose(tied.waste_advantages(0.01), [0.3, 0.0, -0.3])
    assert tied.tied_advantages(0.0, 0.0) is None and tied.tied_advantages(0.1, 0.0) is None  # equal reversals
    batch = samples([tied], CPU, waste_weight=0.01)
    assert torch.allclose(batch.advantage[:, first_step], torch.tensor([0.3, 0.0, -0.3]))
    both = group([0.9, 0.9, 0.9], [0.0, 30.0, 60.0], reversals=(0, 2, 4))
    assert np.allclose(both.tied_advantages(0.1, 0.01), [0.5, 0.0, -0.5])
    assert torch.allclose(samples([both], CPU, reversal_weight=0.1, waste_weight=0.01).advantage[:, first_step],
                          torch.tensor([0.5, 0.0, -0.5]))
    assert np.allclose(both.tied_advantages(0.1, 0.0), [0.2, 0.0, -0.2])        # D260 alone, as before
    differ = group([1.0, 0.0, 0.5], [0.0, None, 60.0])
    assert differ.waste_advantages(0.01) is None
    assert torch.equal(samples([differ], CPU, waste_weight=0.01).advantage, samples([differ], CPU).advantage)
    for none in (group([0.0, 0.0, 0.0], [0.0, 30.0, 60.0]), group([1.0, 1.0, 1.0], [0.0, None, 60.0]),
                 group([1.0, 1.0, 1.0], [5.0, 5.0, 5.0])):
        assert none.waste_advantages(0.01) is None
        with pytest.raises(ValueError, match="no informative group"):
            samples([none], CPU, waste_weight=0.01)
    with pytest.raises(ValueError, match="no informative group"):
        samples([tied], CPU)


def test_d282_d298_the_round_reads_each_wastes_with_its_margin_its_reference_and_its_cap(setup, monkeypatch):
    """D282, D298: `sampled_round`'s ``waste_margin``, ``waste_reference`` and ``waste_cap`` are the margin, the
    reference and the cap of every window's wastes it reads (`multi.spacing`); the reference defaults to the record
    (D277), the cap to none."""
    s = setup
    seen = []
    real = grpo_round.window_wastes
    monkeypatch.setattr(grpo_round, "window_wastes",
                        lambda *args, margin, reference, cap: seen.append((margin, reference, cap)) or real(
                            *args, margin=margin, reference=reference, cap=cap))
    _round(s, _with_module(s["base"]), [_ahead(s["windows"][0])], waste_margin=0.2)
    assert seen and set(seen) == {(0.2, RECORD, None)}
    seen.clear()
    _round(s, _with_module(s["base"]), [_ahead(s["windows"][0])], waste_margin=0.2, waste_reference=LEADER,
           waste_cap=1.0)
    assert seen and set(seen) == {(0.2, LEADER, 1.0)}


def test_d290_a_window_failed_in_every_draw_is_drawn_again_on_the_next_draws_numbers_once(setup, monkeypatch):
    """D290: window A (lost at its first row flown) fails in each of its 3 draws, so it is drawn 2 more times, draws 3
    and 4 on their own numbers (P49's of draw d), its group then of 5 sentences; still failed, it is not drawn again.
    A window whose aircraft lands in a draw is not drawn again; one failed in its draws that lands in an added draw is
    counted rescued. Refused: a negative count, or one with the points' values."""
    s = setup
    model = _with_module(s["base"])
    ahead = _ahead(s["windows"][0])
    found = _round(s, model, [ahead], continuations=3, failed_extra_draws=2)
    (group,) = found.groups
    assert len(group.sentences) == 5 and all(x.reward == 0.0 for x in group.sentences)
    assert (found.extra_windows, found.failed_aircraft, found.rescued_aircraft) == (1, 1, 0)
    for d in (3, 4):
        (alone,) = _window_loop(s, model, [ahead]).run([landed_numbers(1337, 0, 0, d)])
        start = s["stored"].rows.start
        assert np.array_equal(group.sentences[d].rows.targets[start:], alone.words)
    assert sum(found.draw_outcomes.values()) == 3 and sum(found.extra_outcomes.values()) == 2   # apart
    (window,) = s["windows"]
    real, rewards = grpo_round.WindowLoop.run, []

    def given(loop, numbers):                                             # each run's own reward as given, in order
        return [replace(e, reward=rewards.pop(0)) for e in real(loop, numbers)]

    monkeypatch.setattr(grpo_round.WindowLoop, "run", given)
    rewards[:] = [0.0, 1.0, 0.0]
    landed = _round(s, model, [window], continuations=3, failed_extra_draws=2)
    assert len(landed.groups[0].sentences) == 3 and landed.extra_windows == 0 and not rewards
    rewards[:] = [0.0, 0.0, 0.0, 0.0, 1.0]
    rescued = _round(s, model, [window], continuations=3, failed_extra_draws=2)
    assert len(rescued.groups[0].sentences) == 5 and not rewards
    assert (rescued.extra_windows, rescued.failed_aircraft, rescued.rescued_aircraft) == (1, 1, 1)
    with pytest.raises(ValueError, match="draws added to a failed window"):
        _round(s, model, [window], failed_extra_draws=-1)


def test_d280_a_failed_group_gives_its_times_to_the_loss_less_their_mean_and_no_other_group_does():
    """D280: a group whose rewards are all 0, whose aircraft lost separation in every sentence and whose times to the
    loss differ gives each sentence +λ_late times its time less the group's mean (a later loss is better); a group above
    0, whose rewards differ, with a sentence that did not lose separation, of equal times or at λ_late 0 gives none."""
    first_step, _, sentence = _three_sentences()

    def group(rewards, times, wastes=(None, None, None), reversals=(0, 0, 0)):
        made = [replace(sentence(i, reward), lost_s=time, waste_s=waste, reversals=count)
                for i, (reward, time, waste, count) in enumerate(zip(rewards, times, wastes, reversals))]
        return Group(0, first_step, made[0], tuple(made[1:]))

    failed = group([0.0, 0.0, 0.0], [40.0, 60.0, 80.0], reversals=(0, 2, 4))
    assert np.allclose(failed.late_advantages(0.01), [-0.2, 0.0, 0.2])
    assert failed.tied_advantages(0.1, 0.01) is None                    # D260 and D277 stay with groups above 0
    assert np.allclose(failed.tied_advantages(0.1, 0.01, 0.01), [-0.2, 0.0, 0.2])
    assert torch.allclose(samples([failed], CPU, late_weight=0.01).advantage[:, first_step],
                          torch.tensor([-0.2, 0.0, 0.2]))
    landed = group([1.0, 1.0, 1.0], [None, None, None], wastes=(0.0, 30.0, 60.0))
    assert landed.late_advantages(0.01) is None
    assert torch.equal(samples([landed], CPU, waste_weight=0.01, late_weight=0.01).advantage,
                       samples([landed], CPU, waste_weight=0.01).advantage)
    differ = group([1.0, 0.0, 0.0], [None, 60.0, 80.0])
    assert differ.late_advantages(0.01) is None
    assert torch.equal(samples([differ], CPU, late_weight=0.01).advantage, samples([differ], CPU).advantage)
    for none in (group([0.0, 0.0, 0.0], [40.0, None, 80.0]), group([0.0, 0.0, 0.0], [60.0, 60.0, 60.0])):
        assert none.late_advantages(0.01) is None
        with pytest.raises(ValueError, match="no informative group"):
            samples([none], CPU, late_weight=0.01)
    with pytest.raises(ValueError, match="no informative group"):
        samples([failed], CPU)


def test_d301_a_tied_group_gives_its_shortfalls_less_their_mean_times_minus_the_weight_and_no_other_group_does():
    """D301: a group whose rewards are all the same, whose sentences each hold a margin shortfall and all ended by a
    landing or all by a loss of separation (with the conflict credit at any reward), and whose shortfalls differ gives
    each sentence −λ_m times its shortfall less the group's mean (a smaller shortfall is better), added to the group's
    other terms; a group whose rewards differ, a group with a sentence that holds no shortfall, a group where some
    sentences lost separation and others did not, of equal shortfalls or at λ_m 0 gives none."""
    first_step, _, sentence = _three_sentences()

    def group(rewards, shortfalls, times=(None, None, None)):
        made = [replace(sentence(i, reward), shortfall=shortfall, lost_s=time, reversals=0)
                for i, (reward, shortfall, time) in enumerate(zip(rewards, shortfalls, times))]
        return Group(0, first_step, made[0], tuple(made[1:]))

    for rewards, times in (([0.0, 0.0, 0.0], (50.0, 50.0, 50.0)), ([1.0, 1.0, 1.0], (None, None, None)),
                           ([1.0, 1.0, 1.0], (50.0, 50.0, 50.0))):       # lost in every draw, its partner landed
        tied = group(rewards, [10.0, 40.0, 70.0], times)
        assert np.allclose(tied.shortfall_advantages(0.01), [0.3, 0.0, -0.3])
        assert tied.tied_advantages(0.1, 0.01, 0.01) is None                # the other terms have nothing to read
        assert np.allclose(tied.tied_advantages(0.0, 0.0, 0.0, 0.01), [0.3, 0.0, -0.3])
        assert torch.allclose(samples([tied], CPU, shortfall_weight=0.01).advantage[:, first_step],
                              torch.tensor([0.3, 0.0, -0.3]))
        with pytest.raises(ValueError, match="no informative group"):
            samples([tied], CPU)
    both = group([0.0, 0.0, 0.0], [10.0, 40.0, 70.0], times=(80.0, 60.0, 40.0))     # with the later-loss term (D280)
    assert np.allclose(both.tied_advantages(0.0, 0.0, 0.01, 0.01), [0.2 + 0.3, 0.0, -0.2 - 0.3])
    differ = group([1.0, 0.0, 0.0], [10.0, 40.0, 70.0])
    assert differ.shortfall_advantages(0.01) is None
    assert torch.equal(samples([differ], CPU, shortfall_weight=0.01).advantage, samples([differ], CPU).advantage)
    lost = (50.0, 50.0, 50.0)
    for none in (group([0.0, 0.0, 0.0], [10.0, None, 70.0], lost), group([1.0, 1.0, 1.0], [40.0, 40.0, 40.0]),
                 group([1.0, 1.0, 1.0], [10.0, 40.0, 70.0], (50.0, None, None))):   # lost once, tied by its partner
        assert none.shortfall_advantages(0.01) is None
        with pytest.raises(ValueError, match="no informative group"):
            samples([none], CPU, shortfall_weight=0.01)


def test_d301_d302_a_round_gives_each_sentence_its_shortfall_and_names_its_windows_that_did_not_land(
        setup, monkeypatch):
    """D301: with the loop's ``shortfall_margin`` each sentence of a group holds its aircraft's shortfall of its run
    (None without it), flown together or one run a loop. D302: the round names the places of its windows with a
    commanded aircraft that did not land in one of its draws; a window that landed in each is not named."""
    s = setup
    model = _with_module(s["base"])
    ahead = _ahead(s["windows"][0])
    plain = _round(s, model, [ahead], places=(5,))
    assert [x.shortfall for x in plain.groups[0].sentences] == [None] * 3 and plain.unlanded == [5]
    counted = _round(s, model, [ahead], places=(5,), loop_options={"shortfall_margin": 0.2})
    shortfalls = [x.shortfall for x in counted.groups[0].sentences]
    assert all(x > 1.2 * DELTA for x in shortfalls) and counted.unlanded == [5]
    together = _round(s, model, [ahead], places=(5,), loop_options={"shortfall_margin": 0.2}, draws_together=3)
    assert [x.shortfall for x in together.groups[0].sentences] == pytest.approx(shortfalls)
    real, rewards = grpo_round.WindowLoop.run, []
    with monkeypatch.context() as patch:                 # an aircraft that ended by another failure holds no shortfall
        patch.setattr(grpo_round.WindowLoop, "run", lambda loop, numbers: [
            replace(e, outcome="landing_failed") for e in real(loop, numbers)])
        other = _round(s, model, [ahead], places=(5,), loop_options={"shortfall_margin": 0.2})
        assert [x.shortfall for x in other.groups[0].sentences] == [None] * 3
        patch.setattr(grpo_round.WindowLoop, "run", lambda loop, numbers: [                # one that landed holds it
            replace(e, outcome=grpo_round.LANDED) for e in real(loop, numbers)])
        landed = _round(s, model, [ahead], places=(5,), loop_options={"shortfall_margin": 0.2})
        assert [x.shortfall for x in landed.groups[0].sentences] == pytest.approx(shortfalls)
    (window,) = s["windows"]

    def given(loop, numbers):                                             # each run's own reward as given, in order
        return [replace(e, reward=rewards.pop(0)) for e in real(loop, numbers)]

    monkeypatch.setattr(grpo_round.WindowLoop, "run", given)
    rewards[:] = [1.0, 1.0, 0.9]
    assert _round(s, model, [window], places=(5,)).unlanded == []
    rewards[:] = [1.0, 0.0, 1.0]
    assert _round(s, model, [window], places=(5,)).unlanded == [5]


def test_d221_draw_0_takes_the_first_sentences_numbers_and_fewer_than_two_draws_are_refused(setup):
    rules = stage_c_rules(1337, 2)
    assert np.array_equal(rules.draw(3, 0, 0).random(5), first_numbers(1337, 2, 3).random(5))
    assert not np.array_equal(rules.draw(3, 0, 1).random(5), rules.draw(3, 0, 2).random(5))
    assert not np.array_equal(rules.draw(3, 0, 1).random(5), rules.draw(4, 0, 1).random(5))
    with pytest.raises(ValueError, match="at least two"):
        _round(setup, None, setup["windows"], continuations=1)
