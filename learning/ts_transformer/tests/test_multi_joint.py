"""Stage D, MC8: version 2 (multi-aircraft control §6.4; D153, D212) — the module beside the traffic attention that reads
the other commanded aircraft of a window at the same tick (`multi/joint.py`), the window loop's window input, the
sentences of a loop placed on a window's ticks (`prior.batch.collate(…, starts=)`) and the window samples of the loss
(`post.branches.samples`, `post.loss`) — on the synthetic window of three commanded aircraft of stage D's loop tests."""

from __future__ import annotations

import copy as copying
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from vocabulary.words import COLUMNS
from ts_transformer.multi.joint import JointAttention, JointConfig, add_joint_attention, joint_modules
from ts_transformer.post.branches import Group, Placed, Sentence, samples
from ts_transformer.post.edges import TOKEN_FEATURES
from ts_transformer.post.loss import PieceMemory, Samples, base_log_probability
from ts_transformer.post.traffic_attention import Traffic, parameter_groups, traffic_of
from ts_transformer.tests.support import FLOWN_TOLERANCE_M
from ts_transformer.prior.batch import collate
from ts_transformer.prior.speaker import NUMBERS_PER_ROW, SAID
from ts_transformer.prior.train import masked_log_probability
from ts_transformer.tests.test_window_loop import CPU, _with_module, setup  # noqa: F401
from ts_transformer.tests.test_post_window_multi import JOINS, _inputs, _multi, _numbers

TICKS = 40


def _version_2(base, joint_weights: bool):
    """Stage C's model (the traffic attention with weights) and, beside it, version 2's module: at zero, or with
    weights of its own (``joint_weights``); no token part (D265)."""
    model = _with_module(base)
    add_joint_attention(model, JointConfig(heads=4))
    if joint_weights:
        generator = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for module in joint_modules(model):
                for p in module.parameters():
                    p.copy_(torch.randn(p.shape, generator=generator) * 0.3)
    return model.eval()


def _options(s):
    """Version 2's options of the window loop (`multi_draw.loop_options`): its window input, no token part (D265)."""
    return dict(joint=True)


#: the tick at which `_flown` ends the first aircraft (``ended``), the others flown on: the anchor ended while the
#: second is said and before the third joins
ENDED_AT = JOINS[1] + 2


def _flown(loop, numbers, until=TICKS, extras=None, ended=False):
    """Step ``loop`` to tick ``until`` (or its end), each row said with its own numbers; ``extras``: each tick's input
    of the added modules (and the rows joined and flown before it), kept; ``ended``: the first aircraft ended at tick
    `ENDED_AT` (as a loss of separation ends it), the others flown on."""
    step = loop.speaking.step

    def kept(numbers_, caller=None, extra=None, column_masks=None):
        if extras is not None:
            extras.append((loop.speaking.t, extra, loop.speaking.joined().copy(), loop.speaking.alive.copy()))
        return step(numbers_, caller, extra, column_masks=column_masks)

    loop.speaking.step = kept
    while loop.speaking.alive.any() and loop.speaking.t < until:
        if ended and loop.speaking.t == ENDED_AT:
            assert loop.speaking.alive.all()
            loop.speaking.end(np.arange(len(loop.order)) == 0)
        roles = loop.speaking.roles()
        loop.step(np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)]))
    return loop


def _window_group(loop, b, joins=JOINS):
    """A group of two window samples of row ``b`` of ``loop`` (its sentence and its window's other sentences, each at
    its join tick), rewards 1 and 0: every row of ``b`` from its first predicted step counted."""
    made = dict(zip(range(len(loop.order)), loop.samples("train")))
    others = tuple(Placed(*made[c], joins[c]) for c in range(len(loop.order)) if c != b)
    one = Sentence(*made[b], 1.0, window=others, join=joins[b])
    return Group(0, loop.speaking.start, one, (Sentence(*made[b], 0.0, window=others, join=joins[b]),))


# ---- the sentences of a loop on a window's ticks (prior §7 item 4)
def _identical(a, b):
    """Two tensors equal value by value, NaN where the other is NaN (a position not said)."""
    return a.shape == b.shape and bool(((a == b) | (a.isnan() & b.isnan()) if a.is_floating_point() else a == b).all())


def test_sentences_placed_at_their_starts_are_the_batch_moved_and_without_starts_todays(setup):
    """D212 (3): no starts, or every start 0, is today's batch bit for bit; with starts each sentence's rows are its own
    from its start, the rows before it not present and not asked, its first predicted step moved with it."""
    s = setup
    _, loop_of = _multi(s)
    loop = _flown(loop_of(_with_module(s["base"])), _numbers(len(JOINS)))
    sentences = loop.speaking.sentences("train")
    today = collate(sentences, CPU)
    for same in (collate(sentences, CPU, None), collate(sentences, CPU, [0] * len(JOINS))):
        assert all(_identical(a, b) for a, b in zip(today, same))
    placed = collate(sentences, CPU, list(JOINS))
    for b, (j, sentence) in enumerate(zip(JOINS, sentences)):
        n = sentence.rows
        for name, value in zip(today._fields, today):
            if name != "valid":
                assert _identical(getattr(placed, name)[b, j:j + n], value[b, :n]), name
        assert not placed.present[b, :j].any() and not placed.asked[b, :j].any() and not placed.first[b, :j].any()
        assert not placed.present[b, j + n:].any()
    with pytest.raises(ValueError, match="a start of 0 or more"):
        collate(sentences, CPU, [0, -1, 0])


# ---- the module and its input
def test_the_module_reads_only_the_keys_of_its_own_window_never_itself():
    """D153, D212 (1): a row's output moves with a key row of its window, not with a row of its window that is no key,
    another window's row or itself; a row without a key, and a batch without windows, add zero."""
    torch.manual_seed(0)
    module = JointAttention(16, JointConfig(heads=4))
    with torch.no_grad():
        module.out.weight.normal_()
    x = torch.randn(5, 3, 16)
    windows = torch.tensor([[0, 1, 2], [3, 4, -1]])
    key = torch.ones(5, 3, dtype=torch.bool)
    key[2, 1] = False                                       # row 2 is no key at tick 1
    extra = Traffic(torch.zeros(5, 3, 1, len(TOKEN_FEATURES)), torch.zeros(5, 3, 1, dtype=torch.bool),
                    windows, key)
    with torch.no_grad():
        out = module(x, extra)
        for row, tick, moves in ((2, 1, False), (2, 0, True), (3, 1, False), (0, 1, False)):
            moved = x.clone()
            moved[row, tick] += torch.randn(16)               # not a shift of every feature (the norm drops it)
            changed = (module(moved, extra)[0, tick] - out[0, tick]).abs().max() > 1e-6
            assert bool(changed) == moves, (row, tick)
        alone = key.clone()
        alone[[1, 2]] = False                                  # row 0's window has no other key
        assert torch.equal(module(x, Traffic(extra.tokens, extra.present, windows, alone))[0],
                           torch.zeros(3, 16))
        assert torch.equal(module(x, Traffic(extra.tokens, extra.present)), torch.zeros_like(x))
        assert torch.equal(module(x, None), torch.zeros_like(x))


def test_the_modules_parameters_learn_with_the_traffic_modules(setup):
    """D212 (4): the module's parameters are in the traffic group of `parameter_groups`, every parameter in one group."""
    model = _version_2(setup["base"], joint_weights=False)
    groups = {g["name"]: {id(p) for p in g["params"]} for g in parameter_groups(model, 1e-5, 1e-4)}
    joint = {id(p) for m in joint_modules(model) for p in m.parameters()}
    assert joint and joint <= groups["traffic"] and not joint & groups["prior"]
    assert len(groups["prior"]) + len(groups["traffic"]) == len({id(p) for p in model.parameters()})


@pytest.mark.parametrize("ended", [False, True])
def test_the_window_input_holds_each_window_and_as_keys_its_rows_joined_and_not_ended(setup, ended):
    """D212 (1), (2): at every tick the loop's window input holds the window's rows the speaker holds and, as keys, the
    rows joined and still flown — never an absent one, never one ended (its later rows are not its sentence's): with
    the first aircraft ended at `ENDED_AT`, the others flown on."""
    s = setup
    _, loop_of = _multi(s)
    extras = []
    loop = _flown(loop_of(_version_2(s["base"], joint_weights=False), **_options(s)), _numbers(len(JOINS)),
                  extras=extras, ended=ended)
    absent = gone = 0
    for t, extra, joined, alive in extras:
        assert extra.windows.tolist() == [[0, 1, 2]]
        assert extra.key[:, 0].tolist() == list(joined & alive), t
        absent += int((~joined).sum())
        gone += int((joined & ~alive).any() and (joined & alive).any())
    assert absent and len(extras) > JOINS[-1] and loop.speaking.t > JOINS[-1]
    assert bool(gone) == ended                          # an ended aircraft beside one flown on: not vacuous
    seen = []
    _flown(loop_of(_with_module(s["base"])), _numbers(len(JOINS)), extras=seen)
    assert seen and all(extra.windows is None for _, extra, _, _ in seen)


def test_with_the_module_at_zero_the_loop_says_its_starts_words(setup):
    """MC8: version 2's module starts at zero, so with it and its window input the loop says and flies, aircraft by
    aircraft, what its start (stage C's model, no token part, D265) says and flies, bit for bit."""
    s = setup
    _, loop_of = _multi(s)
    one = _with_module(s["base"])
    two = copying.deepcopy(one)
    add_joint_attention(two, JointConfig(heads=4))
    a = loop_of(one.eval()).run(_numbers(len(JOINS)))
    b = loop_of(two.eval(), **_options(s)).run(_numbers(len(JOINS)))
    for x, y in zip(a, b):
        assert np.array_equal(x.words, y.words)
        assert np.allclose(x.states, y.states, rtol=0.0, atol=FLOWN_TOLERANCE_M)          # §6.4: positions float
        assert (x.outcome, x.reward, x.loss_step, x.other) == (y.outcome, y.reward, y.loss_step, y.other)


def test_without_the_cache_the_loop_says_and_flies_what_it_does_with_it(setup):
    """D304: version 2's loop (the traffic and joint modules with weights, the window input) whose speaker keeps no
    cache — the model on every row again at each row, the traffic input of the rows joined (`Traffic.along_rows`) —
    says and flies, aircraft by aircraft, what it does with the cache, from probabilities equal to the float
    tolerance."""
    s = setup
    _, loop_of = _multi(s)
    model = _version_2(s["base"], joint_weights=True)
    cached = loop_of(model, **_options(s)).run(_numbers(len(JOINS)))
    uncached = loop_of(model, **_options(s), cache=False).run(_numbers(len(JOINS)))
    for x, y in zip(cached, uncached):
        assert np.array_equal(x.words, y.words)
        assert np.allclose(x.states, y.states, rtol=0.0, atol=FLOWN_TOLERANCE_M)          # §6.4: positions float
        assert (x.outcome, x.reward, x.loss_step, x.other) == (y.outcome, y.reward, y.loss_step, y.other)
        np.testing.assert_allclose(y.word_probability, x.word_probability, rtol=1e-5)


@pytest.mark.parametrize("ended", [False, True])
def test_a_window_samples_log_probability_is_the_speakers(setup, ended):
    """MC8: a window sample (every sentence of the window at its join tick, its window input) gives each aircraft's
    words said the probability the speaker drew them from, within the float tolerance of post-training §6.4 — with the
    module's weights not at zero, so that the aircraft read one another (the same rows without the window read
    otherwise); also with the first aircraft ended while the others are flown on (it is no key after its end in the
    speaker's loop and in the sample)."""
    s = setup
    _, loop_of = _multi(s)
    model = _version_2(s["base"], joint_weights=True)
    loop = _flown(loop_of(model, **_options(s)), _numbers(len(JOINS)), until=10 ** 6, ended=ended)
    assert not ended or loop.speaking.start + len(loop.speaking.said(0)) == ENDED_AT
    speaker = loop.speaking.speaker
    said_rows = np.stack(speaker.said_rows, axis=1)                                  # [B, rows]
    # each word's log-probability as drawn: the classes', then the position parts' (`prior.train.DRAWN_TERMS`)
    drawn = np.concatenate((np.log(np.stack(speaker.drawn_probability, axis=1)),
                            np.stack(speaker.drawn_position_log_p, axis=1)), axis=2)
    read_apart = 0
    for b in range(len(JOINS)):
        words = len(loop.speaking.said(b))
        expected = drawn[b][said_rows[b]][:words]                                   # its sentence's rows said
        window = samples([_window_group(loop, b)], CPU)
        with torch.no_grad():
            log_p = masked_log_probability(model, window.rows, window.permitted, window.traffic)
        owner = window.counted[0]
        assert int(owner.sum()) == words and len(expected) == words
        ratio = np.exp(log_p[0][owner].numpy() - expected)
        assert np.abs(ratio - 1.0).max() < 1e-5, b
        alone = Traffic(window.traffic.tokens, window.traffic.present)
        with torch.no_grad():
            apart = masked_log_probability(model, window.rows, window.permitted, alone)
        read_apart += int((apart[0][owner] - log_p[0][owner]).abs().max() > 1e-4)
    assert read_apart                                    # not vacuous: the module changes what they say


def test_no_aircraft_reads_a_word_said_to_another_in_its_own_tick(setup):
    """D148, D153: the aircraft of a tick are said in one call and read one another's rows before their words, so other
    words drawn for one aircraft at a tick leave every other aircraft's probabilities at that tick (and before) as
    they were."""
    s = setup
    _, loop_of = _multi(s)
    model = _version_2(s["base"], joint_weights=True)
    c, tick = 2, JOINS[2] + 4                     # the last aircraft at its first predicted step: every column said
    runs = []
    for shifted in (False, True):
        numbers = _numbers(len(JOINS))
        loop = loop_of(model, **_options(s))
        while loop.speaking.alive.any() and loop.speaking.t <= tick:
            roles = loop.speaking.roles()
            row = np.stack([n.random(NUMBERS_PER_ROW) if r == SAID else np.zeros(NUMBERS_PER_ROW)
                            for n, r in zip(numbers, roles)])
            if shifted and loop.speaking.t == tick:
                row[c] = (row[c] + 0.5) % 1.0
            loop.step(row)
        runs.append(loop)
    first, second = runs
    assert len(first.speaking.said(c)) == len(second.speaking.said(c)) == 1
    last = len(first.speaking.speaker.said_rows) - 1                   # the record of tick ``tick``
    a, b = first.speaking.speaker, second.speaking.speaker
    for other in (0, 1):
        for r in range(last + 1):
            assert np.array_equal(a.drawn_probability[r][other], b.drawn_probability[r][other]), (other, r)
    assert not np.array_equal(first.speaking.said(c)[-1], second.speaking.said(c)[-1])   # not vacuous


# ---- the samples and the loss
def test_window_samples_count_only_their_own_rows_and_keep_whole_windows(setup):
    """D212 (3): a window sample counts its own aircraft's rows from the branch point (its join tick on), the other rows
    of its window none; a window that counts none is refused; a selection keeps whole windows."""
    s = setup
    _, loop_of = _multi(s)
    loop = _flown(loop_of(_version_2(s["base"], joint_weights=False), **_options(s)), _numbers(len(JOINS)))
    window = samples([_window_group(loop, 1)], CPU)
    assert window.traffic.windows.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert torch.equal(window.traffic.key, window.rows.present)
    rows = window.counted.any(dim=1).tolist()
    assert rows == [True, False, False, True, False, False]
    assert not window.counted[0, :JOINS[1] + loop.speaking.start].any()
    assert window.advantage[0].max() == 0.5 and window.advantage[3].min() == -0.5
    kept = window.select([3, 4, 5])
    assert kept.traffic.windows.tolist() == [[0, 1, 2]] and torch.equal(kept.counted, window.counted[3:])
    with pytest.raises(ValueError, match="keeps whole windows"):
        window.select([0, 1])
    with pytest.raises(ValueError, match="every window sample counts some rows"):
        Samples(window.rows, window.permitted, window.traffic, window.advantage,
                window.counted & torch.tensor([True, False, False, False, False, False])[:, None])


def test_the_base_reads_only_the_counted_sentences_of_window_samples(setup):
    """D212 (3): the pull's base log-probability of window samples is the base's on the sentences with counted rows (as
    read in full, within the float tolerance) and the model's own elsewhere (no pull); of samples alone it is the full
    read, bit for bit."""
    s = setup
    _, loop_of = _multi(s)
    model = _version_2(s["base"], joint_weights=True)
    loop = _flown(loop_of(model, **_options(s)), _numbers(len(JOINS)))
    window = samples([_window_group(loop, 1)], CPU)
    base = s["base"].eval()
    with torch.no_grad():
        log_p = masked_log_probability(model, window.rows, window.permitted, window.traffic)
        full = masked_log_probability(base, window.rows, window.permitted)
        read = base_log_probability(base, window, log_p)
    owners = window.counted.any(dim=1)
    assert torch.allclose(read[owners], full[owners], atol=1e-5)
    assert torch.equal(read[~owners], log_p[~owners])
    alone = samples([Group(0, loop.speaking.start, Sentence(*loop.samples("train", [1])[0], 1.0),
                           (Sentence(*loop.samples("train", [1])[0], 0.0),))], CPU)
    with torch.no_grad():
        assert torch.equal(base_log_probability(base, alone, log_p[:2]),
                           masked_log_probability(base, alone.rows, alone.permitted))


def test_a_pull_reference_with_traffic_modules_reads_every_sentence_with_the_traffic_input(setup):
    """The KL term's other model (the user 2026-12-17, `Settings.kl_reference` start): a reference with traffic modules
    reads every sentence of a window sample, with the traffic input; its read is the full one, not the model's own on
    the sentences without counted rows."""
    s = setup
    _, loop_of = _multi(s)
    model = _version_2(s["base"], joint_weights=True)
    loop = _flown(loop_of(model, **_options(s)), _numbers(len(JOINS)))
    window = samples([_window_group(loop, 1)], CPU)
    reference = copying.deepcopy(model)
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in reference.parameters():
            p.add_(torch.randn(p.shape, generator=generator) * 0.05)
        log_p = masked_log_probability(model, window.rows, window.permitted, window.traffic)
        full = masked_log_probability(reference, window.rows, window.permitted, window.traffic)
        read = base_log_probability(reference, window, log_p)
    owners = window.counted.any(dim=1)
    assert not bool(owners.all())
    assert torch.allclose(read, full, atol=1e-5)
    assert not torch.allclose(read[~owners], log_p[~owners], atol=1e-3)


# ---- the round and the campaign
def test_a_round_with_whole_windows_gives_each_sentence_its_window_and_its_pass_reaches_the_module(setup):
    """D212 (3): with ``whole_windows`` a round's groups (standard GRPO, `sampled_round`, D221) are those without it,
    each sentence holding its window's other sentences at their join ticks; with the module at zero a window sample gives its own rows version 1's sample's
    log-probabilities (within the float tolerance), and an update of window samples reaches the module (its output
    layer), one of samples alone does not. (Every aircraft of the synthetic window loses separation, so every group's
    rewards are 0: one continuation is given a reward of 1, which only sets the advantages.)"""
    from ts_transformer.campaign.grpo_round import Rules, sampled_round
    from ts_transformer.multi import credit
    from ts_transformer.post.loss import PassStart, update_step

    s = setup
    joins = JOINS
    multi, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    model = _version_2(s["base"], joint_weights=False)
    common = dict(split="train", draws=2, rules=Rules(**credit.rules(1337, 0)), loop_options=_options(s))
    data = (model, parts["start"], [multi], [5], _inputs(s, parts))
    alone, whole = (sampled_round(*data, **common, whole_windows=w) for w in (False, True))
    assert len(alone.groups) == len(whole.groups) and whole.groups

    def informative(group):
        return replace(group, continuations=(replace(group.continuations[0], reward=1.0), *group.continuations[1:]))

    for a, w in zip(map(informative, alone.groups), map(informative, whole.groups)):
        assert (a.window, a.branch, a.varied) == (w.window, w.branch, w.varied)
        for x, y in zip(a.sentences, w.sentences):
            assert not x.window and y.join == joins[w.varied]
            assert [p.join for p in y.window] == [j for m, j in enumerate(joins) if m != w.varied]
            assert np.array_equal(x.rows.time_s, y.rows.time_s) and (x.reward, x.until) == (y.reward, y.until)
        apart, together = samples([a], CPU), samples([w], CPU)
        with torch.no_grad():
            p_apart = masked_log_probability(model, apart.rows, apart.permitted, apart.traffic)
            p_together = masked_log_probability(model, together.rows, together.permitted, together.traffic)
        owners = together.counted.any(dim=1)
        assert torch.allclose(p_apart[apart.counted], p_together[owners][together.counted[owners]], atol=1e-5)
    # a later aircraft's group: its counted rows have the anchor beside them (the anchor's end before the others join)
    k = max(range(len(whole.groups)), key=lambda i: whole.groups[i].varied)
    group = informative(whole.groups[k])
    other = informative(whole.groups[next(i for i in range(len(whole.groups)) if i != k)])   # packed beside it below
    assert group.varied > 0
    sentences = [y.rows for y in group.sentences]
    reached = []
    for chosen in (informative(alone.groups[k]), group):
        model.zero_grad(set_to_none=True)
        update_step(model, PassStart(model), s["base"].eval(), [samples([chosen], CPU)],
                    collate(sentences[:1], CPU))
        grads = [m.out.weight.grad for m in joint_modules(model)]
        reached.append(any(g is not None and bool(g.abs().sum() > 0) for g in grads))
    assert reached == [False, True]
    # MC9: the group's samples in pieces of a window each (`Samples.pieces`) give the parts and the gradient of the
    # group in one piece, to float rounding (the data term with the same random numbers). The first window's samples
    # end 2 rows early (their last rows padding), so that its piece is trimmed shorter than the group; its counted rows
    # (the last row only here) are then another sample's asked rows before them
    full = samples([group], CPU)
    first = full.traffic.windows[0][full.traffic.windows[0] >= 0]
    length = full.rows.present.shape[1]
    tail = torch.zeros_like(full.rows.present)
    tail[first, length - 2:] = True
    counted = full.counted.clone()
    counted[first] = False
    counted[first[1]] = full.rows.asked[first[1]]
    one = replace(full, rows=full.rows._replace(present=full.rows.present & ~tail, asked=full.rows.asked & ~tail),
                  counted=counted & ~tail)
    windows = one.pieces()
    assert len(windows) == len(one.traffic.windows) > 1 and all(len(p.traffic.windows) == 1 for p in windows)
    assert sum(int(p.counted.sum()) for p in windows) == int(one.counted.sum())
    assert samples([informative(alone.groups[k])], CPU).pieces()[0].traffic.windows is None
    assert [int(p.rows.present.shape[1]) for p in windows] == [length - 2] + [length] * (len(windows) - 1)
    # D268: pieces of two windows each, in their order, the last perhaps one; none of fewer than one window
    pairs = one.pieces(2)
    assert [len(p.traffic.windows) for p in pairs] == [2] * (len(windows) // 2) + [1] * (len(windows) % 2)
    with pytest.raises(ValueError, match="1 or more"):
        one.pieces(0)
    # packed by memory (an estimate of rows × length here): from the longest window down, each piece within the
    # budget unless a window alone; every window in one piece
    memory = PieceMemory(fixed=0.0, per_row=1.0, per_square=0.0)
    together = one.packed(memory, int(one.rows.present.shape[0]) * length)
    alone_each = one.packed(memory, 1)                                      # each window alone past the budget
    assert len(together) == 1 and len(alone_each) == len(windows)
    assert [int(p.rows.present.shape[1]) for p in alone_each] == [length] * (len(windows) - 1) + [length - 2]
    assert sum(int(p.counted.sum()) for p in alone_each) == int(one.counted.sum())
    with pytest.raises(ValueError, match="above 0"):
        one.packed(memory, 0)
    out = []
    for pieces in ([one], windows, pairs, together, alone_each):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(5)
        parts = update_step(model, PassStart(model), s["base"].eval(), pieces, collate(sentences[:1], CPU))
        out.append((parts, [None if p.grad is None else p.grad.clone() for p in model.parameters()]))
    (whole, expected), *cut = out
    for apart, got in cut:
        for name in ("loss", "surrogate", "kl", "data"):
            assert torch.allclose(getattr(apart, name), getattr(whole, name), atol=1e-6, rtol=1e-6), name
        assert (apart.words, apart.clipped) == (whole.words, whole.clipped)
        assert all((g is None) == (e is None) and (e is None or torch.allclose(g, e, atol=1e-6, rtol=1e-5))
                   for g, e in zip(got, expected))
    # a piece drawn ahead (`round_pass.prefetched`: its records and owners read there, on the CPU) and moved to the
    # model's device (`Samples.to`): the records and owners read once are carried, re-pointed at the device, and the
    # update is the same
    ahead = [piece.to(CPU) for piece in alone_each]
    for piece in alone_each:
        piece.records, piece.owners
    moved = [piece.to(CPU) for piece in alone_each]
    assert all(m.__dict__["records"].stored is p.records.stored and m.records.device == torch.device("cpu")
               and "owners" in m.__dict__ for m, p in zip(moved, alone_each))
    assert all("records" not in a.__dict__ for a in ahead)
    for pieces in (ahead, moved):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(5)
        parts = update_step(model, PassStart(model), s["base"].eval(), pieces, collate(sentences[:1], CPU))
        assert torch.allclose(parts.loss, whole.loss, atol=1e-6, rtol=1e-6)
    # an update's groups packed together (`round_pass.update_pairs` with packing), each with its own weight: the
    # gradient of each group's pieces apart, to float rounding
    budget = int(10 * full.rows.present.shape[0]) * length
    apart = [*samples([group], CPU, 0.5).packed(memory, budget), *samples([other], CPU, 2.0).packed(memory, budget)]
    joined = samples([group, other], CPU, [0.5, 2.0]).packed(memory, budget)
    assert len(joined) == 1 < len(apart)
    out = []
    for pieces in (apart, joined):
        model.zero_grad(set_to_none=True)
        parts = update_step(model, PassStart(model), s["base"].eval(), pieces, None)
        out.append((parts, [None if p.grad is None else p.grad.clone() for p in model.parameters()]))
    (one_by_one, expected), (packed, got) = out
    for name in ("loss", "surrogate", "kl"):
        assert torch.allclose(getattr(packed, name), getattr(one_by_one, name), atol=1e-6, rtol=1e-6), name
    assert (packed.words, packed.clipped) == (one_by_one.words, one_by_one.clipped)
    assert all((g is None) == (e is None) and (e is None or torch.allclose(g, e, atol=1e-6, rtol=1e-5))
               for g, e in zip(got, expected))
    with pytest.raises(ValueError, match="1 group weights for 2 groups"):
        samples([group, other], CPU, [0.5])


def test_a_round_of_stage_d_end_to_end_with_its_joint_module(setup, tmp_path, monkeypatch):
    """D212 (5): a campaign of stage D: its record's and checkpoints' formats, the module's shape in the identity, the
    module at zero at its start and no token part (the start is the traffic model with the module beside it, bit for
    bit; D265); `round_model` opens the round and refuses other joint heads; `multi_settings_of` refuses the retired
    formats by name: version 1 (archived 2026-11-04) and version 2 with the token part (D265); settings without
    joint heads (version 1's) are refused by name."""
    from ts_transformer.campaign import multi_round
    from ts_transformer.campaign import round_loop
    from ts_transformer.campaign import round_settings
    from ts_transformer.campaign.multi_round import stage_d
    from ts_transformer.campaign.multi_settings import (
        MULTI_CAMPAIGN_SCHEMA, MULTI_CHECKPOINT_SCHEMA, MULTI_CLAIM_READER, MultiSettings, multi_settings_of,
    )
    from ts_transformer.post.traffic_attention import TrafficConfig
    from traffic_windows.multi import REAL_KIND
    from ts_transformer.tests.test_campaign_train_stage_d import _multi_settings, one_process_stage_d
    from ts_transformer.tests.test_grpo_round import _ahead
    from ts_transformer.tests.test_round_loop import _context, short_round
    from dataclasses import asdict

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    two = _multi_settings(rounds=1, start=None, traffic_hidden=16, traffic_heads=4, joint_heads=4)
    with pytest.raises(ValueError, match=r"joint_heads none: version 1, archived 2026-11-04"):
        replace(two, joint_heads=None)
    second, _ = stage_d().start(context, two)
    held = second.state_dict()
    plain = round_loop.traffic_model(context, two.seed, TrafficConfig(16, 4)).state_dict()
    assert not {n for n in held if ".part." in n}                                       # D265: no token part
    assert all(torch.equal(held[n], v) for n, v in plain.items())                       # the same start beside it
    assert set(held) - set(plain) == {n for n in held if ".beside." in n}
    assert {n for n in held if ".beside." in n} and all(not held[n].any() for n in held if ".beside.out." in n)
    out = tmp_path / "stage_d"
    paths = {key: str(tmp_path / "inputs" / key) for key in round_settings.INPUT_PATHS}
    round_loop.open_campaign(out, {**paths, "settings": asdict(two), "smoke": True}, {"head": "x", "dirty": False}, {},
                             schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)
    round_loop.run_campaign(out, two, context, stage=one_process_stage_d())
    identity = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)["identity"]
    assert identity["schema"] == MULTI_CHECKPOINT_SCHEMA and identity["joint"] == JointConfig(4).to_dict()
    assert "token_part" not in identity                                                 # D265
    model = multi_round.round_model(context, two, out, 0)
    assert not model.training and joint_modules(model)
    with pytest.raises(ValueError, match="another start, base"):
        multi_round.round_model(context, replace(two, joint_heads=2), out, 0)
    record = json.loads((out / "campaign.json").read_text())
    assert record["schema"] == MULTI_CAMPAIGN_SCHEMA and multi_settings_of(record) == two
    with pytest.raises(ValueError, match=r"ts-multi-train-v1 campaign: version 1, with its token part.*archived"):
        multi_settings_of({**record, "schema": "ts-multi-train-v1"})
    retired = {**record, "schema": "ts-multi-train-v2"}                 # D265: version 2 with the token part
    with pytest.raises(ValueError, match=r"ts-multi-train-v2 campaign: version 2 with stage D's token part.*D265"):
        multi_settings_of(retired)
    (out / "campaign.json").write_text(json.dumps(retired))
    with pytest.raises(ValueError, match=r"ts-multi-train-v2 campaign: .*D265"):
        multi_round.of_stage_d(out)


@pytest.mark.parametrize("joins", [JOINS, (0, 30, 60)])
def test_d221_a_grpo_round_with_whole_windows_gives_each_sentence_its_window(setup, joins):
    """D221 with D212 (3): with ``whole_windows`` a GRPO round's groups are those without it (window, branch point,
    aircraft, each sentence's rows, reward and bound), each sentence holding its window's other sentences at their join
    ticks."""
    from ts_transformer.campaign.grpo_round import Rules, sampled_round
    from ts_transformer.multi import credit

    s = setup
    multi, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    model = _version_2(s["base"], joint_weights=False)
    data = (model, parts["start"], [multi], [5], _inputs(s, parts))
    common = dict(split="train", draws=3, rules=Rules(**credit.rules(1337, 0)), loop_options=_options(s))
    alone, whole = (sampled_round(*data, **common, whole_windows=w) for w in (False, True))
    assert len(alone.groups) == len(whole.groups) and whole.groups
    for a, w in zip(alone.groups, whole.groups):
        assert (a.window, a.branch, a.varied) == (w.window, w.branch, w.varied)
        assert len(a.sentences) == len(w.sentences)
        for x, y in zip(a.sentences, w.sentences):
            assert not x.window and y.join == joins[w.varied]
            assert [p.join for p in y.window] == [j for m, j in enumerate(joins) if m != w.varied]
            assert np.array_equal(x.rows.time_s, y.rows.time_s) and (x.reward, x.until) == (y.reward, y.until)


@pytest.mark.parametrize("chosen", ["all", "from_1", "reversed"])
def test_one_window_sample_for_each_window_and_run_gives_the_loss_and_the_gradient_of_one_for_each_aircraft(setup,
                                                                                                           chosen):
    """`samples`' ``merge_windows`` (the user 2026-11-28): the groups of a window's commanded aircraft give one window
    sample for each run, every aircraft's own rows counted with its own advantage and weight, in place of one window
    sample for each aircraft's sentence — a third of the rows here (three aircraft) and the parts and the gradient of
    `update_step` of the samples apart, to float rounding; also where a window's first group is not its aircraft 0's
    (``from_1``: aircraft 0's group uninformative and left out; ``reversed``). Refused by name without the windows, and
    for a sentence without its run."""
    from ts_transformer.campaign.grpo_round import Rules, sampled_round
    from ts_transformer.multi import credit
    from ts_transformer.post.loss import PassStart, update_step

    s = setup
    multi, loop_of = _multi(s)
    parts = loop_of.parts
    model = _version_2(s["base"], joint_weights=True)
    found = sampled_round(model, parts["start"], [multi], [5], _inputs(s, parts), split="train", draws=3,
                          rules=Rules(**credit.rules(1337, 0)), loop_options=_options(s), whole_windows=True)
    groups = [replace(g, continuations=(replace(g.continuations[0], reward=1.0 + 0.5 * g.varied),
                                        *g.continuations[1:])) for g in found.groups]
    assert len(groups) == len(JOINS) and all(x.run is not None for g in groups for x in g.sentences)
    first_aircraft = next(g for g in groups if g.varied == 0)
    weights = [1.0, 0.5, 2.0]
    order = {"all": [0, 1, 2], "from_1": [1, 2], "reversed": [2, 1, 0]}[chosen]
    groups, weights = [groups[i] for i in order], [weights[i] for i in order]
    apart = samples(groups, CPU, weights)
    together = samples(groups, CPU, weights, merge_windows=True)
    assert len(together.rows.present) * len(order) == len(apart.rows.present)
    assert int(together.counted.sum()) == int(apart.counted.sum())
    start, base = PassStart(model), s["base"].eval()
    with torch.no_grad():                                              # the model moved since it spoke
        generator = torch.Generator().manual_seed(4)
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=generator) * 0.02)
    results = []
    for chosen in (apart, together):
        model.zero_grad(set_to_none=True)
        made = update_step(model, start, base, [chosen], None)
        results.append((made, [None if p.grad is None else p.grad.clone() for p in model.parameters()]))
    (a, grads_a), (b, grads_b) = results
    for name in ("loss", "surrogate", "kl"):
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-6, rtol=1e-5), name
    assert a.words == b.words and any(g is not None for g in grads_a)
    assert all((x is None) == (y is None) and (x is None or torch.allclose(x, y, atol=1e-6, rtol=1e-4))
               for x, y in zip(grads_a, grads_b))
    unplaced = [replace(g, first=replace(g.first, window=None), continuations=tuple(replace(x, window=None)
                                                                                  for x in g.continuations))
                for g in groups]
    with pytest.raises(ValueError, match="window samples only"):
        samples(unplaced, CPU, merge_windows=True)
    # the only commanded aircraft of its window (its window empty) is one window sample, as it is apart
    only = replace(first_aircraft, first=replace(first_aircraft.first, window=()),
                   continuations=tuple(replace(x, window=()) for x in first_aircraft.continuations))
    one, merged = samples([only], CPU), samples([only], CPU, merge_windows=True)
    assert torch.equal(one.counted, merged.counted) and torch.equal(one.advantage, merged.advantage)
    unrun = [replace(g, first=replace(g.first, run=None)) for g in groups]
    with pytest.raises(ValueError, match="without its run"):
        samples(unrun, CPU, merge_windows=True)


@pytest.mark.parametrize("whole, temperature", [(False, 1.0), (True, 1.0), (True, 0.7)])
def test_the_recorded_start_scores_give_the_update_of_the_pass_start_read_again(setup, whole, temperature):
    """`START_RECORDED` (the user 2026-11-28): the samples carry each counted word's log-probability as the speaker drew
    it (`Sentence.drawn_probability`), and `update_step` against a pass start taking them gives the parts and the
    gradient of one reading its model again, to float rounding — samples alone (the module at zero, as stage C reads
    them: with weights its own, an aircraft read without its window reads otherwise than it was drawn, and the check
    refuses it) and window samples, apart and merged; at temperature 1 and at another (the recorded values the importance
    weight's divisor); the start checks its first piece once; a recorded value moved past `START_TOLERANCE`, and a NaN
    on a counted row, are refused by name."""
    from ts_transformer.campaign.grpo_round import Rules, sampled_round
    from ts_transformer.multi import credit
    from ts_transformer.post.loss import START_TOLERANCE, PassStart, update_step

    s = setup
    multi, loop_of = _multi(s)
    parts = loop_of.parts
    model = _version_2(s["base"], joint_weights=whole)
    found = sampled_round(model, parts["start"], [multi], [5], _inputs(s, parts), split="train", draws=3,
                          rules=Rules(**credit.rules(1337, 0)), loop_options=_options(s), whole_windows=whole,
                          temperature=temperature)
    groups = [replace(g, continuations=(replace(g.continuations[0], reward=1.0 + 0.5 * g.varied),
                                        *g.continuations[1:])) for g in found.groups]
    assert groups and all(x.drawn_probability is not None for g in groups for x in g.sentences)
    assert groups[0].first.permitted.temperature == temperature
    ways = [dict()] + ([dict(merge_windows=True)] if whole else [])
    base = s["base"].eval()
    with torch.no_grad():                                              # the model moved since it spoke
        moved = copying.deepcopy(model)
        generator = torch.Generator().manual_seed(4)
        for p in moved.parameters():
            p.add_(torch.randn(p.shape, generator=generator) * 0.02)
    for way in ways:
        read, recorded = samples(groups, CPU, **way), samples(groups, CPU, recorded_start=True, **way)
        assert read.drawn_log_p is None and not torch.isnan(recorded.drawn_log_p[recorded.counted]).any()
        results = []
        for chosen in (read, recorded):
            start = PassStart(model)
            moved.zero_grad(set_to_none=True)
            made = update_step(moved, start, base, [chosen], None)
            results.append((made, [None if p.grad is None else p.grad.clone() for p in moved.parameters()], start))
        (a, grads_a, _), (b, grads_b, start) = results
        assert start.checked
        for name in ("loss", "surrogate", "kl"):
            assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-5, rtol=1e-4), name
        assert a.words == b.words and a.clipped == b.clipped
        assert all((x is None) == (y is None) and (x is None or torch.allclose(x, y, atol=1e-5, rtol=1e-3))
                   for x, y in zip(grads_a, grads_b))
        off = replace(recorded, drawn_log_p=recorded.drawn_log_p + 2 * START_TOLERANCE)
        with pytest.raises(ValueError, match="differ from the pass start's"):
            update_step(moved, PassStart(model), base, [off], None)
        holed = recorded.drawn_log_p.clone()
        holed[torch.nonzero(recorded.counted)[0].tolist()] = float("nan")
        with pytest.raises(ValueError, match="none NaN on a counted row"):
            replace(recorded, drawn_log_p=holed)
    with pytest.raises(ValueError, match="drawn_probability"):
        samples([replace(g, first=replace(g.first, drawn_probability=None)) for g in groups], CPU,
                recorded_start=True)
    moved.zero_grad(set_to_none=True)


@pytest.mark.parametrize("joins", [JOINS, (0, 30, 60)])
def test_d239_version_2s_draws_flown_together_are_the_draws_flown_one_loop_each(setup, joins):
    """D239 with D212 and D234 (D240's campaign): under version 2, its module with weights of its own, a GRPO round with
    whole windows and the conflict credit flown 2 and 3 draws at a time in one loop says and flies what one loop a draw
    does: the same first ends, outcomes, partnered groups and groups (each sentence's rows, records, tokens, reward,
    bound and its window's sentences; floats within `FLOAT_BOUND`)."""
    from ts_transformer.campaign.grpo_round import Rules, sampled_round
    from ts_transformer.multi import credit
    from ts_transformer.tests.test_multi_control import _same

    s = setup
    multi, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    model = _version_2(s["base"], joint_weights=True)
    found = {together: sampled_round(
        model, parts["start"], [multi], [5], _inputs(s, parts), split="train", draws=4,
        rules=Rules(**credit.rules(1337, 0)), loop_options=_options(s), whole_windows=True, conflict_credit=True,
        draws_together=together) for together in (1, 2, 3)}
    alone = found[1]
    assert alone.groups and all(x.window for g in alone.groups for x in g.sentences)
    for together in (2, 3):
        other = found[together]
        assert [(e.outcome, e.reward, e.loss_step) for e in other.first] == [
            (e.outcome, e.reward, e.loss_step) for e in alone.first]
        assert (other.draw_outcomes, other.partnered_groups) == (alone.draw_outcomes, alone.partnered_groups)
        _same(other.groups, alone.groups, "groups")


def test_rows_that_ended_leave_a_joint_loop_and_every_row_flies_as_it_would_have(setup, monkeypatch):
    """`WindowLoop.finish` on stage D's joint loop (the window input, aircraft joining at `JOINS`, two copies of the
    window on their own numbers, no aircraft answering for a loss, so that each flies to its own time limit, the
    anchors first): once `LEAVE_SHARE` of the rows held are no longer flown they leave (`_leave_ended`), and each row's
    end, words and states, its event and its samples are those of the loop where none leaves."""
    from ts_transformer.campaign import window_loop
    from ts_transformer.campaign.speaking_loop import flight_numbers

    s = setup
    _, loop_of = _multi(s)
    model = _version_2(s["base"], joint_weights=True)

    def flown(share):
        monkeypatch.setattr(window_loop, "LEAVE_SHARE", share)
        alone = loop_of(model, answering=lambda *args: (), **_options(s))
        while alone.speaking.observing:
            alone.observe()
        loop = alone.copy([0, 0])
        ends = loop.finish([flight_numbers(13, 0, b) for b in range(len(loop.order))])
        return loop, ends

    kept, kept_ends = flown(2.0)                                         # none ever leaves
    left, left_ends = flown(0.25)
    assert len({kept.end_step(b) + int(kept.joins[b]) for b in range(len(kept.order))}) > 1
    assert not kept.speaking.left and left.speaking.left               # the anchors left the loop
    for b, (x, y) in enumerate(zip(kept_ends, left_ends, strict=True)):
        assert x.outcome == y.outcome and x.loss_step == y.loss_step and kept.end_step(b) == left.end_step(b)
        assert np.array_equal(x.words, y.words)
        assert np.allclose(x.states, y.states, rtol=0.0, atol=FLOWN_TOLERANCE_M)          # §6.4: positions float
    for (sa, _, ta), (sb, _, tb) in zip(kept.samples("train"), left.samples("train"), strict=True):
        assert np.array_equal(sa.time_s, sb.time_s) and all(np.array_equal(p, q) for p, q in zip(ta, tb, strict=True))
