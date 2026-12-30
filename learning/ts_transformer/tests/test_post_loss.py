"""Stage C, C7: the loss of the post-training (post-training §2 item 5, §8 C7; D36, D76)."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from vocabulary.words import COLUMNS, Words
from ts_transformer.post.edges import TOKEN_FEATURES
from ts_transformer.post import loss as loss_module
from ts_transformer.post.loss import (
    CLIP, IMPORTANCE_CAP, KL_WEIGHT, Extremes, PassStart, Samples, _counted_sum, _pull_words, _surrogate_words, data_term, passes, stacked,
    update_row, update_step,
)
from ts_transformer.post.traffic_attention import (
    Traffic, TrafficConfig, add_traffic_attention, parameter_groups, traffic_modules, traffic_of,
)
from ts_transformer.prior.batch import collate
from ts_transformer.prior.model import Prior, PriorConfig
from ts_transformer.prior.speaker import NUMBERS_PER_ROW, Position
from ts_transformer.prior.train import DRAWN_TERMS, batch_nll, log_probability_under, masked_log_probability
from ts_transformer.tests.post_support import airport, finals
from ts_transformer.tests.support import PATH_DEG, instruction_spec, prior_sentence, speaker_for, told_rows

CPU = torch.device("cpu")
SMALL = {"d_model": 32, "layers": 2, "heads": 4, "feedforward": 64}
WORDS = Words(instruction_spec())
FIRST, LENGTH, COUNT = 8, 26, 3


def _position(r):
    return Position(np.full(COUNT, -15_000.0 + 140.0 * r), np.zeros(COUNT), np.full(COUNT, 700.0 - 4.0 * r),
                    np.full(COUNT, 70.0), np.full(COUNT, PATH_DEG))


def _base(seed=0):
    torch.manual_seed(seed)
    return Prior(PriorConfig.from_words(WORDS, "full", **SMALL)).eval()


def _trained(base, seed=5):
    """The base with its traffic modules, their weights random (so that the traffic is read)."""
    model = copy.deepcopy(base)
    add_traffic_attention(model, TrafficConfig(hidden=16, heads=4))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in traffic_modules(model):
            for p in module.parameters():
                p.copy_(torch.randn(p.shape, generator=generator) * 0.2)
    return model.eval()


def _spoken(model, seed=1, temperature=1.0, **options):
    """``model`` speaks COUNT synthetic sentences from their first predicted step, with traffic, at ``temperature``
    (``options`` the speaker's other keywords):
    the rows with the words said as targets, the speaker's records and its drawn probabilities, the traffic."""
    rng = np.random.default_rng(seed)
    sentences = [prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(COUNT)]
    rows = collate(sentences, CPU)
    tokens = [[rng.normal(size=(int(rng.integers(0, 4)), len(TOKEN_FEATURES))).astype(np.float32)
               for _ in range(LENGTH)] for _ in range(COUNT)]
    traffic = traffic_of(tokens, CPU)
    speaker = speaker_for(model, WORDS, [finals(airport())] * COUNT, capacity=LENGTH, temperature=temperature,
                          **options)
    speaker.observe(rows.between(0, FIRST), [_position(r) for r in range(FIRST)],
                    Traffic(traffic.tokens[:, :FIRST], traffic.present[:, :FIRST]))
    numbers = np.random.default_rng(seed + 1).random((LENGTH - FIRST, COUNT, NUMBERS_PER_ROW))
    said, positions = [], []
    for r in range(FIRST, LENGTH):
        said.append(speaker.speak(rows.between(r, r + 1), _position(r), numbers[r - FIRST], None,
                                  Traffic(traffic.tokens[:, r:r + 1], traffic.present[:, r:r + 1])))
        positions.append(speaker.positions_row.copy())
    told = told_rows(rows, FIRST, np.stack(said, axis=1), np.stack(positions, axis=1), WORDS)
    # each word's log-probability as drawn: the classes', then the position parts' (`prior.train.DRAWN_TERMS`)
    drawn = np.concatenate((np.log(np.stack(speaker.drawn_probability, axis=1)),
                            np.stack(speaker.drawn_position_log_p, axis=1)), axis=2)
    return told, speaker.permitted(), drawn, traffic


def _samples(rows, permitted, traffic, advantage=None, counted=None):
    shape = rows.asked.shape
    advantage = torch.ones(shape) if advantage is None else advantage
    counted = rows.asked.clone() if counted is None else counted
    return Samples(rows, permitted, traffic, advantage, counted)


def surrogate(log_p, start_log_p, advantage, counted, clip=CLIP, dual_clip=None):
    """The surrogate as `update_step` sums it over one piece: its counted words' loss over its counted rows (D115), the
    words counted and those clipped."""
    loss, tally = _surrogate_words(log_p, start_log_p, advantage, counted, clip, dual_clip)
    words, clipped, _ = tally.read()
    return _counted_sum(loss, counted) / counted.sum(), words, clipped


def pull_to_base(log_p, base_log_p, counted):
    """The pull to the base as `update_step` sums it over one piece: its counted words over its counted rows."""
    return _counted_sum(_pull_words(log_p, base_log_p), counted) / counted.sum()


def test_at_the_parameters_that_spoke_the_ratio_is_one():
    model = _trained(_base())
    rows, permitted, drawn, traffic = _spoken(model)
    with torch.no_grad():
        log_p = masked_log_probability(model, rows, permitted, traffic)
        start = masked_log_probability(PassStart(model).model, rows, permitted, traffic)
    asked = rows.asked.numpy()
    assert torch.equal(log_p, start)                                        # the frozen copy is the model that spoke
    terms = len(DRAWN_TERMS)                                                 # 4 classes, 3 position parts
    ratio = np.exp(log_p.numpy()[asked] - drawn.reshape(-1, terms))          # against the speaker's own probabilities
    assert np.abs(ratio - 1.0).max() < 1e-5                                  # the float tolerance of §6.4
    assert (drawn[..., len(COLUMNS):] != 0).any()                            # some position part was drawn
    loss, words, clipped = surrogate(log_p, start, torch.full(rows.asked.shape, 0.5), rows.asked)
    assert words == int(asked.sum()) * terms and clipped == 0
    assert loss.item() == pytest.approx(-0.5 * terms)                        # r = 1: −A for each of a row's words


def test_a_word_that_a_record_blocks_takes_no_probability():
    model = _trained(_base())
    rows, permitted, _, traffic = _spoken(model)
    found = [(column, *np.argwhere(~mask)[0]) for column, mask in enumerate(permitted.masks) if (~mask).any()]
    assert found, "some record blocks a word (the grammar or the procedure masks)"
    column, b, said_row, word = found[0]
    r = FIRST + int(said_row)
    targets = rows.targets.clone()
    targets[b, r, column] = int(word)
    with torch.no_grad():
        log_p = masked_log_probability(model, rows._replace(targets=targets), permitted, traffic)
    assert log_p[b, r, column].item() == float("-inf")


def test_with_the_module_at_zero_the_data_term_is_the_priors_teacher_forced_loss():
    base = _base()
    model = copy.deepcopy(base)
    add_traffic_attention(model, TrafficConfig(hidden=16, heads=4))      # at its start: output zero
    rng = np.random.default_rng(3)
    rows = collate([prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(4)], CPU)
    torch.manual_seed(11)
    got = data_term(model, rows)
    base.train()
    torch.manual_seed(11)                                                  # the same dropout masks
    nll, speaks = batch_nll(base, rows)
    base.eval()
    assert torch.equal(got, nll.sum() / speaks)
    assert not model.training                                              # back in eval mode
    _randomize = _trained(base)                                             # random module weights, no scene: zero
    torch.manual_seed(11)
    assert torch.equal(data_term(_randomize, rows), got)


def test_the_surrogate_clips_and_reads_only_the_counted_rows():
    log_start = torch.log(torch.full((2, 3, 4), 0.5))
    counted = torch.tensor([[False, True, True], [True, False, False]])
    advantage = torch.tensor([[9.0, 1.0, 1.0], [-1.0, 7.0, 7.0]])
    moved = log_start + torch.log(torch.tensor(1.5))                       # every ratio 1.5: past the clip
    loss, words, clipped = surrogate(moved, log_start, advantage, counted)
    assert words == 3 * 4 and clipped == 12
    # sample 0 (2 rows): A = 1 > 0, the clip caps r at 1.2; sample 1 (1 row): A = −1 < 0, min(−1.5, −1.2) = −1.5 — the
    # batch's sum over its 3 counted rows, divided by 3 (D115)
    assert loss.item() == pytest.approx((2 * -(1.0 + CLIP) * 4 + 1.5 * 4) / 3)
    log_p = log_start.clone().requires_grad_(True)
    surrogate(log_p, log_start, advantage, counted)[0].backward()
    assert (log_p.grad[~counted] == 0).all() and (log_p.grad[counted] != 0).all()


def test_d219_the_dual_clip_holds_each_negative_word_above_c_and_no_other_word():
    """D219 (2): with the dual clip c, a word of a negative advantage whose ratio is above c adds −c·A and no gradient;
    a word below c, and every word of a positive advantage, is as without it (bit for bit where none is held)."""
    log_start = torch.log(torch.full((2, 3, 4), 0.5))
    counted = torch.tensor([[False, True, True], [True, False, False]])
    advantage = torch.tensor([[9.0, 1.0, 1.0], [-1.0, 7.0, 7.0]])
    moved = log_start + torch.log(torch.tensor(1.5))                       # every ratio 1.5: past the clip
    plain = surrogate(moved, log_start, advantage, counted)[0]
    assert torch.equal(surrogate(moved, log_start, advantage, counted, dual_clip=3.0)[0], plain)     # 1.5 < 3
    # sample 1's row (A = −1, r = 1.5 > 1.4) adds −c·A = 1.4 a word in place of 1.5; sample 0's (A = 1) as before
    held = surrogate(moved, log_start, advantage, counted, dual_clip=1.4)[0]
    assert held.item() == pytest.approx((2 * -(1.0 + CLIP) * 4 + 1.4 * 4) / 3)
    for dual_clip, flows in ((None, True), (1.4, False)):
        log_p = moved.clone().requires_grad_(True)
        surrogate(log_p, log_start, advantage, counted, dual_clip=dual_clip)[0].backward()
        assert bool((log_p.grad[1, 0] != 0).all()) is flows
        assert (log_p.grad[0, 1:] == 0).all()                              # A > 0 past 1 + ε: the clip holds it


def test_d219_an_updates_extremes_are_read_on_its_counted_words():
    """D219 (4): the largest ratio, the largest gradient weight r·|A| (0 where a clip holds the word) and the largest
    |A| of the counted words, and the words the dual clip holds; an uncounted row adds nothing; two sets joined."""
    log_start = torch.log(torch.full((2, 3, 4), 0.5))
    counted = torch.tensor([[False, True, True], [True, False, False]])
    advantage = torch.tensor([[9.0, 1.0, 1.0], [-1.0, 7.0, 7.0]])
    ratio = torch.tensor([[5.0, 1.5, 1.1], [2.0, 5.0, 5.0]])               # 5: uncounted rows
    log_p = log_start + torch.log(ratio)[..., None]
    # (0, 1): A = 1, r = 1.5 past 1 + ε, clipped: weight 0; (0, 2): r = 1.1 inside: 1.1; (1, 0): A = −1, r = 2: 2
    _, plain = _surrogate_words(log_p, log_start, advantage, counted, CLIP)
    assert plain.read()[2] == Extremes(pytest.approx(2.0), pytest.approx(2.0), 1.0, 0, 0)
    _, held = _surrogate_words(log_p, log_start, advantage, counted, CLIP, dual_clip=1.4)
    assert held.read()[2] == Extremes(pytest.approx(2.0), pytest.approx(1.1), 1.0, 4, 0)  # (1, 0) held: 4 words, weight 0
    assert plain.joined(held).read() == (24, plain.read()[1] + held.read()[1],           # 12 words each
                                         Extremes(pytest.approx(2.0), pytest.approx(2.0), 1.0, 4, 0))


def test_the_pull_to_the_base_is_zero_at_the_base_and_grows_away_from_it():
    log_b = torch.log(torch.full((2, 3, 4), 0.25))
    counted = torch.ones(2, 3, dtype=torch.bool)
    assert pull_to_base(log_b, log_b, counted).item() == 0.0
    assert pull_to_base(log_b + 0.3, log_b, counted).item() > pull_to_base(log_b + 0.1, log_b, counted).item() > 0.0


def test_a_words_pull_is_at_most_the_cap_and_a_capped_word_has_no_gradient():
    """The user 2026-12-09 (a position term of about e³⁷ made an update's gradient norm infinite): a word's pull is at
    most PULL_CAP; a word past it, however far (a gap of 40 or 1000), adds the cap and a gradient of 0, never NaN; a
    word below it keeps exp(δ) − δ − 1 and its gradient."""
    from ts_transformer.post.loss import PULL_CAP
    log_p = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    base_log_p = torch.tensor([1.0, 40.0, 1000.0, -40.0], dtype=torch.float64)
    pull = _pull_words(log_p, base_log_p)
    assert pull[0].item() == pytest.approx(math.e - 2.0) and pull[1:].tolist() == [PULL_CAP] * 3
    pull.sum().backward()
    assert log_p.grad.tolist() == [pytest.approx(1.0 - math.e), 0.0, 0.0, 0.0]


def test_one_update_and_one_pass():
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    rng = np.random.default_rng(9)
    data = collate([prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(4)], CPU)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    samples = _samples(rows, permitted, traffic, advantage)
    parts = update_step(model, PassStart(model), base, [samples], data)
    model.zero_grad(set_to_none=True)
    assert parts.kl.item() > 0.0                                            # the module moved it from the base
    assert parts.clipped == 0 and torch.isfinite(parts.loss)
    optimizer = torch.optim.AdamW(parameter_groups(model, prior_lr=1e-4, traffic_lr=1e-3))
    before = [p.detach().clone() for p in model.parameters()]
    drawn = []

    def pairs():                                                            # drawn one at a time, after the pass starts
        for k in range(2):
            drawn.append(k)
            yield [samples], data

    (passed,) = passes(model, base, optimizer, [pairs()])
    assert drawn == [0, 1]
    assert len(passed) == 2 and passed[1].clipped >= 0
    assert any(not torch.equal(a, p) for a, p in zip(before, model.parameters()))
    assert not model.training
    summary = stacked(passed)
    assert summary["words"] == 2 * parts.words and 0.0 <= summary["clipped_share"] <= 1.0
    nan = torch.zeros(1, 2, 4)
    nan[0, 0] = float("nan")                                                # a row not counted that holds a NaN
    assert torch.isfinite(pull_to_base(nan, torch.zeros(1, 2, 4), torch.tensor([[False, True]])))


def test_d288_words_drawn_at_a_temperature_are_scored_at_1_and_weighed_by_their_truncated_importance():
    """D288: the words drawn at T = 3 (so that the cap holds some). At the parameters that drew them the ratio at 1 is 1, so each counted word's
    surrogate is −w·A, w = min(π₁ / π_T, IMPORTANCE_CAP) and π_T the speaker's own probability; the pull reads 1; the
    words the cap holds are counted; a keyed piece's second pass gets the same weights back; words drawn at 1 have no
    weight."""
    base = _base()
    model = _trained(base)
    rows, permitted, drawn, traffic = _spoken(model, temperature=3.0)
    assert permitted.temperature == 3.0
    data = collate([prior_sentence(np.random.default_rng(9), WORDS, candidates=2, rows=LENGTH, first_step=FIRST)],
                   CPU)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    samples = replace(_samples(rows, permitted, traffic, advantage), key=(0, 0, 0))
    at_one = replace(permitted, temperature=1.0)
    with torch.no_grad():
        own = masked_log_probability(model, rows, at_one, traffic)
        base_own = masked_log_probability(base, rows, at_one)
    asked = rows.asked.numpy()
    weight = np.minimum(np.exp(own.numpy()[asked] - drawn.reshape(-1, len(DRAWN_TERMS))), IMPORTANCE_CAP)
    assert (weight < 1.0).any() and (weight >= IMPORTANCE_CAP).any()       # both sides of 1, and the cap holds some
    a = advantage.numpy()[asked][:, None]
    start = PassStart(model)
    for _ in range(2):                                                      # the second pass from the kept scores
        parts = update_step(model, start, base, [samples], data, data_weight=0.0)
        model.zero_grad(set_to_none=True)
        assert parts.surrogate.item() == pytest.approx(float((-weight * a).sum() / asked.sum()), rel=1e-4)
        assert parts.kl.item() == pytest.approx(pull_to_base(own, base_own, rows.asked).item(), rel=1e-5)
        assert parts.extremes.importance_capped == int((weight >= IMPORTANCE_CAP - 1e-6).sum())
    rows_1, permitted_1, _, traffic_1 = _spoken(model)
    _, _, none = PassStart(model).scores(base, _samples(rows_1, permitted_1, traffic_1), own)
    assert none is None


def test_words_of_a_column_not_heated_have_no_weight_and_the_heated_columns_words_are_weighed():
    """Heated columns (the user 2026-12-13): a speaker at T = 3 heating the heading and speed columns drew the runway
    and altitude words at 1. At the parameters that drew them their truncated importance weight is 1, the heading and
    speed words' π₁ / π_T (capped); the pass start scores the drawn distribution on the records' heated columns, and
    the surrogate is −w·A with these weights."""
    from vocabulary.words import ALTITUDE, HEADING, RUNWAY, SPEED

    base = _base()
    model = _trained(base)
    rows, permitted, drawn, traffic = _spoken(model, temperature=3.0, heated=(HEADING, SPEED))
    assert (permitted.temperature, permitted.heated) == (3.0, (HEADING, SPEED))
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    with torch.no_grad():
        own = masked_log_probability(model, rows, replace(permitted, temperature=1.0), traffic)
    asked = rows.asked.numpy()
    weight = np.minimum(np.exp(own.numpy()[asked] - drawn.reshape(-1, len(DRAWN_TERMS))), IMPORTANCE_CAP)
    np.testing.assert_allclose(weight[:, [RUNWAY, ALTITUDE]], 1.0, rtol=1e-4)
    assert (np.abs(weight[:, [HEADING, SPEED]] - 1.0) > 1e-3).any()
    a = advantage.numpy()[asked][:, None]
    parts = update_step(model, PassStart(model), base, [_samples(rows, permitted, traffic, advantage)], None)
    model.zero_grad(set_to_none=True)
    assert parts.surrogate.item() == pytest.approx(float((-weight * a).sum() / asked.sum()), rel=1e-4)


def test_a_forced_go_around_word_is_weighed_by_its_record_s_runway_weight_alone():
    """Rule 105 (`Permitted.runway_weight`, the user 2026-11-25): at the parameters that spoke the ratio is 1, so each
    counted word's surrogate is −A times its weight: the record's runway weight on a row's runway word (0.5 at the rows
    given), 1 on every other word; the pull is unweighed; records of weight 1 everywhere give no weight at all."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    weight = np.ones_like(permitted.runway_weight)
    weight[:, 1] = 0.5                                                      # each aircraft's second row said
    weighed = replace(permitted, runway_weight=weight)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    asked = rows.asked.numpy()
    words = np.ones((int(asked.sum()), len(DRAWN_TERMS)))
    rows_said = []
    for b in range(COUNT):
        at = {float(t): k for k, t in enumerate(permitted.time_s[b])}
        rows_said += [at[float(t)] for t in rows.time_s.numpy()[b][asked[b]]]
    words[np.array(rows_said) == 1, 0] = 0.5                                # the runway column
    a = advantage.numpy()[asked][:, None]
    parts = update_step(model, PassStart(model), base, [_samples(rows, weighed, traffic, advantage)], None)
    model.zero_grad(set_to_none=True)
    assert parts.surrogate.item() == pytest.approx(float((-words * a).sum() / asked.sum()), rel=1e-4)
    with torch.no_grad():
        own = masked_log_probability(model, rows, permitted, traffic)
        base_own = masked_log_probability(base, rows, permitted)
    assert parts.kl.item() == pytest.approx(pull_to_base(own, base_own, rows.asked).item(), rel=1e-5)
    from ts_transformer.prior.train import RecordMasks
    assert RecordMasks(rows, permitted).runway_weight() is None
    assert float(RecordMasks(rows, weighed).runway_weight().min()) == 0.5


def test_an_update_in_pieces_is_the_whole_update():
    """`update_step` on the samples cut in pieces (each piece's surrogate and pull divided by the whole update's counted
    rows, its backward at once; the data term whole) gives the parts, the extreme words and the gradient of the samples
    as one piece, to float rounding; with the same random numbers its data term draws the same dropout."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    rng = np.random.default_rng(9)
    data = collate([prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(4)], CPU)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    counted = rows.asked.clone()
    counted[0, :FIRST + 6] = False                                     # pieces with other counts of rows
    samples = _samples(rows, permitted, traffic, advantage, counted)
    start = PassStart(model)
    with torch.no_grad():                                              # the model moved since it spoke: some clipped
        generator = torch.Generator().manual_seed(4)
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=generator) * 0.05)
    torch.manual_seed(3)
    whole = update_step(model, start, base, [samples], data)
    expected = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    first, second = samples.select([0]), samples.select([1, 2])
    pieces = update_step(model, start, base, [first, second], data)
    for name in ("loss", "surrogate", "kl", "data"):
        assert torch.allclose(getattr(pieces, name), getattr(whole, name).detach(), atol=1e-6, rtol=1e-6), name
    assert (pieces.words, pieces.clipped) == (whole.words, whole.clipped) and not pieces.loss.requires_grad
    assert 0 < whole.clipped < whole.words
    assert any(g is not None for g in expected)
    assert all((p.grad is None) == (g is None) and (g is None or torch.allclose(p.grad, g, atol=1e-6, rtol=1e-5))
               for p, g in zip(model.parameters(), expected))
    assert not model.training and first.traffic.embedded is None and second.traffic.embedded is None
    # D219: with the dual clip too (c low enough to hold some words), and the pieces' extremes are the whole's
    c = 1.02
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    whole = update_step(model, start, base, [samples], data, dual_clip=c)
    expected = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    pieces = update_step(model, start, base, [first, second], data, dual_clip=c)
    for name in ("loss", "surrogate", "kl", "data"):
        assert torch.allclose(getattr(pieces, name), getattr(whole, name).detach(), atol=1e-6, rtol=1e-6), name
    assert all((p.grad is None) == (g is None) and (g is None or torch.allclose(p.grad, g, atol=1e-6, rtol=1e-5))
               for p, g in zip(model.parameters(), expected))
    assert pieces.extremes.dual_clipped == whole.extremes.dual_clipped > 0
    for name in ("ratio_max", "weight_max", "advantage_max"):
        assert getattr(pieces.extremes, name) == pytest.approx(getattr(whole.extremes, name), rel=1e-6), name
    row = update_row(replace(pieces, grad_norm=torch.tensor(2.5)))
    assert row == {"grad_norm": 2.5, "words": pieces.words, "surrogate": pytest.approx(float(pieces.surrogate)),
                   "kl": pytest.approx(float(pieces.kl)), "ratio_max": pieces.extremes.ratio_max,
                   "weight_max": pieces.extremes.weight_max, "advantage_max": pieces.extremes.advantage_max,
                   "dual_clipped": pieces.extremes.dual_clipped, "importance_capped": 0}
    model.zero_grad(set_to_none=True)


def test_a_data_weight_scales_the_data_terms_gradient_alone():
    """R2 of stage D's plan: with ``data_weight`` w the gradient of `update_step` is the surrogate's and the pull's (its
    gradient at weight 0) plus w times the data term's, with the same dropout, and its loss is their weighted sum."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    rng = np.random.default_rng(9)
    data = collate([prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(4)], CPU)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    pieces = [_samples(rows, permitted, traffic, advantage)]
    start = PassStart(model)
    parameters = [p for group in parameter_groups(model, 1e-5, 1e-4) for p in group["params"]]
    grads, parts = {}, {}
    for weight in (0.0, 1.0, 0.25):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        parts[weight] = update_step(model, start, base, pieces, data, data_weight=weight)
        grads[weight] = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in parameters]
    model.zero_grad(set_to_none=True)
    data_part = [one - zero for one, zero in zip(grads[1.0], grads[0.0])]
    assert any(g.abs().sum() > 0 for g in data_part)                   # the data term reaches the model
    assert all(torch.allclose(quarter, zero + 0.25 * d, atol=1e-6, rtol=1e-5)
               for quarter, zero, d in zip(grads[0.25], grads[0.0], data_part))
    held = parts[0.25]
    assert held.loss.item() == pytest.approx((held.surrogate + KL_WEIGHT * held.kl + 0.25 * held.data).item())


def test_an_update_s_gradient_reaches_the_position_heads():
    """The user 2026-12-08: the positions drawn are trained too (`prior.train.DRAWN_TERMS`): an update's surrogate
    moves every position head; with the position parts read as 0 it moves none of them."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    pieces = [_samples(rows, permitted, traffic, advantage)]

    def head_grads():
        model.zero_grad(set_to_none=True)
        update_step(model, PassStart(model), base, pieces, None)
        return [float(head.out.weight.grad.abs().sum()) for head in model.position_heads.values()]

    assert all(g > 0 for g in head_grads())
    original = loss_module.log_probability_under

    def classes_only(*args, **kwargs):
        out = original(*args, **kwargs).clone()
        out[..., len(COLUMNS):] = 0.0
        return out

    loss_module.log_probability_under = classes_only
    try:
        assert all(g == 0 for g in head_grads())
    finally:
        loss_module.log_probability_under = original
    model.zero_grad(set_to_none=True)


def test_an_update_records_each_kind_of_term_apart():
    """The user 2026-12-08 (after the method review): an update records the classes, the "said" and the positions
    apart — the terms drawn (every class of a counted row; a "said" where its record marks it free; a position where one
    was drawn from a part of positive width), the share clipped, the share at the pull cap, the largest ratio, the pull
    a term — and each position column's log densities drawn (its entropy estimate their mean with the sign changed). At
    the parameters that drew them nothing is clipped, no pull is at the cap and every ratio is 1; a gap of ±40 to the
    base puts every term drawn at the cap."""
    from ts_transformer.post.loss import drawn_record
    from ts_transformer.prior.train import RecordMasks

    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    parts = update_step(model, PassStart(model), base, [_samples(rows, permitted, traffic)], None)
    model.zero_grad(set_to_none=True)
    asked = rows.asked
    records = RecordMasks(rows, permitted).parts()
    free = int(((records[..., 2] > 0.5) & asked[..., None]).sum())
    new = int((~torch.isnan(rows.target_positions) & (records[..., 1] > records[..., 0]) & asked[..., None]).sum())
    kinds = parts.drawn.kinds
    assert kinds["class"][0] == int(asked.sum()) * len(COLUMNS) and kinds["said"][0] == free > 0
    assert kinds["position"][0] == new > 0 == sum(k[1] + k[2] for k in kinds.values())
    assert all(k[3] == pytest.approx(1.0, abs=1e-4) for k in kinds.values())
    assert sum(len(d) for d in parts.drawn.log_density) == new
    record = drawn_record([parts.drawn, parts.drawn])
    assert record["kinds"]["position"]["terms"] == 2 * new and record["kinds"]["said"]["clipped_share"] == 0.0
    assert all(k["pull_capped_share"] == 0.0 for k in record["kinds"].values())
    from ts_transformer.post.loss import drawn_tally
    from ts_transformer.prior.train import DRAWN_TERMS
    piece = _samples(rows, permitted, traffic)
    log_p = torch.zeros((*piece.counted.shape, len(DRAWN_TERMS)), dtype=torch.float64)
    for gap in (40.0, -40.0):                       # past the cap on each side: every term drawn is counted at it
        capped = drawn_tally(piece, log_p, log_p, log_p + gap).read().kinds
        assert all(k[2] == k[0] for k in capped.values()) and capped["position"][2] == new
    densities = np.concatenate(parts.drawn.log_density)
    drawn_columns = [c for c in record["positions"].values() if c["drawn"]]
    assert drawn_columns and all(np.isfinite(c["entropy"]) and c["log_density_q10"] <= c["log_density_q90"]
                                 for c in drawn_columns)
    assert max(c["log_density_max"] for c in drawn_columns) == pytest.approx(float(densities.max()))


def test_d297_a_kl_weight_scales_the_pulls_gradient_alone():
    """D297: with ``kl_weight`` w the gradient of `update_step` is the surrogate's and the data term's (its gradient at
    weight 0) plus w times the pull's, its loss their weighted sum, and the part ``kl`` the pull before its weight;
    without it the weight is `KL_WEIGHT` (every campaign's before D297)."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    rng = np.random.default_rng(9)
    data = collate([prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(4)], CPU)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    pieces = [_samples(rows, permitted, traffic, advantage)]
    start = PassStart(model)
    parameters = [p for group in parameter_groups(model, 1e-5, 1e-4) for p in group["params"]]
    grads, parts = {}, {}
    for weight in (0.0, 1.0, 0.01, None):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        given = {} if weight is None else {"kl_weight": weight}
        parts[weight] = update_step(model, start, base, pieces, data, **given)
        grads[weight] = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in parameters]
    model.zero_grad(set_to_none=True)
    pull = [one - zero for one, zero in zip(grads[1.0], grads[0.0])]
    assert any(g.abs().sum() > 0 for g in pull)                        # the pull reaches the model
    for weight, value in ((0.01, 0.01), (None, KL_WEIGHT)):
        assert all(torch.allclose(got, zero + value * p, atol=1e-6, rtol=1e-5)
                   for got, zero, p in zip(grads[weight], grads[0.0], pull)), weight
        held = parts[weight]
        assert held.kl.item() == pytest.approx(parts[1.0].kl.item()) and held.kl.item() > 0
        assert held.surrogate.item() == pytest.approx(parts[1.0].surrogate.item())
        assert held.loss.item() == pytest.approx((held.surrogate + value * held.kl + held.data).item())


def test_at_weight_0_the_data_term_is_read_without_its_backward():
    """Multi-aircraft control D253: at ``data_weight`` 0 `update_step` reads the data term without a gradient (its value
    still recorded), the loss is the surrogate and the KL term alone, and the weight-0 part leaves no gradient."""
    import ts_transformer.post.loss as loss

    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    rng = np.random.default_rng(9)
    data = collate([prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(4)], CPU)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    pieces = [_samples(rows, permitted, traffic, advantage)]
    parameters = [p for group in parameter_groups(model, 1e-5, 1e-4) for p in group["params"]]
    now = update_step(model, PassStart(model), base, pieces, data, data_weight=0.0)
    assert now.data.item() > 0 and not now.data.requires_grad
    assert now.loss.item() == pytest.approx((now.surrogate + KL_WEIGHT * now.kl).item())
    model.zero_grad(set_to_none=True)                              # alone, the weight-0 part leaves no gradient
    assert not loss._data_part(model, data, 0.0).requires_grad and all(p.grad is None for p in parameters)
    model.zero_grad(set_to_none=True)
    weighed_0 = update_step(model, PassStart(model), base, pieces, data, data_weight=0.0)
    gradients = [None if p.grad is None else p.grad.clone() for p in parameters]
    model.zero_grad(set_to_none=True)                              # no data term (stage D, the user 2026-11-17):
    none = update_step(model, PassStart(model), base, pieces, None)  # the weight-0 update without its readout
    assert none.data is None and torch.equal(none.loss, weighed_0.loss)
    assert [None if p.grad is None else 0 for p in parameters] == [None if g is None else 0 for g in gradients]
    assert all(torch.equal(g, p.grad) for g, p in zip(gradients, parameters) if g is not None)
    assert "data" not in loss.stacked([replace(none, grad_norm=torch.tensor(1.0))])


def test_samples_refuse_rows_that_are_not_said_or_carry_nothing():
    model = _trained(_base())
    rows, permitted, _, traffic = _spoken(model)
    early = rows.asked.clone()
    early[:, 0] = True
    with pytest.raises(ValueError, match="said"):
        _samples(rows, permitted, traffic, counted=early)
    none = rows.asked.clone()
    none[0] = False
    with pytest.raises(ValueError, match="counts some rows"):
        _samples(rows, permitted, traffic, counted=none)
    with pytest.raises(ValueError, match="beside the rows"):
        _samples(rows, permitted, traffic, advantage=torch.ones(1, 1))


def test_the_surrogate_and_the_kl_refuse_a_model_in_training_mode_and_the_data_term_runs_in_it():
    """D107: `masked_log_probability` refuses a model with any module in training mode; `update_step` scores the words
    in eval mode (a model left in training mode is put there), refuses a base in training mode, and its data term runs
    with dropout on."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    traffic_modules(model)[0].train()                             # one module in training mode, the rest in eval
    with pytest.raises(ValueError, match="training"):
        masked_log_probability(model, rows, permitted, traffic)
    rng = np.random.default_rng(9)
    data = collate([prior_sentence(rng, WORDS, candidates=2, rows=LENGTH, first_step=FIRST) for _ in range(4)], CPU)
    start = PassStart(_trained(base))                             # the model that spoke (its weights), in eval mode
    model.train()                                                 # left in training mode: the loss puts it in eval
    parts = update_step(model, start, base, [_samples(rows, permitted, traffic)], data)
    model.zero_grad(set_to_none=True)
    assert torch.isfinite(parts.loss) and parts.clipped == 0 and not model.training
    base.train()
    with pytest.raises(ValueError, match="training"):
        update_step(model, start, base, [_samples(rows, permitted, traffic)], data)
    base.eval()
    torch.manual_seed(1)
    first = data_term(model, data)
    torch.manual_seed(2)
    assert not torch.equal(first, data_term(model, data))         # dropout on: another seed, another loss



def test_every_counted_row_weighs_the_same_in_the_surrogate_and_the_pull():
    """D115: a sample of one counted row and one of three — each row weighs a quarter, not a sample a half."""
    log_start = torch.log(torch.full((2, 3, 4), 0.5))
    counted = torch.tensor([[True, False, False], [True, True, True]])
    advantage = torch.tensor([[4.0, 0.0, 0.0], [0.0, 0.0, 0.0]])            # only the short sample's row carries one
    loss, words, _ = surrogate(log_start, log_start, advantage, counted)
    assert words == 4 * 4 and loss.item() == pytest.approx(-4.0 * 4 / 4)
    gap = torch.zeros(2, 3, 4)
    gap[0, 0] = 0.3                                                          # the pull on the short sample's row only
    expected = (4 * (np.exp(-0.3) + 0.3 - 1.0)) / 4
    assert pull_to_base(log_start + gap, log_start, counted).item() == pytest.approx(expected)


def _clip_world():
    """A base, a model moved from it, a round's samples and a data batch, and a fresh copy of the model with its
    optimizer for each pass compared."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    data = collate([prior_sentence(np.random.default_rng(9), WORDS, candidates=2, rows=LENGTH, first_step=FIRST)
                    for _ in range(4)], CPU)
    advantage = torch.as_tensor(np.random.default_rng(2).normal(size=rows.asked.shape), dtype=torch.float32)
    samples = _samples(rows, permitted, traffic, advantage)

    def fresh():
        copied = copy.deepcopy(model)
        return copied, torch.optim.AdamW(parameter_groups(copied, prior_lr=1e-3, traffic_lr=1e-2))
    return base, samples, data, fresh


def test_a_pass_without_a_clip_norm_is_the_pass_before_it_bit_for_bit():
    """D168: with ``clip_norm`` None no gradient is touched — the model after the pass is the one the loop before D168
    makes, to the bit; each update's norm is still kept, and none is counted clipped."""
    base, samples, data, fresh = _clip_world()
    model, optimizer = fresh()
    torch.manual_seed(3)
    (passed,) = passes(model, base, optimizer, [[([samples], data)] * 3])
    before, before_optimizer = fresh()
    torch.manual_seed(3)
    start = PassStart(before)
    for _ in range(3):                                                      # the pass before D168
        before_optimizer.zero_grad(set_to_none=True)
        update_step(before, start, base, [samples], data)
        before_optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), before.state_dict().values()))
    assert all(p.grad_norm > 0 and not p.grad_clipped for p in passed)
    summary = stacked(passed)
    assert summary["grad_clipped_share"] == 0.0 and summary["grad_norm_max"] >= summary["grad_norm_mean"] > 0


def test_a_clip_norm_holds_each_update_s_gradient_to_it_and_counts_the_updates_clipped():
    """D168: below every update's norm, each gradient the optimizer steps on has the clip's norm and every update is
    counted clipped, its norm before the clip kept; above every norm, nothing is clipped and the pass is the unclipped
    one to the bit."""
    base, samples, data, fresh = _clip_world()
    model, optimizer = fresh()
    torch.manual_seed(3)
    (free,) = passes(model, base, optimizer, [[([samples], data)] * 3])
    norms = [float(p.grad_norm) for p in free]
    stepped = []
    for clip, clipped in ((min(norms) / 10, True), (max(norms) * 10, False)):
        held, held_optimizer = fresh()
        step = held_optimizer.step
        held_optimizer.step = lambda: (stepped.append(float(torch.nn.utils.get_total_norm(
            [p.grad for p in held.parameters() if p.grad is not None]))), step())[1]
        torch.manual_seed(3)
        (passed,) = passes(held, base, held_optimizer, [[([samples], data)] * 3], clip_norm=clip)
        assert [p.grad_clipped for p in passed] == [clipped] * 3 and stacked(passed)["grad_clipped_share"] == clipped
        assert all(float(p.grad_norm) > 0 for p in passed)
        if clipped:
            assert stepped == pytest.approx([clip] * 3, rel=1e-4)
            assert float(passed[0].grad_norm) == pytest.approx(norms[0])           # the first update: the same model
        else:
            assert all(torch.equal(a, b) for a, b in zip(held.state_dict().values(), model.state_dict().values()))
        stepped.clear()


def test_a_keyed_piece_is_scored_by_the_frozen_models_once_a_round_and_the_passes_are_the_same(monkeypatch):
    """Code review §8.1: the pass start and the base are frozen, so a keyed piece (`Samples.key`, the same in every pass
    of a round) is read by them in its first pass only; the passes are the passes of unkeyed pieces, to the bit, with
    some rows not counted (the kept scores are the counted words')."""
    base, samples, data, fresh = _clip_world()
    counted = samples.counted.clone()
    counted[:, : counted.shape[1] // 2] = False
    samples = replace(samples, counted=counted)
    reads = []

    def counting(model, *args, **kwargs):
        reads.append(model)
        return log_probability_under(model, *args, **kwargs)
    monkeypatch.setattr(loss_module, "log_probability_under", counting)

    def run(key):
        model, optimizer = fresh()
        piece = replace(samples, key=key)
        torch.manual_seed(3)
        each = passes(model, base, optimizer, [[([piece], data)] * 2, [([piece], data)] * 2])
        return model, each

    reads.clear()
    plain, plain_each = run(None)
    plain_reads = len(reads)
    reads.clear()
    keyed, keyed_each = run((0, 0, 0))
    assert plain_reads == 3 * 4 and len(reads) == 4 + 2           # 4 updates: the model each, start and base once
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), keyed.state_dict().values()))
    assert [[update_row(p) for p in parts] for parts in plain_each] == [[update_row(p) for p in parts]
                                                                       for parts in keyed_each]
    # the user 2026-11-28: a round of one pass reads no piece twice, so its pass start keeps no score
    keeps = []

    def step(model_, start, base_, pieces, rows):
        keeps.append(start.keep)
        parts = update_step(model_, start, base_, pieces, rows)
        assert start.keep or not start._kept
        return parts

    for epochs in (1, 2):
        model, optimizer = fresh()
        passes(model, base, optimizer, [[([replace(samples, key=(0, 0, 0))], data)]] * epochs, step=step)
    assert keeps == [False, True, True]


def test_every_pass_of_a_round_is_against_the_model_that_spoke_its_samples():
    """D169: E passes share one `PassStart` — the model at the first pass's start, its weights unchanged by the passes
    — and each pass draws its own updates (one pass is the loop before D169: the test of D168 above)."""
    base, samples, data, fresh = _clip_world()
    model, optimizer = fresh()
    spoke = copy.deepcopy(model.state_dict())
    starts = []

    def step(model_, start, base_, pieces, rows):
        starts.append(start)
        return update_step(model_, start, base_, pieces, rows)

    drawn = []

    def pairs(e):
        for k in range(2):
            drawn.append((e, k))
            yield [samples], data

    torch.manual_seed(3)
    each = passes(model, base, optimizer, [pairs(0), pairs(1)], step=step)
    assert [len(parts) for parts in each] == [2, 2] and drawn == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert len({id(s) for s in starts}) == 1
    assert all(torch.equal(spoke[n], v) for n, v in starts[0].model.state_dict().items())
    assert any(not torch.equal(spoke[n], v) for n, v in model.state_dict().items())
    assert each[1][0].clipped > 0 or float(each[1][0].surrogate) != float(each[0][0].surrogate)  # moved from the start


def test_the_success_term_is_the_marked_words_negative_log_probability_over_the_update_s_marked_rows():
    """The success term (the user 2026-12-17): with advantage 0 and no pull, an update's gradient is that of
    λ_s · (−Σ log p of the marked words) / marked rows, not clipped, the same in one piece or two (the marked rows of
    the whole update); its part ``distil`` is the term before its weight and the pass record holds it. An update
    without a marked row has no term and no gradient; a weight above 0 refuses a piece without marks."""
    base = _base()
    model = _trained(base)
    rows, permitted, _, traffic = _spoken(model)
    zero = torch.zeros(rows.asked.shape)
    marked = rows.asked.clone()
    marked[2:] = False                                                       # samples 0 and 1: in two pieces below
    samples = replace(_samples(rows, permitted, traffic, zero), distil=marked)
    weight = 2.0

    def gradient(step):
        model.zero_grad(set_to_none=True)
        out = step()
        grads = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        return out, grads

    log_p = log_probability_under(model, rows, samples.records, 1.0, traffic)
    expected_term = -_counted_sum(log_p, marked) / marked.sum()
    _, expected = gradient(lambda: (weight * expected_term).backward())
    parts, whole = gradient(lambda: update_step(model, PassStart(model), base, [samples], None, kl_weight=0.0,
                                                distil_weight=weight))
    _, split = gradient(lambda: update_step(model, PassStart(model), base, [samples.select([0]), samples.select([1, 2])],
                                            None, kl_weight=0.0, distil_weight=weight))
    for e, w, s in zip(expected, whole, split):
        assert (e is None) == (w is None) == (s is None)
        if e is not None:
            assert torch.allclose(w, e, atol=1e-6) and torch.allclose(s, e, atol=1e-6)
    assert parts.distil.item() == pytest.approx(expected_term.item(), rel=1e-5)
    assert parts.distil_rows == int(marked.sum())
    assert parts.loss.item() == pytest.approx(weight * expected_term.item(), rel=1e-5)
    row = update_row(replace(parts, grad_norm=torch.tensor(1.0)))
    assert row["distil"] == pytest.approx(expected_term.item(), rel=1e-5) and row["distil_rows"] == parts.distil_rows
    record = stacked([replace(parts, grad_norm=torch.tensor(1.0))])
    assert record["distil_rows"] == parts.distil_rows and record["distil_updates"] == 1
    unmarked = replace(samples, distil=torch.zeros_like(marked))
    none, grads = gradient(lambda: update_step(model, PassStart(model), base, [unmarked], None, kl_weight=0.0,
                                               distil_weight=weight))
    assert none.distil is None and none.distil_rows == 0
    assert all(g is None or not g.any() for g in grads)
    empty = stacked([replace(none, grad_norm=torch.tensor(1.0))])           # on, nothing marked: said so
    assert "distil" not in empty and (empty["distil_rows"], empty["distil_updates"]) == (0, 0)
    off = update_step(model, PassStart(model), base, [unmarked], None, kl_weight=0.0)
    model.zero_grad(set_to_none=True)
    assert off.distil_rows is None and not {"distil", "distil_rows"} & set(stacked([replace(off, grad_norm=torch.tensor(1.0))]))
    with pytest.raises(ValueError, match="Samples.distil"):
        update_step(model, PassStart(model), base, [_samples(rows, permitted, traffic, zero)], None,
                    distil_weight=weight)
    fewer = rows.asked.clone()
    fewer[0, int(marked[0].nonzero()[0])] = False                           # a marked row not counted
    with pytest.raises(ValueError, match="within the counted rows"):
        replace(samples, counted=fewer)
