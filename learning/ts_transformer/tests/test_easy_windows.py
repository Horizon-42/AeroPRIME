"""The pull of the easy windows (`Settings.kl_easy_weight`; `post.branches.EasyWindows`, `post.loss.update_step`)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ts_transformer.campaign import round_loop, round_pass, round_speak
from ts_transformer.campaign.round_pass import update_pairs
from ts_transformer.campaign.round_speak import written_groups
from ts_transformer.experiments import campaign_train
from ts_transformer.post.branches import EasyWindows, gives_samples, samples_apart
from ts_transformer.post.loss import PassStart, _counted_sum, _pull_words, stacked, update_row, update_step
from ts_transformer.prior.train import log_probability_under
from ts_transformer.tests.test_grpo_round import _round, _with_module
from ts_transformer.tests.test_post_loss import CPU
from ts_transformer.tests.test_round_loop import _settings
from ts_transformer.tests.test_window_loop import setup  # noqa: F401
from traffic_windows.kind_names import WINDOW_KINDS

EASY = EasyWindows(draws=3, landed=2)


@pytest.fixture
def spoken(setup):  # noqa: F811
    """The model that spoke, its base and a builder of a group of its runs of the fixture's window with rewards given
    (run k the k-th) and no margin shortfall."""
    model = _with_module(setup["base"])
    (group,) = _round(setup, model, setup["windows"], continuations=4).groups

    def group_of(*rewards):
        made = [replace(s, reward=reward, run=run, shortfall=0.0, shortfall_rows=np.zeros(len(s.rows.time_s)),
                        reversals=0, waste_s=None)
                for run, (s, reward) in enumerate(zip(group.sentences, rewards))]
        return replace(group, first=made[0], continuations=tuple(made[1:]))

    return model, setup["base"], group_of


def test_a_window_is_easy_by_its_first_runs_alone(spoken):
    """Landed in at least ``landed`` of the runs before run ``draws``: an added run (past them) does not count."""
    _, _, group = spoken
    assert EASY.holds(group(1.0, 0.9, 0.0)) and EASY.holds(group(1.0, 1.0, 1.0))
    assert not EASY.holds(group(1.0, 0.0, 0.0)) and not EASY.holds(group(1.0, 0.0, 0.0, 1.0))


def test_an_easy_window_without_an_advantage_gives_its_sentences_to_the_pull(spoken):
    """Landed in every run, no shortfall: written and sampled with ``easy`` alone, every row at advantage 0 and marked.
    A window that is not easy and has no advantage stays out; the marks of a mixed batch are each group's own."""
    _, _, group = spoken
    clean, lost, mixed, hard = group(1.0, 1.0, 1.0), group(0.0, 0.0, 0.0), group(1.0, 1.0, 0.0), group(1.0, 0.0, 0.0)
    for rows in (False, True):
        weights = (0.0, 0.0, 1.0 if rows else 0.0, rows)
        assert [gives_samples(g, *weights) for g in (clean, lost, mixed, hard)] == [False, False, True, True]
        assert [gives_samples(g, *weights, EASY) for g in (clean, lost, mixed, hard)] == [True, False, True, True]
        with pytest.raises(ValueError, match="no sample"):
            samples_apart([clean], CPU, 1.0, *weights)
        (one,) = samples_apart([clean], CPU, 1.0, *weights, easy=EASY)
        assert len(one.advantage) == 3 and not one.advantage.any() and torch.equal(one.easy, one.counted)
        (batch,) = samples_apart([mixed, hard, clean], CPU, 1.0, *weights, easy=EASY)
        assert torch.equal(batch.easy, batch.counted & torch.tensor([True] * 3 + [False] * 3 + [True] * 3)[:, None])
        (plain,) = samples_apart([mixed, hard], CPU, 1.0, *weights)
        assert plain.easy is None
        (both,) = samples_apart([mixed, hard], CPU, 1.0, *weights, easy=EASY)
        assert torch.equal(plain.advantage, both.advantage) and torch.equal(plain.counted, both.counted)
    settings = _settings(continuations=3, kl_easy_weight=0.3, kl_easy_landed=2)
    assert written_groups([clean, lost, mixed], settings, 0.0, settings.easy) == [clean, mixed]
    assert written_groups([clean, lost, mixed], settings, 0.0) == [mixed]


def test_the_pull_has_its_own_weight_on_the_easy_windows_rows(spoken):
    """The gradient is that of ``kl_weight`` times the pull of the other rows plus ``kl_easy_weight`` times that of the
    easy windows', over every counted row of the update, whatever the pieces; at the same two weights, that of one
    weight; the record holds the easy windows' rows and their pull a row."""
    model, base, group = spoken
    with torch.no_grad():                                   # away from the base: a pull with a gradient
        for p in model.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=torch.Generator().manual_seed(3)))
    model.eval()
    pieces = [part for g in (group(1.0, 0.0, 0.0), group(1.0, 1.0, 1.0)) for part in samples_apart([g], CPU, easy=EASY)]
    hard, easy = pieces

    def gradient(step):
        model.zero_grad(set_to_none=True)
        out = step()
        grads = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        return out, grads

    def pull(piece):
        log_p = log_probability_under(model, piece.rows, piece.records, 1.0, piece.traffic)
        with torch.no_grad():
            b = log_probability_under(base, piece.rows, piece.records, 1.0)
        return _counted_sum(_pull_words(log_p, b), piece.counted)

    def step(**weights):
        return gradient(lambda: update_step(model, PassStart(model), base, pieces, None, **weights))

    def same(a, b):
        return all(torch.allclose(x, y, atol=1e-6, rtol=1e-4) for x, y in zip(a, b))

    rows = hard.counted.sum() + easy.counted.sum()
    _, surrogate = step(kl_weight=0.0)
    _, pulled = gradient(lambda: ((0.1 * pull(hard) + 0.7 * pull(easy)) / rows).backward())
    parts, got = step(kl_weight=0.1, kl_easy_weight=0.7)
    assert same(got, [s + p for s, p in zip(surrogate, pulled)])
    one, plain = step(kl_weight=0.1)
    assert same(step(kl_weight=0.1, kl_easy_weight=0.1)[1], plain) and not same(got, plain)
    easy_row = float(pull(easy).detach() / easy.counted.sum())
    assert easy_row > 0 and parts.easy_rows == int(easy.counted.sum())
    assert float(parts.kl_easy) == pytest.approx(easy_row, rel=1e-4) and float(parts.kl) == pytest.approx(float(one.kl))
    assert float(parts.loss) == pytest.approx(float(parts.surrogate) + float(
        (0.1 * pull(hard) + 0.7 * pull(easy)).detach() / rows), rel=1e-4)
    normed = replace(parts, grad_norm=torch.tensor(1.0))
    assert update_row(normed)["easy_rows"] == stacked([normed])["easy_rows"] == parts.easy_rows
    assert stacked([normed])["kl_easy"] == pytest.approx(easy_row, rel=1e-4)
    assert not {"kl_easy", "easy_rows"} & set(stacked([replace(one, grad_norm=torch.tensor(1.0))]))
    unmarked = replace(hard, easy=None)
    with pytest.raises(ValueError, match="Samples.easy"):
        update_step(model, PassStart(model), base, [unmarked], None, kl_easy_weight=0.7)
    none = update_step(model, PassStart(model), base, [hard], None, kl_easy_weight=0.7)       # no easy window
    model.zero_grad(set_to_none=True)
    assert none.kl_easy is None and none.easy_rows == 0
    row = update_row(replace(none, grad_norm=torch.tensor(1.0)))
    assert row["easy_rows"] == 0 and "kl_easy" not in row
    assert stacked([replace(none, grad_norm=torch.tensor(1.0))])["easy_rows"] == 0
    with pytest.raises(ValueError, match="easy windows' rows"):
        replace(easy, easy=torch.ones_like(easy.counted), counted=torch.zeros_like(easy.counted) | (
            easy.counted & (torch.arange(easy.counted.shape[1]) > 0)))


def test_a_batch_writes_the_easy_windows_of_its_settings(monkeypatch, tmp_path):
    """`speak_batch` writes the groups `written_groups` gives with the campaign's `Settings.easy`."""
    context = SimpleNamespace(start_loop=lambda split, batch: None, loop_inputs=lambda split: None)
    found = SimpleNamespace(groups=[], runs=[])
    asked = []

    class Written(Exception):
        pass

    def written(groups, settings, reversal_weight, easy=None):
        asked.append(easy)
        raise Written

    monkeypatch.setattr(round_speak, "sampled_round", lambda *args, **kwargs: found)
    monkeypatch.setattr(round_speak, "written_groups", written)
    for weight, easy in ((None, None), (0.3, EasyWindows(8, 7))):
        with pytest.raises(Written):
            round_speak.speak_batch(None, context, [object()], [0],
                                    _settings(continuations=8, kl_easy_weight=weight), 0, tmp_path, 0)
        assert asked[-1] == easy


def test_the_pass_reads_the_easy_windows_a_round_wrote(spoken, tmp_path):
    """`update_pairs` marks them in every update's pieces; packed pieces refuse them by name."""
    _, _, group = spoken
    torch.save([group(1.0, 1.0, 1.0), group(1.0, 0.0, 0.0)], tmp_path / "groups_0.pt")
    ((pieces, _),) = update_pairs(tmp_path, None, _settings(update_groups=2), np.random.default_rng(0), CPU, easy=EASY)
    assert sorted(bool(p.easy.any()) for p in pieces) == [False, True]
    with pytest.raises(ValueError, match="packing"):
        list(update_pairs(tmp_path, None, _settings(), np.random.default_rng(0), CPU, easy=EASY, packing=(None, 1)))


def test_stage_c_s_easy_weight_defaults_to_none_is_checked_parses_and_reaches_the_pass(monkeypatch):
    """None by default (one weight); a weight below 0, and a bound at or below ``failed_extra_landed`` or above the
    runs, refused by name; the flags reach the settings, the pass and the memory measure."""
    assert _settings().kl_easy_weight is None and _settings().easy is None
    held = _settings(continuations=8, kl_easy_weight=0.3)
    assert held.easy == EasyWindows(8, 7)
    for bad in ({"kl_easy_weight": -1.0}, {"kl_easy_weight": float("nan")}, {"kl_easy_landed": 9}, {"kl_easy_landed": 0},
                {"kl_easy_landed": 2, "failed_extra_draws": 16, "failed_extra_landed": 2}):
        with pytest.raises(ValueError, match="kl_easy_weight"):
            _settings(**{"continuations": 8, "kl_easy_weight": 0.3, **bad})
    with pytest.raises(ValueError, match="only with kl_easy_weight"):
        _settings(kl_easy_landed=6)
    argv = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--out", "o",
            "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4", "--weight-decay", "0",
            "--update-groups", "1", *(x for kind in WINDOW_KINDS for x in (f"--windows-{kind.lower()}", "1"))]
    parsed = campaign_train.stage_c_settings(campaign_train._parser("C").parse_args(
        [*argv, "--kl-easy-weight", "0.3", "--kl-easy-landed", "8"]), None)
    assert (parsed.kl_easy_weight, parsed.easy) == (0.3, EasyWindows(8, 8))
    asked, measured = [], []
    monkeypatch.setattr(round_loop, "train_pass", lambda *args, **options: asked.append(options))
    monkeypatch.setattr(round_loop, "pass_memory_of", lambda *args, tied, easy: measured.append(easy))
    for settings in (_settings(continuations=8), held):
        round_loop.STAGE_C.train(None, None, None, None, settings, None)
        round_loop.STAGE_C.pass_memory(None, settings, None, None)
    assert [(o["kl_easy_weight"], o["easy"]) for o in asked] == [(None, None), (0.3, EasyWindows(8, 7))]
    assert measured == [None, EasyWindows(8, 7)]
    with pytest.raises(ValueError, match="go together"):
        round_pass.pass_parts(None, None, None, None, None, None, kl_easy_weight=0.3)
