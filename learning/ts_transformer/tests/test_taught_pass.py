"""The taught pass of a stage C round (`campaign.taught_pass`, `post.loss.taught_step`, `post.branches.taught_sentences`)."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from ts_transformer.campaign.taught_pass import taught_pass
from ts_transformer.post.branches import Group, taught_samples, taught_sentences
from ts_transformer.post.loss import _pull_words, taught_step
from ts_transformer.prior.train import DRAWN_TERMS, log_probability_under
from ts_transformer.tests.test_grpo_round import _round, _with_module
from ts_transformer.tests.test_post_loss import CPU
from ts_transformer.tests.test_round_loop import _settings
from ts_transformer.tests.test_window_loop import setup  # noqa: F401

TAUGHT = [i for i, term in enumerate(DRAWN_TERMS) if not term.endswith("_position")]


@pytest.fixture
def spoken(setup):  # noqa: F811
    """The model that spoke, its base and a builder of a group of its three runs of the fixture's window, with rewards
    and runs given."""
    model = _with_module(setup["base"])
    (group,) = _round(setup, model, setup["windows"], continuations=3).groups

    def group_of(rewards, runs):
        made = [replace(s, reward=reward, run=run) for s, reward, run in zip(group.sentences, rewards, runs)]
        return replace(group, first=made[0], continuations=tuple(made[1:]))

    return model, setup["base"], group_of


def test_the_landed_sentences_of_a_window_given_added_runs_are_taught(spoken):
    """Two first runs: a run past them is an added one. A window without added runs, or never landed, gives none."""
    _, _, _group = spoken
    hard = _group([0.0, 0.9, 1.0], [0, 1, 2])
    assert [s.run for s in taught_sentences(hard, 2)] == [1, 2]
    assert taught_sentences(hard, 3) == [] and taught_sentences(_group([0.0, 0.0, 0.0], [0, 1, 2]), 2) == []


def test_a_taught_update_weighs_each_window_the_same_and_teaches_no_position(spoken):
    """The gradient is that of the mean over windows, sentences and rows, written out here; the positions enter the pull
    alone. A window of two sentences and one of one weigh the same."""
    model, base, _group = spoken
    group = _group([0.9, 0.9, 1.0], [0, 1, 2])
    a, b, c = group.sentences
    windows = [taught_samples([a, b], group.branch, CPU), taught_samples([c], group.branch, CPU)]

    def expected(kl_weight):
        nll = kl = 0.0
        for window in windows:
            log_p = log_probability_under(model, window.rows, window.records, 1.0, window.traffic)
            with torch.no_grad():
                reference = log_probability_under(base, window.rows, window.records, 1.0)
            for i, counted in enumerate(window.counted):
                share = 1.0 / (len(windows) * len(window.counted) * int(counted.sum()))
                nll = nll - share * log_p[i][counted][:, TAUGHT].sum()
                kl = kl + share * _pull_words(log_p, reference)[i][counted].sum()
        return nll, kl, nll + kl_weight * kl

    for kl_weight in (0.0, 0.5):
        nll, kl, loss = expected(kl_weight)
        model.zero_grad(set_to_none=True)
        loss.backward()
        wanted = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        got = taught_step(model, base, windows, kl_weight)
        assert float(got[0]) == pytest.approx(nll.item(), rel=1e-5) and float(got[1]) == pytest.approx(kl.item(), rel=1e-4)
        for p, want in zip(model.parameters(), wanted):
            if want is not None:
                assert torch.allclose(p.grad, want, atol=1e-6, rtol=1e-4)


def test_the_taught_pass_reads_the_hard_windows_of_every_file_and_raises_their_words(spoken, tmp_path):
    """Its record counts the taught windows of all files, a last update with fewer; the taught words' probability
    rises; the same numbers give the same model; no taught window: no update and the model unmoved."""
    start, base, _group = spoken
    hard, easy = _group([0.0, 0.9, 1.0], [0, 1, 2]), _group([0.0, 1.0], [0, 1])
    torch.save([hard, easy], tmp_path / "groups_0.pt")
    torch.save([hard, hard], tmp_path / "groups_1.pt")
    settings = _settings(continuations=2, failed_extra_draws=1, teach_lr=1e-3, update_groups=2, clip_norm=1.0)

    def taught(directory):
        model = copy.deepcopy(start)
        return model, taught_pass(model, base, directory, settings, np.random.default_rng([7, 0, 1]))

    def nll(model):
        with torch.no_grad():
            window = taught_samples(taught_sentences(hard, 2), hard.branch, CPU)
            log_p = log_probability_under(model, window.rows, window.records, 1.0, window.traffic)
            return -float(log_p[window.counted][:, TAUGHT].sum())

    model, record = taught(tmp_path)
    assert (record["windows"], record["sentences"], record["updates"]) == (3, 6, 2)
    assert record["grad_norm_max"] >= record["grad_norm_mean"] > 0.0 and 0.0 <= record["grad_clipped_share"] <= 1.0
    assert nll(model) < nll(copy.deepcopy(start))
    again, _ = taught(tmp_path)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values()))
    (tmp_path / "easy").mkdir()
    torch.save([easy], tmp_path / "easy" / "groups_0.pt")
    model, record = taught(tmp_path / "easy")
    assert record == {"windows": 0, "sentences": 0, "updates": 0}
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), copy.deepcopy(start).state_dict().values()))
