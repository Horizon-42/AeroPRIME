"""Stage C, C10: the post-training campaign (post-training §2, §8 C10) — on A26's one-flight synthetic artefact (the
fixture of `test_window_loop`); every write root under tmp."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ts_transformer.campaign import round_pass, round_settings
from ts_transformer.experiments import campaign_train
from ts_transformer.campaign import round_loop, speaker_workers
from ts_transformer.campaign.round_settings import KINDS
from ts_transformer.post.branches import EQUAL
from ts_transformer.tests.test_round_loop import _settings
from ts_transformer.tests.test_speaker_workers import _measure
from ts_transformer.tests.test_window_loop import CPU  # noqa: F401


def _train(argv):
    """`campaign_train` of stage C."""
    return campaign_train.main(["--stage", "C", *argv])


def test_the_runner_forks_cpu_workers_beside_one_worker_on_the_speak_device(tmp_path, monkeypatch, capsys):
    """D191 through the runner: ``--cpu-workers`` with ``--cpu-batches`` beside one worker on the speak device opens the
    context on the CPU, gives `Speakers` the CPU workers and keeps the rule as the campaign's settings; the CPU's
    batches without CPU workers are refused by name before anything opens."""
    handed, opened = {}, []

    class Workers:
        workers, cpu_workers = 1, 2

        def __init__(self, context, settings, workers, device, *, stage, cpu_workers):
            handed.update(workers=workers, device=device.type, cpu_workers=cpu_workers,
                          rule=(settings.cpu_batches, settings.cpu_period))

        def close(self):
            pass

    monkeypatch.setattr(campaign_train, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(campaign_train, "require_conforming_closed_loop", lambda *a: (None, {"checks": {}}, None))
    monkeypatch.setattr(campaign_train, "checked_edges", lambda path: None)
    base = SimpleNamespace(to=lambda device: base, eval=lambda: base)          # no CUDA touched in the test process
    monkeypatch.setattr(campaign_train, "open_context", lambda *a, **k: (opened.append(a[4].type),
                                                                     SimpleNamespace(base=base, device=a[4],
                                                                                     interval_s=4.0))[1])
    monkeypatch.setattr(campaign_train, "replace", lambda c, **k: c)
    monkeypatch.setattr(campaign_train, "Speakers", Workers)
    monkeypatch.setattr(campaign_train, "campaign_model", lambda *a: (None, None))
    monkeypatch.setattr(campaign_train, "require_workers_fit", lambda *a: {**_measure(1), "cpu_workers": 2})
    monkeypatch.setattr(campaign_train, "run_campaign", lambda *a, **k: None)
    argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor", str(tmp_path / "e"),
            "--windows", str(tmp_path / "w"), "--out", str(tmp_path / "campaign"), "--rounds", "1",
            "--batch-windows", "1", "--seed", "2024", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
            "--weight-decay", "0", "--update-groups", "1", "--data-sentences", "1", "--select-per-airport", "1",
            "--traffic-hidden", "16", "--traffic-heads", "4", "--select-seed", "1337",
            "--device", "cuda", "--cpu-batches", "1", "--cpu-period", "2"]
    argv += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    assert _train(argv + ["--cpu-workers", "2"]) == 0
    assert opened == ["cpu"] and handed == {"workers": 1, "device": "cuda", "cpu_workers": 2, "rule": (1, 2)}
    recorded = json.loads((tmp_path / "campaign" / "campaign.json").read_text())["inputs"]["settings"]
    assert (recorded["cpu_batches"], recorded["cpu_period"]) == (1, 2)
    with pytest.raises(SystemExit):
        _train(argv)                                       # the CPU's batches and no CPU workers
    assert "--cpu-batches above 0 needs --cpu-workers" in capsys.readouterr().err and opened == ["cpu"]


def test_a_launch_measures_once_and_a_resume_reads_the_recorded_measure(tmp_path, monkeypatch):
    """D167 through the runner: the first launch measures and records it, its entry naming it; a resume reads it and
    measures nothing; more workers than it admitted measure again; a record without a measure (from before D167, left
    as it was otherwise) measures; a launch without workers names none."""
    measured = []

    class Workers:
        def __init__(self, context, settings, workers, device, *, stage, cpu_workers):
            self.workers, self.cpu_workers = workers, cpu_workers

        def close(self):
            pass

    monkeypatch.setattr(campaign_train, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(campaign_train, "require_conforming_closed_loop", lambda *a: (None, {"checks": {}}, None))
    monkeypatch.setattr(campaign_train, "checked_edges", lambda path: None)
    monkeypatch.setattr(campaign_train, "open_context", lambda *a, **k: SimpleNamespace(base=torch.nn.Linear(1, 1),
                                                                                   device=CPU, interval_s=4.0))
    order = []
    monkeypatch.setattr(campaign_train, "replace", lambda c, **k: (order.append("moved"), c)[1])
    monkeypatch.setattr(campaign_train, "Speakers", Workers)
    monkeypatch.setattr(speaker_workers, "available_memory", lambda device: (order.append("read"),
                                                                        {"host": 64 << 30, "gpu": None})[1])
    monkeypatch.setattr(campaign_train, "campaign_model", lambda out, context, settings, stage: ("the round's model", None))
    monkeypatch.setattr(campaign_train, "require_workers_fit", lambda speakers, context, settings, round_, model: (
        measured.append(speakers.workers), model == "the round's model" or pytest.fail(model),
        _measure(speakers.workers))[2])
    monkeypatch.setattr(campaign_train, "run_campaign", lambda *a, **k: None)
    out = tmp_path / "campaign"

    def launch(rounds, workers, *more):
        argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor",
                str(tmp_path / "e"), "--windows", str(tmp_path / "w"), "--out", str(out), "--rounds", str(rounds),
                "--batch-windows", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
                "--weight-decay", "0", "--update-groups", "1", "--data-sentences", "1", "--select-per-airport", "1",
                "--traffic-hidden", "16", "--traffic-heads", "4", "--select-seed", "1",
                "--device", "cpu", *(["--speak-workers", str(workers)] if workers > 1 else []), *more]
        assert _train(argv + [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]) == 0
        return json.loads((out / "campaign.json").read_text())

    first = launch(1, 3)
    assert measured == [3] and len(first["measures"]) == 1 and first["measures"][0]["device"] == "cpu"
    assert first["fit"]["measure"] == 0 and first["fit"]["measured"] is True
    again = launch(2, 2)                                                          # fewer workers: the record read
    assert order[-2:] == ["read", "moved"]                     # the free memory read before the GPU is used
    assert measured == [3] and again["resumed"][-1]["fit"] == {
        "measure": 0, "measured": False, "speak_workers": 2, "cpu_workers": 0, "available": {"host": 64 << 30, "gpu": None}}
    more = launch(2, 4)                                                           # more than it admitted
    assert measured == [3, 4] and len(more["measures"]) == 2 and more["resumed"][-1]["fit"]["measure"] == 1
    assert launch(2, 1)["resumed"][-1]["fit"] is None                             # no workers
    record = json.loads((out / "campaign.json").read_text())
    del record["measures"]                                                        # a record from before D167
    (out / "campaign.json").write_text(json.dumps(record))
    older = launch(2, 2)
    assert measured == [3, 4, 2] and len(older["measures"]) == 1 and older["resumed"][-1]["fit"]["measured"] is True
    (out / "round_0").mkdir()                                     # D185: a round left half done, restarted by name
    restarted = launch(2, 1, "--restart-round")
    assert restarted["resumed"][-1]["restart_round"] is True and len(restarted["aborted"]) == 1


def test_a_start_is_named_by_both_options_and_a_formal_campaign_takes_no_smoke_start(tmp_path, monkeypatch, capsys):
    """`campaign_train --start-campaign --start-round`: refused by name before anything is opened when one is missing, the
    round is not done or the source is a smoke campaign under a formal one."""
    source = tmp_path / "source"
    (source / "round_0").mkdir(parents=True)
    (source / "round_0" / "checkpoint.pt").write_bytes(b"weights")
    (source / "campaign.json").write_text(json.dumps({"schema": round_settings.CAMPAIGN_SCHEMA, "inputs": {"smoke": True}}))
    argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor", str(tmp_path / "e"),
            "--windows", str(tmp_path / "w"), "--out", str(tmp_path / "campaign"), "--rounds", "1",
            "--batch-windows", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3", "--weight-decay", "0",
            "--update-groups", "1", "--data-sentences", "1", "--select-per-airport", "1", "--traffic-hidden", "16",
            "--traffic-heads", "4", "--select-seed", "1"]
    argv += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    monkeypatch.setattr(campaign_train, "git_state", lambda: (_ for _ in ()).throw(RuntimeError("past the options")))
    for more, says in ((["--start-campaign", str(source)], "go together"),
                       (["--start-campaign", str(source), "--start-round", "0"], "smoke campaign"),
                       (["--start-campaign", str(source), "--start-round", "1", "--smoke"], "no checkpoint of round 1")):
        with pytest.raises(SystemExit):
            _train(argv + more)
        assert says in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="past the options"):                  # a smoke may start from a smoke
        _train(argv + ["--start-campaign", str(source), "--start-round", "0", "--smoke"])
    assert not (tmp_path / "campaign").exists()


def test_stage_c_s_pass_clips_and_passes_as_its_settings_say(monkeypatch):
    """D168, D169: stage C's pass (`STAGE_C`) hands `Settings.clip_norm` to `post.loss.passes` and
    makes `Settings.epochs` passes, each with its own numbers (`pass_orders`); stage D's (its settings name neither)
    clips nothing and makes one pass."""
    from ts_transformer.campaign.multi_round import stage_d

    seen, numbers = [], []
    monkeypatch.setattr(round_pass, "passes", lambda model, base, optimizer, each, step=None, clip_norm=None: (
        seen.append((clip_norm, len(each))), [list(pairs) for pairs in each])[1])
    monkeypatch.setattr(round_pass, "update_pairs", lambda directory, data, settings, rng, device, **k: (
        numbers.append(rng), [])[1])
    context = SimpleNamespace(base=None, data=None, device=CPU, interval_s=4.0, pass_draws_on="cpu")
    settings = _settings(clip_norm=0.5, epochs=2)
    rng = np.random.default_rng([1337, 0, 1])
    assert round_loop.STAGE_C.train(None, context, None, None, settings, rng) == {
        "updates": 0, "passes": [{"updates": 0}, {"updates": 0}], "update_rows": [[], []]}   # D219 (4): the rows
    assert numbers[-2] is rng and numbers[-1] is not rng
    stage_d().train(None, context, None, None, SimpleNamespace(data_weight=1.0, group_weight=EQUAL, clip_norm=2.0,
                                                               dual_clip=None, epochs=1, reversal_weight=0.0,
                                                               waste_weight=0.0, late_weight=0.0, shortfall_weight=0.0,
                                                               windows_per_piece=1, piece_gib=None,
                                                               carry_groups=False, kl_weight=round_pass.KL_WEIGHT),
                    np.random.default_rng(0))
    assert seen == [(0.5, 2), (2.0, 1)]                        # stage D's clip: its own setting (D219 (1))


def test_stage_c_s_pass_hands_its_data_weight_to_each_update(monkeypatch):
    """The user, 2026-11-02: `Settings.data_weight` reaches `post.loss.update_step` through stage C's pass; its default
    is `DATA_WEIGHT` (the behaviour before it, also for a record without it); a negative weight is refused by name."""
    weights = []
    monkeypatch.setattr(round_pass, "update_step", lambda *args, data_weight, dual_clip, kl_weight: weights.append(
        (data_weight, kl_weight)))
    monkeypatch.setattr(round_pass, "passes", lambda model, base, optimizer, each, step=None, clip_norm=None: (
        step(), [list(pairs) for pairs in each])[1])
    monkeypatch.setattr(round_pass, "update_pairs", lambda *args, **kwargs: [])
    context = SimpleNamespace(base=None, data=None, device=CPU, interval_s=4.0, pass_draws_on="cpu")
    for settings in (_settings(), _settings(data_weight=0.0)):
        round_loop.STAGE_C.train(None, context, None, None, settings, np.random.default_rng(0))
    assert weights == [(round_pass.DATA_WEIGHT, round_pass.KL_WEIGHT), (0.0, round_pass.KL_WEIGHT)]  # stage C: none
    assert "data_weight" in round_loop.SETTINGS_ADDED
    with pytest.raises(ValueError, match="data_weight"):
        _settings(data_weight=-1.0)


def test_a_formal_campaign_needs_a_clean_tree(tmp_path, monkeypatch):
    """Refused before anything is opened: a tree with changes (unless a smoke). Its intent is not checked here (the
    user, 2026-10-07): a clean tree goes on to the checks."""
    argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor", str(tmp_path / "e"),
            "--windows", str(tmp_path / "w"), "--procedure-root", str(tmp_path / "cifp"),
            "--out", str(tmp_path / "no_such_campaign_20991231"), "--rounds", "1", "--batch-windows", "1",
            "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3", "--weight-decay", "0", "--update-groups", "1",
            "--data-sentences", "1", "--select-per-airport", "1", "--traffic-hidden", "16", "--traffic-heads", "4",
            "--select-seed", "1"]
    argv += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    monkeypatch.setattr(campaign_train, "git_state", lambda: {"head": "x", "dirty": True})
    with pytest.raises(SystemExit):
        _train(argv)
    monkeypatch.setattr(campaign_train, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(campaign_train, "require_conforming_closed_loop",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("checked")))
    with pytest.raises(RuntimeError, match="checked"):                 # no intent asked for: on to the checks
        _train(argv)
    assert not (tmp_path / "no_such_campaign_20991231").exists()


def test_a_formal_campaign_checks_its_base_and_a_smoke_does_not(tmp_path, monkeypatch):
    """`campaign_train` opens the context with ``formal`` true for a formal campaign, false for a smoke (D132)."""
    asked = []
    monkeypatch.setattr(campaign_train, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(campaign_train, "require_conforming_closed_loop", lambda *a: (None, {"checks": {}}, None))
    monkeypatch.setattr(campaign_train, "checked_edges", lambda path: None)

    def stop(*a, formal, **k):
        asked.append(formal)
        raise RuntimeError("opened")

    monkeypatch.setattr(campaign_train, "open_context", stop)
    argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor", str(tmp_path / "e"),
            "--windows", str(tmp_path / "w"), "--procedure-root", str(tmp_path / "cifp"),
            "--out", str(tmp_path / "campaign_20991231"), "--rounds", "1", "--batch-windows", "1",
            "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3", "--weight-decay", "0", "--update-groups", "1",
            "--data-sentences", "1", "--select-per-airport", "1", "--traffic-hidden", "16", "--traffic-heads", "4",
            "--select-seed", "1"]
    argv += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    for extra in ([], ["--smoke"]):
        with pytest.raises(RuntimeError, match="opened"):
            _train(argv + extra)
    assert asked == [True, False] and not (tmp_path / "campaign_20991231").exists()


def test_d221_stage_cs_grpo_takes_at_least_two_draws():
    """D221: GRPO is stage C's method, with at least two draws a window."""
    assert _settings().method == round_settings.GRPO
    with pytest.raises(ValueError, match="at least 2"):
        _settings(continuations=1)


def test_the_archived_methods_and_their_settings_are_refused_by_name():
    """Branch training (D94, P55), the landed sentences (P49) and the value function (D171) are archived: a campaign of
    any is refused by name, and their settings, which every campaign records, are accepted only at their values
    without them; the branch options are gone."""
    with pytest.raises(ValueError, match="none of"):
        _settings(method="other")
    for method in round_settings.ARCHIVED_METHODS:
        with pytest.raises(ValueError, match=f"method {method!r} is archived"):
            _settings(method=method)
    for field, value in (("value_lr", 1e-4), ("value_warmup", 0), ("advantage_centering", True), ("value_epochs", 1)):
        with pytest.raises(ValueError, match="archived value method"):
            _settings(**{field: value})
    for field, value in (("segment_only", True), ("branch_every_s", 60.0)):
        with pytest.raises(ValueError, match="archived branch method"):
            _settings(**{field: value})


def test_the_settings_every_campaign_held_are_each_stage_s_defaults():
    """The user, 2026-11-06 (readability item 5): the settings every campaign has held are the defaults of
    `campaign_train`'s command line — of both stages: the weight decay 0.01, the compressed windows 0; stage C: 64 data
    sentences, 200 select windows an airport, the front copied, 64 windows a batch, the traffic shape 64 wide with 4
    heads, the select seed 1337; stage D: 100 select windows an airport, the front merged, the spans 300, 600 and
    1200 s with 64, 32 and 24 rows a batch, the select seed 2035 (since D219) and the joint module's 4 heads (since
    D264); stage D has no data term (the user, 2026-11-17)."""
    def parsed(stage):
        parser = campaign_train._parser(stage)
        argv = [part for action in parser._actions if action.required
                for part in (action.option_strings[0], stage if action.dest == "stage" else "1")]
        return vars(parser.parse_args(argv))

    shared = {"weight_decay": 0.01, "windows_compressed": 0}
    c, d = parsed("C"), parsed("D")
    assert {key: c[key] for key in shared} == shared == {key: d[key] for key in shared}
    assert ({key: c[key] for key in ("select_per_airport", "front_attention", "batch_windows", "traffic_hidden",
                                      "traffic_heads", "select_seed", "data_sentences")}
            == {"select_per_airport": 200, "front_attention": "copied", "batch_windows": 64, "traffic_hidden": 64,
                "traffic_heads": 4, "select_seed": 1337, "data_sentences": 64})
    assert ({key: d[key] for key in ("select_per_airport", "front_attention", "spans_s", "batch_rows", "select_seed",
                                      "joint_heads")}
            == {"select_per_airport": 100, "front_attention": "merged", "spans_s": [300.0, 600.0, 1200.0],
                "batch_rows": [64, 32, 24], "select_seed": 2035, "joint_heads": 4})
    assert "data_sentences" not in d and "data_weight" not in d


def test_stage_c_refuses_shared_speaking(tmp_path, capsys):
    """`--shared-speaking` is stage D's (`campaign_helper`): stage C refuses it by name before anything is opened."""
    argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor", str(tmp_path / "e"),
            "--windows", str(tmp_path / "w"), "--out", str(tmp_path / "campaign"), "--rounds", "1",
            "--batch-windows", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3", "--weight-decay", "0",
            "--update-groups", "1", "--data-sentences", "1", "--select-per-airport", "1", "--traffic-hidden", "16",
            "--traffic-heads", "4", "--select-seed", "1", "--shared-speaking"]
    argv += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    with pytest.raises(SystemExit):
        _train(argv)
    assert "no helper speaks stage C" in capsys.readouterr().err
