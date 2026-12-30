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
    monkeypatch.setattr(campaign_train, "open_context", lambda *a, **k: (opened.append(a[1].type),
                                                                     SimpleNamespace(base=base, device=a[1],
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
                                                               waste_weight=0.0, shortfall_weight=0.0,
                                                               shortfall_credit="tied", window_samples="per_aircraft",
                                                               start_scores="read",
                                                               windows_per_piece=1, piece_gib=None,
                                                               carry_groups=False, kl_weight=round_pass.KL_WEIGHT),
                    np.random.default_rng(0))
    assert seen == [(0.5, 2), (2.0, 1)]                        # stage D's clip: its own setting (D219 (1))


def test_stage_c_s_pass_hands_its_dual_clip_to_each_update(monkeypatch):
    """The user 2026-12-08: stage C's pass hands `Settings.dual_clip` to each update (`round_pass.pass_parts`); a dual
    clip of 1 or less is refused by name."""
    seen = []
    monkeypatch.setattr(round_loop, "train_pass", lambda *args, **options: seen.append(options["dual_clip"]) or {})
    round_loop.STAGE_C.train(None, None, None, None, _settings(dual_clip=3.0), None)
    assert seen == [3.0]
    with pytest.raises(ValueError, match="dual_clip 1.0"):
        _settings(dual_clip=1.0)


def test_stage_c_s_pass_hands_its_data_weight_to_each_update(monkeypatch):
    """The user, 2026-11-02: `Settings.data_weight` reaches `post.loss.update_step` through stage C's pass; its default
    is `DATA_WEIGHT` (the behaviour before it, also for a record without it); a negative weight is refused by name."""
    weights = []
    monkeypatch.setattr(round_pass, "update_step", lambda *args, data_weight, dual_clip, kl_weight, distil_weight, kl_easy_weight: weights.append(
        (data_weight, kl_weight)))
    monkeypatch.setattr(round_pass, "passes", lambda model, base, optimizer, each, step=None, clip_norm=None: (
        step(), [list(pairs) for pairs in each])[1])
    monkeypatch.setattr(round_pass, "update_pairs", lambda *args, **kwargs: [])
    context = SimpleNamespace(base=None, data=None, device=CPU, interval_s=4.0, pass_draws_on="cpu")
    for settings in (_settings(), _settings(data_weight=0.0)):
        round_loop.STAGE_C.train(None, context, None, None, settings, np.random.default_rng(0))
    assert weights == [(round_pass.DATA_WEIGHT, round_pass.KL_WEIGHT), (0.0, round_pass.KL_WEIGHT)]
    with pytest.raises(ValueError, match="data_weight"):
        _settings(data_weight=-1.0)


def test_stage_c_s_data_readout_defaults_to_no_read_at_weight_0_and_on_reads_the_data_term(monkeypatch):
    """The user 2026-11-28: `Settings.data_readout` defaults to False — at ``data_weight`` 0 the pass gets no data
    (``update_pairs``' data None: no batch, no forward); True reads it there as a readout; above weight 0 the data term
    is read either way; ``--data-readout`` sets it."""
    data = []
    monkeypatch.setattr(round_pass, "passes", lambda model, base, optimizer, each, step=None, clip_norm=None: [
        list(pairs) for pairs in each])
    monkeypatch.setattr(round_pass, "update_pairs", lambda directory, given, *args, **kwargs: data.append(given) or [])
    context = SimpleNamespace(base=None, data="the data", device=CPU, interval_s=4.0, pass_draws_on="cpu")
    assert _settings().data_readout is False
    for settings in (_settings(data_weight=0.0), _settings(data_weight=0.0, data_readout=True),
                     _settings(data_weight=0.5)):
        round_loop.STAGE_C.train(None, context, None, None, settings, np.random.default_rng(0))
    assert data == [None, "the data", "the data"]
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    parser = campaign_train._parser("C")
    assert not campaign_train.stage_c_settings(parser.parse_args(required + ["--data-weight", "0"]), None).data_readout
    assert campaign_train.stage_c_settings(parser.parse_args(required + ["--data-weight", "0",
                                                                         "--data-readout"]), None).data_readout


def test_stage_c_s_pass_hands_its_kl_weight_to_each_update(monkeypatch):
    """The user, 2026-11-22: `Settings.kl_weight` (``--kl-weight``) reaches `post.loss.update_step` through stage C's
    pass; its default is `KL_WEIGHT` (the behaviour before it, also for a record without it); a negative weight is
    refused by name."""
    weights = []
    monkeypatch.setattr(round_pass, "update_step", lambda *args, data_weight, dual_clip, kl_weight, distil_weight, kl_easy_weight: weights.append(
        kl_weight))
    monkeypatch.setattr(round_pass, "passes", lambda model, base, optimizer, each, step=None, clip_norm=None: (
        step(), [list(pairs) for pairs in each])[1])
    monkeypatch.setattr(round_pass, "update_pairs", lambda *args, **kwargs: [])
    context = SimpleNamespace(base=None, data=None, device=CPU, interval_s=4.0, pass_draws_on="cpu")
    for settings in (_settings(), _settings(kl_weight=0.001)):
        round_loop.STAGE_C.train(None, context, None, None, settings, np.random.default_rng(0))
    assert weights == [round_pass.KL_WEIGHT, 0.001]
    from ts_transformer.campaign import window_training_export
    assert window_training_export.STAGE_C.kl_weight(_settings(kl_weight=0.001)) == 0.001   # the Training view's number
    with pytest.raises(ValueError, match="kl_weight"):
        _settings(kl_weight=-1.0)


def test_d325_the_shortfall_credit_defaults_to_tied_is_checked_parses_and_reaches_the_pass(monkeypatch):
    """D325: the setting ``shortfall_credit`` defaults to the behaviour before it (`TIED`; a record without it reads so),
    a name of none of the credits is refused, `ROWS` only with a margin and the group weight equal; the flag reaches
    it; the pass hands each update ``shortfall_rows`` only under `ROWS`, and the pass's memory measure the same."""
    assert _settings().shortfall_credit == round_settings.TIED
    rows = dict(shortfall_credit=round_settings.ROWS, shortfall_margin=1.0, shortfall_weight=0.02, group_weight=EQUAL)
    assert _settings(**rows).shortfall_credit == round_settings.ROWS
    for wrong, match in (({"shortfall_credit": "every"}, "shortfall_credit 'every' is none of"),
                         ({**rows, "shortfall_margin": 0.0, "shortfall_weight": 0.0}, r"'rows' \(D325\) only with"),
                         ({**rows, "group_weight": "spread"}, r"'rows' \(D325\) only with")):
        with pytest.raises(ValueError, match=match):
            _settings(**wrong)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    assert campaign_train.stage_c_settings(parser.parse_args(required), None).shortfall_credit == round_settings.TIED
    flags = ["--shortfall-credit", "rows", "--shortfall-margin", "1", "--group-weight", "equal"]
    assert campaign_train.stage_c_settings(parser.parse_args(required + flags), None).shortfall_credit == "rows"
    # the shortfall per record time (the user 2026-11-28): seconds by default (a record without it reads so), the flag
    # reaches it, only with a margin
    assert _settings().shortfall_scale == "seconds"
    assert campaign_train.stage_c_settings(parser.parse_args(required + flags + ["--shortfall-scale", "per_record"]),
                                           None).shortfall_scale == "per_record"
    with pytest.raises(ValueError, match="'per_record' only with a shortfall_margin"):
        _settings(shortfall_scale="per_record")
    handed = []
    monkeypatch.setattr(round_pass, "update_pairs", lambda *args, **kwargs: handed.append(kwargs) or [])
    monkeypatch.setattr(round_pass, "passes", lambda model, base, optimizer, each, step=None, clip_norm=None: [
        list(pairs) for pairs in each])
    context = SimpleNamespace(base=None, data=None, device=CPU, interval_s=4.0, pass_draws_on="cpu")
    for settings in (_settings(), _settings(**rows)):
        round_loop.STAGE_C.train(None, context, None, None, settings, np.random.default_rng(0))
    assert [(k["shortfall_weight"], k["shortfall_rows"]) for k in handed] == [(0.0, False), (0.02, True)]
    measured = []
    monkeypatch.setattr(round_loop, "pass_memory_of", lambda *args, tied, easy: measured.append(tied))
    round_loop.STAGE_C.pass_memory(None, _settings(**rows), None, None)
    assert measured == [(0.0, 0.0, 0.02, True)]


def test_the_decay_scope_the_update_order_and_the_start_scores_defaults_are_checked_and_parse():
    """The user 2026-11-28: ``decay_scope`` (`prior.train.DECAY_SCOPES`) defaults to `weights` (biases, norm gains
    and embeddings not decayed); ``update_order`` (`UPDATE_ORDERS`) and ``start_scores`` (`post.loss.START_SCORES`)
    default to the files in the order drawn and the speaker's recorded scores; another name is refused by name, and
    the flags reach stage C's settings and stage D's (and the pass: ``start_recorded``); stage D's window samples are
    one a window when the command line gives ``--piece-gib``, one an aircraft otherwise."""
    from ts_transformer.campaign import multi_round

    assert (_settings().decay_scope, _settings().update_order, _settings().start_scores) == (
        "weights", round_settings.DRAWN, "recorded")
    for wrong, match in (({"decay_scope": "norms"}, "decay_scope 'norms'"), ({"update_order": "kinds"}, "update_order"),
                         ({"start_scores": "cached"}, "start_scores 'cached'")):
        with pytest.raises(ValueError, match=match):
            _settings(**wrong)
    flags = ["--decay-scope", "all", "--update-order", "shuffled", "--start-scores", "read"]
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    plain = campaign_train.stage_c_settings(campaign_train._parser("C").parse_args(required), None)
    assert plain.decay_scope == _settings().decay_scope == "weights"
    c = campaign_train.stage_c_settings(campaign_train._parser("C").parse_args(required + flags), None)
    assert (c.decay_scope, c.update_order, c.start_scores) == ("all", round_settings.SHUFFLED, "read")
    d_args = campaign_train._parser("D").parse_args([x if x != "C" else "D" for x in required] + flags
                                                    + ["--spans-s", "300", "--batch-rows", "1"])
    d = multi_round.settings_from(d_args, {"campaign": "c", "round": 0, "checkpoint_sha256": "0" * 64})
    assert (d.decay_scope, d.update_order, d.start_scores) == ("all", round_settings.SHUFFLED, "read")
    d_plain = multi_round.settings_from(campaign_train._parser("D").parse_args(
        [x if x != "C" else "D" for x in required] + ["--spans-s", "300", "--batch-rows", "1"]),
        {"campaign": "c", "round": 0, "checkpoint_sha256": "0" * 64})
    assert (d_plain.decay_scope, d_plain.start_scores, d_plain.window_samples) == ("weights", "recorded", "per_aircraft")
    d_pieces = multi_round.settings_from(campaign_train._parser("D").parse_args(
        [x if x != "C" else "D" for x in required] + ["--spans-s", "300", "--batch-rows", "1", "--piece-gib", "2"]),
        {"campaign": "c", "round": 0, "checkpoint_sha256": "0" * 64})
    assert d_pieces.window_samples == "per_window"
    options = SimpleNamespace(interval_s=4.0, piece_memory=None)
    assert multi_round.pass_options(options, d)["start_recorded"] is False
    assert multi_round.pass_options(options, d_plain)["start_recorded"] is True


def test_d290_stage_c_s_failed_extra_draws_default_to_none_are_checked_and_parse():
    """D290 in stage C (the user 2026-11-27): ``failed_extra_draws`` defaults to the behaviour before it (0, none added;
    a record without it reads so), a negative count is refused by name, and the flag reaches it."""
    assert _settings().failed_extra_draws == 0
    assert _settings(failed_extra_draws=56).failed_extra_draws == 56
    with pytest.raises(ValueError, match=r"failed_extra_draws -1 \(D290\)"):
        _settings(failed_extra_draws=-1)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    assert campaign_train.stage_c_settings(parser.parse_args(required), None).failed_extra_draws == 0
    assert campaign_train.stage_c_settings(parser.parse_args(required + ["--failed-extra-draws", "56"]),
                                           None).failed_extra_draws == 56


def test_stage_c_s_failed_extra_temperature_defaults_to_1_is_checked_and_parses():
    """The added runs' temperature (the user 2026-12-12): 1 by default (every campaign's before), above 0, other than 1
    only with added runs (refused by name), and the flag reaches it."""
    assert _settings().failed_extra_temperature == 1.0
    assert _settings(failed_extra_draws=16, failed_extra_temperature=2.0).failed_extra_temperature == 2.0
    for bad in ({"failed_extra_temperature": 2.0}, {"failed_extra_draws": 16, "failed_extra_temperature": 0.0}):
        with pytest.raises(ValueError, match="failed_extra_temperature"):
            _settings(**bad)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    assert campaign_train.stage_c_settings(parser.parse_args(required), None).failed_extra_temperature == 1.0
    given = required + ["--failed-extra-draws", "16", "--failed-extra-temperature", "2"]
    assert campaign_train.stage_c_settings(parser.parse_args(given), None).failed_extra_temperature == 2.0


def test_stage_c_s_failed_extra_landed_defaults_to_0_is_checked_parses_and_reaches_the_round(monkeypatch):
    """The added runs for hard windows (the user 2026-12-18): ``failed_extra_landed`` 0 by default (failed in every
    run); below 0, not below the continuations, or above 0 without added runs refused by name; the flag reaches the
    settings and stage C's round hands it to `sampled_round`."""
    from ts_transformer.campaign import round_speak

    assert _settings().failed_extra_landed == 0
    assert _settings(failed_extra_draws=16, failed_extra_landed=1).failed_extra_landed == 1
    for bad in ({"failed_extra_draws": 16, "failed_extra_landed": -1},
                {"failed_extra_draws": 16, "failed_extra_landed": _settings().continuations},
                {"failed_extra_landed": 1}):
        with pytest.raises(ValueError, match="failed_extra_landed"):
            _settings(**bad)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1", "--continuations", "8"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    assert campaign_train.stage_c_settings(parser.parse_args(required), None).failed_extra_landed == 0
    given = required + ["--failed-extra-draws", "16", "--failed-extra-landed", "2"]
    assert campaign_train.stage_c_settings(parser.parse_args(given), None).failed_extra_landed == 2

    class Stop(Exception):
        pass

    def caught(*args, **options):
        raise Stop(options)

    monkeypatch.setattr(round_speak, "sampled_round", caught)
    context = SimpleNamespace(start_loop=lambda split, batch: None, loop_inputs=lambda split: None)
    with pytest.raises(Stop) as stop:
        round_speak.speak_batch(None, context, [object()], [0], _settings(failed_extra_draws=16, failed_extra_landed=1),
                                0, None, 0)
    assert stop.value.args[0]["failed_extra_landed"] == 1


def test_stage_c_s_failed_extra_heated_defaults_to_all_is_checked_and_parses():
    """The added runs' heated columns (the user 2026-12-13): "all" by default (every campaign's before), a name of
    `grpo_round.HEATED`, other than "all" only at a temperature other than 1 (refused by name), and the flag reaches
    it."""
    assert _settings().failed_extra_heated == "all"
    hot = {"failed_extra_draws": 16, "failed_extra_temperature": 2.0}
    assert _settings(**hot, failed_extra_heated="heading-speed").failed_extra_heated == "heading-speed"
    for bad in ({"failed_extra_draws": 16, "failed_extra_heated": "heading-speed"},
                {**hot, "failed_extra_heated": "heading"}):
        with pytest.raises(ValueError, match="failed_extra_heated"):
            _settings(**bad)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    assert campaign_train.stage_c_settings(parser.parse_args(required), None).failed_extra_heated == "all"
    given = required + ["--failed-extra-draws", "16", "--failed-extra-temperature", "2",
                        "--failed-extra-heated", "heading-speed"]
    assert campaign_train.stage_c_settings(parser.parse_args(given), None).failed_extra_heated == "heading-speed"


def test_stage_c_s_success_term_defaults_to_none_is_checked_parses_and_reaches_the_pass(monkeypatch):
    """The success term (the user 2026-12-17): weight 0 and share 0.25 by default; a weight below 0 or a share outside
    (0, 1] refused by name, and a weight above 0 with added runs drawn at another temperature or a forced go-around;
    the flags reach the settings, and stage C's pass takes the weight and the share (None at weight 0)."""
    from ts_transformer.campaign import round_loop

    assert (_settings().distil_weight, _settings().distil_share) == (0.0, 0.25)
    assert _settings(distil_weight=1.0, failed_extra_draws=16).distil_weight == 1.0
    for bad in ({"distil_weight": -1.0}, {"distil_share": 0.0}, {"distil_share": 1.5}):
        with pytest.raises(ValueError, match="distil_share"):
            _settings(**bad)
    with pytest.raises(ValueError, match="failed_extra_temperature"):
        _settings(distil_weight=1.0, failed_extra_draws=16, failed_extra_temperature=2.0)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    parsed = campaign_train.stage_c_settings(parser.parse_args(required + ["--distil-weight", "1",
                                                                            "--distil-share", "0.5"]), None)
    assert (parsed.distil_weight, parsed.distil_share) == (1.0, 0.5)
    asked = []
    monkeypatch.setattr(round_loop, "train_pass", lambda *args, **options: asked.append(options))
    for weight, share in ((0.0, None), (1.0, 0.25)):
        round_loop.STAGE_C.train(None, None, None, None, _settings(distil_weight=weight), None)
        assert (asked[-1]["distil_weight"], asked[-1]["distil_share"]) == (weight, share)


def test_stage_c_s_kl_reference_defaults_to_the_base_is_checked_parses_and_reaches_the_pass(monkeypatch):
    """The KL term's model (the user 2026-12-17): the base by default; a name of no reference, or the start without a
    start, refused by name; the flag reaches the settings; stage C's pass takes None for the base and the campaign's
    start model, frozen, for the start."""
    from ts_transformer.campaign import round_loop

    assert _settings().kl_reference == "base"
    for bad in ({"kl_reference": "prior"}, {"kl_reference": "start"}):
        with pytest.raises(ValueError, match="kl_reference"):
            _settings(**bad)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    parsed = campaign_train.stage_c_settings(parser.parse_args(required + ["--kl-reference", "start"]),
                                             {"campaign": "c", "round": 7, "checkpoint_sha256": "0"})
    assert parsed.kl_reference == "start"
    asked = []
    monkeypatch.setattr(round_loop, "train_pass", lambda *args, **options: asked.append(options))
    round_loop.STAGE_C.train(None, None, None, None, _settings(), None)
    assert asked[-1]["kl_reference"] is None
    start = torch.nn.Linear(2, 2)

    def built(context, settings):
        torch.manual_seed(0)                       # as the start's build does (`traffic_model`)
        return start, None

    monkeypatch.setattr(round_loop, "campaign_start", built)
    settings = _settings(kl_reference="start", start={"campaign": "c", "round": 7, "checkpoint_sha256": "0"})
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    round_loop.STAGE_C.train(None, SimpleNamespace(device=torch.device("cpu")), None, None, settings, None)
    assert torch.equal(torch.random.get_rng_state(), before)     # the pass keeps the round's own seed
    assert asked[-1]["kl_reference"] is start and not start.training
    assert not any(p.requires_grad for p in start.parameters())


REQUIRED = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--out", "o",
            "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4", "--weight-decay", "0",
            "--update-groups", "1", *(x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1"))]


def test_stage_c_s_hard_list_defaults_to_none_is_checked_and_parses(tmp_path):
    """The hard list (the user 2026-12-28): none by default; the list and its counts go together, a count of every kind,
    not all zero; the flags record the file's bytes."""
    from io_utils import file_sha256

    assert (_settings().hard_list, _settings().hard_per_kind) == (None, None)
    counts, listed = dict.fromkeys(KINDS, 1), {"path": "p", "sha256": "0"}
    assert _settings(hard_list=listed, hard_per_kind=counts).hard_per_kind == counts
    for bad in ({"hard_list": listed}, {"hard_per_kind": counts}):
        with pytest.raises(ValueError, match="go together"):
            _settings(**bad)
    for bad in (dict.fromkeys(KINDS, 0), {**counts, "real": -1}, {"real": 1}):
        with pytest.raises(ValueError, match="a count of each kind"):
            _settings(hard_list=listed, hard_per_kind=bad)
    parse = lambda *more: campaign_train.stage_c_settings(campaign_train._parser("C").parse_args([*REQUIRED, *more]), None)
    assert parse().hard_list is None and parse().hard_per_kind is None
    path = tmp_path / "hard_windows.json"
    path.write_text("{}")
    held = parse("--hard-list", str(path), "--hard-windows-real", "3", "--hard-windows-b", "2")
    assert held.hard_list == {"path": str(path), "sha256": file_sha256(path)}
    assert held.hard_per_kind == {**dict.fromkeys(KINDS, 0), "real": 3, "B": 2}
    for bad in (["--hard-list", str(path)], ["--hard-windows-real", "3"]):
        with pytest.raises(ValueError, match="hard_per_kind|go together"):
            parse(*bad)


def test_stage_c_s_taught_pass_defaults_to_none_is_checked_parses_and_runs_after_the_pass(monkeypatch):
    """The taught pass (the user 2026-12-28): rate 0, no pass, by default; a rate only with added runs at temperature 1,
    without the success term; it runs after the round's pass, toward the pass's KL reference, its record beside it."""
    with_runs = {"failed_extra_draws": 16, "teach_lr": 1e-5}
    assert _settings().teach_lr == 0.0 and _settings(**with_runs).teach_lr == 1e-5
    for bad in ({"teach_lr": -1.0}, {"teach_lr": 1e-5}, {**with_runs, "failed_extra_temperature": 2.0},
                {**with_runs, "distil_weight": 1.0}):
        with pytest.raises(ValueError, match="teach_lr"):
            _settings(**bad)
    parsed = campaign_train._parser("C").parse_args([*REQUIRED, "--failed-extra-draws", "16", "--teach-lr", "1e-5"])
    assert campaign_train.stage_c_settings(parsed, None).teach_lr == 1e-5
    order = []
    monkeypatch.setattr(round_loop, "train_pass", lambda *args, **options: order.append("pass") or {"updates": 1})
    monkeypatch.setattr(round_loop, "taught_pass", lambda model, reference, *args: order.append(reference) or {"windows": 2})
    context = SimpleNamespace(base="the base")
    assert round_loop.STAGE_C.train(None, context, None, None, _settings(), None) == {"updates": 1}
    assert order == ["pass"]
    assert round_loop.STAGE_C.train(None, context, None, None, _settings(**with_runs), None) == {
        "updates": 1, "taught": {"windows": 2}}
    assert order == ["pass", "pass", "the base"]


def test_stage_c_s_shortfall_and_waste_settings_default_to_none_are_checked_parse_and_reach_the_pass(monkeypatch):
    """Stage C's margin shortfall and spacing waste (the user 2026-11-23; stage D's D301, D277, D282, D298): the six
    settings default to the behaviour before them (none counted, none charged; a record without them reads so); a
    negative value, a waste reference of none of the references, a cap not above 0 and a shortfall weight without a
    margin are refused by name; the flags reach them; the pass hands each update the two weights."""
    plain = _settings()
    assert (plain.shortfall_margin, plain.shortfall_weight, plain.waste_weight, plain.waste_margin,
            plain.waste_reference, plain.waste_cap) == (0.0, 0.0, 0.0, 0.0, "record", None)
    assert _settings(shortfall_margin=0.2).shortfall_weight == 0.0                 # counted and read, not charged
    for wrong, match in (({"shortfall_weight": 0.05}, r"shortfall_weight 0.05 \(D301\)"),
                         ({"shortfall_weight": -0.05, "shortfall_margin": 0.2}, r"shortfall_weight -0.05 \(D301\)"),
                         ({"shortfall_margin": -0.2}, r"shortfall_margin -0.2 \(D301\)"),
                         ({"waste_weight": -0.01}, r"waste_weight -0.01 \(D277\)"),
                         ({"waste_margin": -0.2}, r"waste_margin -0.2 \(D282\)"),
                         ({"waste_reference": "queue"}, r"waste_reference 'queue' \(D298\)"),
                         ({"waste_cap": 0.0}, r"waste_cap 0 \(D298\)")):
        with pytest.raises(ValueError, match=match):
            _settings(**wrong)
    parser = campaign_train._parser("C")
    required = ["--stage", "C", "--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w",
                "--out", "o", "--rounds", "1", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-4",
                "--weight-decay", "0", "--update-groups", "1"]
    required += [x for kind in KINDS for x in (f"--windows-{kind.lower()}", "1")]
    unset = campaign_train.stage_c_settings(parser.parse_args(required), None)
    assert (unset.shortfall_margin, unset.shortfall_weight, unset.waste_weight, unset.waste_margin,
            unset.waste_reference, unset.waste_cap) == (0.0, 0.0, 0.0, 0.0, "record", None)
    flags = ["--shortfall-margin", "0.2", "--shortfall-weight", "0.05", "--waste-weight", "0.01", "--waste-margin",
             "0.2", "--waste-reference", "leader", "--waste-cap", "1"]
    parsed = campaign_train.stage_c_settings(parser.parse_args(required + flags), None)
    assert (parsed.shortfall_margin, parsed.shortfall_weight, parsed.waste_weight, parsed.waste_margin,
            parsed.waste_reference, parsed.waste_cap) == (0.2, 0.05, 0.01, 0.2, "leader", 1.0)
    handed = []
    monkeypatch.setattr(round_pass, "update_pairs", lambda *args, **kwargs: handed.append(kwargs) or [])
    monkeypatch.setattr(round_pass, "passes", lambda model, base, optimizer, each, step=None, clip_norm=None: [
        list(pairs) for pairs in each])
    context = SimpleNamespace(base=None, data=None, device=CPU, interval_s=4.0, pass_draws_on="cpu")
    for settings in (plain, parsed):
        round_loop.STAGE_C.train(None, context, None, None, settings, np.random.default_rng(0))
    assert [(k["shortfall_weight"], k["waste_weight"]) for k in handed] == [(0.0, 0.0), (0.05, 0.01)]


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
    sentences, 200 select windows an airport, the front merged (the user 2026-11-28; copied before), 64 windows a batch, the traffic shape 64 wide with 4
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
            == {"select_per_airport": 200, "front_attention": "merged", "batch_windows": 64, "traffic_hidden": 64,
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
