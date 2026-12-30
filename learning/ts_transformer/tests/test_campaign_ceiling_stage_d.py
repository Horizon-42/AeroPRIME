"""The ceiling readout of a campaign of stage D (`campaign_ceiling` with stage D's parts) — on a stage D campaign of one
round from round 0 of a stage C campaign, on A26's one-flight synthetic artefact (the fixture of `test_window_loop`), read
by its rule through workers stood in for in this process (`support.profiled_in_process`). Every write root under tmp."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

from ts_transformer.campaign import multi_round, multi_settings, round_loop, round_settings
from ts_transformer.campaign import ceiling as ceiling_parts
from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA, MULTI_CLAIM_READER, MultiSettings
from ts_transformer.experiments import campaign_ceiling
from traffic_windows.multi import REAL_KIND
from ts_transformer.tests.support import profiled_in_process
from ts_transformer.tests.test_campaign_train_stage_d import _multi_settings, one_process_stage_d
from ts_transformer.tests.test_grpo_round import _ahead
from ts_transformer.tests.test_round_loop import _context, _settings, short_round
from ts_transformer.tests.test_window_loop import setup  # noqa: F401

GIT = {"head": "x", "dirty": False}


@pytest.fixture
def campaign(setup, tmp_path, monkeypatch):  # noqa: F811
    """A stage D campaign of one round (its draw replaced by window A) from round 0 of a stage C campaign: its
    directory, the context the fixture's, its settings and an empty list (the shape the tests unpack)."""
    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    source = tmp_path / "stage_c"
    round_loop.open_campaign(source, {"settings": asdict(_settings(rounds=1, continuations=2)), "smoke": False}, GIT, {})
    round_loop.run_campaign(source, _settings(rounds=1, continuations=2), context)
    start = round_loop.start_of(source, 0, formal=False)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)                  # of the campaign's span
    with monkeypatch.context() as patch:
        patch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
        settings = _multi_settings(start=start, spans_s=[1.0, 2.0])
        out = tmp_path / "multi"
        inputs = {"prior": str(tmp_path / "prior"), "instructions": str(s["directory"]),
                  "executor": str(tmp_path / "executor"), "windows": str(tmp_path / "census"),
                  "procedure_root": str(tmp_path / "cifp"), "settings": asdict(settings), "smoke": False}
        round_loop.open_campaign(out, inputs, GIT, {}, schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER,
                                 settings_type=MultiSettings)
        round_loop.run_campaign(out, settings, context, stage=one_process_stage_d())
    assert round_loop.done_rounds(out) == 1
    return out, context, settings, []


#: The workers' options of a stage D ceiling (D249: by the rule, through workers sized from the profile; the fixture's
#: rule gives the CPU no batch, so no CPU profile).
WORKERS = ["--speak-workers", "2", "--profile", "gpu"]


def _argv(campaign, out, *more, workers=WORKERS):
    return ["--campaign", str(campaign), "--out", str(out), "--device", "cpu", *workers, *more]


def test_a_round_is_read_by_its_commanded_aircraft_and_draw_0_is_the_round_s_readout(campaign, tmp_path, monkeypatch):  # noqa: F811
    """The start and round 0, two draws each, in stage D's format; draw 0 of round 0 is the round's selection
    readout (stage D's sums); a row each commanded aircraft of each window."""
    out, context, _, _ = campaign
    opened = []
    monkeypatch.setattr(ceiling_parts, "git_state", lambda: GIT)
    monkeypatch.setattr(ceiling_parts, "open_closed_loop", lambda *a: (None, {}, None))
    monkeypatch.setattr(ceiling_parts, "open_context", lambda *a, **k: (opened.append((k["splits"], k["formal"])), context)[1])
    workers = []
    monkeypatch.setattr(campaign_ceiling, "profiled_speakers", profiled_in_process(workers))
    assert campaign_ceiling.main(_argv(out, tmp_path / "ceiling", "--models", "start", "0", "--draws", "2")) == 0
    assert opened == [(("select",), True)]
    # the follow-up of 2026-11-06 (the user, 2026-11-07: "这个也修了"): read by the rule, through the profiled workers
    assert workers[0] == ("workers", 2, "gpu", None, "cpu") and workers[-1] == "closed"
    assert set(workers[1:-1]) == {("read", round_settings.BY_RULE)}
    config = json.loads((tmp_path / "ceiling" / "config.json").read_text())
    assert config["profiled_fit"]["cpu_workers"] == 0
    windows = multi_round.stage_d().selection(context, multi_settings.multi_settings_of(json.loads(
        (out / "campaign.json").read_text())), "select")
    assert config["schema"] == campaign_ceiling.MULTI_CEILING_SCHEMA and len(config["windows"]) == len(windows)
    rows = [[w, m] for w, window in enumerate(windows) for m in range(len(window.commanded_all))]
    for name, checked in (("start", False), ("0", True)):
        model = json.loads((tmp_path / "ceiling" / f"model_{name}.json").read_text())
        assert model["schema"] == campaign_ceiling.MULTI_CEILING_SCHEMA and model["draw0_checked"] is checked
        assert model["rows"] == rows and len(model["outcomes"]) == len(rows) and len(model["outcomes"][0]) == 2
        assert model["all"]["windows"] == len(windows) and model["all"]["rows"] == len(rows)
    held = json.loads((out / "round_0" / "round.json").read_text())
    code = next(iter(held["selection_readout"]))
    # the landing times are not checked (a readout before 3b8a8551 counted a taken-over aircraft's from another start)
    held["selection_readout"][code]["all"]["all"]["order"] = {"same": -1, "pairs": -1}
    (out / "round_0" / "round.json").write_text(json.dumps(held))
    assert campaign_ceiling.main(_argv(out, tmp_path / "ceiling_1", "--models", "0", "--draws", "1")) == 0
    held["selection_readout"][code]["all"]["all"]["reward_sum"] += 1.0
    (out / "round_0" / "round.json").write_text(json.dumps(held))
    with pytest.raises(SystemExit, match="draw 0 is not the round's selection readout"):
        campaign_ceiling.main(_argv(out, tmp_path / "ceiling_2", "--models", "0", "--draws", "2"))


def test_d287_a_temperature_reaches_the_workers_speakers_and_draw_0_is_then_not_checked(campaign, tmp_path,  # noqa: F811
                                                                                        monkeypatch):
    """D287 through stage D's profiled workers: ``--temperature`` is set in the context before the workers are opened
    with it, so every read of theirs speaks at it; away from 1, draw 0 is not checked against round.json; the
    temperature is recorded."""
    out, context, _, _ = campaign
    monkeypatch.setattr(ceiling_parts, "git_state", lambda: GIT)
    monkeypatch.setattr(ceiling_parts, "open_closed_loop", lambda *a: (None, {}, None))
    monkeypatch.setattr(ceiling_parts, "open_context", lambda *a, **k: context)
    monkeypatch.setattr(campaign_ceiling, "profiled_speakers", profiled_in_process([]))
    held = json.loads((out / "round_0" / "round.json").read_text())
    code = next(iter(held["selection_readout"]))
    held["selection_readout"][code]["all"]["all"]["reward_sum"] += 1.0         # draw 0 would not match at 1
    (out / "round_0" / "round.json").write_text(json.dumps(held))
    seen = []
    real = round_settings.WindowLoop.started

    def started(*args, **kwargs):
        loop = real(*args, **kwargs)
        seen.append(loop.speaking.speaker.temperature)
        return loop

    monkeypatch.setattr(round_settings.WindowLoop, "started", started)
    assert campaign_ceiling.main(_argv(out, tmp_path / "ceiling", "--models", "0", "--draws", "2",
                                       "--temperature", "1.5")) == 0
    assert seen and set(seen) == {1.5}
    model = json.loads((tmp_path / "ceiling" / "model_0.json").read_text())
    assert model["temperature"] == 1.5 and model["draw0_checked"] is False
    assert json.loads((tmp_path / "ceiling" / "summary.json").read_text())["temperature"] == 1.5


def test_the_ceiling_takes_each_stage_s_parts_by_its_campaign_s_format_and_refuses_another(campaign, tmp_path,  # noqa: F811
                                                                                           capsys):
    """One runner reads a campaign of stage C or D by its format (`campaign_ceiling.STAGES`), each stage's files in its
    own format; a campaign of another format is refused by name before anything is written."""
    from ts_transformer.campaign.round_settings import CAMPAIGN_SCHEMA

    assert set(campaign_ceiling.STAGES) == {CAMPAIGN_SCHEMA, multi_settings.MULTI_CAMPAIGN_SCHEMA}
    assert {of.schema for of in campaign_ceiling.STAGES.values()} == {ceiling_parts.CEILING_SCHEMA,
                                                                       campaign_ceiling.MULTI_CEILING_SCHEMA}
    out = campaign[0]
    record = json.loads((out / "campaign.json").read_text())
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "campaign.json").write_text(json.dumps({**record, "schema": "ts-other-v1"}))
    with pytest.raises(SystemExit):
        campaign_ceiling.main(_argv(tmp_path / "other", tmp_path / "ceiling", "--models", "0", "--draws", "1"))
    assert "is a ts-other-v1 campaign, not one of" in capsys.readouterr().err and not (tmp_path / "ceiling").exists()


def test_a_stage_d_ceiling_is_refused_without_its_workers_and_a_stage_c_one_with_profiles(campaign, tmp_path,  # noqa: F811
                                                                                     capsys):
    """Stage D's readout is read by the rule (D249): a ceiling of a stage D campaign without workers sized from a
    profile, or with a CPU profile its rule gives no batch, is refused by name before anything opens; the profiles are
    stage D's, so a stage C ceiling with one is refused too."""
    out = campaign[0]
    for workers, message in (([], "stage D's readout is read by speaking workers (D249)"),
                             (["--speak-workers", "2"], "stage D's readout is read by speaking workers (D249)"),
                             ([*WORKERS, "--cpu-profile", "cpu"], "--cpu-profile goes with a rule that gives the CPU")):
        with pytest.raises(SystemExit):
            campaign_ceiling.main(_argv(out, tmp_path / "ceiling", "--models", "0", "--draws", "1", workers=workers))
        assert message in capsys.readouterr().err
    record = json.loads((out / "campaign.json").read_text())
    stage_c = tmp_path / "stage_c" / "campaign.json"                    # the fixture's start campaign
    assert json.loads(stage_c.read_text())["schema"] != record["schema"]
    with pytest.raises(SystemExit):
        campaign_ceiling.main(_argv(stage_c.parent, tmp_path / "ceiling", "--models", "0", "--draws", "1"))
    assert "a campaign of stage C has none" in capsys.readouterr().err
    assert not (tmp_path / "ceiling").exists()
