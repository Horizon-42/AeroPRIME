"""Stage C, P48: the ceiling readout — a campaign of one round on A26's one-flight synthetic artefact (the fixture of
`test_window_loop`), whose train split stands in for the select days. Every write root under tmp."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ts_transformer.campaign import ceiling
from ts_transformer.experiments import campaign_ceiling
from ts_transformer.campaign import round_loop
from ts_transformer.campaign import round_settings
from ts_transformer.campaign.round_loop import done_rounds, open_campaign, run_campaign
from ts_transformer.campaign.round_readout import readout_numbers
from ts_transformer.campaign.round_settings import KINDS
from ts_transformer.campaign.window_loop import LOST_SEPARATION
from ts_transformer.post.reward import LANDED
from traffic_windows.kind_names import REAL
from ts_transformer.tests.test_grpo_round import _ahead, _round
from ts_transformer.tests.test_round_loop import _context, _settings
from ts_transformer.tests.test_window_loop import setup  # noqa: F401


#: the executor and the portability flag of each context opened (the fixture's `open_context`)
OPENED_WITH: list = []


@pytest.fixture
def campaign(setup, tmp_path, monkeypatch):  # noqa: F811
    """A campaign of one round (its speaking replaced, as the validation readout's test; its selection readout run) and
    the runner's world: the checks stubbed and the context the fixture's."""
    s = setup
    context = _context(s)
    settings = _settings(rounds=1, per_kind={**dict.fromkeys(KINDS, 0), REAL: 1})
    model, _ = round_loop.start_model(context, settings)
    (group,) = _round(s, model, [_ahead(s["windows"][0])]).groups
    rewarded = replace(group, continuations=(replace(group.continuations[0], reward=1.0), group.continuations[1]))
    with monkeypatch.context() as patch:
        patch.setattr(round_loop, "speak_round", lambda model, context, windows, settings, round_, directory, speakers, *, stage, launch: (
            torch.save([rewarded], directory / "groups_0.pt"), {"windows": 1})[1])
        out = tmp_path / "campaign"
        inputs = {"prior": str(tmp_path / "prior"), "instructions": str(s["directory"]),
                  "executor": str(tmp_path / "executor"), "windows": str(tmp_path / "census"),
                  "procedure_root": str(tmp_path / "cifp"), "settings": asdict(settings), "smoke": False}
        open_campaign(out, inputs, {"head": "x", "dirty": False}, {})
        run_campaign(out, settings, context)
    assert done_rounds(out) == 1
    opened, opened_with = [], OPENED_WITH
    opened_with.clear()
    monkeypatch.setattr(ceiling, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(ceiling, "open_closed_loop", lambda *a: (None, {}, None))
    monkeypatch.setattr(ceiling, "open_context", lambda *a, **k: (opened.append((k["splits"], k["formal"])),
                                                                   opened_with.append((a[0].executor, k["another_executor"])),
                                                                   context)[2])
    return out, opened


def _argv(campaign, out, *more):
    return ["--campaign", str(campaign), "--out", str(out), "--device", "cpu", *more]


def test_each_model_reads_every_window_n_times_and_draw_0_is_the_round_s_readout(campaign, tmp_path):
    """The start and round 0, two draws each: draw 0 of round 0 is the round's selection readout (checked by the runner
    before its other draws); each window's outcome and reward of every draw kept; the curve and the summary written.
    Only the select days are opened."""
    out, opened = campaign
    assert campaign_ceiling.main(_argv(out, tmp_path / "ceiling", "--models", "start", "0", "--draws", "2")) == 0
    assert opened == [(("select",), True)]
    config = json.loads((tmp_path / "ceiling" / "config.json").read_text())
    assert config["schema"] == ceiling.CEILING_SCHEMA and config["models"] == ["start", "0"] and len(config["windows"]) == 1
    for name, checked in (("start", False), ("0", True)):
        model = json.loads((tmp_path / "ceiling" / f"model_{name}.json").read_text())
        assert model["draw0_checked"] is checked and len(model["outcomes"]) == 1 and len(model["outcomes"][0]) == 2
        assert set(model["all"]["landed_in_first"]) == {"1", "2"} and model["all"]["windows"] == 1
        assert model["rows"] == [[0, 0]] and model["all"]["rows"] == 1
        assert model["all"]["landed_in_first"]["1"] <= model["all"]["landed_in_first"]["2"]
    summary = json.loads((tmp_path / "ceiling" / "summary.json").read_text())
    assert set(summary["curves"]) == {"start", "0"} and set(summary["never_landed_pairs"]) == {"start&0"}


def test_speak_workers_read_every_round_on_the_speak_device_whatever_rule_spoke_it(campaign, tmp_path, monkeypatch):
    """D191, D249: a campaign whose rule speaks batches on the CPU is read by workers on the speak device alone (its
    readout's devices, `Stage.readout_devices`), the workers given the campaign's settings as they are, and draw 0 is
    still the round's readout."""
    out, _ = campaign
    record = json.loads((out / "campaign.json").read_text())
    record["inputs"]["settings"].update(cpu_batches=1, cpu_period=2)
    (out / "campaign.json").write_text(json.dumps(record))
    handed = {}

    class Workers:
        def __init__(self, context, settings, workers, device, stage):
            handed.update(rule=(settings.cpu_batches, settings.cpu_period), workers=workers, device=device.type)
            self.context, self.settings, self.stage = context, settings, stage

        def read(self, model, windows, places, split, draw, devices):
            handed.setdefault("devices", set()).add(devices)
            return [self.stage.read_batch(model, self.context, windows, p, self.settings, split, draw) for p in places]

        def close(self):
            pass

    monkeypatch.setattr(ceiling, "Speakers", Workers)
    assert campaign_ceiling.main(_argv(out, tmp_path / "ceiling", "--models", "0", "--draws", "1", "--speak-workers", "2")) == 0
    assert handed == {"rule": (1, 2), "workers": 2, "device": "cpu", "devices": {round_settings.ON_SPEAK_DEVICE}}
    assert json.loads((tmp_path / "ceiling" / "model_0.json").read_text())["draw0_checked"] is True


def test_a_draw_0_that_is_not_the_round_s_readout_stops_the_read(campaign, tmp_path):
    out, _ = campaign
    held = json.loads((out / "round_0" / "round.json").read_text())
    code = next(iter(held["selection_readout"]))
    held["selection_readout"][code]["reward_sum"] += 1.0
    (out / "round_0" / "round.json").write_text(json.dumps(held))
    with pytest.raises(SystemExit, match="draw 0 is not the round's selection readout"):
        campaign_ceiling.main(_argv(out, tmp_path / "ceiling", "--models", "0", "--draws", "3"))
    assert not (tmp_path / "ceiling" / "model_0.json").exists()


def test_a_stage_c_campaign_is_read_on_its_speak_device_and_another_device_is_refused(campaign, tmp_path, capsys):
    """12-15: stage C's readout is read on the speak device its rounds recorded (``round.json`` ``speak_device``; the
    fixture's campaign spoke on the CPU): ``--device cuda`` is refused by name before anything is read, and so is a
    campaign whose rounds recorded more than one device."""
    out, opened = campaign
    with pytest.raises(SystemExit):
        campaign_ceiling.main(["--campaign", str(out), "--out", str(tmp_path / "ceiling"), "--device", "cuda",
                               "--models", "0", "--draws", "1"])
    assert "read its selection on its speak device cpu" in capsys.readouterr().err
    assert opened == [] and not (tmp_path / "ceiling").exists()
    assert ceiling.speak_device_refused("cpu", out, 1) is None
    held = json.loads((out / "round_0" / "round.json").read_text())
    (out / "round_1").mkdir()
    (out / "round_1" / "round.json").write_text(json.dumps({**held, "speak_device": "cuda"}))
    assert "not one" in ceiling.speak_device_refused("cpu", out, 2)


def test_d287_a_temperature_reaches_every_read_s_speaker_and_draw_0_is_then_not_checked(campaign, tmp_path,
                                                                                         monkeypatch):
    """D287: ``--temperature`` is the speaker's of every draw's window loop (`round_settings.batch_loop` reads the
    context's `readout_temperature`); away from 1, draw 0 is not the round's readout, so a round.json that differs does
    not stop the read; the temperature is recorded; 0 is refused by name before anything is read."""
    out, opened = campaign
    held = json.loads((out / "round_0" / "round.json").read_text())
    code = next(iter(held["selection_readout"]))
    held["selection_readout"][code]["reward_sum"] += 1.0                    # draw 0 would not match at temperature 1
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
    assert json.loads((tmp_path / "ceiling" / "config.json").read_text())["temperature"] == 1.5
    with pytest.raises(SystemExit):
        campaign_ceiling.main(_argv(out, tmp_path / "zero", "--models", "0", "--draws", "2", "--temperature", "0"))
    assert not (tmp_path / "zero").exists() and len(opened) == 1


def test_a_portability_read_flies_another_executor_and_draw_0_is_then_not_checked(campaign, tmp_path):
    """``--executor`` (the user 2026-11-19): the windows opened with that spec as another executor than the campaign's
    (`Start` asks no flown-by), draw 0 not checked against the round (a round.json that differs does not stop it), both
    specs recorded; the campaign's own spec given is a portability read too (its arm under this checkout's code); with
    no ``--executor`` the read is the campaign's, draw 0 checked."""
    out, _ = campaign
    held = json.loads((out / "round_0" / "round.json").read_text())
    code = next(iter(held["selection_readout"]))
    held["selection_readout"][code]["reward_sum"] += 1.0
    (out / "round_0" / "round.json").write_text(json.dumps(held))
    other = tmp_path / "other_executor"
    assert campaign_ceiling.main(_argv(out, tmp_path / "ceiling", "--models", "0", "--draws", "1",
                                       "--executor", str(other))) == 0
    assert OPENED_WITH[-1] == (other, True)
    config = json.loads((tmp_path / "ceiling" / "config.json").read_text())
    assert (config["executor"], config["campaign_executor"], config["another_executor"]) == (
        str(other), str(tmp_path / "executor"), True)
    assert json.loads((tmp_path / "ceiling" / "model_0.json").read_text())["draw0_checked"] is False
    assert campaign_ceiling.main(_argv(out, tmp_path / "same", "--models", "0", "--draws", "1",
                                       "--executor", str(tmp_path / "executor"))) == 0
    assert OPENED_WITH[-1] == (tmp_path / "executor", True)
    assert json.loads((tmp_path / "same" / "model_0.json").read_text())["draw0_checked"] is False
    with pytest.raises(SystemExit, match="draw 0 is not the round's selection readout"):
        campaign_ceiling.main(_argv(out, tmp_path / "own", "--models", "0", "--draws", "1"))
    assert OPENED_WITH[-1] == (tmp_path / "executor", False)


def test_the_options_are_refused_by_name_before_anything_is_read(campaign, tmp_path):
    out, opened = campaign
    for more in (("--models", "1", "--draws", "2"), ("--models", "0", "0", "--draws", "2"),
                 ("--models", "0", "--draws", "0")):
        with pytest.raises(SystemExit):
            campaign_ceiling.main(_argv(out, tmp_path / "ceiling", *more))
    (tmp_path / "taken").mkdir()
    with pytest.raises(SystemExit):
        campaign_ceiling.main(_argv(out, tmp_path / "taken", "--models", "0", "--draws", "2"))
    assert opened == [] and not (tmp_path / "ceiling").exists()


def test_draw_0_keeps_the_readout_s_numbers_and_each_draw_has_its_own():
    first = [readout_numbers(1337, 5, d).random() for d in range(3)]
    assert first[0] == np.random.default_rng([1337, 1 << 30, 5]).random()          # the readout's, as before P48
    assert len(set(first)) == 3


def test_the_curve_counts_a_window_landed_once_in_its_first_n_draws():
    outcomes = [[LOST_SEPARATION, LANDED, LOST_SEPARATION, LOST_SEPARATION],
                [LOST_SEPARATION] * 4,
                [LANDED, "timeout", LANDED, LANDED]]
    rewards = [[0.0, 1.0, 0.0, 0.0], [0.0] * 4, [1.0, 0.0, 1.0, 0.9]]
    reading = ceiling.ceiling_of(["KA", "KA", "KB"], [0, 1, 2], outcomes, rewards)
    assert reading["all"]["landed_in_first"] == {"1": 1 / 3, "2": 2 / 3, "4": 2 / 3}
    assert reading["all"]["best_reward_of_first"]["1"] == pytest.approx(1 / 3)
    assert (reading["all"]["never_landed"], reading["all"]["lost_every_draw"]) == (1, 1)
    assert reading["airports"]["KA"]["landed_in_first"]["2"] == 0.5 and reading["airports"]["KB"]["never_landed"] == 0
    assert ceiling.firsts(32) == [1, 2, 4, 8, 16, 32] and ceiling.firsts(5) == [1, 2, 4, 5] and ceiling.firsts(1) == [1]
    # one aircraft a window (stage C): each window's best draw is each row's own best draw
    assert reading["all"]["best_draw_landed_of_first"] == reading["all"]["landed_in_first"]


def test_a_window_s_best_draw_is_the_draw_with_most_of_its_rows_landed():
    """Stage D's rows (`campaign_ceiling`): two aircraft of window 0 land in different draws (each landed in at least one draw), so its best draw
    lands one of the two; window 1's best draw is the first of its two draws with both landed."""
    outcomes = [[LANDED, LOST_SEPARATION, LOST_SEPARATION], [LOST_SEPARATION, LANDED, LOST_SEPARATION],
                [LOST_SEPARATION, LANDED, LANDED], [LOST_SEPARATION, LANDED, LANDED]]
    reading = ceiling.ceiling_of(["KA"] * 4, [0, 0, 1, 1], outcomes, [[0.0] * 3] * 4)
    assert ceiling.best_draws([0, 0, 1, 1], np.array([[o == LANDED for o in r] for r in outcomes]), 3).tolist() == \
        [0, 0, 1, 1]
    assert reading["all"]["landed_in_first"] == {"1": 0.25, "2": 1.0, "3": 1.0}
    assert reading["all"]["best_draw_landed_of_first"] == {"1": 0.25, "2": 0.75, "3": 0.75}
    assert reading["all"]["best_draw_lost_of_first"] == {"1": 0.75, "2": 0.25, "3": 0.25}
    assert (reading["all"]["rows"], reading["all"]["windows"]) == (4, 2)
