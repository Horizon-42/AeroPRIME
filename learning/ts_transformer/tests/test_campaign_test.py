"""Stage D's read of a fixed multi-aircraft window set (`campaign_test`; the user, 2026-11-15) — the stage D campaign of
one round of `test_campaign_validation_stage_d` on A26's one-flight synthetic artefact, whose train split stands in for
the test days; a fixed list of one window written by the window layer and rebuilt by the runner; its speaking workers
stood in for (they read in this process). Every write root under tmp."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest
import torch

from traffic_windows.record import FIXED_WINDOWS_SCHEMA, SUMS, window_record
from ts_transformer.campaign import multi_list_read as list_read
from ts_transformer.experiments import campaign_test as test_run
from ts_transformer.multi.joint import joint_modules
from ts_transformer.post.traffic_attention import traffic_modules
from ts_transformer.post.reward import LANDED, LOST_SEPARATION
from ts_transformer.tests.support import InProcessSpeakers
from ts_transformer.tests.test_campaign_validation_stage_d import WORKERS, campaign  # noqa: F401
from ts_transformer.tests.test_round_loop import _context
from ts_transformer.tests.test_window_loop import DELTA, setup  # noqa: F401

#: The place of the list's one window in its set (kept in the readout's line).
PLACE = 7


@pytest.fixture
def read(campaign, setup, tmp_path, monkeypatch):  # noqa: F811
    """The campaign, a fixed set of one real window of the fixture's flight, and the runner's world: the checks stubbed,
    the context opened without splits, the test split read as the fixture's train split, the ledger's claim and spending
    recorded with every split asked for (``asked``)."""
    out, _, _, forked = campaign
    context = replace(_context(setup), base_identity={"selection": {"rule": "all", "counts": {"train": 1, "val": 2}}})
    train = context.splits["train"]
    split = list_read.layer_split(replace(context, splits={"test": train}), "test")
    window = split.window_of(split.anchor(setup["windows"][0].commanded.key), 1.0)   # a span of the campaign
    artefact = tmp_path / "test_artefact"
    development = json.loads((out / "campaign.json").read_text())["inputs"]["instructions"]
    windows = fixed_set(tmp_path / "set", "test", artefact, window)
    fixed_set(tmp_path / "val_set", "val", list_read.Path(development), window)
    asked = []
    monkeypatch.setattr(list_read, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(list_read, "opened_from", lambda d: list_read.Path(development) if d == artefact else None)
    monkeypatch.setattr(list_read, "held_out_airport", lambda d: None)
    monkeypatch.setattr(list_read, "open_closed_loop", lambda *a: (None, {}, None))
    monkeypatch.setattr(list_read, "open_context", lambda prior, instructions, *a, **k: (
        asked.append(("context", instructions.name, k["formal"], k["procedure_rules"])), replace(context, splits={}))[1])
    monkeypatch.setattr(list_read, "split_data", lambda instructions, split_name, *a: (
        asked.append(("split", split_name)), train)[1])
    monkeypatch.setattr(list_read, "claim_test_read", lambda instructions, model, reader, out_dir, options: (
        asked.append(("claim", reader, model.parent.name, options)), "claim")[1])
    monkeypatch.setattr(test_run, "spend_test_read", lambda claim: asked.append(("spent", claim)))
    monkeypatch.setattr(list_read, "require_profiles", lambda *a: asked.append(("profiles",)))

    def profiled(context, settings, inputs, stage, workers, device, speak_device, profile, cpu_profile, selection):
        asked.append(("forked with", {split: len(windows) for split, windows in selection.items()}))
        return context, InProcessSpeakers(context, settings, stage, forked), {"cpu_workers": 0}

    monkeypatch.setattr(list_read, "profiled_speakers", profiled)
    return out, windows, asked


def fixed_set(directory, split_name, instructions, window):
    """A fixed set of the one real window ``window`` of the days ``split_name`` of ``instructions``, with its sums."""
    directory.mkdir()
    (directory / "real.json").write_text(json.dumps({
        "schema": FIXED_WINDOWS_SCHEMA, "list": "real", "split": split_name, "instructions": str(instructions),
        "row_interval_s": DELTA, "windows": [{"place": PLACE, "window": window_record(window)}]}))
    digest = hashlib.sha256((directory / "real.json").read_bytes()).hexdigest()
    (directory / SUMS).write_text(f"{digest}  real.json\n")
    return directory


def _argv(campaign, out, windows, *more):  # noqa: F811
    return ["--campaign", str(campaign), "--round", "0", "--out", str(out), "--windows", str(windows), "--list", "real",
            "--device", "cpu", *WORKERS, *more]


def test_a_round_is_read_once_on_the_fixed_list_claimed_before_the_test_days_open(read, tmp_path):
    """The profiles checked, the context opened formal on the test artefact, the claim made before the test split is
    opened; the list's window rebuilt and read, its line keeping its place in the set; the shares of every commanded
    aircraft written beside stage D's readout; the claim spent last."""
    campaign, windows, asked = read
    out = tmp_path / "test_read"
    assert test_run.main(_argv(campaign, out, windows, "--test")) == 0
    assert asked == [("profiles",), ("context", "test_artefact", True, "final"),
                     ("claim", "campaign_test_real", "round_0",
                      {"windows": str(windows / "real.json"), "list": "real", "campaign": str(campaign), "round": 0,
                       "switched_off": None, "device": "cpu"}),
                     ("split", "test"), ("forked with", {"test": 1}), ("spent", "claim")]
    (line,) = [json.loads(x) for x in (out / "windows.jsonl").read_text().splitlines()]
    assert line["place"] == PLACE and len(line["aircraft"]) == len(line["outcomes"]) == 1
    readout = json.loads((out / "readout.json").read_text())
    cell = readout["test"]["all"]["all"]["all"]
    assert cell["windows"] == 1 and cell["aircraft"] == 1 and cell["not_flown"] == 0
    (airport,) = [code for code in readout["readout"]]
    assert readout["readout"][airport]["all"]["all"]["windows"] == 1
    config = json.loads((out / "config.json").read_text())
    assert config["split"] == "test" and config["held_out_airport"] is None and config["windows_read"] == 1
    with pytest.raises(SystemExit, match="exists"):
        test_run.main(_argv(campaign, out, windows, "--test"))


def test_a_list_of_the_val_days_is_read_without_a_claim_and_a_test_list_only_with_test(read, tmp_path):
    """C32 (the user, 2026-11-16): a list of the val days of the campaign's artefact is read with no claim; a list of the
    test days is refused without ``--test``, and ``--test`` reads no other list."""
    campaign, windows, asked = read
    out = tmp_path / "val_read"
    assert test_run.main(_argv(campaign, out, tmp_path / "val_set")) == 0
    assert ("split", "val") in asked and not [a for a in asked if a[0] in ("claim", "spent")]
    assert json.loads((out / "config.json").read_text())["split"] == "val"
    with pytest.raises(SystemExit, match="the test days are read only with --test"):
        test_run.main(_argv(campaign, tmp_path / "a", windows))
    with pytest.raises(SystemExit, match="--test reads only a list of the test days"):
        test_run.main(_argv(campaign, tmp_path / "b", tmp_path / "val_set", "--test"))
    assert not list(tmp_path.glob("[ab]"))


def test_a_read_under_other_procedure_rules_is_its_own_reader_and_records_them(read, tmp_path):
    """The user, 2026-11-16: a round read again under other procedure rules than its campaign's (``--procedure-rules``)
    flies under them, is claimed by its own reader and records them; the campaign's own rules named are refused."""
    campaign, windows, asked = read
    out = tmp_path / "full"
    assert test_run.main(_argv(campaign, out, windows, "--test", "--procedure-rules", "full")) == 0
    assert ("context", "test_artefact", True, "full") in asked
    assert [a[1] for a in asked if a[0] == "claim"] == ["campaign_test_real_full"]
    assert json.loads((out / "config.json").read_text())["procedure_rules"] == "full"
    with pytest.raises(SystemExit, match="campaign's own"):
        test_run.main(_argv(campaign, tmp_path / "final", windows, "--test", "--procedure-rules", "final"))


def test_a_read_under_another_speed_mask_is_its_own_reader_and_records_it(read, tmp_path, monkeypatch):
    """The user, 2026-11-18: a round read again under another speed mask than its campaign's (``--speed-mask``) flies
    under it, is claimed by its own reader and records it; the campaign's own mask named, and a mask its procedure rules
    do not allow, are refused before the claim."""
    campaign, windows, asked = read
    own = json.loads((campaign / "campaign.json").read_text())["inputs"]["settings"]["speed_mask"]
    other = next(m for m in ("crossing", "least-gap") if m != own)
    opened = list_read.open_context
    masks = []
    monkeypatch.setattr(list_read, "open_context", lambda *a, **k: (masks.append(k["speed_mask"]), opened(*a, **k))[1])
    out = tmp_path / "mask"
    assert test_run.main(_argv(campaign, out, windows, "--test", "--speed-mask", other)) == 0
    assert masks == [other]
    assert [a[1] for a in asked if a[0] == "claim"] == [f"campaign_test_real_{other}"]
    assert json.loads((out / "config.json").read_text())["speed_mask"] == other
    with pytest.raises(SystemExit, match="campaign's own"):
        test_run.main(_argv(campaign, tmp_path / "own", windows, "--test", "--speed-mask", own))
    with pytest.raises(SystemExit, match="ifr-separation"):
        test_run.main(_argv(campaign, tmp_path / "rules", windows, "--test", "--speed-mask", "ifr-separation"))
    assert len([a for a in asked if a[0] == "claim"]) == 1 and not (tmp_path / "rules").exists()


@pytest.mark.parametrize("module, modules", [("traffic", traffic_modules), ("joint", joint_modules)])
def test_a_read_with_a_module_switched_off_reads_the_model_with_its_output_layers_at_zero(read, tmp_path, monkeypatch,
                                                                                          module, modules):
    """``--switched-off``: the round's model is read with the output layer of every module of that kind at zero and
    the other kind's left as the round has it; the read is claimed by its own reader and records the switch."""
    campaign, windows, asked = read
    read_models = []
    switch = list_read.SWITCHES[module]
    def filled_then_switched(model):          # the fixture's round made no update: every output layer is still zero
        with torch.no_grad():
            for m in [*traffic_modules(model), *joint_modules(model)]:
                m.out.weight.fill_(0.5)
                m.out.bias.fill_(0.5)
        read_models.append(model)
        return switch(model)

    monkeypatch.setitem(list_read.SWITCHES, module, filled_then_switched)
    readout = list_read.multi_readout.selection_readout

    def read_switched(model, *a, **k):        # the workers take the model's weights when it is read: switched before
        assert all(not m.out.weight.any() for m in modules(model))
        return readout(model, *a, **k)

    monkeypatch.setattr(list_read.multi_readout, "selection_readout", read_switched)
    out = tmp_path / f"{module}_off"
    assert test_run.main(_argv(campaign, out, windows, "--test", "--switched-off", module)) == 0
    (model,) = read_models
    assert all(not m.out.weight.any() and not m.out.bias.any() for m in modules(model))
    other = joint_modules if module == "traffic" else traffic_modules
    assert all(m.out.weight.all() and m.out.bias.all() for m in other(model))
    assert [(a[1], a[3]["switched_off"]) for a in asked if a[0] == "claim"] == [(f"campaign_test_real_{module}_off",
                                                                                 module)]
    assert json.loads((out / "config.json").read_text())["switched_off"] == module


def test_a_round_without_its_checkpoint_is_refused_and_the_rounds_before_it_are_not_asked_for(read, tmp_path):
    """A read needs the checkpoint of the round it reads only (a model copied alone, models/stage_d_final, is read)."""
    campaign, windows, asked = read
    with pytest.raises(SystemExit, match="no checkpoint of round 5"):
        test_run.main([*_argv(campaign, tmp_path / "r5", windows, "--test")[:2], "--round", "5",
                       *_argv(campaign, tmp_path / "r5", windows, "--test")[4:]])
    assert not [a for a in asked if a[0] == "claim"]


def test_a_read_is_refused_by_name_before_anything_opens(read, tmp_path, monkeypatch):
    """A dirty tree, a set whose test artefact is not opened from the campaign's artefact, and a list file that is not
    its set's are refused before the claim; nothing is written."""
    campaign, windows, asked = read
    with monkeypatch.context() as patch:
        patch.setattr(list_read, "git_state", lambda: {"head": "x", "dirty": True})
        with pytest.raises(SystemExit, match="clean tree"):
            test_run.main(_argv(campaign, tmp_path / "a", windows, "--test"))
    with monkeypatch.context() as patch:
        patch.setattr(list_read, "opened_from", lambda d: tmp_path / "another")
        with pytest.raises(SystemExit, match="nor a test artefact of it"):
            test_run.main(_argv(campaign, tmp_path / "b", windows, "--test"))
    (windows / "real.json").write_text((windows / "real.json").read_text() + " ")
    with pytest.raises(SystemExit, match="is not the file its set's SHA256SUMS names"):
        test_run.main(_argv(campaign, tmp_path / "c", windows, "--test"))
    assert not [a for a in asked if a[0] == "claim"] and not list(tmp_path.glob("[abc]"))


def test_an_aircraft_the_model_does_not_fly_is_counted_and_left_out_of_the_shares():
    """A commanded aircraft the two-tier model does not fly (the start does not take it over) is counted as
    ``not_flown: <reason>`` and left out of the shares, which are of the aircraft flown; a cell with none flown has
    none."""
    line = list_read.not_flown_part({"airport": "KXXX", "span": "300", "kind": "real", "aircraft": ["a", "b"],
                                    "outcomes": [LANDED, LOST_SEPARATION]}, [("c", "go_around_in_force")])
    assert line["aircraft"] == ["a", "b", "c"]
    assert line["outcomes"] == [LANDED, LOST_SEPARATION, "not_flown: go_around_in_force"]
    cell = list_read.test_shares([{"airport": "KXXX", "span": "300", "kind": "real", **line}])["KXXX"]["300"]["real"]
    assert cell == {"windows": 1, "aircraft": 3, "not_flown": 1, "flown": 2, "landed_share": 1 / 2,
                    "lost_separation_share": 1 / 2,
                    "outcomes": {LANDED: 1, LOST_SEPARATION: 1, "not_flown: go_around_in_force": 1}}
    alone = list_read.not_flown_part({"airport": "KXXX", "span": "300", "kind": "A", "aircraft": [], "outcomes": []},
                                    [("d", "said_rows_end")])
    cell = list_read.test_shares([{"airport": "KXXX", "span": "300", "kind": "A", **alone}])["KXXX"]["300"]["A"]
    assert (cell["flown"], cell["landed_share"], cell["lost_separation_share"]) == (0, None, None)
