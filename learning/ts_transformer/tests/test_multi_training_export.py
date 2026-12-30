"""Stage D's parts of the Training export (`campaign/multi_training_export.py`; frontend §5.7, §8 F4), through the one
export of stages C and D (`window_training_export.export_sets`): on A26's synthetic flight, a window of two commanded
aircraft (`test_post_window_multi._multi`'s: the anchor and a copy of it joining 8 steps behind) flown by a model of
stage D's shape (version 2: the Joint Control Attention beside the traffic attention) under stage D's loop (its rule of
who answers, D145) and readout numbers, written into stage D's index: each loss its commanded aircraft answer for,
costing W; every other loss holding a commanded aircraft at the states they flew, answered by none and costing nothing;
no loss twice; the frontend's stage D fixtures are what it writes (``AEROVIZ_WRITE_FIXTURES=1`` writes them again). The
window flown by the export is the window its selection readout flies (`multi_readout.read_batch`)."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ts_transformer.campaign import multi_training_export as multi_export
from ts_transformer.campaign import window_training_export as export
from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA
from ts_transformer.campaign.training_sets import SplitFlights
from ts_transformer.experiments.campaign_training_export import STAGES
from labeller import training_files as stage_a_files
from ts_transformer.multi.joint import JointConfig, add_joint_attention
from ts_transformer.post import training_files as files
from ts_transformer.tests import test_start
from ts_transformer.tests.test_round_loop import _context
from ts_transformer.tests.test_window_loop import _with_module, window_setup
from ts_transformer.tests.test_window_training_export import FIXTURE_BASE, _hae, head_of
from ts_transformer.campaign.training_procedure import PROCEDURE_FILE
from vocabulary.masks.contracts import DEFAULT_CONTRACT, MaskContract, contract
from traffic_windows.traffic_levels import ARRIVALS_ONLY, RecordedTraffic

#: The set the stage D test writes, and the frontend's fixtures of it.
STAGE_D_SET = "fixture-windows-two"
FIXTURES = Path(__file__).resolve().parents[3] / "apps" / "frontend" / "src" / "data" / "__tests__" / "fixtures" / "stage_d"
from ts_transformer.tests.support import WAITS_FOR_FRONTEND


@dataclass(frozen=True)
class _FlyingSettings:
    """The part of `MultiSettings` the fixture's export reads."""

    spans_s: list[float]
    batch_rows: list[int]
    mask_contract: str
    start: dict | None
    kl_weight: float
    gpu_batch_rows: list[int] = field(default_factory=list)
    recorded_traffic: RecordedTraffic = ARRIVALS_ONLY
    executor_variation: None = None
    recorded_losses: str = "by_rules"

    @property
    def masks(self) -> MaskContract:
        return contract(self.mask_contract)

def two_window(tmp_path, monkeypatch, joins=(0, 8)):
    """A26's flight's window of two commanded aircraft (`test_post_window_multi._multi`, the copy ``joins[1]`` steps
    behind), its context (which starts the window's loop) and a model of stage D's shape (its joint module at zero)."""
    from ts_transformer.tests.test_post_window_multi import _multi

    s = window_setup(tmp_path, monkeypatch)
    context = _context(s)
    window, loop_of = _multi(s, joins=joins)
    parts = loop_of.parts
    keys = [record.key for record in window.commanded_all]
    (signal,) = context.splits["train"]["signals"].values()
    data = {**context.splits["train"], "windows": [window], "sentences": parts["sentences"], "flights": parts["flights"],
            "signals": dict.fromkeys(keys, signal)}

    class TwoContext(type(context)):
        def start_loop(self, split, windows):
            return parts["start"]

    two = TwoContext(**{**{f.name: getattr(context, f.name) for f in fields(context)},
                        "splits": {"train": data, "select": data}})
    model = _with_module(s["base"])
    add_joint_attention(model, JointConfig(heads=4))
    return s, two, window, model.eval(), keys


def stage_d_set(tmp_path, monkeypatch):
    """The synthetic window of two flown and written by stage D's export (module docstring): the texts of the index
    and the sample, keyed by their names under the airport's ``training/``."""
    s, two, window, model, keys = two_window(tmp_path, monkeypatch)
    campaign = tmp_path / "multi_campaign"
    campaign.mkdir()
    (campaign / "campaign.json").write_text(json.dumps({
        "schema": MULTI_CAMPAIGN_SCHEMA, "git": {"head": "fixture", "dirty": False},
        "inputs": {"prior": "p", "instructions": str(s["directory"]), "executor": str(tmp_path / "executor"),
                   "windows": str(tmp_path / "census"), "procedure_root": "c", "smoke": True,
                   "settings": {"start": None, "seed": 2027}}}))
    # stage D's settings as its flying reads them: the window's span alone, a batch of its two aircraft; no start (the
    # base); the KL weight its rounds trained with
    settings = _FlyingSettings(spans_s=[window.span_s], batch_rows=[2], mask_contract=DEFAULT_CONTRACT.name,
                               start=None, kl_weight=0.001)
    stage = replace(multi_export.STAGE_D, settings_of=lambda record: settings,
                    windows=lambda *a: ([window], {"pool": 1, "real": 1, "leftOut": {}}),
                    model_of=lambda context_, settings_, campaign_, r: model)
    root = tmp_path / "airports"
    with monkeypatch.context() as patch:
        patch.setattr(export, "open_closed_loop",
                      lambda *a: (test_start._params(), {"sha256": "fixture"}, s["words"]))
        patch.setattr(export, "base_block", lambda prior: FIXTURE_BASE)
        patch.setattr(export, "open_context", lambda *a, **k: two)
        patch.setattr(export, "split_flights", lambda *a, **k: SplitFlights(
            [{**head_of(s), "datasetId": key} for key in keys], s["geometry"], []))
        patch.setattr(export, "runway_hae_minus_msl_m", lambda ends, geometry: _hae(s))
        patch.setattr(export, "repo_relative", lambda path: f"fixture/{path.name}")
        patch.setattr(export, "git_state", lambda: {"head": "fixture", "dirty": False})
        patch.setattr(stage_a_files, "utc_now", lambda: "fixture")
        parser = argparse.ArgumentParser()
        export.add_arguments(parser)
        argv = ["--campaign", str(campaign), "--rounds", "start", "--split", "train",
                "--name", "Fixture set", "--set-id", STAGE_D_SET,
                "--root", str(root), "--per-airport", "1", "--smoke"]
        with pytest.raises(SystemExit):                          # stage D's sets are of real windows
            export.export_sets(parser, parser.parse_args([*argv, "--kinds", "A"]), {MULTI_CAMPAIGN_SCHEMA: stage})
        assert export.export_sets(parser, parser.parse_args(argv), {MULTI_CAMPAIGN_SCHEMA: stage}) == 0
    training = root / s["geometry"].code / "training"
    return {name: (training / name).read_text(encoding="utf-8")
            for name in (files.MULTI_INDEX_FILE, f"{STAGE_D_SET}/{files.SAMPLE_FILE}", PROCEDURE_FILE)}


def test_the_runner_picks_the_stage_by_the_campaign_s_format():
    """One runner for both stages: the export of each stage keyed by its campaigns' format."""
    assert {schema: stage.stage for schema, stage in STAGES.items()} == {
        export.STAGE_C.campaign_schema: "C", MULTI_CAMPAIGN_SCHEMA: "D"}


@WAITS_FOR_FRONTEND
def test_stage_d_s_set_holds_the_answered_losses_and_every_other_one_dashed(tmp_path, monkeypatch):
    """The set in stage D's index (module docstring): both aircraft in the order they join; the losses the loop's
    aircraft answer cost W; every other loss of a commanded aircraft is answered by none and costs nothing; no (step,
    pair) twice; the index entry is stage D's."""
    texts = stage_d_set(tmp_path, monkeypatch)
    sample = json.loads(texts[f"{STAGE_D_SET}/{files.SAMPLE_FILE}"])
    (entry,) = json.loads(texts[files.MULTI_INDEX_FILE])["sets"]
    assert entry["title"].startswith("windows · rounds") and "speed" not in sample["source"]
    assert sample["formats"]["campaign"] == MULTI_CAMPAIGN_SCHEMA and sample["cohort"]["changedByExecutor"] == []
    (window,) = sample["windows"]
    assert [a["joinS"] for a in window["commanded"]] == [0.0, 32.0]
    (end,) = window["rounds"]
    answered = [loss for loss in end["losses"] if loss["answering"]]
    unanswered = [loss for loss in end["losses"] if not loss["answering"]]
    assert answered and all(loss["costsW"] for loss in answered)
    assert not any(loss["costsW"] for loss in unanswered)
    assert len({(loss["step"], frozenset(loss["aircraft"])) for loss in end["losses"]}) == len(end["losses"])
    ids = {a["datasetId"] for a in window["commanded"]}
    assert all(set(loss["aircraft"]) & ids for loss in end["losses"])            # each holds a commanded aircraft
    for aircraft in window["commanded"]:                                         # one answer at most (D144)
        assert sum(aircraft["datasetId"] in loss["answering"] for loss in end["losses"]) <= 1


def test_a_loss_is_written_once_at_the_step_it_starts(monkeypatch):
    """`round_end`: a pair's loss over successive steps that no aircraft answered is one loss, written at its first
    step; a run holding a step the loop's aircraft answered is that answer's — not written again, even from a step
    before the answer (the responsible aircraft still observed, D145); the same pair again after a gap is another."""
    from ts_transformer.multi.census import JudgedStep, StepLoss

    loss = SimpleNamespace(kind="radar_or_vertical", relation="same", required_m=5556.0, distance_m=3000.0,
                           vertical_m=50.0, wake_known=True)
    by_step = {step: [StepLoss("commanded_commanded", ("a", "b"), loss)] for step in (4, 5, 6, 7, 9, 10)}
    for step in (3, 4):
        by_step.setdefault(step, []).insert(0, StepLoss("recorded_only", ("a", "r"), loss))
    by_step[5].append(StepLoss("recorded_only", ("b", "r"), loss))
    steps = [JudgedStep(step, None, 2, tuple(items)) for step, items in sorted(by_step.items())]
    monkeypatch.setattr(multi_export, "loop_positions", lambda *a: None)
    monkeypatch.setattr(multi_export, "judged_steps", lambda *a: iter(steps))
    monkeypatch.setattr(multi_export, "round_end_payload", lambda ends, keys, window: {"losses": [
        {"step": 5, "aircraft": ["a", "b"], "answering": ["a"]}], "faultySteps": 0})
    flown = SimpleNamespace(records=[SimpleNamespace(key="a"), SimpleNamespace(key="b")], members=[[0, 1]],
                            fault_readings=lambda w: {4: frozenset({"r"})}, speaking=SimpleNamespace(start=0))
    window = SimpleNamespace(step_s=lambda step: 10.0 * step, step0_s=0.0, scene=SimpleNamespace(
        geometry=SimpleNamespace(code="KXXX")))
    context = SimpleNamespace(separations={"KXXX": None}, finals={"KXXX": None}, words=SimpleNamespace(
        spec=SimpleNamespace(step_s=2.0)))
    written = multi_export.round_end(context, flown, 0, window, [None, None])["losses"]
    assert [(x["step"], sorted(x["aircraft"]), x["answering"]) for x in written] == [
        (3, ["a", "r"], []), (5, ["a", "b"], ["a"]), (5, ["b", "r"], []), (9, ["a", "b"], [])]
    assert written[0]["readsFault"] is False and written[2]["costsW"] is False
    # "r" reads a faulty point at step 4: after the onset of (a, r) at 3, within the 2 Δ before (b, r) at 5
    assert [x["readsFault"] for x in written if not x["answering"]] == [False, True, False]


@WAITS_FOR_FRONTEND
def test_the_frontend_fixtures_are_what_the_export_writes(tmp_path, monkeypatch):
    """The stage D fixtures the frontend's readers are tested on are the export's output today (as stage C's); a change
    of the export moves them, and this test says so until they are written again (``AEROVIZ_WRITE_FIXTURES=1``)."""
    texts = stage_d_set(tmp_path, monkeypatch)
    if os.environ.get("AEROVIZ_WRITE_FIXTURES") == "1":
        for name, text in texts.items():
            (FIXTURES / name).parent.mkdir(parents=True, exist_ok=True)
            (FIXTURES / name).write_text(text, encoding="utf-8")
    for name, text in texts.items():
        assert (FIXTURES / name).read_text(encoding="utf-8") == text, (
            f"{FIXTURES / name} is not what the export writes now: AEROVIZ_WRITE_FIXTURES=1 writes it again")


def test_the_export_flies_a_window_as_the_selection_readout_does(tmp_path, monkeypatch):
    """Stage D's export flies a window as its selection readout does (`multi_readout.read_batch`, the readout's seed and
    the window's place): each commanded aircraft's words and outcome the same."""
    from ts_transformer.campaign import multi_readout

    s, two, window, model, keys = two_window(tmp_path, monkeypatch)
    settings = SimpleNamespace(spans_s=[window.span_s], batch_rows=[2], gpu_batch_rows=[], readout_seed=1337,
                               masks=DEFAULT_CONTRACT, shortfall_margin=0.0)
    ((ends, _, _, _),) = multi_readout.read_batch(model, two, [window], [0], settings, "train")
    flying = multi_export.STAGE_D.flying(two, settings, multi_export.STAGE_D.drawn_numbers(settings, 1337))
    (said,), _, _ = export.fly_round(model, two, "train", [window], flying)
    assert [x["outcome"] for x in said] == [end.outcome for end in ends]
    for payload, end in zip(said, ends, strict=True):
        assert payload["words"] == end.words.astype(int).tolist()
