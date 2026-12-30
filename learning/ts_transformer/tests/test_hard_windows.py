"""The hard list: its file (`campaign.hard_list`), a round's draw with it (`round_draw.draw_with_hard`) and the runner
that writes it (`experiments.hard_windows`), on A26's one-flight synthetic artefact. Every write root under tmp."""

from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from ts_transformer.campaign import round_loop
from ts_transformer.campaign.hard_list import HARD_LIST_SCHEMA, hard_among, hard_list_setting, hard_windows_of
from ts_transformer.campaign.round_draw import draw_round, draw_with_hard
from ts_transformer.campaign.round_settings import KINDS
from ts_transformer.experiments import hard_windows
from ts_transformer.post.reward import LANDED
from ts_transformer.tests.test_round_loop import _context, _settings
from ts_transformer.tests.test_window_loop import setup  # noqa: F401
from traffic_windows.kind_names import MOVED_START, REAL


def _file(path, windows, most_landed=2, **changed):
    path.write_text(json.dumps({"schema": HARD_LIST_SCHEMA, "smoke": False, "most_landed": most_landed,
                                "windows": windows, **changed}))
    return hard_list_setting(path)


def _row(flight, landed, row0_s=0.0):
    return {"flight": flight, "row0_s": row0_s, "airport": "KXXX", "landed": landed}


def test_a_hard_list_gives_the_windows_landed_in_at_most_its_bound_and_refuses_another_file(tmp_path):
    path = tmp_path / "hard_windows.json"
    setting = _file(path, [_row("a", 0), _row("b", 2, 8.0), _row("c", 3)])
    assert hard_windows_of(setting, formal=True) == {("a", 0.0), ("b", 8.0)}
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="not the hard list of the campaign"):
        hard_windows_of(setting, formal=True)
    with pytest.raises(ValueError, match="lists no hard window"):
        hard_windows_of(_file(path, [_row("c", 3)]), formal=True)
    with pytest.raises(ValueError, match="is a other file"):
        hard_windows_of(_file(path, [_row("a", 0)], schema="other"), formal=True)
    smoke = _file(path, [_row("a", 0)], smoke=True)
    assert hard_windows_of(smoke, formal=False) == {("a", 0.0)}
    with pytest.raises(ValueError, match="a smoke's hard list"):
        hard_windows_of(smoke, formal=True)


def test_a_list_of_another_artefact_is_refused():
    window = lambda key: SimpleNamespace(commanded=SimpleNamespace(key=key), row0_s=0.0)
    a, b = window("a"), window("b")
    assert hard_among([a, b], {("b", 0.0)}) == [b]
    with pytest.raises(ValueError, match="another artefact"):
        hard_among([a, b], {("b", 0.0), ("c", 0.0)})


def test_a_round_draws_its_plain_windows_as_before_then_those_of_the_list_without_a_repeat(setup):  # noqa: F811
    """The plain windows are those of a round without a list (the same numbers); the hard ones follow, none of a kind
    and flight already drawn: the one flight's real window, drawn plain, is a shortfall of the hard part."""
    context = _context(setup)
    real, = context.splits["train"]["windows"]
    plain, hard = {**dict.fromkeys(KINDS, 0), REAL: 1}, {**dict.fromkeys(KINDS, 0), REAL: 1, MOVED_START: 1}
    windows, record = draw_with_hard(context, plain, hard, {(real.commanded.key, real.row0_s)}, np.random.default_rng(3))
    before, counted = draw_round(context, plain, np.random.default_rng(3))
    assert windows[:1] == before and [w.kind for w in windows] == [REAL, MOVED_START]
    assert {k: v for k, v in record.items() if k != "hard"} == counted
    assert record["hard"]["drawn"] == {REAL: 0, MOVED_START: 1} and record["hard"]["shortfall"] == {REAL: 1}
    assert (record["hard"]["first_place"], record["hard"]["listed"]) == (1, 1)


def test_stage_c_draws_from_the_list_its_settings_name(setup, tmp_path):  # noqa: F811
    context = _context(setup)
    real, = context.splits["train"]["windows"]
    counts = {**dict.fromkeys(KINDS, 0), MOVED_START: 1}
    settings = _settings(hard_list=_file(tmp_path / "h.json", [_row(real.commanded.key, 0, real.row0_s)]),
                         hard_per_kind=counts, per_kind={**dict.fromkeys(KINDS, 0), REAL: 1})
    windows, record = round_loop.STAGE_C.draw(context, settings, 0)
    assert [w.kind for w in windows] == [REAL, MOVED_START] and "hard" in record
    again, _ = round_loop.STAGE_C.draw(context, settings, 0)
    assert [round_loop.window_record(w) for w in again] == [round_loop.window_record(w) for w in windows]


def test_a_screened_batch_counts_each_window_s_landings_over_its_draws_and_lets_its_flights_go(monkeypatch):
    ends = {0: [LANDED, "x"], 1: [LANDED, LANDED], 2: ["x", "x"]}
    monkeypatch.setattr(hard_windows, "read_batch", lambda model, context, windows, places, settings, split, draw: [
        SimpleNamespace(outcome=o) for o in ends[draw]])
    released = []
    context = SimpleNamespace(splits={"train": {"start": SimpleNamespace(release=lambda: released.append(1))}})
    read = hard_windows.screen_stage(3).read_batch
    assert read(None, context, [], [4, 7], None, "train", 0) == [2, 1] and released == [1]


def test_the_runner_writes_every_window_with_its_landed_count(setup, tmp_path, monkeypatch):  # noqa: F811
    """The runner's file: every train window of the pool, its landed count at its own place whatever the batches'
    order; the train split alone opened; an airport's counts; a bound not below the draws refused."""
    context = _context(setup)
    settings = _settings()
    campaign = tmp_path / "campaign"
    (campaign / "round_0").mkdir(parents=True)
    (campaign / "round_0" / "checkpoint.pt").write_bytes(b"x")
    inputs = {key: str(tmp_path / key) for key in ("prior", "instructions", "executor", "windows", "procedure_root")}
    (campaign / "campaign.json").write_text(json.dumps({"schema": round_loop.CAMPAIGN_SCHEMA, "inputs": {
        **inputs, "settings": asdict(settings), "smoke": False}}))
    opened = []

    class Workers:
        def __init__(self, context, settings, workers, device, *, stage, selection):
            self.windows = selection["train"]

        def read(self, model, windows, places, split, draw, devices):
            return [[1 for _ in batch] for batch in places]

        def close(self):
            pass

    monkeypatch.setattr(hard_windows, "Speakers", Workers)
    monkeypatch.setattr(hard_windows, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(hard_windows, "round_model", lambda *a: None)
    monkeypatch.setattr(hard_windows, "open_context", lambda *a, **k: (opened.append(k["splits"]), context)[1])
    argv = ["--campaign", str(campaign), "--round", "0", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit):
        hard_windows.main([*argv, "--most-landed", "8"])
    assert hard_windows.main(argv) == 0 and opened == [("train",)]
    path = tmp_path / "out" / "hard_windows.json"
    held = json.loads(path.read_text())
    real, = context.splits["train"]["windows"]
    code = setup["geometry"].code
    assert held["windows"] == [{"flight": real.commanded.key, "row0_s": real.row0_s, "airport": code, "landed": 1}]
    assert held["airports"] == {code: {"read": 1, "hard": 1}} and held["split"] == "train"
    assert hard_windows_of(hard_list_setting(path), formal=True) == {(real.commanded.key, real.row0_s)}
