"""Stage C, C10: the round of a post-training campaign (`campaign.round_loop`; post-training §2, §8 C10) — on
A26's one-flight synthetic artefact (the fixture of `test_window_loop`); every write root under tmp."""

from __future__ import annotations

import dataclasses
import itertools
import json
import time
from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import data_roots
from ts_transformer import repo_layout
from ts_transformer.autopilot.start import Start, start_moved
from ts_transformer.campaign import round_draw, round_loop, round_pass, round_readout, round_settings, round_speak
from ts_transformer.campaign.round_draw import batches, draw_round
from ts_transformer.campaign.round_loop import (
    STAGE_C, done_rounds, open_campaign, run_campaign, speak_round, start_model, window_record,
)
from ts_transformer.campaign.round_pass import train_pass, update_pairs
from ts_transformer.campaign.round_readout import selection_read
from ts_transformer.campaign.round_settings import BY_RULE, INPUT_PATHS, KINDS, PASS_DRAWS_ON, Context, Settings
from labeller.artefact import closed_loop_sentences
from ts_transformer.post.branches import EQUAL, first_numbers, landed_numbers
from ts_transformer.post.loss import DATA_WEIGHT, KL_WEIGHT
from traffic_windows.recorded import NO_START_MOVE
from traffic_windows.kind_names import COMPRESSED, INSERTED, LEADER_MOVED, MOVED_START, REAL
from ts_transformer.prior.checkpoint import claim_validation_read
from ts_transformer.prior.source import ArtefactSource
from ts_transformer.tests.test_grpo_round import _ahead, _round
from ts_transformer.tests.test_window_loop import CPU, DELTA, setup  # noqa: F401
from vocabulary.masks.procedure import PROCEDURE_MASKS

PER_KIND = {REAL: 1, INSERTED: 1, LEADER_MOVED: 1, MOVED_START: 1, COMPRESSED: 0}


class _Spoken(Exception):
    """Raised by a stub round once it has what it was given."""


@pytest.mark.parametrize("attention", ["copied", "merged"])
def test_a_batch_is_spoken_with_its_campaigns_front_attention(monkeypatch, attention):
    """Multi-aircraft control D190 (2): stage C's batch gives its window loops the campaign's `Settings.front_attention`
    (how a window's copies read the front they hold once)."""
    seen = {}

    def spoken(*args, **kwargs):
        seen.update(kwargs["loop_options"])
        raise _Spoken

    monkeypatch.setattr(round_speak, "sampled_round", spoken)
    context = SimpleNamespace(start_loop=lambda split, batch: None, loop_inputs=lambda split: None)
    with pytest.raises(_Spoken):
        round_speak.speak_batch(None, context, [], [], _settings(front_attention=attention), 0, None, 0)
    assert seen == {"attention": attention}


def _settings(**changed):
    values = dict(rounds=2, per_kind=PER_KIND, batch_windows=2, continuations=2, seed=1337, prior_lr=1e-4,
                  traffic_lr=1e-3, weight_decay=0.0, update_groups=1, data_sentences=1, select_per_airport=1,
                  traffic_hidden=16, traffic_heads=4, start=None, method=round_settings.GRPO, select_seed=1337,
                  **round_settings.C_KEPT)
    return Settings(**{**values, **changed})


def _inputs(settings, root, **paths):
    """A campaign's inputs, its paths under ``root``'s linked data trees (``paths``: one changed; made, never read)."""
    values = {"prior": "outputs/learning/POOLED/prior/base/run",
              "instructions": "outputs/learning/POOLED/instruction_language/v",
              "executor": "outputs/learning/POOLED/executor/v", "windows": "outputs/learning/POOLED/post/windows",
              "procedure_root": "data/airports", **paths}
    for path in values.values():
        (root / path).mkdir(parents=True, exist_ok=True)       # held here: read as recorded (`data_roots.this_checkout`)
    return {**{key: str(root / path) for key, path in values.items()}, "settings": asdict(settings), "smoke": False}


def _context(s):
    """The campaign's context on the fixture's artefact: its train split read as the select days too (the artefact has
    a train split only), with the split's opened `Start`."""
    code = s["geometry"].code
    train = {"windows": s["windows"], "commandable": s["windows"],          # every fixture flight holds a sentence
             "sentences": closed_loop_sentences(s["directory"], "train", DELTA, s["words"].spec),
             "flights": s["flights"], "signals": {}, "faults": {code: {}}}
    from labeller.artefact import load_signals

    train["signals"] = {x.dataset_id: x for x in load_signals(s["directory"], "train")}
    train["start"] = Start(s["directory"], "train", DELTA, s["directory"].parent / "executor")
    data = ArtefactSource(s["directory"], DELTA, "full", "all").sentences("train", code)
    return Context(instructions=s["directory"], executor=s["directory"].parent / "executor",
                   edges_reference=s["reference"], device=CPU, words=s["words"], interval_s=DELTA, base=s["base"],
                   base_identity={"base": "the fixture's"}, geometries=s["geometries"], finals=s["finals"],
                   splits={"train": train, "select": train}, data=data)


def test_the_context_holds_the_base_on_its_device(monkeypatch, tmp_path):
    """`open_context` puts the base on the context's device in eval mode, for every caller (the loss's pull reads it
    beside the model: a base left on the CPU failed C8's first profile on the GPU). The inputs stubbed; "meta" stands in
    for the GPU."""
    base = torch.nn.Linear(2, 2).train()
    base.config = SimpleNamespace(variant="full")
    prior = SimpleNamespace(checkpoint=SimpleNamespace(model=base, identity={}), interval_s=4.0, geometries={},
                            selection="landed")
    monkeypatch.setattr(round_settings, "open_prior", lambda *a, **k: prior)
    monkeypatch.setattr(round_settings, "load_spec", lambda instructions: None)
    monkeypatch.setattr(round_settings, "Words", lambda spec: None)
    monkeypatch.setattr(round_settings, "ArtefactSource", lambda *a: None)
    context = round_settings.open_context(tmp_path, tmp_path, tmp_path, tmp_path, torch.device("meta"), tmp_path,
                                      formal=False, procedure_rules="final", speed_mask="crossing",
                                      data=False, splits=())
    assert next(context.base.parameters()).device.type == "meta" and not context.base.training


def test_the_settings_take_a_count_of_every_kind_and_positive_sizes():
    assert set(_settings().per_kind) == set(KINDS)
    with pytest.raises(ValueError, match="each kind"):
        _settings(per_kind={REAL: 1})
    with pytest.raises(ValueError, match="not all zero"):
        _settings(per_kind=dict.fromkeys(KINDS, 0))
    with pytest.raises(ValueError, match="positive"):
        _settings(update_groups=0)


def test_a_batch_commands_each_flight_once_in_signal_order():
    windows = [SimpleNamespace(signal_index=i, signal_indices=(i,), span_s=0.0)                  # stage C: one aircraft
               for i in (3, 3, 1, 2, 3, 1)]
    out = batches(windows, 2)
    assert sorted(p for b in out for p in b) == list(range(6))
    for b in out:
        flights = [windows[p].signal_index for p in b]
        assert len(b) <= 2 and flights == sorted(set(flights))
    assert out == [[2, 0], [3, 1], [5, 4]]


def test_the_draw_counts_each_kind_and_its_shortfall(setup):
    """One flight: a real window and its window B; no flight for A to insert, no aircraft ahead for D — a shortfall,
    recorded. The same seed draws the same windows."""
    context = _context(setup)
    windows, counted = draw_round(context, PER_KIND, np.random.default_rng([1, 0]))
    assert [w.kind for w in windows] == [REAL, MOVED_START]
    assert counted["drawn"] == {REAL: 1, INSERTED: 0, LEADER_MOVED: 0, MOVED_START: 1}
    assert counted["shortfall"] == {INSERTED: 1, LEADER_MOVED: 1} and counted["left_out_inside_loss"] == {}
    assert windows[1].start_move != NO_START_MOVE and windows[0].start_move == NO_START_MOVE
    again, _ = draw_round(context, PER_KIND, np.random.default_rng([1, 0]))
    assert [asdict(w.start_move) for w in again] == [asdict(w.start_move) for w in windows]
    assert batches(windows, 2) == [[0], [1]]                     # the real window and its B command the same flight


def test_d231_a_round_draws_its_compressed_windows_last_and_records_their_c(setup):
    """D231: a compressed window is built from the real window, after its other kinds (B here keeps its numbers), and
    its record holds its c; no other window's record has the field."""
    context = _context(setup)
    windows, counted = draw_round(context, {**PER_KIND, COMPRESSED: 1}, np.random.default_rng([1, 0]))
    assert [w.kind for w in windows] == [REAL, MOVED_START, COMPRESSED] and counted["drawn"][COMPRESSED] == 1
    assert windows[2].commanded.key == windows[0].commanded.key
    before, _ = draw_round(context, PER_KIND, np.random.default_rng([1, 0]))
    assert asdict(windows[1].start_move) == asdict(before[1].start_move)
    record = window_record(windows[2])
    assert record["compression"] == windows[2].compression and 0.8 <= record["compression"] < 1.0
    assert all("compression" not in window_record(w) for w in windows[:2])
    assert batches(windows, 3) == [[0], [1], [2]]                # the three command the same flight


def test_d231_a_settings_record_without_compressed_windows_reads_none():
    recorded = {**asdict(_settings()), "per_kind": {kind: n for kind, n in PER_KIND.items() if kind != COMPRESSED}}
    assert Settings(**recorded).per_kind[COMPRESSED] == 0
    assert asdict(Settings(**recorded)) == asdict(_settings())
    with pytest.raises(ValueError, match="each kind"):
        _settings(per_kind={REAL: 1, COMPRESSED: 1})


def test_the_pass_reads_the_groups_file_by_file_a_few_at_a_time(setup, tmp_path):
    s = setup
    context = _context(s)
    settings = _settings(update_groups=2)
    model, optimizer = start_model(context, settings)
    (group,) = _round(s, model, [_ahead(s["windows"][0])]).groups
    rewarded = replace(group, continuations=(replace(group.continuations[0], reward=1.0), group.continuations[1]))
    directory = tmp_path / "round"
    directory.mkdir()
    torch.save([rewarded] * 3, directory / "groups_0.pt")          # 3 groups: an update of 2, then of 1
    torch.save([], directory / "groups_1.pt")                      # a batch without an informative group
    torch.save([rewarded], directory / "groups_10.pt")             # read after groups_1 (by number, not by name)
    updates = list(update_pairs(directory, context.data, settings, np.random.default_rng(0), CPU))
    sizes = [[piece.rows.asked.shape[0] for piece in pieces] for pieces, _ in updates]
    assert sizes == [[3, 3], [3], [3]]                             # a piece a group, 3 sentences each
    alone = list(update_pairs(directory, None, settings, np.random.default_rng(0), CPU))     # no data term
    assert [[p.rows.asked.shape[0] for p in pieces] for pieces, _ in alone] == sizes
    assert all(rows is None for _, rows in alone) and all(rows is not None for _, rows in updates)
    before = [p.detach().clone() for p in model.parameters()]
    passed = train_pass(model, context, optimizer, directory, settings, np.random.default_rng(0))
    assert passed["updates"] == 3 and np.isfinite(passed["loss"]) and not model.training and "data" in passed
    fresh, fresh_optimizer = start_model(context, settings)
    without = train_pass(fresh, context, fresh_optimizer, directory, settings, np.random.default_rng(0), data_term=False)
    assert without["updates"] == 3 and np.isfinite(without["loss"]) and "data" not in without
    assert any(not torch.equal(a, p) for a, p in zip(before, model.parameters()))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert train_pass(model, context, optimizer, empty, settings, np.random.default_rng(0)) == {
        "updates": 0, "passes": [{"updates": 0}], "update_rows": [[]]}
    (rows,) = passed["update_rows"]                                # D219 (4): a row an update
    assert len(rows) == 3 and sum(r["words"] for r in rows) == passed["words"]
    assert all(r["grad_norm"] > 0 and r["ratio_max"] > 0 and r["dual_clipped"] == 0 for r in rows)
    twice = train_pass(model, context, optimizer, directory, settings, np.random.default_rng(0), epochs=2)
    assert twice["updates"] == 6 and [p["updates"] for p in twice["passes"]] == [3, 3]      # D169: each pass's means
    assert twice["loss"] == pytest.approx(np.mean([p["loss"] for p in twice["passes"]]))


@dataclasses.dataclass(frozen=True)
class _Piece:
    """A fake `samples`' piece: the groups it holds (one here) and the key `update_pairs` gives it."""
    groups: tuple
    key: tuple | None = None


def _fake_samples(pieces_per_group: int = 1):
    """`samples` of one group as ``pieces_per_group`` pieces, each holding that group."""
    return lambda groups, device, scale, reversal_weight, waste_weight, late_weight, shortfall_weight: (
        SimpleNamespace(pieces=lambda windows: [_Piece(tuple(groups)) for _ in range(pieces_per_group)]))


def _origin(group: int) -> tuple[int, int]:
    """The place of a fixture group (file 0 holds 0–7, file 1 holds 10–14): its file and its index there."""
    return (0, group) if group < 10 else (1, group - 10)


def test_the_pass_shuffles_each_file_s_groups_by_the_round_s_numbers(tmp_path, monkeypatch):
    """D130: each file's groups in an order drawn by the round's numbers, the files still in the order spoken; the same
    numbers give the same order."""
    directory = tmp_path / "round"
    directory.mkdir()
    torch.save(list(range(8)), directory / "groups_0.pt")
    torch.save(list(range(10, 15)), directory / "groups_1.pt")
    monkeypatch.setattr(round_pass, "samples", _fake_samples())                     # samples alone: one piece
    monkeypatch.setattr(round_pass, "group_scale", lambda group: 1.0)              # the fixture's groups are numbers
    monkeypatch.setattr(round_pass, "collate", lambda sentences, device: None)
    settings = _settings(update_groups=3)

    def updates(seed):
        drawn = list(update_pairs(directory, list(range(4)), settings, np.random.default_rng(seed), CPU))
        # code review §8.1: each piece keyed by its group's place before the shuffle, whatever the order drawn
        assert all(piece.key == (*_origin(piece.groups[0]), 0) for pieces, _ in drawn for piece in pieces)
        return [[g for piece in pieces for g in piece.groups] for pieces, _ in drawn]   # each piece one group

    chunks = updates([1337, 0, 1])
    first = [g for chunk in chunks for g in chunk]
    assert sorted(first[:8]) == list(range(8)) and sorted(first[8:]) == list(range(10, 15))
    assert first != sorted(first) and updates([1337, 0, 1]) == chunks and updates([1337, 1, 1]) != chunks
    # the file is shuffled before it is cut, so an update mixes groups spoken more than one update apart
    assert any(max(c) - min(c) >= settings.update_groups for c in chunks)


def test_d274_a_files_groups_past_its_last_full_update_go_first_into_the_next_files(tmp_path, monkeypatch):
    """Multi-aircraft control D274: with ``carry_groups`` every update but the round's last holds `update_groups`
    groups; a file's rest opens the next file's first update, before that file's own shuffled groups; without it, each
    file's last update may hold fewer (with this fixture's one data sentence, whose draw takes no numbers, the order
    of the groups is the same either way)."""
    directory = tmp_path / "round"
    directory.mkdir()
    torch.save(list(range(8)), directory / "groups_0.pt")
    torch.save(list(range(10, 15)), directory / "groups_1.pt")
    monkeypatch.setattr(round_pass, "collate", lambda sentences, device: None)

    def updates(carry, pieces_per_group=1):
        monkeypatch.setattr(round_pass, "samples", _fake_samples(pieces_per_group))
        monkeypatch.setattr(round_pass, "group_scale", lambda group: 1.0)          # the fixture's groups are numbers
        drawn = list(update_pairs(directory, [0], _settings(update_groups=3), np.random.default_rng(5), CPU,
                                  carry_groups=carry))
        # code review §8.1: a carried group keeps its own file's place; a group's pieces are told apart by their number
        keys = [piece.key for pieces, _ in drawn for piece in pieces]
        assert keys == [(*_origin(piece.groups[0]), p % pieces_per_group) for p, piece in
                        enumerate(piece for pieces, _ in drawn for piece in pieces)] and len(set(keys)) == len(keys)
        return [[g for piece in pieces[::pieces_per_group] for g in piece.groups] for pieces, _ in drawn]

    alone, carried = updates(False), updates(True)
    assert updates(True, pieces_per_group=2) == carried
    assert [len(u) for u in alone] == [3, 3, 2, 3, 2] and [len(u) for u in carried] == [3, 3, 3, 3, 1]
    assert [g for u in alone for g in u] == [g for u in carried for g in u]
    assert carried[2][:2] == alone[2] and carried[2][2] >= 10


def _digest(model) -> float:
    return float(sum(p.detach().double().sum() for p in model.parameters()))


class _OneCall:
    """A split's start that starts every batch by the one-call form (`start_moved`): the reference of C13's `Start`."""

    def __init__(self, directory, executor):
        self.directory, self.executor = directory, executor

    def moved(self, sentences, moves, *, most_go_arounds, device):
        return start_moved(self.directory, "train", DELTA, sentences, self.executor, moves,
                           most_go_arounds=most_go_arounds, device=device)


def _same_ends(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert (x.index, x.kind, x.outcome, x.reward, x.go_arounds, x.speed_mask_rows, x.faulty_steps,
                x.loss_reads_fault) == (y.index, y.kind, y.outcome, y.reward, y.go_arounds, y.speed_mask_rows,
                                        y.faulty_steps, y.loss_reads_fault)
        assert np.array_equal(x.words, y.words) and np.array_equal(x.states, y.states)


def test_a_round_started_through_start_is_the_round_started_by_the_one_call_form(setup, tmp_path, monkeypatch):
    """C13: the windows started through the split's opened `Start` speak the round the one-call `start_moved` speaks —
    its record and its groups' bytes (the words, the rewards), and the readout's ends (the words, the rewards, the
    states) — a short window (its own flight inserted 8 s ahead, `_ahead`), the second pass on the series the start
    kept; and window B's moved start is the one-call form's, started twice."""
    from traffic_windows.kinds import B_HEIGHT_M, B_SPEED_SCALE, B_TURN_DEG
    from traffic_windows.kinds import moved_start_window

    s = setup
    context = _context(s)
    reference = replace(context, splits={"train": {**context.splits["train"],
                                                   "start": _OneCall(s["directory"], context.executor)}})
    settings = _settings(continuations=2)
    model, _ = start_model(context, settings)
    real = s["windows"][0]
    moved = moved_start_window(real, np.random.default_rng(3), turn_deg=B_TURN_DEG, height_m=B_HEIGHT_M,
                               speed_scale=B_SPEED_SCALE)
    windows = [_ahead(real)]                       # window B carries no other aircraft: its start compared below
    here, there = tmp_path / "start", tmp_path / "one_call"
    here.mkdir()
    there.mkdir()
    assert (speak_round(model, context, windows, settings, 0, here)
            == speak_round(model, reference, windows, settings, 0, there))
    assert sorted(p.name for p in here.iterdir()) == sorted(p.name for p in there.iterdir())
    assert all((here / p.name).read_bytes() == p.read_bytes() for p in there.glob("*.pt"))
    assert all(json.loads((here / p.name).read_text())["record"] == json.loads(p.read_text())["record"]
               for p in there.glob("record_*.json"))           # D185: each batch's record (its launch's time apart)
    _same_ends(round_readout.read_batch(model, context, windows, [0], settings, "train"),
               round_readout.read_batch(model, reference, windows, [0], settings, "train"))
    assert moved.start_move != NO_START_MOVE
    for _ in range(2):                                 # the second start on the series the first kept
        a, b = (c.start_loop("train", [moved])([moved.signal_index]) for c in (context, reference))
        assert a[1] == b[1] and all(np.array_equal(a[2][i], b[2][i]) for i in a[2])
        assert all(torch.equal(getattr(a[0].executor.inputs, f), getattr(b[0].executor.inputs, f))
                   for f in ("initial_state", "aero_params", "frame_params", "max_thrust_n"))
        assert torch.equal(a[0].executor.time_limit_s, b[0].executor.time_limit_s)


def test_the_pass_memory_measures_one_group_alone_and_takes_the_largest_peak(monkeypatch):
    """O15 with the update in pieces (post-training §2 item 5): the memory rule asks the profile for one group as well as
    for an update's groups, so the widest and the densest group alone are measured, and the pass's peak is the largest
    of every update measured (here the densest group's)."""
    from pathlib import Path


    asked = []

    def measure(model, context, directory, settings, counts, *, windows_per_piece, piece_gib, data_term):
        asked.append(list(counts))
        assert windows_per_piece == 1 and piece_gib is None and data_term       # stage C: with the data term
        return {"groups_written": 9, "updates": {"1": {"gpu_peak_reserved_gib": 1.0},
                                                 "1_densest": {"gpu_peak_reserved_gib": 3.0},
                                                 "4": {"gpu_peak_reserved_gib": 2.0}}, "piece_memory": None}

    monkeypatch.setattr(round_loop, "pass_memory", measure)
    monkeypatch.setattr(round_loop, "start_model", lambda context, settings: (None, None))
    monkeypatch.setattr(round_loop, "gpu_used", lambda: 5 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 1 << 30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    out = round_loop.pass_memory_of(SimpleNamespace(device=torch.device("cuda")), SimpleNamespace(update_groups=4),
                                    Path("groups"))
    assert asked == [[1, 4]]
    assert out == {"peak": (5 << 30) - (1 << 30) + (3 << 30), "now": 5 << 30, "groups": 9, "piece_memory": None}


def test_each_batch_is_spoken_on_the_device_its_place_gives_the_same_every_time():
    """Multi-aircraft control D191: of every period of batches by index, its first ones on the CPU and the others on the
    speak device; the rule gives the same devices every time; its default puts every batch on the speak device."""
    rule = [round_speak.batch_device(k, 2, 5, "cuda") for k in range(12)]
    assert rule == ["cpu", "cpu", "cuda", "cuda", "cuda"] * 2 + ["cpu", "cpu"]
    assert rule == [round_speak.batch_device(k, 2, 5, "cuda") for k in range(12)]
    assert {round_speak.batch_device(k, _settings().cpu_batches, _settings().cpu_period, "cuda")
            for k in range(12)} == {"cuda"}


def test_a_batch_whose_squares_reach_the_bound_goes_to_the_speak_device_whatever_its_place():
    """The user (2026-10-11, after batch 186 of stage D's formal round 5): `batch_kinds` gives each batch the rule's
    device (`batch_device`), but a batch whose sum of commanded aircraft squared (`window_squares`) reaches
    ``gpu_squares`` the speak device's; 0 moves no batch."""
    windows = [SimpleNamespace(signal_indices=range(n)) for n in (13, 6, 3, 2, 1)]
    places = [[0], [1, 2], [3, 4], [2, 3, 4]]                            # squares 169, 45, 5, 14
    assert [round_draw.window_squares(windows, p) for p in places] == [169, 45, 5, 14]
    assert round_speak.batch_kinds(windows, places, 4, 4, 0, "cuda") == ["cpu"] * 4
    assert round_speak.batch_kinds(windows, places, 4, 4, 45, "cuda") == ["cuda", "cuda", "cpu", "cpu"]
    assert round_speak.batch_kinds(windows, places, 1, 2, 170, "cuda") == ["cpu", "cuda", "cpu", "cuda"]
    with pytest.raises(ValueError, match="gpu_squares"):
        _settings(gpu_squares=-1)


def test_a_round_speaks_its_batches_of_the_longest_span_first_and_sums_them_by_batch(tmp_path, monkeypatch):
    """D194 (2): the batches not done are spoken longest span first, the batches of one span by index (stage C's windows,
    span 0: by index); the round's record sums them in batch order, as before."""
    spans = [300.0, 1200.0, 600.0, 1200.0, 300.0]
    windows = [SimpleNamespace(span_s=span) for span in spans]
    stage = SimpleNamespace(batches=lambda windows, settings: [[k] for k in range(len(windows))],
                            record=lambda window: {"span_s": window.span_s}, kinds=round_loop.STAGE_C.kinds)
    order = []

    def spoken(stage, model, context, windows, places, settings, round_, directory, k, launch):
        order.append(k)
        return {"groups": k, "differed": [k], "outcomes": {}}

    monkeypatch.setattr(round_loop, "spoken_batch", spoken)
    record = speak_round(None, SimpleNamespace(device=CPU), windows, _settings(), 0, tmp_path, stage=stage,
                         launch={"utc": "", "commit": "", "dirty": False})
    assert order == [1, 3, 2, 0, 4]
    assert record["differed"] == [0, 1, 2, 3, 4] and record["groups"] == 10


def test_a_resume_reads_back_each_done_batch_whatever_device_spoke_it(tmp_path):
    """D185's resume (the user, 2026-10-11): a done batch is read back whatever device spoke it, so that a resume may
    change the rule and the workers in the middle of a round; a batch of another draw is still refused."""
    from io_utils import write_json_atomic

    stage = SimpleNamespace(record=lambda w: w)
    windows, places = list(range(4)), [[k] for k in range(4)]
    for k, device in ((0, "cpu"), (1, "cuda"), (2, "cuda"), (3, "cpu")):
        write_json_atomic(round_speak.batch_record_path(tmp_path, k),
                          {"batch": k, "record": {"k": k}, "windows": [k], "launch": {}, "device": device})
    assert round_speak.done_batches(tmp_path, windows, places, stage) == {k: {"k": k} for k in range(4)}
    write_json_atomic(round_speak.batch_record_path(tmp_path, 3),
                      {"batch": 3, "record": {"k": 3}, "windows": [9], "launch": {}, "device": "cpu"})
    with pytest.raises(SystemExit, match="batch 3 of another draw"):
        round_speak.done_batches(tmp_path, windows, places, stage)


def short_round(monkeypatch, s):
    """The round's windows replaced by one short window (its own flight inserted 8 s ahead: lost at its first row flown,
    one branch point), so a round flies only a few rows; the draw has its own test, the real window's whole flight
    `test_grpo_round`."""
    window = _ahead(s["windows"][0])
    monkeypatch.setattr(round_loop, "draw_round", lambda context, per_kind, rng: ([window], {"drawn": {INSERTED: 1}}))
    return window


def test_a_campaign_round_end_to_end(setup, tmp_path, monkeypatch):
    """One round through every step but the draw (`short_round`): the two passes, the pass, the selection readout (the
    real window of the select days), the record and the checkpoint with its identity."""
    s = setup
    short_round(monkeypatch, s)
    settings = _settings(rounds=1, continuations=2)
    out = tmp_path / "campaign"
    open_campaign(out, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {})
    released = []
    real = Start.release
    monkeypatch.setattr(Start, "release", lambda self: (released.append(self.split), real(self))[1])
    run_campaign(out, settings, _context(s))
    assert done_rounds(out) == 1
    assert released == ["train"]                           # C13: the round's kept series released at its start
    record = json.loads((out / "round_0" / "round.json").read_text())
    assert [w["kind"] for w in record["windows"]] == [INSERTED] and record["speaking"]["spoken_again"] == 1
    assert record["speaking"]["groups"] == 1 and record["speaking"]["outcomes"] == {"lost_separation": 1}
    assert record["groups_bytes"] > 0 and not list((out / "round_0").glob("groups_*.pt"))     # deleted after the round
    assert record["speaking"]["windows"] == 1 and sum(record["speaking"]["outcomes"].values()) == 1
    readout = record["selection_readout"][s["geometry"].code]
    assert readout["windows"] == 1 and sum(readout["outcomes"].values()) == 1
    turns = record["turns_readout"]                       # D214: the same ends' turns, beside the readout
    assert set(turns) == {s["geometry"].code, "all"} and turns["all"]["aircraft"] == 1
    assert turns["all"] == turns[s["geometry"].code] and turns["all"]["spoken_s"] > 0
    identity = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)["identity"]
    assert identity["schema"] == round_settings.POST_CHECKPOINT_SCHEMA and identity["base"] == {"base": "the fixture's"}
    assert identity["rounds"] == 1                                      # the count, not each round's windows
    # the user, 2026-11-04: an identity of the format that listed each round's windows is read as their count
    state = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)
    state["identity"] = {**identity, "schema": "ts-post-checkpoint-v1", "rounds": [record["windows"]]}
    torch.save(state, out / "round_0" / "checkpoint.pt")
    assert round_loop.held_identity(state["identity"]) == identity
    assert round_loop.held_identity({"start": state["identity"], "rounds": 3}) == {"start": identity, "rounds": 3}
    assert not round_loop.round_model(_context(s), settings, out, 0).training        # a stored round opens
    # the user, 2026-11-14: a round under the masks before the OCS floor opens under today's; another set does not
    assert identity["procedure_masks"] == PROCEDURE_MASKS
    for recorded, opens in (("procedure-masks-v5", True), ("procedure-masks-v4", False), ("another", False)):
        state["identity"] = {**identity, "procedure_masks": recorded}
        torch.save(state, out / "round_0" / "checkpoint.pt")
        if opens:
            assert not round_loop.round_model(_context(s), settings, out, 0).training
        else:
            with pytest.raises(ValueError, match="another base, masks"):
                round_loop.round_model(_context(s), settings, out, 0)


def test_the_listed_formats_name_today_s_checkpoint_formats():
    """`LISTED_ROUNDS` mirrors stage D's checkpoint format (`multi_settings` imports `round_loop`)."""
    from ts_transformer.campaign.multi_settings import MULTI_CHECKPOINT_SCHEMA
    assert set(round_loop.LISTED_ROUNDS.values()) == {round_settings.POST_CHECKPOINT_SCHEMA, MULTI_CHECKPOINT_SCHEMA}


def test_a_round_stopped_after_some_batches_resumes_by_its_batches(setup, tmp_path, monkeypatch):
    """C27, D185: a round's speaking stopped after its first batch (the second's groups written, its record not, and a
    file left under a temporary name) and spoken again gives the record and the groups files of the round spoken whole,
    byte for byte; the done batch is read back, not spoken; the batch without its record is spoken again; the
    temporary file is never read (removed). Refused by name: a done batch of another draw, or spoken on another kind of
    device than the rest."""
    s = setup
    context = _context(s)
    settings = _settings(continuations=2)
    model, _ = start_model(context, settings)
    windows = [_ahead(s["windows"][0])] * 2
    assert len(batches(windows, settings.batch_windows)) == 2
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    whole.mkdir()
    stopped.mkdir()
    record = speak_round(model, context, windows, settings, 0, whole)
    assert sorted(p.name for p in whole.iterdir()) == ["groups_0.pt", "groups_1.pt", "record_0.json", "record_1.json"]
    direct = tmp_path / "groups_0.pt"                          # the bytes of a file written in place
    torch.save(torch.load(whole / "groups_0.pt", weights_only=False), direct)
    assert direct.read_bytes() == (whole / "groups_0.pt").read_bytes()
    held = json.loads((whole / "record_1.json").read_text())
    assert held["batch"] == 1 and held["device"] == "cpu" and held["windows"] == [round_loop.window_record(windows[1])]
    assert set(held["launch"]) == {"utc", "commit", "dirty"}
    real = round_speak.speak_batch
    spoken, stop = [], [True]

    def stopping(model, context, windows, places, settings, round_, directory, k):
        spoken.append(k)
        out = real(model, context, windows, places, settings, round_, directory, k)
        if k == 1 and stop:                                       # the first launch only
            stop.clear()
            (directory / "groups_1.tmp").write_bytes(b"half written")
            raise RuntimeError("stopped")
        return out

    monkeypatch.setattr(round_loop, "speak_batch", stopping)
    with pytest.raises(RuntimeError, match="stopped"):
        speak_round(model, context, windows, settings, 0, stopped)
    assert (stopped / "groups_1.pt").exists() and not (stopped / "record_1.json").exists()
    spoken.clear()
    assert speak_round(model, context, windows, settings, 0, stopped) == record
    assert spoken == [1] and not list(stopped.glob("*.tmp"))
    for name in ("groups_0.pt", "groups_1.pt"):
        assert (stopped / name).read_bytes() == (whole / name).read_bytes()
    spoken.clear()
    assert speak_round(model, context, windows, settings, 0, stopped) == record and spoken == []   # all read back
    path = stopped / "record_0.json"
    kept = path.read_text()
    path.write_text(json.dumps({**json.loads(kept), "device": "cuda"}))      # another device: kept (the user, 2026-10-11)
    assert speak_round(model, context, windows, settings, 0, stopped) == record and spoken == []
    path.write_text(json.dumps({**json.loads(kept), "windows": [{"other": 1}]}))
    with pytest.raises(SystemExit, match="another draw"):
        speak_round(model, context, windows, settings, 0, stopped)
    path.write_text(kept)


def test_a_resume_keeps_the_round_left_half_done_unless_it_restarts_it(tmp_path):
    """D185: a resume keeps a round directory without its checkpoint (its done batches); ``restart_round`` moves it aside
    and records it."""
    settings = _settings(rounds=1)
    inputs = _inputs(settings, tmp_path)
    out = tmp_path / "campaign"
    open_campaign(out, inputs, {"head": "x", "dirty": False}, {})
    (out / "round_0").mkdir()
    (out / "round_0" / "record_0.json").write_text("{}")
    kept = open_campaign(out, inputs, {"head": "y", "dirty": False}, {})
    assert kept["aborted"] == [] and (out / "round_0" / "record_0.json").exists()
    assert kept["resumed"][-1]["restart_round"] is False
    moved = open_campaign(out, inputs, {"head": "y", "dirty": False}, {}, restart_round=True)
    assert len(moved["aborted"]) == 1 and not (out / "round_0").exists()
    assert (out / moved["aborted"][0] / "record_0.json").exists() and moved["resumed"][-1]["restart_round"] is True


def test_a_resumed_campaign_is_the_campaign_run_through(setup, tmp_path, monkeypatch):
    """The resume's mechanics, with the speaking and the readout replaced (each round writes the same informative
    groups, so every round updates the model, its data term with dropout): a round broken off is moved aside and run
    again from the last checkpoint, and the weights after the last round are those of the campaign run through, bit
    for bit; other settings are refused, and a directory that holds no campaign."""
    s = setup
    context = _context(s)
    settings = _settings(rounds=2, per_kind={**dict.fromkeys(KINDS, 0), REAL: 1}, update_groups=1)
    model, _ = start_model(context, settings)
    (group,) = _round(s, model, [_ahead(s["windows"][0])]).groups
    rewarded = replace(group, continuations=(replace(group.continuations[0], reward=1.0), group.continuations[1]))

    def speak(model, context, windows, settings, round_, directory, speakers, *, stage, launch):
        torch.save([rewarded, rewarded], directory / "groups_0.pt")
        return {"windows": len(windows)}

    monkeypatch.setattr(round_loop, "speak_round", speak)
    monkeypatch.setattr(round_loop, "selection_readout", lambda *a, **k: {"KXXX": {"reward_mean": 0.0}})
    inputs = _inputs(settings, tmp_path)
    through = tmp_path / "through"
    open_campaign(through, inputs, {"head": "x", "dirty": False}, {})
    run_campaign(through, settings, context)
    record = json.loads((through / "round_1" / "round.json").read_text())
    assert record["pass"]["updates"] == 2 and done_rounds(through) == 2
    state = torch.load(through / "round_1" / "checkpoint.pt", weights_only=False)
    broken = tmp_path / "broken"
    open_campaign(broken, inputs, {"head": "x", "dirty": False}, {})
    passes = []
    real = round_pass.train_pass

    def killed_in_round_1(*a, **k):
        passes.append(1)
        if len(passes) == 2:
            raise RuntimeError("killed")
        return real(*a, **k)

    monkeypatch.setattr(round_loop, "train_pass", killed_in_round_1)
    with pytest.raises(RuntimeError, match="killed"):
        run_campaign(broken, settings, context)
    assert done_rounds(broken) == 1 and (broken / "round_1").exists()
    monkeypatch.setattr(round_loop, "train_pass", real)
    reopened = open_campaign(broken, inputs, {"head": "y", "dirty": False}, {}, restart_round=True)
    assert len(reopened["aborted"]) == 1 and (broken / reopened["aborted"][0]).is_dir()
    assert reopened["resumed"][0]["restart_round"]
    assert reopened["resumed"][0]["git"] == {"head": "y", "dirty": False}
    run_campaign(broken, settings, context)
    resumed = torch.load(broken / "round_1" / "checkpoint.pt", weights_only=False)
    assert all(torch.equal(resumed["model"][k], state["model"][k]) for k in state["model"])
    assert any(not torch.equal(state["model"][k], v) for k, v in model.state_dict().items())   # the rounds moved it
    with pytest.raises(SystemExit, match="other inputs"):
        open_campaign(broken, _inputs(replace(settings, seed=1), tmp_path), {"head": "y", "dirty": False}, {})
    (tmp_path / "stray").mkdir()
    with pytest.raises(SystemExit, match="holds no campaign"):
        open_campaign(tmp_path / "stray", inputs, {"head": "x", "dirty": False}, {})


def _same(a, b) -> bool:
    """Equal nested states (a checkpoint: the model, the optimizer, the identity), every tensor bit for bit."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def test_a_campaign_raised_to_more_rounds_is_the_campaign_of_that_count_from_its_start(setup, tmp_path, monkeypatch):
    """D157: a campaign of 2 rounds raised to 3 by a resume runs round 2 only, rounds 0 and 1 untouched, and its round 2
    is the round 2 of a campaign of 3 rounds from its start: the checkpoint (the model, the optimizer and the identity,
    bit for bit), ``round.json`` (but its commit and time) and the selection readout. The speaking writes the same
    informative groups each round and the readout reads the weights (the resume's test); the record keeps its paths,
    raises its count and adds the resume's entry."""
    s = setup
    context = _context(s)
    three = _settings(rounds=3, per_kind={**dict.fromkeys(KINDS, 0), REAL: 1}, update_groups=1)
    two = replace(three, rounds=2)
    model, _ = start_model(context, three)
    (group,) = _round(s, model, [_ahead(s["windows"][0])]).groups
    rewarded = replace(group, continuations=(replace(group.continuations[0], reward=1.0), group.continuations[1]))

    def speak(model, context, windows, settings, round_, directory, speakers, *, stage, launch):
        torch.save([rewarded, rewarded], directory / "groups_0.pt")
        return {"windows": len(windows), "weights": _digest(model)}

    monkeypatch.setattr(round_loop, "speak_round", speak)
    monkeypatch.setattr(round_loop, "selection_readout", lambda model, *a, **k: {"KXXX": {"reward_mean": _digest(model)}})
    through, raised = tmp_path / "through", tmp_path / "raised"
    open_campaign(through, _inputs(three, tmp_path), {"head": "x", "dirty": False}, {})
    run_campaign(through, three, context)
    open_campaign(raised, _inputs(two, tmp_path), {"head": "x", "dirty": False}, {})
    run_campaign(raised, two, context)
    kept = {path: path.read_bytes() for path in sorted(raised.glob("round_[01]/*"))}
    passes = []
    real = round_pass.train_pass
    monkeypatch.setattr(round_loop, "train_pass", lambda *a, **k: (passes.append(1), real(*a, **k))[1])
    record = open_campaign(raised, _inputs(three, tmp_path), {"head": "y", "dirty": False}, {"stub": True})
    run_campaign(raised, three, context)
    assert passes == [1] and done_rounds(raised) == 3                                      # round 2 only
    assert {path: path.read_bytes() for path in sorted(raised.glob("round_[01]/*"))} == kept
    assert _same(*(torch.load(c / "round_2" / "checkpoint.pt", weights_only=False) for c in (through, raised)))
    ends = [{k: v for k, v in json.loads((c / "round_2" / "round.json").read_text()).items()
             if k not in ("git", "finished_utc", "spoken_utc", "passed_utc")} for c in (through, raised)]
    assert ends[0] == ends[1] and ends[0]["pass"]["updates"] == 2
    times = json.loads((raised / "round_2" / "round.json").read_text())
    assert times["spoken_utc"] <= times["passed_utc"] <= times["finished_utc"]       # each step's end (information)
    before = json.loads((through / "round_1" / "round.json").read_text())["selection_readout"]
    assert ends[0]["selection_readout"] != before                         # round 2 moved the weights the readout reads
    stored = json.loads((raised / "campaign.json").read_text())
    assert stored == record and stored["inputs"] == _inputs(three, tmp_path)
    (entry,) = stored["resumed"]
    assert entry["rounds"] == {"before": 2, "after": 3} and entry["git"] == {"head": "y", "dirty": False}
    assert entry["checks"] == {"stub": True} and entry["inputs"] == {k: _inputs(three, tmp_path)[k] for k in INPUT_PATHS}


def test_a_campaign_starts_from_a_round_of_another_campaign_with_a_new_optimizer(setup, tmp_path, monkeypatch):
    """The user, 2026-10-07: a campaign started from round 0 of another campaign starts from that checkpoint's weights
    (`round_model(None)`), with a new optimizer (its state after one round counts that round's updates only); a start
    whose bytes or identity are not the recorded ones is refused by name; a resume with another start is refused."""
    from io_utils import file_sha256

    s = setup
    context = _context(s)
    settings = _settings(rounds=1, per_kind={**dict.fromkeys(KINDS, 0), REAL: 1}, update_groups=1)
    model, _ = start_model(context, settings)
    (group,) = _round(s, model, [_ahead(s["windows"][0])]).groups
    rewarded = replace(group, continuations=(replace(group.continuations[0], reward=1.0), group.continuations[1]))
    monkeypatch.setattr(round_loop, "speak_round", lambda model, context, windows, settings, round_, directory, speakers, *, stage, launch: (
        torch.save([rewarded, rewarded], directory / "groups_0.pt"), {"windows": 1, "weights": _digest(model)})[1])
    monkeypatch.setattr(round_loop, "selection_readout", lambda model, *a, **k: {"KXXX": {"reward_mean": _digest(model)}})
    source, out = tmp_path / "source", tmp_path / "from_round_0"
    open_campaign(source, _inputs(settings, tmp_path), {"head": "x", "dirty": False}, {})
    run_campaign(source, settings, context)
    held = torch.load(source / "round_0" / "checkpoint.pt", weights_only=False)
    start = {"campaign": str(source), "round": 0, "checkpoint_sha256": file_sha256(source / "round_0" / "checkpoint.pt")}
    started = replace(settings, start=start, seed=2024)                     # D162: another seed than the source's
    first = round_loop.round_model(context, started, out, None).state_dict()
    assert all(torch.equal(first[k], held["model"][k]) for k in held["model"])
    assert any(not torch.equal(first[k], v) for k, v in model.state_dict().items())          # not the base's start
    open_campaign(out, _inputs(started, tmp_path), {"head": "x", "dirty": False}, {})
    run_campaign(out, started, context)
    after = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)
    spoken = json.loads((out / "round_0" / "round.json").read_text())
    updates = spoken["pass"]["updates"]
    probe = round_loop.start_model(context, settings)[0]
    probe.load_state_dict(held["model"])
    assert spoken["speaking"]["weights"] == _digest(probe)                       # round 0 spoke with the start's weights
    steps = {float(v["step"]) for v in after["optimizer"]["state"].values()}
    assert steps == {float(updates)} and {float(v["step"]) for v in held["optimizer"]["state"].values()} == {2.0}
    with pytest.raises(SystemExit, match="other inputs"):
        open_campaign(out, _inputs(settings, tmp_path), {"head": "x", "dirty": False}, {})
    with pytest.raises(ValueError, match="not the checkpoint the campaign started from"):
        round_loop.campaign_start(context, replace(started, start={**start, "checkpoint_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="another base, masks, traffic shape or round"):
        round_loop.campaign_start(context, replace(started, traffic_hidden=32))
    with pytest.raises(ValueError, match=r"takes another seed.*\(D162\)"):
        round_loop.campaign_start(context, replace(started, seed=settings.seed))
    with pytest.raises(ValueError, match="a start is its campaign, round and checkpoint_sha256"):
        replace(settings, start={"campaign": str(source)})


def test_a_resume_may_raise_the_rounds_and_change_nothing_else(tmp_path):
    """D157: fewer rounds, or more rounds with another setting or input changed, are refused by name, and the record is
    left as it was; P47: once the val read is claimed (spent or not), the rounds are not raised, a resume of the same
    count still opens."""
    settings, git = _settings(rounds=3), {"head": "x", "dirty": False}
    out = tmp_path / "campaign"
    open_campaign(out, _inputs(settings, tmp_path), git, {})
    written = (out / "campaign.json").read_text()
    with pytest.raises(SystemExit, match=r"0 done; .*not to 2"):
        open_campaign(out, _inputs(replace(settings, rounds=2), tmp_path), git, {})
    for changed in (_inputs(replace(settings, rounds=4, seed=1), tmp_path),
                    _inputs(replace(settings, rounds=4, update_groups=2), tmp_path),
                    {**_inputs(replace(settings, rounds=4), tmp_path), "smoke": True},
                    _inputs(replace(settings, rounds=4), tmp_path, executor="outputs/learning/POOLED/executor/w")):
        with pytest.raises(SystemExit, match="other inputs or settings"):
            open_campaign(out, changed, git, {})
    assert (out / "campaign.json").read_text() == written
    claim_validation_read(out, round_settings.CLAIM_READER, tmp_path / "validation", {"round": 0, "device": "cpu"})
    with pytest.raises(SystemExit, match=r"val read is claimed .*not raised after it \(P47\)"):
        open_campaign(out, _inputs(replace(settings, rounds=4), tmp_path), git, {})
    assert (out / "campaign.json").read_text() == written
    assert open_campaign(out, _inputs(settings, tmp_path), git, {})["resumed"][0]["rounds"] == {"before": 3, "after": 3}


def test_a_resume_may_lower_the_rounds_to_the_rounds_done_and_raise_them_again(tmp_path):
    """D258 (the user, 2026-10-29): a resume may lower the rounds to exactly the rounds done — the record's count from
    then on, the entry holding it before and after, a round left half done kept as it is — and to no other count; a
    later resume raises them again (D157)."""
    settings, git = _settings(rounds=3), {"head": "x", "dirty": False}
    out = tmp_path / "campaign"
    open_campaign(out, _inputs(settings, tmp_path), git, {})
    (out / "round_0").mkdir()
    (out / "round_0" / "checkpoint.pt").touch()                           # round 0 done, round 1 left half done
    (out / "round_1").mkdir()
    (out / "round_1" / "record_0.json").touch()
    written = (out / "campaign.json").read_text()
    with pytest.raises(SystemExit, match=r"a campaign of 3 rounds, 1 done; .*\(D258\), not to 2"):
        open_campaign(out, _inputs(replace(settings, rounds=2), tmp_path), git, {})
    assert (out / "campaign.json").read_text() == written
    record = open_campaign(out, _inputs(replace(settings, rounds=1), tmp_path), git, {})
    assert record["inputs"]["settings"]["rounds"] == 1 and record["resumed"][-1]["rounds"] == {"before": 3, "after": 1}
    assert json.loads((out / "campaign.json").read_text()) == record and (out / "round_1" / "record_0.json").exists()
    assert open_campaign(out, _inputs(settings, tmp_path), git, {})["resumed"][-1]["rounds"] == {"before": 1, "after": 3}


def test_a_resume_may_change_the_rule_of_the_cpus_batches_and_records_it(tmp_path):
    """D191 (the user, 2026-10-10: the next round spoken on both devices): a resume may change the rule as the rounds,
    the record's from then on and each entry holding it before and after; a record without the rule (before D191) is
    left without it while the rule holds; any other setting changed with it is still refused."""
    git = {"head": "x", "dirty": False}
    out = tmp_path / "campaign"
    open_campaign(out, _inputs(_settings(), tmp_path), git, {})
    record = json.loads((out / "campaign.json").read_text())
    for added in ("cpu_batches", "cpu_period", "gpu_squares"):              # a record from before D191
        del record["inputs"]["settings"][added]
    (out / "campaign.json").write_text(json.dumps(record))
    held = open_campaign(out, _inputs(_settings(), tmp_path), git, {})
    assert "cpu_batches" not in held["inputs"]["settings"] and held["resumed"][-1]["rule"] == {"before": [0, 1, 0],
                                                                                              "after": [0, 1, 0]}
    mixed = open_campaign(out, _inputs(_settings(cpu_batches=6, cpu_period=13, gpu_squares=150), tmp_path), git, {})
    assert [mixed["inputs"]["settings"][name] for name in round_loop.RULE] == [6, 13, 150]
    assert mixed["resumed"][-1]["rule"] == {"before": [0, 1, 0], "after": [6, 13, 150]}
    assert round_loop.settings_of(json.loads((out / "campaign.json").read_text())) == _settings(
        cpu_batches=6, cpu_period=13, gpu_squares=150)
    back = open_campaign(out, _inputs(_settings(), tmp_path), git, {})
    assert back["resumed"][-1]["rule"] == {"before": [6, 13, 150], "after": [0, 1, 0]}
    written = (out / "campaign.json").read_text()
    with pytest.raises(SystemExit, match="other inputs or settings"):
        open_campaign(out, _inputs(_settings(cpu_batches=1, cpu_period=2, seed=1), tmp_path), git, {})
    assert (out / "campaign.json").read_text() == written


def test_a_resume_may_change_the_learning_rates_and_the_next_round_steps_at_them(tmp_path):
    """The user (2026-10-11: the control arm of D195 goes on with its rates times 3): a resume may change the two
    learning rates (`LEARNING_RATES`), the record's from then on, each entry holding them before and after and the
    round they act from; the next round's optimizer (`campaign_model`) is the last checkpoint's state with each group at
    its setting's rate; the same rates leave the loaded state as it was."""
    git = {"head": "x", "dirty": False}
    out = tmp_path / "campaign"
    open_campaign(out, _inputs(_settings(), tmp_path), git, {})
    model = torch.nn.Linear(2, 2)
    groups = [{"params": [model.weight], "lr": 1e-4, "name": "prior"}, {"params": [model.bias], "lr": 1e-3,
                                                                         "name": "traffic"}]
    optimizer = torch.optim.AdamW(groups)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    (out / "round_0").mkdir()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, out / "round_0" / "checkpoint.pt")
    raised = open_campaign(out, _inputs(_settings(prior_lr=3e-4, traffic_lr=3e-3), tmp_path), git, {})
    assert (raised["inputs"]["settings"]["prior_lr"], raised["inputs"]["settings"]["traffic_lr"]) == (3e-4, 3e-3)
    assert raised["resumed"][-1]["learning_rates"] == {"before": [1e-4, 1e-3], "after": [3e-4, 3e-3], "from_round": 1}
    assert raised["resumed"][-1]["pieces"] == {"from_round": 1}           # stage C's settings: no pieces (D268)

    def fresh(context, settings):
        net = torch.nn.Linear(2, 2)
        return net, torch.optim.AdamW([{"params": [net.weight], "lr": settings.prior_lr, "name": "prior"},
                                       {"params": [net.bias], "lr": settings.traffic_lr, "name": "traffic"}])

    stage = SimpleNamespace(start_model=fresh)
    for rates in ((3e-4, 3e-3), (1e-4, 1e-3)):
        _, loaded = round_loop.campaign_model(out, SimpleNamespace(device=CPU), _settings(prior_lr=rates[0],
                                                                                           traffic_lr=rates[1]), stage)
        assert [g["lr"] for g in loaded.param_groups] == list(rates)
        held = loaded.state_dict()["state"]
        assert torch.equal(held[0]["exp_avg"], optimizer.state_dict()["state"][0]["exp_avg"])    # Adam's moments kept


def test_a_setting_added_after_a_record_reads_as_its_default_and_a_resume_compares_it(tmp_path):
    """D168 under the user's standing permission (2026-10-07): a campaign recorded before `Settings.clip_norm` (its
    record without the field, left as it was) opens with the default, None, and resumes with it; another value is
    refused by name, as a campaign recorded with a clip refuses a resume without it. Only the settings named added
    carry a default."""
    git = {"head": "x", "dirty": False}
    out = tmp_path / "campaign"
    open_campaign(out, _inputs(_settings(), tmp_path), git, {})
    record = json.loads((out / "campaign.json").read_text())
    del record["inputs"]["settings"]["clip_norm"]                           # a record from before D168
    (out / "campaign.json").write_text(json.dumps(record))
    assert round_loop.settings_of(record) == _settings()
    with pytest.raises(SystemExit, match="other inputs or settings"):
        open_campaign(out, _inputs(_settings(clip_norm=1.0), tmp_path), git, {})
    reopened = open_campaign(out, _inputs(_settings(), tmp_path), git, {})
    assert "clip_norm" not in reopened["inputs"]["settings"] and len(reopened["resumed"]) == 1
    clipped = tmp_path / "clipped"
    open_campaign(clipped, _inputs(_settings(clip_norm=1.0), tmp_path), git, {})
    with pytest.raises(SystemExit, match="other inputs or settings"):
        open_campaign(clipped, _inputs(_settings(), tmp_path), git, {})
    defaults = {f.name for f in dataclasses.fields(Settings) if f.default is not dataclasses.MISSING}
    assert defaults == set(round_loop.SETTINGS_ADDED)
    for wrong in (0.0, -1.0):
        with pytest.raises(ValueError, match="clip_norm"):
            _settings(clip_norm=wrong)
    record = json.loads((out / "campaign.json").read_text())
    for added in ("epochs", "segment_only", "branch_every_s"):              # and from before D169, D170
        del record["inputs"]["settings"][added]
    (out / "campaign.json").write_text(json.dumps(record))
    assert round_loop.settings_of(record) == _settings()
    assert len(open_campaign(out, _inputs(_settings(), tmp_path), git, {})["resumed"]) == 2
    with pytest.raises(SystemExit, match="other inputs or settings"):
        open_campaign(out, _inputs(_settings(epochs=2), tmp_path), git, {})
    with pytest.raises(ValueError, match="epochs"):
        _settings(epochs=0)


def test_stage_c_speaks_by_its_rules_of_the_campaigns_seed_and_round(monkeypatch):
    """D221: stage C's batch speaker hands `sampled_round` its rules (`stage_c_rules`) of the campaign's seed and the
    round, and its draws: draw 0 the first sentence's numbers, draw d P49's numbers of draw d."""
    handed = {}

    def sampled_round(*a, rules, draws, **k):
        handed.update(rules=rules, draws=draws)
        raise RuntimeError("handed")

    monkeypatch.setattr(round_speak, "sampled_round", sampled_round)
    context = SimpleNamespace(start_loop=lambda split, batch: None, loop_inputs=lambda split: None)
    with pytest.raises(RuntimeError, match="handed"):
        round_speak.speak_batch(None, context, [None], [0], _settings(continuations=3), 3, None, 0)
    rules = handed["rules"]
    assert handed["draws"] == 3
    assert rules.draw(5, 0, 0).random() == first_numbers(1337, 3, 5).random()
    assert rules.draw(5, 0, 2).random() == landed_numbers(1337, 3, 5, 2).random()


def test_each_pass_has_numbers_of_its_own_and_the_first_is_the_round_s():
    """D169: the first pass reads the round's numbers as the pass before D169 did; a later pass, a child of them (from
    the seed, the round and the pass), draws another order; the round's own numbers are not moved by the children."""
    rng = np.random.default_rng([2026, 3, 1])
    first, second, third = round_pass.pass_orders(rng, 3)
    assert first is rng
    assert list(first.permutation(20)) == list(np.random.default_rng([2026, 3, 1]).permutation(20))
    assert list(second.permutation(20)) != list(np.random.default_rng([2026, 3, 1]).permutation(20))
    assert list(second.permutation(20)) != list(third.permutation(20))
    again = round_pass.pass_orders(np.random.default_rng([2026, 3, 1]), 3)[1]
    assert list(again.permutation(20)) == list(round_pass.pass_orders(np.random.default_rng([2026, 3, 1]), 3)[1]
                                               .permutation(20))
    assert round_pass.pass_orders(rng, 1) == [rng]
    seed, round_ = 2026, 3                      # no continuation's numbers (their fourth word a branch point)
    later = round_pass.pass_orders(np.random.default_rng([seed, round_, 1]), 2)[1]
    assert later.random() == np.random.default_rng([seed, round_, 1, 1 << 31, 1]).random()


def test_a_campaign_recorded_in_a_worktree_resumes_from_another_checkout(tmp_path, monkeypatch):
    """D157: the recorded paths are compared as this checkout reads them (`this_checkout`, its own test in
    `test_training_export`): a campaign recorded under a worktree's linked data trees, the worktree deleted since,
    resumes from the main checkout; the record keeps its paths and the resume's entry gives the paths it read; a path
    that reads as another is refused."""
    main = tmp_path / "thesis"
    for tree in data_roots.LINKED_TREES:
        (main / tree).mkdir(parents=True)
    monkeypatch.setattr(round_loop, "this_checkout", partial(repo_layout.this_checkout, root=main))
    gone, git = main / ".claude" / "worktrees" / "v4-post", {"head": "x", "dirty": False}
    settings = _settings(rounds=2)
    out = main / "outputs" / "learning" / "POOLED" / "post" / "campaign"
    open_campaign(out, _inputs(settings, gone), git, {})
    record = open_campaign(out, _inputs(replace(settings, rounds=3), main), git, {})
    assert record["inputs"] == _inputs(replace(settings, rounds=3), gone)
    assert record["resumed"][0]["inputs"] == {key: _inputs(settings, main)[key] for key in INPUT_PATHS}
    assert open_campaign(out, _inputs(replace(settings, rounds=3), gone), git, {})["resumed"][1]["inputs"] \
        == record["resumed"][0]["inputs"]                                   # read from the deleted worktree's name too
    with pytest.raises(SystemExit, match="other inputs"):
        open_campaign(out, _inputs(replace(settings, rounds=3), main, windows="outputs/learning/POOLED/post/other"),
                      git, {})


def test_a_resume_reads_its_start_campaign_as_this_checkout_names_it(tmp_path, monkeypatch):
    """A start campaign recorded at its place before the data move (``settings.start.campaign``) is the one a resume
    names at the new place (`start_here`); another start campaign is refused; the record keeps what it recorded."""
    main = tmp_path / "thesis"
    for tree in data_roots.LINKED_TREES:
        (main / tree).mkdir(parents=True)
    monkeypatch.setattr(round_loop, "this_checkout", partial(repo_layout.this_checkout, root=main))
    monkeypatch.setattr(round_loop, "repo_relative", lambda path: path.relative_to(main).as_posix())
    git, out = {"head": "x", "dirty": False}, main / "outputs" / "learning" / "POOLED" / "post" / "campaign"
    start = {"round": 11, "checkpoint_sha256": "0" * 64}
    old = replace(_settings(rounds=2), start={**start, "campaign": "4dTrajectory/outputs/POOLED/multi/source"})
    open_campaign(out, _inputs(old, main), git, {})
    new = replace(old, rounds=3, start={**start, "campaign": "outputs/learning/POOLED/multi/source"})
    record = open_campaign(out, _inputs(new, main), git, {})
    assert record["inputs"]["settings"]["start"]["campaign"] == "4dTrajectory/outputs/POOLED/multi/source"
    other = replace(new, start={**start, "campaign": "outputs/learning/POOLED/multi/other"})
    with pytest.raises(SystemExit, match="other inputs"):
        open_campaign(out, _inputs(other, main), git, {})


def test_a_formal_context_refuses_a_fold_or_a_smoke_prior(monkeypatch, tmp_path):
    """D132: a formal campaign and its validation readout (``formal``) take stage B's formal base only; a fold or a smoke
    prior is refused by name; a smoke run does not check."""
    def opened(held_out, sample):
        base = torch.nn.Linear(2, 2)
        base.config = SimpleNamespace(variant="full")
        return SimpleNamespace(directory=tmp_path / "run", config={"run": {"held_out": held_out}},
                               checkpoint=SimpleNamespace(model=base, identity={}, run={"sample": sample}),
                               interval_s=4.0, geometries={}, selection="landed")

    monkeypatch.setattr(round_settings, "load_spec", lambda instructions: None)
    monkeypatch.setattr(round_settings, "Words", lambda spec: None)
    monkeypatch.setattr(round_settings, "ArtefactSource", lambda *a: None)

    def context(prior, formal):
        monkeypatch.setattr(round_settings, "open_prior", lambda *a, **k: prior)
        return round_settings.open_context(tmp_path, tmp_path, tmp_path, tmp_path, CPU, tmp_path, formal=formal,
                                       procedure_rules="final", speed_mask="crossing", data=False, splits=())

    with pytest.raises(SystemExit, match="is a fold"):
        context(opened("KSJC", None), True)
    with pytest.raises(SystemExit, match="is a smoke prior"):
        context(opened(None, {"per_airport_and_split": 200, "seed": 1337}), True)     # prior_train's record
    assert context(opened(None, None), True).base_identity == {}
    assert context(opened("KSJC", {"per_airport_and_split": 200, "seed": 1337}), False).base_identity == {}


def test_a_stage_gives_the_campaigns_round_its_parts_and_stage_cs_is_the_campaign_as_before(setup, tmp_path, monkeypatch):
    """Post-training §9 item 11 (multi-aircraft control D149): `run_campaign` is the round's skeleton; a stage gives it
    its parts — the campaign's start, the selection set, the draw, the speaking (its batch speaker), the pass, the
    readout (its batch reader), the checkpoint's identity — in that order; stage C's stage (`STAGE_C`, the default) runs the campaign it ran: a campaign run through a
    stage that wraps `STAGE_C`'s parts leaves the same checkpoint, bit for bit."""
    from dataclasses import fields as dataclass_fields

    s = setup
    short_round(monkeypatch, s)
    settings = _settings(rounds=1, continuations=2)
    called = []

    def wrapped(name, part):
        def call(*args, **kwargs):
            called.append(name)
            return part(*args, **kwargs)
        return call

    spy = round_loop.Stage(**{f.name: wrapped(f.name, getattr(round_loop.STAGE_C, f.name))
                              if callable(getattr(round_loop.STAGE_C, f.name)) else getattr(round_loop.STAGE_C, f.name)
                              for f in dataclass_fields(round_loop.Stage)})
    states = []
    for name, stage in (("plain", round_loop.STAGE_C), ("spied", spy)):
        out = tmp_path / name
        open_campaign(out, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {})
        run_campaign(out, settings, _context(s), stage=stage)
        states.append(torch.load(out / "round_0" / "checkpoint.pt", weights_only=False))
    # the speaking and the readout run the stage's own batch speaker and reader (the campaign hands them the stage)
    assert called == ["start", "selection", "draw", "speak", "batches", "kinds", "speak_batch", "record", "train",
                      "readout",
                      "readout_devices", "batches", "read_batch", "record", "identity"]     # D185: the batch's record; D249: the readout's devices
    assert states[0]["model"].keys() == states[1]["model"].keys()
    assert all(torch.equal(states[0]["model"][k], states[1]["model"][k]) for k in states[0]["model"])
    assert states[0]["identity"] == states[1]["identity"]
    assert round_loop.run_campaign.__defaults__[-1] is round_loop.STAGE_C


def test_a_round_opens_as_a_start_through_one_function(setup, tmp_path, monkeypatch):
    """Post-training §9 item 12 (D162, multi-aircraft control D164): `round_start` opens a campaign's round as a start —
    its checkpoint's model in eval mode and its identity — and refuses by name: other bytes than the recorded ones, a
    round not done, a smoke source under a formal campaign, a checkpoint of another base or of another round, the
    source's seed; `start_of` names the start as the setting records it."""
    import shutil

    from io_utils import file_sha256

    s = setup
    short_round(monkeypatch, s)
    settings = _settings(rounds=2, continuations=2)
    out = tmp_path / "campaign"
    open_campaign(out, {"settings": asdict(settings), "smoke": False}, {"head": "x", "dirty": False}, {})
    context = _context(s)
    run_campaign(out, settings, context)
    # D276: round 0 stored in the format that listed each round's windows opens as a start, read as their count
    state = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)
    windows = json.loads((out / "round_0" / "round.json").read_text())["windows"]
    state["identity"] = {**state["identity"], "schema": "ts-post-checkpoint-v1", "rounds": [windows]}
    torch.save(state, out / "round_0" / "checkpoint.pt")
    start = round_loop.start_of(out, 0, formal=True)
    assert start == {"campaign": str(out), "round": 0, "checkpoint_sha256": file_sha256(out / "round_0" / "checkpoint.pt")}
    formal = replace(context, formal=True)
    model, identity = round_loop.round_start(formal, start, seed=2024)
    assert identity == round_loop.held_identity(state["identity"]) and identity["rounds"] == 1 and not model.training
    assert all(torch.equal(value, state["model"][name]) for name, value in model.state_dict().items())
    with pytest.raises(ValueError, match="not the checkpoint the campaign started from"):
        round_loop.round_start(formal, {**start, "checkpoint_sha256": "0" * 64}, seed=2024)
    with pytest.raises(ValueError, match="holds no checkpoint of round 2"):
        round_loop.start_of(out, 2, formal=True)
    with pytest.raises(ValueError, match=r"takes another seed.*\(D162\)"):
        round_loop.round_start(formal, start, seed=settings.seed)
    with pytest.raises(ValueError, match="another base, masks, traffic shape or round"):
        round_loop.round_start(replace(formal, base_identity={"base": "another"}), start, seed=2024)
    later = tmp_path / "later"                                     # round 0's place holding round 1's checkpoint
    shutil.copytree(out, later)
    shutil.copy(later / "round_1" / "checkpoint.pt", later / "round_0" / "checkpoint.pt")
    with pytest.raises(ValueError, match="another base, masks, traffic shape or round"):
        round_loop.round_start(formal, round_loop.start_of(later, 0, formal=True), seed=2024)
    smoke = tmp_path / "smoke"
    open_campaign(smoke, {"settings": asdict(settings), "smoke": True}, {"head": "x", "dirty": True}, {})
    run_campaign(smoke, settings, context)
    with pytest.raises(ValueError, match="is a smoke campaign: a formal campaign does not start from it"):
        round_loop.start_of(smoke, 0, formal=True)
    smoke_start = round_loop.start_of(smoke, 0, formal=False)
    with pytest.raises(ValueError, match="is a smoke campaign"):
        round_loop.round_start(formal, smoke_start, seed=2024)
    round_loop.round_start(context, smoke_start, seed=2024)              # a smoke campaign's context opens it


def test_a_batch_commands_each_flight_once_with_windows_of_several_aircraft():
    """Multi-aircraft control D146: windows that share any commanded flight (an anchor or a later aircraft) go to
    different batches; stage C's windows of one aircraft as before."""
    window = lambda indices: SimpleNamespace(signal_index=indices[0], signal_indices=tuple(indices),  # noqa: E731
                                             span_s=300.0)
    windows = [window((1, 4)), window((2,)), window((4, 6)), window((3, 5)), window((5,))]
    out = batches(windows, 10)
    for batch in out:
        held = [i for p in batch for i in windows[p].signal_indices]
        assert len(held) == len(set(held))
        assert [windows[p].signal_index for p in batch] == sorted(windows[p].signal_index for p in batch)
    assert out == [[0, 1, 3], [2, 4]]


def test_a_pass_gives_its_data_weight_to_each_update(monkeypatch):
    """R2 of stage D's plan: `train_pass`'s ``data_weight`` reaches `post.loss.update_step` of every update."""
    taken, given = {}, {}
    monkeypatch.setattr(round_pass, "update_pairs", lambda *args, **kwargs: [])
    monkeypatch.setattr(round_pass, "pass_means", lambda each: {})
    monkeypatch.setattr(round_pass, "passes", lambda *args, step, clip_norm: taken.update(step=step) or [[]])
    monkeypatch.setattr(round_pass, "update_step", lambda *args, **kwargs: given.update(kwargs))
    round_pass.train_pass(None, SimpleNamespace(base=None, data=None, device=None, pass_draws_on="cpu"), None, None, None,
                          np.random.default_rng(0), data_weight=0.25)
    taken["step"](1, 2, 3, 4, 5)
    assert given == {"data_weight": 0.25, "dual_clip": None, "kl_weight": KL_WEIGHT}
    round_pass.train_pass(None, SimpleNamespace(base=None, data=None, device=None, pass_draws_on="cpu"), None, None, None,  # D219 (2)
                          np.random.default_rng(0), dual_clip=1.5)
    taken["step"](1, 2, 3, 4, 5)
    assert given == {"data_weight": DATA_WEIGHT, "dual_clip": 1.5, "kl_weight": KL_WEIGHT}
    round_pass.train_pass(None, SimpleNamespace(base=None, data=None, device=None, pass_draws_on="cpu"), None, None, None,  # D297
                          np.random.default_rng(0), kl_weight=0.01)
    taken["step"](1, 2, 3, 4, 5)
    assert given == {"data_weight": DATA_WEIGHT, "dual_clip": None, "kl_weight": 0.01}


def test_a_pass_draws_its_updates_where_the_context_says(monkeypatch):
    """`Context.pass_draws_on` (`campaign_train --pass-draws-on`): the pass's updates are built on the CPU, or on the
    context's device."""
    drawn = []
    monkeypatch.setattr(round_pass, "update_pairs",
                        lambda directory, data, settings, rng, device, **kw: drawn.append(device) or [])
    monkeypatch.setattr(round_pass, "pass_means", lambda each: {})
    monkeypatch.setattr(round_pass, "passes", lambda *args, step, clip_norm: [list(args[3][0])])
    for on in PASS_DRAWS_ON:
        context = SimpleNamespace(base=None, data=None, device=torch.device("meta"), pass_draws_on=on)
        round_pass.train_pass(None, context, None, None, None, np.random.default_rng(0))
    assert drawn == [torch.device("cpu"), torch.device("meta")]
    assert PASS_DRAWS_ON[0] == "cpu" and Context.__dataclass_fields__["pass_draws_on"].default == "cpu"


def test_d221_a_grpo_round_of_stage_c_end_to_end(setup, tmp_path, monkeypatch):
    """D221: one round of stage C by GRPO (`short_round`'s window, three draws): its speaking's record (one group, the
    window spoken again, draw 0's outcomes, the outcomes of every draw) and the round's end (its checkpoint)."""
    s = setup
    short_round(monkeypatch, s)
    settings = _settings(rounds=1, continuations=3, method=round_settings.GRPO)
    out = tmp_path / "campaign"
    open_campaign(out, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {})
    run_campaign(out, settings, _context(s))
    assert done_rounds(out) == 1
    speaking = json.loads((out / "round_0" / "round.json").read_text())["speaking"]
    assert speaking["groups"] == 1 and speaking["spoken_again"] == 1 and speaking["differed"] == []
    assert sum(speaking["outcomes"].values()) == 1 and sum(speaking["draw_outcomes"].values()) == 3


def test_d221_a_rounds_record_sums_each_count_of_outcomes_by_name(tmp_path, monkeypatch):
    """D221: the round's record sums each batch's counts of outcomes by name (the outcomes, GRPO's outcomes over its
    draws), the other counts as before."""
    windows = [SimpleNamespace(span_s=0.0)] * 2
    stage = SimpleNamespace(batches=lambda windows, settings: [[0], [1]], record=lambda window: {},
                            kinds=round_loop.STAGE_C.kinds)

    def spoken(stage, model, context, windows, places, settings, round_, directory, k, launch):
        return {"groups": 1, "outcomes": {"landed": 1}, "draw_outcomes": {"landed": 2, "lost_separation": k}}

    monkeypatch.setattr(round_loop, "spoken_batch", spoken)
    record = speak_round(None, SimpleNamespace(device=CPU), windows, _settings(), 0, tmp_path, stage=stage,
                         launch={"utc": "", "commit": "", "dirty": False})
    assert record["groups"] == 2 and record["outcomes"] == {"landed": 2}
    assert record["draw_outcomes"] == {"landed": 4, "lost_separation": 1}


def test_d221_each_group_of_an_update_is_divided_by_its_rewards_standard_deviation(tmp_path, monkeypatch):
    """D221 (`post.branches.SPREAD`): a group's advantages divided by the standard deviation of its rewards (GRPO's
    normalised reward), each group by its own; the equal weight and the minority side's (D195) are archived and refused
    by name."""
    from ts_transformer.post.branches import SPREAD, Group, samples
    from ts_transformer.tests.test_grpo_round import _three_sentences

    first_step, _, sentence = _three_sentences()
    groups = [Group(0, first_step, sentence(0, 1.0), (sentence(1, 0.0), sentence(2, 0.0))),
              Group(1, first_step, sentence(0, 2.0), (sentence(1, 0.0), sentence(2, 1.0)))]
    assert np.isclose(groups[0].spread, np.std([1.0, 0.0, 0.0])) and np.isclose(groups[1].spread, np.std([2.0, 0.0, 1.0]))
    directory = tmp_path / "round"
    directory.mkdir()
    torch.save(groups, directory / "groups_0.pt")
    monkeypatch.setattr(round_pass, "collate", lambda sentences, device: None)
    rng = np.random.default_rng(0)
    order = [int(i) for i in np.random.default_rng(0).permutation(2)]
    updates = list(update_pairs(directory, [0], _settings(update_groups=1), rng, CPU))
    for (pieces, _), g in zip(updates, order):
        (piece,) = pieces
        expected = samples([groups[g]], CPU).advantage / groups[g].spread
        assert torch.allclose(piece.advantage, expected) and not torch.equal(piece.advantage, expected * groups[g].spread)
    tied = Group(2, first_step, replace(sentence(0, 1.0), reversals=0), (replace(sentence(1, 1.0), reversals=3),
                                                                         replace(sentence(2, 1.0), reversals=3)))
    torch.save([tied], directory / "groups_0.pt")                 # D260: weight 1, not over its spread of 0
    ((piece,), _), = update_pairs(directory, [0], _settings(), rng, CPU, reversal_weight=0.5)
    assert tied.spread == 0.0 and torch.allclose(piece.advantage, samples([tied], CPU, reversal_weight=0.5).advantage)
    wasted = replace(tied, first=replace(tied.first, waste_s=0.0),
                     continuations=tuple(replace(x, waste_s=w) for x, w in zip(tied.continuations, (30.0, 60.0))))
    torch.save([wasted], directory / "groups_0.pt")               # D277: both terms reach the pass, weight 1
    ((piece,), _), = update_pairs(directory, [0], _settings(), rng, CPU, reversal_weight=0.5, waste_weight=0.01)
    both = samples([wasted], CPU, reversal_weight=0.5, waste_weight=0.01).advantage
    assert torch.allclose(piece.advantage, both)
    assert not torch.allclose(both, samples([wasted], CPU, reversal_weight=0.5).advantage)
    failed = Group(2, first_step, replace(sentence(0, 0.0), lost_s=40.0),
                   tuple(replace(sentence(k, 0.0), lost_s=t) for k, t in ((1, 60.0), (2, 80.0))))
    torch.save([failed], directory / "groups_0.pt")               # D280: the later loss reaches the pass, weight 1
    ((piece,), _), = update_pairs(directory, [0], _settings(), rng, CPU, late_weight=0.01)
    assert torch.allclose(piece.advantage, samples([failed], CPU, late_weight=0.01).advantage)
    assert _settings().group_weight == SPREAD
    for archived in (EQUAL, "minority-side"):
        with pytest.raises(ValueError, match="group_weight"):
            _settings(group_weight=archived)


def test_a_readout_by_the_rule_is_refused_by_name_without_speaking_workers():
    """D249: a selection readout by the device rule (its stage's `Stage.readout_devices`) is read by speaking workers
    on both devices; one process (no speakers) refuses it by name before it reads a batch."""
    stage = replace(STAGE_C, readout_devices=lambda settings: BY_RULE)
    with pytest.raises(ValueError, match="a readout by the rule"):
        selection_read(None, None, [], None, None, stage=stage, split="select")


def test_the_readout_reads_with_its_own_seed_so_a_campaign_of_another_seed_reads_the_same_windows(setup, monkeypatch):  # noqa: F811
    """The user, 2026-10-07: the selection readout's windows and numbers come from `Settings.select_seed`, so a campaign
    of seed 2024 (D162) reads C10's select windows with C10's numbers, and another readout seed reads other windows (on
    a pool of 500 stand-in windows: `selection_windows` only picks among them)."""
    s = setup
    context = _context(s)
    c10 = _settings(seed=1337, select_seed=1337, select_per_airport=200)
    landed = _settings(method=round_settings.GRPO, continuations=2, per_kind={**dict.fromkeys(KINDS, 0), REAL: 1},
                       seed=2024, select_seed=1337, select_per_airport=200)
    with monkeypatch.context() as patch:
        patch.setattr(round_readout, "readout_pool", lambda context, split: {"KXXX": list(range(500))})
        picked = [round_readout.selection_windows(context, c) for c in (c10, landed, replace(landed, select_seed=99))]
    assert picked[0] == picked[1] and picked[0] != picked[2] and len(picked[0]) == 200
    asked = []
    numbers = round_readout.readout_numbers
    monkeypatch.setattr(round_readout, "readout_numbers", lambda seed, place, draw=0: (asked.append(seed),
                                                                                     numbers(seed, place, draw))[1])
    model, _ = start_model(context, landed)
    windows = round_readout.selection_windows(context, landed)
    round_readout.read_batch(model, context, windows, [0], landed, "select")
    assert asked == [1337]


def test_a_pieces_memory_fit_recovers_its_coefficients_and_states_its_error():
    """`memory_measure.fitted`: points made by a `PieceMemory` give it back, with no error; a point off it is stated as
    the fit's largest relative error."""
    from ts_transformer.campaign.memory_measure import fitted
    from ts_transformer.post.loss import PieceMemory
    exact = PieceMemory(fixed=3e8, per_row=2.5e4, per_square=40.0)
    shapes = [(5, 100), (7, 200), (13, 450), (20, 459), (9, 600), (11, 794)]
    fit = fitted([(b, r, int(exact.bytes(b, r))) for b, r in shapes])
    assert fit["fixed"] == pytest.approx(exact.fixed, rel=1e-6)
    assert fit["per_row"] == pytest.approx(exact.per_row, rel=1e-6)
    assert fit["per_square"] == pytest.approx(exact.per_square, rel=1e-6)
    assert fit["largest_relative_error"] < 1e-8 and fit["points"][0] == [5, 100, int(exact.bytes(5, 100))]
    off = [(b, r, int(exact.bytes(b, r) * (1.2 if k == 2 else 1.0))) for k, (b, r) in enumerate(shapes)]
    assert fitted(off)["largest_relative_error"] > 0.01


def test_a_round_is_done_by_its_own_checkpoint_whatever_the_rounds_before_it_hold(tmp_path):
    """A start needs only its own round (`round_done`): a source copied without its earlier rounds' checkpoints is
    still a source of that round; a round without its checkpoint, or below 0, is not done."""
    (tmp_path / "round_3").mkdir()
    (tmp_path / "round_3" / "checkpoint.pt").write_bytes(b"x")
    assert round_loop.round_done(tmp_path, 3) and round_loop.done_rounds(tmp_path) == 0
    assert not round_loop.round_done(tmp_path, 2) and not round_loop.round_done(tmp_path, -1)


def test_the_pass_draws_its_updates_ahead_in_a_thread_in_their_order():
    """`round_pass.prefetched`: the updates in their order, each piece's records and owners read in the thread; an
    error of the thread raised in the caller; a caller that stops early stops the thread."""
    import threading

    from ts_transformer.campaign.round_pass import prefetched

    read = []

    class Piece:
        def __init__(self, k):
            self.k = k

        @property
        def records(self):
            read.append(("records", self.k, threading.current_thread().name))

        @property
        def owners(self):
            read.append(("owners", self.k, threading.current_thread().name))

    pairs = [([Piece(0), Piece(1)], "rows 0"), ([Piece(2)], None)]
    assert [(len(p), rows) for p, rows in prefetched(iter(pairs))] == [(2, "rows 0"), (1, None)]
    assert [(what, k) for what, k, _ in read] == [("records", 0), ("owners", 0), ("records", 1), ("owners", 1),
                                                  ("records", 2), ("owners", 2)]
    assert {name for *_, name in read} == {"prefetched"}

    def failing():
        yield pairs[0]
        raise ValueError("a groups file of another draw")
    with pytest.raises(ValueError, match="another draw"):
        list(prefetched(failing()))
    drawn = []

    def counted():
        for k in itertools.count():
            drawn.append(k)
            yield [Piece(k)], None
    endless = prefetched(counted())
    for k in range(3):                                             # one update drawn ahead of the one taken, no more
        assert next(endless)[0][0].k == k
        time.sleep(0.3)
        assert drawn == list(range(k + 2))
    endless.close()                                                # stops and joins the thread
    assert not [t for t in threading.enumerate() if t.name == "prefetched"]
