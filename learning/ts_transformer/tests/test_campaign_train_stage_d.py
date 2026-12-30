"""Stage D, MC4: the campaign of stage D (multi-aircraft control §3–§5, §7; `experiments/campaign_train.py`) — its draw and
its select windows on the synthetic stream of MC1's tests, and one round end to end from a round of stage C's campaign on
the synthetic artefact of stage C's campaign tests."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from ts_transformer.campaign.record_fields import MissingFields
import torch

from ts_transformer.campaign import round_draw, round_settings
from ts_transformer.experiments import campaign_train
from ts_transformer.campaign import multi_draw, multi_process, multi_readout, multi_round, multi_settings
from ts_transformer.campaign import round_loop, round_speak, speaker_workers
from ts_transformer.post.loss import PieceMemory
from ts_transformer.campaign.multi_draw import draw_windows
from traffic_windows import kind_names
from traffic_windows.kind_names import kind_of
from ts_transformer.campaign.multi_readout import selection_windows
from traffic_windows.record import window_record
from ts_transformer.campaign.multi_round import stage_d
from ts_transformer.campaign.multi_settings import (
    D_KEPT, MULTI_CAMPAIGN_SCHEMA, MULTI_CHECKPOINT_SCHEMA, MULTI_CLAIM_READER, MultiSettings, multi_settings_of,
    span_counts,
)
from traffic_windows.kind_names import COMPRESSED_C_MIN
from ts_transformer.multi.joint import joint_modules
from traffic_windows.answering import PAIRS
from traffic_windows.multi import COMPRESSED, ALIGNED_WINDOWS, REAL_KIND
from ts_transformer.post.branches import EQUAL, SPREAD
from traffic_windows.kind_names import WINDOW_KINDS
from ts_transformer.tests.support import (INSTRUCTION_STEP_S, V9_FORCED_GO_AROUND, V9_FULL_NO_GO_AROUND_NO_SEPARATION,
                                          V9_NO_SEPARATION)
from vocabulary.masks.contracts import DEFAULT_CONTRACT, contract_given
from ts_transformer.tests.test_multi_windows import built  # noqa: F401
from ts_transformer.tests.test_grpo_round import _ahead
from ts_transformer.tests.test_round_loop import _Spoken, _context, _settings, short_round
from ts_transformer.tests.test_window_loop import setup  # noqa: F401


def _train(argv):
    """`campaign_train` of stage D."""
    return campaign_train.main(["--stage", "D", *argv])


def _d_parser():
    """The parser of a campaign of stage D's settings (`campaign_train`'s, without its launch options)."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    multi_round.add_arguments(parser)
    return parser


#: The launch options of a campaign of stage D: its readout is read by the rule, by speaking workers sized from a
#: profile (D249); a test stands in for the workers (`_workers_stood_in`).
WORKERS = ["--speak-workers", "2", "--profile", "profile"]


def _workers_stood_in(monkeypatch):
    """`campaign_train`'s workers stood in for, without a fork: their sizing and fork are `profiled_speakers`'."""
    monkeypatch.setattr(campaign_train, "profiled_speakers",
                        lambda context, *args: (context, SimpleNamespace(close=lambda: None), None))


def one_process_stage_d():
    """Stage D read in this one process, the tests' reference: a campaign reads its readout by the rule, by its speaking
    workers (D249); one process reads it here, as stage C's."""
    return replace(stage_d(), readout_devices=lambda settings: round_settings.ON_SPEAK_DEVICE)


def _multi_settings(spans_s=(1.0,), **changed):
    """Stage D's settings of the tests: by default one span so short (1 s) that no other flight of the synthetic
    artefacts joins a window, one real window a round (stage C's kinds, `WINDOW_KINDS`), a batch of 2 rows of each span,
    and the one value left of each archived design (`D_KEPT`)."""
    values = dict(rounds=1, per_kind={**dict.fromkeys(WINDOW_KINDS, 0), REAL_KIND: 1}, spans_s=list(spans_s),
                  c_min=COMPRESSED_C_MIN, batch_rows=[2] * len(spans_s),
                  continuations=2, seed=2024, prior_lr=1e-4, traffic_lr=1e-3, weight_decay=0.0, update_groups=1,
                  select_per_airport=1,
                  start={"campaign": "c", "round": 0, "checkpoint_sha256": "0" * 64}, method=round_settings.GRPO,
                  joint_heads=4, mask_contract=DEFAULT_CONTRACT.name, group_weight=SPREAD, **D_KEPT)
    return MultiSettings(**{**values, **changed})


def test_stage_d_takes_the_forced_go_around_with_its_rule_and_gives_its_batches_the_drawn_flights(monkeypatch):
    """The forced go-around (the user 2026-11-21) in stage D: the setting exactly with a contract that has the rule,
    read back from a record and as none from a record without it; a batch's loops are given the round's drawn flights
    (`round_speak.forced_flights`)."""
    from vocabulary.masks.forced import ForcedGoAround

    forced = ForcedGoAround(seed=3, share=0.2)
    with pytest.raises(ValueError, match="forced_go_around"):
        _multi_settings(mask_contract=V9_FORCED_GO_AROUND.name)
    with pytest.raises(ValueError, match="forced_go_around"):
        _multi_settings(forced_go_around=forced)
    settings = _multi_settings(mask_contract=V9_FORCED_GO_AROUND.name, forced_go_around=forced.record())
    assert settings.forced_go_around == forced and _multi_settings().forced_go_around is None
    seen = {}

    def spoken(*args, **kwargs):
        seen.update(kwargs["loop_options"])
        raise _Spoken

    monkeypatch.setattr(multi_round, "sampled_round", spoken)
    monkeypatch.setattr(multi_round, "loop_options", lambda context: {})
    context = SimpleNamespace(start_loop=lambda split, batch: None, loop_inputs=lambda split: None,
                              draws_together=1, copy_rows=None)
    windows = [SimpleNamespace(signal_indices=(i,), commanded_all=(SimpleNamespace(key=f"k{i}"),)) for i in range(30)]
    with pytest.raises(_Spoken):
        multi_round.speak_batch(None, context, windows, list(range(30)), settings, 2, None, 0)
    assert seen["forced_go_around"] == {i for i in range(30) if forced.drawn(2, f"k{i}")}


@pytest.mark.parametrize("attention", ["copied", "merged"])
def test_a_batch_is_spoken_with_its_campaigns_front_attention(monkeypatch, attention):
    """D190 (2): stage D's batch gives its window loops its loop options and the campaign's
    `MultiSettings.front_attention`; its loops with the window input and its groups with whole windows (D212 (5))."""
    seen = {}

    def spoken(*args, **kwargs):
        seen.update(kwargs["loop_options"], whole_windows=kwargs["whole_windows"])
        raise _Spoken

    monkeypatch.setattr(multi_round, "sampled_round", spoken)
    monkeypatch.setattr(multi_round, "loop_options", lambda context: {"answering": "the stage's", "joint": True})
    context = SimpleNamespace(start_loop=lambda split, batch: None, loop_inputs=lambda split: None,
                              draws_together=1, copy_rows=None)
    settings = _multi_settings(front_attention=attention)
    with pytest.raises(_Spoken):
        multi_round.speak_batch(None, context, [], [], settings, 0, None, 0)
    assert seen == {"answering": "the stage's", "attention": attention, "joint": True, "shortfall_margin": 0.0,
                    "forced_go_around": frozenset(), "whole_windows": True}


def _stream_context(built):
    """What the draw and the select windows read of a context, on the synthetic stream (its train split read as the
    select days too)."""
    windows, separation, fin = built
    code = windows[0].scene.geometry.code
    split = {"windows": windows, "commandable": windows, "sentences": {w.signal_index for w in windows}}
    return SimpleNamespace(splits={"train": split, "select": split}, separations={code: separation},
                           finals={code: fin}, words=SimpleNamespace(spec=SimpleNamespace(step_s=INSTRUCTION_STEP_S)))


def test_the_settings_refuse_what_is_not_a_campaign_of_stage_d():
    for wrong in ({"per_kind": {REAL_KIND: 1}}, {"per_kind": {REAL_KIND: 0, COMPRESSED: 0}}, {"spans_s": []},
                  {"spans_s": [0.0, 300.0]}, {"spans_s": [600.0, 300.0]}, {"spans_s": [300.0, 300.0]},
                  {"c_min": 1.0}, {"rounds": 0}, {"batch_rows": [0]}, {"batch_rows": [2, 2]},
                  {"start": {"campaign": "c"}}):
        with pytest.raises(ValueError):
            _multi_settings(**wrong)


def test_stage_d_has_no_data_term_and_its_pass_gets_its_options(monkeypatch):
    """The user, 2026-11-17: stage D has no data term — its weight and sentences keep the one value every campaign
    records (`D_KEPT`: another is refused by name), the runner has no option for them, and stage D's pass gives
    `round_pass.train_pass` no data term (``data_term`` False)."""
    from ts_transformer.post.loss import KL_WEIGHT

    settings = _multi_settings()
    assert (settings.data_weight, settings.data_sentences) == (0.0, 64)
    for wrong in ({"data_weight": 1.0}, {"data_sentences": 1}):
        with pytest.raises(ValueError, match="the settings of designs replaced later"):
            _multi_settings(**wrong)
    argv = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1", "--spans-s",
            "300", "--batch-rows", "1", "--seed", "2024", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
            "--update-groups", "1", "--windows-real", "1", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0"]
    for option in (["--data-weight", "0"], ["--data-sentences", "64"]):
        with pytest.raises(SystemExit):
            _d_parser().parse_args(argv + option)
    seen = {}
    monkeypatch.setattr(multi_round, "train_pass", lambda *args, **kwargs: seen.update(kwargs) or {})
    multi_round.stage_d().train("model", SimpleNamespace(interval_s=INSTRUCTION_STEP_S), "optimizer", "directory",
                                settings, "rng")
    assert seen == {"clip_norm": None, "epochs": 1, "data_term": False, "dual_clip": None, "reversal_weight": 0.0,
                    "waste_weight": 0.0, "shortfall_weight": 0.0, "shortfall_rows": False, "windows_per_piece": 1,
                    "packing": None, "carry_groups": False, "kl_weight": KL_WEIGHT, "whole_windows": False,
                    "start_recorded": True}
    # D274: the carry of a file's rest defaults to none (a record without it reads so) and reaches the pass
    recorded = asdict(settings)
    del recorded["carry_groups"]
    assert MultiSettings(**recorded) == settings and not settings.carry_groups
    multi_round.stage_d().train("model", SimpleNamespace(interval_s=INSTRUCTION_STEP_S), "optimizer", "directory",
                                _multi_settings(carry_groups=True), "rng")
    assert seen["carry_groups"] is True


def test_the_gpu_squares_default_to_the_code_before_them_and_are_refused_out_of_range():
    """The user (2026-10-11): `MultiSettings.gpu_squares` (0, no batch moved) defaults to the code before it (a record
    without it reads so); a negative value is refused by name (stage C's `Settings` too: test_campaign_train)."""
    settings = _multi_settings()
    assert settings.gpu_squares == 0
    recorded = asdict(settings)
    del recorded["gpu_squares"]
    assert MultiSettings(**recorded) == settings
    with pytest.raises(ValueError, match="gpu_squares"):
        _multi_settings(gpu_squares=-1)


def test_the_settings_of_designs_replaced_later_take_only_the_value_kept_and_have_no_option():
    """The user (2026-11-06): the designs replaced later are archived (`multi_settings.D_KEPT`: D146's windows of the
    spans, the window credit, the readout on the speak device, the batch bound by its rows squared; the group weight
    was one of them until 2026-11-28, when the margin shortfall row by row came to stage D with the equal weight). Every record holds their fields, so each takes only the value kept; another value, and a record without
    the field (the archived default), is refused by name; the runner has no option of them; stage D's readout is read
    by the rule (stage C's on its speak device)."""
    settings = _multi_settings()
    assert {key: getattr(settings, key) for key in multi_settings.D_KEPT} == multi_settings.D_KEPT
    archived = {"windows": "d146", "credit": "window", "readout_devices": round_settings.ON_SPEAK_DEVICE,
                "batch_squares": [4, 5]}
    for key, value in archived.items():
        with pytest.raises(ValueError, match=f"'{key}'.*designs replaced later, archived"):
            _multi_settings(**{key: value})
        recorded = asdict(settings)
        del recorded[key]
        if key == "batch_squares":                  # its default, no bound, is the value kept
            assert MultiSettings(**recorded) == settings
            continue
        with pytest.raises(ValueError, match=f"'{key}'.*designs replaced later, archived"):
            MultiSettings(**recorded)
    flags = {flag for stage in ("C", "D") for a in campaign_train._parser(stage)._actions for flag in a.option_strings}
    assert not flags & {"--window-rule", "--credit", "--readout-devices", "--batch-squares", "--method", "--c-min"}
    # the group weight is stage C's setting again (the user 2026-11-25), and stage D's since its margin shortfall row
    # by row (the user 2026-11-28), spread by default in both
    for stage in ("C", "D"):
        assert "--group-weight" in {f for a in campaign_train._parser(stage)._actions for f in a.option_strings}
        assert campaign_train._parser(stage).get_default("group_weight") == SPREAD
    assert stage_d().readout_devices(settings) == round_settings.BY_RULE
    assert round_loop.STAGE_C.readout_devices(_settings()) == round_settings.ON_SPEAK_DEVICE


def test_the_archived_methods_settings_are_accepted_only_at_their_values_and_refused_by_name(monkeypatch):
    """Branch training, its grid and segment credit (D141–D143, D200), the backward search (D182, D192, D217), the
    points' values (D220), the screen draws (D250) and the on-policy steps (D256) are archived: every record holds their
    settings, so a record of the values that ran none of them reads as before; any other value, and the method
    ``branch`` (the field's default: a record from before D221), is refused by name; their options are gone; the batch
    speaker hands `multi.credit.rules` the campaign's seed and the round."""
    settings = _multi_settings()
    recorded = asdict(settings)
    assert {key: recorded[key] for key in multi_settings.ARCHIVED_SETTINGS} == multi_settings.ARCHIVED_SETTINGS
    assert MultiSettings(**recorded) == settings
    for key, value in (("branching", "majority"), ("branch_every_s", 60.0), ("segment_only", True),
                       ("search_points", 10), ("judged_after_s", 64.0), ("fine_point", False), ("common_cut", True),
                       ("point_values", True), ("screen_draws", 4), ("on_policy_batches", 2)):
        with pytest.raises(ValueError, match=rf"\['{key}'\]: the archived methods' settings"):
            _multi_settings(**{key: value})
    del recorded["method"]
    with pytest.raises(ValueError, match="method 'branch' is archived"):
        MultiSettings(**recorded)
    parser = _d_parser()
    dests = {a.dest for a in parser._actions}
    assert not dests & {*multi_settings.ARCHIVED_SETTINGS, "method"}
    asked = []
    monkeypatch.setattr(multi_round.credit, "rules", lambda *args: asked.append(args) or {})
    monkeypatch.setattr(multi_round, "Rules", lambda **fields: fields)

    def spoken(*args, **kwargs):
        raise _Spoken

    monkeypatch.setattr(multi_round, "sampled_round", spoken)
    monkeypatch.setattr(multi_round, "loop_options", lambda context: {})
    with pytest.raises(_Spoken):
        multi_round.speak_batch(None, _speak_context(), [], [], settings, 3, None, 0)
    assert asked == [(settings.seed, 3)]


def _speak_context():
    """What `multi_round.speak_batch` reads of a context before its loops."""
    return SimpleNamespace(start_loop=lambda split, batch: None, loop_inputs=lambda split: None, draws_together=1,
                           copy_rows=None)


def test_d219_the_pass_settings_and_the_readout_seed_default_to_the_code_before_them_and_parse(monkeypatch):
    """D219: `MultiSettings.clip_norm`, `dual_clip` and `select_seed` default to None (a record without them reads so),
    the readout's seed is then the seed; out of range they are refused; the runner's flags set them, the select seed
    by default 2035, every campaign's since D219 (the user, 2026-11-07: so that their select readouts compare); stage
    D's pass gives the clip and the dual clip to `round_pass.train_pass`."""
    settings = _multi_settings()
    assert (settings.clip_norm, settings.dual_clip, settings.select_seed) == (None, None, None)
    assert settings.readout_seed == settings.seed == 2024
    assert replace(settings, select_seed=7).readout_seed == 7
    recorded = asdict(settings)
    for key in ("clip_norm", "dual_clip", "select_seed"):
        del recorded[key]
    assert MultiSettings(**recorded) == settings
    for wrong, name in (({"clip_norm": 0.0}, "clip_norm"), ({"clip_norm": -1.0}, "clip_norm"),
                        ({"dual_clip": 1.0}, "dual_clip"), ({"dual_clip": 0.5}, "dual_clip")):
        with pytest.raises(ValueError, match=name):
            _multi_settings(**wrong)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0", "--spans-s", "1", 
                "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
                "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1"]
    plain = multi_round.settings_from(parser.parse_args(required), settings.start)
    assert (plain.clip_norm, plain.dual_clip, plain.select_seed, plain.readout_seed) == (None, None, 2035, 2035)
    given = multi_round.settings_from(parser.parse_args(required + ["--clip-norm", "20", "--dual-clip", "3",
                                                                    "--select-seed", "7"]), settings.start)
    assert (given.clip_norm, given.dual_clip, given.select_seed, given.readout_seed) == (20.0, 3.0, 7, 7)
    seen = {}
    monkeypatch.setattr(multi_round, "train_pass", lambda *args, **kwargs: seen.update(kwargs) or {})
    multi_round.stage_d().train("model", SimpleNamespace(interval_s=INSTRUCTION_STEP_S), "optimizer", "directory",
                                _multi_settings(clip_norm=20.0, dual_clip=3.0), "rng")
    assert (seen["clip_norm"], seen["dual_clip"]) == (20.0, 3.0)


def test_d249_a_resume_keeps_the_rule(tmp_path):
    """D249: a campaign's readout is read by the rule, so a resume is refused by name where it changes the rule; the
    same rule and a new campaign pass; a campaign of another stage is refused by name."""
    multi_settings.require_rule_kept(tmp_path, _multi_settings())                               # a new campaign
    by_rule = _multi_settings(cpu_batches=12, cpu_period=15, gpu_squares=200)
    held = {"schema": MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(by_rule)}}
    (tmp_path / "campaign.json").write_text(json.dumps(held))
    multi_settings.require_rule_kept(tmp_path, by_rule)
    for changed in ({"cpu_batches": 10}, {"cpu_period": 12}, {"gpu_squares": 0}):
        with pytest.raises(SystemExit, match=f"keeps the rule, not other {next(iter(changed))}"):
            multi_settings.require_rule_kept(tmp_path, replace(by_rule, **changed))
    (tmp_path / "campaign.json").write_text(json.dumps({**held, "schema": "ts-post-train-v1"}))
    with pytest.raises(ValueError, match="a ts-post-train-v1 campaign, not"):
        multi_settings.require_rule_kept(tmp_path, by_rule)


def test_a_start_from_the_base_takes_its_own_traffic_shape_a_start_from_a_round_its_campaigns():
    """D200: `MultiSettings.start` None (the base) goes with a positive traffic shape, a start from a round of stage C
    with none (its campaign's shape, D164; a record without the fields reads so); the runner's `start_from` gives None
    without ``--start-campaign``, and refuses by name a campaign without its round and a shape beside a round."""
    settings = _multi_settings()
    assert (settings.traffic_hidden, settings.traffic_heads) == (None, None)
    recorded = asdict(settings)
    del recorded["traffic_hidden"], recorded["traffic_heads"]
    assert MultiSettings(**recorded) == settings
    base = _multi_settings(start=None, traffic_hidden=16, traffic_heads=4)
    assert base.start is None
    for wrong in ({"start": None}, {"start": None, "traffic_hidden": 16}, {"start": None, "traffic_hidden": 0,
                                                                            "traffic_heads": 4},
                  {"traffic_hidden": 16, "traffic_heads": 4}, {"traffic_hidden": 16}):
        with pytest.raises(ValueError, match="traffic shape"):
            _multi_settings(**wrong)

    def args(**given):
        return SimpleNamespace(**{"start_campaign": None, "start_round": None, "traffic_hidden": None,
                                  "traffic_heads": None, **given})

    assert multi_round.start_from(args(traffic_hidden=16, traffic_heads=4), formal=True) is None
    with pytest.raises(ValueError, match="go together"):
        multi_round.start_from(args(start_round=3, traffic_hidden=16, traffic_heads=4), formal=False)
    with pytest.raises(ValueError, match="go with a start from the base"):
        multi_round.start_from(args(), formal=False)
    for shape in ({"traffic_hidden": 16, "traffic_heads": 4}, {"traffic_heads": 4}):
        with pytest.raises(ValueError, match="go with a start from the base"):
            multi_round.start_from(args(start_campaign="c", start_round=0, **shape), formal=False)


def test_each_kinds_count_is_split_equally_by_span():
    """D146: each kind's windows of a round in equal parts of the spans, the remainder one each to the first spans."""
    settings = _multi_settings(per_kind=dict.fromkeys(WINDOW_KINDS, 1000), spans_s=[300.0, 600.0, 1200.0])
    assert span_counts(settings) == {kind: {"300": 334, "600": 333, "1200": 333} for kind in WINDOW_KINDS}
    four = _multi_settings(per_kind={**dict.fromkeys(WINDOW_KINDS, 0), REAL_KIND: 4}, spans_s=[130.0, 300.0])
    assert span_counts(four) == {kind: {"130": 2 if kind == REAL_KIND else 0, "300": 2 if kind == REAL_KIND else 0}
                                 for kind in WINDOW_KINDS}


def test_a_batch_holds_windows_of_one_span_up_to_its_rows_each_flight_once():
    """D146: a batch holds windows of one span L, at most ``size`` rows (commanded aircraft), each flight commanded
    once; a window of more rows than ``size`` is a batch alone; each batch in the order of its anchors."""
    def window(span_s, *flights):
        return SimpleNamespace(span_s=span_s, signal_indices=flights, signal_index=flights[0])

    windows = [window(300.0, 0, 1), window(600.0, 2, 3, 4), window(300.0, 5), window(300.0, 1, 6),
               window(600.0, 7, 8, 9, 10), window(300.0, 11)]
    found = round_draw.batches(windows, 3)
    assert found == [[0, 2], [1], [3, 5], [4]]
    for batch in found:
        assert len({windows[p].span_s for p in batch}) == 1
        flights = [i for p in batch for i in windows[p].signal_indices]
        assert len(flights) == len(set(flights)) and (len(flights) <= 3 or len(batch) == 1)
    stage_c = [window(0.0, k) for k in range(5)]                          # stage C's windows: one row each
    assert round_draw.batches(stage_c, 2) == [[0, 1], [2, 3], [4]]


def test_each_spans_windows_are_batched_with_that_spans_rows():
    """The user (2026-10-07, after MC5's profile): a batch of each span holds at most that span's rows (a batch's
    memory grows with its ticks too); the batches of each span are `round_draw.batches` of its windows; a window of
    another span is refused by name."""
    def window(span_s, *flights):
        return SimpleNamespace(span_s=span_s, signal_indices=flights, signal_index=flights[0])

    windows = [window(1200.0, 0, 1), window(300.0, 2, 3), window(1200.0, 4), window(300.0, 5, 6), window(1200.0, 7, 8)]
    settings = _multi_settings(spans_s=[300.0, 1200.0], batch_rows=[4, 2])
    found = multi_draw.span_batches(windows, settings)
    assert found == [[1, 3], [0], [2], [4]]                  # 300 s: 4 rows a batch; 1200 s: 2
    assert stage_d().batches(windows, settings) == found
    with pytest.raises(ValueError, match=r"windows of spans \[600.0\] s"):
        multi_draw.span_batches(windows + [window(600.0, 9)], settings)


def test_the_speak_devices_batches_are_merged_up_to_their_own_rows():
    """The user (2026-11-17: batches of 64 rows left the CPU workers idle): with ``gpu_batch_rows`` the batches of
    ``batch_rows`` that the rule gives the CPU stay as they are and the CPU speaks them; the windows of the others, in
    their order, are batched again with each span's GPU rows and the speak device speaks them; each window once."""
    def window(span_s, *flights):
        return SimpleNamespace(span_s=span_s, signal_indices=flights, signal_index=flights[0])

    windows = [window(300.0, k) for k in range(8)] + [window(1200.0, 8 + k) for k in range(4)]
    rule = dict(spans_s=[300.0, 1200.0], batch_rows=[2, 1], cpu_batches=1, cpu_period=2)
    ruled = multi_draw.span_batches(windows, _multi_settings(**rule))
    assert ruled == [[0, 1], [2, 3], [4, 5], [6, 7], [8], [9], [10], [11]]
    assert multi_draw.span_kinds(windows, ruled, _multi_settings(**rule), "cuda") == ["cpu", "cuda"] * 4
    settings = _multi_settings(**rule, gpu_batch_rows=[4, 2])
    found = multi_draw.span_batches(windows, settings)
    assert found == [[0, 1], [4, 5], [2, 3, 6, 7], [8], [10], [9, 11]]
    assert multi_draw.span_kinds(windows, found, settings, "cuda") == ["cpu", "cpu", "cuda", "cpu", "cpu", "cuda"]
    assert stage_d().kinds(windows, found, settings, "cuda") == multi_draw.span_kinds(windows, found, settings, "cuda")
    assert sorted(p for batch in found for p in batch) == list(range(len(windows)))


@pytest.mark.parametrize("bad, match", [
    (dict(gpu_batch_rows=[4, 2]), "with a rule that gives the CPU batches"),
    (dict(gpu_batch_rows=[4], cpu_batches=1, cpu_period=2), "one for each span"),
    (dict(gpu_batch_rows=[4, 0], cpu_batches=1, cpu_period=2), "none below batch_rows")])
def test_gpu_batch_rows_are_refused_unless_one_for_each_span_none_below_batch_rows_beside_cpu_batches(bad, match):
    """``gpu_batch_rows`` (the user, 2026-11-17): one for each span, none below that span's ``batch_rows``, and only
    with a rule that gives the CPU batches (otherwise every batch is the speak device's: larger ``batch_rows``)."""
    with pytest.raises(ValueError, match=match):
        _multi_settings(spans_s=[300.0, 1200.0], batch_rows=[2, 1], **bad)


def test_the_select_windows_are_drawn_once_per_airport_and_span_and_never_left_out(built, tmp_path, monkeypatch):
    """§5 item 2 (D166 item 33, by span): at most ``select_per_airport`` real windows of each span of each airport,
    their anchors in one order drawn with the seed, by span in the order of their anchors, none left out; the same
    every time."""
    context = _aligned_context(built, tmp_path, monkeypatch)
    settings = _multi_settings(spans_s=[130.0, 300.0], select_per_airport=2)
    first, second = selection_windows(context, settings), selection_windows(context, settings)
    assert [window_record(w) for w in first] == [window_record(w) for w in second] and len(first) == 4
    assert [w.span_s for w in first] == [130.0, 130.0, 300.0, 300.0]
    for span in (130.0, 300.0):
        mine = [w for w in first if w.span_s == span]
        assert [w.row0_s for w in mine] == sorted(w.row0_s for w in mine)
    assert {w.commanded.key for w in first[:2]} == {w.commanded.key for w in first[2:]}     # one order of the anchors
    assert all(kind_of(w) == REAL_KIND for w in first)
    assert [w.span_s for w in selection_windows(context, _multi_settings(spans_s=[130.0, 300.0],
                                                                         select_per_airport=10))] == [130.0] * 4 + [300.0] * 4
    # D219 (3): the readout's seed draws them — another seed with the same select seed, the same windows
    own = [window_record(w) for w in selection_windows(context, _multi_settings(spans_s=[130.0, 300.0], seed=7,
                                                                                 select_per_airport=2))]
    assert [window_record(w) for w in selection_windows(context, _multi_settings(
        spans_s=[130.0, 300.0], seed=8, select_seed=7, select_per_airport=2))] == own


def test_the_readout_sums_each_span_and_kind_with_their_all(built):
    """§5 item 4 (the review of the spans, S2-2): windows of two spans read by a stub reader; each span's cells hold its
    own windows and aircraft only, and ``all`` is their sum; an airport's ``reward_mean`` is its ``all`` of both."""
    from dataclasses import replace as replaced

    windows, _, _ = built
    anchors = multi_draw.Anchors(windows)
    read = [anchors.window_of(windows[0], 130.0), anchors.window_of(windows[0], 300.0), anchors.window_of(windows[3], 300.0)]
    reward = {130.0: 1.0, 300.0: 0.5}

    def part(window):
        ends = [SimpleNamespace(reward=reward[window.span_s], outcome="landed", go_arounds=0, speed_mask_rows=0,
                                faulty_steps=0, loss_reads_fault=0, final_go_around_rows=())
                for _ in window.commanded_all]
        timing = {"delays_s": [], "spacing_s": [], "record_spacing_s": [], "order": [0, 0]}
        return ends, dict.fromkeys(PAIRS, 0), 10, timing

    stage = replaced(stage_d(), readout_devices=lambda settings: round_settings.ON_SPEAK_DEVICE,   # a stub reader
                     read_batch=lambda model, context, ws, places, settings, split, draw=0:
                     [part(ws[p]) for p in places])
    settings = _multi_settings(spans_s=[130.0, 300.0], batch_rows=[8, 8])
    (airport,) = multi_readout.selection_readout(None, None, read, settings, None, stage=stage).values()
    assert set(airport) == {"130", "300", "all", "reward_mean"}
    assert (airport["130"]["all"]["windows"], airport["130"]["all"]["aircraft"]) == (1, 2)       # a, b
    assert (airport["300"]["all"]["windows"], airport["300"]["all"]["aircraft"]) == (2, 4)       # a, b, c; far
    assert airport["130"]["all"]["reward_mean"] == 1.0 and airport["300"]["all"]["reward_mean"] == 0.5
    assert (airport["all"]["all"]["windows"], airport["all"]["all"]["aircraft"]) == (3, 6)
    assert airport["all"]["all"]["reward_sum"] == airport["130"]["all"]["reward_sum"] + airport["300"]["all"]["reward_sum"]
    assert airport["reward_mean"] == airport["all"]["all"]["reward_mean"] == 4.0 / 6.0
    assert airport["all"][REAL_KIND] == airport["all"]["all"] and airport["300"][REAL_KIND]["steps_judged"] == 20


def test_the_memory_measure_speaks_each_spans_first_batch_and_the_largest():
    """O15 for stage D (the review of the spans, S2-1): `measured_batches` gives the first batch of each span and the
    batch of the most rows; for stage C's windows (one span, one row each) its first batch alone."""
    def window(span_s, *flights):
        return SimpleNamespace(span_s=span_s, signal_indices=flights, signal_index=flights[0])

    windows = [window(300.0, 0), window(300.0, 1), window(600.0, 2, 3), window(1200.0, 4, 5, 6, 7, 8)]
    found = round_draw.batches(windows, 3)
    assert found == [[0, 1], [2], [3]]
    assert speaker_workers.measured_batches(windows, found, ["speak"] * 3, "speak") == [0, 1, 2]
    bigger = windows + [window(300.0, 9, 10, 11, 12, 13, 14)]                # a window of more rows than the size
    found = round_draw.batches(bigger, 3)
    assert speaker_workers.measured_batches(bigger, found, ["speak"] * 4, "speak") == [0, 1, 2, 3]
    stage_c = [window(0.0, k % 3) for k in range(7)]
    assert speaker_workers.measured_batches(stage_c, round_draw.batches(stage_c, 2), ["speak"] * 4, "speak") == [0]


def test_a_worker_measures_only_the_batches_its_device_speaks():
    """The user (2026-11-17): a CPU worker beside a rule that gives the CPU batches measures only those (the largest
    batch the speak device speaks would size the CPU workers for a batch they never speak), the speak device's workers
    only theirs; a kind without a batch is refused by name."""
    def window(span_s, *flights):
        return SimpleNamespace(span_s=span_s, signal_indices=flights, signal_index=flights[0])

    windows = [window(300.0, 0), window(300.0, 1, 2, 3, 4), window(600.0, 5), window(600.0, 6, 7)]
    found, kinds = [[0], [1], [2], [3]], ["cpu", "speak", "cpu", "speak"]
    assert round_speak.measured_kind("cpu", 12) == "cpu"
    assert round_speak.measured_kind("cuda", 12) == round_speak.measured_kind("cpu", 0) == "speak"
    assert speaker_workers.measured_batches(windows, found, kinds, "cpu") == [0, 2]
    assert speaker_workers.measured_batches(windows, found, kinds, "speak") == [1, 3]
    with pytest.raises(ValueError, match="no batch of the kind 'cpu'"):
        speaker_workers.measured_batches(windows, found, ["speak"] * 4, "cpu")


def _stage_c(s, tmp_path, context, *, smoke=False):
    """A stage C campaign of one round (seed 1337, `short_round`'s window) and the start of round 0 (`start_of`)."""
    source = tmp_path / ("stage_c_smoke" if smoke else "stage_c")
    settings = _settings(rounds=1, continuations=2)
    round_loop.open_campaign(source, {"settings": asdict(settings), "smoke": smoke}, {"head": "x", "dirty": False}, {})
    round_loop.run_campaign(source, settings, context)
    return round_loop.start_of(source, 0, formal=False)


def test_a_round_of_stage_d_from_a_round_of_stage_c_end_to_end(setup, tmp_path, monkeypatch):
    """MC4, D164: one round of stage D (its draw replaced by window A, lost at its first row, as stage C's round test
    does) from round 0 of a stage C campaign: its start is that round through `round_start`, with stage D's joint module at
    zero (the module's other weights the round's), its record names its windows by anchor, commanded flights and shifts,
    its readout reads the real window of the select days by kind and pair, and its checkpoint's identity is stage D's
    (its start the round's identity); a resume of the campaign (its rounds raised) continues it from its checkpoint."""
    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    start = _stage_c(s, tmp_path, context)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)                  # of the campaign's span
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    stage = one_process_stage_d()
    settings = _multi_settings(rounds=2, start=start)
    model, _ = stage.start(context, settings)
    round_c, identity_c = round_loop.round_start(context, start, seed=2024)
    parts = {name: value for name, value in model.state_dict().items()}
    assert {n for n in parts if ".beside." in n} and all(not parts[n].any() for n in parts if ".beside.out." in n)
    assert all(torch.equal(parts[n], v) for n, v in round_c.state_dict().items())        # the round's weights
    shaped, _ = stage.start_model(context, settings)
    assert shaped.state_dict().keys() == model.state_dict().keys()                     # what a resume loads into
    out = tmp_path / "stage_d"
    options = dict(schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)

    def inputs(rounds):
        paths = {key: str(tmp_path / "inputs" / key) for key in round_settings.INPUT_PATHS}
        return {**paths, "settings": asdict(_multi_settings(rounds=rounds, start=start)), "smoke": True}

    round_loop.open_campaign(out, inputs(1), {"head": "x", "dirty": False}, {}, **options)
    round_loop.run_campaign(out, _multi_settings(rounds=1, start=start), context, stage=stage)
    record = json.loads((out / "round_0" / "round.json").read_text())
    assert record["windows"] == [window_record(window)]
    assert record["speaking"]["windows"] == 1 and record["speaking"]["outcomes"] == {"lost_separation": 1}
    readout = record["selection_readout"][s["geometry"].code]
    assert set(readout) == {"1", "all", "reward_mean"}                    # by span (its ``all``), then kind
    assert readout["all"]["all"]["windows"] == 1 and readout["all"]["all"]["aircraft"] == 1
    assert set(readout["all"]["all"]["loss_steps"]) == set(PAIRS)
    assert readout["reward_mean"] == readout["all"]["all"]["reward_mean"] == readout["1"][REAL_KIND]["reward_mean"] \
        == readout["all"][REAL_KIND]["reward_mean"] == readout["1"]["all"]["reward_mean"]
    assert {"delays_s", "spacing_s", "record_spacing_s", "order"} <= set(readout["all"]["all"])  # O18's readouts
    identity = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)["identity"]
    assert identity["schema"] == MULTI_CHECKPOINT_SCHEMA and identity["start"] == identity_c
    assert "token_part" not in identity and identity["joint"] == multi_round.JointConfig(4).to_dict()
    assert identity["rounds"] == 1 and identity["spans_s"] == [1.0]
    assert identity["per_kind"] == {**dict.fromkeys(WINDOW_KINDS, 0), REAL_KIND: 1}
    assert identity["per_span"] == {kind: {"1": int(kind == REAL_KIND)} for kind in WINDOW_KINDS}
    assert json.loads((out / "campaign.json").read_text())["schema"] == MULTI_CAMPAIGN_SCHEMA
    round_loop.open_campaign(out, inputs(2), {"head": "y", "dirty": False}, {},
                             **options)                                   # raised to two rounds: the resume goes on
    round_loop.run_campaign(out, _multi_settings(rounds=2, start=start), context, stage=one_process_stage_d())
    assert round_loop.done_rounds(out) == 2
    resumed = torch.load(out / "round_1" / "checkpoint.pt", weights_only=False)["identity"]
    assert resumed["start"] == identity_c and resumed["rounds"] == 2           # a resumed stage reads the start again
    with pytest.raises(SystemExit, match="a ts-post-train-v1 campaign, not"):
        round_loop.open_campaign(tmp_path / "stage_c", {"settings": {}}, {"head": "x", "dirty": False}, {}, **options)


def test_a_round_of_stage_d_from_the_base_end_to_end(setup, tmp_path, monkeypatch):
    """D200: stage D's start from the base is the base with zero-output traffic modules of the campaign's seed and shape
    (`round_loop.traffic_model`) and the joint module at zero; its checkpoint's identity names the base and that shape as
    its start; `round_model` opens the round and refuses another shape; a resume continues the campaign."""
    from ts_transformer.post.traffic_attention import TrafficConfig

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)                  # of the campaign's span
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    settings = _multi_settings(rounds=1, start=None, traffic_hidden=16, traffic_heads=4)
    stage = one_process_stage_d()
    model, _ = stage.start(context, settings)
    plain = round_loop.traffic_model(context, settings.seed, TrafficConfig(16, 4)).state_dict()
    parts = model.state_dict()
    assert {n for n in parts if ".beside." in n} and all(not parts[n].any() for n in parts if ".beside.out." in n)
    assert set(parts) - set(plain) == {n for n in parts if ".beside." in n}
    assert all(torch.equal(parts[n], v) for n, v in plain.items())          # the base with D29's traffic modules
    out = tmp_path / "stage_d"
    options = dict(schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)
    paths = {key: str(tmp_path / "inputs" / key) for key in round_settings.INPUT_PATHS}
    round_loop.open_campaign(out, {**paths, "settings": asdict(settings), "smoke": True}, {"head": "x", "dirty": False},
                             {}, **options)
    round_loop.run_campaign(out, settings, context, stage=stage)
    identity = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)["identity"]
    assert identity["start"] == {"base": context.base_identity, "traffic": TrafficConfig(16, 4).to_dict()}
    record = json.loads((out / "round_0" / "round.json").read_text())
    rollouts = torch.load(out / "round_0" / "rollouts_0.pt", weights_only=False)        # the user 2026-11-23
    assert {(r["place"], r["member"]) for r in rollouts} == {(0, 0)} and len(rollouts) == settings.continuations
    turns, readout = record["turns_readout"], record["selection_readout"]       # D214: every commanded aircraft's
    assert turns["all"]["aircraft"] == sum(readout[code]["all"]["all"]["aircraft"] for code in readout)
    assert settings.shortfall_margin == 0.0 and record["shortfall_readout"] == {}    # no margin: none counted
    assert not multi_round.round_model(context, settings, out, 0).training
    with pytest.raises(ValueError, match="another start, base"):
        multi_round.round_model(context, replace(settings, traffic_hidden=8), out, 0)
    # the user, 2026-11-04: a stored checkpoint whose identity listed each round's windows (ts-multi-checkpoint-v3) is
    # read as their count — opened, and its campaign resumed below
    state = torch.load(out / "round_0" / "checkpoint.pt", weights_only=False)
    state["identity"] = {**identity, "schema": "ts-multi-checkpoint-v3", "rounds": [record["windows"]]}
    torch.save(state, out / "round_0" / "checkpoint.pt")
    assert not multi_round.round_model(context, settings, out, 0).training
    raised = replace(settings, rounds=2)
    round_loop.open_campaign(out, {**paths, "settings": asdict(raised), "smoke": True}, {"head": "y", "dirty": False},
                             {}, **options)
    round_loop.run_campaign(out, raised, context, stage=one_process_stage_d())
    resumed = torch.load(out / "round_1" / "checkpoint.pt", weights_only=False)["identity"]
    assert resumed["start"] == identity["start"] and resumed["rounds"] == 2
    assert not list((out / "round_0").glob("rollouts_*")) and list((out / "round_1").glob("rollouts_*"))


def test_a_campaign_of_stage_d_starts_from_a_round_of_stage_d(setup, tmp_path, monkeypatch):
    """D218: a campaign of stage D from round 0 of another campaign of stage D (from the base here) starts with that
    round's weights as trained, its checkpoints' start that round's identity, and `round_model` reads the base through
    it; the runner's `start_from` names the round (`multi_start_of`); the stage refuses by name other bytes, the
    source's seed, a source of other joint heads and a smoke source under a formal campaign."""
    from io_utils import file_sha256

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)                  # of the campaign's span
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    options = dict(schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)
    paths = {key: str(tmp_path / "inputs" / key) for key in round_settings.INPUT_PATHS}

    def campaign(out, settings, smoke=False, run=None):
        round_loop.open_campaign(out, {**paths, "settings": asdict(settings), "smoke": smoke},
                                 {"head": "x", "dirty": False}, {}, **options)
        round_loop.run_campaign(out, run or settings, context, stage=one_process_stage_d())

    source = tmp_path / "stage_d"
    first = _multi_settings(rounds=1, start=None, traffic_hidden=16, traffic_heads=4)
    campaign(source, first)
    checkpoint = source / "round_0" / "checkpoint.pt"
    # D276: the source round stored in the format that listed each round's windows (D270's own form) starts a campaign,
    # and the start nested in that campaign's checkpoints is read as its count
    stored = torch.load(checkpoint, weights_only=False)
    windows = json.loads((source / "round_0" / "round.json").read_text())["windows"]
    stored["identity"] = {**stored["identity"], "schema": "ts-multi-checkpoint-v3", "rounds": [windows]}
    torch.save(stored, checkpoint)
    start = {"campaign": source.as_posix(), "round": 0, "checkpoint_sha256": file_sha256(checkpoint)}
    given = SimpleNamespace(start_campaign=source, start_round=0, traffic_hidden=None, traffic_heads=None)
    assert multi_round.start_from(given, formal=True) == multi_round.multi_start_of(source, 0, formal=True) == start
    settings = _multi_settings(rounds=1, start=start, seed=2025)
    stage = one_process_stage_d()
    model, _ = stage.start(context, settings)
    trained = multi_round.round_model(context, first, source, 0).state_dict()
    started = model.state_dict()
    assert started.keys() == trained.keys() and all(torch.equal(started[n], v) for n, v in trained.items())
    later = tmp_path / "later"
    campaign(later, settings)
    identity = torch.load(later / "round_0" / "checkpoint.pt", weights_only=False)["identity"]
    assert identity["start"] == round_loop.held_identity(stored["identity"]) and identity["start"]["rounds"] == 1
    assert multi_round.start_base(identity["start"]) == context.base_identity
    assert not multi_round.round_model(context, settings, later, 0).training
    with pytest.raises(ValueError, match="not the checkpoint the campaign started from"):
        stage.start(context, replace(settings, start={**start, "checkpoint_sha256": "0" * 64}))
    with pytest.raises(ValueError, match=r"takes another seed.*\(D162\)"):
        stage.start(context, replace(settings, seed=first.seed))
    with pytest.raises(ValueError, match=r"its joint_heads 4, not this campaign's 2 \(a start from stage D keeps its shape"):
        stage.start(context, replace(settings, joint_heads=2))
    with pytest.raises(ValueError, match="holds no checkpoint of round 1"):
        multi_round.multi_start_of(source, 1, formal=False)
    smoke = tmp_path / "stage_d_smoke"
    campaign(smoke, first, smoke=True)
    with pytest.raises(ValueError, match="is a smoke campaign: a formal campaign does not start from it"):
        multi_round.multi_start_of(smoke, 0, formal=True)
    with pytest.raises(ValueError, match="is a smoke campaign: a formal campaign does not start from it"):
        stage.start(replace(context, formal=True),
                    replace(settings, start=multi_round.multi_start_of(smoke, 0, formal=False)))
    unfinished = tmp_path / "unfinished"                           # one of its two rounds done: a formal start from
    campaign(unfinished, replace(first, rounds=2), run=first)      # it (the user, 2026-11-17: any round done)
    assert multi_round.multi_start_of(unfinished, 0, formal=True)["round"] == 0


def test_stage_ds_start_is_refused_by_name_through_the_one_function(setup, tmp_path, monkeypatch):
    """D164 (post-training §9 item 12): stage D's start refuses by name other bytes than the recorded ones, a checkpoint
    of another base or of another round, a smoke source under a formal campaign, and the source's seed."""
    import shutil

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    start = _stage_c(s, tmp_path, context)
    stage = one_process_stage_d()
    settings = _multi_settings(start=start)
    with pytest.raises(ValueError, match="not the checkpoint the campaign started from"):
        stage.start(context, _multi_settings(start={**start, "checkpoint_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="another base, masks, traffic shape or round"):
        stage.start(replace(context, base_identity={"base": "another"}), settings)
    with pytest.raises(ValueError, match=r"takes another seed.*\(D162\)"):
        stage.start(context, _multi_settings(start=start, seed=1337))
    smoke = _stage_c(s, tmp_path, context, smoke=True)
    with pytest.raises(ValueError, match="is a smoke campaign: a formal campaign does not start from it"):
        stage.start(replace(context, formal=True), _multi_settings(start=smoke))
    later = tmp_path / "later"                                     # round 0's place holding round 1's checkpoint
    round_loop.open_campaign(later, {"settings": asdict(_settings(rounds=2, continuations=2)), "smoke": False},
                             {"head": "x", "dirty": False}, {})
    round_loop.run_campaign(later, _settings(rounds=2, continuations=2), context)
    shutil.copy(later / "round_1" / "checkpoint.pt", later / "round_0" / "checkpoint.pt")
    with pytest.raises(ValueError, match="another base, masks, traffic shape or round"):
        stage.start(context, _multi_settings(start=round_loop.start_of(later, 0, formal=False)))
    unfinished = tmp_path / "unfinished"                           # one of its two rounds done
    round_loop.open_campaign(unfinished, {"settings": asdict(_settings(rounds=2, continuations=2)), "smoke": False},
                             {"head": "x", "dirty": False}, {})
    round_loop.run_campaign(unfinished, _settings(rounds=1, continuations=2), context)
    early = _multi_settings(start=round_loop.start_of(unfinished, 0, formal=False))
    stage.start(replace(context, formal=True), early)              # any round done (the user, 2026-11-17)


def test_stage_ds_round_with_speaking_workers_is_the_round_of_one_process(setup, tmp_path, monkeypatch):
    """C13 for stage D: its round spoken and read by two workers running its stage (the readout by the rule, on the CPU
    here) gives the speaking record and the readout of one process (the workers fork with stage D's parts)."""
    from ts_transformer.campaign.speaker_workers import Speakers

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    start = _stage_c(s, tmp_path, context)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)                  # of the campaign's span
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    settings = _multi_settings(start=start)
    options = dict(schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)
    records = []
    for name, workers in (("here", 0), ("there", 2)):
        stage = stage_d() if workers else one_process_stage_d()          # the workers read by the rule
        out = tmp_path / name
        round_loop.open_campaign(out, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {}, **options)
        speakers = Speakers(context, settings, workers, torch.device("cpu"), stage=stage) if workers else None
        try:
            round_loop.run_campaign(out, settings, context, speakers, stage=stage)
        finally:
            if speakers is not None:
                speakers.close()
        record = json.loads((out / "round_0" / "round.json").read_text())
        records.append((record["speaking"], record["selection_readout"]))
    assert records[0] == records[1]


def test_d302_a_campaign_flies_the_failed_window_of_its_round_before_again_in_one_process_and_by_workers(
        setup, tmp_path, monkeypatch):
    """D302 through the campaign: round 0 records its window that did not land (window A, lost at its first row) and
    no window flown again; round 1 flies its own draw and that window again, rebuilt from round 0's record, and says so
    in its record; two speaking workers, who draw the round themselves, give the round of one process."""
    from ts_transformer.campaign.speaker_workers import Speakers

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    start = _stage_c(s, tmp_path, context)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)                  # of the campaign's span
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    settings = _multi_settings(start=start, rounds=2, replay_windows=1)
    options = dict(schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)
    records = []
    for name, workers in (("here", 0), ("there", 2)):
        stage = stage_d() if workers else one_process_stage_d()          # the workers read by the rule
        out = tmp_path / name
        round_loop.open_campaign(out, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {}, **options)
        speakers = Speakers(context, settings, workers, torch.device("cpu"), stage=stage) if workers else None
        try:
            round_loop.run_campaign(out, settings, context, speakers, stage=stage)
        finally:
            if speakers is not None:
                speakers.close()
        first, second = (json.loads((out / f"round_{r}" / "round.json").read_text()) for r in (0, 1))
        assert first["draw"]["replayed"] == 0 and first["windows"] == [window_record(window)]
        assert first["speaking"]["unlanded"] == [0] and first["speaking"]["windows"] == 1
        assert second["draw"]["replayed"] == 1 and second["windows"] == [window_record(window)] * 2
        assert second["speaking"]["unlanded"] == [0, 1] and second["speaking"]["windows"] == 2
        records.append((second["speaking"], second["selection_readout"]))
    assert records[0] == records[1]


def test_stage_ds_round_stopped_after_a_batch_resumes_by_its_batches(setup, tmp_path, monkeypatch):
    """C27, D185 for stage D: a round stopped after its first batch (two batches: the same flight's windows) and resumed
    keeps that batch and speaks the other, and gives the round of a campaign run through: its speaking record and its
    checkpoint, bit for bit."""
    from ts_transformer.tests.test_round_loop import _same

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    start = _stage_c(s, tmp_path, context)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window, window], {"drawn": {REAL_KIND: 2}}))
    settings = _multi_settings(start=start, per_kind={**dict.fromkeys(WINDOW_KINDS, 0), REAL_KIND: 2})
    options = dict(schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)
    inputs = {**{key: str(tmp_path / "inputs" / key) for key in round_settings.INPUT_PATHS}, "settings": asdict(settings),
              "smoke": True}
    through, stopped = tmp_path / "through", tmp_path / "stopped"
    round_loop.open_campaign(through, inputs, {"head": "x", "dirty": False}, {}, **options)
    round_loop.run_campaign(through, settings, context, stage=one_process_stage_d())
    real = multi_round.speak_batch
    spoken = []

    def stopping(*args):
        spoken.append(args[-1])
        if args[-1] == 1 and len(spoken) == 2:
            raise RuntimeError("stopped")
        return real(*args)

    monkeypatch.setattr(multi_round, "speak_batch", stopping)
    stage = one_process_stage_d()                               # its batch speaker the stopping one
    round_loop.open_campaign(stopped, inputs, {"head": "x", "dirty": False}, {}, **options)
    with pytest.raises(RuntimeError, match="stopped"):
        round_loop.run_campaign(stopped, settings, context, stage=stage)
    assert (stopped / "round_0" / "record_0.json").exists() and not (stopped / "round_0" / "record_1.json").exists()
    round_loop.open_campaign(stopped, inputs, {"head": "y", "dirty": False}, {}, **options)
    round_loop.run_campaign(stopped, settings, context, stage=stage)
    assert spoken == [0, 1, 1]
    ours, theirs = (json.loads((out / "round_0" / "round.json").read_text()) for out in (stopped, through))
    assert ours["speaking"] == theirs["speaking"] and ours["speaking"]["batches"] == 2
    assert _same(*(torch.load(out / "round_0" / "checkpoint.pt", weights_only=False) for out in (stopped, through)))


def test_the_readouts_losses_by_pair_are_the_loops_on_a_window_of_several_aircraft(setup):
    """§5 item 4 (the review of MC4, S2-4): on the window of three commanded aircraft (each lost against another), the
    readout's judgement again on the states flown (`window_losses_of`) finds, at the step of each loss the loop charged,
    that same pair; its counts hold commanded–commanded losses."""
    from ts_transformer.multi.census import flown_positions
    from traffic_windows.answering import judged_step
    from traffic_windows.runways import airport_separation
    from ts_transformer.tests.test_window_loop import _with_module
    from ts_transformer.tests.test_post_window_multi import JOINS, _multi, _numbers

    s = setup
    multi, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    results = loop.run(_numbers(len(JOINS)))
    code = s["geometry"].code
    context = SimpleNamespace(words=s["words"], separations={code: airport_separation(s["geometry"])},
                              finals=s["finals"])
    losses, steps = multi_readout.window_losses_of(multi, results, loop.speaking.start, context)
    assert steps > 0 and losses["commanded_commanded"] >= 1
    positions = flown_positions(multi, [(r.states, r.words, r.positions, loop.speaking.start, None) for r in results], s["words"])
    for record, r in zip(multi.commanded_all, results):
        assert r.loss is not None
        aircraft, _, found = judged_step(multi, positions, r.loss_step, context.separations[code], s["finals"][code],
                                         s["words"].spec.step_s)
        pairs = {frozenset((aircraft.keys[x.i], aircraft.keys[x.j])) for x in found}
        assert frozenset((record.key, r.other)) in pairs, (record.key, r.loss_step)


def test_a_landed_aircraft_is_judged_once_over_its_threshold_on_the_states_flown(built):
    """Requests item 7 in the readout (the review of MC4, S2-1): `flown_positions` judges a landed aircraft at the
    first step at or after its last row, over its threshold at its last state on its landed runway, and never after;
    at the steps before, at its states; an aircraft not landed ends at its last row."""
    from ts_transformer.multi.census import flown_positions

    windows, _, _ = built
    window = windows[0]
    words = SimpleNamespace(spec=SimpleNamespace(step_s=INSTRUCTION_STEP_S))
    row0 = window.commanded.first_step_s - 16.0                         # OBSERVATION_S: the record's row 0
    for rows, over in ((7, 6), (8, 8)):
        states = np.arange(rows * 6, dtype=float).reshape(rows, 6)
        landed = flown_positions(window, [(states, np.zeros((0, 4), dtype=np.int64), np.zeros((0, 4)), 0, 1)], words)
        assert landed.end_s == row0 + over * INSTRUCTION_STEP_S
        at = landed.at(0, row0 + over * INSTRUCTION_STEP_S)
        assert at[1] == tuple(states[-1, :3]) and at[2] == tuple(states[-2, :3]) and at[4] == 1 and at[6] is True
        assert landed.at(0, row0 + (over + 2) * INSTRUCTION_STEP_S) is None
        before = landed.at(0, row0 + 2 * INSTRUCTION_STEP_S)
        assert before[1] == tuple(states[2, :3]) and before[6] is False
        plain = flown_positions(window, [(states, np.zeros((0, 4), dtype=np.int64), np.zeros((0, 4)), 0, None)], words)
        assert plain.end_s == row0 + (rows - 1) * INSTRUCTION_STEP_S
        assert plain.at(0, row0 + 8 * INSTRUCTION_STEP_S) is None and plain.at(0, row0 + 6 * INSTRUCTION_STEP_S)[6] is False


def test_the_runner_refuses_a_smoke_source_under_a_formal_campaign_before_anything_opens(tmp_path, capsys):
    """D164 (the review of MC4, S2-4): `campaign_train --stage D --start-campaign --start-round` refuses by name, before
    anything is opened, a smoke source under a formal campaign and a round not done (a source with rounds still to run
    is a start: the user, 2026-11-17)."""
    source = tmp_path / "source"
    (source / "round_0").mkdir(parents=True)
    (source / "round_0" / "checkpoint.pt").write_bytes(b"weights")
    settings = asdict(_settings(rounds=2))

    def record(smoke):
        (source / "campaign.json").write_text(json.dumps({"schema": round_settings.CAMPAIGN_SCHEMA,
                                                          "inputs": {"smoke": smoke, "settings": settings}}))

    record(True)
    argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor", str(tmp_path / "e"),
            "--windows", str(tmp_path / "w"), "--out", str(tmp_path / "campaign"), "--rounds", "1", "--spans-s", "300",
            "--batch-rows", "1", "--seed", "2024", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
            "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
            "--select-per-airport", "1",
            "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0", "--start-campaign", str(source),
            *WORKERS]
    with pytest.raises(SystemExit):
        _train(argv + ["--start-round", "0"])
    assert "is a smoke campaign: a formal campaign does not start from it" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _train(argv + ["--start-round", "1", "--smoke"])
    assert "holds no checkpoint of round 1" in capsys.readouterr().err
    assert not (tmp_path / "campaign").exists()


def test_a_landed_aircraft_counts_in_the_readout_only_where_the_loop_judges_it(built):
    """The review of MC4, round 2: `window_losses_of` judges a landed aircraft over its threshold where the loop does
    (`_landed`: in every window since the user's 2026-11-23 rule), where it counts as a recorded one (`classify`'s
    ``over``) but for the threshold rules on it."""
    from traffic_scene.separation import AT_THRESHOLD, NO_RUNWAY, PAIR_DISTANCE, RADAR_OR_VERTICAL, Loss
    from traffic_windows.answering import classify
    from traffic_windows.multi import Anchors

    windows, separation, fin = built
    code = windows[0].scene.geometry.code
    context = SimpleNamespace(words=SimpleNamespace(spec=SimpleNamespace(step_s=INSTRUCTION_STEP_S)),
                              separations={code: separation}, finals={code: fin})

    def ends(window, crossing):
        rows = 8                                                  # its last row odd: the step over it one row later
        states = np.zeros((rows, 6))
        states[:, 0] = np.arange(rows) * 150.0 - 30_000.0
        return [SimpleNamespace(states=states, words=np.zeros((0, 4), dtype=np.int64), positions=np.zeros((0, 4)),
                                crossing=crossing)
                for _ in window.commanded_all]

    landed = {"runway_index": 0}
    alone = windows[3]
    assert multi_readout.window_losses_of(alone, ends(alone, landed), 0, context)[1] > \
        multi_readout.window_losses_of(alone, ends(alone, None), 0, context)[1]   # one commanded: judged too
    several = Anchors(windows).window_of(windows[0], 300.0)
    with_crossing = multi_readout.window_losses_of(several, ends(several, landed), 0, context)
    without = multi_readout.window_losses_of(several, ends(several, None), 0, context)
    assert with_crossing[1] > without[1]                                     # the step over the threshold judged
    def loss(i, j, responsible, kind):
        return Loss(i, j, kind, NO_RUNWAY, 5556.0, 1000.0, 0.0, responsible, True, PAIR_DISTANCE, True)

    assert classify(loss(0, 2, (2,), RADAR_OR_VERTICAL), 2, frozenset({0})) is None    # landed and recorded: nobody's
    # its follower answers, as behind a recorded one
    assert classify(loss(0, 1, (1,), AT_THRESHOLD), 2, frozenset({0})) == "commanded_answers"
    assert classify(loss(0, 1, (1,), AT_THRESHOLD), 2) == "commanded_commanded"


def test_the_runner_records_stage_ds_campaign_and_opens_its_context_formal_or_smoke(tmp_path, monkeypatch):
    """§7 row 4 (the review of MC4, S2-4 b): `campaign_train.main` opens its context formal unless ``--smoke`` (D132,
    D164), checks the start before its campaign record, records `MULTI_CAMPAIGN_SCHEMA` with stage D's claim reader,
    and runs stage D's stage; D200: from the base without a source to check, and a grid interval that is not a whole
    number of rows refused by name before the start and the campaign record."""
    from dataclasses import dataclass

    @dataclass
    class FakeContext:            # what main replaces: its device, its base, where its pass draws, its holder
        device: torch.device
        base: torch.nn.Module
        pass_draws_on: str = "cpu"
        speaking_holder: str | None = None
        interval_s: float = INSTRUCTION_STEP_S
        draws_together: int = 1
        copy_rows: int | None = None

    calls = []
    start = {"campaign": "c", "round": 0, "checkpoint_sha256": "0" * 64}
    fake_stage = SimpleNamespace(start=lambda context, settings: calls.append(("start", settings.start)))
    monkeypatch.setattr(multi_round, "of_stage_d", lambda source: False)       # a source of stage C
    monkeypatch.setattr(multi_round, "start_of", lambda source, round_, formal: (calls.append(("start_of", formal)),
                                                                                    start)[1])
    monkeypatch.setattr(campaign_train, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(campaign_train, "require_conforming_closed_loop", lambda i, e: (None, {"checks": {}}, None))
    monkeypatch.setattr(campaign_train, "checked_edges", lambda reference: None)
    monkeypatch.setattr(campaign_train, "open_context", lambda *a, formal, data, **k: (calls.append(("context", (formal, data))),
                                                                              FakeContext(torch.device("cpu"), torch.nn.Linear(1, 1)))[1])
    monkeypatch.setattr(campaign_train, "stage_d", lambda: fake_stage)
    monkeypatch.setattr(campaign_train, "open_campaign", lambda out, inputs, git, checks, **k: calls.append(("campaign", k)))
    monkeypatch.setattr(campaign_train, "run_campaign", lambda out, settings, context, speakers, stage:
                        calls.append(("run", stage is fake_stage)))
    argv = ["--prior", str(tmp_path / "p"), "--instructions", str(tmp_path / "i"), "--executor", str(tmp_path / "e"),
            "--windows", str(tmp_path / "w"), "--out", str(tmp_path / "campaign"), "--rounds", "1", "--spans-s", "300",
            "600", "--batch-rows", "1", "1", "--seed", "2024", "--prior-lr", "1e-4", "--traffic-lr",
            "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
            "--select-per-airport", "1",
            "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0", "--start-campaign", str(tmp_path / "c"),
            "--start-round", "0", "--device", "cpu", *WORKERS]
    _workers_stood_in(monkeypatch)
    settings_from = multi_round.settings_from
    monkeypatch.setattr(campaign_train, "settings_from", lambda args, start: (calls.append(("spans", args.spans_s)),
                                                                            settings_from(args, start))[1])
    for extra, formal in (([], True), (["--smoke"], False)):
        calls.clear()
        assert _train(argv + extra) == 0
        assert calls == [("start_of", formal),
            ("spans", [300.0, 600.0]), ("context", (formal, False)), ("start", start),
            ("campaign", {"schema": MULTI_CAMPAIGN_SCHEMA, "reader": MULTI_CLAIM_READER,
                          "settings_type": MultiSettings, "restart_round": False}), ("run", True)]
    calls.clear()
    assert _train(argv + ["--smoke", "--restart-round"]) == 0                   # D185
    assert [k["restart_round"] for name, k in calls if name == "campaign"] == [True]
    base = argv[:argv.index("--start-campaign")] + argv[argv.index("--start-round") + 2:] + [
        "--traffic-hidden", "16", "--traffic-heads", "4"]
    calls.clear()
    assert _train(base) == 0                                                    # D200: from the base
    assert [name for name, _ in calls] == ["spans", "context", "start", "campaign", "run"]
    assert ("start", None) in calls
    drawn = []                                                                  # --pass-draws-on, default cpu
    monkeypatch.setattr(campaign_train, "run_campaign", lambda out, settings, context, speakers, stage:
                        drawn.append(context.pass_draws_on))
    assert _train(argv + ["--smoke"]) == 0 and _train(argv + ["--smoke", "--pass-draws-on", "device"]) == 0
    assert drawn == ["cpu", "device"]
    shared, forked = [], []                             # --shared-speaking: the holder at the fork, the mark
    monkeypatch.setattr(campaign_train, "profiled_speakers", lambda context, *args: (
        forked.append(context.speaking_holder), (context, SimpleNamespace(close=lambda: None), None))[1])
    monkeypatch.setattr(campaign_train, "run_campaign", lambda out, settings, context, speakers, stage:
                        shared.append(round_speak.shared_marker(out).exists()))
    (tmp_path / "campaign").mkdir(exist_ok=True)
    assert _train(argv + ["--smoke", "--shared-speaking"]) == 0 and _train(argv + ["--smoke"]) == 0
    assert forked == [round_speak.CAMPAIGN_HOLDER, None] and shared == [True, False]


def test_the_time_the_aircraft_take(built):
    """§5 item 4, O18 (`multi.timing`; the review of MC4's timing): each landing's delay against its record; the spacing
    at the threshold of successive landings on one runway that hold a commanded aircraft, the recorded aircraft landing
    between them counted, in the loop and on the records; the pairs landed in the recorded order; a silent aircraft's
    crossing is no landing; the readout of a window holds them."""
    from ts_transformer.multi import timing
    from traffic_windows.multi import Anchors

    windows, _, _ = built
    window = Anchors(windows).window_of(windows[0], 130.0)                # a and b commanded, c recorded
    records = window.commanded_all
    c = next(f for f in window.scene.flights if f.key == "KXXX:c")
    cycle_s = 1.0

    def at(record, delay_s):
        return {"runway_index": 0, "at_row": (record.landing_s + delay_s - record.first_step_s) / cycle_s}

    # a lands 150 s late (after b, before c): the order of the pair reversed; b 10 s early
    crossings = [at(records[0], 150.0), at(records[1], -10.0)]
    items = timing.landed(records, [r.first_step_s for r in records], crossings, cycle_s)
    assert [x.key for x in items] == ["KXXX:a", "KXXX:b"]
    assert np.allclose(timing.delays(items), [150.0, -10.0]) and timing.order(items) == (0, 1)
    recorded = timing.recorded_landings(window, max(records[0].landing_s + 150.0, records[1].landing_s))
    # c (in the air while the window flies) is its recorded aircraft; far (2 h later, landing far after) is not
    assert recorded == [(c.runway_index, c.landing_s, False)] and c.landing_s - records[1].landing_s == 122.0
    # in the loop: b (−10 s), a (+150 s), c; on the records: a, b, c 120 s and 122 s apart
    assert np.allclose(timing.loop_spacings(items, recorded),
                       [records[0].landing_s + 150.0 - (records[1].landing_s - 10.0), c.landing_s - records[0].landing_s - 150.0])
    assert np.allclose(timing.record_spacings(records, recorded), [120.0, 122.0])
    assert timing.spacings([(0, 10.0, True), (1, 5.0, False), (0, 40.0, False), (1, 15.0, False), (0, 70.0, False)]) \
        == [30.0]                                                             # gaps that hold a commanded aircraft only
    assert timing.quantiles([], (50,)) == {"n": 0} and timing.quantiles([1.0, 3.0], (50,))["p50"] == 2.0
    ends = [SimpleNamespace(crossing=crossings[0], outcome="landed"),
            SimpleNamespace(crossing=crossings[1], outcome="lost_separation")]          # silent b crossed: no landing
    out = multi_readout.window_timing(window, ends, cycle_s)
    assert np.allclose(out["delays_s"], [150.0]) and out["order"] == [0, 0]
    # every spacing within the window's own time (none to "far", 2 h later, or to another day)
    assert out["spacing_s"] and max(out["spacing_s"] + out["record_spacing_s"]) < 400.0
    far = windows[3]                                   # alone, 2 h after c: no neighbour from outside its own time
    assert multi_readout.window_timing(far, [SimpleNamespace(crossing=None, outcome="timeout")], cycle_s)[
        "record_spacing_s"] == []


def test_a_taken_over_aircraft_lands_at_its_crossing_counted_from_its_start(built):
    """The time of a landing in the readout (`multi_readout.window_timing`): an aircraft taken over K Δ rows after its
    first predicted step starts there (`autopilot.start`: the executor's cycle 0 of it), and its crossing's row counts
    from there (`Executor.flown`). Before 2026-11-07 the row was counted from its first predicted step: a taken-over
    aircraft landed K Δ early, its spacing to the recorded aircraft a few seconds (D270's select readout)."""
    from traffic_windows.multi import Anchors, aligned

    windows, _, _ = built
    a, b, c, _ = windows
    window, _ = aligned(c, 300.0, Anchors(windows).signal_of)      # a and b taken over
    records, given_s = window.commanded_all, window.given_rows() * window.scene.interval_s
    assert [r.key for r in records] == ["KXXX:c", "KXXX:a", "KXXX:b"] and (given_s[1:] > 0).all()
    cycle_s, late_s = 1.0, [0.0, 7.0, -5.0]
    ends = [SimpleNamespace(outcome="landed", crossing={
        "runway_index": 0, "at_row": (r.landing_s + late - (r.first_step_s + k)) / cycle_s})
        for r, k, late in zip(records, given_s, late_s)]
    out = multi_readout.window_timing(window, ends, cycle_s)
    assert np.allclose(out["delays_s"], late_s)
    assert out["order"] == [3, 3]                                     # the stream 120 s apart: no landing reordered
    assert np.allclose(sorted(out["spacing_s"]), sorted(np.diff(sorted(
        r.landing_s + late for r, late in zip(records, late_s)))))


def test_a_round_of_stage_d_is_refused_unless_its_identity_is_the_campaigns(setup, tmp_path, monkeypatch):
    """§7 row 3 (the review of MC4's timing, S2-3): `round_model` refuses a round whose identity is not the campaign's
    — another seed, spans, c_min, base — and a round not of that count; the campaign's own round opens."""
    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    start = _stage_c(s, tmp_path, context)
    window = replace(_ahead(s["windows"][0]), span_s=1.0)                  # of the campaign's span
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    settings = _multi_settings(start=start)
    out = tmp_path / "stage_d"
    round_loop.open_campaign(out, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {},
                             schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER, settings_type=MultiSettings)
    round_loop.run_campaign(out, settings, context, stage=one_process_stage_d())
    assert not multi_round.round_model(context, settings, out, 0).training
    for wrong in (replace(settings, seed=7), replace(settings, spans_s=[60.0]), replace(settings, spans_s=[1.0, 60.0], batch_rows=[2, 2])):
        with pytest.raises(ValueError, match="another start, base, masks, settings or round"):
            multi_round.round_model(context, wrong, out, 0)
    with pytest.raises(ValueError, match="another start, base"):
        multi_round.round_model(replace(context, base_identity={"base": "another"}), settings, out, 0)
    # a round opens under its campaign's mask contract only (`contracts.held_by_checkpoint`)
    path = out / "round_0" / "checkpoint.pt"
    stored = path.read_bytes()
    state = torch.load(path, weights_only=False)
    assert state["identity"]["mask_contract"] == settings.mask_contract
    for recorded, opens in ((settings.mask_contract, True), (V9_NO_SEPARATION.name, False)):
        torch.save({**state, "identity": {**state["identity"], "mask_contract": recorded}}, path)
        if opens:
            assert not multi_round.round_model(context, settings, out, 0).training
        else:
            with pytest.raises(ValueError, match="another start, base, masks"):
                multi_round.round_model(context, settings, out, 0)
    path.write_bytes(stored)
    (out / "round_1").mkdir()
    (out / "round_1" / "checkpoint.pt").write_bytes((out / "round_0" / "checkpoint.pt").read_bytes())
    with pytest.raises(ValueError, match="or round than this campaign's"):
        multi_round.round_model(context, settings, out, 1)


def _profile(tmp_path, settings, inputs, *, gpu=True, workers=True, schema=multi_process.MULTI_PROFILE_SCHEMA,
             margin=1.0, speak_device=None, campaign_gpu=None, name="profile"):
    """A profile record of stage D (`multi_profile`'s ``profile.json``) of ``settings`` and ``inputs``: its worker
    measured on the GPU (``gpu``) or the CPU, its pass on the GPU (``campaign_gpu``, by default as the worker)."""
    gib = 1 << 30
    held = {"reader_model": gib // 4, "series": gib // 2, "round_flights": 100}
    measured = {"host": {"peak": 2 * gib, "now": gib}, "gpu": {"peak": gib, "now": gib // 4} if gpu else None,
                "held": held}
    record = {"schema": schema, "inputs": {**inputs, "settings": asdict(settings)}}
    on_gpu = gpu if campaign_gpu is None else campaign_gpu
    if workers:
        record["workers"] = {"measured": measured, "pass": {"peak": 3 * gib, "now": gib // 2} if on_gpu else None,
                             "speak_device": speak_device or ("cuda" if gpu else "cpu"), "margin": margin}
    directory = tmp_path / name
    directory.mkdir(exist_ok=True)
    (directory / "profile.json").write_text(json.dumps(record))
    return directory


def test_more_gpu_workers_than_their_peak_and_a_batch_past_its_share_at_fewer_at_once(tmp_path, monkeypatch):
    """D191 (the user, 2026-10-10: the batches past their share go last, and more workers): the GPU refuses only workers
    that could not hold what they hold between batches (the host and the pass keep D179's margin); a batch past its
    share is spoken again at half the workers, then one, each budget the GPU less this process's hold and what each
    idle worker holds, shared by the batches at once."""
    gib = 1 << 30
    settings = _multi_settings(spans_s=[300.0, 600.0], batch_rows=[64, 48])
    inputs = {key: str(tmp_path / key) for key in multi_process.PROFILED_INPUTS}
    cuda = torch.device("cuda")
    profile = _profile(tmp_path, settings, inputs, margin=1.3)
    # 6 workers: at their peak 6 × (1 + 0.25) = 7.5 > 7 − 0.5; between batches 6 × 0.5 = 3; the pass 3.9 + 3 ≤ 7; the
    # host 6 × (2.6 + 0.5) = 18.6 ≤ 19
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 19 * gib, "gpu": 7 * gib})
    fit = multi_process.profiled_fit(profile, settings, inputs, 6, cuda, cuda)
    shared = 7 * gib - gib // 2
    assert fit["gpu_budget"] == shared // 6
    assert fit["deferred"] == [[3, (shared - 3 * (gib // 2)) // 3], [1, shared - 5 * (gib // 2)]]
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 18 * gib, "gpu": 7 * gib})
    with pytest.raises(SystemExit, match=r"host: 6 workers speaking need 18.6 GiB"):
        multi_process.profiled_fit(profile, settings, inputs, 6, cuda, cuda)
    # a batch at the profile's GPU peak (3 × 1.3 + 0.25 GiB) with no level to be spoken at, where the pass and the
    # workers between batches fit (3.9 + 4 × 0.5 ≤ 6): the last level 6 − 0.5 − 3 × 0.5 = 4 GiB, refused by name
    big = tmp_path / "big"
    big.mkdir()
    record = json.loads((_profile(big, settings, inputs, margin=1.3) / "profile.json").read_text())
    record["workers"]["measured"]["gpu"]["peak"] = 3 * gib
    (big / "profile" / "profile.json").write_text(json.dumps(record))
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 64 * gib, "gpu": 6 * gib})
    with pytest.raises(SystemExit, match=r"a batch at the profile's GPU peak \(4.15 GiB with its margin\) has 4.00 GiB"):
        multi_process.profiled_fit(big / "profile", settings, inputs, 4, cuda, cuda)


def test_cpu_workers_are_sized_from_a_cpu_workers_profile_in_the_hosts_budget(tmp_path, monkeypatch):
    """D191: CPU workers beside the GPU workers read their measure from a profile of a CPU worker (these inputs and
    settings, ``--speak-device cpu``), counted in the host's budget with the GPU workers' host part; the GPU's budget and
    each GPU worker's share as without them; a profile of a GPU worker as the CPU's refused by name. The user
    (2026-11-07): the CPU workers are as many as the host left by the GPU workers (at their peak with the margin) holds
    in equal shares at the CPU profile's host peak with its margin, and no more than the cores leave beside this process
    and the GPU workers; refused by name where none fits. D193 (4): a CPU batch past its share is spoken again at half
    the CPU workers, then one."""
    gib = 1 << 30
    settings = _multi_settings(spans_s=[300.0, 600.0], batch_rows=[64, 48], cpu_batches=2, cpu_period=5)
    inputs = {key: str(tmp_path / key) for key in multi_process.PROFILED_INPUTS}
    cuda = torch.device("cuda")
    monkeypatch.setattr(multi_process, "usable_cores", lambda: 32)
    profile = _profile(tmp_path, settings, inputs)
    cpu_profile = _profile(tmp_path, settings, inputs, gpu=False, campaign_gpu=True, name="cpu_profile", margin=1.2)
    # host: 3 × (2 + 0.5) for the GPU workers; a CPU worker's hold 1 + 0.25 + 0.5 = 1.75, its peak 2 × 1.2 + 0.75 = 3.15
    hold, peak = gib + gib // 4 + gib // 2, int(2 * gib * 1.2) + gib // 4 + gib // 2
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 16 * gib, "gpu": 5 * gib})
    fit = multi_process.profiled_fit(profile, settings, inputs, 3, cuda, cuda, cpu_profile)
    shared = 16 * gib - 3 * (2 * gib + gib // 2)                       # 8.5 GiB: two at 3.15, not three
    assert fit["cpu_workers"] == 2 and fit["gpu_budget"] == (5 * gib - gib // 2) // 3
    assert fit["host_budget"] == shared // 2 >= peak and fit["cpu_deferred"] == [[1, shared - hold]]
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 20 * gib, "gpu": 5 * gib})
    three = multi_process.profiled_fit(profile, settings, inputs, 3, cuda, cuda, cpu_profile)
    assert three["cpu_workers"] == 3 and three["host_budget"] == (shared + 4 * gib) // 3     # 12.5 GiB: three at 3.15
    monkeypatch.setattr(multi_process, "usable_cores", lambda: 6)          # 6 − 1 − 3 = 2 cores left
    assert multi_process.profiled_fit(profile, settings, inputs, 3, cuda, cuda, cpu_profile)["cpu_workers"] == 2
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 10 * gib, "gpu": 5 * gib})
    with pytest.raises(SystemExit, match=r"no CPU worker fits .* holds 0 batch\(es\) at the CPU profile's host peak "
                                         r"\(3.15 GiB with its margin\)"):
        multi_process.profiled_fit(profile, settings, inputs, 3, cuda, cuda, cpu_profile)     # 2.5 GiB left
    with pytest.raises(SystemExit, match="other speaking device than"):
        multi_process.profiled_fit(profile, settings, inputs, 3, cuda, cuda, profile)


def test_the_workers_are_sized_from_the_profile_and_the_memory_free_now(tmp_path, monkeypatch):
    """The user (2026-10-07): a campaign's speaking workers read the profile's measure, never measure before a run;
    refused by name for another schema, a profile without its workers' measure, other inputs or settings that set the
    memory, another device, and where they do not fit; each worker's GPU budget its share of the GPU free now less what
    this process holds beside its pass. The settings that do not set the memory (rounds, seed, start, the select set:
    D181 (55)) may differ."""
    gib = 1 << 30
    settings = _multi_settings(spans_s=[300.0, 600.0], batch_rows=[64, 48])
    inputs = {key: str(tmp_path / key) for key in multi_process.PROFILED_INPUTS}
    cuda = torch.device("cuda")
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 8 * gib, "gpu": 5 * gib})
    profile = _profile(tmp_path, settings, inputs)
    fit = multi_process.profiled_fit(profile, replace(settings, rounds=9, seed=7, select_per_airport=5), inputs, 3, cuda,
                                   cuda)
    assert fit["gpu_budget"] == (5 * gib - gib // 2) // 3 and fit["speak_workers"] == 3
    with pytest.raises(SystemExit, match=r"do not fit \(O15, from the profile\): host"):
        multi_process.profiled_fit(profile, settings, inputs, 4, cuda, cuda)      # 4 × 2.5 = 10 > 8 GiB
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 16 * gib, "gpu": 5 * gib})
    # the workers speak beside what this process holds after a pass (D167's form, subtracted once): at their peak
    # 4 × 1.25 = 5 GiB against 5 − 0.5 = 4.5, no longer refused (D191: a batch past its share goes to the levels);
    # between batches 4 × 0.5 = 2, and the pass (3 + 4 × 0.5 = 5 ≤ 5) fits
    assert multi_process.profiled_fit(profile, settings, inputs, 4, cuda, cuda)["deferred"] == [
        [2, (9 * gib // 2 - 2 * (gib // 2)) // 2], [1, 9 * gib // 2 - 3 * (gib // 2)]]
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 8 * gib, "gpu": 5 * gib})
    for other, named in ((replace(settings, batch_rows=[32, 48]), "batch_rows"), (replace(settings, spans_s=[300.0, 1200.0]),
                                                                            "spans_s"),
                         (replace(settings, continuations=4), "continuations")):
        with pytest.raises(SystemExit, match=f"other {named} than this campaign's"):
            multi_process.profiled_fit(profile, other, inputs, 2, cuda, cuda)
    with pytest.raises(SystemExit, match="other prior than"):
        multi_process.profiled_fit(profile, settings, {**inputs, "prior": str(tmp_path / "another")}, 2, cuda, cuda)
    cpu = torch.device("cpu")
    with pytest.raises(SystemExit, match="other device, speaking device than"):
        multi_process.profiled_fit(profile, settings, inputs, 2, cpu, cpu)
    with pytest.raises(SystemExit, match="other speaking device than"):          # D180: a measure of another device
        multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cpu)
    with pytest.raises(SystemExit, match=f"not {multi_process.MULTI_PROFILE_SCHEMA}"):
        multi_process.profiled_fit(_profile(tmp_path, settings, inputs, schema="ts-multi-profile-v1"), settings, inputs,
                                 2, cuda, cuda)                       # a profile of the whole round (before D179)
    with pytest.raises(SystemExit, match="no measure of the speaking workers"):
        multi_process.profiled_fit(_profile(tmp_path, settings, inputs, workers=False), settings, inputs, 2, cuda, cuda)
    profile = _profile(tmp_path, settings, inputs)                    # its workers measured again (written over above)
    before = json.loads((profile / "profile.json").read_text())       # a profile from before D182 reads as the grid
    del before["inputs"]["settings"]["branching"]
    (profile / "profile.json").write_text(json.dumps(before))
    assert multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda)["speak_workers"] == 2
    # D239's process options (`multi_process.PROFILED_PROCESS`): a profile without one measured its default; another
    # value is refused, by name
    with pytest.raises(SystemExit, match="other draws together than this campaign's"):
        multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda, process={"draws_together": 4})
    with pytest.raises(SystemExit, match="other copy rows than this campaign's"):
        multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda, process={"copy_rows": 256})
    held = json.loads((profile / "profile.json").read_text())
    (profile / "profile.json").write_text(json.dumps({**held, "inputs": {**held["inputs"], "draws_together": 4,
                                                                         "copy_rows": 256}}))
    fit = multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda,
                                   process={"draws_together": 4, "copy_rows": 256})
    assert (fit["speak_workers"], fit["draws_together"], fit["copy_rows"]) == (2, 4, 256)
    with pytest.raises(SystemExit, match="other draws together, copy rows than this campaign's"):
        multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda)
    # the user (2026-11-07): a campaign and a reader take the profile's process options, not the command line's
    assert multi_process.profiled_process(profile) == {"draws_together": 4, "copy_rows": 256}
    plain = _profile(tmp_path, settings, inputs, name="plain")
    assert multi_process.profiled_process(plain) == multi_process.PROFILED_PROCESS      # none recorded: the defaults
    cpu_profile = _profile(tmp_path, settings, inputs, gpu=False, campaign_gpu=True, name="cpu_profile")
    with pytest.raises(SystemExit, match="other draws together, copy rows than this campaign's"):
        multi_process.require_profiles(profile, cpu_profile, settings, inputs, cuda)     # the two profiles differ
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 8 * gib, "gpu": None})
    on_cpu = _profile(tmp_path, settings, inputs, gpu=False)
    assert multi_process.profiled_fit(on_cpu, settings, inputs, 2, cpu, cpu)["gpu_budget"] is None
    packed = replace(settings, piece_gib=1.0)                       # packing by memory: no fit off a GPU
    with pytest.raises(SystemExit, match="piece_gib 1.0: .* a profile off a GPU fits none"):
        multi_process.profiled_fit(_profile(tmp_path, packed, inputs, gpu=False, name="packed_cpu"), packed, inputs, 2,
                                   cpu, cpu)


def test_a_profile_is_read_for_its_measured_settings_and_refuses_an_archived_one(tmp_path, monkeypatch):
    """Readability item 5 (the review, S1): a profile holds the settings of its campaign as they were; a setting no
    profile measures (the readout's devices, the credit, the group weight, the speed mask; not in `PROFILED_SETTINGS`)
    is not read from it, so a profile written before their archive (every one records the readout on the speak device)
    or before a value was deleted (the separation mask's) sizes the workers; a measured setting of an archived design (D146's windows, a bound of the squares) is refused by name, and
    the profiles of a read are checked alone (`require_profiles`)."""
    gib = 1 << 30
    settings = _multi_settings()
    inputs = {key: str(tmp_path / key) for key in multi_process.PROFILED_INPUTS}
    cuda = torch.device("cuda")
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 8 * gib, "gpu": 5 * gib})
    profile = _profile(tmp_path, settings, inputs)
    held = json.loads((profile / "profile.json").read_text())
    before = {"readout_devices": round_settings.ON_SPEAK_DEVICE, "credit": "window", "group_weight": "equal"}
    held["inputs"]["settings"].update(before)
    (profile / "profile.json").write_text(json.dumps(held))
    assert multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda)["speak_workers"] == 2
    del held["inputs"]["settings"]["readout_devices"]                  # absent: the archived default, not read
    (profile / "profile.json").write_text(json.dumps(held))
    assert multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda)["speak_workers"] == 2
    other = {**held, "inputs": {**held["inputs"], "settings": {**held["inputs"]["settings"],
                                                                         "mask_contract": V9_NO_SEPARATION.name}}}
    (profile / "profile.json").write_text(json.dumps(other))           # another mask contract: not measured
    assert multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda)["speak_workers"] == 2
    (profile / "profile.json").write_text(json.dumps(held))
    cpu_profile = _profile(tmp_path, settings, inputs, gpu=False, campaign_gpu=True, name="cpu_profile")
    multi_process.require_profiles(profile, cpu_profile, settings, inputs, cuda)
    multi_process.require_profiles(profile, None, settings, inputs, cuda)       # a rule without CPU batches
    with pytest.raises(SystemExit, match="other speaking device than"):
        multi_process.require_profiles(cpu_profile, profile, settings, inputs, cuda)
    for archived in ({"windows": "d146"}, {"batch_squares": [5000]}):
        (profile / "profile.json").write_text(json.dumps({**held, "inputs": {
            **held["inputs"], "settings": {**held["inputs"]["settings"], **archived}}}))
        with pytest.raises(SystemExit, match="the settings of designs replaced later"):
            multi_process.profiled_fit(profile, settings, inputs, 2, cuda, cuda)


def test_the_fit_takes_each_measured_peak_times_its_margin(tmp_path, monkeypatch):
    """D179: the profile's measured peaks (the worker's host and GPU, the pass's) times its recorded margin before the
    workers are counted; what they hold now as measured. 3 workers on the host: 3 × (2 + 0.5) = 7.5 GiB fit 8; with a
    margin of 1.3, 3 × (2.6 + 0.5) = 9.3 GiB do not."""
    gib = 1 << 30
    settings = _multi_settings(spans_s=[300.0], batch_rows=[64])
    inputs = {key: str(tmp_path / key) for key in multi_process.PROFILED_INPUTS}
    cuda = torch.device("cuda")
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 8 * gib, "gpu": 8 * gib})
    plain = multi_process.profiled_fit(_profile(tmp_path, settings, inputs), settings, inputs, 3, cuda, cuda)
    assert plain["margin"] == 1.0
    (tmp_path / "margined").mkdir()
    margined = _profile(tmp_path / "margined", settings, inputs, margin=1.3)   # a directory of its own
    with pytest.raises(SystemExit, match=r"host: 3 workers speaking need 9\.3 GiB \(one worker's peak 2\.60 GiB"):
        multi_process.profiled_fit(margined, settings, inputs, 3, cuda, cuda)
    assert multi_process.profiled_fit(margined, settings, inputs, 2, cuda, cuda)["margin"] == 1.3
    # the pass's peak carries the margin too: 3 workers on a 5.2 GiB GPU fit at 1.0 (the pass 3 + 3 × 0.5 = 4.5), not at
    # 1.3 (3.9 + 1.5 = 5.4), while the workers themselves (3 × 1.55 = 4.65 ≤ 4.7) still fit
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 16 * gib, "gpu": int(5.2 * gib)})
    assert multi_process.profiled_fit(_profile(tmp_path, settings, inputs), settings, inputs, 3, cuda, cuda)
    with pytest.raises(SystemExit, match=r"from the profile\): gpu: the pass beside 3 workers needs 5\.4 GiB"):
        multi_process.profiled_fit(margined, settings, inputs, 3, cuda, cuda)
    # the worker's GPU peak does not (D191: a batch past its share goes to the levels): on 4.6 GiB, 3 workers beside
    # the pass's 0.5 hold 3 × (0.25 + 0.25) between batches
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 16 * gib, "gpu": int(4.6 * gib)})
    assert multi_process.profiled_fit(_profile(tmp_path, settings, inputs), settings, inputs, 3, cuda, cuda)
    with pytest.raises(SystemExit, match=r"from the profile\): gpu: the pass beside 3 workers"):
        multi_process.profiled_fit(margined, settings, inputs, 3, cuda, cuda)
    record = {"host": {"peak": 10, "now": 4}, "gpu": None, "held": {}}
    assert multi_process.with_margin(record, 1.3) == {"host": {"peak": 13, "now": 4}, "gpu": None, "held": {}}
    assert multi_process.with_margin({"peak": 10, "now": 4, "groups": 2}, 1.3) == {"peak": 13, "now": 4, "groups": 2}
    assert multi_process.with_margin(None, 1.3) is None


def test_workers_on_the_cpu_beside_a_pass_on_the_gpu_count_the_host_only(tmp_path, monkeypatch):
    """D180: a worker measured on the CPU (its GPU none) beside the pass on the GPU — the workers counted against the
    host's memory, none of the GPU but the pass's; no GPU budget for them. The user (2026-11-02): they are CPU workers
    (D193 (4)) — each counted at what it holds between batches (1 + 0.25 + 0.5 GiB), the host in equal shares, a batch
    past its share spoken again at half the workers, a quarter, … one; refused by name where they do not fit between
    batches, or where the last level cannot hold a batch at the profile's peak (2 + 0.75 GiB)."""
    gib = 1 << 30
    settings = _multi_settings(spans_s=[300.0], batch_rows=[64])
    inputs = {key: str(tmp_path / key) for key in multi_process.PROFILED_INPUTS}
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    profile = _profile(tmp_path, settings, inputs, gpu=False, campaign_gpu=True)
    monkeypatch.setattr(multi_process, "available_memory", lambda device: {"host": 32 * gib, "gpu": 4 * gib})
    fit = multi_process.profiled_fit(profile, settings, inputs, 10, cuda, cpu)
    hold, host = gib + gib // 4 + gib // 2, 32 * gib
    assert fit["gpu_budget"] is None and fit["speak_device"] == "cpu" and fit["host_budget"] == host // 10
    assert fit["deferred"] == [[5, (host - 5 * hold) // 5], [2, (host - 8 * hold) // 2], [1, host - 9 * hold]]
    assert fit["cpu_deferred"] == []
    assert multi_process.profiled_fit(profile, settings, inputs, 17, cuda, cpu)["deferred"][-1] == [1, host - 16 * hold]
    with pytest.raises(SystemExit, match=r"a batch at the profile's host peak \(2.75 GiB with its margin\) has 2.25 GiB "
                                         r"at the last level — start fewer \(--speak-workers\)"):
        multi_process.profiled_fit(profile, settings, inputs, 18, cuda, cpu)          # 32 − 17 × 1.75 < 2.75
    with pytest.raises(SystemExit, match=r"host: 19 workers speaking need 33.2 GiB"):  # 19 × 1.75 > 32
        multi_process.profiled_fit(profile, settings, inputs, 19, cuda, cpu)


def test_a_workers_gpu_is_capped_at_its_budget_less_its_context(monkeypatch):
    """`Speakers`' ``gpu_budget``: a worker's allocator capped at its budget less its CUDA context (its use by
    nvidia-smi less what its allocator holds), refused by name where the budget is not above the context."""
    gib = 1 << 30
    capped = []
    monkeypatch.setattr(speaker_workers, "gpu_used", lambda: gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: gib // 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=8 * gib))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                        lambda f, device: capped.append(f) if isinstance(device, int) else pytest.fail(
                            f"torch takes a device index here, not {device!r}"))
    speaker_workers._cap_gpu(torch.device("cuda"), 2 * gib + gib // 2)               # context 0.5 GiB: 2 GiB of 8
    assert capped == [0.25]
    with pytest.raises(SystemExit, match="not above its CUDA context"):
        speaker_workers._cap_gpu(torch.device("cuda"), gib // 2)


def test_the_runner_takes_a_profile_with_its_speaking_workers_only(tmp_path, capsys):
    """Stage D's readout is read by the rule (D249): by speaking workers (`--speak-workers` above 1, or a rule that gives
    the CPU batches) sized from `--profile`, each refused by name without the other; `--cpu-profile` goes with
    `--cpu-batches` above 0 (the CPU workers are sized from it, the user 2026-11-07), and they speak beside workers on
    another device; refused before the start is read."""
    argv = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--out", str(tmp_path / "c"),
            "--rounds", "1", "--spans-s", "300", "--batch-rows", "1", "--seed", "2024", "--prior-lr",
            "1e-4", "--traffic-lr", "1e-3", "--joint-heads", "4", "--update-groups", "1",
            "--windows-real", "1", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0", "--start-campaign", "s",
            "--start-round", "0"]
    profile = ["--profile", str(tmp_path / "profile")]
    for extra, message in (([], "stage D's readout is read by speaking workers (D249)"),
                           (["--speak-workers", "2"], "stage D's readout is read by speaking workers (D249)"),
                           (profile, "stage D's readout is read by speaking workers (D249)"),
                           (["--cpu-batches", "1", *profile], "--cpu-profile goes with a rule that gives the CPU batches"),
                           (["--speak-workers", "2", *profile, "--cpu-profile", "c"],
                            "--cpu-profile goes with a rule that gives the CPU batches"),
                           (["--speak-workers", "2", "--speak-device", "cpu", "--cpu-batches", "1", *profile,
                             "--cpu-profile", "c"], "the speak device is the CPU"),
                           (["--device", "cpu", "--speak-workers", "2", "--speak-device", "cuda", *profile],
                            "--speak-device cuda needs --device cuda")):
        with pytest.raises(SystemExit):
            _train(argv + extra)
        assert message in capsys.readouterr().err


def test_the_runner_sizes_its_workers_from_the_profile_before_any_process_uses_the_gpu(tmp_path, monkeypatch):
    """The user (2026-10-07): with `--speak-workers` above 1, `campaign_train.main` reads the profile (`profiled_fit`) after
    stage D's start is checked and before the workers are forked, the context opened on the CPU; each worker's GPU
    budget handed to `Speakers`; no measure before the run."""
    from dataclasses import dataclass

    @dataclass
    class FakeContext:
        device: torch.device
        base: SimpleNamespace
        pass_draws_on: str = "cpu"
        interval_s: float = INSTRUCTION_STEP_S
        draws_together: int = 1
        copy_rows: int | None = None
        piece_memory: dict | None = None

    base = SimpleNamespace(to=lambda device: base, eval=lambda: base)    # no CUDA touched
    calls = []
    start = {"campaign": "c", "round": 0, "checkpoint_sha256": "0" * 64}
    monkeypatch.setattr(multi_round, "of_stage_d", lambda source: False)       # a source of stage C
    monkeypatch.setattr(multi_round, "start_of", lambda source, round_, formal: start)
    monkeypatch.setattr(campaign_train, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(campaign_train, "require_conforming_closed_loop", lambda i, e: (None, {"checks": {}}, None))
    monkeypatch.setattr(campaign_train, "checked_edges", lambda reference: None)
    monkeypatch.setattr(campaign_train, "open_context", lambda *a, **k: (calls.append(("context", a[1].type)),
                                                                      FakeContext(a[1], base))[1])
    monkeypatch.setattr(campaign_train, "stage_d", lambda: SimpleNamespace(start=lambda c, s: calls.append(("start",))))
    monkeypatch.setattr(multi_process, "profiled_fit", lambda profile, settings, inputs, workers, device, speak_device,
                        cpu_profile, process: (
        calls.append(("fit", profile, workers, inputs["settings"]["batch_rows"], speak_device.type, process)),
        {"gpu_budget": 123, "deferred": [[1, 456]], "host_budget": 789, "cpu_deferred": [], "cpu_workers": 0,
         "piece_memory": None})[1])

    class FakeSpeakers:
        def __init__(self, context, settings, workers, device, *, stage, gpu_budget, cpu_workers, deferred,
                     host_budget, cpu_deferred, selection):
            calls.append(("speakers", context.device.type, workers, device.type, gpu_budget, context.draws_together))
            assert (deferred, host_budget, cpu_deferred, selection) == ([[1, 456]], 789, [], None)   # training: no test selection

        def close(self):
            calls.append(("closed",))

    monkeypatch.setattr(multi_process, "Speakers", FakeSpeakers)
    monkeypatch.setattr(campaign_train, "open_campaign", lambda *a, **k: calls.append(("campaign",)))
    monkeypatch.setattr(campaign_train, "run_campaign", lambda out, settings, context, speakers, stage:
                        calls.append(("run", context.device.type, isinstance(speakers, FakeSpeakers))))
    argv = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--out", str(tmp_path / "c"),
            "--rounds", "1", "--spans-s", "300", "1200", "--batch-rows", "64", "24", "--seed", "2024",
            "--prior-lr", "1e-4", "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
            "--select-per-airport", "1", "--windows-real", "1",
            "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0",
            "--start-campaign", "s", "--start-round", "0", "--device", "cuda", "--speak-workers", "2", "--smoke",
            "--profile", str(tmp_path / "profile")]
    (tmp_path / "profile").mkdir()                  # the process options the profile's: 4 draws together
    (tmp_path / "profile" / "profile.json").write_text(json.dumps({"inputs": {"draws_together": 4}}))
    assert _train(argv) == 0
    process = {"draws_together": 4, "copy_rows": None}
    assert calls == [("context", "cpu"), ("start",), ("fit", tmp_path / "profile", 2, [64, 24], "cuda", process),
                     ("speakers", "cpu", 2, "cuda", 123, 4), ("campaign",), ("run", "cuda", True),
                     ("closed",)]                   # forked, then moved
    calls.clear()                                   # D180: the workers on the CPU, the campaign on the GPU
    assert _train(argv[:argv.index("--out") + 1] + [str(tmp_path / "c2")] + argv[argv.index("--out") + 2:]
                            + ["--speak-device", "cpu"]) == 0
    assert calls[2][-2] == "cpu" and calls[3] == ("speakers", "cpu", 2, "cpu", 123, 4)


def test_a_worker_caps_its_gpu_once_at_its_first_task_and_only_with_a_budget(monkeypatch):
    """`Speakers`' ``gpu_budget`` reaches the worker: its first task moves the context to its device and caps its
    allocator (`_cap_gpu`) once; later tasks do not; without a budget (stage C's campaign) never."""
    from dataclasses import dataclass

    @dataclass
    class FakeContext:
        device: torch.device
        base: SimpleNamespace
        pass_draws_on: str = "cpu"

    base = SimpleNamespace(to=lambda device: base, eval=lambda: base)
    capped = []
    monkeypatch.setattr(speaker_workers, "_cap_gpu", lambda device, budget: capped.append((device.type, budget)))
    for budget, expected in ((7 << 30, [("cuda", 7 << 30)]), (None, [])):
        capped.clear()
        monkeypatch.setattr(speaker_workers, "_SPEAKER", {"context": FakeContext(torch.device("cpu"), base),
                                                     "device": torch.device("cuda"), "settings": None, "stage": None,
                                                     "gpu_budget": budget})
        for _ in range(2):
            context, _, _ = speaker_workers._worker_context()
            assert context.device.type == "cuda"
        assert capped == expected



def test_d221_stage_ds_method_is_grpo_and_is_profiled():
    """D221: `MultiSettings.method` is GRPO (branch training archived: the archived-settings test) and profiled; fewer
    than two draws are refused by name."""
    assert _multi_settings().method == round_settings.GRPO and "method" in multi_process.PROFILED_SETTINGS
    with pytest.raises(ValueError, match="at least 2"):
        _multi_settings(continuations=1)
    with pytest.raises(ValueError, match="none of"):
        _multi_settings(method="other")


def test_d221_a_grpo_batch_of_stage_d_writes_its_informative_groups_and_records_the_draws_outcomes(setup, tmp_path,
                                                                                                    monkeypatch):
    """D221 through stage D's batch speaker: its draws (`grpo_round.sampled_round`, with stage D's rules and loop),
    its informative groups written, and its record: the first pass's ends draw 0's, every window spoken again, the
    outcomes over all draws, none of the search's keys."""
    from ts_transformer.experiments import window_behaviour

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    settings = _multi_settings(start=_stage_c(s, tmp_path, context), continuations=3, method=round_settings.GRPO)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    stage = multi_round.stage_d()
    model = stage.start(context, settings)[0].eval()
    windows, _ = stage.draw(context, settings, 0)
    with window_behaviour.captured_rounds() as found:
        record = stage.speak_batch(model, context, windows, [0], settings, 0, tmp_path, 0)
    (spoken,) = found
    assert type(spoken).__name__ == "SampledRound" and len(spoken.groups) == 1
    (group,) = spoken.groups
    written = torch.load(tmp_path / "groups_0.pt", weights_only=False)
    assert [len(g.sentences) for g in written] == [3] * group.informative
    assert record["groups"] == 1 and record["informative_groups"] == len(written) and record["spoken_again"] == 1
    assert sum(record["draw_outcomes"].values()) == 3 and sum(record["outcomes"].values()) == 1
    assert not {"searches", "group_depths_s", "point_values"} & set(record)


def test_d243_the_passes_default_to_one_reach_the_pass_and_refuse_fewer_than_one(monkeypatch):
    """D243: `MultiSettings.epochs` defaults to one pass (a record without it reads so), is not profiled (a pass's
    memory is an update's), refuses fewer than one by name, and stage D's round passes it to `train_pass`; ``--epochs``
    reaches it."""
    assert _multi_settings().epochs == 1 and "epochs" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["epochs"]
    with pytest.raises(MissingFields, match="written before .*epochs"):
        multi_settings.multi_settings_of(record)
    with pytest.raises(ValueError, match="at least one pass a round"):
        _multi_settings(epochs=0)
    seen = {}
    monkeypatch.setattr(multi_round, "train_pass", lambda *args, **kwargs: seen.update(kwargs))
    stage_d().train(None, SimpleNamespace(interval_s=INSTRUCTION_STEP_S), None, None, _multi_settings(epochs=2), None)
    assert seen["epochs"] == 2
    parser = _d_parser()
    assert parser.get_default("epochs") == 1 and "--epochs" in parser.format_help()


def test_d234_a_grpo_batch_with_the_conflict_credit_passes_it_to_the_draws_and_records_the_partnered_groups(
        setup, tmp_path, monkeypatch):
    """D234 through stage D's batch speaker: the conflict credit reaches `grpo_round.sampled_round` and the record
    adds the groups with a conflict partner."""
    from ts_transformer.campaign import grpo_round

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    asked = []
    sampled = grpo_round.sampled_round
    monkeypatch.setattr(multi_round, "sampled_round",
                        lambda *args, **kwargs: asked.append(kwargs["conflict_credit"]) or sampled(*args, **kwargs))
    records, start = [], _stage_c(s, tmp_path, context)
    settings = _multi_settings(start=start, continuations=2)
    stage = multi_round.stage_d()
    model = stage.start(context, settings)[0].eval()
    windows, _ = stage.draw(context, settings, 0)
    records.append(stage.speak_batch(model, context, windows, [0], settings, 0, tmp_path, 0))
    assert asked == [True]
    assert records[0]["partnered_groups"] == 0                                                # one aircraft: no partner


ALIGNED_COUNTS = {"real": 2, "A": 1, "D": 1, "B": 1, "compressed": 2}


def _aligned_settings(**changed):
    """Stage D's settings of the tests with windows of each of stage C's five kinds."""
    return _multi_settings(**{"per_kind": dict(ALIGNED_COUNTS), **changed})


def test_d232_counts_stage_cs_kinds_with_stage_cs_c_min():
    """D232 (6): a campaign counts stage C's five kinds with stage C's c_min (each refused otherwise by name); its
    windows' rule is in its identity; `window_behaviour` opens it as the campaign reads it; the runner's flags give a
    count of each kind (the compressed windows' 0 by default)."""
    d232 = _aligned_settings()
    assert set(span_counts(d232)) == set(WINDOW_KINDS)
    for wrong, match in (({"per_kind": {REAL_KIND: 1, COMPRESSED: 0}}, "a count of each kind"),
                         ({"per_kind": dict.fromkeys(WINDOW_KINDS, 0)}, "a count of each kind"),
                         ({"c_min": 0.6}, "c_min 0.8")):
        with pytest.raises(ValueError, match=match):
            _multi_settings(**wrong)
    assert multi_round.windows_identity(d232) == {"windows": ALIGNED_WINDOWS}
    record = {"schema": MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(d232)}}
    assert multi_settings.multi_settings_of(record) == d232
    from ts_transformer.experiments import window_behaviour

    assert window_behaviour.opened_campaign(record)[0] == d232
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "2", "--windows-a", "1", "--windows-d", "1", "--windows-b", "1", "--spans-s", "1",
                "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3", "--joint-heads", "4",
                "--update-groups", "1"]
    start = _multi_settings().start
    given = multi_round.settings_from(parser.parse_args(required + ["--windows-compressed", "2"]), start)
    assert (given.windows, given.per_kind, given.c_min) == (ALIGNED_WINDOWS, ALIGNED_COUNTS, d232.c_min)
    assert multi_round.settings_from(parser.parse_args(required), start).per_kind == {**ALIGNED_COUNTS, COMPRESSED: 0}


def _aligned_context(built, tmp_path, monkeypatch, refused=None):
    """The stream's context of the draw (`_stream_context`) with its signals by key (window B judges its moved start)
    and the start's reasons not to take a flight over: ``refused`` by place in the signals (none by default)."""
    from labeller.artefact import load_signals

    context = _stream_context(built)
    context.splits["train"]["signals"] = {s.dataset_id: s for s in load_signals(tmp_path / "art", "train")}
    taken = lambda data: lambda index, given: (refused or {}).get(index)       # noqa: E731 (the draw's and the readout's)
    monkeypatch.setattr(multi_draw, "takeover_rule", taken)
    monkeypatch.setattr(multi_readout, "takeover_rule", taken)
    return context


def test_d232_a_rounds_draw_builds_stage_cs_kinds_and_takes_the_aircraft_in_the_air_over(built, tmp_path,
                                                                                         monkeypatch):
    """D232 (1)–(5), MC19: each anchor gives each kind still short a window of its kind (stage C's code, the round's
    numbers) with its span drawn among that kind's spans still short; its commanded aircraft chosen on its scene, the
    aircraft in the air at t0 taken over; the round's record counts, by kind and span, the windows drawn and their
    commanded and taken-over aircraft, given rows and the aircraft left recorded at t0 by reason; the same seed and
    round draw the same windows; each window's record holds its kind's fields and its given rows."""
    context = _aligned_context(built, tmp_path, monkeypatch)
    settings = _aligned_settings(spans_s=[300.0])
    windows, drawn = draw_windows(context, settings, np.random.default_rng([1337, 0]))
    again, _ = draw_windows(context, settings, np.random.default_rng([1337, 0]))
    assert [window_record(w) for w in windows] == [window_record(w) for w in again]
    assert [kind_of(w) for w in windows] == [k for k in ALIGNED_COUNTS for _ in range(drawn["drawn"][k]["300"])]
    assert all(drawn["drawn"][k]["300"] <= n for k, n in ALIGNED_COUNTS.items())
    taken = [w for w in windows if w.given_rows().any()]
    assert taken and all(window_record(w)["given_rows"] == w.given_rows().tolist() for w in taken)
    counted = drawn["counted"]
    for kind, by_span in drawn["drawn"].items():
        mine = [w for w in windows if kind_of(w) == kind]
        if mine:
            assert counted[kind]["300"]["commanded"] == sum(len(w.commanded_all) for w in mine)
            assert counted[kind]["300"]["taken_over"] == sum(int((w.given_rows() > 0).sum()) for w in mine)
            assert counted[kind]["300"]["given_rows"] == sum(int(w.given_rows().sum()) for w in mine)
    for w in windows:
        record = window_record(w)
        assert ("moved" in record) == (w.kind != "real") and ("compression" in record) == (w.kind == "compressed")
    a_index = {w.commanded.key: w.signal_index for w in context.splits["train"]["windows"]}["KXXX:a"]
    refused = _aligned_context(built, tmp_path, monkeypatch, {a_index: "go_around_in_force"})
    windows, drawn = draw_windows(refused, settings, np.random.default_rng([1337, 0]))
    assert not any("KXXX:a" in [r.key for r in w.commanded_all[1:]] and w.given_rows()[
        [r.key for r in w.commanded_all].index("KXXX:a")] for w in windows)
    assert sum(by_span["300"].get("recorded_at_t0_go_around_in_force", 0)
               for by_span in drawn["counted"].values()) > 0


def test_d232_the_select_windows_take_the_aircraft_in_the_air_over(built, tmp_path, monkeypatch):
    """D232: the readout's windows are real windows of D232, the aircraft in the air at t0 taken over."""
    context = _aligned_context(built, tmp_path, monkeypatch)
    aligned = selection_windows(context, _aligned_settings(spans_s=[300.0], select_per_airport=4))
    assert aligned and all(kind_of(w) == REAL_KIND for w in aligned) and any(w.given_rows().any() for w in aligned)


def test_d259_the_windows_compressed_further_default_to_none_parse_and_are_profiled():
    """D259: `MultiSettings.compressed_further` defaults to 0, none (a record without it reads so; the counts by kind
    and span and the identity as before it); it is profiled (it sets a round's windows); it is not negative (refused by
    name); with it the counts add `FURTHER` in equal parts of the spans and the identity
    its range of c; the flag reaches it."""
    further_kind = kind_names.FURTHER
    d232 = _aligned_settings()
    assert d232.compressed_further == 0 and "compressed_further" in multi_process.PROFILED_SETTINGS
    record = {"schema": MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(d232)}}
    del record["inputs"]["settings"]["compressed_further"]
    with pytest.raises(MissingFields, match="written before .*compressed_further"):
        multi_settings.multi_settings_of(record)
    assert multi_settings.kind_counts(d232) == ALIGNED_COUNTS and set(span_counts(d232)) == set(ALIGNED_COUNTS)
    assert multi_round.windows_identity(d232) == {"windows": ALIGNED_WINDOWS}
    further = _aligned_settings(spans_s=[300.0, 600.0], batch_rows=[2, 2], compressed_further=3)
    assert list(multi_settings.kind_counts(further).items()) == [*ALIGNED_COUNTS.items(), (further_kind, 3)]
    assert span_counts(further)[further_kind] == {"300": 2, "600": 1}
    assert multi_round.windows_identity(further) == {"windows": ALIGNED_WINDOWS, "compressed_further_c": [0.6, 0.8]}
    with pytest.raises(ValueError, match=r"compressed_further -1 \(D259\)"):
        _aligned_settings(compressed_further=-1)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "2", "--windows-compressed", "2", "--spans-s", "1", "--batch-rows", "2", "--seed",
                "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1",
                "--windows-a", "1", "--windows-d", "1", "--windows-b", "1"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).compressed_further == 0
    given = parser.parse_args(required + ["--compressed-further", "4"])
    assert multi_round.settings_from(given, start).compressed_further == 4


def test_d259_a_rounds_draw_adds_the_windows_compressed_further_after_stage_cs_kinds(built, tmp_path, monkeypatch):
    """D259: with `compressed_further`, a round's draw gives that many windows more after stage C's kinds, each stage
    C's compressed window with c in [`FURTHER_C_MIN`, `COMPRESSED_C_MIN`), read as `FURTHER` (its record's kind, with
    its c) and counted under it; stage C's compressed windows keep their range and kind."""
    from traffic_windows.kind_names import COMPRESSED_C_MIN

    further_kind = kind_names.FURTHER
    context = _aligned_context(built, tmp_path, monkeypatch)
    windows, drawn = draw_windows(context, _aligned_settings(spans_s=[300.0], compressed_further=2),
                                  np.random.default_rng([1337, 0]))
    counts = {**ALIGNED_COUNTS, further_kind: 2}
    assert [kind_of(w) for w in windows] == [k for k in counts for _ in range(drawn["drawn"][k]["300"])]
    further = [w for w in windows if kind_of(w) == further_kind]
    assert further and all(w.kind == COMPRESSED and kind_names.FURTHER_C_MIN <= w.compression < COMPRESSED_C_MIN
                           for w in further)
    assert all(window_record(w)["kind"] == further_kind and window_record(w)["compression"] == w.compression
               for w in further)
    assert all(COMPRESSED_C_MIN <= w.compression < 1.0 for w in windows if kind_of(w) == COMPRESSED)
    assert drawn["counted"][further_kind]["300"]["commanded"] == sum(len(w.commanded_all) for w in further)


def test_d236_the_points_values_default_to_none_go_with_grpo_only_and_are_profiled():
    """D236: `MultiSettings.value_depths_s` defaults to none (a record without it or the copies reads so) with the copies
    at `VALUE_CONTINUATIONS`; both are profiled (the copies set a round's memory); the depths go with GRPO only, above 0
    and increasing, and the copies only with depths, each refused by name; the flags reach them."""
    assert _multi_settings().value_depths_s == [] and _multi_settings().value_continuations == 4
    assert {"value_depths_s", "value_continuations"} <= set(multi_process.PROFILED_SETTINGS)
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["value_depths_s"], record["inputs"]["settings"]["value_continuations"]
    with pytest.raises(MissingFields, match="written before .*value_depths_s"):
        multi_settings.multi_settings_of(record)
    assert _multi_settings(method=round_settings.GRPO, continuations=2,
                           value_depths_s=[32.0, 64.0]).value_depths_s == [32.0, 64.0]
    for depths in ([64.0, 32.0], [0.0, 32.0], [32.0, 32.0]):
        with pytest.raises(ValueError, match="increasing"):
            _multi_settings(method=round_settings.GRPO, continuations=2, value_depths_s=depths)
    with pytest.raises(ValueError, match="goes with value_depths_s"):
        _multi_settings(method=round_settings.GRPO, continuations=2, value_continuations=8)
    parser = _d_parser()
    assert parser.get_default("value_depths_s") == [] and parser.get_default("value_continuations") == 4


def test_d236_a_grpo_batch_with_the_points_values_passes_them_to_the_draws_and_records_their_counts(
        setup, tmp_path, monkeypatch):
    """D236 through stage D's batch speaker: the depths, the copies and each copy's numbers (`credit.value_numbers` of
    the campaign's seed and the round) reach `grpo_round.sampled_round`, and the record adds its counts; without
    depths no `Values` and no count."""
    from ts_transformer.campaign import grpo_round
    from ts_transformer.multi import credit

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    asked = []
    sampled = grpo_round.sampled_round
    monkeypatch.setattr(multi_round, "sampled_round",
                        lambda *args, **kwargs: asked.append(kwargs["values"]) or sampled(*args, **kwargs))
    records, start = [], _stage_c(s, tmp_path, context)
    for depths in ([], [8.0, 16.0]):
        settings = _multi_settings(start=start, continuations=2, method=round_settings.GRPO, value_depths_s=depths,
                                   value_continuations=3 if depths else 4)
        stage = multi_round.stage_d()
        model = stage.start(context, settings)[0].eval()
        windows, _ = stage.draw(context, settings, 0)
        records.append(stage.speak_batch(model, context, windows, [0], settings, 1, tmp_path, 0))
    assert asked[0] is None and (asked[1].depths_s, asked[1].continuations) == ((8.0, 16.0), 3)
    assert np.array_equal(asked[1].numbers(0, 0, 1, 7, 2).random(5),
                          credit.value_numbers(settings.seed, 1, 0, 0, 1, 7, 2).random(5))
    counts = ("value_windows", "value_points", "value_copies", "value_differed", "valued_sentences")
    assert not set(counts) & set(records[0]) and set(counts) <= set(records[1])


def test_d268_the_windows_of_a_piece_default_to_one_are_profiled_parse_and_reach_the_pass_and_its_measure(monkeypatch,
                                                                                                         tmp_path):
    """D268: `MultiSettings.windows_per_piece` defaults to 1, a piece a window (a record without it reads so); it is
    profiled (an update's peak is its largest piece's); below 1 refused by name; the flag reaches it, and the pass's
    options and the pass's memory measure carry it; a resume may change it (the user: D264 goes on with two), the
    record's from then on, the entry holding it before and after and the round it acts from."""
    assert _multi_settings().windows_per_piece == 1 and "windows_per_piece" in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["windows_per_piece"]
    with pytest.raises(MissingFields, match="written before .*windows_per_piece"):
        multi_settings.multi_settings_of(record)
    with pytest.raises(ValueError, match=r"windows_per_piece 0 \(D268\)"):
        _multi_settings(windows_per_piece=0)
    paired = _multi_settings(windows_per_piece=2)
    assert multi_round.pass_options(SimpleNamespace(interval_s=4.0), paired)["windows_per_piece"] == 2
    stage = one_process_stage_d()
    monkeypatch.setattr(multi_round, "pass_memory_of", lambda *args, **kwargs: kwargs)
    tied = (paired.reversal_weight, paired.waste_weight, paired.shortfall_weight, False)
    assert stage.pass_memory(None, paired, None, stage) == {"windows_per_piece": 2, "piece_gib": None, "data_term": False,
                                                            "tied": tied}
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0", "--spans-s", "1", 
                "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
                "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).windows_per_piece == 1
    given = parser.parse_args(required + ["--windows-per-piece", "2"])
    assert multi_round.settings_from(given, start).windows_per_piece == 2
    out, options = tmp_path / "stage_d", dict(schema=MULTI_CAMPAIGN_SCHEMA, reader=MULTI_CLAIM_READER,
                                              settings_type=MultiSettings)
    paths = {key: str(tmp_path / "inputs" / key) for key in round_settings.INPUT_PATHS}
    inputs = lambda settings: {**paths, "settings": asdict(settings), "smoke": True}
    round_loop.open_campaign(out, inputs(_multi_settings()), {"head": "x", "dirty": False}, {}, **options)
    (out / "round_0").mkdir()
    (out / "round_0" / "checkpoint.pt").write_bytes(b"")
    resumed = round_loop.open_campaign(out, inputs(paired), {"head": "y", "dirty": False}, {}, **options)
    assert resumed["inputs"]["settings"]["windows_per_piece"] == 2
    assert resumed["resumed"][-1]["pieces"] == {"windows_per_piece": {"before": 1, "after": 2},
                                                "piece_gib": {"before": None, "after": None}, "from_round": 1}


def test_the_pieces_packed_by_memory_default_to_none_are_profiled_parse_and_reach_the_pass_and_its_measure(
        monkeypatch, tmp_path):
    """`MultiSettings.piece_gib` defaults to None, `windows_per_piece` windows a piece (a record without it reads so);
    it is profiled and a resume may change it; not above 0, or beside windows_per_piece other than 1, refused by name;
    the flag reaches it; the pass packs by the context's fit (`Context.piece_memory`) and the budget in bytes, refused
    by name without a fit; the pass's memory measure carries it."""
    assert _multi_settings().piece_gib is None
    assert "piece_gib" in multi_process.PROFILED_SETTINGS and "piece_gib" in round_loop.PIECES
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["piece_gib"]
    with pytest.raises(MissingFields, match="written before .*piece_gib"):
        multi_settings.multi_settings_of(record)
    for wrong in ({"piece_gib": 0.0}, {"piece_gib": 1.5, "windows_per_piece": 2}):
        with pytest.raises(ValueError, match="piece_gib .*: above 0, with windows_per_piece 1"):
            _multi_settings(**wrong)
    packed = _multi_settings(piece_gib=1.5)
    fit = {"fixed": 1.0, "per_row": 2.0, "per_square": 3.0, "points": [], "largest_relative_error": 0.0}
    context = SimpleNamespace(interval_s=4.0, piece_memory=fit)
    assert multi_round.pass_options(context, packed)["packing"] == (PieceMemory(1.0, 2.0, 3.0), int(1.5 * (1 << 30)))
    assert multi_round.pass_options(context, _multi_settings())["packing"] is None
    with pytest.raises(SystemExit, match="piece_gib 1.5: the pieces are packed by the profile's fit"):
        multi_round.pass_options(SimpleNamespace(interval_s=4.0, piece_memory=None), packed)
    stage = one_process_stage_d()
    monkeypatch.setattr(multi_round, "pass_memory_of", lambda *args, **kwargs: kwargs)
    tied = (packed.reversal_weight, packed.waste_weight, packed.shortfall_weight, False)
    assert stage.pass_memory(None, packed, None, stage) == {"windows_per_piece": 1, "piece_gib": 1.5, "data_term": False,
                                                            "tied": tied}
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).piece_gib is None
    assert multi_round.settings_from(parser.parse_args(required + ["--piece-gib", "1.5"]), start).piece_gib == 1.5


def test_d260_the_reversal_weight_defaults_to_none_goes_with_plain_grpo_parses_and_is_not_profiled():
    """D260: `MultiSettings.reversal_weight` defaults to 0, none (a record without it reads so); it is not profiled (the
    speaking is the same; a pass's update holds a group, as before); above 0 it goes with no points' values, and is not
    negative, each refused by name; the flag reaches it, and the pass's options
    carry it."""
    assert _multi_settings().reversal_weight == 0.0 and "reversal_weight" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["reversal_weight"]
    with pytest.raises(MissingFields, match="written before .*reversal_weight"):
        multi_settings.multi_settings_of(record)
    grpo = {"method": round_settings.GRPO, "continuations": 16}
    weighted = _multi_settings(**grpo, group_weight=SPREAD, reversal_weight=0.1)
    assert weighted.reversal_weight == 0.1
    assert multi_round.pass_options(SimpleNamespace(interval_s=4.0), weighted)["reversal_weight"] == 0.1
    for wrong in ({**grpo, "reversal_weight": -0.1},
                  {**grpo, "reversal_weight": 0.1, "value_depths_s": [32.0]}):
        with pytest.raises(ValueError, match=r"reversal_weight -?0.1 \(D260\)"):
            _multi_settings(**wrong)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0", "--spans-s", "1", 
                "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
                "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1", "--continuations", "16"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).reversal_weight == 0.0
    given = parser.parse_args(required + ["--reversal-weight", "0.25"])
    assert multi_round.settings_from(given, start).reversal_weight == 0.25


def test_d260_a_grpo_batch_records_the_reversals_sums_and_writes_the_tied_groups_only_with_a_weight(
        setup, tmp_path, monkeypatch):
    """D260 through stage D's batch speaker, on a batch's groups given their rewards and reversals: the record adds the
    tied groups whose reversals differ, their sentences, Σ|reversals − mean| over them and Σ|advantage × weight| of the
    informative groups (over the rewards' spread, `SPREAD`), at β 0 too; the groups file holds the tied groups
    besides, in the batch's order, only with β above 0."""
    from ts_transformer.campaign import grpo_round

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    sampled = grpo_round.sampled_round
    given = [([1.0, 1.0, 1.0], [0, 2, 4]), ([1.0, 0.0, 1.0], [0, 0, 0]), ([0.0, 0.0, 0.0], [0, 2, 4]),
             ([1.0, 1.0, 1.0], [2, 2, 2])]                          # tied; informative; failed; tied, equal reversals

    def crafted(*args, **kwargs):
        found = sampled(*args, **kwargs)
        (group,) = found.groups

        def made(rewards, reversals):
            first, *others = [replace(x, reward=r, reversals=n)
                              for x, r, n in zip(group.sentences, rewards, reversals, strict=True)]
            return replace(group, first=first, continuations=tuple(others))

        return replace(found, groups=[made(*g) for g in given])

    monkeypatch.setattr(multi_round, "sampled_round", crafted)
    start = _stage_c(s, tmp_path, context)
    advantages = np.array([1.0, 0.0, 1.0]) - 2.0 / 3.0
    push = np.abs(advantages).sum() / np.std([1.0, 0.0, 1.0])
    for weight in (0.0, 0.1):
        settings = _multi_settings(start=start, continuations=3, reversal_weight=weight)
        stage = multi_round.stage_d()
        model = stage.start(context, settings)[0].eval()
        windows, _ = stage.draw(context, settings, 0)
        directory = tmp_path / f"batch_{weight}"
        directory.mkdir()
        record = stage.speak_batch(model, context, windows, [0], settings, 0, directory, 0)
        written = torch.load(directory / "groups_0.pt", weights_only=False)
        rewards = [[x.reward for x in g.sentences] for g in written]
        assert record["groups"] == 4 and record["informative_groups"] == 1
        assert rewards == ([given[0][0], given[1][0]] if weight else [given[1][0]])
        assert (record["reversal_groups"], record["reversal_sentences"]) == (1, 3)
        assert record["reversal_deviation"] == pytest.approx(4.0) and record["outcome_push"] == pytest.approx(push)


def test_d277_the_waste_weight_defaults_to_none_goes_with_plain_grpo_parses_and_is_not_profiled(capsys):
    """D277: `MultiSettings.waste_weight` defaults to 0, none (a record without it reads so); it is not profiled; above
    0 it goes with no points' values, and is not negative, each refused by name; the flag reaches it, and the pass's
    options carry it; the profiler refuses it by name."""
    from ts_transformer.experiments import multi_profile

    assert _multi_settings().waste_weight == 0.0 and "waste_weight" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["waste_weight"]
    with pytest.raises(MissingFields, match="written before .*waste_weight"):
        multi_settings.multi_settings_of(record)
    grpo = {"method": round_settings.GRPO, "continuations": 16}
    weighted = _multi_settings(**grpo, group_weight=SPREAD, waste_weight=0.01)
    assert multi_round.pass_options(SimpleNamespace(interval_s=4.0), weighted)["waste_weight"] == 0.01
    for wrong in ({**grpo, "waste_weight": -0.01}, {**grpo, "waste_weight": 0.01, "value_depths_s": [32.0]}):
        with pytest.raises(ValueError, match=r"waste_weight -?0.01 \(D277\)"):
            _multi_settings(**wrong)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1", "--continuations", "16"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).waste_weight == 0.0
    assert multi_round.settings_from(parser.parse_args(required + ["--waste-weight", "0.02"]), start).waste_weight \
        == 0.02
    with pytest.raises(SystemExit):
        multi_profile.main(required + ["--waste-weight", "0.02", "--speak-workers", "2", "--out", "x"])
    assert "--waste-weight is not profiled (D277)" in capsys.readouterr().err


def test_the_later_loss_term_is_deleted_its_weight_kept_at_0_and_another_refused_by_name():
    """D280's later-loss term is deleted (the user 2026-11-24; replaced by the margin shortfall, its weight 0 from D303
    on): `MultiSettings.late_weight` keeps 0 (`D_KEPT`), a record without it reads so, a record with another value is
    refused by name, the pass's options do not carry it and there is no flag."""
    assert multi_settings.D_KEPT["late_weight"] == 0.0 and _multi_settings().late_weight == 0.0
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["late_weight"]
    with pytest.raises(MissingFields, match="written before .*late_weight"):
        multi_settings.multi_settings_of(record)
    with pytest.raises(ValueError, match="late_weight"):
        _multi_settings(method=round_settings.GRPO, continuations=16, group_weight=SPREAD, late_weight=0.082)
    assert "late_weight" not in multi_round.pass_options(SimpleNamespace(interval_s=4.0), _multi_settings())
    with pytest.raises(SystemExit):
        _d_parser().parse_args(REQUIRED_FLAGS + ["--late-weight", "0.02"])


def test_a_grpo_batch_records_every_tied_term_by_kind_of_group(setup, tmp_path, monkeypatch):
    """The record of the tied terms through stage D's batch speaker (the user 2026-11-24): on a batch's groups given
    their rewards, times to a loss, shortfalls and wastes, the record's ``tied_terms`` is `tied_record` of the groups
    (every term, every kind), at every weight."""
    from ts_transformer.campaign import grpo_round
    from ts_transformer.post.branches import TERM_VALUES, tied_record

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    sampled = grpo_round.sampled_round
    given = [([0.0, 0.0, 0.0], [40.0, 60.0, 80.0], [10.0, 40.0, 70.0], [None] * 3),       # lost in every draw
             ([1.0, 0.0, 1.0], [None, 20.0, None], [0.0, 20.0, 1.0], [2.0, None, 2.0]),    # informative
             ([1.0, 1.0, 1.0], [None] * 3, [0.0, 3.0, 6.0], [5.0, 5.0, 8.0])]               # landed
    crafted_groups = []

    def crafted(*args, **kwargs):
        found = sampled(*args, **kwargs)
        (group,) = found.groups

        def made(rewards, times, shortfalls, wastes):
            first, *others = [replace(x, reward=r, reversals=0, waste_s=w, lost_s=t, shortfall=m)
                              for x, r, t, m, w in zip(group.sentences, rewards, times, shortfalls, wastes,
                                                       strict=True)]
            return replace(group, first=first, continuations=tuple(others))

        crafted_groups[:] = [made(*g) for g in given]
        return replace(found, groups=list(crafted_groups))

    monkeypatch.setattr(multi_round, "sampled_round", crafted)
    start = _stage_c(s, tmp_path, context)
    for weight in (0.0, 0.01):
        settings = _multi_settings(start=start, continuations=3, shortfall_margin=0.2, shortfall_weight=weight)
        stage = multi_round.stage_d()
        model = stage.start(context, settings)[0].eval()
        windows, _ = stage.draw(context, settings, 0)
        directory = tmp_path / f"batch_{weight}"
        directory.mkdir()
        record = stage.speak_batch(model, context, windows, [0], settings, 0, directory, 0)
        assert record["tied_terms"] == tied_record(crafted_groups, tuple(TERM_VALUES))
        assert record["tied_terms"]["shortfall/lost_every_run/sum"] == 120.0
        assert record["tied_terms"]["waste/tied_above_0/deviation"] == pytest.approx(4.0)
        assert not {"late_groups", "late_sentences", "late_deviation"} & set(record)


REQUIRED_FLAGS = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                  "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                  "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                  "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                  "--select-per-airport", "1", "--continuations", "16"]


def test_d301_the_shortfalls_weight_and_margin_default_to_none_are_checked_parse_and_are_not_profiled(capsys):
    """D301: `MultiSettings.shortfall_weight` and `shortfall_margin` default to 0, none (a record without them reads
    so); they are not profiled; neither is negative, and a weight above 0 goes with a margin above 0 and no points'
    values, each refused by name; the flags reach them, and the pass's options carry the weight; the profiler refuses
    them by name."""
    from ts_transformer.experiments import multi_profile

    plain = _multi_settings()
    assert (plain.shortfall_weight, plain.shortfall_margin) == (0.0, 0.0)
    assert not {"shortfall_weight", "shortfall_margin"} & set(multi_process.PROFILED_SETTINGS)
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(plain)}}
    del record["inputs"]["settings"]["shortfall_weight"], record["inputs"]["settings"]["shortfall_margin"]
    with pytest.raises(MissingFields, match="written before .*shortfall_weight"):
        multi_settings.multi_settings_of(record)
    grpo = {"method": round_settings.GRPO, "continuations": 16}
    weighted = _multi_settings(**grpo, group_weight=SPREAD, shortfall_weight=0.01, shortfall_margin=0.2)
    assert multi_round.pass_options(SimpleNamespace(interval_s=4.0), weighted)["shortfall_weight"] == 0.01
    assert multi_round.pass_options(SimpleNamespace(interval_s=4.0), plain)["shortfall_weight"] == 0.0
    assert _multi_settings(**grpo, shortfall_margin=0.2).shortfall_weight == 0.0       # counted and read, not charged
    for wrong in ({"shortfall_weight": -0.01, "shortfall_margin": 0.2}, {"shortfall_weight": 0.01},
                  {"shortfall_weight": 0.01, "shortfall_margin": 0.2, "value_depths_s": [32.0]}):
        with pytest.raises(ValueError, match=r"shortfall_weight -?0.01 \(D301\)"):
            _multi_settings(**grpo, **wrong)
    with pytest.raises(ValueError, match=r"shortfall_margin -0.2 \(D301\): not negative"):
        _multi_settings(**grpo, shortfall_margin=-0.2)
    parser, start = _d_parser(), plain.start
    parsed = multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS), start)
    assert (parsed.shortfall_weight, parsed.shortfall_margin) == (0.0, 0.0)
    flags = ["--shortfall-weight", "0.02", "--shortfall-margin", "0.2"]
    parsed = multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS + flags), start)
    assert (parsed.shortfall_weight, parsed.shortfall_margin) == (0.02, 0.2)
    for given in (flags, flags[2:]):
        with pytest.raises(SystemExit):
            multi_profile.main(REQUIRED_FLAGS + given + ["--speak-workers", "2", "--out", "x"])
        assert "--shortfall-weight and --shortfall-margin are not profiled (D301)" in capsys.readouterr().err


def test_the_window_samples_default_to_one_an_aircraft_are_checked_parse_and_reach_the_pass():
    """`MultiSettings.window_samples` (the user 2026-11-28): `PER_AIRCRAFT` by default (a record without it reads so),
    `PER_WINDOW` only with ``piece_gib``, another name refused by name; the flag reaches it, and the pass's options
    carry ``whole_windows``."""
    plain = _multi_settings()
    assert plain.window_samples == multi_settings.PER_AIRCRAFT
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(plain)}}
    del record["inputs"]["settings"]["window_samples"]
    with pytest.raises(MissingFields, match="written before .*window_samples"):
        multi_settings.multi_settings_of(record)
    merged = _multi_settings(window_samples=multi_settings.PER_WINDOW, piece_gib=2.0)
    for wrong in ({"window_samples": multi_settings.PER_WINDOW}, {"window_samples": "per_run", "piece_gib": 2.0}):
        with pytest.raises(ValueError, match="window_samples"):
            _multi_settings(**wrong)
    context = SimpleNamespace(interval_s=4.0, piece_memory={"fixed": 1.0, "per_row": 1.0, "per_square": 1.0})
    assert multi_round.pass_options(context, merged)["whole_windows"] is True
    assert multi_round.pass_options(context, plain)["whole_windows"] is False
    parser, start = _d_parser(), plain.start
    parsed = multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS + ["--window-samples", "per_window",
                                                                           "--piece-gib", "2"]), start)
    assert parsed.window_samples == multi_settings.PER_WINDOW


def test_stage_d_takes_the_shortfall_row_by_row_its_unit_and_the_group_weight_as_stage_c_does(monkeypatch):
    """The user 2026-11-28: stage D gives the margin shortfall as stage C does, by the same settings and checks —
    ``shortfall_credit`` (`TIED` by default; `ROWS` only with a margin and the group weight equal, never with points'
    values), ``shortfall_scale`` (seconds by default; per record only with a margin) and ``group_weight`` (spread by
    the runner's default, as every campaign's record holds it); a record without the first two reads as their
    defaults; the flags reach them, the pass's options and the memory measure carry the rows."""
    from ts_transformer.post.branches import SHORTFALL_PER_RECORD, SHORTFALL_SECONDS

    grpo = {"method": round_settings.GRPO, "continuations": 4}
    plain = _multi_settings(**grpo)
    assert (plain.shortfall_credit, plain.shortfall_scale) == (round_settings.TIED, SHORTFALL_SECONDS)
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(plain)}}
    del record["inputs"]["settings"]["shortfall_credit"], record["inputs"]["settings"]["shortfall_scale"]
    with pytest.raises(MissingFields, match="written before .*shortfall_credit"):
        multi_settings.multi_settings_of(record)
    rows = dict(shortfall_credit=round_settings.ROWS, shortfall_margin=1.0, shortfall_weight=0.02, group_weight=EQUAL,
                shortfall_scale=SHORTFALL_PER_RECORD)
    assert _multi_settings(**grpo, **rows).shortfall_credit == round_settings.ROWS
    for wrong, match in (({**rows, "group_weight": SPREAD}, r"'rows' \(D325\) only with"),
                         ({**rows, "value_depths_s": [32.0], "shortfall_weight": 0.0}, "without the points' values"),
                         ({"shortfall_scale": SHORTFALL_PER_RECORD}, "only with a shortfall_margin"),
                         ({"shortfall_scale": "minutes"}, "shortfall_scale 'minutes'"),
                         ({"group_weight": "half"}, "group_weight 'half'")):
        with pytest.raises(ValueError, match=match):
            _multi_settings(**grpo, **wrong)
    parser, start = _d_parser(), plain.start
    parsed = multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS), start)
    assert (parsed.shortfall_credit, parsed.shortfall_scale, parsed.group_weight) == (
        round_settings.TIED, SHORTFALL_SECONDS, SPREAD)
    flags = ["--shortfall-credit", "rows", "--shortfall-margin", "1", "--shortfall-weight", "0.02",
             "--group-weight", "equal", "--shortfall-scale", "per_record"]
    parsed = multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS + flags), start)
    assert (parsed.shortfall_credit, parsed.shortfall_scale, parsed.group_weight) == (
        round_settings.ROWS, SHORTFALL_PER_RECORD, EQUAL)
    assert multi_round.pass_options(SimpleNamespace(interval_s=4.0), parsed)["shortfall_rows"] is True
    assert multi_round.pass_options(SimpleNamespace(interval_s=4.0), plain)["shortfall_rows"] is False
    measured = []
    monkeypatch.setattr(multi_round, "pass_memory_of", lambda *args, tied, **kwargs: measured.append(tied))
    multi_round.stage_d().pass_memory(None, parsed, None, None)
    assert measured == [(0.0, 0.0, 0.02, True)]


def test_d301_d302_a_grpo_batch_records_the_shortfalls_sums_with_a_margin_and_its_windows_that_did_not_land(
        setup, tmp_path, monkeypatch):
    """D301 through stage D's batch speaker, on a batch's groups given their rewards and shortfalls: with a margin the
    loop counts the shortfalls (its option) and the record adds the tied groups whose shortfalls differ, their sentences
    and Σ|shortfall − mean| over them, at λ_m 0 too; without a margin the record has none of the three; the groups file
    holds such a tied group besides only with λ_m above 0. D302: the record names the round's windows that did not land
    (`SampledRound.unlanded`)."""
    from ts_transformer.campaign import grpo_round

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows",
                        lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    sampled, margins = grpo_round.sampled_round, []
    given = [([0.0, 0.0, 0.0], [10.0, 40.0, 70.0]), ([1.0, 0.0, 1.0], [0.0, 20.0, 0.0]),
             ([1.0, 1.0, 1.0], [0.0, 3.0, 6.0]), ([0.0, 0.0, 0.0], [60.0, 60.0, 60.0])]
    # lost in every draw at one time, shortfalls differ; informative; landed, shortfalls differ; equal shortfalls

    def crafted(*args, **kwargs):
        margins.append(kwargs["loop_options"]["shortfall_margin"])
        found = sampled(*args, **kwargs)
        (group,) = found.groups

        def made(rewards, shortfalls):
            first, *others = [replace(x, reward=r, reversals=0, waste_s=None, lost_s=None if r else 50.0, shortfall=m,
                                      shortfall_rows=np.array([0.0] * group.branch + [m]))
                              for x, r, m in zip(group.sentences, rewards, shortfalls, strict=True)]
            return replace(group, first=first, continuations=tuple(others))

        return replace(found, groups=[made(*g) for g in given], unlanded=[7])

    monkeypatch.setattr(multi_round, "sampled_round", crafted)
    start = _stage_c(s, tmp_path, context)
    rows = {"shortfall_credit": round_settings.ROWS, "group_weight": EQUAL}
    for weight, margin, credit in ((0.0, 0.0, {}), (0.0, 0.2, {}), (0.01, 0.2, {}), (0.01, 0.2, rows)):
        settings = _multi_settings(start=start, continuations=3, shortfall_weight=weight, shortfall_margin=margin,
                                   **credit)
        stage = multi_round.stage_d()
        model = stage.start(context, settings)[0].eval()
        windows, _ = stage.draw(context, settings, 0)
        directory = tmp_path / f"batch_{weight}_{margin}_{bool(credit)}"
        directory.mkdir()
        record = stage.speak_batch(model, context, windows, [0], settings, 0, directory, 0)
        assert margins[-1] == margin and record["unlanded"] == [7]
        written = torch.load(directory / "groups_0.pt", weights_only=False)
        assert [[x.shortfall for x in g.sentences] for g in written] == (
            [given[0][1], given[1][1], given[2][1]] if weight else [given[1][1]])
        if margin:
            assert (record["shortfall_groups"], record["shortfall_sentences"]) == (2, 6)
            assert record["shortfall_deviation"] == pytest.approx(60.0 + 6.0)
            # the user 2026-11-28: under the credit rows stage D writes and records as stage C (`round_speak`'s)
            assert ("shortfall_rows" in record) == bool(credit)
            if credit:
                assert record["shortfall_rows"]["groups"] == 4
                assert record["shortfall_rows"]["deviation"] == pytest.approx(60.0 + 80.0 / 3.0 + 6.0)
        else:
            assert not {"shortfall_groups", "shortfall_sentences", "shortfall_deviation"} & set(record)


def _records(windows):
    return [window_record(w) for w in windows]


def test_d302_the_windows_flown_again_default_to_none_are_not_negative_parse_and_are_not_profiled(capsys):
    """D302: `MultiSettings.replay_windows` defaults to 0, none (a record without it reads so); it is not profiled and
    not negative (refused by name); the flag reaches it; the profiler refuses it by name."""
    from ts_transformer.experiments import multi_profile

    plain = _multi_settings()
    assert plain.replay_windows == 0 and "replay_windows" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(plain)}}
    del record["inputs"]["settings"]["replay_windows"]
    with pytest.raises(MissingFields, match="written before .*replay_windows"):
        multi_settings.multi_settings_of(record)
    with pytest.raises(ValueError, match=r"replay_windows -1 \(D302\): not negative"):
        _multi_settings(replay_windows=-1)
    parser = _d_parser()
    assert multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS), plain.start).replay_windows == 0
    assert multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS + ["--replay-windows", "3"]),
                                     plain.start).replay_windows == 3
    with pytest.raises(SystemExit):
        multi_profile.main(REQUIRED_FLAGS + ["--replay-windows", "3", "--speak-workers", "2", "--out", "x"])
    assert "--replay-windows is not profiled (D302)" in capsys.readouterr().err


def test_d306_window_a_without_opposite_defaults_to_any_flight_parses_and_reaches_the_draw(built, tmp_path,
                                                                                       monkeypatch):
    """D306: `MultiSettings.a_without_opposite` defaults to False, any flight (a record without it reads so), not
    profiled; the flag reaches it; a round's draw builds window A with it (the campaign's value at every call)."""
    plain = _multi_settings()
    assert plain.a_without_opposite is False and "a_without_opposite" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(plain)}}
    del record["inputs"]["settings"]["a_without_opposite"]
    with pytest.raises(MissingFields, match="written before .*a_without_opposite"):
        multi_settings.multi_settings_of(record)
    parser = _d_parser()
    assert multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS), plain.start).a_without_opposite is False
    assert multi_round.settings_from(parser.parse_args(REQUIRED_FLAGS + ["--a-without-opposite"]),
                                     plain.start).a_without_opposite is True
    context = _aligned_context(built, tmp_path, monkeypatch)
    seen = []
    real_kind_window = multi_draw.kind_window
    monkeypatch.setattr(multi_draw, "kind_window", lambda *a, a_without_opposite: (
        seen.append(a_without_opposite), real_kind_window(*a, a_without_opposite=a_without_opposite))[1])
    for value in (False, True):
        seen.clear()
        draw_windows(context, _aligned_settings(spans_s=[300.0], a_without_opposite=value),
                     np.random.default_rng([1337, 0]))
        assert seen and set(seen) == {value}


def test_d302_a_rounds_draw_adds_the_failed_windows_of_the_round_before_after_its_own(built, tmp_path, monkeypatch):
    """D302: without `replay_windows` a round's draw is its own, with no count and no directory read. With it, round 0
    adds none (``replayed`` 0); a later round adds, after its own draw, at most that many windows of the own draw of
    the round before that its record names as not landed (``speaking.unlanded``), chosen by the campaign's seed and the
    round, in their order of the round before, each rebuilt from its record; a window flown again is not flown a third
    time; refused by name: no campaign directory, a round before that wrote no such record."""
    from ts_transformer.campaign import multi_replay

    context = _aligned_context(built, tmp_path, monkeypatch)
    monkeypatch.setattr(multi_replay, "takeover_rule", lambda data: lambda index, given: None)
    stage, campaign = stage_d(), tmp_path / "campaign"

    def own(settings, round_):
        return draw_windows(context, settings, np.random.default_rng([settings.seed, round_]))

    def write(round_, windows, drawn, unlanded):
        (campaign / f"round_{round_}").mkdir(parents=True)
        record = {"windows": _records(windows), "draw": drawn, "speaking": unlanded}
        (campaign / f"round_{round_}" / "round.json").write_text(json.dumps(record))

    plain = _aligned_settings(spans_s=[300.0])
    windows, drawn = stage.draw(context, plain, 1)
    assert _records(windows) == _records(own(plain, 1)[0]) and drawn == own(plain, 1)[1] and "replayed" not in drawn
    settings = _aligned_settings(spans_s=[300.0], replay_windows=2)
    first, first_drawn = stage.draw(context, settings, 0, campaign)
    assert _records(first) == _records(own(settings, 0)[0]) and first_drawn == {**own(settings, 0)[1], "replayed": 0}
    assert len(first) >= 4
    write(0, first, first_drawn, {"unlanded": [0, 2, 3, 3]})
    fresh, fresh_drawn = own(settings, 1)
    second, second_drawn = stage.draw(context, settings, 1, campaign)
    assert second_drawn == {**fresh_drawn, "replayed": 2} and _records(second[:len(fresh)]) == _records(fresh)
    places = [_records(first).index(r) for r in _records(second[len(fresh):])]
    assert len(places) == 2 and places == sorted(places) and set(places) < {0, 2, 3}
    assert _records(stage.draw(context, settings, 1, campaign)[0]) == _records(second)      # the same choice again
    chosen = {tuple(_records(first).index(r) for r in _records(
        stage.draw(context, replace(settings, seed=seed), 1, campaign)[0][-2:])) for seed in range(8)}
    assert len(chosen) > 1 and all(set(c) < {0, 2, 3} for c in chosen)                      # by the campaign's seed
    write(1, second, second_drawn, {"unlanded": [1, len(fresh), len(fresh) + 1]})         # two of them flown again
    third, third_drawn = stage.draw(context, settings, 2, campaign)
    assert third_drawn["replayed"] == 1 and _records(third)[-1] == _records(second)[1]
    write(2, third, third_drawn, {"unlanded": []})
    assert stage.draw(context, settings, 3, campaign)[1]["replayed"] == 0
    with pytest.raises(ValueError, match="round 1 of a campaign with replay_windows 2 .D302. is drawn with its"):
        stage.draw(context, settings, 1)
    write(3, fresh, fresh_drawn, {"unlanded": [0]})                                       # no count of its own
    write(4, fresh, {**fresh_drawn, "replayed": 0}, {})                                   # no windows named
    for round_ in (4, 5):
        with pytest.raises(ValueError, match=r"round.json: no windows that did not land .*D302"):
            stage.draw(context, settings, round_, campaign)


def test_d282_the_waste_margin_defaults_to_none_is_not_negative_parses_and_reaches_the_round(
        setup, tmp_path, monkeypatch):
    """D282: `MultiSettings.waste_margin` defaults to 0, none (a record without it reads so); it is not profiled and
    not negative (refused by name); the flag reaches it; stage D's batch speaker gives it to the round."""
    assert _multi_settings().waste_margin == 0.0 and "waste_margin" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["waste_margin"]
    with pytest.raises(MissingFields, match="written before .*waste_margin"):
        multi_settings.multi_settings_of(record)
    with pytest.raises(ValueError, match=r"waste_margin -0.1 \(D282\)"):
        _multi_settings(waste_margin=-0.1)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1", "--continuations", "16"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required + ["--waste-margin", "0.2"]), start).waste_margin == 0.2
    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    sampled, given = multi_round.sampled_round, []
    monkeypatch.setattr(multi_round, "sampled_round",
                        lambda *args, **kwargs: given.append(kwargs["waste_margin"]) or sampled(*args, **kwargs))
    settings = _multi_settings(start=_stage_c(s, tmp_path, context), continuations=3, waste_margin=0.2)
    stage = multi_round.stage_d()
    model = stage.start(context, settings)[0].eval()
    windows, _ = stage.draw(context, settings, 0)
    (tmp_path / "batch").mkdir()
    stage.speak_batch(model, context, windows, [0], settings, 0, tmp_path / "batch", 0)
    assert given == [0.2]


def test_d298_the_waste_reference_and_cap_default_to_the_record_and_none_are_checked_parse_and_reach_the_round(
        setup, tmp_path, monkeypatch):
    """D298: `MultiSettings.waste_reference` defaults to the record, D277's, and `waste_cap` to none (a record without
    them reads so); they are not profiled; the reference is one of `multi.spacing.WASTE_REFERENCES` and the cap above
    0 (refused by name, the reference's flag too); the flags reach them; stage D's batch speaker gives them to the
    round."""
    from ts_transformer.multi.spacing import LEADER, RECORD

    assert _multi_settings().waste_reference == RECORD and "waste_reference" not in multi_process.PROFILED_SETTINGS
    assert _multi_settings().waste_cap is None and "waste_cap" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["waste_reference"], record["inputs"]["settings"]["waste_cap"]
    with pytest.raises(MissingFields, match="written before .*waste_reference"):
        multi_settings.multi_settings_of(record)
    with pytest.raises(ValueError, match=r"waste_reference 'window' \(D298\)"):
        _multi_settings(waste_reference="window")
    for wrong in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match=r"waste_cap .* \(D298\)"):
            _multi_settings(waste_cap=wrong)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1", "--continuations", "16"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).waste_reference == RECORD
    assert multi_round.settings_from(parser.parse_args(required), start).waste_cap is None
    given = multi_round.settings_from(parser.parse_args(required + ["--waste-reference", "leader", "--waste-cap", "1"]),
                                      start)
    assert (given.waste_reference, given.waste_cap) == (LEADER, 1.0)
    with pytest.raises(SystemExit):
        parser.parse_args(required + ["--waste-reference", "window"])
    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    sampled, given = multi_round.sampled_round, []
    monkeypatch.setattr(multi_round, "sampled_round",
                        lambda *args, **kwargs: given.append((kwargs["waste_reference"], kwargs["waste_cap"]))
                        or sampled(*args, **kwargs))
    settings = _multi_settings(start=_stage_c(s, tmp_path, context), continuations=3, waste_reference=LEADER,
                               waste_cap=1.0)
    stage = multi_round.stage_d()
    model = stage.start(context, settings)[0].eval()
    windows, _ = stage.draw(context, settings, 0)
    (tmp_path / "batch").mkdir()
    stage.speak_batch(model, context, windows, [0], settings, 0, tmp_path / "batch", 0)
    assert given == [(LEADER, 1.0)]


def test_d288_the_speaking_temperature_defaults_to_1_is_positive_parses_and_the_round_speaks_and_records_at_it(
        setup, tmp_path, monkeypatch):
    """D288: `MultiSettings.speak_temperature` defaults to 1, the model's own distribution (a record without it reads
    so); it is not profiled and above 0 (refused by name); the flag reaches it; stage D's batch speaker draws every run
    at it (each window loop's speaker) and its groups' records hold it, which the loss reads."""
    from ts_transformer.campaign import grpo_round

    assert _multi_settings().speak_temperature == 1.0 and "speak_temperature" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["speak_temperature"]
    with pytest.raises(MissingFields, match="written before .*speak_temperature"):
        multi_settings.multi_settings_of(record)
    for wrong in (0.0, -1.0):
        with pytest.raises(ValueError, match=r"speak_temperature .* \(D288\)"):
            _multi_settings(speak_temperature=wrong)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1", "--continuations", "16"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).speak_temperature == 1.0
    assert multi_round.settings_from(parser.parse_args(required + ["--speak-temperature", "1.2"]),
                                     start).speak_temperature == 1.2
    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    seen = []
    real = grpo_round.WindowLoop.started

    def started(*args, **kwargs):
        loop = real(*args, **kwargs)
        seen.append(loop.speaking.speaker.temperature)
        return loop

    monkeypatch.setattr(grpo_round.WindowLoop, "started", started)
    sampled, found = multi_round.sampled_round, []
    monkeypatch.setattr(multi_round, "sampled_round",
                        lambda *args, **kwargs: found.append(sampled(*args, **kwargs)) or found[-1])
    settings = _multi_settings(start=_stage_c(s, tmp_path, context), continuations=3, speak_temperature=1.5)
    stage = multi_round.stage_d()
    model = stage.start(context, settings)[0].eval()
    windows, _ = stage.draw(context, settings, 0)
    (tmp_path / "batch").mkdir()
    seen.clear()                                    # the start's stage C campaign spoke at 1 (its own settings)
    stage.speak_batch(model, context, windows, [0], settings, 0, tmp_path / "batch", 0)
    assert seen and set(seen) == {1.5}
    (round_,) = found
    assert round_.groups and {s.permitted.temperature for g in round_.groups for s in g.sentences} == {1.5}


def test_d297_the_kl_weight_defaults_to_the_code_before_it_parses_and_reaches_the_pass(monkeypatch):
    """D297: `MultiSettings.kl_weight` defaults to `post.loss.KL_WEIGHT` (a record without it reads so); it is not
    profiled and not negative (refused by name); the flag reaches it; stage D's pass gives it to
    `round_pass.train_pass`."""
    from ts_transformer.post.loss import KL_WEIGHT

    assert _multi_settings().kl_weight == KL_WEIGHT and "kl_weight" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["kl_weight"]
    with pytest.raises(MissingFields, match="written before .*kl_weight"):
        multi_settings.multi_settings_of(record)
    for wrong in (-0.01, float("nan")):
        with pytest.raises(ValueError, match=r"kl_weight .* \(D297\)"):
            _multi_settings(kl_weight=wrong)
    assert _multi_settings(kl_weight=0.0).kl_weight == 0.0
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).kl_weight == KL_WEIGHT
    assert multi_round.settings_from(parser.parse_args(required + ["--kl-weight", "0.01"]), start).kl_weight == 0.01
    seen = {}
    monkeypatch.setattr(multi_round, "train_pass", lambda *args, **kwargs: seen.update(kwargs) or {})
    multi_round.stage_d().train("model", SimpleNamespace(interval_s=INSTRUCTION_STEP_S), "optimizer", "directory",
                                _multi_settings(kl_weight=0.01), "rng")
    assert seen["kl_weight"] == 0.01


def test_d290_the_draws_added_to_failed_windows_default_to_none_parse_reach_the_round_and_are_recorded(
        setup, tmp_path, monkeypatch):
    """D290: `MultiSettings.failed_extra_draws` defaults to 0, none (a record without it reads so); it is not profiled,
    not negative and not with the points' values (refused by name); the flag reaches it; stage D's batch speaker gives
    it to the round, and its record adds the windows drawn again, the aircraft failed before them and those rescued
    only where it is above 0."""
    assert _multi_settings().failed_extra_draws == 0 and "failed_extra_draws" not in multi_process.PROFILED_SETTINGS
    record = {"schema": multi_settings.MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings())}}
    del record["inputs"]["settings"]["failed_extra_draws"]
    with pytest.raises(MissingFields, match="written before .*failed_extra_draws"):
        multi_settings.multi_settings_of(record)
    for wrong in ({"failed_extra_draws": -1}, {"failed_extra_draws": 4, "value_depths_s": [8.0]}):
        with pytest.raises(ValueError, match=r"failed_extra_draws .* \(D290\)"):
            _multi_settings(**wrong)
    parser = _d_parser()
    required = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1",
                "--windows-real", "1", "--windows-compressed", "0", "--windows-a", "0", "--windows-d", "0",
                "--windows-b", "0", "--spans-s", "1", "--batch-rows", "2", "--seed", "1", "--prior-lr", "1e-4",
                "--traffic-lr", "1e-3", "--weight-decay", "0", "--joint-heads", "4", "--update-groups", "1",
                "--select-per-airport", "1", "--continuations", "16"]
    start = _multi_settings().start
    assert multi_round.settings_from(parser.parse_args(required), start).failed_extra_draws == 0
    assert multi_round.settings_from(parser.parse_args(required + ["--failed-extra-draws", "4"]),
                                     start).failed_extra_draws == 4
    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    sampled, given = multi_round.sampled_round, []
    monkeypatch.setattr(multi_round, "sampled_round",
                        lambda *args, **kwargs: given.append(kwargs["failed_extra_draws"]) or sampled(*args, **kwargs))
    started = _stage_c(s, tmp_path, context)
    stage = multi_round.stage_d()
    for extra in (0, 2):
        settings = _multi_settings(start=started, continuations=3, failed_extra_draws=extra)
        model = stage.start(context, settings)[0].eval()
        windows, _ = stage.draw(context, settings, 0)
        (tmp_path / f"batch_{extra}").mkdir()
        record = stage.speak_batch(model, context, windows, [0], settings, 0, tmp_path / f"batch_{extra}", 0)
        assert given[-1] == extra
        assert ({"extra_windows", "failed_aircraft", "rescued_aircraft", "extra_outcomes"} <= record.keys()) \
            == bool(extra)


def test_d277_a_grpo_batch_records_the_wastes_sums_and_writes_the_tied_groups_only_with_a_weight(
        setup, tmp_path, monkeypatch):
    """D277 through stage D's batch speaker, on a batch's groups given their rewards and wastes: the record adds the
    tied groups whose wastes differ, their sentences and Σ|waste − mean| over them, at β_w 0 too; the groups file holds
    such a tied group besides only with β_w above 0; a tied group with a sentence not landed has no waste term."""
    from ts_transformer.campaign import grpo_round

    s = setup
    short_round(monkeypatch, s)
    context = _context(s)
    window = replace(s["windows"][0], span_s=1.0)
    monkeypatch.setattr(multi_round, "draw_windows", lambda context, settings, rng: ([window], {"drawn": {REAL_KIND: 1}}))
    sampled = grpo_round.sampled_round
    given = [([1.0, 1.0, 1.0], [0.0, 30.0, 60.0]), ([1.0, 0.0, 1.0], [0.0, None, 0.0]),
             ([0.0, 0.0, 0.0], [None, None, None]), ([1.0, 1.0, 1.0], [0.0, None, 60.0]),
             ([1.0, 1.0, 1.0], [5.0, 5.0, 5.0])]          # tied; informative; failed; tied, one not landed; equal wastes

    def crafted(*args, **kwargs):
        found = sampled(*args, **kwargs)
        (group,) = found.groups

        def made(rewards, wastes):
            first, *others = [replace(x, reward=r, reversals=0, waste_s=w)
                              for x, r, w in zip(group.sentences, rewards, wastes, strict=True)]
            return replace(group, first=first, continuations=tuple(others))

        return replace(found, groups=[made(*g) for g in given])

    monkeypatch.setattr(multi_round, "sampled_round", crafted)
    start = _stage_c(s, tmp_path, context)
    for weight in (0.0, 0.01):
        settings = _multi_settings(start=start, continuations=3, waste_weight=weight)
        stage = multi_round.stage_d()
        model = stage.start(context, settings)[0].eval()
        windows, _ = stage.draw(context, settings, 0)
        directory = tmp_path / f"batch_{weight}"
        directory.mkdir()
        record = stage.speak_batch(model, context, windows, [0], settings, 0, directory, 0)
        written = torch.load(directory / "groups_0.pt", weights_only=False)
        assert [[x.waste_s for x in g.sentences] for g in written] == (
            [given[0][1], given[1][1]] if weight else [given[1][1]])
        assert (record["waste_groups"], record["waste_sentences"]) == (1, 3)
        assert record["waste_deviation"] == pytest.approx(60.0) and record["reversal_groups"] == 0


def test_the_mask_contract_is_a_required_setting_of_both_stages_and_given_to_every_window_loop():
    """The mask contract (`mask_contract`, `vocabulary.masks.contracts`, the user 2026-11-21): a setting of stage C and
    of stage D that a record must hold, by name; a name no contract has is refused; a record before the contracts holds
    the mask groups ``masks`` and reads as their contract (`contracts.settings_record`), groups no record held refused;
    the command line names one, `DEFAULT_CONTRACT` by default; a context gives it to every window loop
    (`Context.loop_inputs`)."""
    for settings, of, read in ((_settings(), round_settings.Settings, round_loop.settings_of),
                               (_multi_settings(), MultiSettings, multi_settings_of)):
        assert settings.masks == DEFAULT_CONTRACT
        recorded = asdict(settings)
        assert recorded["mask_contract"] == DEFAULT_CONTRACT.name and "masks" not in recorded
        assert of(**recorded) == settings
        with pytest.raises(ValueError, match="no mask contract"):
            of(**{**recorded, "mask_contract": "approach-v99"})
        schema = MULTI_CAMPAIGN_SCHEMA if of is MultiSettings else "ts-post-campaign"
        before = {key: value for key, value in recorded.items() if key != "mask_contract"}
        groups = {"procedure": "final", "general": True, "go_around": True, "separation": True}
        old = {"schema": schema, "inputs": {"settings": {**before, "masks": groups}}}
        with pytest.raises(ValueError, match="angle column"):                  # before the contracts: refused by name
            read(old)
        with pytest.raises(TypeError, match="mask_contract"):
            of(**before)
    argv = ["--prior", "p", "--instructions", "i", "--executor", "e", "--windows", "w", "--rounds", "1", "--spans-s",
            "300", "--batch-rows", "1", "--seed", "2024", "--prior-lr", "1e-4", "--traffic-lr", "1e-3",
            "--update-groups", "1", "--windows-real", "1", "--windows-a", "0", "--windows-d", "0", "--windows-b", "0"]
    assert contract_given(_d_parser().parse_args(argv)) == DEFAULT_CONTRACT
    assert contract_given(_d_parser().parse_args(argv + ["--masks", V9_NO_SEPARATION.name])) == V9_NO_SEPARATION
    with pytest.raises(SystemExit):
        _d_parser().parse_args(argv + ["--masks", "final"])
    split = {"sentences": {}, "flights": {}, "faults": {}}
    masks = V9_FULL_NO_GO_AROUND_NO_SEPARATION
    context = SimpleNamespace(splits={"select": split}, geometries={}, finals={}, words=None, interval_s=4.0,
                              variant="full", edges_reference=None, device=torch.device("cpu"), masks=masks, winds=None,
                              recorded_losses="by_rules")
    assert round_settings.Context.loop_inputs(context, "select").masks == masks
