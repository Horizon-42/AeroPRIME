"""Stage C, C11: the Training export of the windows (post-training §8 C11, outline §6) — on A26's one-flight synthetic
artefact (the fixture of `test_window_loop`); every write root under tmp."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ts_transformer.campaign import round_loop, round_readout
from ts_transformer.campaign.round_loop import done_rounds, open_campaign, round_model, run_campaign
from ts_transformer.campaign.round_settings import KINDS
from ts_transformer.campaign import window_training_export as export
from ts_transformer.campaign.training_sets import SplitFlights
from ts_transformer.experiments.campaign_training_export import main as export_main
from labeller import training_files as stage_a_files
from vocabulary.words import HEADING, UNCHANGED
from ts_transformer.post import training_files as files
from traffic_windows.kind_names import INSERTED, INSERTED_SUFFIX, REAL
from ts_transformer.tests import test_start
from ts_transformer.tests.test_grpo_round import _ahead, _round
from ts_transformer.tests.test_round_loop import _context, _settings
from ts_transformer.tests.test_window_loop import CPU, DELTA, setup, window_setup  # noqa: F401
from ts_transformer.tests.support import WAITS_FOR_FRONTEND
from ts_transformer.campaign.training_procedure import PROCEDURE_FILE

#: The window set the frontend's readers and the backend's test read (`stage_c_fixture`).
FIXTURE_SET = "fixture-windows"
#: Where the frontend's readers find it (written by `test_the_frontend_fixtures_are_what_the_export_writes`).
FIXTURES = Path(__file__).resolve().parents[3] / "apps" / "frontend" / "src" / "data" / "__tests__" / "fixtures" / "stage_c"


#: A base model's run record as `prior.checkpoint.run_config` reads it: the parts a set's ``base`` block carries.
FIXTURE_RUN_CONFIG = {"model_config": {"d_model": 8, "layers": 1}, "train_config": {"learning_rate": 0.001, "seed": 1},
                      "parameters": 100}
#: The base block of a fixture campaign's set (`window_training_export.base_block`): no base model is on disk.
FIXTURE_BASE = {"prior": "fixture/p", "checkpointSha256": "0" * 64,
                "settings": {"model": FIXTURE_RUN_CONFIG["model_config"], "training": FIXTURE_RUN_CONFIG["train_config"],
                             "parameters": FIXTURE_RUN_CONFIG["parameters"]}}

def head_of(s):
    """The commanded flight's head as stage A's export gives it (`split_flights`), built here by stage A's functions:
    a synthetic flight has no harvest series, and its observed attitude is the no-airframe one (as stage B's test)."""
    from ts_transformer.autopilot import closed_loop
    from ts_transformer.autopilot import replay
    from ts_transformer.campaign import training_sets as stage_a
    from labeller.artefact import load_signals
    from labeller.read import read_flight

    words, geometry, stored = s["words"], s["geometry"], s["stored"]
    (signals,) = load_signals(s["directory"], "train")
    reading = read_flight(signals, geometry, words.spec, words)
    attitude = {"headingDeg": signals.track_deg,
                "pathAngleDeg": np.degrees(np.arctan2(signals.vertical_rate_mps, signals.ground_speed_mps)),
                "bankRightDeg": None, "attackDeg": None}
    head = stage_a.flight_head(signals, signals.dataset_id, "train", "vectored", "without go-around", "own", reading,
                               geometry, attitude, words)
    batch, missing = closed_loop.replay_batch(s["batch"], {0: stored}, words)
    assert not missing
    flown, (verdict,) = replay.fly_batch(batch, test_start._params(), words, device=CPU)
    assert stage_a.changed_flight(flown, 0, verdict, batch, stored, words.spec) is None
    spec_params = test_start._params()
    aero = batch.inputs(spec_params.start_rule, CPU, spec_params.airframe).aero_params[0].numpy()
    replayed = stage_a.replay_payload(flown, 0, verdict, batch, aero, words)
    head["closedLoop"]["4"] = stage_a.closed_loop_payload(stored, replayed, DELTA, geometry, words)
    return head


def _hae(s):
    return {c.ident: -33.0 for c in s["geometry"].candidates}


def test_a_window_s_sentence_its_end_and_its_traffic(setup):
    """The window lost at its first row flown (its own flight inserted 8 s ahead) and the real one, flown by the start
    model: the loss with its other aircraft, the judged outcome and crossing, the track and attitude on the 2 s rows
    from the first predicted step, and the traffic over the window."""
    s = setup
    context = _context(s)
    ahead, real = _ahead(s["windows"][0]), s["windows"][0]
    model = round_model(context, _settings(), s["directory"], None)
    ([lost], [judged]), (lost_end, judged_end), observed = export.fly_round(model, context, "train", [ahead, real],
                                                                            export.stage_c_flying(2, lambda place, member: export.member_numbers(1337, place, member)))
    assert np.array_equal(observed[1], s["stored"].rows.states[: len(observed[1])])     # no move: the stored rows
    assert lost["outcome"] == "lost_separation" and lost["crossing"] is None and lost["reward"] == 0.0
    # the window's loss: its two aircraft, the commanded one answering for it, and it costs W (D30's reward 0)
    (loss,) = lost_end["losses"]
    assert loss["aircraft"] == [real.commanded.key, real.commanded.key + INSERTED_SUFFIX]
    assert loss["answering"] == [real.commanded.key] and loss["costsW"] is True
    assert loss["step"] == s["stored"].rows.start + 1
    assert judged["outcome"] != "lost_separation" and judged_end["losses"] == []
    assert lost["silentFromRow"] is None and judged["silentFromRow"] is None   # stage C: its window ends at its loss
    for said in (lost, judged):
        track = said["track"]
        assert track["rows"] == len(track["eM"]) == len(track["heightMslM"]) == len(said["attitude"]["headingDeg"])
        assert said["rows"] == len(said["words"]) and said["flownFromRow"] == said["startRow"] * 2
        # each word's probability, "unchanged" too, in the distribution it was drawn from (no given row in stage C)
        probability = np.array(said["wordProbability"], dtype=float)
        assert probability.shape == np.shape(said["words"]) and ((probability > 0.0) & (probability <= 1.0)).all()
        # the envelopes of its words (D135), each judged from the flown row where it was heard: its said row × Δ / 2 s
        # (a heading class said, or a heading position alone, which the payload does not hold: a band at every class)
        bands = [band["row"] for band in said["envelopes"]["heading"]]
        heard = [t * 2 for t, row in enumerate(said["words"]) if row[HEADING] != UNCHANGED]
        assert bands and bands == sorted(set(bands)) and all(r % 2 == 0 for r in bands)
        assert set(heard) & set(range(bands[-1] + 1)) <= set(bands)
    # the lost window's track: the rows flown to the end of the row it ended in, its states there
    assert lost["track"]["rows"] == len(lost["words"]) * 2 + 1
    spy = []
    payload = export.sentence_payload
    try:
        export.sentence_payload = lambda loop, b, result, *a: (spy.append(result.states), payload(loop, b, result, *a))[1]
        export.fly_round(model, context, "train", [ahead], export.stage_c_flying(2, lambda place, member: export.member_numbers(1337, place, member)))
    finally:
        export.sentence_payload = payload
    flown_rows = spy[0][lost["flownFromRow"]:]
    assert len(flown_rows) == lost["track"]["rows"]
    assert np.allclose(lost["track"]["heightMslM"], flown_rows[:, 2], atol=0.051)
    (inserted,) = export.traffic_payload(ahead, ahead.commanded.end_s, _hae(s))
    assert inserted["role"] == "inserted" and inserted["shiftS"] == -8.0
    # clipped to the window's span from its row 0; the inserted record ends 8 s before the commanded one's
    assert inserted["tS"][0] == 0.0 and inserted["tS"][-1] == pytest.approx(ahead.commanded.end_s - 8.0 - ahead.row0_s)
    assert np.allclose(np.diff(inserted["tS"]), 2.0)
    assert len(inserted["tS"]) == len(inserted["latDeg"]) == len(inserted["heightMslM"])
    assert export.traffic_payload(real, real.commanded.end_s, _hae(s)) == []          # one flight: nobody else
    window = export.window_payload(ahead, [export.START], [[lost]], [lost_end], observed[0], _hae(s),
                                   s["words"].spec.step_s)
    # the window format of stages C and D (frontend §5.7): stage C's one commanded aircraft, at the window's row 0
    (aircraft,) = window["commanded"]
    assert window["kind"] == INSERTED and window["c"] is None and window["rounds"] == [{"round": export.START, **lost_end}]
    assert aircraft["datasetId"] == ahead.commanded.key and aircraft["joinS"] == 0.0 and aircraft["shiftS"] is None
    assert aircraft["rounds"] == [{"round": export.START, **lost}] and aircraft["movedStart"] is None
    assert aircraft["firstStepS"] == pytest.approx(ahead.first_step_s - ahead.row0_s)


def test_the_rounds_stand_side_by_side_and_a_foreign_checkpoint_is_refused(setup, tmp_path, monkeypatch):
    s = setup
    context = _context(s)
    settings = _settings(rounds=1, per_kind={**dict.fromkeys(KINDS, 0), REAL: 1})
    model, _ = round_loop.start_model(context, settings)
    (group,) = _round(s, model, [_ahead(s["windows"][0])]).groups
    rewarded = replace(group, continuations=(replace(group.continuations[0], reward=1.0), group.continuations[1]))
    monkeypatch.setattr(round_loop, "speak_round", lambda model, context, windows, settings, round_, directory, speakers, *, stage, launch: (
        torch.save([rewarded], directory / "groups_0.pt"), {"windows": 1})[1])
    monkeypatch.setattr(round_loop, "selection_readout", lambda *a, **k: {})
    campaign = tmp_path / "campaign"
    open_campaign(campaign, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {})
    run_campaign(campaign, settings, context)
    assert done_rounds(campaign) == 1
    ahead = _ahead(s["windows"][0])
    monkeypatch.setattr(export, "split_flights", lambda *a, **k: SplitFlights([head_of(s)], s["geometry"], []))
    built = export.window_set(
        context, "train", [ahead], [export.START, 0],
        lambda r: export.STAGE_C.model_of(context, settings, campaign, r), export.STAGE_C.flying(
            context, settings, export.STAGE_C.drawn_numbers(settings, 1337)),
        test_start._params(), _hae(s))
    flights, (window,) = built.flights, built.windows
    assert [r["round"] for r in window["rounds"]] == [export.START, 0] and flights[0]["haeMinusMslM"] == -33.0
    assert [r["round"] for r in window["commanded"][0]["rounds"]] == [export.START, 0]
    state = torch.load(campaign / "round_0" / "checkpoint.pt", weights_only=False)
    state["identity"]["seed"] = 7
    torch.save(state, campaign / "round_0" / "checkpoint.pt")
    with pytest.raises(ValueError, match="another base"):
        round_model(context, settings, campaign, 0)


def test_the_draw_of_each_airport_s_windows(setup):
    """Real windows drawn once with the seed; the kinds built from each, a kind it admits none of left out and counted
    (one flight: no A, no D)."""
    s = setup
    context = _context(s)
    windows, drawn = export.chosen_windows(context, "train", s["geometry"].code, 5, list(export.SET_KINDS), 1337)
    assert [w.kind for w in windows] == [REAL, "B"] and drawn["real"] == drawn["pool"] == 1
    assert drawn["leftOut"] == {INSERTED: 1, "D": 1}
    again, _ = export.chosen_windows(context, "train", s["geometry"].code, 5, list(export.SET_KINDS), 1337)
    assert [asdict(w.start_move) for w in again] == [asdict(w.start_move) for w in windows]


@WAITS_FOR_FRONTEND
def test_the_runner_writes_a_set_beside_the_other_indexes_and_refuses_what_it_cannot_trust(setup, tmp_path,
                                                                                            monkeypatch):
    s = setup
    context = _context(s)
    settings = _settings(rounds=1)
    campaign, root = tmp_path / "campaign", tmp_path / "airports"
    inputs = {"prior": "p", "instructions": str(s["directory"]), "executor": str(tmp_path / "executor"),
              "windows": str(tmp_path / "census"), "procedure_root": "c", "settings": asdict(settings), "smoke": True}
    open_campaign(campaign, inputs, {"head": "x", "dirty": False}, {})
    ahead = _ahead(s["windows"][0])
    monkeypatch.setattr(export, "open_closed_loop",
                        lambda *a: (test_start._params(), {"sha256": "fixture"}, s["words"]))
    monkeypatch.setattr(export, "base_block", lambda prior: FIXTURE_BASE)
    monkeypatch.setattr(export, "open_context", lambda *a, **k: context)
    monkeypatch.setattr(export, "chosen_windows", lambda *a, **k: ([ahead], {"pool": 1, "real": 1, "leftOut": {}}))
    monkeypatch.setattr(export, "split_flights", lambda *a, **k: SplitFlights([head_of(s)], s["geometry"], []))
    monkeypatch.setattr(export, "runway_hae_minus_msl_m", lambda ends, geometry: _hae(s))
    monkeypatch.setattr(export, "repo_relative", lambda path: f"fixture/{path.name}")
    monkeypatch.setattr(export, "git_state", lambda: {"head": "fixture", "dirty": False})
    argv = ["--campaign", str(campaign), "--rounds", "start", "--split", "train",
            "--name", "Fixture set", "--set-id", "one", "--root", str(root),
            "--per-airport", "1"]
    with pytest.raises(SystemExit):                                       # a smoke campaign gives only a smoke set
        export_main(argv)
    assert export_main([*argv, "--smoke"]) == 0
    code = s["geometry"].code
    training = root / code / "training"
    entry, sample = files.FILES.listed_set(training, code, "one")
    assert sample["schema"] == files.SAMPLE_SCHEMA and entry["windows"] == 1 and entry["flights"] == 1
    assert sample["model"]["rounds"] == [export.START] and sample["windows"][0]["traffic"][0]["role"] == "inserted"
    assert json.loads((training / files.INDEX_FILE).read_text())["schema"] == files.INDEX_SCHEMA
    assert "procedure" not in sample and (training / PROCEDURE_FILE).is_file()
    written = (training / PROCEDURE_FILE).read_text()
    (training / PROCEDURE_FILE).write_text(written.replace('"masks":', '"masks" :'))   # another procedure file
    snapshot = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="never overwritten"):
        export_main([*argv[:7], "two", *argv[8:], "--smoke"])
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == snapshot  # nothing written
    (training / PROCEDURE_FILE).write_text(written)
    with pytest.raises(ValueError, match="never overwritten"):
        export_main([*argv, "--smoke"])
    with pytest.raises(SystemExit):                                       # the val days: never from here
        export_main([*argv[:5], "val", *argv[6:], "--smoke"])


def stage_c_fixture(tmp_path, monkeypatch, *, texts=False, more=()):
    """A set of three windows of one synthetic flight (A26's artefact, `window_setup`) written by the export itself
    (`main`, into a tmp root): the real window, the window with its own flight inserted 8 s ahead (lost at its first row
    flown) and a window B (its start moved), each flown by the start model; the head as stage A's export gives it
    (`head_of`). The live roots are replaced as in the runner's test; the paths and times written are fixed names.
    Returns the window setup, the set's index and sample as read back, each window's unrounded states (in the set's
    order) and, with ``texts``, the files' texts."""
    from traffic_windows.kinds import moved_start_window

    s = window_setup(tmp_path, monkeypatch)
    context = _context(s)
    real = s["windows"][0]
    windows = [real, _ahead(real), moved_start_window(real, np.random.default_rng(1), turn_deg=15.0, height_m=300.0,
                                                       speed_scale=0.1)]
    campaign, root = tmp_path / "campaign", tmp_path / "airports"
    inputs = {"prior": "p", "instructions": str(s["directory"]), "executor": str(tmp_path / "executor"),
              "windows": str(tmp_path / "census"), "procedure_root": "c", "settings": asdict(_settings(rounds=1)),
              "smoke": True}
    open_campaign(campaign, inputs, {"head": "fixture", "dirty": False}, {})
    states = []
    payload = export.sentence_payload
    with monkeypatch.context() as patch:
        patch.setattr(export, "sentence_payload", lambda loop, b, result, *a: (
            states.append(result.states), payload(loop, b, result, *a))[1])
        patch.setattr(export, "open_closed_loop",
                      lambda *a: (test_start._params(), {"sha256": "fixture"}, s["words"]))
        patch.setattr(export, "base_block", lambda prior: FIXTURE_BASE)
        opened = {}
        patch.setattr(export, "open_context", lambda *a, **k: (opened.update(k), context)[1])
        patch.setattr(export, "chosen_windows", lambda *a, **k: (windows, {"pool": 1, "real": 1, "leftOut": {}}))
        patch.setattr(export, "split_flights", lambda *a, **k: SplitFlights([head_of(s)], s["geometry"], []))
        patch.setattr(export, "runway_hae_minus_msl_m", lambda ends, geometry: _hae(s))
        patch.setattr(export, "repo_relative", lambda path: f"fixture/{path.name}")
        patch.setattr(export, "git_state", lambda: {"head": "fixture", "dirty": False})
        patch.setattr(stage_a_files, "utc_now", lambda: "fixture")   # the one writer's
        assert export_main(["--campaign", str(campaign), "--rounds", "start", "--split", "train",
                            "--name", "Fixture set", "--set-id",
                            FIXTURE_SET, "--root", str(root), "--per-airport", "1",
                            "--smoke", *more]) == 0
    training = root / s["geometry"].code / "training"
    entry, sample = files.FILES.listed_set(training, s["geometry"].code, FIXTURE_SET)
    index = json.loads((training / files.INDEX_FILE).read_text(encoding="utf-8"))
    # the batches fly the windows by flight: put the states back in the set's order (each window its own batch here)
    out = {"setup": s, "root": root, "index": index, "sample": sample, "states": states, "opened": opened}
    if texts:
        out["texts"] = {name: (training / name).read_text(encoding="utf-8")
                        for name in (files.INDEX_FILE, f"{FIXTURE_SET}/{files.SAMPLE_FILE}", PROCEDURE_FILE)}
    return out


def listed_export(tmp_path, monkeypatch, listed, *more):
    """Stage C's export (`main`) of the synthetic flight's selection window (`_context`: its select days are its train
    days; one window) from the window list ``listed`` (`post.window_lists.WindowList`, written to a file), with the
    arguments ``more``; the stand-ins of `stage_c_fixture`. Returns the set's sample, the window setup, the context, the
    campaign's settings, and the model at its start."""
    from ts_transformer.post import window_lists

    s = window_setup(tmp_path, monkeypatch)
    context = _context(s)
    # a select seed that is not the draw's default, and the flight's window second among the airport's select windows
    # (its own flight inserted ahead first), so that a listed window flies with the numbers of the set's seed and its
    # place in the list, not with the readout's, or the test fails
    settings = _settings(rounds=1, select_seed=7)
    real = s["windows"][0]
    selection = [_ahead(real), real]
    campaign, root, path = tmp_path / "campaign", tmp_path / "airports", tmp_path / "list.json"
    with monkeypatch.context() as patch:
        patch.setattr(window_lists, "utc_now", lambda: "fixture")              # the list's sha256 is the fixture's
        window_lists.write_window_list(path, listed(s))
    open_campaign(campaign, {"prior": "p", "instructions": str(s["directory"]), "executor": str(tmp_path / "executor"),
                             "windows": str(tmp_path / "census"), "procedure_root": "c", "settings": asdict(settings),
                             "smoke": True}, {"head": "fixture", "dirty": False}, {})
    with monkeypatch.context() as patch:
        patch.setattr(export, "open_closed_loop",
                      lambda *a: (test_start._params(), {"sha256": "fixture"}, s["words"]))
        patch.setattr(export, "base_block", lambda prior: FIXTURE_BASE)
        patch.setattr(export, "open_context", lambda *a, **k: context)
        patch.setattr(export, "readout_pool", lambda *a: {s["geometry"].code: selection})
        patch.setattr(export, "split_flights", lambda *a, **k: SplitFlights([head_of(s)], s["geometry"], []))
        patch.setattr(export, "runway_hae_minus_msl_m", lambda ends, geometry: _hae(s))
        patch.setattr(export, "repo_relative", lambda path_: f"fixture/{path_.name}")
        patch.setattr(export, "git_state", lambda: {"head": "fixture", "dirty": False})
        patch.setattr(stage_a_files, "utc_now", lambda: "fixture")
        export_main(["--campaign", str(campaign), "--rounds", "start", "--split", "select",
                     "--name", "Fixture set", "--set-id", "listed",
                     "--root", str(root), "--windows", str(path),
                            "--smoke", *more])
    training = root / s["geometry"].code / "training"
    _, sample = files.FILES.listed_set(training, s["geometry"].code, "listed")
    texts = {name: (training / name).read_text(encoding="utf-8")
             for name in (files.INDEX_FILE, f"listed/{files.SAMPLE_FILE}", PROCEDURE_FILE)}
    return sample, s, context, settings, texts, selection


def _the_list(s, **changed):
    """A window list naming the synthetic flight's selection window at place 1 (its identity; `listed_export`'s
    selection), ``changed`` its fields."""
    from ts_transformer.post.window_lists import ListedWindow, WindowList

    (window,) = s["windows"]
    item = ListedWindow(1, s["geometry"].code, {"flight": window.commanded.key, "row0_s": window.row0_s,
                                                "kind": window.kind}, {"outcome": "lost_separation"})
    values = {"stage": "C", "split": "select", "selection": {"select_seed": 7, "per_airport": 1},
              "chose": "the select windows that lost separation in the fixture's read", "readouts": (), "windows": (item,)}
    return WindowList(**{**values, **changed})


@WAITS_FOR_FRONTEND
def test_a_listed_set_finds_each_window_by_its_identity_and_flies_it_with_the_seed_s_numbers(tmp_path, monkeypatch):
    """D176 (3), the user 2026-10-24: a set of a window list holds the list's windows, each found by its identity among
    the campaign's select windows whatever selection and place the list names (its place 1 among the selection 7, here
    the second of the pool), and flown with the numbers of ``--seed`` (default 1337) and its place in the list (0) — the
    sentence a readout of seed 1337 says for it at place 0 (`round_readout.read_batch`, the same model and window alone in
    its batch, so post-training §6.4's boundary does not enter) —; its cohort is the list's: path, sha256, sentence,
    counts, the seed and none not found."""
    from io_utils import file_sha256

    sample, s, context, settings, texts, selection = listed_export(tmp_path, monkeypatch, _the_list)
    (window,) = sample["windows"]
    said = window["commanded"][0]["rounds"][0]
    (read,) = round_readout.read_batch(round_model(context, settings, tmp_path / "campaign", None), context,
                                    [selection[1]], [0], replace(settings, select_seed=1337), "select")
    assert said["words"] == read.words.astype(int).tolist() and said["outcome"] == read.outcome
    # the probabilities its readout drew the words with, at their written digits
    assert np.allclose(np.array(said["wordProbability"], dtype=float), read.word_probability, rtol=1e-3, atol=0.0)
    assert sample["cohort"] == {"form": "listed", "split": "select", "list": "fixture/list.json",
                                "sha256": file_sha256(tmp_path / "list.json"),
                                "chose": "the select windows that lost separation in the fixture's read",
                                "listCount": 1, "seed": 1337, "windows": 1, "notFound": [],
                                "changedByExecutor": []}
    # written again, the frontend's fixture of a listed set (``AEROVIZ_WRITE_FIXTURES=1``)
    listed_fixtures = FIXTURES.parent / "stage_c_listed"
    if os.environ.get("AEROVIZ_WRITE_FIXTURES") == "1":
        for name, text in texts.items():
            (listed_fixtures / name).parent.mkdir(parents=True, exist_ok=True)
            (listed_fixtures / name).write_text(text, encoding="utf-8")
    for name, text in texts.items():
        assert (listed_fixtures / name).read_text(encoding="utf-8") == text, (
            f"{listed_fixtures / name} is not what the export writes now: AEROVIZ_WRITE_FIXTURES=1 writes it again")


def _not_found(s):
    """The fixture's list read from another selection (seed 1337) with its window at place 0 — where the campaign's pool
    holds the window ahead, kind A, of the same flight —, and a second window that no select window of the campaign is
    (another start time)."""
    (item,) = _the_list(s).windows
    return _the_list(s, selection={"select_seed": 1337, "per_airport": 1},
                     windows=(replace(item, place=0), replace(item, place=2, identity={**item.identity, "row0_s": 0.0})))


@WAITS_FOR_FRONTEND
def test_a_listed_window_not_among_the_campaign_s_select_windows_is_left_out_and_named(tmp_path, monkeypatch, capsys):
    """D176 (3), the user 2026-10-24: a list of another selection is taken, its window found by identity, not at the
    place it names (there the pool holds the window ahead); a listed window that is none of the campaign's select windows
    is left out of the set and named in its cohort (``notFound``, by identity) and in the run's output; ``--seed`` is the
    cohort's."""
    sample, s, *_ = listed_export(tmp_path, monkeypatch, _not_found, "--seed", "7")
    (_, missing) = _not_found(s).windows
    (window,) = sample["windows"]
    assert window["kind"] == "real" and window["moved"] == []
    assert (sample["cohort"]["listCount"], sample["cohort"]["seed"]) == (2, 7)
    assert sample["cohort"]["notFound"] == [dict(missing.identity)]
    assert "1 found among the campaign's select windows, 1 not found" in capsys.readouterr().out


@pytest.mark.parametrize("listed, more, says", [
    (lambda s: _the_list(s, stage="D", selection={"select_seed": 7, "per_airport": 1, "spans_s": [300.0]},
                         windows=(replace(_the_list(s).windows[0], identity={
                             "flight": s["windows"][0].commanded.key, "row0_s": s["windows"][0].row0_s,
                             "span_s": 300.0}),)), (), "of stage D"),
    (lambda s: _the_list(s, windows=(replace(_the_list(s).windows[0], airport="KYYY"),)), (), "no window of the list"),
    (lambda s: _the_list(s, windows=(replace(_the_list(s).windows[0], identity={
        **_the_list(s).windows[0].identity, "flight": "KXXX:another"}),)), (), "no window of the list"),
    (_the_list, ("--split", "train"), "the set is of train windows"),
    (_the_list, ("--per-airport", "2"), "refused with --per-airport"),
    (_the_list, ("--kinds", "real"), "refused with --kinds"),
    (_the_list, ("--airports", "KXXX"), "refused with --airports"),
])
def test_a_window_list_is_refused_by_name(tmp_path, monkeypatch, capsys, listed, more, says):
    """D176 (3): a list of another stage or split, a list none of whose windows is among the campaign's select windows
    (another airport, another flight), and a
    list given with the draw's arguments or --airports (a listed set's airports are the list's), each refused by name
    before anything is written."""
    with pytest.raises(SystemExit):
        listed_export(tmp_path, monkeypatch, listed, *more)
    assert says in capsys.readouterr().err


@WAITS_FOR_FRONTEND
def test_a_drawn_set_says_its_cohort_is_drawn(tmp_path, monkeypatch):
    """Frontend §5.7 (D176): a drawn set's cohort is the form ``drawn`` with the draw's fields, as before."""
    cohort = stage_c_fixture(tmp_path, monkeypatch)["sample"]["cohort"]
    assert cohort["form"] == "drawn" and (cohort["perAirport"], cohort["seed"], cohort["kinds"]) == (1, 1337, ["real"])


@WAITS_FOR_FRONTEND
def test_the_models_speak_under_the_campaign_s_mask_contract_or_the_one_asked(tmp_path, monkeypatch):
    """The mask option (the user, 2026-11-14 / 11-21): the set's models speak under the contract asked in place of the
    campaign's; the set's model names it (``procedureMasks``), its settings still name the one the campaign trained
    under."""
    from vocabulary.masks.contracts import DEFAULT_CONTRACT, spoken_contract
    from ts_transformer.tests.support import V9_NO_SEPARATION

    own = stage_c_fixture(tmp_path / "own", monkeypatch)
    asked = stage_c_fixture(tmp_path / "asked", monkeypatch, more=("--masks", V9_NO_SEPARATION.name))
    assert own["opened"]["masks"] == DEFAULT_CONTRACT and own["sample"]["model"]["procedureMasks"] == DEFAULT_CONTRACT.name
    assert asked["opened"]["masks"] == V9_NO_SEPARATION and spoken_contract(asked["sample"]["model"]) == V9_NO_SEPARATION
    assert "masks" not in asked["sample"]["model"]
    assert asked["sample"]["model"]["settings"]["mask_contract"] == DEFAULT_CONTRACT.name


@WAITS_FOR_FRONTEND
def test_the_frontend_fixtures_are_what_the_export_writes(tmp_path, monkeypatch):
    """The fixture the frontend's readers are tested on is the export's own output today, the files its writers write (the
    sample by the export, the index by `TrainingFiles.write_set`); a change of the export moves it, and this test says so
    until it is written again (``AEROVIZ_WRITE_FIXTURES=1``)."""
    texts = stage_c_fixture(tmp_path, monkeypatch, texts=True)["texts"]
    sample, procedure = json.loads(texts[f"{FIXTURE_SET}/{files.SAMPLE_FILE}"]), json.loads(texts[PROCEDURE_FILE])
    assert "procedure" not in sample and procedure["airport"] == sample["airport"]          # the airport's file instead
    assert procedure["candidates"] == [c["ident"] for c in sample["candidates"]]
    if os.environ.get("AEROVIZ_WRITE_FIXTURES") == "1":
        for name, text in texts.items():
            (FIXTURES / name).parent.mkdir(parents=True, exist_ok=True)
            (FIXTURES / name).write_text(text, encoding="utf-8")
    for name, text in texts.items():
        assert (FIXTURES / name).read_text(encoding="utf-8") == text, (
            f"{FIXTURES / name} is not what the export writes now: AEROVIZ_WRITE_FIXTURES=1 writes it again")


def test_a_loss_two_commanded_aircraft_answer_is_written_once_with_both(setup):
    """`round_end_payload`: two commanded aircraft that answer the same loss (one step, one pair) give one loss, both
    answering, reading a fault when either one's other aircraft read one; another step of the pair is another loss."""
    from types import SimpleNamespace

    s = setup
    (window,) = s["windows"]
    loss = SimpleNamespace(kind="radar_or_vertical", relation="same", required_m=5556.0, distance_m=3000.0,
                           vertical_m=50.0, wake_known=True)

    def end(other, step, fault):
        return SimpleNamespace(loss=loss, loss_step=step, other=other, loss_reads_fault=fault, faulty_steps=0)

    written = export.round_end_payload([end("b", 9, False), end("a", 9, True), end("a", 12, False)], ["a", "b", "c"],
                                       window)
    first, second = written["losses"]
    assert first["aircraft"] == ["a", "b"] and first["answering"] == ["a", "b"] and first["readsFault"] is True
    assert second["step"] == 12 and second["answering"] == ["c"]


#: The set of §8 F3's fixture: stage C's export on a synthetic window of two commanded aircraft.
TWO_SET = "fixture-windows-two"


def stage_c_two_fixture(tmp_path, monkeypatch):
    """Stage C's export (`main`) on a synthetic window of two commanded aircraft (post-training §9
    items 1, 3, 8; `test_post_window_multi._multi`'s window: the anchor and a copy of it under its own key joining 8
    steps behind it, on the same path), flown by the start model under stage C's loop and rule of who answers — the
    anchor answers its loss with the copy and is silent from there, flying on; the files as `stage_c_fixture` writes
    them (the copy's head is the anchor's under the copy's key). Returns the texts of the set's index and sample."""
    from dataclasses import fields

    from ts_transformer.tests.test_post_window_multi import _multi

    s = window_setup(tmp_path, monkeypatch)
    context = _context(s)
    window, loop_of = _multi(s, joins=(0, 8))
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
    head = head_of(s)
    campaign, root = tmp_path / "campaign", tmp_path / "airports_two"
    inputs = {"prior": "p", "instructions": str(s["directory"]), "executor": str(tmp_path / "executor"),
              "windows": str(tmp_path / "census"), "procedure_root": "c", "settings": asdict(_settings(rounds=1)),
              "smoke": True}
    open_campaign(campaign, inputs, {"head": "fixture", "dirty": False}, {})
    with monkeypatch.context() as patch:
        patch.setattr(export, "open_closed_loop",
                      lambda *a: (test_start._params(), {"sha256": "fixture"}, s["words"]))
        patch.setattr(export, "base_block", lambda prior: FIXTURE_BASE)
        patch.setattr(export, "open_context", lambda *a, **k: two)
        patch.setattr(export, "chosen_windows", lambda *a, **k: ([window], {"pool": 1, "real": 1, "leftOut": {}}))
        patch.setattr(export, "split_flights", lambda *a, **k: SplitFlights([{**head, "datasetId": key} for key in keys],
                                                                             s["geometry"], []))
        patch.setattr(export, "runway_hae_minus_msl_m", lambda ends, geometry: _hae(s))
        patch.setattr(export, "repo_relative", lambda path: f"fixture/{path.name}")
        patch.setattr(export, "git_state", lambda: {"head": "fixture", "dirty": False})
        patch.setattr(stage_a_files, "utc_now", lambda: "fixture")
        assert export_main(["--campaign", str(campaign), "--rounds", "start", "--split", "train",
                            "--name", "Fixture set", "--set-id",
                            TWO_SET, "--root", str(root), "--per-airport", "1",
                            "--smoke"]) == 0
    training = root / s["geometry"].code / "training"
    return {name: (training / name).read_text(encoding="utf-8")
            for name in (files.INDEX_FILE, f"{TWO_SET}/{files.SAMPLE_FILE}")}


def test_a_taken_over_aircraft_is_listed_first_and_the_window_times_are_from_its_row_0(tmp_path, monkeypatch):
    """A window whose second commanded aircraft is taken over (D232: its row 0 8 steps before the anchor's): the set
    lists it first, at the window's row 0 (`step0_s`, the frontend reader's rule: the first one joins at 0), the anchor
    32 s later, each first predicted step on the window's clock."""
    from ts_transformer.tests.test_post_window_multi import NO_MOVE, _multi

    s = window_setup(tmp_path, monkeypatch)
    window, _ = _multi(s, joins=(0, -8))
    rows = {"track": {"eM": [0.0, 0.0]}}
    payload = export.window_payload(window, [export.START], [[{**rows, "who": "anchor"}, {**rows, "who": "taken"}]],
                                    [{}], s["moved_loop"](NO_MOVE)[2][0], _hae(s), s["words"].spec.step_s)
    taken, anchor = payload["commanded"]
    assert taken["rounds"][0]["who"] == "taken" and anchor["rounds"][0]["who"] == "anchor"
    assert (taken["datasetId"], anchor["datasetId"]) == (window.commanded_all[1].key, window.commanded.key)
    assert [taken["joinS"], anchor["joinS"]] == [0.0, 8 * DELTA]
    assert anchor["firstStepS"] - anchor["joinS"] == taken["firstStepS"] - taken["joinS"]
    assert taken["firstStepS"] == pytest.approx(window.commanded_all[1].first_step_s - window.step0_s)
    assert window.step0_s == pytest.approx(window.row0_s - 8 * DELTA)


def test_a_window_s_traffic_is_on_its_clock_from_its_first_aircraft_s_row_0(tmp_path, monkeypatch):
    """The traffic of a window whose row 0 (`step0_s`) is 32 s before the anchor's (`row0_s`, an aircraft taken over):
    its rows from the window's row 0 on, its times and landing from there."""
    from types import SimpleNamespace

    s = window_setup(tmp_path, monkeypatch)
    geometry = s["geometry"]
    flight = SimpleNamespace(key="other", start_s=1000.0, step_s=2.0, e_m=np.zeros(40), n_m=np.zeros(40),
                             height_m=np.full(40, 500.0), runway_index=0, category="M", landing_s=1078.0,
                             kind="arrival", departure_runway=None)
    window = SimpleNamespace(step0_s=1010.0, row0_s=1042.0, moved=(), commanded_all=(),
                             scene=SimpleNamespace(geometry=geometry, between=lambda start, end: [flight]))
    (traffic,) = export.traffic_payload(window, 1060.0, _hae(s))
    assert traffic["tS"][0] == 0.0 and traffic["tS"][-1] == 50.0 and len(traffic["eM"]) == 26
    assert traffic["landingS"] == 68.0 and traffic["kind"] == "arrival"


def test_a_recorded_departure_is_written_with_its_kind_and_departure_runway_and_an_other_track_is_refused(
        tmp_path, monkeypatch):
    """The traffic of a campaign at the level ``departures`` (the user, 2026-11-22): a recorded departure is written
    with its kind, its departure runway (no candidate needed) and that runway's HAE − MSL, and no landing; an arrival
    with its kind and landing runway; an ``other`` track is refused by name (the level ``all`` is not drawn)."""
    from types import SimpleNamespace

    s = window_setup(tmp_path, monkeypatch)
    geometry = s["geometry"]
    common = dict(start_s=1000.0, step_s=2.0, e_m=np.zeros(10), n_m=np.zeros(10), height_m=np.full(10, 300.0))
    arrival = SimpleNamespace(key="arr", runway_index=0, category="M", landing_s=1030.0, kind="arrival",
                              departure_runway=None, **common)
    departure = SimpleNamespace(key="KXXX:dep_D14", runway_index=-1, category=None, landing_s=float("nan"),
                                kind="departure", departure_runway="14", **common)
    other = SimpleNamespace(key="KXXX:over_X", runway_index=-1, category=None, landing_s=float("nan"), kind="other",
                            departure_runway=None, **common)
    hae = {**_hae(s), "14": -31.5}
    window = lambda flights: SimpleNamespace(step0_s=1000.0, row0_s=1000.0, moved=(), commanded_all=(), scene=SimpleNamespace(
        geometry=geometry, between=lambda start, end: flights))
    landed, departed = export.traffic_payload(window([arrival, departure]), 1018.0, hae)
    assert (landed["kind"], landed["runway"], landed["landingS"]) == ("arrival", geometry.candidates[0].ident, 30.0)
    assert departed["kind"] == "departure" and departed["role"] == "recorded" and departed["shiftS"] is None
    assert (departed["runway"], departed["haeMinusMslM"], departed["landingS"]) == ("14", -31.5, None)
    assert departed["heightMslM"] == [300.0] * 10 and departed["category"] is None
    with pytest.raises(ValueError, match=r"KXXX:over_X: the Training view draws the recorded kinds \('arrival', 'departure'\) only, not a other"):
        export.traffic_payload(window([other]), 1018.0, hae)


@WAITS_FOR_FRONTEND
def test_a_window_of_two_commanded_aircraft_is_written_with_both_its_silence_and_its_loss_by_pair(tmp_path, monkeypatch):
    """The two-aircraft window as the set holds it (frontend §5.7): both commanded aircraft in the order they join
    (the copy 8 steps, 32 s, after the window's row 0), each with its own sentence; the anchor answers its loss with
    the copy, so it is silent from that loss's row and flies on (outcome lost separation, reward 0), and the loss is
    written once, the anchor answering; the copy is no traffic; written again it is the frontend's fixture
    (`AEROVIZ_WRITE_FIXTURES=1`)."""
    texts = stage_c_two_fixture(tmp_path, monkeypatch)
    sample = json.loads(texts[f"{TWO_SET}/{files.SAMPLE_FILE}"])
    (window,) = sample["windows"]
    anchor, copy = window["commanded"]
    assert [anchor["joinS"], copy["joinS"]] == [0.0, 8 * DELTA] and copy["firstStepS"] - anchor["firstStepS"] == 8 * DELTA
    assert copy["datasetId"] not in {t["key"] for t in window["traffic"]}
    (said,) = anchor["rounds"]
    (end,) = window["rounds"]
    answered = [loss for loss in end["losses"] if anchor["datasetId"] in loss["answering"]]
    assert len(answered) == 1 and set(answered[0]["aircraft"]) == {anchor["datasetId"], copy["datasetId"]}
    assert said["reward"] == 0.0 and said["silentFromRow"] is not None and said["silentFromRow"] < said["rows"]


START_FIXTURE = "start_from_round.json"


def test_the_frontend_fixture_of_a_start_from_a_round_is_what_post_train_writes(tmp_path, monkeypatch):
    """The setting of a start from another campaign's round (`Settings.start`, D162) as `round_loop.start_of` writes it
    — the value the export copies into a set's ``model.settings.start``: the frontend's reader is tested on it (frontend
    §4.3), so a change of its keys moves this fixture (``AEROVIZ_WRITE_FIXTURES=1`` writes it again). The source is a
    smoke campaign with round 0 done (a checkpoint of fixed bytes: `start_of` only names and hashes it)."""
    source = tmp_path / "post_source_fixture"
    open_campaign(source, {"settings": asdict(_settings(rounds=1)), "smoke": True}, {"head": "fixture", "dirty": False}, {})
    (source / "round_0").mkdir()
    (source / "round_0" / "checkpoint.pt").write_bytes(b"the fixture's round 0")
    monkeypatch.setattr(round_loop, "repo_relative", lambda path: f"fixture/{path.name}")
    text = json.dumps({"start": round_loop.start_of(source, 0, formal=False)}, indent=2) + "\n"
    if os.environ.get("AEROVIZ_WRITE_FIXTURES") == "1":
        (FIXTURES / START_FIXTURE).write_text(text, encoding="utf-8")
    assert (FIXTURES / START_FIXTURE).read_text(encoding="utf-8") == text, (
        f"{FIXTURES / START_FIXTURE} is not what round_loop.start_of writes now: AEROVIZ_WRITE_FIXTURES=1 writes it again")


def test_a_taken_over_aircraft_is_flown_from_the_end_of_its_given_rows(monkeypatch):
    """D232: the executor flies a taken-over aircraft from the end of its K given rows, so its flown block starts there
    (``flownFromRow``), halted by its window (silent, its loss answered) it ends at its last row counted from there, and
    the judge hears the words the executor heard (`Spoken.sentences`): its sentence from that start, without the given
    rows, its first step written over the words in force after them (an angle in force there is not said again)."""
    from types import SimpleNamespace as Stand

    seen = {}

    def flown_sentence(flown, j, geometry, reference, said, *args, outcome, end_cycle, last_cycle, crossing, flown_wind):
        seen.update(end_cycle=end_cycle, last_cycle=last_cycle, said=said)
        return {}

    monkeypatch.setattr(export, "flown_sentence", flown_sentence)
    monkeypatch.setattr(export, "events", lambda *args: [])
    start, every, given, row_cycles, flown_rows = 4, 2, 3, 2, 10
    heard = np.arange(2 * 7 * 5).reshape(2, 7, 5)                   # the executor's record: 2 flights, 7 steps
    closed = Stand(geometries=[None], interval_s=4.0, row_cycles=row_cycles, join_ticks=np.array([0]), winds=None,
                   spoken=Stand(sentences=lambda: heard, positions=lambda: np.full(heard.shape, np.nan)))
    loop = Stand(speaking=Stand(loop=closed, start=start, ended=np.array([True])), every=every)
    probability = np.full((given + 5, 5), 0.5)
    probability[:given] = np.nan                                  # given rows: no distribution was drawn
    result = Stand(outcome="lost_separation", states=np.zeros(((start + given) * every + flown_rows + 1, 6)),
                   words=np.zeros((given + 5, 5), dtype=np.int64), word_probability=probability, given=given,
                   go_arounds=0, reward=0.0, loss_step=None, speed_mask_rows=0)
    payload = export.sentence_payload(loop, 0, result, 7, None, np.zeros((1, 6)), None, None)
    assert payload["flownFromRow"] == (start + given) * every
    said = seen.pop("said")
    assert seen == {"end_cycle": flown_rows * row_cycles, "last_cycle": flown_rows * row_cycles}
    assert np.array_equal(said, heard[0, :5])                        # its own 5 steps, from its start


def test_a_window_whose_commanded_flight_today_s_executor_flies_otherwise_is_left_out_and_named(monkeypatch):
    """D305: a window holding a commanded flight that today's executor flies otherwise than its stored closed-loop
    sentence (`split_flights`' ``changed``) is left out before any round flies; the windows kept fly with the numbers of
    their own place among the windows given, and only their flights' heads are written."""
    from types import SimpleNamespace as Stand

    from ts_transformer.campaign.training_sets import ChangedFlight

    windows = [Stand(commanded_all=[Stand(key=k) for k in keys]) for keys in (["a"], ["b", "c"], ["d"])]
    changed = ChangedFlight("c", 4.0, 0.3, "landed", "landed")
    monkeypatch.setattr(export, "split_flights", lambda *a, **k: SplitFlights(
        [{"datasetId": i, "runway": "05L"} for i in ("a", "b", "d")], "geometry", [changed]))
    flown_with = []

    def fly_round(model, context, split, flying_windows, flying):
        flown_with.append(([w.commanded_all[0].key for w in flying_windows],
                           [flying.numbers(k, 0) for k in range(len(flying_windows))]))
        return [[{}] for _ in flying_windows], [{} for _ in flying_windows], [None for _ in flying_windows]

    monkeypatch.setattr(export, "fly_round", fly_round)
    monkeypatch.setattr(export, "window_payload", lambda w, *a: w.commanded_all[0].key)
    context = Stand(instructions=None, interval_s=4.0, words=Stand(spec=Stand(step_s=2.0)), device=None)
    flying = export.Flying(batches=None, numbers=lambda place, member: place, options={}, end=None)
    built = export.window_set(context, "select", windows, [0], lambda r: None, flying, None, {"05L": -33.0})
    assert built.kept == [0, 2] and built.windows == ["a", "d"] and built.changed == [changed]
    assert flown_with == [(["a", "d"], [0, 2])]                       # each window its own place's numbers
    assert [head["datasetId"] for head in built.flights] == ["a", "d"]


def test_a_sets_model_says_how_its_campaign_its_start_and_its_base_trained(tmp_path):
    """`model_training` (frontend AV64): the campaign's settings as its stage reads them and its loss (stage C: the
    constant KL weight; stage D: its setting), the start's campaign by its own record (null: from the base), the base
    model by its checkpoint's sha256 and its run's settings; a campaign of another format is refused by name."""
    from ts_transformer.experiments.campaign_training_export import STAGES
    from ts_transformer.post.loss import CLIP, KL_WEIGHT
    from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA
    from ts_transformer.prior.checkpoint import trained_settings
    from ts_transformer.tests.test_campaign_train_stage_d import _multi_settings
    from io_utils import file_sha256

    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "config.json").write_text(json.dumps({**FIXTURE_RUN_CONFIG, "other": 1}), encoding="utf-8")
    (prior / "checkpoint.pt").write_bytes(b"weights")
    c_dir = tmp_path / "c_campaign"
    c_dir.mkdir()
    c_record = {"schema": export.STAGE_C.campaign_schema, "inputs": {"settings": asdict(_settings())}}
    (c_dir / "campaign.json").write_text(json.dumps(c_record), encoding="utf-8")
    d_record = {"schema": MULTI_CAMPAIGN_SCHEMA, "inputs": {"settings": asdict(_multi_settings(
        kl_weight=0.001, start={"campaign": str(c_dir), "round": 3, "checkpoint_sha256": "0" * 64}))}}

    base = {"prior": str(prior), "checkpointSha256": file_sha256(prior / "checkpoint.pt"),
            "settings": trained_settings(FIXTURE_RUN_CONFIG)}
    c_model = export.model_training(c_record, prior, STAGES)
    shown = asdict(_settings())                                   # the level of recorded traffic with them
    assert c_model == {"settings": shown, "loss": {"clip": CLIP, "kl_weight": KL_WEIGHT},
                       "startCampaign": None, "base": base}
    d_model = export.model_training(d_record, prior, STAGES)
    assert d_model["loss"] == {"clip": CLIP, "kl_weight": 0.001} and d_model["base"] == base
    assert d_model["startCampaign"] == {"campaign": str(c_dir), "stage": "C", "settings": shown,
                                        "loss": {"clip": CLIP, "kl_weight": KL_WEIGHT}}
    with pytest.raises(ValueError, match="a other-v1 campaign"):
        export.model_training({**c_record, "schema": "other-v1"}, prior, STAGES)
    level = lambda name: {**c_record, "inputs": {"settings": {**c_record["inputs"]["settings"], "recorded_traffic": {
        "level": name, "artefact": "fixture/recorded_traffic"}}}}
    # departures are drawn (the user, 2026-11-22), with the level in the settings; `all` is refused by name
    departures = export.model_training(level("departures"), prior, STAGES)
    assert departures["settings"]["recorded_traffic"] == {"level": "departures", "artefact": "fixture/recorded_traffic",
                                                          "judge": "ifr-departures-v1"}     # a record before the field
    with pytest.raises(SystemExit, match="recorded_traffic 'all' is not built for it"):
        export.model_training(level("all"), prior, STAGES)
