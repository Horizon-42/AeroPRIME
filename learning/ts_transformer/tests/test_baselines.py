"""The position-only baselines (`baselines/`): what they read, how scenes are cut, how each model treats the other
aircraft of a scene, and how a model is rolled from a flight's start."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from scenes.day_split import SealedDay, pinned_day_split
from ts_transformer.baselines.batches import SceneBatcher
from ts_transformer.baselines.config import BaselineConfig
from ts_transformer.baselines.models import build_model
from ts_transformer.baselines.frame import POSITION_SCALE_M, decode, encode, to_runway
from ts_transformer.baselines.rollout import Subject, Traffic, roll
from ts_transformer.baselines.scenes import build_scenes
from ts_transformer.baselines.tracks import TEST_OPENING, PositionTracks, data_identity, load_tracks, same_data
from ts_transformer.baselines.training import (
    SplitData, fit, load_checkpoint, masked_mse, save_checkpoint, select_loss,
)
from vocabulary.signals import ROW_FIELDS
from labeller.signals import SIGNALS_SCHEMA

STEP = 2.0
T0 = 1_780_000_000   # an even UTC second
SMALL = dict(history_rows=6, future_rows=4, train_anchor_stride_s=4.0, d_model=16, n_heads=2, e_layers=1, d_ff=32,
             dropout=0.0, patch_len=4, patch_stride=2, decoder_widths=(16, 8), batch_scenes=8)


#: A runway for every synthetic flight (`tracks.RUNWAY_FIELDS`): threshold at the frame's origin, course 090°, 10 m MSL.
RUNWAY_090 = (0.0, 0.0, 90.0, 10.0)
#: The artefact fixture's runway table: its one runway "05".
RUNWAYS = {("KAAA", "05"): (500.0, -300.0, 50.0, 12.0)}


def _line(rows: int, start: tuple[float, float, float], velocity: tuple[float, float, float]) -> np.ndarray:
    return np.asarray(start) + np.arange(rows)[:, None] * STEP * np.asarray(velocity)


def _tracks() -> PositionTracks:
    """Two KAAA flights that share 20 s of rows, one KBBB flight at the same time, one KAAA flight too short for a
    window (4 rows)."""
    return PositionTracks.from_flights([
        ("KAAA:a", "KAAA", T0, _line(14, (-9000.0, 0.0, 900.0), (70.0, 0.0, -3.0)), RUNWAY_090),
        ("KAAA:b", "KAAA", T0 + 8, _line(12, (0.0, -8000.0, 1200.0), (0.0, 65.0, -2.0)), (200.0, 0.0, 0.0, 10.0)),
        ("KBBB:c", "KBBB", T0, _line(14, (5000.0, 5000.0, 700.0), (-50.0, -50.0, -1.0)), (0.0, 0.0, 225.0, 30.0)),
        ("KAAA:d", "KAAA", T0 + 10, _line(4, (3000.0, 3000.0, 500.0), (10.0, 0.0, 0.0)), RUNWAY_090),
    ], STEP)


def _config(model: str, **changes) -> BaselineConfig:
    return BaselineConfig(model=model, **{**SMALL, **changes})


# ── reading the artefact ────────────────────────────────────────────────────

def _write_artefact(directory: Path, landing_days: dict[str, list[str]],
                    rows: int | tuple[int, ...] = 10, *, test_opening: bool = False) -> dict[str, np.ndarray]:
    """An artefact with one flight per listed day in each split, of ``rows`` rows each (or the i-th flight of a split
    ``rows[i]``). Its npz holds the frame arrays and the positions only: a read of a fitted column (track, ground speed,
    vertical rate) raises ``KeyError``."""
    records = {}
    positions = {}
    for split, days in landing_days.items():
        flights, arrays, lines = [], {name: [] for name in ("time_s", "e_m", "n_m", "altitude_m")}, []
        for i, day in enumerate(days):
            flights.append({"dataset_id": f"KAAA:{split}{i}", "airport": "KAAA", "runway": "05", "typecode": "B738",
                            "entry_time_utc": f"{day}T12:00:{2 * i:02d}.000Z", "landing_time_utc": f"{day}T12:10:00Z"})
            n = rows if isinstance(rows, int) else rows[i]
            line = _line(n, (1000.0 * i, 0.0, 800.0), (60.0, 5.0 * i, -2.0))
            lines.append(line)
            arrays["time_s"].append(np.arange(n) * STEP)
            for column, name in enumerate(("e_m", "n_m", "altitude_m")):
                arrays[name].append(line[:, column])
        np.savez_compressed(directory / f"signals_{split}.npz",
                            offsets=np.concatenate(([0], np.cumsum([len(line) for line in lines]))),
                            **{name: np.concatenate(values) for name, values in arrays.items()})
        records[split] = {"flights": flights}
        positions[split] = np.concatenate(lines)
    opening = {TEST_OPENING: {"source": "the development artefact"}} if test_opening else {}
    (directory / "signals.json").write_text(json.dumps({
        "schema": SIGNALS_SCHEMA, "day_split": pinned_day_split().to_dict(), "splits": records, **opening}))
    return positions


def test_load_tracks_reads_positions_only(tmp_path):
    train_day = pinned_day_split().days["train"][0]
    expected = _write_artefact(tmp_path, {"train": [train_day, train_day]})["train"]
    assert set(ROW_FIELDS) - {"time_s", "e_m", "n_m", "altitude_m"} == {
        "track_deg", "ground_speed_mps", "vertical_rate_mps"}                 # the fitted columns, absent here
    tracks = load_tracks(tmp_path, "train", STEP, [0, 1], RUNWAYS)
    np.testing.assert_allclose(tracks.positions, expected, rtol=1e-6)
    assert tracks.first_row_utc_s[1] - tracks.first_row_utc_s[0] == 2


def test_load_tracks_keeps_only_the_flights_given(tmp_path):
    """The baselines read the two-tier model's labelled flights only: the others are absent, not context."""
    day = pinned_day_split().days["train"][0]
    expected = _write_artefact(tmp_path, {"train": [day, day, day]}, rows=(10, 7, 12))["train"]
    every = load_tracks(tmp_path, "train", STEP, [0, 1, 2], RUNWAYS)
    tracks = load_tracks(tmp_path, "train", STEP, [0, 2], RUNWAYS)
    assert tracks.dataset_ids == ("KAAA:train0", "KAAA:train2")
    assert list(tracks.offsets) == [0, 10, 22]
    assert list(tracks.first_row_utc_s) == [every.first_row_utc_s[0], every.first_row_utc_s[2]]
    np.testing.assert_allclose(tracks.positions, np.concatenate((expected[:10], expected[17:])), rtol=1e-6)
    for flights in ([2, 0], [0, 0], [3], []):
        with pytest.raises(ValueError, match="ascending, each once"):
            load_tracks(tmp_path, "train", STEP, flights, RUNWAYS)


def test_the_data_identity_binds_the_sentences_that_decide_the_flights_kept(tmp_path):
    day = pinned_day_split().days["train"][0]
    _write_artefact(tmp_path, {"train": [day, day]})
    (tmp_path / "sentences_train.npz").write_bytes(b"labelled flights 0 and 1")
    identity = data_identity(tmp_path, {"train": [0, 1]})
    assert identity["flights"] == {"train": 2} and same_data(tmp_path, identity)
    (tmp_path / "sentences_train.npz").write_bytes(b"labelled flight 0 only")
    assert not same_data(tmp_path, identity)


def test_load_tracks_refuses_a_test_day_and_a_foreign_day(tmp_path):
    days = pinned_day_split().days
    _write_artefact(tmp_path, {"train": [days["test"][0]]})
    with pytest.raises(SealedDay):
        load_tracks(tmp_path, "train", STEP, [0], RUNWAYS)
    other = tmp_path / "other"
    other.mkdir()
    _write_artefact(other, {"train": [days["val"][0]]})
    with pytest.raises(ValueError, match="not a train day"):
        load_tracks(other, "train", STEP, [0], RUNWAYS)
    with pytest.raises(ValueError, match="from a test artefact"):
        load_tracks(other, "test", STEP, [0], RUNWAYS)


def test_load_tracks_reads_the_test_days_of_a_test_artefact_only(tmp_path):
    """The test split is read from a test artefact (its ``test_opening``), and a test artefact holds nothing else."""
    days = pinned_day_split().days
    test = tmp_path / "test"
    test.mkdir()
    _write_artefact(test, {"test": [days["test"][0]]}, test_opening=True)
    assert load_tracks(test, "test", STEP, [0], RUNWAYS).n_flights == 1
    with pytest.raises(ValueError, match="from a test artefact"):
        load_tracks(test, "train", STEP, [0], RUNWAYS)
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    _write_artefact(wrong, {"test": [days["val"][0]]}, test_opening=True)
    with pytest.raises(ValueError, match="not a test day"):
        load_tracks(wrong, "test", STEP, [0], RUNWAYS)


# ── scenes and windows ──────────────────────────────────────────────────────

def _scene_members(index) -> dict[tuple[str, int], list[tuple[int, bool]]]:
    """(airport, τ − T0) → [(flight, scored), ...]."""
    return {(index.airport_codes[a], int(t) - T0): sorted(zip(index.member_flight[o0:o1].tolist(),
                                                            index.member_scored[o0:o1].tolist()))
            for a, t, o0, o1 in zip(index.scene_airport, index.scene_anchor_utc_s,
                                    index.scene_offsets[:-1], index.scene_offsets[1:])}


def test_scenes_group_aircraft_by_airport_and_utc_time():
    index = build_scenes(_tracks(), history_rows=6, future_rows=4)
    # Members from row 5 on. Scored rows: a 5..9 (UTC T0+10..T0+18), b 5..7 (T0+18..T0+22), c 5..9; d none (4 rows).
    summary = index.summary()
    assert summary["scored_agent_windows"] == 5 + 3 + 5
    scenes = _scene_members(index)
    assert scenes[("KAAA", 10)] == [(0, True)]
    assert scenes[("KAAA", 18)] == [(0, True), (1, True)]
    assert scenes[("KAAA", 20)] == [(0, False), (1, True)]     # a: context, its future ends at T0+26
    assert scenes[("KBBB", 10)] == [(2, True)]
    assert ("KAAA", 24) not in scenes and ("KBBB", 20) not in scenes   # no scored member
    assert summary["context_only_members"] == 2                          # a at T0+20 and T0+22
    # In the air at a KAAA scene time with fewer than 6 rows: b and d at T0+10..T0+16.
    assert summary["history_short_flight_anchors_not_in_scenes"] == 4 + 4


def test_who_is_in_a_scene_depends_on_the_past_only():
    """Cutting b's track 8 s after T0+22 makes b unscored at T0+18, but b stays in that scene, so a's input and
    MAIFormer's output for a do not change."""
    tracks = _tracks()
    b = tracks.dataset_ids.index("KAAA:b")
    cut = PositionTracks.from_flights([
        (tracks.dataset_ids[i], tracks.airports[i], int(tracks.first_row_utc_s[i]),
         tracks.positions[tracks.offsets[i]: tracks.offsets[i + 1]][: 8 if i == b else None], tracks.runways[i])
        for i in range(tracks.n_flights)], STEP)
    whole, short = (build_scenes(t, history_rows=6, future_rows=4) for t in (tracks, cut))
    assert _scene_members(whole)[("KAAA", 18)] == [(0, True), (1, True)]
    assert _scene_members(short)[("KAAA", 18)] == [(0, True), (1, False)]

    torch.manual_seed(0)
    model = build_model(_config("maiformer")).eval()
    outputs = []
    for t, index in ((tracks, whole), (cut, short)):
        scene = int(np.flatnonzero((index.scene_anchor_utc_s == T0 + 18)
                                   & (index.scene_airport == index.airport_codes.index("KAAA")))[0])
        batch = SceneBatcher(t, index, 6, 4, frame="relative", scene=True).batch(np.array([scene]))
        outputs.append(model(batch.history, batch.member_mask)[0, 0])
    torch.testing.assert_close(outputs[0], outputs[1])


def test_phase_takes_whole_scenes_and_every_anchor_once_over_the_stride():
    index = build_scenes(_tracks(), history_rows=6, future_rows=4)
    phases = [index.phase(stride_rows=2, phase=p) for p in range(2)]
    assert sorted(np.concatenate(phases).tolist()) == list(range(index.n_scenes))


def test_history_ends_at_the_anchor_and_reads_no_later_row():
    """A single-aircraft model's history is its own rows less its last row's east and north, the height MSL; its
    future the displacements from its last row; all in km."""
    tracks = _tracks()
    index = build_scenes(tracks, history_rows=6, future_rows=4)
    scene = int(np.flatnonzero(index.member_scored[index.scene_offsets[:-1]] & (index.member_counts == 2))[0])
    batch = SceneBatcher(tracks, index, 6, 4, frame="relative", scene=False).batch(np.array([scene]))
    for slot, member in enumerate(range(index.scene_offsets[scene], index.scene_offsets[scene + 1])):
        flight, row = index.member_flight[member], index.member_anchor_row[member]
        rows = tracks.positions[tracks.offsets[flight]: tracks.offsets[flight + 1]].astype(np.float64)
        last = rows[row]
        np.testing.assert_allclose(batch.history[0, slot].numpy() * POSITION_SCALE_M,
                                   rows[row - 5: row + 1] - [last[0], last[1], 0.0], atol=1e-3)
        np.testing.assert_allclose(batch.future[0, slot].numpy() * POSITION_SCALE_M, rows[row + 1: row + 5] - last,
                                   atol=1e-3)

    # Changing every row after the anchors leaves the histories unchanged.
    changed = tracks.positions.copy()
    for member in range(index.scene_offsets[scene], index.scene_offsets[scene + 1]):
        start = tracks.offsets[index.member_flight[member]] + index.member_anchor_row[member] + 1
        changed[start: tracks.offsets[index.member_flight[member] + 1]] += 1e4
    again = SceneBatcher(replace(tracks, positions=changed), index, 6, 4, frame="relative", scene=False).batch(np.array([scene]))
    torch.testing.assert_close(again.history, batch.history)


def test_the_loss_reads_scored_members_only():
    """At KAAA T0+20, a is context only (its track ends at T0+26) and b is scored: a's future rows do not count."""
    tracks = _tracks()
    index = build_scenes(tracks, history_rows=6, future_rows=4)
    scene = int(np.flatnonzero((index.scene_anchor_utc_s == T0 + 20)
                               & (index.scene_airport == index.airport_codes.index("KAAA")))[0])
    batch = SceneBatcher(tracks, index, 6, 4, frame="relative", scene=True).batch(np.array([scene]))
    assert batch.member_mask.tolist() == [[True, True]] and batch.score_mask.tolist() == [[False, True]]
    assert batch.future[0, 0, 3:].abs().sum() == 0.0                    # a's rows past T0+26 are zeros
    predicted = torch.randn_like(batch.future)
    loss = masked_mse(predicted, batch.future, batch.score_mask)
    torch.testing.assert_close(loss, ((predicted - batch.future)[:, 1] ** 2).mean())


# ── how each model treats the other aircraft ────────────────────────────────

def _scene_input(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, n, 6, 3, generator=generator), torch.ones(2, n, dtype=torch.bool)


@pytest.mark.parametrize("name", ["patchtst", "itransformer"])
def test_single_aircraft_models_never_read_another_aircraft(name):
    torch.manual_seed(0)
    model = build_model(_config(name)).eval()
    history, mask = _scene_input(3)
    out = model(history, mask)
    moved = history.clone()
    moved[:, 1] += 5.0
    again = model(moved, mask)
    torch.testing.assert_close(again[:, [0, 2]], out[:, [0, 2]])
    assert out.shape == (2, 3, 4, 3)


def test_maiformer_reads_the_other_aircraft():
    torch.manual_seed(0)
    model = build_model(_config("maiformer")).eval()
    history, mask = _scene_input(3)
    moved = history.clone()
    moved[:, 1] += 5.0
    assert not torch.allclose(model(moved, mask)[:, 0], model(history, mask)[:, 0])


def test_maiformer_is_equivariant_to_the_order_of_aircraft():
    torch.manual_seed(0)
    model = build_model(_config("maiformer")).eval()
    history, mask = _scene_input(4)
    order = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(model(history[:, order], mask)[:, :, :, :], model(history, mask)[:, order])


def test_maiformer_ignores_padded_aircraft():
    torch.manual_seed(0)
    model = build_model(_config("maiformer")).eval()
    history, mask = _scene_input(2)
    padded = torch.cat([history, 99.0 * torch.ones(2, 1, 6, 3)], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(2, 1, dtype=torch.bool)], dim=1)
    torch.testing.assert_close(model(padded, padded_mask)[:, :2], model(history, mask))


# ── training and the checkpoint ─────────────────────────────────────────────

@pytest.mark.parametrize("name", ["patchtst", "itransformer", "maiformer"])
def test_fit_selects_an_epoch_and_the_checkpoint_scores_the_same(name, tmp_path):
    torch.set_num_threads(1)
    tracks = _tracks()
    config = _config(name, max_epochs=3, patience_epochs=3)
    data = SplitData.build(tracks, config)
    model, record = fit(config, data, data, torch.device("cpu"), log=lambda _line: None)
    assert 0 <= record["selected_epoch"] < 3
    assert [row["phase"] for row in record["epochs"]] == [0, 1, 0]
    # Epoch phase 0 trains the anchors on even step numbers: 5 scored windows; phase 1: 8 (UTC steps of T0 are even).
    assert [row["train_agents"] for row in record["epochs"]] == [5, 8, 5]
    scored = select_loss(model, data, config, torch.device("cpu"))
    assert scored == pytest.approx(record["select_loss"])
    assert scored == pytest.approx(min(row["select_loss"] for row in record["epochs"]))

    save_checkpoint(tmp_path / "checkpoint.pt", config, model, record, {"artefact": "synthetic"})
    loaded_config, loaded, _payload = load_checkpoint(tmp_path / "checkpoint.pt", torch.device("cpu"))
    assert loaded_config == config and not loaded.training
    assert select_loss(loaded, data, loaded_config, torch.device("cpu")) == pytest.approx(scored)


def test_a_model_is_fitted_only_on_data_batched_in_its_own_frame():
    """One split's scenes, batched for another model's frame, are refused; `SplitData.for_model` batches them again."""
    single = SplitData.build(_tracks(), _config("itransformer"))
    scene = _config("maiformer", max_epochs=1)
    with pytest.raises(ValueError, match="another model's frame"):
        fit(scene, single, single, torch.device("cpu"), log=lambda _line: None)
    again = single.for_model(scene)
    assert again.batcher.scene and not single.batcher.scene and again.index is single.index


def test_the_select_loss_weights_each_scored_member_once():
    """A model that predicts no displacement, on one straight line at known speed: the loss is the mean of the
    squared displacements in km over the scored members' rows and variates."""
    tracks = PositionTracks.from_flights([("KAAA:a", "KAAA", T0, _line(12, (0.0, 0.0, 500.0), (30.0, 40.0, 0.0)),
                                           RUNWAY_090)], STEP)
    config = _config("itransformer", batch_scenes=1)
    data = SplitData.build(tracks, config)

    class Hold(torch.nn.Module):
        def forward(self, history, mask):
            return torch.zeros(*history.shape[:2], 4, 3)

    rows = np.arange(1, 5) * STEP / POSITION_SCALE_M
    expected = np.mean([(rows * 30.0) ** 2, (rows * 40.0) ** 2, np.zeros(4)])
    assert select_loss(Hold(), data, config, torch.device("cpu")) == pytest.approx(expected, rel=1e-5)


# ── the rollout ─────────────────────────────────────────────────────────────

class ConstantVelocity(torch.nn.Module):
    """Each member's last step repeated as its displacements (a straight line stays one); the inputs of every call
    kept."""

    def __init__(self, future_rows: int):
        super().__init__()
        self.future_rows, self.calls = future_rows, []

    def forward(self, history, mask):
        self.calls.append((history.clone(), mask.clone()))
        k = torch.arange(1, self.future_rows + 1, dtype=history.dtype).view(1, 1, -1, 1)
        return k * (history[:, :, -1:] - history[:, :, -2:-1])


def test_a_rolled_flight_continues_from_its_own_last_rows():
    tracks = _tracks()
    config = _config("itransformer")
    model = ConstantVelocity(config.future_rows)
    (flown,) = roll(model, config, tracks, [Subject(0, 5, 11)], traffic=None, device=torch.device("cpu"))
    # flight a's line continued: its rows 6..16, from three steps of 4 rows cut to 11
    assert np.allclose(flown, _line(17, (-9000.0, 0.0, 900.0), (70.0, 0.0, -3.0))[6:], atol=1e-3)
    assert len(model.calls) == 3
    # the second step's history is the last 6 rows: observed rows 4..5 and predicted rows 6..9
    second = model.calls[1][0][0, 0].double().numpy() * POSITION_SCALE_M
    expected = _line(10, (-9000.0, 0.0, 900.0), (70.0, 0.0, -3.0))[4:]
    assert np.allclose(second, expected - [expected[-1, 0], expected[-1, 1], 0.0], atol=1e-3)


def test_maiformer_reads_the_recorded_traffic_up_to_each_step_and_no_later_row():
    tracks = _tracks()
    config = _config("maiformer")
    model = ConstantVelocity(config.future_rows)
    roll(model, config, tracks, [Subject(0, 5, 12)], traffic=Traffic.of(tracks),
         device=torch.device("cpu"))
    observed = lambda flight, rows: tracks.positions[tracks.offsets[flight] + rows]      # noqa: E731
    members = [int(mask[0].sum()) for _history, mask in model.calls]
    # τ = T0 + 10: no other KAAA flight has 6 rows (b is at its row 1, d at its row 0); T0 + 18: b at its row 5 (d has
    # ended); T0 + 26: b at its row 9. KBBB's flight c is never in a KAAA scene.
    assert members == [1, 2, 2]
    for call, b_rows in ((1, np.arange(0, 6)), (2, np.arange(4, 10))):
        scene = model.calls[call][0][0].double().numpy() * POSITION_SCALE_M
        # one origin for the scene, the mean of its members' last rows: the neighbour keeps its place beside the flight
        assert np.allclose(scene[:, -1, :2].mean(axis=0), 0.0, atol=1e-3)
        want = observed(1, b_rows).astype(np.float64)
        assert np.allclose(scene[1] - scene[1, -1], want - want[-1], atol=1e-3)
        assert np.allclose(scene[1, :, 2], want[:, 2], atol=1e-3)


def test_maiformer_reads_each_member_in_its_own_runways_frame():
    """The runway frame: the rolled flight a and its traffic member b each in the frame of their own landed runway (a
    and b land on different runways), in a rollout and in a training batch."""
    tracks = _tracks()
    config = _config("maiformer", frame="runway")
    model = ConstantVelocity(config.future_rows)
    roll(model, config, tracks, [Subject(0, 5, 12)], traffic=Traffic.of(tracks), device=torch.device("cpu"))

    def in_frame(flight, rows):
        points = tracks.positions[tracks.offsets[flight] + rows].astype(np.float64)
        return to_runway(points[None, None], tracks.runways[flight][None, None])[0, 0]

    scene = model.calls[1][0][0].double().numpy() * POSITION_SCALE_M          # τ = T0 + 18: a at row 9, b at row 5
    assert np.allclose(scene[0], in_frame(0, np.arange(4, 10)), atol=0.05)
    assert np.allclose(scene[1], in_frame(1, np.arange(0, 6)), atol=0.05)

    index = build_scenes(tracks, history_rows=6, future_rows=4)
    at = int(np.flatnonzero((index.scene_anchor_utc_s == T0 + 18)
                            & (index.scene_airport == index.airport_codes.index("KAAA")))[0])
    batch = SceneBatcher(tracks, index, 6, 4, frame="runway", scene=True).batch(np.array([at]))
    members = index.member_flight[index.scene_offsets[at]: index.scene_offsets[at + 1]]
    anchors = index.member_anchor_row[index.scene_offsets[at]: index.scene_offsets[at + 1]]
    for slot, (flight, anchor) in enumerate(zip(members, anchors)):
        history = batch.history[0, slot].double().numpy() * POSITION_SCALE_M
        assert np.allclose(history, in_frame(int(flight), np.arange(anchor - 5, anchor + 1)), atol=0.05)


def test_a_rollout_refuses_a_start_without_a_history_and_traffic_for_the_wrong_model():
    tracks = _tracks()
    cpu = torch.device("cpu")
    single, scene = _config("itransformer"), _config("maiformer")
    with pytest.raises(ValueError, match="observed rows"):
        roll(ConstantVelocity(4), single, tracks, [Subject(0, 4, 4)], traffic=None, device=cpu)
    with pytest.raises(ValueError, match="only by it"):
        roll(ConstantVelocity(4), single, tracks, [Subject(0, 5, 4)], traffic=Traffic.of(tracks),
             device=cpu)
    with pytest.raises(ValueError, match="only by it"):
        roll(ConstantVelocity(4), scene, tracks, [Subject(0, 5, 4)], traffic=None, device=cpu)


@pytest.mark.parametrize("name", ["patchtst", "itransformer", "maiformer"])
def test_a_rolled_flight_moves_with_its_scene(name):
    """No model reads an absolute horizontal position: the whole scene moved 7 km east and 4 km south, every rolled
    row moves the same."""
    torch.manual_seed(0)
    config = _config(name)
    model = build_model(config).eval()
    tracks = _tracks()
    moved = replace(tracks, positions=(tracks.positions + np.array([7_000.0, -4_000.0, 0.0])).astype(np.float32))
    flown = [roll(model, config, t, [Subject(0, 5, 12)], traffic=Traffic.of(t) if config.reads_scene else None,
                  device=torch.device("cpu"))[0] for t in (tracks, moved)]
    assert np.allclose(flown[1] - flown[0], [7_000.0, -4_000.0, 0.0], atol=0.05)


@pytest.mark.parametrize("name", ["patchtst", "itransformer", "maiformer"])
def test_a_rolled_flight_in_the_runway_frame_moves_and_turns_with_its_runway(name):
    """The runway frame reads the position relative to the landed runway only: the scene and every runway turned 90°
    and moved 7 km east, every rolled row turns and moves the same; the scene alone moved, the rolled rows differ."""
    torch.manual_seed(0)
    config = _config(name, frame="runway")
    model = build_model(config).eval()
    tracks = _tracks()
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])          # (e, n) -> (n, -e): a course 90° greater
    shift = np.array([7_000.0, 0.0])

    def moved(points):
        return points @ turn + shift

    positions = tracks.positions.astype(np.float64)
    runways = tracks.runways.copy()
    runways[:, :2], runways[:, 2] = moved(runways[:, :2]), (runways[:, 2] + 90.0) % 360.0
    both = replace(tracks, positions=np.column_stack([moved(positions[:, :2]), positions[:, 2]]).astype(np.float32),
                   runways=runways)
    scene_only = replace(both, runways=tracks.runways)
    flown = [roll(model, config, t, [Subject(0, 5, 12)], traffic=Traffic.of(t) if config.reads_scene else None,
                  device=torch.device("cpu"))[0] for t in (tracks, both, scene_only)]
    assert np.allclose(flown[1][:, :2], moved(flown[0][:, :2]), atol=0.05)
    assert np.allclose(flown[1][:, 2], flown[0][:, 2], atol=0.05)
    assert not np.allclose(flown[2], flown[1], atol=1.0)


def test_the_frame_decodes_its_own_displacements():
    rng = np.random.default_rng(0)
    history_m = rng.normal(0.0, 5_000.0, (2, 3, 6, 3))
    future_m = rng.normal(0.0, 5_000.0, (2, 3, 4, 3))
    runways = np.concatenate([rng.normal(0.0, 2_000.0, (2, 3, 2)), rng.uniform(0.0, 360.0, (2, 3, 1)),
                              rng.uniform(0.0, 300.0, (2, 3, 1))], axis=-1)
    mask = np.array([[True, True, False], [True, False, False]])
    for frame, scene in (("relative", False), ("relative", True), ("runway", False), ("runway", True)):
        history, future = encode(history_m, future_m, mask, runways, frame=frame, scene=scene)
        assert np.all(history[~mask] == 0.0) and np.all(future[~mask] == 0.0)
        assert np.allclose(decode(future, history_m, runways, frame=frame)[mask], future_m[mask], atol=1e-3)
    history, _ = encode(history_m, None, mask, runways, frame="relative", scene=False)
    assert np.allclose(history[mask][:, :, 2] * POSITION_SCALE_M, history_m[mask][:, :, 2], atol=1e-3)


def test_the_runway_frame_reads_before_the_threshold_right_of_the_centreline_and_above_the_threshold():
    """Course 090° from a threshold at (500, -300), 12 m MSL: 2 km west of it and 100 m south, 312 m MSL, is 2 km
    before, 100 m right, 300 m above; past the threshold reads negative."""
    runways = np.array([[[500.0, -300.0, 90.0, 12.0]]])
    points = np.array([[[[-1500.0, -400.0, 312.0], [800.0, -200.0, 12.0]]]])
    assert np.allclose(to_runway(points, runways)[0, 0], [[2000.0, 100.0, 300.0], [-300.0, -100.0, 0.0]])
    history, _ = encode(points, None, np.array([[True]]), runways, frame="runway", scene=False)
    assert np.allclose(history[0, 0, 0], [2.0, 0.1, 0.3])


def test_a_checkpoint_of_another_frame_is_refused(tmp_path):
    config = _config("itransformer")
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, config, build_model(config), {}, {"artefact": "synthetic"})
    payload = torch.load(path, weights_only=False)
    payload["frame"] = {**payload["frame"], "position_scale_m": 500.0}
    torch.save(payload, path)
    with pytest.raises(ValueError, match="frame"):
        load_checkpoint(path, torch.device("cpu"))


def test_config_round_trip_is_strict():
    config = _config("maiformer")
    assert BaselineConfig.from_dict(config.to_dict()) == config
    # a config stored before the frame field reads as the relative frame it was trained in
    assert BaselineConfig.from_dict({k: v for k, v in config.to_dict().items() if k != "frame"}).frame == "relative"
    with pytest.raises(ValueError, match="frame must be"):
        _config("maiformer", frame="airport")
    with pytest.raises(ValueError, match="missing"):
        BaselineConfig.from_dict({k: v for k, v in config.to_dict().items() if k != "seed"})
    with pytest.raises(ValueError, match="whole multiple"):
        _config("maiformer", train_anchor_stride_s=3.0)


# ── the runners' refusals ───────────────────────────────────────────────────

TINY_FLAGS = ["--history-rows", "6", "--future-rows", "4", "--train-anchor-stride-s", "4", "--d-model", "16",
              "--n-heads", "2", "--e-layers", "1", "--d-ff", "32", "--patch-len", "4", "--patch-stride", "2",
              "--max-epochs", "1", "--batch-scenes", "8", "--device", "cpu"]


def test_the_train_runner_writes_once(tmp_path, monkeypatch):
    from ts_transformer.experiments import baseline_train

    asked = []
    monkeypatch.setattr(baseline_train, "labelled_flights",
                        lambda artefact, split: asked.append(split) or np.arange(2))   # the fixture has no sentences
    monkeypatch.setattr(baseline_train, "runway_table", lambda geometries: RUNWAYS)    # nor candidates
    monkeypatch.setattr(baseline_train, "load_candidates", lambda artefact: {})

    torch.set_num_threads(1)
    days = pinned_day_split().days
    artefact = tmp_path / "artefact"
    artefact.mkdir()
    _write_artefact(artefact, {split: days[split][:2] for split in ("train", "select", "val")}, rows=14)
    for split in ("train", "select"):
        (artefact / f"sentences_{split}.npz").write_bytes(split.encode())          # only its sha256 is read
    run = tmp_path / "run"
    assert baseline_train.main(["--model", "itransformer", "--artefact", str(artefact), "--out", str(run),
                                *TINY_FLAGS]) == 0
    record = json.loads((run / "record.json").read_text())
    assert record["selected_epoch"] == 0 and record["select_loss"] == record["epochs"][0]["select_loss"]
    assert asked == ["train", "select"]
    assert set(record["data_identity"]["sentences_sha256"]) == {"train", "select"}
    with pytest.raises(SystemExit, match="exists"):
        baseline_train.main(["--model", "itransformer", "--artefact", str(artefact), "--out", str(run), *TINY_FLAGS])


def _evaluate_readout(tmp_path, monkeypatch, *, split, smoke):
    """A readout directory for `baseline_evaluate` whose config is ``split`` and ``smoke``; reading the wind or the
    checkpoint fails the test (the gates come first)."""
    from ts_transformer.experiments import baseline_evaluate as runner

    readout = tmp_path / "readout"
    readout.mkdir()
    (readout / "readout.json").write_text("{}", encoding="utf-8")
    config = {"instructions": str(tmp_path / "instructions"), "executor": str(tmp_path / "executor"),
              "prior": str(tmp_path / "prior"), "split": split, "row_interval_s": 4.0, "smoke": smoke,
              "selection": "landed"}
    monkeypatch.setattr(runner, "read_sentences", lambda directory: (config, []))
    monkeypatch.setattr(runner, "this_checkout", lambda path: Path(path))
    monkeypatch.setattr(runner, "git_state", lambda: {"head": "fixture", "dirty": False})
    monkeypatch.setattr(runner, "run", lambda *a, **k: pytest.fail("rolled before the gates"))
    return runner, readout


def test_the_evaluate_runner_reads_a_val_readout_only_when_the_priors_val_claim_names_it(tmp_path, monkeypatch):
    runner, readout = _evaluate_readout(tmp_path, monkeypatch, split="val", smoke=False)
    with pytest.raises(SystemExit, match="D85"):
        runner.main(["--checkpoint", str(tmp_path / "c.pt"), "--like", str(readout), "--out", str(tmp_path / "out")])


def test_a_smoke_of_the_evaluate_runner_reads_no_val_readout(tmp_path, monkeypatch):
    runner, readout = _evaluate_readout(tmp_path, monkeypatch, split="val", smoke=False)
    with pytest.raises(SystemExit, match="reads no val day"):
        runner.main(["--checkpoint", str(tmp_path / "c.pt"), "--like", str(readout), "--out", str(tmp_path / "out"),
                     "--smoke"])


def test_the_evaluate_run_refuses_an_artefact_its_checkpoint_was_not_trained_on(tmp_path):
    from ts_transformer.experiments import baseline_evaluate as runner

    days = pinned_day_split().days
    artefact = tmp_path / "artefact"
    artefact.mkdir()
    _write_artefact(artefact, {split: days[split][:1] for split in ("train", "select", "val")})
    config = _config("itransformer")
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, config, build_model(config), {},
                    {"artefact": str(artefact), "signals_json_sha256": "0" * 64, "flights": {"train": 1},
                     "sentences_sha256": {}})
    with pytest.raises(SystemExit, match="not the artefact"):
        runner.run(checkpoint, artefact, tmp_path / "executor", "select", 4.0, "landed", [0], tmp_path / "out",
                   metar_root=tmp_path / "metar", device=torch.device("cpu"), git={"head": "x", "dirty": True},
                   smoke=True, like="fixture")
    assert not (tmp_path / "out").exists()


def test_the_evaluate_runner_refuses_a_smoke_readout_and_an_existing_out(tmp_path, monkeypatch):
    runner, readout = _evaluate_readout(tmp_path, monkeypatch, split="select", smoke=True)
    args = ["--checkpoint", str(tmp_path / "c.pt"), "--like", str(readout)]
    with pytest.raises(SystemExit, match="smoke readout"):
        runner.main([*args, "--out", str(tmp_path / "out")])
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match="written once"):
        runner.main([*args, "--out", str(tmp_path / "out")])


def test_a_smoke_of_the_evaluate_runner_reads_no_test_readout(tmp_path, monkeypatch):
    runner, readout = _evaluate_readout(tmp_path, monkeypatch, split="test", smoke=False)
    with pytest.raises(SystemExit, match="reads no test day"):
        runner.main(["--checkpoint", str(tmp_path / "c.pt"), "--like", str(readout), "--out", str(tmp_path / "out"),
                     "--smoke"])


def test_a_test_readout_is_rolled_on_the_checkpoints_own_source_and_claimed_before_it_is_read(tmp_path, monkeypatch):
    """C32: a baseline reads a test artefact only when its checkpoint was trained on the test artefact's source; the
    read is claimed in the source's ledger before anything of the test days is read."""
    from labeller import test_reads
    from ts_transformer.experiments import baseline_evaluate as runner

    days = pinned_day_split().days
    source, test = tmp_path / "source", tmp_path / "test"
    for directory in (source, test):
        directory.mkdir()
    _write_artefact(source, {split: days[split][:1] for split in ("train", "select", "val")})
    _write_artefact(test, {"test": days["test"][:1]}, test_opening=True)
    (source / "sentences_train.npz").write_bytes(b"train")                  # only its sha256 is read
    (test / "sentences_test.npz").write_bytes(b"test")
    config = _config("itransformer")
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, config, build_model(config), {}, data_identity(source, {"train": [0]}))
    for module in (runner, test_reads):
        monkeypatch.setattr(module, "opened_from", lambda directory: source if directory == test else None)
    monkeypatch.setattr(runner, "load_wind_tables", lambda root: {})

    def read_test(*args, **kwargs):
        raise RuntimeError("the test days are read")

    monkeypatch.setattr(runner, "Start", read_test)
    run = dict(metar_root=tmp_path / "metar", device=torch.device("cpu"), git={"head": "x", "dirty": False},
               smoke=False, like="fixture")
    with pytest.raises(RuntimeError, match="read"):
        runner.run(checkpoint, test, tmp_path / "executor", "test", 4.0, "landed", [0], tmp_path / "out", **run)
    (claim,) = (tmp_path / "source.test_reads").iterdir()
    assert json.loads(claim.read_text())["reader"] == "baseline_evaluate" and "spent_utc" not in json.loads(claim.read_text())
    # a checkpoint trained on another artefact than the test artefact's source is refused before the claim
    other = tmp_path / "other.pt"
    save_checkpoint(other, config, build_model(config), {}, data_identity(test, {"test": [0]}))
    with pytest.raises(SystemExit, match="test's source .* is not the artefact"):
        runner.run(other, test, tmp_path / "executor", "test", 4.0, "landed", [0], tmp_path / "out", **run)
    assert len(list((tmp_path / "source.test_reads").iterdir())) == 1
