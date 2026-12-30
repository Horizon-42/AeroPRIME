"""The prior's wind input (design `docs/wind_air_referenced_words.md` W5): the variant ``wind``, its headwind and
crosswind in each candidate's frame, read at the row's own UTC time and height, the same in a training sentence's rows
and a loop's."""

from __future__ import annotations

import math

import numpy as np
import pytest

from traffic_scene.grid import parse_utc
from ts_transformer.prior.batch import CANDIDATE_FEATURES, VARIANTS, WIND_FEATURES
from ts_transformer.prior.inputs import (
    WIND_SCALE_MPS,
    reads_wind,
    row0_utc_s,
    row_winds,
    sentence_rows,
    state_inputs,
    wind_components,
)
from ts_transformer.tests.support import parallel_airport, prior_closed_loop_sentence
from ts_transformer.tests.test_prior_inputs import flight_record
from wind import field


def _field(airport: str, around_utc: str) -> field.WindField:
    """A wind linear in time and height (exact under bilinear reading): east = hours since the grid's start, north =
    height / 1000 m, m/s; a day either side of ``around_utc``."""
    start = (int(parse_utc(around_utc).timestamp()) // 86_400 - 1) * 86_400
    times = np.arange(start, start + 3 * 86_400, field.TIME_STEP_S, dtype=np.int64)
    heights = np.arange(0.0, field.HEIGHT_TOP_M + 1.0, field.HEIGHT_STEP_M)
    east = np.repeat(((times - start) / 3600.0)[:, None], len(heights), axis=1)
    north = np.repeat((heights / 1000.0)[None, :], len(times), axis=0)
    zeros = np.zeros(east.shape, dtype=np.int32)
    return field.WindField(airport, times, heights, east, north, zeros, np.zeros(east.shape, dtype=np.int8), zeros)


def test_the_wind_variant_adds_headwind_and_crosswind_to_the_candidate_features():
    assert VARIANTS["wind"] == CANDIDATE_FEATURES + WIND_FEATURES and reads_wind("wind") and not reads_wind("full")
    # a wind blowing south (from the north) at 10 m/s: a headwind on a course 360, a crosswind to the right on 090
    head, cross = wind_components(np.array([[0.0, -10.0]]), 360.0)
    assert head[0] == pytest.approx(10.0) and cross[0] == pytest.approx(0.0, abs=1e-12)
    head, cross = wind_components(np.array([[0.0, -10.0]]), 90.0)
    assert head[0] == pytest.approx(0.0, abs=1e-12) and cross[0] == pytest.approx(10.0)


def test_state_inputs_take_the_wind_exactly_for_the_wind_variant():
    geometry = parallel_airport()
    at = np.array([[-5000.0, 0.0, 600.0], [-4900.0, 0.0, 590.0]])
    before = at - np.array([100.0, 0.0, -5.0])
    known = np.array([True, True])
    wind = np.array([[3.0, -4.0], [3.0, -4.0]])
    _, plain = state_inputs(at, before, known, geometry, "full", 2.0)
    _, windy = state_inputs(at, before, known, geometry, "wind", 2.0, wind)
    assert windy.shape[-1] == len(CANDIDATE_FEATURES) + 2
    np.testing.assert_array_equal(windy[..., : len(CANDIDATE_FEATURES)], plain)        # the rest unchanged
    for k, candidate in enumerate(geometry.candidates):
        head, cross = wind_components(wind, candidate.course_deg)
        np.testing.assert_allclose(windy[:, k, -2:], np.stack([head, cross], axis=-1) / WIND_SCALE_MPS, atol=1e-12)
    with pytest.raises(ValueError, match="reads the wind"):
        state_inputs(at, before, known, geometry, "wind", 2.0)
    with pytest.raises(ValueError, match="reads no wind"):
        state_inputs(at, before, known, geometry, "full", 2.0, wind)


def test_a_sentence_s_rows_read_the_wind_of_their_own_utc_time_and_height():
    """Row j of a sentence whose first row is the signals' row r0 is at the flight's entry time + (r0 + j·every)·2 s."""
    words, signals, record = flight_record()
    geometry = parallel_airport()
    wind = _field("KXXX", record["entry_time_utc"])
    sentence = prior_closed_loop_sentence(signals, words, interval_s=4.0, first_row=1).rows
    rows = sentence_rows(sentence, record, geometry, words, interval_s=4.0, split="train", variant="wind", wind=wind)
    on = np.flatnonzero(sentence.on_interval)
    utc = parse_utc(record["entry_time_utc"]).timestamp() + (sentence.first_row + on) * words.spec.step_s
    expected = row_winds(wind, 0.0, utc, sentence.states[on, 2])
    start = int(wind.times_s[0])
    np.testing.assert_allclose(expected[:, 0], (utc - start) / 3600.0, atol=1e-9)        # the field is read at that time
    for k, candidate in enumerate(geometry.candidates):
        head, cross = wind_components(expected, candidate.course_deg)
        np.testing.assert_allclose(rows.candidates[:, k, -2:], np.stack([head, cross], axis=-1) / WIND_SCALE_MPS,
                                   atol=1e-6)
    with pytest.raises(ValueError, match="reads the wind"):
        sentence_rows(sentence, record, geometry, words, interval_s=4.0, split="train", variant="wind")


def test_a_loop_s_row_is_the_sentence_s_row_bit_for_bit_with_the_wind():
    """As D96 item 4 under ``wind``: `LoopRows`, given the airport's field and the flight's row-0 time, gives each Δ row
    the inputs `sentence_rows` gives (the training's rows), bit for bit; it refuses winds a variant does not read."""
    import torch

    from ts_transformer.prior.batch import collate
    from ts_transformer.prior.inputs import Heard
    from ts_transformer.prior.loop import LoopRows

    interval_s = 4.0
    words, signals, record = flight_record()
    geometry = parallel_airport()
    wind = _field("KXXX", record["entry_time_utc"])
    rows = prior_closed_loop_sentence(signals, words, interval_s=interval_s, go_around=True, first_row=1).rows
    expected = collate([sentence_rows(rows, record, geometry, words, interval_s=interval_s, split="train",
                                      variant="wind", wind=wind)], torch.device("cpu"))
    row0 = row0_utc_s(record, rows.first_row, words.spec.step_s)       # the loop's clock (`campaign.speaking_loop`)
    assert rows.first_row == 1 and row0 == parse_utc(record["entry_time_utc"]).timestamp() + words.spec.step_s
    loop = LoopRows([geometry], rows.start, variant="wind", interval_s=interval_s, step_s=words.spec.step_s,
                    device=torch.device("cpu"), winds=[wind], row0_utc_s=np.array([row0]))
    every = int(round(interval_s / words.spec.step_s))
    heard = Heard(geometry, words)
    for t in range(rows.start + len(rows.grid)):
        r = t * every
        got, _ = loop(t, rows.states[r: r + 1], rows.states[max(r - 1, 0): max(r - 1, 0) + 1], r > 0, [heard])
        for name, value in zip(got._fields, got):
            if name not in ("targets", "target_positions", "banded"):      # the words to come: not inputs
                assert torch.equal(value, getattr(expected.between(t, t + 1), name)), (t, name)
        if t >= rows.start:
            heard.hear(rows.grid[t - rows.start], rows.positions[t - rows.start], t * interval_s)
    copy = loop.select([0, 0])
    assert copy.winds == [wind, wind] and np.array_equal(copy.row0_utc_s, [row0, row0])
    with pytest.raises(ValueError, match="exactly when it reads the wind"):
        LoopRows([geometry], rows.start, variant="full", interval_s=interval_s, step_s=words.spec.step_s,
                 device=torch.device("cpu"), winds=[wind], row0_utc_s=np.array([row0]))
    with pytest.raises(ValueError, match="exactly when it reads the wind"):
        LoopRows([geometry], rows.start, variant="wind", interval_s=interval_s, step_s=words.spec.step_s,
                 device=torch.device("cpu"))
    with pytest.raises(ValueError, match="one wind field of its airport"):
        LoopRows([geometry], rows.start, variant="wind", interval_s=interval_s, step_s=words.spec.step_s,
                 device=torch.device("cpu"), winds=[_field("KYYY", record["entry_time_utc"])],
                 row0_utc_s=np.array([row0]))
    assert math.isfinite(row0)


def test_the_wind_variant_refuses_a_ground_referenced_artefact(tmp_path):
    """The wind fields are recorded beside an air-referenced spec only (W4): a prior of ``wind`` reads no other."""
    from ts_transformer.prior.source import ArtefactSource
    from ts_transformer.tests.support import prior_artefact

    directory = tmp_path / "artefact"
    prior_artefact(directory, interval_s=4.0)
    ArtefactSource(directory, 4.0, "full", "all")
    with pytest.raises(ValueError, match="reads the wind: an air-referenced artefact's"):
        ArtefactSource(directory, 4.0, "wind", "all")


def test_a_loop_s_rows_of_several_aircraft_read_each_one_s_own_wind():
    """`LoopRows` with the wind, seven aircraft of two airports interleaved, each its own field and row-0 time, join
    ticks: each aircraft's inputs are those of a loop of that aircraft alone (`select`), bit for bit — the winds are
    read in the order of the aircraft's group."""
    import torch

    from ts_transformer.prior.inputs import Heard
    from ts_transformer.prior.loop import LoopRows
    from ts_transformer.tests.support import raised_airport
    from vocabulary.words import Words
    from ts_transformer.tests.support import instruction_spec

    words = Words(instruction_spec())
    airports = [parallel_airport(), raised_airport(parallel_airport(), 400.0)]
    rng = np.random.default_rng(11)
    count = 7
    geometries = [airports[b % 2] for b in range(count)]
    around = "2026-08-01T12:00:00Z"
    fields = [_field(g.code, around) for g in geometries]
    for b, f in enumerate(fields):            # each aircraft its own wind: the fields differ
        f.east_mps[:] += b
    row0 = parse_utc(around).timestamp() + rng.uniform(-3600, 3600, count)
    loop = LoopRows(geometries, 3, variant="wind", interval_s=4.0, step_s=words.spec.step_s,
                    device=torch.device("cpu"), join_ticks=np.array([0, 0, 2, 1, 0, 3, 0]), winds=fields,
                    row0_utc_s=row0)
    alone = [loop.select([b]) for b in range(count)]
    heard = [Heard(g, words) for g in geometries]
    for t in range(8):
        at = np.column_stack([rng.uniform(-30_000, 5_000, count), rng.uniform(-8_000, 8_000, count),
                              rng.uniform(150, 3_000, count), rng.normal(0, 60, (count, 3))])
        before = at + np.column_stack([rng.normal(0, 150, (count, 3)), np.zeros((count, 3))])
        known = rng.random(count) < 0.8
        rows, _ = loop(t, at, before, known, heard)
        for b, one in enumerate(alone):
            mine, _ = one(t, at[b: b + 1], before[b: b + 1], known[b: b + 1], heard[b: b + 1])
            for name, x, y in zip(rows._fields, rows, mine):
                torch.testing.assert_close(x[b: b + 1], y, rtol=0, atol=0, equal_nan=True, msg=str((t, b, name)))
