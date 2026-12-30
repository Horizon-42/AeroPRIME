"""Aircraft taken over K rows after their first predicted step (multi-aircraft control D232, §6.5 items 2–4): their
given rows in `prior.loop.LoopRows`, `prior.batch`, `prior.speaker.Speaker.say` and
`campaign.speaking_loop.SpeakingLoop` — on A26's synthetic flight (`test_start._moved_artefact`), copies of it
in one loop, each under its own key, joining at its own tick and taken over after its own K."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest
import torch

from final_approach.fas_geometry import fas_course_geometry
from ts_transformer.autopilot import start as start_module
from executor.inputs import FlightInputs
from ts_transformer.autopilot.start import Loop, takeover_of
from traffic_windows.motion import NO_MOVE
from ts_transformer.campaign.speaking_loop import SpeakingLoop
from labeller.artefact import signals_flights
from vocabulary.grammar import column_words
from vocabulary.words import COLUMNS, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED
from ts_transformer.prior.batch import collate
from ts_transformer.prior.model import Prior, PriorConfig
from vocabulary.masks.procedure import Final
from ts_transformer.tests.support import MISSED_M, holding_altitude, same_flight
from ts_transformer.prior.speaker import (
    ABSENT, GIVEN, MOST_GO_AROUNDS, NUMBERS_PER_ROW, OBSERVED, SAID, Given, go_around_bound,
)
from ts_transformer.prior.train import masked_log_probability
from ts_transformer.tests import test_prior_join_ticks, test_start

CPU = torch.device("cpu")
INTERVAL_S = 4.0
KEYS = test_prior_join_ticks.KEYS
#: The loop below: a flight taken over at its first predicted step (K 0), and three taken over later, two of them
#: joining after the first.
JOIN_TICKS = np.array([0, 2, 0, 1])
GIVEN_ROWS = np.array([0, 3, 2, 5])


def _setup(tmp_path, monkeypatch):
    """``speaking(join_ticks, given, keys, sentence=None, most=MOST_GO_AROUNDS)``: a `SpeakingLoop` of copies of A26's
    flight, copy b under the key ``keys[b]``, joining at ``join_ticks[b]`` (None: a loop without join ticks) and taken
    over after ``given[b]`` rows (each copy's start, inputs, time limit and observed rows the start's for its K,
    `Start.moved`), each with the closed-loop sentence ``sentence`` (the stored one when not given) and the most
    go-arounds ``most``; the model, the vocabulary and the stored sentence."""
    directory, words, batch, stored, _ = test_start._moved_artefact(tmp_path, monkeypatch, INTERVAL_S)
    opened = start_module.Start(directory, "train", INTERVAL_S, tmp_path / "executor")
    geometry = batch.geometries[0]
    record = signals_flights(directory, "train")[0]
    finals = {geometry.code: tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                                   for k, c in enumerate(geometry.candidates))}
    torch.manual_seed(0)
    model = holding_altitude(Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4,
                                                          feedforward=64))).eval()
    singles: dict[tuple[int, int], tuple[Loop, np.ndarray]] = {}

    def single(k: int, sentence) -> tuple[Loop, np.ndarray]:
        if (k, id(sentence)) not in singles:
            loop, _, observed = opened.moved({0: sentence}, {0: NO_MOVE}, most_go_arounds=MOST_GO_AROUNDS, device=CPU,
                                             given={0: k})
            singles[k, id(sentence)] = loop, observed[0]
        return singles[k, id(sentence)]

    def speaking(join_ticks, given, keys, sentence=None, most=MOST_GO_AROUNDS) -> SpeakingLoop:
        count, sentence = len(keys), stored if sentence is None else sentence
        starts = [single(int(k), sentence) for k in given]
        inputs = FlightInputs(**{f.name: torch.cat([getattr(loop.executor.inputs, f.name) for loop, _ in starts])
                                 for f in fields(FlightInputs)})
        loop = Loop(inputs, [geometry] * count, ["A320"] * count,
                    [float(loop.executor.time_limit_s[0]) for loop, _ in starts], test_start._params(), words,
                    interval_s=INTERVAL_S, most_go_arounds=most, device=CPU, join_ticks=join_ticks,
                    takeovers=[takeover_of(sentence, int(k), words, geometry) if k else None for k in given])
        flights = {b: {**record, "dataset_id": f"{geometry.code}:{key}"} for b, key in enumerate(keys)}
        return SpeakingLoop(model, loop, list(range(count)), {b: sentence for b in range(count)},
                            {b: observed for b, (_, observed) in enumerate(starts)}, flights, {geometry.code: geometry},
                            finals, words, interval_s=INTERVAL_S, variant="full", device=CPU)

    return speaking, model, words, stored, geometry


def _sources(keys):
    return test_prior_join_ticks._sources(keys)


def _fly(loop: SpeakingLoop, sources, *, steps: int | None = None) -> SpeakingLoop:
    """`test_prior_join_ticks._fly`: each flight draws its numbers only at the ticks it is said."""
    return test_prior_join_ticks._fly(loop, sources, steps=steps)


def test_d232_every_k_zero_says_and_flies_what_the_loop_says_without_join_ticks_bit_for_bit(tmp_path, monkeypatch):
    """D232: a loop of three flights started with every K 0 (one ended by the caller, a copy taken and flown on) says and
    flies what the loop of `test_prior_join_ticks` says and flies with no join ticks and no given rows — words, states,
    sentence rows, drawn probabilities and records, bit for bit (their digest)."""
    (tmp_path / "plain").mkdir()
    plain_speaking, _, _ = test_prior_join_ticks._setup(tmp_path / "plain", monkeypatch)     # before this file's patches
    speaking, _, _, _, _ = _setup(tmp_path, monkeypatch)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        digest = test_prior_join_ticks._zero_join_scenario(lambda ticks, keys: speaking(ticks, [0] * len(keys), keys),
                                                           None)
        plain = test_prior_join_ticks._zero_join_scenario(plain_speaking, None)
    finally:
        torch.set_num_threads(threads)
    assert digest == plain


def test_d232_a_taken_over_flight_is_observed_then_given_its_rows_then_said(tmp_path, monkeypatch):
    """D232 §6.5 items 2–4: a flight's roles go absent, observed, given (K rows), said; its given rows are encoded with
    its record's states and heard (the speaker's words in force after them the start's takeover's), marked first at the
    first and asked by no loss, and kept in no record of the speaker; its sentence begins with its given words and its
    states with its record's states to its start."""
    speaking, _, words, stored, geometry = _setup(tmp_path, monkeypatch)
    loop = speaking(JOIN_TICKS, GIVEN_ROWS, KEYS[:4])
    start, every = loop.start, loop.every
    sources = _sources(KEYS[:4])
    seen, in_force = [], {}
    while loop.alive.any():
        roles = loop.roles()
        seen.append(roles)
        for b in np.flatnonzero((roles == SAID) & (loop.own_row() == start + GIVEN_ROWS)):
            in_force[b] = loop.in_force(b)                  # the words in force at its first said row
        _fly(loop, sources, steps=1)
    roles = np.stack(seen, axis=1)
    asked = np.concatenate([row.asked for row in loop._inputs], axis=1)           # [B, ticks]
    first = np.concatenate([row.first for row in loop._inputs], axis=1)
    said_rows = np.stack(loop.speaker.said_rows, axis=1)
    for b, (tick, k) in enumerate(zip(JOIN_TICKS, GIVEN_ROWS)):
        assert (roles[b, :tick] == ABSENT).all() and (roles[b, tick: tick + start] == OBSERVED).all()
        assert (roles[b, tick + start: tick + start + k] == GIVEN).all() and roles[b, tick + start + k] == SAID
        assert first[b].tolist() == [t == tick + start for t in range(len(first[b]))]
        assert not asked[b, : tick + start + k].any() and asked[b, tick + start + k]
        (generated,) = loop.generated([b])
        assert generated.given == k and np.array_equal(generated.words[:k], stored.rows.grid[:k])
        assert np.isnan(generated.go_around_probability[:k]).all()
        assert not np.isnan(generated.go_around_probability[k:]).any()
        assert not generated.go_around_permitted[:k].any() and not generated.on_final[:k].any()
        # its said rows only (the speaker says an ended flight's rows on while the batch is said: not its sentence's)
        assert int(said_rows[b].sum()) >= len(generated.words) - k
        assert loop.permitted([b])[0].time_s.shape == (1, len(generated.words) - k)
        (sentence,) = loop.sentences("train", [b])
        assert sentence.given == k and np.array_equal(sentence.targets[start: start + k], stored.rows.grid[:k])
        if k:
            taken = takeover_of(stored, int(k), words, geometry)
            assert in_force[b] == taken.grammar
            assert loop.loop.go_arounds[b] >= taken.go_arounds
    alone = speaking(None, [3], KEYS[:1])                              # the start's observed rows reach its start
    assert np.array_equal(loop.states(1)[: (start + 3) * every], alone.observed[0, : (start + 3) * every])
    assert alone.observed.shape[1] == (start + 3) * every


def test_d232_the_rows_said_after_given_rows_have_their_teacher_forced_probabilities(tmp_path, monkeypatch):
    """D232 §6.5 tests: each flight's sentence (`SpeakingLoop.sentences`: the given rows marked, asked by no loss)
    under the speaker's records gives, teacher-forced (`train.masked_log_probability`), the probability each said word
    was drawn with: the given rows are encoded as the teacher-forced rows."""
    speaking, model, _, _, _ = _setup(tmp_path, monkeypatch)
    loop = _fly(speaking(JOIN_TICKS, GIVEN_ROWS, KEYS[:4]), _sources(KEYS[:4]))
    drawn = np.stack(loop.speaker.drawn_probability, axis=1)
    said_rows = np.stack(loop.speaker.said_rows, axis=1)
    with torch.no_grad():
        for b, k in enumerate(GIVEN_ROWS):
            (sentence,) = loop.sentences("train", [b])
            rows = collate([sentence], CPU)
            asked = rows.asked[0].numpy()
            assert np.flatnonzero(asked)[0] == loop.start + k and rows.first[0].numpy().sum() == 1
            log_p = masked_log_probability(model, rows, loop.permitted([b])[0])
            mine = drawn[b, said_rows[b]][: int(asked.sum())]
            torch.testing.assert_close(log_p[0, asked][:, :4].exp(), torch.as_tensor(mine, dtype=torch.float32),
                                       rtol=1e-4, atol=1e-6)
            parts = np.stack(loop.speaker.drawn_position_log_p, axis=1)[b, said_rows[b]][: int(asked.sum())]
            torch.testing.assert_close(log_p[0, asked][:, 4:], torch.as_tensor(parts, dtype=torch.float32), rtol=1e-4,
                                       atol=1e-4)
            # the loop's record of each word's probability: NaN in a given row (nothing was drawn), the drawn one after
            probability = loop.word_probability(b)
            assert probability.shape == loop.said(b).shape and np.isnan(probability[:k]).all()
            assert np.array_equal(probability[k:], mine)


def test_d232_a_taken_over_flight_says_and_flies_what_it_says_alone(tmp_path, monkeypatch):
    """D232: flights that join one loop at their own ticks and are taken over after their own K each say, with their own
    numbers, the words they say alone, with the same drawn probabilities (to the float tolerance of post-training §6.4),
    and the positions and states they say and fly alone (`support.same_flight`), to the same outcome."""
    speaking, _, _, _, _ = _setup(tmp_path, monkeypatch)
    together = _fly(speaking(JOIN_TICKS, GIVEN_ROWS, KEYS[:4]), _sources(KEYS[:4]))
    drawn = np.stack(together.speaker.drawn_probability, axis=1)
    said_rows = np.stack(together.speaker.said_rows, axis=1)
    for b, (key, k) in enumerate(zip(KEYS[:4], GIVEN_ROWS)):
        alone = _fly(speaking(None, [k], (key,)), _sources((key,)))
        assert same_flight(together, alone, b, 0)
        assert together.generated([b])[0].outcome == alone.generated()[0].outcome
        its = np.stack(alone.speaker.drawn_probability, axis=1)[0][np.stack(alone.speaker.said_rows, axis=1)[0]]
        np.testing.assert_allclose(drawn[b, said_rows[b]][: len(its)], its, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("first", [0, 2])
def test_d232_a_copy_and_a_join_of_a_loop_with_given_rows_say_what_the_original_says(tmp_path, monkeypatch, first):
    """D232 §6.5 tests: a copy taken while one flight is given its rows and another is still absent keeps their K and
    words; so does a join (`SpeakingLoop.together`); flown on with the same numbers, each says and flies what the
    original says and flies. With ``first`` 2 every flight joining at tick 0 is taken over (a window's tick 0 is often
    a taken-over aircraft's row 0): the speaker keeps a record row each tick from the first predicted step all the
    same, which a join reads."""
    speaking, _, _, _, _ = _setup(tmp_path, monkeypatch)
    ticks, given = np.array([0, 0, 7]), np.array([first, 4, 2])
    loop = speaking(ticks, given, KEYS[:3])
    sources = _sources(KEYS[:3])
    _fly(loop, sources, steps=6)
    assert loop.roles().tolist() == [SAID, GIVEN, ABSENT]
    assert len(loop.speaker.said_rows) == loop.t - loop.start
    taken = [1, 2, 0, 1]
    state = [s.bit_generator.state for s in sources]
    copy = loop.copy(taken)
    joined = SpeakingLoop.together([(loop, [2, 1])], CPU, None)
    assert copy.given.tolist() == given[taken].tolist() and copy.loop.given.tolist() == given[taken].tolist()
    assert joined.given.tolist() == [2, 4] and joined.roles().tolist() == [ABSENT, GIVEN]
    twins = []
    for flights in (taken, [2, 1]):
        twin = [np.random.default_rng() for _ in flights]
        for generator, k in zip(twin, flights):
            generator.bit_generator.state = state[k]
        twins.append(twin)
    _fly(loop, sources)
    _fly(copy, twins[0])
    _fly(joined, twins[1])
    for other, flights in ((copy, taken), (joined, [2, 1])):
        for j, b in enumerate(flights):
            assert same_flight(other, loop, j, b)
            # each word's probability goes with the copy and the join: NaN in its given rows, the drawn ones after
            mine, its = other.word_probability(j), loop.word_probability(b)
            assert mine.shape == its.shape and np.isnan(mine[: given[b]]).all()
            np.testing.assert_allclose(mine[given[b]:], its[given[b]:], rtol=1e-5, atol=1e-7)


def test_d232_a_go_around_in_the_given_rows_is_heard_and_counted_toward_the_most(tmp_path, monkeypatch):
    """D232 §6.5 item 3: a go-around in a flight's given rows is heard by the speaker — its words in force at its first
    said row those of the start's takeover, the go-around ended — and counted toward the most go-arounds as the start
    counts it; with the most reached, "go-around" is forbidden at every row said after."""
    speaking, _, words, stored, geometry = _setup(tmp_path, monkeypatch)
    k = test_start.GO_AROUND_ROW + 2
    loop = speaking(np.array([0]), np.array([k]), KEYS[:1], sentence=test_start._around(stored, words), most=1)
    sources = _sources(KEYS[:1])
    _fly(loop, sources, steps=loop.start + k)
    assert loop.roles().tolist() == [SAID] and loop.own_row()[0] == loop.start + k       # its first said row next
    assert loop.speaker.go_arounds.tolist() == [1] and loop.loop.go_arounds.tolist() == [1]
    assert loop.in_force(0) == loop.loop.grammar[0] and not loop.in_force(0).go_around
    runway_words = list(column_words(RUNWAY, words, len(geometry.candidates)))
    bound = go_around_bound(loop.speaker.go_arounds, words, len(geometry.candidates), loop.loop.most_go_arounds)
    assert not bound[0, runway_words.index(RUNWAY_GO_AROUND)]
    _fly(loop, sources)
    said = loop.said(0)
    assert (said[:k, RUNWAY] == RUNWAY_GO_AROUND).sum() == 1 and not (said[k:, RUNWAY] == RUNWAY_GO_AROUND).any()


def test_d232_a_row_of_given_aircraft_is_refused_without_their_words_or_out_of_order(tmp_path, monkeypatch):
    """D232: `Speaker.say` refuses, before any change, a row with given aircraft but no words for them, and roles going
    back (said, then given); `SentenceRows` refuses given rows that leave no row asked."""
    speaking, _, _, _, _ = _setup(tmp_path, monkeypatch)
    loop = speaking(np.array([0, 0]), np.array([0, 4]), KEYS[:2])
    _fly(loop, _sources(KEYS[:2]), steps=loop.start + 1)
    assert loop.roles().tolist() == [SAID, GIVEN]
    speaker = loop.speaker
    at, before, known = loop._at(loop.current, loop.before)
    tensors, position = loop.rows_of(loop.t, at, before, known, speaker.heard)
    numbers = np.zeros((2, NUMBERS_PER_ROW))
    count, heard = len(speaker.permitted_rows), [h.state for h in speaker.heard]
    with pytest.raises(ValueError, match="needs their words"):
        speaker.say(tensors, position, np.array([SAID, GIVEN]), numbers)
    with pytest.raises(ValueError, match="then given"):
        speaker.say(tensors, position, np.array([GIVEN, GIVEN]), numbers,
                    given=Given(np.full((2, 4), UNCHANGED), np.full((2, 4), np.nan)))
    assert len(speaker.permitted_rows) == count and [h.state for h in speaker.heard] == heard
    (sentence,) = loop.sentences("train", [0])
    with pytest.raises(ValueError, match="leave none"):
        replace(sentence, given=sentence.rows - sentence.first_step)
