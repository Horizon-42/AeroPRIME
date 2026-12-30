"""The start of a closed loop (vocabulary §6 item 5, D67, §12.1 A26): `autopilot/start.py`."""

from __future__ import annotations

import math
from dataclasses import fields, replace

import numpy as np
import pytest
import torch

from ts_transformer.autopilot import closed_loop
from ts_transformer.autopilot import replay, start as start_module
from ts_transformer.autopilot.conformance import STATE_BOUND_M
from executor.inputs import FlightInputs
from executor.executor import read_rows
from landing_judge import TIMEOUT, outcome_of
from executor.params import ExecutorParams
from ts_transformer.autopilot.start import Loop, RowRefused, Start, start, start_moved
from traffic_windows.motion import Move, NO_MOVE
from executor.spec import params_sha256
from labeller.artefact import (
    CLOSED_LOOP_DIRECTORY,
    ClosedLoopSentence,
    closed_loop_path,
    closed_loop_sentences,
    load_candidates,
    load_signals,
    write_closed_loop,
)
from labeller.read import read_flight
from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words
from ts_transformer.tests.support import (
    executor_inputs, instruction_spec, labelled_instruction_artefact, middle_positions, middle_step,
)

CPU = torch.device("cpu")


def _stored_step(loop, stored, k):
    """`Loop.step` on row ``k`` of the stored sentence ``stored``, at its stored positions (one flight)."""
    return loop.step(stored.rows.grid[k][None, :], stored.rows.positions[k][None, :])


def _same_bits(a, b):
    """Bit for bit, a NaN equal to a NaN (the ``fleet`` airframe's bypass ratio, `FlightInputs`)."""
    return torch.equal(a.nan_to_num(), b.nan_to_num()) and torch.equal(a.isnan(), b.isnan())


def _params():
    from labeller.measure import CAPTURE_ACCEL_MPS2
    from ts_transformer.experiments.executor_spec import ROLL_RATE_DEG_S

    return ExecutorParams(cycle_s=1.0, bank_rate_deg_s=ROLL_RATE_DEG_S, thrust_time_constant_s=1.5, bank_time_constant_s=2.0, load_time_constant_s=0.8,
                          timeout_factor=1.5, start_rule="trailing-fit-8s", capture_accel_mps2=CAPTURE_ACCEL_MPS2,
                          variation_floor=instruction_spec().ability_share)


def _executor(directory, artefact, params, vocabulary_sha256, *, reference=True):
    """An executor spec at ``directory`` measured against ``vocabulary_sha256``; with ``reference``, its reference
    tracks written with it (the artefact's flight from row 0, `conformance.draw_reference_batch` standing in for the
    draw: no harvest), so opening it flies them again (D73)."""
    from ts_transformer.autopilot import conformance
    from executor import spec as executor_spec

    executor_spec.write_spec(directory, params, vocabulary_sha256, {}, {"git": {"head": "x", "dirty": False}})
    if reference:
        conformance.write_reference(directory, artefact, batch=conformance.draw_reference_batch(artefact, None, None))
    return directory


def _artefact(tmp_path, monkeypatch, interval_s, **spec_changes):
    """A tmp artefact of one labelled flight (no harvest behind it: its rebuild, aircraft and approach speed stand in) with
    its labeller reference, its closed-loop sentence read at ``interval_s``, written into the artefact and read back as
    the reader gives it, the batch it was read from and the executor spec that flew it, with its reference tracks;
    ``spec_changes``: the spec's (`support.instruction_spec`; the prior's tests give positions)."""
    directory = tmp_path / "artefact"
    spec = labelled_instruction_artefact(directory, **spec_changes)
    words = Words(spec)
    (signals,) = load_signals(directory, "train")
    geometry = load_candidates(directory)[signals.airport]
    reading = read_flight(signals, geometry, spec, words)
    sentence = replay.sentence_on_interval(reading, signals, interval_s, geometry, words)
    every = int(round(interval_s / spec.step_s))
    anchor = sentence.first_row + start_module.start_row(interval_s) * every
    inputs = executor_inputs(signals, geometry, anchor)
    batch = replay.Batch(indices=[0], signals=[replay.from_row(signals, sentence.first_row)], observed=[signals],
                         series=[None], wind_fields=[None],
                         readings=[reading], sentences=[sentence], row_interval_s=interval_s, geometries=[geometry],
                         typecodes=["A320"], groups=[replay.OWN], drawn={})
    # flown at share 1 (the spec's values), as the start flies a stored sentence (the start of a sentence at its own
    # share: an open item of notes/two_tier4_offset_stage_b_handover.zh.md, "按每句的 ability_share 重飞")
    (read,) = closed_loop.read(batch, inputs, _params(), words, device=CPU, share=1.0)
    assert isinstance(read, ClosedLoopSentence)
    (directory / CLOSED_LOOP_DIRECTORY).mkdir()
    path = closed_loop_path(directory, "train", interval_s)
    write_closed_loop(path, spec, executor_params_sha256=params_sha256(_params()), row_interval_s=interval_s,
                      start_row=start_module.start_row(interval_s), sentences={0: read})
    (stored,) = closed_loop_sentences(directory, "train", interval_s, spec).values()
    monkeypatch.setattr(start_module, "rebuild_series", lambda d, flights: [None] * len(flights))
    monkeypatch.setattr(replay, "group_of", lambda series: replay.OWN)
    monkeypatch.setattr(replay, "flown_typecode", lambda series: "A320")
    monkeypatch.setattr(start_module, "flight_inputs", lambda series, flights, anchors, airports, rule, device, airframe="fleet":
                        executor_inputs(signals, geometry, anchors[0], rule=rule))
    monkeypatch.setattr(replay.Batch, "inputs", lambda self, rule, device, airframe="fleet": inputs)
    from ts_transformer.autopilot import conformance
    from labeller import conformance as labeller

    labeller.write_reference(directory, [signals], [labeller.labelled_record(reading)], [reading],
                             git={"head": "x", "dirty": False})
    flown = replay.sentence_on_interval(reading, signals, spec.step_s, geometry, words)
    reference = replay.Batch(indices=[0], signals=[signals], observed=[signals], series=[None], wind_fields=[None], readings=[reading],
                             sentences=[flown],
                             row_interval_s=spec.step_s, geometries=[geometry],
                             typecodes=["A320"],
                             groups=[replay.OWN], drawn={"split": "train"})
    monkeypatch.setattr(conformance, "draw_reference_batch", lambda instructions, words, draw: reference)
    _executor(tmp_path / "executor", directory, _params(), spec.sha256)
    return directory, words, batch, stored, anchor


@pytest.mark.parametrize("interval_s", [2.0, 4.0, 8.0])
def test_a_stored_sentence_said_through_the_start_gives_its_states_and_its_outcome(tmp_path, monkeypatch, interval_s):
    """D67: the words of a closed-loop sentence, said row by row through the start, give back its stored states on the 2 s
    rows from the first predicted step and the outcome its replay is judged to; the time limit is the closed-loop
    reading's, and whether the flight timed out is the judge's outcome (D90)."""
    directory, words, batch, stored, anchor = _artefact(tmp_path, monkeypatch, interval_s)
    params = _params()
    loop, order = start(directory, "train", interval_s, {0: stored}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    assert order == [0]
    limit = (len(batch.readings[0].words) - anchor) * words.spec.step_s * params.timeout_factor   # §5.8, written out
    assert float(loop.executor.time_limit_s[0]) == limit
    flown = [loop.rows()[0]]
    for k in range(len(stored.rows.grid)):
        rows, done = _stored_step(loop, stored, k)
        if k < len(stored.rows.grid) - 1:
            assert not done[0]
            flown += list(rows[0])
    assert done[0]                                     # done in the row the sentence ends with
    every = int(round(interval_s / words.spec.step_s))
    expected = stored.rows.states[stored.rows.start * every:]
    assert len(flown) == len(expected)
    assert np.abs(np.array(flown)[:, :3] - expected[:, :3]).max() <= STATE_BOUND_M     # the conformance tolerance
    assert np.array_equal(np.array(flown), expected)                                   # and here, the same code: exact
    moved, _ = closed_loop.replay_batch(batch, {0: stored}, words)
    replayed = outcome_of(replay.fly_sentences(moved, params, words, device=CPU), 0, batch.geometries[0], words.spec,
                          batch.typecodes[0])
    assert loop.outcome(0).outcome == replayed.outcome
    assert loop.outcome(0).crossing == replayed.crossing
    assert stored.withheld.outcome == replayed.outcome           # D74: the reading's outcome, stored, is the replay's and the start's
    assert (loop.outcome(0).outcome == TIMEOUT) == stored.withheld.timed_out


def test_the_loops_executor_is_public_and_the_loop_has_no_timed_out(tmp_path, monkeypatch):
    """D90, §6 item 5: a caller reads from `Loop.executor` each flight's end cycle (``done_cycle``), the flown record the
    judge reads (``flown()``) and the aero parameters (``inputs.aero_params``); the loop has no ``timed_out()`` (why a
    flight ended is the judge's outcome)."""
    directory, words, batch, stored, anchor = _artefact(tmp_path, monkeypatch, 4.0)
    loop, _ = start(directory, "train", 4.0, {0: stored}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    flown = []
    for k in range(len(stored.rows.grid)):
        rows, done = _stored_step(loop, stored, k)
        flown += list(rows[0])
    assert done[0]
    end = int(loop.executor.done_cycle[0])
    assert loop.executor.count - 4.0 / _params().cycle_s <= end < loop.executor.count     # in the last Δ row flown
    record = loop.executor.flown()                     # the record holds the 2 s rows the loop gave
    for k, row in enumerate(flown):
        at = record.states[:, (k + 1) * loop.row_cycles]
        state = read_rows(np.asarray(at)[:, None], loop.executor.charts)
        state = type(state)(**{name: value[:, 0] for name, value in vars(state).items()})
        assert np.array_equal(start_module.state_rows(state)[0], row)
    assert outcome_of(record, 0, batch.geometries[0], words.spec, batch.typecodes[0]).outcome == stored.withheld.outcome
    expected = executor_inputs(batch.observed[0], batch.geometries[0], anchor, rule=_params().start_rule)
    assert torch.equal(loop.executor.inputs.aero_params, expected.aero_params)
    assert not hasattr(loop, "timed_out")


def test_the_loop_flies_every_go_around_and_the_most_given_sets_only_the_reserve(tmp_path, monkeypatch):
    """D67: the time limit grows by 900 s for each go-around heard up to the most the loop was started with; the bound
    is the speaker's grammar mask (user 2026-11-20), so a go-around beyond it is flown, and adds no time."""
    directory, words, _, stored, _ = _artefact(tmp_path, monkeypatch, 2.0)
    climb = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    climb[0, [RUNWAY, ALTITUDE]] = RUNWAY_GO_AROUND, words.altitude_index(1500.0)
    again = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    again[0, RUNWAY] = 0
    second = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    second[0, RUNWAY] = RUNWAY_GO_AROUND
    for most in (0, 1):
        loop, _ = start(directory, "train", 2.0, {0: stored}, tmp_path / "executor", most_go_arounds=most, device=CPU)
        _stored_step(loop, stored, 0)
        before = float(loop.executor.time_limit_s[0])
        middle_step(loop, climb)
        assert float(loop.executor.time_limit_s[0]) == before + 900.0 * most and loop.go_arounds[0] == 1
        middle_step(loop, again)
        middle_step(loop, second)                       # 1500 m and the climb are in force still: "go-around" alone (rule 7)
        assert float(loop.executor.time_limit_s[0]) == before + 900.0 * most and loop.go_arounds[0] == 2
    # a halted flight's words are not heard either
    loop, _ = start(directory, "train", 2.0, {0: stored}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    _stored_step(loop, stored, 0)
    loop.halt(np.array([True]))
    middle_step(loop, climb)
    assert loop.go_arounds[0] == 0
    # a done flight's words are not heard: its go-around is no go-around
    loop, _ = start(directory, "train", 2.0, {0: stored}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    with pytest.raises(ValueError, match="not done"):
        loop.outcome(0)
    for k in range(len(stored.rows.grid)):
        _stored_step(loop, stored, k)
    ended = loop.outcome(0)
    middle_step(loop, climb)
    assert loop.go_arounds[0] == 0 and loop.outcome(0) == ended


def test_a_row_the_grammar_refuses_is_refused_by_name_with_nothing_changed(tmp_path, monkeypatch):
    """D80: before anything changes, `Loop.step` checks each flying flight's row with the grammar at the height above E of
    the executor's state: "go-around" while G is true and a word outside its column are refused by name, and the loop
    is as it was — the words in force, the go-arounds counted, the time limit, the cycles."""
    directory, words, _, stored, _ = _artefact(tmp_path, monkeypatch, 2.0)
    climb = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    climb[0, [RUNWAY, ALTITUDE]] = RUNWAY_GO_AROUND, words.altitude_index(1500.0)
    loop, _ = start(directory, "train", 2.0, {0: stored}, tmp_path / "executor", most_go_arounds=2, device=CPU)
    _stored_step(loop, stored, 0)
    middle_step(loop, climb)                                                   # G true now
    outside = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    outside[0, HEADING] = words.n_heading                              # no heading word
    for row, reason in ((climb, "runway word not permitted"), (outside, "word outside its column")):
        before = (loop.steps, loop.executor.count, loop.go_arounds.copy(), list(loop.grammar),
                  float(loop.executor.time_limit_s[0]), len(loop.spoken.grid), loop.spoken.value.clone())
        with pytest.raises(RowRefused, match="flight 0 at row 2") as refused:
            middle_step(loop, row)
        assert refused.value.reason.startswith(reason), refused.value.reason
        after = (loop.steps, loop.executor.count, loop.go_arounds.copy(), list(loop.grammar),
                 float(loop.executor.time_limit_s[0]), len(loop.spoken.grid), loop.spoken.value.clone())
        assert after[:2] == before[:2] and np.array_equal(after[2], before[2]) and after[3:6] == before[3:6]
        assert torch.equal(after[6], before[6])                         # the words said: unchanged too
    # a halted flight's words are not read by the grammar ("go-around" while G is true passes) ...
    loop.halt(np.array([True]))
    middle_step(loop, climb)
    # ... but their values are (D80): a word outside its column, or a runway that is no candidate, refused by name
    runway = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    runway[0, RUNWAY] = len(loop.geometries[0].candidates)
    for row in (outside, runway):
        before = (loop.steps, loop.executor.count, len(loop.spoken.grid))
        with pytest.raises(RowRefused, match="flight 0 at row 3") as refused:
            middle_step(loop, row)
        assert refused.value.reason == "word outside its column"
        assert (loop.steps, loop.executor.count, len(loop.spoken.grid)) == before


# ---- the interface for the post-training (D97 (2), (3)): a copy of chosen flights, a flight alone and in a batch. The
# bound (the user, 2026-10-05, on A38's measurement: a flight alone against in chunks of 2048 differed by <= 7.9e-10 m,
# chunks of 1000 against 2048 not at all): words, done and outcome exact, states within STATE_BOUND_M.
#: The Δ rows of the schedules below: B's go-around held from row 3 to the runway again at row 8, C's two turns (150°
#: right, then 150° more: past 180°, said word by word), D halted at row 9.
GO_AROUND_ROW, AGAIN_ROW, TURN_ROWS, HALT_ROW = 3, 8, (2, 4), 9


def _schedules(tmp_path, monkeypatch, interval_s=2.0):
    """One stored flight said four ways from its first predicted step — A its stored sentence, B the same with a
    go-around (the speed word in force kept) held for five rows, C the same with two heading turns of 150° each, D as A and halted
    at `HALT_ROW` — and a loop of any of them: ``(loop_of(ways), row_of(way, k))``."""
    directory, words, batch, stored, _ = _artefact(tmp_path, monkeypatch, interval_s)
    one, _ = start(directory, "train", interval_s, {0: stored}, tmp_path / "executor", most_go_arounds=1, device=CPU)
    inputs, limit, geometry = one.executor.inputs, float(one.executor.time_limit_s[0]), batch.geometries[0]
    grid = stored.rows.grid.astype(np.int64)
    unchanged = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    climb, again = unchanged.copy(), unchanged.copy()
    climb[[RUNWAY, ALTITUDE]] = (RUNWAY_GO_AROUND, words.altitude_index(1500.0))
    again[RUNWAY] = 0
    step = words.spec.heading_step_deg
    turned = {row: (int(grid[0, HEADING]) + int(round(150.0 * (n + 1) / step))) % words.n_heading
              for n, row in enumerate(TURN_ROWS)}

    def row_of(way: str, k: int) -> np.ndarray:
        if way == "B" and GO_AROUND_ROW <= k < AGAIN_ROW:
            return climb.copy() if k == GO_AROUND_ROW else unchanged.copy()
        if way == "B" and k == AGAIN_ROW:
            return again.copy()
        row = grid[k].copy() if k < len(grid) else unchanged.copy()
        if way == "C" and k in turned:
            row[HEADING] = turned[k]
        return row

    def loop_of(ways: str, **join) -> Loop:
        many = FlightInputs(**{f.name: getattr(inputs, f.name).expand(len(ways), *getattr(inputs, f.name).shape[1:])
                               .clone() for f in fields(FlightInputs)})
        return Loop(many, [geometry] * len(ways), ["A320"] * len(ways), [limit] * len(ways),
                    _params(), words, interval_s=interval_s, most_go_arounds=1, device=CPU, **join)

    return loop_of, row_of


def _fly(loop: Loop, ways: str, row_of, k: int, *, until_done: bool = False, steps: int = 0
         ) -> tuple[list[np.ndarray], int]:
    """``loop`` flown from its step ``k`` on, each flight's words its way's (way D halted at `HALT_ROW`): ``steps``
    steps, or until every flight is done or halted; the 2 s rows of each step and the next step."""
    flown = []
    executor = loop.executor
    while (until_done and not bool((executor.done | executor.halted).all())) or len(flown) < steps:
        assert k < 5000, "never done"
        if k == HALT_ROW:
            loop.halt(np.array([way == "D" for way in ways]))
        rows, _ = middle_step(loop, np.stack([row_of(way, k) for way in ways]))
        flown.append(rows)
        k += 1
    return flown, k


def _same_flight(a_rows, a_loop, a, b_rows, b_loop, b, *, layouts_differ: bool = False):
    """Flight ``a`` of one loop and ``b`` of another flew alike: states within STATE_BOUND_M; done, halted, end cycle,
    time limit, go-arounds and outcome exact. ``layouts_differ``: the two executors lay out other cycles (a loop with
    join ticks against a flight alone), so a flight never done has no end cycle to compare (`Executor.done_cycle`'s
    "never" is the batch's last cycle less the flight's start)."""
    for x, y in zip(a_rows, b_rows):
        assert np.abs(x[a] - y[b]).max() <= STATE_BOUND_M
    one, other = a_loop.executor, b_loop.executor
    compared = ("done", "halted", "time_limit_s") + (("done_cycle",) if bool(one.done[a]) or not layouts_differ else ())
    for name in compared:
        assert getattr(one, name)[a].item() == getattr(other, name)[b].item(), name
    assert a_loop.go_arounds[a] == b_loop.go_arounds[b]
    assert bool(one.done[a]) != bool(one.halted[a])             # each flight ends, or is held
    if bool(one.done[a]):
        assert a_loop.outcome(a) == b_loop.outcome(b)


def _same_record(original: Loop, i: int, copy: Loop, j: int, *, layouts_differ: bool = False) -> None:
    """The flown record of flight ``i`` and of its copy ``j`` (`Executor.flown`), over the cycles both flew: every field,
    states and commands within STATE_BOUND_M, the rest exact (``layouts_differ``: `_same_flight`'s)."""
    one, other = original.executor.flown(), copy.executor.flown()
    if bool(original.executor.done[i]) or not layouts_differ:
        assert int(one.done_cycle[i]) == int(other.done_cycle[j])
    for name in ("states", "commands", "wanted", "runway", "sentence_s", "limits", "modes"):
        x, y = getattr(one, name), getattr(other, name)
        pairs = [(x[k], y[k]) for k in x] if isinstance(x, dict) else [(x, y)]
        for a, b in pairs:
            cycles = min(a.shape[1], b.shape[1])
            a, b = a[i, :cycles], b[j, :cycles]
            if a.dtype.is_floating_point:
                assert float(torch.nan_to_num(a - b).abs().max()) <= STATE_BOUND_M, name
                assert torch.equal(a.isnan(), b.isnan()), name
            else:
                assert torch.equal(a, b), name


def test_a_copy_of_chosen_flights_flies_as_its_originals(tmp_path, monkeypatch):
    """D97 (2): copied at two Δ rows — in B's go-around (G in force) and C's turn past 180°,
    every flight flying; and when the first flight is done, D halted (its record, its go-around, its hold come with it) —
    each flight taken, one twice, and flown on with the same words, each copy flies what its original flies, records it
    alike and ends with its outcome; copying changes nothing of the loop copied."""
    loop_of, row_of = _schedules(tmp_path, monkeypatch)
    ways, taken = "ABCD", [2, 0, 3, 1, 1]
    copied_ways = "".join(ways[i] for i in taken)
    loop = loop_of(ways)
    rows, k = _fly(loop, ways, row_of, 0, steps=5)
    assert loop.go_arounds[1] == 1 and not bool(loop.executor.done.any())
    copies = []
    executor = loop.executor
    while not bool((executor.done | executor.halted).all()):
        if k == 5 or (bool(executor.done.any()) and len(copies) == 1):
            before = (loop.rows().copy(), executor.count, loop.spoken.steps, loop.go_arounds.copy(),
                      executor.time_limit_s.clone(), executor.done.clone(), executor.halted.clone())
            copy = loop.copy(taken)
            copies.append((k, copy))
            assert np.array_equal(before[0], loop.rows()) and before[1:3] == (executor.count, loop.spoken.steps)
            assert np.array_equal(before[3], loop.go_arounds) and torch.equal(before[4], executor.time_limit_s)
            assert torch.equal(before[5], executor.done) and torch.equal(before[6], executor.halted)
            for name in ("done", "done_cycle", "halted", "time_limit_s"):
                assert torch.equal(getattr(copy.executor, name), getattr(executor, name)[taken]), name
        flown, k = _fly(loop, ways, row_of, k, steps=1)
        rows += flown
    assert len(copies) == 2 and copies[1][0] > HALT_ROW and bool(copies[1][1].executor.halted[2])
    for at, copy in copies:
        copied, _ = _fly(copy, copied_ways, row_of, at, until_done=True)
        for j, i in enumerate(taken):
            _same_flight(rows[at:], loop, i, copied, copy, j)
            _same_record(loop, i, copy, j)
    for wrong in ([], [4], [-1], [True, False, True], [0.9]):
        with pytest.raises(ValueError, match="a copy takes one or more"):
            loop.copy(wrong)


def test_a_flights_states_do_not_depend_on_the_other_flights_of_its_loop(tmp_path, monkeypatch):
    """D97 (3), on the CPU: each flight flown alone and in a batch with the others flies alike."""
    loop_of, row_of = _schedules(tmp_path, monkeypatch)
    together = loop_of("ABCD")
    rows, _ = _fly(together, "ABCD", row_of, 0, until_done=True)
    for i, way in enumerate("ABCD"):
        alone = loop_of(way)
        own, _ = _fly(alone, way, row_of, 0, until_done=True)
        assert len(own) <= len(rows)
        _same_flight(own, alone, 0, rows, together, i)


# ---- join ticks (multi-aircraft control D150, §6.3 item 1; vocabulary §6 item 5): each flight from its own tick
#: The join ticks of the four ways: B and C join while A flies, D after B's go-around has begun.
JOIN_TICKS = np.array([0, 3, 7, 5])


def _not_heard(words: Words) -> np.ndarray:
    """A row no started flight may say (a heading word outside its column, and a go-around): what a caller gives a flight
    that has not started, which the loop must not read."""
    row = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    row[[RUNWAY, HEADING]] = RUNWAY_GO_AROUND, words.n_heading
    return row


def _fly_joined(loop: Loop, ways: str, row_of, ticks: np.ndarray, words: Words, k: int = 0, *, steps: int = 0
                ) -> tuple[list[np.ndarray], int]:
    """`_fly` of a loop with join ticks: each flight said its way's words of its own step (the loop's step less its join
    tick) and `_not_heard` before it, D halted at its own `HALT_ROW`; ``steps`` steps, or until every flight is done or
    halted."""
    flown = []
    executor = loop.executor
    while (not steps and not bool((executor.done | executor.halted).all())) or len(flown) < steps:
        assert k < 5000, "never done"
        own = k - ticks
        halt = np.array([way == "D" for way in ways]) & (own == HALT_ROW)
        if halt.any():
            loop.halt(halt)
        rows, _ = middle_step(loop, np.stack([row_of(way, int(o)) if o >= 0 else _not_heard(words)
                                      for way, o in zip(ways, own)]))
        flown.append(rows)
        k += 1
    return flown, k


def test_every_join_tick_zero_is_the_loop_without_join_ticks_bit_for_bit(tmp_path, monkeypatch):
    """D150: a loop given every join tick 0 flies what the loop without join ticks flies — the states, done, the end
    cycles, the words said, the record and the outcomes, bit for bit."""
    loop_of, row_of = _schedules(tmp_path, monkeypatch)
    plain, ticked = loop_of("ABCD"), loop_of("ABCD", join_ticks=[0, 0, 0, 0])
    assert not ticked.executor.staggered and not ticked.spoken.staggered
    rows_plain, _ = _fly(plain, "ABCD", row_of, 0, until_done=True)
    rows_ticked, _ = _fly(ticked, "ABCD", row_of, 0, until_done=True)
    assert len(rows_plain) == len(rows_ticked)
    assert all(np.array_equal(a, b) for a, b in zip(rows_plain, rows_ticked))
    assert np.array_equal(plain.spoken.sentences(), ticked.spoken.sentences())
    one, other = plain.executor.flown(), ticked.executor.flown()
    for name in ("states", "commands", "wanted", "runway", "sentence_s", "done_cycle"):
        assert torch.equal(getattr(one, name), getattr(other, name)), name
    for b in range(4):
        if bool(plain.executor.done[b]):
            assert plain.outcome(b) == ticked.outcome(b)


def test_a_flight_that_joins_at_its_tick_flies_what_it_flies_alone(tmp_path, monkeypatch):
    """D150: flights that join one loop at their own ticks, each said its words of its own steps (and before its tick
    words it may not say, which are not heard), fly what each flies alone from its own first step — states within
    STATE_BOUND_M, done, halted, end cycle, time limit, go-arounds, the record and the outcome exact; a flight that
    has not started is not started, and its words of a step are neither checked nor counted."""
    loop_of, row_of = _schedules(tmp_path, monkeypatch)
    together = loop_of("ABCD", join_ticks=JOIN_TICKS)
    words = together.words
    assert together.executor.staggered and np.array_equal(together.started(), [True, False, False, False])
    rows, _ = _fly_joined(together, "ABCD", row_of, JOIN_TICKS, words)
    for i, way in enumerate("ABCD"):
        alone = loop_of(way)
        own, _ = _fly(alone, way, row_of, 0, until_done=True)
        tick = int(JOIN_TICKS[i])
        assert len(own) <= len(rows) - tick
        _same_flight(own, alone, 0, rows[tick:], together, i, layouts_differ=True)
        _same_record(alone, 0, together, i, layouts_differ=True)
    assert together.go_arounds[1] == 1                       # B's go-around counted once, from its own step


def test_a_copy_of_a_loop_with_join_ticks_keeps_them_and_flies_as_its_originals(tmp_path, monkeypatch):
    """D150: a copy taken while a flight has not started yet keeps each flight's join tick; flown on with the same
    words, each copy flies what its original flies and ends with its outcome."""
    loop_of, row_of = _schedules(tmp_path, monkeypatch)
    ways, taken = "ABCD", [2, 0, 3, 1, 1]
    loop = loop_of(ways, join_ticks=JOIN_TICKS)
    words = loop.words
    rows, k = _fly_joined(loop, ways, row_of, JOIN_TICKS, words, steps=4)
    assert np.array_equal(loop.started(), [True, True, False, False])
    copy = loop.copy(taken)
    assert np.array_equal(copy.join_ticks, JOIN_TICKS[taken])
    after, _ = _fly_joined(loop, ways, row_of, JOIN_TICKS, words, k)
    copied, _ = _fly_joined(copy, "".join(ways[i] for i in taken), row_of, JOIN_TICKS[taken], words, k)
    for j, i in enumerate(taken):
        _same_flight(after, loop, i, copied, copy, j)
        _same_record(loop, i, copy, j)


def test_join_ticks_are_refused_unless_one_whole_tick_at_or_after_zero_for_each_flight(tmp_path, monkeypatch):
    """D150: `Loop` takes one join tick for each flight, a whole number at or after 0; `Start.moved` one for each
    sentence, by the same keys, and gives them to its loop in its order."""
    from ts_transformer.autopilot.start import Start

    loop_of, _ = _schedules(tmp_path, monkeypatch)
    for wrong in ([0, 1, 2], [0, -1, 0, 0], [0.0, 1.0, 2.0, 3.0], [[0, 1], [2, 3]]):
        with pytest.raises(ValueError, match="a join tick is a whole number"):
            loop_of("ABCD", join_ticks=wrong)
    directory, _, _, stored, _ = _moved_artefact(tmp_path / "moved", monkeypatch)
    opened = Start(directory, "train", 4.0, tmp_path / "moved" / "executor")
    loop, _, _ = opened.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=0, device=CPU, join_ticks={0: 2})
    assert np.array_equal(loop.join_ticks, [2]) and int(loop.executor.start[0]) == 2 * loop.step_cycles
    with pytest.raises(ValueError, match="a join tick for each flight"):
        opened.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=0, device=CPU, join_ticks={1: 2})


# ---- moved starts (D97 (4)): the user's readings (2026-10-05) — positions and heights stretched about the first predicted
# step, the time limit the flight's own
def _moved_artefact(tmp_path, monkeypatch, interval_s=4.0, **spec_changes):
    """`_artefact` with the start's physical context built from the flights it is given (the moved ones), not from the
    stored synthetic flight."""
    directory, words, batch, stored, anchor = _artefact(tmp_path, monkeypatch, interval_s, **spec_changes)
    monkeypatch.setattr(start_module, "flight_inputs", lambda series, flights, anchors, airports, rule, device, airframe="fleet":
                        executor_inputs(flights[0], batch.geometries[0], anchors[0], rule=rule))
    return directory, words, batch, stored, anchor


def _started(directory, stored, tmp_path, interval_s, move=None):
    if move is None:
        loop, _ = start(directory, "train", interval_s, {0: stored}, tmp_path / "executor", most_go_arounds=0, device=CPU)
        return loop, None
    loop, _, observed = start_moved(directory, "train", interval_s, {0: stored}, tmp_path / "executor", {0: move},
                                    most_go_arounds=0, device=CPU)
    return loop, observed[0]


def test_a_move_of_zero_is_the_start_without_a_move_bit_for_bit(tmp_path, monkeypatch):
    """D97 (4): `NO_MOVE` gives the start, its observed rows the stored sentence's, and the same flight, bit for bit."""
    from labeller.flights import START_RULES, start_state, start_velocity
    from traffic_windows.motion import moved_signals
    from vocabulary.signals import ROW_FIELDS
    from ts_transformer.tests.support import START_RULE

    directory, words, batch, stored, anchor = _moved_artefact(tmp_path, monkeypatch)
    signals, geometry = batch.observed[0], batch.geometries[0]
    for row in (anchor, 60, 120, 200, 221):            # the cut and the identity, for every start rule (at 221 a
        # stretch by 1.0 would change heights' last bits: the move skips a part that is zero)
        same = moved_signals(signals, row, NO_MOVE)
        assert same.n_rows == row + 1
        for name in ROW_FIELDS:
            assert np.array_equal(getattr(same, name), getattr(signals, name)[: row + 1]), name
        for rule in START_RULES:
            assert np.array_equal(start_velocity(same, [row], rule, geometry), start_velocity(signals, [row], rule, geometry))
    plain, _ = _started(directory, stored, tmp_path, 4.0)
    zero, observed = _started(directory, stored, tmp_path, 4.0, NO_MOVE)
    mass = float(plain.executor.inputs.initial_state[0, 6])
    assert np.array_equal(zero.executor.inputs.initial_state[0].numpy(),
                          start_state(signals, anchor, START_RULE, geometry, mass))      # the unmoved, uncut flight's
    for f in fields(FlightInputs):
        assert _same_bits(getattr(plain.executor.inputs, f.name), getattr(zero.executor.inputs, f.name)), f.name
    assert torch.equal(plain.executor.time_limit_s, zero.executor.time_limit_s)
    every = int(round(4.0 / words.spec.step_s))
    assert np.array_equal(observed, stored.rows.states[: stored.rows.start * every])
    for k in range(len(stored.rows.grid)):
        a, _ = _stored_step(plain, stored, k)
        b, _ = _stored_step(zero, stored, k)
        assert np.array_equal(a, b)


def test_the_moved_observed_rows_give_the_moved_start_state_by_the_start_rule(tmp_path, monkeypatch):
    """D97 (4): a turn about the airport reference, a change of height and of speed move the observed rows to the first
    predicted step (`moved_signals`), and the start is the start rule's state and rows on them — exactly; so the start
    lies as far from the reference on a bearing turned by δ, raised by Δh, its speed scaled by 1 + κ with the path angle
    kept and its track turned — up to the airport frame's ground scale, which the start rule reads at each row's
    latitude and height (D87: within 1e-3 here) — and the time limit stays the flight's own."""
    from labeller.flights import observed_rows, start_state
    from traffic_windows.motion import moved_signals
    from ts_transformer.tests.support import START_RULE

    directory, words, batch, stored, anchor = _moved_artefact(tmp_path, monkeypatch)
    frame, geometry = batch.geometries[0].frame, batch.geometries[0]
    move = Move(turn_deg=10.0, height_m=100.0, speed_scale=1.04)
    plain, _ = _started(directory, stored, tmp_path, 4.0)
    moved, observed = _started(directory, stored, tmp_path, 4.0, move)
    every = int(round(4.0 / words.spec.step_s))
    shifted = moved_signals(batch.observed[0], anchor, move)
    mass = float(plain.executor.inputs.initial_state[0, 6])
    assert np.array_equal(moved.executor.inputs.initial_state[0].numpy(),
                          start_state(shifted, anchor, START_RULE, geometry, mass))
    assert np.array_equal(observed, observed_rows(shifted, stored.rows.first_row + np.arange(stored.rows.start * every),
                                                  START_RULE, geometry))
    (lat0, lon0, h0, v0, psi0, gamma0, _), (lat1, lon1, h1, v1, psi1, gamma1, _) = (
        loop.executor.inputs.initial_state[0].tolist() for loop in (plain, moved))
    (e0, n0), (e1, n1) = (frame.horizontal_from_latlon(lat, lon) for lat, lon in ((lat0, lon0), (lat1, lon1)))
    assert math.hypot(e1, n1) == pytest.approx(math.hypot(e0, n0), abs=1e-6)
    bearing = lambda e, n: math.degrees(math.atan2(e, n))  # noqa: E731 — compass
    assert (bearing(e1, n1) - bearing(e0, n0)) % 360.0 == pytest.approx(10.0, abs=1e-9)
    assert h1 == pytest.approx(h0 + 100.0, abs=1e-9)
    assert v1 == pytest.approx(v0 * 1.04, rel=1e-3) and gamma1 == pytest.approx(gamma0, abs=1e-3)
    assert math.remainder(psi0 - psi1 - math.radians(10.0), 2 * math.pi) == pytest.approx(0.0, abs=1e-3)
    assert torch.equal(plain.executor.time_limit_s, moved.executor.time_limit_s)
    before = stored.rows.states[: stored.rows.start * every]          # the unmoved observed rows
    assert np.allclose(observed[:, 2] - observed[-1, 2], 1.04 * (before[:, 2] - before[-1, 2]), atol=1e-6)
    assert np.allclose(np.mod(observed[:, 3] - before[:, 3] + 180.0, 360.0) - 180.0, 10.0, atol=0.1)
    assert np.allclose(observed[:, 4], 1.04 * before[:, 4], rtol=1e-3)


def test_a_shift_moves_the_start_on_the_ground_and_keeps_its_heading_speed_and_path_angle(tmp_path, monkeypatch):
    """The Solve view's free start (2026-11-02): a shift moves the observed rows on the ground by its east and north
    metres in the airport frame, after the turn; the start lies there, its track, speed, path angle and height kept
    (up to the frame's ground scale, D87). A turn and a shift set the start's position and heading apart."""
    directory, _, batch, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    frame = batch.geometries[0].frame
    plain, _ = _started(directory, stored, tmp_path, 4.0)
    turned, _ = _started(directory, stored, tmp_path, 4.0, Move(turn_deg=10.0))
    for base, move in ((plain, Move(shift_east_m=1500.0, shift_north_m=-800.0)),
                       (turned, Move(turn_deg=10.0, shift_east_m=1500.0, shift_north_m=-800.0))):
        moved, _ = _started(directory, stored, tmp_path, 4.0, move)
        (lat0, lon0, h0, v0, psi0, gamma0, _), (lat1, lon1, h1, v1, psi1, gamma1, _) = (
            loop.executor.inputs.initial_state[0].tolist() for loop in (base, moved))
        (e0, n0), (e1, n1) = (frame.horizontal_from_latlon(lat, lon) for lat, lon in ((lat0, lon0), (lat1, lon1)))
        assert (e1 - e0, n1 - n0) == pytest.approx((1500.0, -800.0), abs=1e-6)
        assert h1 == pytest.approx(h0, abs=1e-9)
        assert v1 == pytest.approx(v0, rel=1e-3) and gamma1 == pytest.approx(gamma0, abs=1e-3)
        assert math.remainder(psi1 - psi0, 2 * math.pi) == pytest.approx(0.0, abs=1e-3)
    for wrong in (dict(shift_east_m=math.nan), dict(shift_north_m=math.inf)):
        with pytest.raises(ValueError, match="a move is finite"):
            Move(**wrong)


def test_a_move_stretches_heights_with_positions_and_keeps_the_path_angle_for_every_start_rule(tmp_path, monkeypatch):
    """D97 (4), the user's reading: the speed change stretches positions and heights about the first predicted step, so
    the start rule reads the speed scaled and the path angle kept — in a descent (row 120) and in a turn (row 200), for
    every start rule (the centred fit reads the data plane's track, ground speed and vertical rate, turned and scaled
    alike) — up to the frame's ground scale at the moved rows (D87; a 30° turn here: within 0.5 %)."""
    from labeller.flights import START_RULES, start_state
    from traffic_windows.motion import moved_signals

    _, _, batch, _, _ = _moved_artefact(tmp_path, monkeypatch)
    signals, geometry = batch.observed[0], batch.geometries[0]
    move = Move(turn_deg=30.0, height_m=200.0, speed_scale=1.05)
    for row in (120, 200):
        moved = moved_signals(signals, row, move)
        h0, h1 = signals.altitude_m[: row + 1], moved.altitude_m
        assert np.allclose(h1 - h1[row], 1.05 * (h0 - h0[row]), atol=1e-9) and h1[row] == pytest.approx(h0[row] + 200.0)
        assert np.allclose(moved.track_deg, signals.track_deg[: row + 1] + 30.0)          # unwrapped, turned
        across = moved_signals(signals, row, Move(turn_deg=120.0)).track_deg       # past 360°: still unwrapped
        assert np.allclose(across, signals.track_deg[: row + 1] + 120.0) and across.max() > 360.0
        assert np.allclose(moved.ground_speed_mps, 1.05 * signals.ground_speed_mps[: row + 1])
        for rule in START_RULES:
            _, _, _, v0, psi0, gamma0, _ = start_state(signals, row, rule, geometry, 62000.0)
            _, _, _, v1, psi1, gamma1, _ = start_state(moved, row, rule, geometry, 62000.0)
            assert v1 == pytest.approx(1.05 * v0, rel=5e-3), (row, rule)
            assert gamma1 == pytest.approx(gamma0, abs=5e-4), (row, rule)
            assert math.degrees(math.remainder(psi0 - psi1, 2 * math.pi)) == pytest.approx(30.0, abs=0.2), (row, rule)


def test_a_moved_start_refuses_a_sentence_not_its_flights_and_a_wrong_move(tmp_path, monkeypatch):
    """D97 (4): a sentence whose observed rows are not its flight's is refused with a move too (that the check reads the
    flight unmoved: the moved start of a valid sentence starts, above), and a move is one per flight, finite, its speed
    scale positive."""
    directory, words, _, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    states = stored.rows.states.copy()
    states[0, 0] += 1.0
    other = replace(stored, rows=replace(stored.rows, states=states))
    with pytest.raises(ValueError, match="its observed rows differ"):
        start_moved(directory, "train", 4.0, {0: other}, tmp_path / "executor", {0: Move(turn_deg=5.0)},
                    most_go_arounds=0, device=CPU)
    with pytest.raises(ValueError, match="a move for each flight"):
        start_moved(directory, "train", 4.0, {0: stored}, tmp_path / "executor", {}, most_go_arounds=0, device=CPU)
    for wrong in (dict(turn_deg=math.nan), dict(height_m=math.inf), dict(speed_scale=0.0), dict(speed_scale=-1.0)):
        with pytest.raises(ValueError, match="a move is finite"):
            Move(**wrong)


def _same_start(a, b, grid) -> None:
    """Two starts (`start_moved`'s ``(loop, order, observed)``) give the same order, observed rows, physical context and
    time limits, and fly ``grid`` (the stored sentence's rows) to the same states, bit for bit."""
    (loop_a, order_a, observed_a), (loop_b, order_b, observed_b) = a, b
    assert order_a == order_b and observed_a.keys() == observed_b.keys()
    for i in observed_a:
        assert np.array_equal(observed_a[i], observed_b[i])
    for f in fields(FlightInputs):
        assert _same_bits(getattr(loop_a.executor.inputs, f.name), getattr(loop_b.executor.inputs, f.name)), f.name
    assert torch.equal(loop_a.executor.time_limit_s, loop_b.executor.time_limit_s)
    for row in grid:
        rows_a, done_a = middle_step(loop_a, row[None, :])
        rows_b, done_b = middle_step(loop_b, row[None, :])
        assert np.array_equal(rows_a, rows_b) and np.array_equal(done_a, done_b)


def test_an_opened_start_gives_start_moveds_loop_order_and_observed_rows_bit_for_bit(tmp_path, monkeypatch):
    """A44 (D138): `Start.moved` gives what the one-call form `start_moved` gives — no move and a moved start, and a
    flight started again on the series it kept — bit for bit."""
    from ts_transformer.autopilot.start import Start

    from types import SimpleNamespace

    directory, words, batch, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    # each flight's series a marker of its flight, and the start's context refused for a series not its flight's: a
    # series kept under another key than the flight's place in the split is caught
    monkeypatch.setattr(start_module, "rebuild_series",
                        lambda d, flights: [SimpleNamespace(dataset_id=f.dataset_id) for f in flights])

    def inputs(series, flights, anchors, airports, rule, device, airframe="fleet"):
        assert [s.dataset_id for s in series] == [f.dataset_id for f in flights]
        return executor_inputs(flights[0], batch.geometries[0], anchors[0], rule=rule)

    monkeypatch.setattr(start_module, "flight_inputs", inputs)
    opened = Start(directory, "train", 4.0, tmp_path / "executor")
    for move in (NO_MOVE, Move(turn_deg=10.0, speed_scale=1.04), NO_MOVE):     # a raise makes its words ungrammatical
        _same_start(opened.moved({0: stored}, {0: move}, most_go_arounds=0, device=CPU),
                    start_moved(directory, "train", 4.0, {0: stored}, tmp_path / "executor", {0: move},
                                most_go_arounds=0, device=CPU),
                    stored.rows.grid)
    with pytest.raises(ValueError, match="a move for each flight"):
        opened.moved({0: stored}, {}, most_go_arounds=0, device=CPU)


def test_a_start_runs_no_conformance_check(tmp_path, monkeypatch):
    """The user, 2026-11-16: a start opens the spec with no check of the code (`replay.open_spec`) — the labeller's and
    the executor's checks run at a campaign's start, in the tests and by `conformance`, never in every start."""
    from ts_transformer.autopilot import conformance
    from ts_transformer.autopilot.start import Start

    directory, *_ = _moved_artefact(tmp_path, monkeypatch)
    ran = []

    def refusing(name):
        def check(*args, **kwargs):
            ran.append(name)
            raise RuntimeError(f"the {name} check ran")
        return check

    monkeypatch.setattr(replay, "CHECKED", {})
    monkeypatch.setattr(replay, "require_conforming_labeller", refusing("labeller"))
    monkeypatch.setattr(conformance, "require_conforming_executor", refusing("executor"))
    opened = Start(directory, "train", 4.0, tmp_path / "executor")
    assert ran == [] and opened.params.cycle_s > 0


def test_an_opened_starts_second_call_reads_no_file(tmp_path, monkeypatch):
    """A44: a `Start` reads the artefact, the spec and the closed-loop file when it is opened and rebuilds a flight the
    first time it is started; a second call opens no file and rebuilds nothing (the readers counted)."""
    import builtins
    import io

    from ts_transformer.autopilot.start import Start

    directory, _, _, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    rebuilt = []
    rebuild = start_module.rebuild_series
    monkeypatch.setattr(start_module, "rebuild_series", lambda d, flights: rebuilt.append(len(flights)) or rebuild(
        d, flights))
    opened = Start(directory, "train", 4.0, tmp_path / "executor")
    first = opened.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=0, device=CPU)
    assert rebuilt == [1]
    files = []
    real_open = builtins.open

    def counted(path, *args, **kwargs):
        files.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counted)
    monkeypatch.setattr(io, "open", counted)
    again = opened.moved({0: stored}, {0: Move(turn_deg=5.0)}, most_go_arounds=0, device=CPU)
    monkeypatch.setattr(builtins, "open", real_open)
    monkeypatch.setattr(io, "open", real_open)
    assert files == [] and rebuilt == [1]
    assert again[1] == first[1]
    opened.release()                                       # C13: a caller bounds what it keeps
    opened.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=0, device=CPU)
    assert rebuilt == [1, 1]


def _forked_start(opened, stored, out) -> None:
    """In a forked process: one thread (a fork after the parent's CPU threads ran can hang them), the flight started on
    the parent's opened `Start` and flown; its observed rows and flown states sent back."""
    torch.set_num_threads(1)
    loop, order, observed = opened.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=0, device=CPU)
    out.send((order, observed[0], [_stored_step(loop, stored, k)[0] for k in range(len(stored.rows.grid))]))
    out.close()


def test_a_start_opened_before_a_fork_serves_the_forked_process(tmp_path, monkeypatch):
    """A44: a `Start` opened in the parent serves a forked child — the child starts and flies the flight as the parent's
    one-call start does, bit for bit."""
    import multiprocessing

    from ts_transformer.autopilot.start import Start

    directory, _, _, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    opened = Start(directory, "train", 4.0, tmp_path / "executor")
    context = multiprocessing.get_context("fork")
    receive, send = context.Pipe(duplex=False)
    child = context.Process(target=_forked_start, args=(opened, stored, send), daemon=True)
    child.start()
    send.close()
    try:
        assert receive.poll(120), "the forked start sent nothing in 120 s"
        order, observed, flown = receive.recv()
        child.join(30)
        assert child.exitcode == 0
    finally:                                           # a hung child never holds the test (or its worker) open
        child.kill()
        child.join()
    loop, here, rows = start_moved(directory, "train", 4.0, {0: stored}, tmp_path / "executor", {0: NO_MOVE},
                                   most_go_arounds=0, device=CPU)
    assert order == here and np.array_equal(observed, rows[0])
    for k, states in enumerate(flown):
        assert np.array_equal(_stored_step(loop, stored, k)[0], states)
    assert len(flown) == len(stored.rows.grid)


def test_the_start_refuses_sentences_not_read_under_its_artefact_split_and_executor(tmp_path, monkeypatch):
    """The sentences are tied to what they were read under: the vocabulary, the executor parameters of the artefact's
    closed-loop file, the row interval, and the flight (its observed rows are its stored signals: a sentence of another
    split or another flight is refused)."""
    directory, words, _, stored, _ = _artefact(tmp_path, monkeypatch, 4.0)
    with pytest.raises(ValueError, match="no sentence"):
        start(directory, "train", 4.0, {}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    late = ClosedLoopSentence(rows=replace(stored.rows, start=stored.rows.start + 1), withheld=stored.withheld)
    with pytest.raises(ValueError, match="does not start at row 4 of 4 s"):
        start(directory, "train", 4.0, {0: late}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    with pytest.raises(FileNotFoundError):             # no closed-loop sentence of the split read at 2 s
        start(directory, "train", 2.0, {0: stored}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    other_params = _executor(tmp_path / "other_params", directory, replace(_params(), timeout_factor=2.0),
                             words.spec.sha256)
    with pytest.raises(ValueError, match="flown by executor parameters"):
        start(directory, "train", 4.0, {0: stored}, other_params, most_go_arounds=0, device=CPU)
    # a portability read (the user 2026-11-19) opens the start with the other spec, its parameters the other's
    assert Start(directory, "train", 4.0, other_params, another_executor=True).params.timeout_factor == 2.0
    moved = ClosedLoopSentence(rows=replace(stored.rows, states=stored.rows.states + np.array([1.0, 0, 0, 0, 0, 0])),
                               withheld=stored.withheld)                              # another flight's rows
    with pytest.raises(ValueError, match="its observed rows differ"):
        start(directory, "train", 4.0, {0: moved}, tmp_path / "executor", most_go_arounds=0, device=CPU)
    # D71, D73: the start opens the spec itself — one measured against another vocabulary, or one whose reference tracks
    # the code in the process does not fly within the bounds, is refused by name
    other_vocabulary = _executor(tmp_path / "other_vocabulary", directory, _params(), "0" * 64, reference=False)
    with pytest.raises(ValueError, match="the executor spec was measured against vocabulary 000000000000"):
        start(directory, "train", 4.0, {0: stored}, other_vocabulary, most_go_arounds=0, device=CPU)
    off = _executor(tmp_path / "off", directory, _params(), words.spec.sha256)
    with np.load(off / "conformance" / "reference.npz") as data:
        arrays = {name: data[name] for name in data.files}
    arrays["states"][:, -1, 2] += 1.0                                  # its last height a metre off what is flown
    with (off / "conformance" / "reference.npz").open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    # a spec whose reference tracks the code flies otherwise still starts: the start runs no conformance check (the
    # user, 2026-11-16: it runs in the tests, by `conformance` and at a campaign's start)
    _, order = start(directory, "train", 4.0, {0: stored}, off, most_go_arounds=0, device=CPU)
    assert order == [0]
    with pytest.raises(ValueError, match="negative"):
        Loop(executor_inputs(load_signals(directory, "train")[0], load_candidates(directory)["KXXX"]),
             [load_candidates(directory)["KXXX"]], ["A320"], [100.0], _params(), words, interval_s=4.0,
             most_go_arounds=-1, device=CPU)


@pytest.mark.parametrize("interval_s", [2.0, 8.0])
def test_the_start_check_runner_says_stored_sentences_through_the_start(tmp_path, monkeypatch, interval_s):
    """R53 (§12.2 item 7): the artefact's stored sentences said through the start give back their states, are done at
    their last row and time out as stored; a flight off its stored states fails the check."""
    from ts_transformer.experiments import closed_loop_start_check as runner

    directory, words, _, _, _ = _artefact(tmp_path, monkeypatch, interval_s)
    (row,) = runner.check_interval(directory, "train", interval_s, tmp_path / "executor", words, per_airport=0,
                                   seed=1337, chunk=8, device=CPU)
    assert row["same_rows"] and row["position_m"] == 0.0 and row["other_columns"] == 0.0 and runner.passes(row)
    assert not runner.passes({**row, "position_m": 2e-6}) and not runner.passes({**row, "done_at_last_row": False})
    assert row["outcome_as_stored"] and not runner.passes({**row, "outcome_as_stored": False})          # D74


def test_the_start_check_samples_each_airport_alike():
    from ts_transformer.experiments.closed_loop_start_check import sample

    airports = ["A"] * 5 + ["B"] * 3
    chosen = sample(airports, 2, 1337)
    assert len(chosen) == 4 and sorted(airports[k] for k in chosen) == ["A", "A", "B", "B"] and chosen == sorted(chosen)
    assert sample(airports, 0, 1337) == list(range(8)) and sample(airports, 2, 1337) == chosen
    with pytest.raises(ValueError, match="fewer than 4"):
        sample(airports, 4, 1337)
    with pytest.raises(ValueError, match="negative"):
        sample(airports, -1, 1337)


def test_the_start_check_runner_exits_1_on_a_failed_flight_and_never_overwrites(tmp_path, monkeypatch):
    from ts_transformer.experiments import closed_loop_start_check as runner

    monkeypatch.setattr(closed_loop, "open_closed_loop",
                        lambda instructions, executor: (_params(), {"sha256": "e"}, None))
    good = {"dataset_id": "KXXX:a", "same_rows": True, "position_m": 0.0, "other_columns": 0.0,
            "done_at_last_row": True, "timed_out_as_stored": True, "outcome_as_stored": True}
    argv = ["--instructions", str(tmp_path), "--executor", str(tmp_path), "--split", "train", "--row-interval-s", "2"]
    for name, rows, code in (("ok", [good], 0), ("bad", [good, {**good, "dataset_id": "KXXX:b", "same_rows": False,
                                                                     "position_m": None, "other_columns": None}], 1)):
        monkeypatch.setattr(runner, "check_interval", lambda *a, rows=rows, **k: rows)
        assert runner.main([*argv, "--out", str(tmp_path / name)]) == code
    with pytest.raises(SystemExit):
        runner.main([*argv, "--out", str(tmp_path / "ok")])


# --- takeovers (multi-aircraft control D232, §6.5 item 1) ---

TAKEN_K = 3                                         # the given rows of the takeover tests


def _taken(directory, stored, tmp_path, interval_s, given, *, most_go_arounds=1):
    """A start of ``stored`` (one flight, unmoved) with ``given`` rows K (None: the start without takeovers)."""
    opened = start_module.Start(directory, "train", interval_s, tmp_path / "executor")
    return opened.moved({0: stored}, {0: NO_MOVE}, most_go_arounds=most_go_arounds, device=CPU,
                        **({} if given is None else {"given": {0: given}}))


def _around(stored, words):
    """``stored`` with a go-around (climb to and hold 1,500 m: a level class, the speed word in force kept) said at its Δ
    row `GO_AROUND_ROW` and its runway said again at the next row, which holds the level (D232's tests); the stored
    rows keep their positions."""
    climb = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    climb[[RUNWAY, ALTITUDE]] = (RUNWAY_GO_AROUND, words.level_class(words.altitude_index(1500.0)))
    went = stored.rows.grid.astype(np.int64)
    went[GO_AROUND_ROW] = climb
    went[GO_AROUND_ROW + 1] = UNCHANGED
    went[GO_AROUND_ROW + 1, RUNWAY] = 0
    placed = stored.rows.positions.copy()
    placed[GO_AROUND_ROW] = middle_positions(climb, words)
    placed[GO_AROUND_ROW + 1] = np.nan
    return replace(stored, rows=replace(stored.rows, grid=went.astype(stored.rows.grid.dtype), positions=placed))


def _merged(row: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """``row`` written over the words in force ``seed``: the first row a taken-over flight's executor hears."""
    return np.where(row == UNCHANGED, seed, row)


def test_d232_every_k_zero_is_the_start_without_takeovers_bit_for_bit(tmp_path, monkeypatch):
    """D232: a start given every K 0 is the start without takeovers — the inputs, time limit, observed rows, the words
    in force (no seed), the states of every row and the outcome, bit for bit."""
    directory, words, batch, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    plain, _, observed = _taken(directory, stored, tmp_path, 4.0, None)
    zero, _, zero_observed = _taken(directory, stored, tmp_path, 4.0, 0)
    for f in fields(FlightInputs):
        assert _same_bits(getattr(plain.executor.inputs, f.name), getattr(zero.executor.inputs, f.name)), f.name
    assert torch.equal(plain.executor.time_limit_s, zero.executor.time_limit_s)
    assert np.array_equal(observed[0], zero_observed[0])
    assert zero.given.tolist() == [0] and zero.grammar == [None] and (zero.spoken.seed == UNCHANGED).all()
    assert not zero.executor.staggered and not zero.spoken.staggered
    for k in range(len(stored.rows.grid)):
        a, done = _stored_step(plain, stored, k)
        b, _ = _stored_step(zero, stored, k)
        assert np.array_equal(a, b)
    assert done[0] and plain.outcome(0) == zero.outcome(0)


def test_d232_a_taken_over_flight_starts_at_its_row_with_the_readings_words_in_force(tmp_path, monkeypatch):
    """D232 item 1: a flight taken over K rows on starts from the observed state K Δ rows after its first predicted step
    by the start rule; its observed rows given back reach that row (the stored sentence's before its first predicted
    step); its time limit is a flight's not taken over less the given rows' time; its words in force, grammar and
    go-arounds are those of the closed-loop reading after the sentence's first K rows (the start said them: the same
    flown states)."""
    from labeller.flights import observed_rows, start_state
    from ts_transformer.tests.support import START_RULE

    directory, words, batch, stored, anchor = _moved_artefact(tmp_path, monkeypatch)
    signals, geometry, params = batch.observed[0], batch.geometries[0], _params()
    taken, _, observed = _taken(directory, stored, tmp_path, 4.0, TAKEN_K)
    every = int(round(4.0 / words.spec.step_s))
    row = anchor + TAKEN_K * every
    mass = float(taken.executor.inputs.initial_state[0, 6])
    assert np.array_equal(taken.executor.inputs.initial_state[0].numpy(), start_state(signals, row, START_RULE, geometry,
                                                                                      mass))
    first = stored.rows.start * every
    assert observed[0].shape == ((stored.rows.start + TAKEN_K) * every, 6)
    assert np.array_equal(observed[0][:first], stored.rows.states[:first])
    assert np.array_equal(observed[0], observed_rows(signals, stored.rows.first_row + np.arange(len(observed[0])),
                                                     START_RULE, geometry))
    plain, _, _ = _taken(directory, stored, tmp_path, 4.0, None)
    limit = float(plain.executor.time_limit_s[0]) - (row - anchor) * words.spec.step_s
    assert float(taken.executor.time_limit_s[0]) == pytest.approx(limit, rel=0, abs=1e-9)
    assert taken.given.tolist() == [TAKEN_K] and taken.executor.staggered
    for k in range(TAKEN_K):
        _stored_step(plain, stored, k)
    assert taken.grammar[0] == plain.grammar[0] and taken.go_arounds[0] == plain.go_arounds[0]
    _stored_step(plain, stored, TAKEN_K)
    for k in range(TAKEN_K):
        assert not taken.started()[0]
        middle_step(taken, _not_heard(words)[None, :])          # not read before its start
    assert taken.started()[0]
    _stored_step(taken, stored, TAKEN_K)
    assert torch.equal(taken.spoken.value, plain.spoken.value) and torch.equal(taken.spoken.runway, plain.spoken.runway)


def test_a_flight_taken_over_late_keeps_the_time_its_record_allows(tmp_path, monkeypatch):
    """A flight taken over one 2 s row before the end of its labelled sentence: its time limit is the one from its first
    predicted step less the given rows' time (`Start.time_limit_s`), far more than the row left × the timeout factor, and
    it does not time out at that old limit (the user, 2026-11-15: EDV4666 timed out 12 s after a late takeover)."""
    directory, words, batch, stored, anchor = _moved_artefact(tmp_path, monkeypatch, 2.0)
    params, step_s = _params(), words.spec.step_s
    rows = len(batch.readings[0].words)
    given = rows - anchor - 1                                # one 2 s row of the labelled sentence left
    assert given < len(stored.rows.grid)
    taken, _, _ = _taken(directory, stored, tmp_path, 2.0, given)
    limit = (rows - anchor) * step_s * params.timeout_factor - given * step_s     # Δ 2 s: a Δ row is a 2 s row
    assert float(taken.executor.time_limit_s[0]) == pytest.approx(limit, rel=0, abs=1e-9)
    assert limit > 10 * step_s * params.timeout_factor                       # the old limit: 1 row × the factor
    grid, unchanged = stored.rows.grid.astype(np.int64), np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    k = 0
    while not bool(taken.executor.done[0]):
        assert k < 5000, "never done"
        said = _not_heard(words) if k < given else (grid[k] if k < len(grid) else unchanged)
        middle_step(taken, said[None, :])
        k += 1
    assert taken.outcome(0).outcome != TIMEOUT


def test_d232_a_flight_taken_over_flies_as_one_started_there_with_its_words_in_force_as_its_first_row(tmp_path, monkeypatch):
    """D232 §6.5 tests: a flight started K rows on flies what a flight started there with its words in force as its
    first row flies (the model's first row written over them) — states within STATE_BOUND_M; done, time limit, end
    cycle, record and outcome exact."""
    directory, words, batch, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    taken, _, _ = _taken(directory, stored, tmp_path, 4.0, TAKEN_K)
    seed, seed_at = taken.spoken.seed[0].copy(), taken.spoken.seed_positions[0].copy()
    reference = Loop(taken.executor.inputs, [batch.geometries[0]], ["A320"],
                     [float(taken.executor.time_limit_s[0])], _params(), words, interval_s=4.0, most_go_arounds=1,
                     device=CPU)
    grid = stored.rows.grid.astype(np.int64)
    assert (grid[TAKEN_K] == UNCHANGED).any()           # the model's first row leaves columns to the seed
    unchanged = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    for _ in range(TAKEN_K):
        middle_step(taken, _not_heard(words)[None, :])
    taken_rows, reference_rows, k = [], [], TAKEN_K
    while not bool(taken.executor.done[0]):
        assert k < 5000, "never done"
        said = grid[k] if k < len(grid) else unchanged
        said_at = stored.rows.positions[k] if k < len(grid) else np.full(len(COLUMNS), np.nan)
        a, _ = taken.step(said[None, :], said_at[None, :])
        if k == TAKEN_K:                    # the seed's words at the seed's positions, unless a position alone is said
            said, said_at = _merged(said, seed), np.where((said == UNCHANGED) & np.isnan(said_at), seed_at, said_at)
        b, _ = reference.step(said[None, :], said_at[None, :])
        taken_rows.append(a)
        reference_rows.append(b)
        k += 1
    _same_flight(reference_rows, reference, 0, taken_rows, taken, 0, layouts_differ=True)
    _same_record(reference, 0, taken, 0, layouts_differ=True)


def test_d232_a_go_around_said_at_a_taken_over_flights_first_row_is_heard_and_counted(tmp_path, monkeypatch):
    """D232: the model's first row after the given rows may say a go-around (the seed's runway stays in force); the
    executor hears it (its time limit extended), and the bound of go-arounds counts it with the given ones."""
    from executor.executor import GO_AROUND_EXTRA_S

    directory, words, batch, stored, _ = _moved_artefact(tmp_path, monkeypatch, 2.0)
    taken, _, _ = _taken(directory, stored, tmp_path, 2.0, GO_AROUND_ROW)
    seed = taken.spoken.seed[0].copy()
    climb = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    climb[[RUNWAY, ALTITUDE]] = (RUNWAY_GO_AROUND, words.altitude_index(1500.0))
    limit = float(taken.executor.time_limit_s[0])
    for _ in range(GO_AROUND_ROW):
        middle_step(taken, _not_heard(words)[None, :])
    middle_step(taken, climb[None, :])
    assert taken.go_arounds[0] == 1 and taken.grammar[0].go_around
    assert int(taken.spoken.runway[0]) == seed[RUNWAY] and int(taken.spoken.value[0, RUNWAY]) == RUNWAY_GO_AROUND
    middle_step(taken, np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64))
    assert float(taken.executor.time_limit_s[0]) == limit + GO_AROUND_EXTRA_S
    again = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    again[0, RUNWAY] = 0
    middle_step(taken, again)
    second = np.full((1, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    second[0, RUNWAY] = RUNWAY_GO_AROUND                # 1500 m and the climb in force still: "go-around" alone (rule 7)
    middle_step(taken, second)                                  # beyond the most: flown, no more time (the bound is the speaker's)
    assert taken.go_arounds[0] == 2 and float(taken.executor.time_limit_s[0]) == limit + GO_AROUND_EXTRA_S


def test_d232_a_copy_and_a_join_of_a_taken_over_loop_fly_as_the_original(tmp_path, monkeypatch):
    """D232 §6.5 tests: a copy of a loop taken while a taken-over flight has not started keeps its given rows and words
    in force, and so does a join (`Loop.together`); flown on with the same words, each flies what the original flies."""
    directory, words, batch, stored, _ = _moved_artefact(tmp_path, monkeypatch)
    taken, _, _ = _taken(directory, stored, tmp_path, 4.0, TAKEN_K)
    middle_step(taken, _not_heard(words)[None, :])
    copy = taken.copy([0, 0])
    joined = Loop.together([(taken, [0], 0)], CPU)
    assert copy.given.tolist() == [TAKEN_K, TAKEN_K] and joined.given.tolist() == [TAKEN_K]
    assert np.array_equal(copy.spoken.seed, np.stack([taken.spoken.seed[0]] * 2))
    assert copy.grammar == [taken.grammar[0]] * 2 and joined.grammar == taken.grammar
    grid = stored.rows.grid.astype(np.int64)
    unchanged = np.full(len(COLUMNS), UNCHANGED, dtype=np.int64)
    flown = {"taken": [], "copy": [], "joined": []}
    for k in range(1, len(grid) + 40):
        said = _not_heard(words) if k < TAKEN_K else (grid[k] if k < len(grid) else unchanged)
        for name, loop in (("taken", taken), ("copy", copy), ("joined", joined)):
            if not bool(loop.executor.done.all()):
                rows, _ = middle_step(loop, np.stack([said] * len(loop.geometries)))
                flown[name].append(rows)
    for name, loop in (("copy", copy), ("joined", joined)):
        for b in range(len(loop.geometries)):
            _same_flight(flown["taken"], taken, 0, flown[name], loop, b)
            _same_record(taken, 0, loop, b)


def test_d232_a_takeover_is_refused_outside_the_sentence_with_a_go_around_in_force_or_beyond_the_most(tmp_path,
                                                                                                      monkeypatch):
    """D232: refused by name — K not within the sentence's said rows but its last, a start at or after the end of the
    labelled sentence, a moved start, a go-around in force at the start (not taken over), more go-arounds given than
    the most."""
    from ts_transformer.autopilot.start import takeover_of

    directory, words, batch, stored, anchor = _moved_artefact(tmp_path, monkeypatch, 2.0)
    geometry = batch.geometries[0]
    grid = stored.rows.grid.astype(np.int64)
    for k in (len(grid), len(grid) + 3):
        with pytest.raises(ValueError, match="not within the sentence"):
            takeover_of(stored, k, words, geometry)
    with pytest.raises(ValueError, match="not within the sentence"):
        _taken(directory, stored, tmp_path, 2.0, -1)
    late = len(batch.readings[0].words) - anchor             # 2 s rows: one a Δ row at 2 s
    assert late < len(grid)                                  # the flown sentence outlasts the labelled one here
    with pytest.raises(ValueError, match="no time is left"):
        _taken(directory, stored, tmp_path, 2.0, late)
    opened = start_module.Start(directory, "train", 2.0, tmp_path / "executor")
    with pytest.raises(ValueError, match="taken over is not moved"):
        opened.moved({0: stored}, {0: Move(turn_deg=5.0)}, most_go_arounds=1, device=CPU, given={0: 2})
    around = _around(stored, words)
    with pytest.raises(ValueError, match="go-around is in force"):
        takeover_of(around, GO_AROUND_ROW + 1, words, geometry)
    assert takeover_of(around, GO_AROUND_ROW + 2, words, geometry).go_arounds == 1
    with pytest.raises(ValueError, match="more go-arounds than the most 0"):
        _taken(directory, around, tmp_path, 2.0, GO_AROUND_ROW + 2, most_go_arounds=0)


def test_d232_the_reason_a_flight_is_not_taken_over_is_the_one_its_start_refuses_it_for(tmp_path, monkeypatch):
    """D232, MC19: `Start.not_taken_over` gives, before the start, the reason `Start.moved` or its loop refuses a
    takeover for — the said rows ending at the start, no time left in the labelled sentence, a go-around in force, more
    given go-arounds than the most — and None where it starts the flight; `in_force_after` holds the words in force that
    `takeover_of` starts it with."""
    from ts_transformer.autopilot.start import (
        GO_AROUND_IN_FORCE, GO_AROUNDS_BEYOND_MOST, NO_TIME_LEFT, SAID_ROWS_END, in_force_after, takeover_of,
    )

    directory, words, batch, stored, anchor = _moved_artefact(tmp_path, monkeypatch, 2.0)
    geometry = batch.geometries[0]
    opened = start_module.Start(directory, "train", 2.0, tmp_path / "executor")
    late = len(batch.readings[0].words) - anchor
    for k in (late, len(stored.rows.grid)):                  # the labelled sentence ends first here
        assert opened.not_taken_over(0, stored, k, most_go_arounds=1) == NO_TIME_LEFT
        with pytest.raises(ValueError, match="no time is left"):
            _taken(directory, stored, tmp_path, 2.0, k)
    short = replace(stored, rows=replace(stored.rows, grid=stored.rows.grid[:late - 1]))   # said rows end first
    assert opened.not_taken_over(0, short, late - 1, most_go_arounds=1) == SAID_ROWS_END
    with pytest.raises(ValueError, match="not within the sentence"):
        _taken(directory, short, tmp_path, 2.0, late - 1)
    around = _around(stored, words)
    assert opened.not_taken_over(0, around, GO_AROUND_ROW + 1, most_go_arounds=1) == GO_AROUND_IN_FORCE
    with pytest.raises(ValueError, match="go-around is in force"):
        _taken(directory, around, tmp_path, 2.0, GO_AROUND_ROW + 1)
    assert opened.not_taken_over(0, around, GO_AROUND_ROW + 2, most_go_arounds=0) == GO_AROUNDS_BEYOND_MOST
    with pytest.raises(ValueError, match="more go-arounds than the most 0"):
        _taken(directory, around, tmp_path, 2.0, GO_AROUND_ROW + 2, most_go_arounds=0)
    for sentence, k in ((stored, 2), (around, GO_AROUND_ROW + 2)):
        assert opened.not_taken_over(0, sentence, k, most_go_arounds=1) is None
        _taken(directory, sentence, tmp_path, 2.0, k)                       # started
        assert in_force_after(sentence, k, words, geometry) == takeover_of(sentence, k, words, geometry).grammar
    assert opened.start_row_of(stored, 2) == stored.rows.first_row + (start_module.start_row(2.0) + 2) * 1
