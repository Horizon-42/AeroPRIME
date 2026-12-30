"""Taken-over aircraft in stage C's window loop (multi-aircraft control D232, §6.5 item 5; MC18): on A26's synthetic
flight (the fixture of `test_window_loop`), a window whose anchor is the flight, with a copy of it recorded K Δ
steps before it — taken over at the anchor's first predicted step t0 after its K given rows — and a copy that joins
`AFTER` steps after it (one stored sentence; each copy's start the start's for its K: the executor reads no absolute
time)."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest
import torch

from ts_transformer.autopilot.conformance import STATE_BOUND_M
from executor.inputs import FlightInputs
from ts_transformer.autopilot.start import Loop, Start, takeover_of
from traffic_windows.motion import NO_MOVE
from ts_transformer.campaign.window_loop import LoopInputs, WindowLoop
from vocabulary.words import COLUMNS, RUNWAY, RUNWAY_GO_AROUND
from ts_transformer.post.reward import reward
from traffic_windows.scene import Joined
from ts_transformer.prior.speaker import ABSENT, GIVEN, MOST_GO_AROUNDS, NUMBERS_PER_ROW, OBSERVED, SAID
from ts_transformer.tests import test_start
from ts_transformer.tests.test_window_loop import CPU, DELTA, _with_module, setup  # noqa: F401
from ts_transformer.tests.test_post_window_multi import _numbers, _utc_s, _utc_text

#: The taken-over copy's given rows K (it is recorded K Δ steps before the anchor), and the later copy's join step after
#: the anchor's.
TAKEN, AFTER = 3, 6


def _window(s, tmp_path, taken=TAKEN, sentence=None, given=None):
    """The window of the anchor, a copy recorded ``taken`` Δ steps before it and a copy ``AFTER`` steps after it, and
    ``loop_of(model, **options)``: its window loop, each commanded aircraft with the closed-loop sentence ``sentence``
    (the stored one when not given), started after its given rows ``given`` (the window's when not given)."""
    (window,) = s["windows"]
    anchor = window.commanded
    offsets = (0, -taken, AFTER)
    records = [anchor] + [anchor.shifted(step * DELTA, DELTA, key=f"{anchor.key}+c{k}")
                          for k, step in enumerate(offsets) if k]
    multi = replace(window, joined=tuple(Joined(record, k) for k, record in enumerate(records) if k))
    entry = _utc_s(s["flights"][0]["entry_time_utc"])
    flights = {k: {**s["flights"][0], "dataset_id": record.key, "entry_time_utc": _utc_text(entry + step * DELTA)}
               for k, (record, step) in enumerate(zip(records, offsets))}
    sentence = s["stored"] if sentence is None else sentence

    def loop_of(model, **options):
        rows = multi.given_rows() if given is None else np.asarray(given)
        opened = Start(s["directory"], "train", DELTA, tmp_path / "executor")
        starts = [opened.moved({0: sentence}, {0: NO_MOVE}, most_go_arounds=MOST_GO_AROUNDS, device=CPU,
                               given={0: int(k)}) for k in rows]
        inputs = FlightInputs(**{f.name: torch.cat([getattr(loop.executor.inputs, f.name) for loop, _, _ in starts])
                                 for f in fields(FlightInputs)})
        loop = Loop(inputs, [s["geometry"]] * 3, ["A320"] * 3,
                    [float(loop.executor.time_limit_s[0]) for loop, _, _ in starts], test_start._params(), s["words"],
                    interval_s=DELTA, most_go_arounds=MOST_GO_AROUNDS, device=CPU, join_ticks=multi.join_steps(),
                    takeovers=[takeover_of(sentence, int(k), s["words"], s["geometry"]) if k else None for k in rows])
        return WindowLoop(model, loop, [0, 1, 2], [multi], LoopInputs(sentences={k: sentence for k in range(3)},
                          flights=flights, geometries=s["geometries"], finals=s["finals"], words=s["words"],
                          interval_s=DELTA, variant="full", edges_reference=s["reference"],
                          faults={s["geometry"].code: {}}, device=CPU),
                          observed={k: observed[0] for k, (_, _, observed) in enumerate(starts)}, **options)

    return multi, loop_of


def _said_numbers(loop, numbers):
    """The numbers of the loop's next row: five from each row's source where it is said (`WindowLoop.finish`)."""
    return np.stack([n.random(NUMBERS_PER_ROW) if said else np.zeros(NUMBERS_PER_ROW)
                     for n, said in zip(numbers, loop.speaking.said_now())])


def test_d232_a_windows_steps_begin_at_the_earliest_row_0_of_its_commanded_aircraft(setup, tmp_path):
    """D232: a commanded aircraft recorded before the anchor is taken over at the anchor's first predicted step after
    its given rows K (the Δ rows from its own first predicted step to the anchor's); the window's steps begin at its row
    0, the anchor's row 0 stays its identity's; a window without one keeps the anchor's row 0 as its step 0 and every
    K 0."""
    s = setup
    multi, _ = _window(s, tmp_path)
    (window,) = s["windows"]
    assert multi.row0_s == window.row0_s and multi.step0_s == window.row0_s - TAKEN * DELTA
    assert multi.join_steps().tolist() == [TAKEN, 0, TAKEN + AFTER] and multi.given_rows().tolist() == [0, TAKEN, 0]
    assert multi.step_s(TAKEN) == multi.row0_s
    later = replace(window, joined=multi.joined[1:])
    assert later.step0_s == later.row0_s and later.join_steps().tolist() == [0, AFTER]
    assert later.given_rows().tolist() == [0, 0]
    assert window.step0_s == window.row0_s and window.given_rows().tolist() == [0]


def test_d232_a_taken_over_aircraft_is_read_at_its_given_rows_as_observed_and_said_from_t0(setup, tmp_path):
    """D232 §6.5 item 5: the taken-over aircraft is observed, then given its K rows, then said from the anchor's first
    predicted step t0; at a given row the window reads it at its record's state with the words in force of its given
    words; nothing is said before t0, so nothing answers for a loss before it; its tokens are kept at every row of its
    own; its result holds its given rows (``given``: its given words, its record's states); its sample asks its said
    rows only."""
    s = setup
    multi, loop_of = _window(s, tmp_path)
    loop = loop_of(_with_module(s["base"]))
    speaking = loop.speaking
    start, every = speaking.start, speaking.every
    t0 = TAKEN + start
    numbers = _numbers(3)
    joins = multi.join_steps()
    given_read = 0
    while speaking.alive.any():
        t, roles = speaking.t, speaking.roles()
        for b, (join, k) in enumerate(zip(joins, multi.given_rows())):
            own = t - join
            role = ABSENT if own < 0 else OBSERVED if own < start else GIVEN if own < start + k else SAID
            assert roles[b] == role or not speaking.alive[b], (t, b)
        if roles[1] == GIVEN:                       # read as at an observed row, with its given words in force
            own = loop._own(1)
            row = int(t - joins[1]) * every
            assert np.array_equal(np.asarray(own.at), speaking.observed[1, row, :3])
            in_force = speaking.in_force(1)
            assert own.runway_index == (in_force.runway if in_force is not None else -1)
            assert own.go_around == (in_force.go_around if in_force is not None else False)
            given_read += 1
        loop.step(_said_numbers(loop, numbers))
    assert given_read == TAKEN
    results = loop.results()
    assert [r.given for r in results] == [0, TAKEN, 0]
    assert all(r.loss_step is None or r.loss_step > t0 for r in results)        # judged at a row flown to after t0
    taken = results[1]
    assert np.array_equal(taken.words[:TAKEN], s["stored"].rows.grid[:TAKEN])
    assert np.array_equal(taken.states[: (start + TAKEN) * every], speaking.observed[1, : (start + TAKEN) * every])
    assert taken.go_arounds == int((taken.words[TAKEN:, RUNWAY] == RUNWAY_GO_AROUND).sum())
    ((sentence, permitted, tokens),) = loop.samples("train", [1])
    assert sentence.given == TAKEN and permitted.time_s.shape == (1, len(taken.words) - TAKEN)
    assert len(tokens) == len(sentence.time_s)


def test_d232_a_taken_over_aircrafts_reward_counts_the_go_arounds_said_after_t0_only(setup, tmp_path):
    """D232: a go-around in a taken-over aircraft's given rows is context — in its words, not in its result's go-arounds
    or reward (its said rows are what it is rewarded for)."""
    s = setup
    taken = test_start.GO_AROUND_ROW + 2
    _, loop_of = _window(s, tmp_path, taken=taken, sentence=test_start._around(s["stored"], s["words"]))
    loop = loop_of(_with_module(s["base"]))
    result = loop.run(_numbers(3))[1]
    assert result.given == taken and int((result.words[:taken, RUNWAY] == RUNWAY_GO_AROUND).sum()) == 1
    assert result.go_arounds == int((result.words[taken:, RUNWAY] == RUNWAY_GO_AROUND).sum())
    assert result.reward == reward(result.outcome, result.go_arounds, result.loss is not None)


def test_d232_a_copy_of_a_window_taken_in_the_given_rows_says_and_flies_what_it_does(setup, tmp_path):
    """D94 with a taken-over aircraft: a copy of the window taken while the aircraft is given its rows, flown on with
    the same numbers, says and flies what the original does, aircraft by aircraft."""
    s = setup
    _, loop_of = _window(s, tmp_path)
    loop = loop_of(_with_module(s["base"]))
    numbers = _numbers(3)
    for _ in range(loop.speaking.start + 1):
        loop.step(_said_numbers(loop, numbers))
    assert loop.speaking.roles().tolist() == [OBSERVED, GIVEN, ABSENT]
    states = [n.bit_generator.state for n in numbers]
    copy = loop.copy([0])
    original = loop.finish(numbers)
    twins = [np.random.default_rng() for _ in range(3)]
    for twin, state in zip(twins, states):
        twin.bit_generator.state = state
    copied = copy.finish(twins)
    for a, b in zip(copied, original):
        assert np.array_equal(a.words, b.words) and a.outcome == b.outcome and a.loss_step == b.loss_step
        assert a.given == b.given and np.allclose(a.states, b.states, rtol=0.0, atol=STATE_BOUND_M)


def test_d232_the_window_loop_refuses_a_loop_started_without_the_windows_given_rows(setup, tmp_path):
    """D232: the loop's given rows must be the window's (its taken-over aircraft started at t0)."""
    s = setup
    _, loop_of = _window(s, tmp_path, given=[0, 0, 0])
    with pytest.raises(ValueError, match="given rows are not the windows'"):
        loop_of(_with_module(s["base"]))


def test_d232_a_windows_loop_starts_each_aircraft_at_its_join_step_after_its_given_rows(setup, tmp_path):
    """D232, MC19: `round_settings.Context.start_loop` gives the start each commanded aircraft's join step and given rows K
    (the window's: `Window.join_steps`, `Window.given_rows`), every aircraft unmoved here; a batch without a taken-over
    aircraft gives no given rows (the start before D232)."""
    from types import SimpleNamespace

    from ts_transformer.campaign.round_settings import Context

    s = setup
    multi, _ = _window(s, tmp_path)
    seen = {}
    start = SimpleNamespace(moved=lambda sentences, moves, **options: seen.update(options, moves=moves) or "loop")
    from executor.variation import VariationSetting

    context = SimpleNamespace(splits={"train": {"sentences": dict.fromkeys(range(4), "sentence"), "start": start}},
                              device=CPU, variation=VariationSetting(5, 0.7))
    indices = list(multi.signal_indices)
    assert Context.start_loop(context, "train", [multi])(indices) == "loop"
    assert seen["given"] == dict(zip(indices, multi.given_rows().tolist())) and seen["given"][indices[1]] == TAKEN
    assert seen["join_ticks"] == dict(zip(indices, multi.join_steps().tolist()))
    assert seen["moves"] == dict.fromkeys(indices, NO_MOVE)
    assert seen["variation"] == VariationSetting(5, 0.7)          # the campaign's executor variation reaches the start
    later = replace(multi, joined=multi.joined[1:])
    seen.clear()
    Context.start_loop(context, "train", [later])(list(later.signal_indices))
    assert "given" not in seen and seen["join_ticks"] == dict(zip(later.signal_indices, later.join_steps().tolist()))
