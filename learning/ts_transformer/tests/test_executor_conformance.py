"""The executor checked by what it flies (`autopilot/conformance.py`, runner `conformance --executor`, vocabulary §7.2): a flight flown
again matches its reference, the bounds are where they are said to be, every discrete difference is named, a changed law
is found, the reference is bound to its spec and flights, and the check runs where the spec is opened (D73)."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from geokit import METRES_PER_DEG_LAT
from executor.frame import ALT, LAT, LON, PSI
from ts_transformer.autopilot import conformance
from executor.inputs import FlightInputs
from vocabulary.words import Words
from ts_transformer.tests.support import fly_legs, instruction_flight, instruction_spec, middle_positions, middle_say
from executor.sentence import Seed
from ts_transformer.tests.test_autopilot import DOWNWIND_BASE_FINAL, _batch, _downwind, _fly_sentence, _params, _physics


def _flown(params=None):
    signals = instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, 1110.0, -400.0, 0.0))
    flown, verdict, _ = _fly_sentence(signals, params=params)
    return conformance.flight_results(flown, [verdict])[0]


def _compare(reference, flown, mode="batch"):
    difference = conformance.Difference(expected=1)
    conformance.compare(reference, flown, difference, "KXXX:f1", bounds_m=conformance.STATE_BOUNDS_M[mode])
    return difference


def _with(result, **arrays):
    return replace(result, **arrays)


def test_a_flight_flown_again_by_the_same_code_matches_its_reference_through_the_files(tmp_path):
    first = _flown()
    conformance.save_results(tmp_path / "reference.npz", [first])
    verdicts = json.loads(json.dumps([first.verdict]))                    # as the reference file holds them
    stored = conformance.load_results(tmp_path / "reference.npz", verdicts)[0]
    difference = _compare(stored, _flown())
    assert difference.passed and difference.flights == 1
    assert (difference.horizontal_m, difference.vertical_m, difference.other) == (0.0, 0.0, 0.0)
    assert stored.done == first.done and len(stored.states) == first.done + 2
    with pytest.raises(FileExistsError):                                  # written once
        conformance.save_results(tmp_path / "reference.npz", [first])


def test_states_and_floats_pass_inside_the_bounds_and_fail_outside():
    reference = _flown()
    k = reference.done // 2

    def moved(column, by):
        states = reference.states.copy()
        states[k, column] += by
        return _with(reference, states=states)

    metre_in_lat = 1.0 / METRES_PER_DEG_LAT
    assert _compare(reference, moved(LAT, 0.5 * conformance.STATE_BOUND_M * metre_in_lat)).passed
    outside = _compare(reference, moved(LAT, 2.0 * conformance.STATE_BOUND_M * metre_in_lat))
    assert not outside.passed and "horizontally" in outside.mismatches["KXXX:f1"][0]
    assert outside.horizontal_m == pytest.approx(2.0 * conformance.STATE_BOUND_M, rel=1e-3)
    assert _compare(reference, moved(ALT, 0.5 * conformance.STATE_BOUND_M)).passed
    assert not _compare(reference, moved(ALT, 2.0 * conformance.STATE_BOUND_M)).passed
    commands = reference.commands.copy()
    commands[k, 0] += 0.5 * conformance.ROUNDOFF
    assert _compare(reference, _with(reference, commands=commands)).passed
    commands[k, 0] += 2.0 * conformance.ROUNDOFF
    far = _compare(reference, _with(reference, commands=commands))
    assert ["a float" in p for p in far.mismatches["KXXX:f1"]] == [True]


def test_every_discrete_difference_is_named():
    reference = _flown()
    k = reference.done // 2
    modes = {**reference.modes, "go_around": reference.modes["go_around"].copy()}
    modes["go_around"][k] = ~modes["go_around"][k]
    assert _compare(reference, _with(reference, modes=modes)).mismatches["KXXX:f1"] == [
        f"mode go_around differs at cycle {k} (1 cycles)"]
    runway = reference.runway.copy()
    runway[k:] = 1
    assert _compare(reference, _with(reference, runway=runway)).mismatches["KXXX:f1"] == [
        f"the runway in force differs at cycle {k} ({reference.done + 1 - k} cycles)"]
    shorter = _with(reference, done=reference.done - 1, states=reference.states[:-1],
                    **{f: getattr(reference, f)[:-1] for f in ("commands", "wanted", "sentence_s", "runway")},
                    limits={k: v[:-1] for k, v in reference.limits.items()},
                    modes={k: v[:-1] for k, v in reference.modes.items()})
    assert any("done at cycle" in p for p in _compare(reference, shorter).mismatches["KXXX:f1"])
    verdict = json.loads(json.dumps(reference.verdict))
    verdict["end_row"] += 1
    assert any(p.startswith("verdict .end_row") for p in
               _compare(reference, _with(reference, verdict=verdict)).mismatches["KXXX:f1"])


def test_a_verdict_s_floats_carry_the_roundoff_and_its_other_entries_none():
    found: list[str] = []
    conformance._verdict_differences({"x": 1.0, "nan": float("nan"), "n": 3, "w": [True]},
                                     {"x": 1.0 + 0.5 * conformance.ROUNDOFF, "nan": float("nan"), "n": 3, "w": [True]},
                                     "", found)
    assert found == []
    conformance._verdict_differences({"x": 1.0, "n": 3, "w": [True], "only": 1},
                                     {"x": 1.0 + 2 * conformance.ROUNDOFF, "n": 4, "w": [False, True]}, "", found)
    assert found == [f"verdict .n: 3, 4", "verdict .only: only in one", f"verdict .w: 1 entries, 2",
                     "verdict .w[0]: True, False", f"verdict .x: 1.0, {1.0 + 2 * conformance.ROUNDOFF!r}"]


def test_a_nan_counts_where_both_have_one_and_fails_where_one_has_another_value():
    reference = _flown()
    states = reference.states.copy()
    states[-1, :] = np.nan
    both = _with(reference, states=states)
    assert _compare(both, both).passed
    assert any("NaN" in p for p in _compare(reference, both).mismatches["KXXX:f1"])
    infinite = states.copy()
    infinite[-1, ALT] = np.inf
    assert not _compare(both, _with(reference, states=infinite)).passed          # NaN against inf
    nan_lon = reference.states.copy()
    nan_lon[-1, LON] = np.nan
    moved = nan_lon.copy()
    moved[-1, LAT] += 1.0                                                      # a latitude apart beside a NaN longitude
    assert not _compare(_with(reference, states=nan_lon), _with(reference, states=moved)).passed


def test_a_heading_is_compared_round_the_circle():
    reference = _flown()
    states = reference.states.copy()
    states[1, PSI] = math.pi - 1e-12
    across = states.copy()
    across[1, PSI] = -math.pi + 1e-12
    assert _compare(_with(reference, states=states), _with(reference, states=across)).passed


def test_a_way_of_flying_that_drops_flights_or_cuts_them_short_does_not_pass():
    reference = _flown()
    assert not conformance.Difference(expected=2, flights=1).passed
    with pytest.raises(ValueError, match="not cut at its done cycle"):
        _compare(reference, _with(reference, states=reference.states[:-1]))


def test_every_way_of_flying_gives_the_same_flown_states(monkeypatch):
    """D57, vocabulary §5.9: the single-aircraft batch, the multi-aircraft batch (each flight from its own seeded
    start) and the single-flight executor say the words on the sentence's own rows and fly the same states — and so does
    the batch with every vertical path changed and the chart moved (``moved``, D81; its verdict not compared)."""
    from ts_transformer.tests.support import instruction_airport

    signals, reading = _downwind()
    one = _batch(signals, reading, 4.0)
    batch = replace(one, **{name: getattr(one, name) * 2 for name in (
        "indices", "signals", "observed", "readings", "sentences", "geometries", "typecodes", "groups")})
    inputs, _, _ = _physics(batch.signals[0], instruction_airport())
    monkeypatch.setattr(type(batch), "inputs", lambda self, rule, device, airframe="fleet": FlightInputs(
        *(torch.cat([getattr(inputs, f.name)] * 2) for f in dataclasses.fields(FlightInputs))))
    words = Words(instruction_spec())
    flown = {mode: fly(batch, _params(), words) for mode, fly in conformance.MODES.items()}
    assert set(flown) == {"batch", "staggered", "single", "moved"} and conformance.UNJUDGED == ("moved",)
    for mode in ("staggered", "single", "moved"):
        for j in range(2):
            ours = flown[mode][j]
            if mode in conformance.UNJUDGED:
                ours = replace(ours, verdict=flown["batch"][j].verdict)
            difference = _compare(flown["batch"][j], ours, mode)
            assert difference.passed, (mode, j, difference.mismatches)
            assert difference.horizontal_m < 1e-6 and difference.vertical_m < 1e-6


def _two_downwinds(monkeypatch):
    """The downwind flight twice, on Δ = 4 s, its inputs the flight's own."""
    from ts_transformer.tests.support import instruction_airport

    signals, reading = _downwind()
    one = _batch(signals, reading, 4.0)
    batch = replace(one, **{name: getattr(one, name) * 2 for name in (
        "indices", "signals", "observed", "readings", "sentences", "geometries", "typecodes", "groups")})
    inputs, _, _ = _physics(batch.signals[0], instruction_airport())
    monkeypatch.setattr(type(batch), "inputs", lambda self, rule, device, airframe="fleet": FlightInputs(
        *(torch.cat([getattr(inputs, f.name)] * 2) for f in dataclasses.fields(FlightInputs))))
    return batch


def test_a_flight_taken_over_flies_alike_said_a_step_at_a_time_and_alone_with_its_seed(monkeypatch):
    """D232: the way ``taken_over`` — a flight taken over at a row of its sentence, its words in force before it its
    seed — flies the same in the window loop's batch (`Spoken`) and alone in the single-flight executor (the live
    executor's), a go-around heard as its first row too: the runway in force stays the seed's, in both."""
    from vocabulary.words import ALTITUDE, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED

    batch = _two_downwinds(monkeypatch)
    words = Words(instruction_spec())
    go_row = 14
    grid = batch.sentences[1].grid[:go_row + 1].copy()          # flight 1 says a go-around: taken over there
    grid[go_row] = UNCHANGED
    grid[go_row, [RUNWAY, ALTITUDE]] = (RUNWAY_GO_AROUND, words.altitude_index(1500.0))
    batch.sentences[1] = replace(batch.sentences[1], grid=grid, positions=middle_positions(grid, words))
    taken = conformance.taken_over(batch, words)
    first = [s.first_row for s in batch.sentences]
    every = 2                                                         # a Δ row of 4 s is two 2 s rows
    assert [s.first_row for s in taken.sentences] == [first[0] + conformance.TAKEN_OVER_ROW * every,
                                                      first[1] + go_row * every]
    assert taken.sentences[1].grid[0, RUNWAY] == RUNWAY_GO_AROUND
    assert (taken.sentences[1].seed.words != UNCHANGED).all() and taken.sentences[1].seed.words[RUNWAY] >= 0
    assert all((s.grid[0] == UNCHANGED).any() for s in taken.sentences)      # the seed fills the rest of row 0
    loop, alone = conformance.fly_taken_over(batch, _params(), words)
    assert int(loop[1].runway[0]) == int(taken.sentences[1].seed.words[RUNWAY])
    assert loop[1].modes["go_around"].any()
    for j in range(2):
        difference = _compare(loop[j], alone[j])
        assert difference.passed, (j, difference.mismatches)
        assert difference.horizontal_m < 1e-6 and difference.vertical_m < 1e-6


def test_a_seed_is_heard_as_spoken_hears_it():
    """`filled` with a seed gives, row by row, the words in force, when each was issued and the runway in force that
    `Spoken` holds after saying the same rows over the same seed: row 0 written over the seed, a go-around at row 0
    keeping the seed's runway, a later candidate taking over; a seed with a column missing is refused."""
    from executor.sentence import Seed, Spoken, filled
    from vocabulary.words import COLUMNS, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED

    words = Words(instruction_spec())
    seed = np.array([1, 3, 2, 4], dtype=np.int64)
    grid = np.full((5, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    grid[0, RUNWAY], grid[0, 2] = RUNWAY_GO_AROUND, 5
    grid[2, 1] = 6
    grid[3, RUNWAY] = 0
    value, _, issued, runway = filled(grid, middle_positions(grid, words), words,
                                      Seed(seed, middle_positions(seed, words)))
    spoken = Spoken(1, words, step_s=4.0, device=torch.device("cpu"),
                    seed=Seed(seed[None], middle_positions(seed[None], words)))
    for row in range(len(grid)):
        middle_say(spoken, grid[row][None])
        assert (spoken.value[0].numpy() == value[row]).all(), row
        assert (spoken.issued[0].numpy() == issued[row]).all(), row
        assert int(spoken.runway[0]) == int(runway[row]), row
    assert runway.tolist() == [1, 1, 1, 0, 0]
    with pytest.raises(ValueError, match="step 0 must write every column"):
        filled(grid, middle_positions(grid, words), words)
    with pytest.raises(ValueError, match="a seed is a word in every column"):
        seed = np.array([1, 3, UNCHANGED, 4])
        filled(grid, middle_positions(grid, words), words, Seed(seed, middle_positions(seed, words)))


def test_a_taken_over_flights_instructions_hold_its_seed_said_at_row_0():
    """What the judge reads of a taken-over flight (`replay.instructions_of` with its seed): the seed's words said at
    row 0 where row 0 says nothing, and a heading word's track under the runway in force — the seed's while a go-around
    said at row 0 is in force, a later candidate's after it."""
    from ts_transformer.autopilot import replay
    from vocabulary.words import COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED
    from ts_transformer.tests.support import instruction_airport

    words = Words(instruction_spec())
    one = instruction_airport()
    geometry = replace(one, candidates=(one.candidates[0], replace(one.candidates[0], course_deg=270.0)))
    courses = [c.course_deg for c in geometry.candidates]
    seed = np.array([1, 3, 2, 4], dtype=np.int64)
    grid = np.full((4, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    grid[0, RUNWAY] = RUNWAY_GO_AROUND
    grid[2, HEADING] = 5
    grid[3, [RUNWAY, HEADING]] = 0, 6
    said = {(i.row, i.column): i for i in replay.instructions_of(grid, middle_positions(grid, words), geometry, words,
                                                                 Seed(seed, middle_positions(seed, words)))}
    assert sorted(said) == [(0, c) for c in range(len(COLUMNS))] + [(2, HEADING), (3, RUNWAY), (3, HEADING)]
    assert said[0, RUNWAY].value == RUNWAY_GO_AROUND
    assert [said[0, c].value for c in range(1, len(COLUMNS))] == seed[1:].tolist()
    assert said[0, HEADING].info["target_deg"] == words.heading_track_deg(int(seed[HEADING]), courses[1])
    assert said[2, HEADING].info["target_deg"] == words.heading_track_deg(5, courses[1])
    assert said[3, HEADING].info["target_deg"] == words.heading_track_deg(6, courses[0])


def test_a_heading_position_said_alone_after_a_runway_word_is_read_under_the_new_course():
    """`replay.instructions_of` reads a heading word as the executor hears it (`laws.cpp` `word_error`: the course of the
    runway in force at the row): a position said alone after a runway word, its class said under the old runway, is a
    track under the new runway's course (the review of 2026-12-07)."""
    from ts_transformer.autopilot import replay
    from vocabulary.words import COLUMNS, HEADING, RUNWAY, UNCHANGED
    from ts_transformer.tests.support import instruction_airport

    words = Words(instruction_spec())
    one = instruction_airport()
    geometry = replace(one, candidates=(one.candidates[0], replace(one.candidates[0], course_deg=270.0)))
    courses = [c.course_deg for c in geometry.candidates]
    assert courses[0] != courses[1]
    grid = np.full((3, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    grid[0] = 1, 5, 2, 4
    grid[1, RUNWAY] = 0
    positions = middle_positions(grid, words)
    positions[2, HEADING] = 0.9
    said = {(i.row, i.column): i for i in replay.instructions_of(grid, positions, geometry, words)}
    assert said[0, HEADING].info["target_deg"] == pytest.approx((courses[1] + words.band_value(HEADING, 5, 0.5)) % 360)
    assert said[2, HEADING].info["target_deg"] == pytest.approx((courses[0] + words.band_value(HEADING, 5, 0.9)) % 360)


def moved_states(reference, column, by):
    """``reference`` with one state column moved by ``by`` at its middle cycle."""
    states = reference.states.copy()
    states[reference.done // 2, column] += by
    return _with(reference, states=states)


def test_the_moved_way_has_its_own_horizontal_bound(tmp_path, monkeypatch):
    """A33 (the user's choice): the way ``moved`` compares positions horizontally within `MOVED_HORIZONTAL_BOUND_M` (the
    chart moved sideways changes the rounding) and heights within `STATE_BOUND_M`, as every other way; every way has
    its bounds; the bounds are recorded with the reference."""
    assert set(conformance.STATE_BOUNDS_M) == set(conformance.MODES)
    reference = _flown()
    metre_in_lat = 1.0 / METRES_PER_DEG_LAT
    assert conformance.STATE_BOUND_M < 10.0 * conformance.STATE_BOUND_M < conformance.MOVED_HORIZONTAL_BOUND_M
    off = moved_states(reference, LAT, 10.0 * conformance.STATE_BOUND_M * metre_in_lat)
    assert not _compare(reference, off).passed and _compare(reference, off, "moved").passed
    assert not _compare(reference, moved_states(reference, LAT, 2.0 * conformance.MOVED_HORIZONTAL_BOUND_M
                                                * metre_in_lat), "moved").passed
    assert not _compare(reference, moved_states(reference, ALT, 10.0 * conformance.STATE_BOUND_M), "moved").passed
    # through the check: the same flown result passes as ``moved`` and is refused as ``batch``
    executor, _, batch = _spec_dir(tmp_path, monkeypatch, [reference])
    conformance.write_reference(executor, tmp_path / "instructions", batch=batch)
    monkeypatch.setattr(conformance, "MODES", {"batch": lambda b, p, w: [off], "moved": lambda b, p, w: [off]})
    checked = conformance.check(executor, tmp_path / "instructions", batch=batch)
    assert not checked.differences["batch"].passed and checked.differences["moved"].passed
    payload = json.loads((executor / conformance.DIRECTORY / "reference.json").read_text())
    assert payload["bounds"]["states_m"]["moved"] == [conformance.MOVED_HORIZONTAL_BOUND_M, conformance.STATE_BOUND_M]



def _spec_dir(tmp_path, monkeypatch, results, *, keys=("KXXX:f1",)):
    record = {"sha256": "s" * 64, "vocabulary_spec_sha256": "v" * 64, "source": {}}
    monkeypatch.setattr(conformance.replay, "open_spec",
                        lambda executor, instructions: (_params(), record, Words(instruction_spec())))
    monkeypatch.setattr(conformance, "git_state", lambda: {"head": "h", "dirty": True})
    monkeypatch.setattr(conformance, "MODES", {"batch": lambda batch, params, words: results})
    monkeypatch.setattr(conformance, "PAIRED", {})
    monkeypatch.setattr(conformance, "input_digests", lambda batch, params, words: [f"in-{s.dataset_id}"
                                                                                     for s in batch.signals])
    batch = SimpleNamespace(signals=[SimpleNamespace(dataset_id=k) for k in keys], drawn={"split": "train"})
    executor = tmp_path / "executor"
    executor.mkdir()
    return executor, record, batch


def test_the_reference_is_written_once_and_checked_against_its_own_spec_and_flights(tmp_path, monkeypatch):
    """D73: written in the run that writes the spec (a dirty tree too: the commit is recorded, as information) and flown
    again by the check, with no record and no digest of code."""
    results = [_flown()]
    executor, record, batch = _spec_dir(tmp_path, monkeypatch, results)
    instructions = tmp_path / "instructions"
    directory = conformance.write_reference(executor, instructions, batch=batch)
    payload = json.loads((directory / "reference.json").read_text())
    assert payload["schema"] == conformance.REFERENCE_SCHEMA and payload["flights"] == ["KXXX:f1"]
    assert payload["flown_by"] == "batch" and payload["git"] == {"head": "h", "dirty": True}
    assert not any("sha256" in key and key not in ("spec_sha256", "vocabulary_spec_sha256") for key in payload)
    checked = conformance.check(executor, instructions, batch=batch)
    assert checked.passed and checked.summary()["batch"]["mismatched_flights"] == 0
    assert sorted(p.name for p in directory.iterdir()) == ["reference.json", "reference.npz"]   # the check writes nothing
    with pytest.raises(FileExistsError):
        conformance.write_reference(executor, instructions, batch=batch)
    other = SimpleNamespace(signals=[SimpleNamespace(dataset_id="KXXX:f2")], drawn={})
    with pytest.raises(ValueError, match="no longer gives its flights"):
        conformance.check(executor, instructions, batch=other)
    monkeypatch.setattr(conformance, "input_digests", lambda batch, params, words: ["moved"])
    with pytest.raises(ValueError, match="the inputs of 1 reference flights moved"):
        conformance.check(executor, instructions, batch=batch)
    monkeypatch.setitem(conformance.STATE_BOUNDS_M, "staggered", (1e-5, 1e-6))
    with pytest.raises(ValueError, match="made under the bounds"):
        conformance.check(executor, instructions, batch=batch)
    record["sha256"] = "t" * 64
    with pytest.raises(ValueError, match="the reference was flown for"):
        conformance.check(executor, instructions, batch=batch)
    monkeypatch.setattr(conformance, "MODES", {"batch": lambda batch, params, words: []})
    record["sha256"] = "s" * 64
    monkeypatch.setitem(conformance.STATE_BOUNDS_M, "staggered", (conformance.STATE_BOUND_M, conformance.STATE_BOUND_M))
    monkeypatch.setattr(conformance, "input_digests", lambda batch, params, words: ["in-KXXX:f1"])
    with pytest.raises(ValueError, match="flew 0 of the reference's 1 flights"):
        conformance.check(executor, instructions, batch=batch)


def test_opening_a_spec_flies_its_reference_and_a_flight_off_it_is_refused_by_name(tmp_path, monkeypatch):
    """D73: `require_conforming_executor` (what `replay.open_executor` runs) flies the reference again every time: code
    that flies it alike opens with nothing run beforehand and nothing on disk but the reference; a law that moves a track
    is refused by name, and a way of flying not checked does not pass."""
    reference = [_flown()]
    executor, _, batch = _spec_dir(tmp_path, monkeypatch, reference)
    instructions = tmp_path / "instructions"
    conformance.write_reference(executor, instructions, batch=batch)
    assert conformance.require_conforming_executor(executor, instructions, batch=batch).passed
    changed = _flown(params=replace(_params(), bank_rate_deg_s=2.0))            # another law: the turns move
    monkeypatch.setattr(conformance, "MODES", {"batch": lambda batch, params, words: [changed]})
    with pytest.raises(ValueError, match="the executor flies executor's reference tracks otherwise: batch: KXXX:f1"):
        conformance.require_conforming_executor(executor, instructions, batch=batch)
    assert conformance.Checked({"batch": conformance.Difference(expected=1, flights=1)}).passed   # MODES = {"batch"} here
    monkeypatch.setattr(conformance, "PAIRED", {"taken_over": None})
    assert not conformance.Checked({"batch": conformance.Difference(expected=1, flights=1)}).passed
    monkeypatch.setattr(conformance, "PAIRED", {})
    monkeypatch.setattr(conformance, "MODES", {"batch": lambda batch, params, words: reference, "single": None})
    assert not conformance.Checked({"batch": conformance.Difference(expected=1, flights=1)}).passed


def test_the_runner_flies_the_executor_only_after_the_labeller_conforms(tmp_path, monkeypatch, capsys):
    """`conformance`: the labeller is checked first; the executor's check (which reads the flights again with the
    labeller) runs only when it passes and ``--executor`` is given; the exit code is 0 only when every check run passed."""
    from ts_transformer.experiments import conformance as runner

    flown = []
    executor_passes = [True]

    def labeller_check(passed):
        return lambda directory: SimpleNamespace(flights=1, mismatches={} if passed else {"f": ["moved"]}, passed=passed)

    def executor_check(executor, instructions):
        flown.append(executor)
        return SimpleNamespace(differences={}, passed=executor_passes[0])

    monkeypatch.setattr(runner.executor_conformance, "check", executor_check)
    monkeypatch.setattr(runner, "reference_artefact", lambda given: given)      # a development artefact
    argv = ["--instructions", str(tmp_path / "art"), "--executor", str(tmp_path / "spec")]
    monkeypatch.setattr(runner.labeller_conformance, "check", labeller_check(False))
    assert runner.main(argv) == 1 and flown == []
    assert "executor not checked" in capsys.readouterr().out
    monkeypatch.setattr(runner.labeller_conformance, "check", labeller_check(True))
    assert runner.main(argv) == 0 and flown == [tmp_path / "spec"]
    executor_passes[0] = False
    assert runner.main(argv) == 1
    assert runner.main(argv[:2]) == 0 and len(flown) == 2               # no --executor: the labeller alone
