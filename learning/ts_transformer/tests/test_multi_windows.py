"""Stage D, MC1: the windows of several commanded aircraft and their census (multi-aircraft control D146, §3.1, §11
MC1; `traffic_windows/multi.py`, `multi/census.py`) — on the synthetic flights of stage C's scene tests."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from labeller.artefact import load_candidates
from ts_transformer.campaign.flyable import NO_SENTENCE, flown_aligned
from ts_transformer.multi.census import WindowCount, window_losses
from traffic_scene.separation import (ARRIVAL_BEHIND_DEPARTURE, AT_THRESHOLD, CROSSING_AT_THRESHOLD, NO_RUNWAY,
                                      PAIR_DISTANCE, RADAR_OR_VERTICAL, Loss)
from traffic_windows.answering import PAIRS, Answering, answers, classify, on_records
from traffic_windows.multi import (
    COMPRESSED, LANDS_AT_T0, NOT_COMMANDABLE, REAL_KIND, Anchors, Drawn, aligned, compressed, left_out, opening_loss,
)
from traffic_windows.runways import airport_separation
from traffic_windows.kind_names import INSERTED_SUFFIX
from traffic_windows.scene import airport_scenes
from traffic_windows.kinds import compressed_window, inserted_window, leader_moved_window
from ts_transformer.tests.post_support import (
    categories, finals, scene_artefact, straight_in, train_noon, two_tier_windows,
)
from ts_transformer.tests.support import INSTRUCTION_STEP_S

DELTA = 4.0


@pytest.fixture
def built(tmp_path):
    """Three train flights onto 09 in a stream 120 s apart and one far later; their real windows."""
    flights = {"train": [straight_in("KXXX:a", train_noon(0.0)), straight_in("KXXX:b", train_noon(120.0)),
                         straight_in("KXXX:c", train_noon(242.0)), straight_in("KXXX:far", train_noon(7_200.0))]}
    spec = scene_artefact(tmp_path / "art", flights, interval_s=DELTA)
    geometries = load_candidates(tmp_path / "art")
    scenes, signals = airport_scenes(tmp_path / "art", "train", spec, DELTA, geometries, categories)
    windows = two_tier_windows(tmp_path / "art", "train", spec, DELTA, scenes, signals)
    geometry = geometries["KXXX"]
    return windows, airport_separation(geometry), finals(geometry)


def _count(window, separation, fin, positions=None) -> WindowCount:
    """The census of ``window``'s steps (`window_losses`), its commanded aircraft on their records unless ``positions``
    are given."""
    count = WindowCount()
    window_losses(window, on_records(window) if positions is None else positions, separation, fin, INSTRUCTION_STEP_S,
                  count)
    return count


def test_a_window_commands_every_flight_whose_row_0_is_within_its_span(built):
    """D146: the anchor and every other flight of its airport and split with a sentence whose row 0 is in [the anchor's
    row 0, + L), in the order of their row 0; L = 0 is stage C's real window."""
    windows, _, _ = built
    anchors = Anchors(windows)
    a, b, c, far = windows
    assert anchors.window_of(a, 0.0) == a and a.span_s == 0.0
    five = anchors.window_of(a, 300.0)
    assert five.span_s == 300.0                                        # its span, which its batch reads (D146)
    with pytest.raises(ValueError, match="span is not negative"):
        replace(a, span_s=-1.0)
    assert [r.key for r in five.commanded_all] == ["KXXX:a", "KXXX:b", "KXXX:c"]
    assert five.signal_indices == (a.signal_index, b.signal_index, c.signal_index)
    assert np.allclose(five.join_steps() * DELTA, [0.0, b.row0_s - a.row0_s, c.row0_s - a.row0_s])
    assert [r.key for r in anchors.window_of(a, 200.0).commanded_all] == ["KXXX:a", "KXXX:b"]
    assert [r.key for r in anchors.window_of(b, 300.0).commanded_all] == ["KXXX:b", "KXXX:c"]
    assert anchors.window_of(far, 1200.0).joined == ()
    span = c.row0_s - a.row0_s                                         # the span's end is open
    assert [r.key for r in anchors.window_of(a, span).commanded_all] == ["KXXX:a", "KXXX:b"]
    for step in range(0, 150, 10):
        assert not set(five.others_at(step).keys) & {"KXXX:a", "KXXX:b", "KXXX:c"}
    with pytest.raises(ValueError, match="real windows of one commanded aircraft"):
        Anchors([five])


def test_a_compressed_window_moves_each_later_aircraft_toward_the_anchor(built):
    """D146: each commanded aircraft after the anchor moved to its offset × c (c uniform in [c_min, 1)), rounded to a
    whole Δ; its record moves with it; the anchor and the recorded aircraft do not move."""
    windows, _, _ = built
    window = Anchors(windows).window_of(windows[0], 300.0)
    rng = np.random.default_rng(1337)
    for _ in range(20):
        drawn = compressed(window, rng, 0.6)
        assert drawn.kind == COMPRESSED and 0.6 <= drawn.c < 1.0
        moved = drawn.window
        assert moved.commanded == window.commanded
        for before, after in zip(window.joined, moved.joined):
            offset = round((before.record.first_step_s - window.first_step_s) / DELTA)
            now = round((after.record.first_step_s - window.first_step_s) / DELTA)
            assert now == int(round(offset * drawn.c)) and after.shift_s == (now - offset) * DELTA <= 0.0
            assert after.record.start_s == before.record.start_s + after.shift_s
            assert np.array_equal(after.record.e_m, before.record.e_m)
    assert Drawn(window, REAL_KIND).c == 1.0
    for wrong in ((REAL_KIND, 0.5), (COMPRESSED, 1.0), ("other", 1.0)):
        with pytest.raises(ValueError, match="a window of stage D"):
            Drawn(window, *wrong)
    with pytest.raises(ValueError, match="c_min"):
        compressed(window, rng, 1.0)


def test_a_window_whose_aircraft_opens_inside_a_loss_is_left_out_and_by_which(built):
    """D146 (post-training D113 for each commanded aircraft): compressed so that the second aircraft joins 8 s behind the
    anchor, each answers for a loss at its first predicted step on the records (no runway in force; neither established:
    both responsible) — the anchor against the second, already in the air, and the second against the anchor — and the
    window is left out by both; the real window of the stream, 120 s apart, is not."""
    windows, separation, fin = built
    window = Anchors(windows).window_of(windows[0], 200.0)                 # a and b
    assert left_out(window, separation, fin, INSTRUCTION_STEP_S) == []
    close = compressed(window, np.random.default_rng(0), 0.02)
    while round((close.window.joined[0].record.first_step_s - window.first_step_s) / DELTA) != 2:
        close = compressed(window, np.random.default_rng(int(close.c * 1e6)), 0.02)
    assert left_out(close.window, separation, fin, INSTRUCTION_STEP_S) == [0, 1]
    loss = opening_loss(close.window, 1, separation, fin, INSTRUCTION_STEP_S)
    assert loss is not None and 0 in loss.responsible
    count = _count(close.window, separation, fin)
    assert count.loss_steps["commanded_commanded"] > 0                 # 8 s apart on the records: a loss of the pair


def test_the_census_counts_the_losses_on_the_records_by_pair(built):
    """MC1: the losses on the records of a window's steps, by pair — two commanded aircraft, a commanded one answering,
    only a recorded one responsible (D145)."""
    windows, separation, fin = built
    anchors = Anchors(windows)
    assert [len(anchors.window_of(w, 300.0).commanded_all) for w in windows] == [3, 2, 1, 1]
    assert _count(windows[1], separation, fin).steps > 0
    closer = compressed(anchors.window_of(windows[0], 300.0), np.random.default_rng(3), 0.6)
    squeezed = _count(closer.window, separation, fin)
    assert squeezed.steps > 0 and set(squeezed.loss_steps) == set(PAIRS)


def _loss(i: int, j: int, responsible: tuple[int, ...], kind: str = RADAR_OR_VERTICAL) -> Loss:
    return Loss(i, j, kind, NO_RUNWAY, 5556.0, 1000.0, 0.0, responsible, True, PAIR_DISTANCE, True)


def test_a_loss_is_classified_by_the_commanded_aircraft_it_holds():
    assert classify(_loss(0, 1, (1,)), 2) == "commanded_commanded"
    assert classify(_loss(0, 3, (0,)), 2) == "commanded_answers"
    assert classify(_loss(1, 3, (1, 3)), 2) == "commanded_answers"
    assert classify(_loss(1, 3, (3,)), 2) == "recorded_only"
    assert classify(_loss(2, 3, (3,)), 2) is None


def test_a_landed_aircraft_answers_only_for_the_threshold_rules_on_it():
    """The user 2026-11-23: over its threshold a commanded aircraft answers for J14 and J15 on it (the arrival with the
    departure), for nothing else; J13 makes its follower answer."""
    over = frozenset({0})
    for kind in (ARRIVAL_BEHIND_DEPARTURE, CROSSING_AT_THRESHOLD):
        assert classify(_loss(0, 2, (0, 2), kind), 2, over) == "commanded_answers"
        assert answers(_loss(0, 2, (0, 2), kind), 0, 2, over)
        assert not answers(_loss(2, 0, (2, 0), kind), 0, 2, over)            # judged on another aircraft
    assert classify(_loss(0, 2, (0, 2)), 2, over) is None                     # a pair rule: it counts as recorded
    assert not answers(_loss(0, 1, (1,), AT_THRESHOLD), 0, 2, over)
    assert answers(_loss(0, 1, (1,), AT_THRESHOLD), 1, 2, over)
    assert answers(_loss(0, 2, (0, 2)), 0, 2, frozenset())                    # not over it: every loss



def test_the_loops_rule_lets_a_landed_aircraft_answer_only_for_the_threshold_rules_on_it():
    """`Answering` with the landed aircraft first (an evaluation's flyers' order): a pair rule only it answers for is
    nobody's (not the flown one's, as before), a records' pair with it is nobody's, J14 on it is its own."""
    from types import SimpleNamespace

    rule = Answering({}, {}, 2.0)
    aircraft = SimpleNamespace(keys=("landed", "flown", "rec"), last_step=np.array([True, False, False]))
    assert rule(None, 0, _loss(0, 1, (0,)), aircraft, 2) == ()
    assert rule(None, 0, _loss(0, 1, (1,)), aircraft, 2) == (1,)
    assert rule(None, 0, _loss(0, 2, (2,)), aircraft, 2) == ()
    assert rule(None, 0, _loss(0, 2, (0, 2), ARRIVAL_BEHIND_DEPARTURE), aircraft, 2) == (0,)


def _closed_loop(tmp_path):
    """The artefact of `built` with its closed-loop sentences read back; its words."""
    from labeller.artefact import closed_loop_sentences, load_spec
    from vocabulary.words import Words

    spec = load_spec(tmp_path / "art")
    return closed_loop_sentences(tmp_path / "art", "train", DELTA, spec), Words(spec)


def test_the_sentences_and_signals_of_some_flights_are_those_flights_of_the_whole_split(built, tmp_path):
    """`closed_loop_sentences`' and `load_signals_at`'s ``places`` (a reader of one window): the flights at the places
    asked alone, each as the whole split's reader gives it, in arrays of its own; a place without a sentence has none."""
    import dataclasses

    from labeller.artefact import closed_loop_sentences, load_signals, load_signals_at, load_spec

    whole, words = _closed_loop(tmp_path)
    places = sorted(whole)[1::2]
    some = closed_loop_sentences(tmp_path / "art", "train", DELTA, words.spec, places={*places, 10_000})
    assert sorted(some) == places
    for place in places:
        for part in ("rows", "withheld"):
            one, other = getattr(some[place], part), getattr(whole[place], part)
            for field in dataclasses.fields(one):
                a, b = getattr(one, field.name), getattr(other, field.name)
                assert (np.array_equal(a, b, equal_nan=a.dtype.kind == "f") if isinstance(a, np.ndarray)
                        else a == b or (a != a and b != b))           # NaN where both are
                if isinstance(a, np.ndarray) and a.size:
                    assert a.base is None or not np.shares_memory(a, b)
    signals = load_signals(tmp_path / "art", "train")
    held = load_signals_at(tmp_path / "art", "train", places)
    assert sorted(held) == places
    for place in places:
        for field in dataclasses.fields(held[place]):
            a, b = getattr(held[place], field.name), getattr(signals[place], field.name)
            assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
    with pytest.raises(ValueError, match="no place"):
        load_signals_at(tmp_path / "art", "train", [len(signals)])


def _flown(window, sentences, words):
    """`flown_positions` of ``window``'s commanded aircraft at their closed-loop sentences' states, none landed."""
    from ts_transformer.multi.census import flown_positions

    return flown_positions(window, [(sentences[i].rows.states, sentences[i].rows.grid, sentences[i].rows.positions, sentences[i].rows.start, None)
                                    for i in window.signal_indices], words)


def test_the_flown_positions_are_the_states_with_r_after_the_first_predicted_step(built, tmp_path):
    """§5 item 4, D23 (`flown_positions`, which the multi-aircraft readout and its Training export judge): an aircraft
    is at the states it flew, at its own row 0 in the window (its moved row 0, in a compressed window); its runway in
    force is none through its first predicted step and its first word's from the next Δ row; it is judged to the end
    of those states."""
    windows, _, _ = built
    sentences, words = _closed_loop(tmp_path)
    window = Anchors(windows).window_of(windows[0], 200.0)
    positions = _flown(window, sentences, words)
    for member, record in enumerate(window.commanded_all):
        rows = sentences[window.signal_indices[member]].rows
        first = record.first_step_s
        assert positions.at(member, first).runway_index == -1                     # D23: no runway in force at its first step
        assert positions.at(member, first + DELTA).runway_index == int(rows.grid[0][0])
        row0 = first - 16.0
        assert positions.at(member, row0).at == tuple(rows.states[0, :3])
        assert positions.at(member, row0 - DELTA) is None
    assert positions.end_s == max(r.first_step_s - 16.0 + (len(sentences[i].rows.states) - 1) * INSTRUCTION_STEP_S
                                  for r, i in zip(window.commanded_all, window.signal_indices))
    moved = compressed(window, np.random.default_rng(3), 0.6).window
    shifted = _flown(moved, sentences, words)
    record = moved.commanded_all[1]
    rows = sentences[moved.signal_indices[1]].rows
    assert shifted.at(1, record.first_step_s - 16.0)[1] == tuple(rows.states[0, :3])   # at its moved row 0


def test_a_landed_aircraft_has_no_position_after_its_last_row(built, tmp_path):
    """As the window loop's release (`WindowLoop._position_at`'s ``ended``): a landed aircraft is judged once more at
    the first step at or after its last row, and a departure's roll start within that step asks where it was then —
    not in the air (None). An aircraft that did not land is still refused after its last row."""
    from ts_transformer.multi.census import flown_positions

    windows, _, _ = built
    sentences, words = _closed_loop(tmp_path)
    window = Anchors(windows).window_of(windows[0], 200.0)
    rows = sentences[window.signal_indices[0]].rows
    flown = [(sentences[i].rows.states, sentences[i].rows.grid, sentences[i].rows.positions, sentences[i].rows.start, None)
             for i in window.signal_indices]
    landed = flown_positions(window, [(*flown[0][:4], 0), *flown[1:]], words)
    last_s = window.commanded_all[0].first_step_s - 16.0 + (len(rows.states) - 1) * INSTRUCTION_STEP_S
    assert landed.position_at(0, last_s) == tuple(float(v) for v in rows.states[-1, :2])
    assert landed.position_at(0, last_s + 1.2) is None
    with pytest.raises(ValueError, match="has no row"):
        _flown(window, sentences, words).position_at(0, last_s + 1.2)


def test_judged_step_asks_a_commanded_aircraft_only_its_positions(built, tmp_path, monkeypatch):
    """`judged_step`'s release (`traffic_windows.judge.releases`) reads a commanded aircraft's None as not in the air —
    never its record after a landed aircraft's last row (the record can end earlier)."""
    from traffic_windows import answering
    from ts_transformer.multi.census import flown_positions

    windows, separation, fin = built
    sentences, words = _closed_loop(tmp_path)
    window = Anchors(windows).window_of(windows[0], 200.0)
    rows = sentences[window.signal_indices[0]].rows
    flown = [(sentences[i].rows.states, sentences[i].rows.grid, sentences[i].rows.positions, sentences[i].rows.start, None)
             for i in window.signal_indices]
    landed = flown_positions(window, [(*flown[0][:4], 0), *flown[1:]], words)
    captured = []
    monkeypatch.setattr(answering, "traffic", lambda *args, position_at, **kw: captured.append(position_at))
    monkeypatch.setattr(answering, "step_losses", lambda *args: [])
    step = next(s for s in range(-400, 400) if (j := answering.judged_step(window, landed, s, separation, fin,
                                                                             INSTRUCTION_STEP_S)) and len(j[0]) > 1)
    assert captured, step
    record = window.commanded_all[0]
    last_s = record.first_step_s - 16.0 + (len(rows.states) - 1) * INSTRUCTION_STEP_S
    assert captured[0](record.key, last_s + 1.2) is None


def test_a_loss_that_only_a_recorded_aircraft_answers_for_is_charged_when_the_records_kept_their_separation(built):
    """D145 on the baseline: a commanded aircraft placed just ahead of a recorded follower (the follower responsible,
    in trail) where their records are 120 s apart is counted ``records_kept`` (the loop charges it), never
    ``recorded_only``; on the records themselves no such loss is found."""
    from traffic_windows.answering import Positions

    windows, separation, fin = built
    b, c = windows[1], windows[2]                                       # the window of b alone: c behind it, recorded
    follower = b.scene.flight("KXXX:c")
    interval = b.scene.interval_s

    def ahead_of_c(member, time_s):                                     # b flown 8 s ahead of c's record
        later = time_s + 8.0
        if not follower.start_s <= later <= follower.end_s:
            return None
        return follower.at_step(later, interval)._replace(key=b.commanded.key, last_step=False)

    placed = Positions(ahead_of_c, follower.end_s - 8.0, False, lambda member, time_s: follower.position_at(time_s + 8.0))
    charged = _count(b, separation, fin, placed)
    assert charged.loss_steps["records_kept"] > 0 and charged.loss_steps["recorded_only"] == 0
    plain = _count(b, separation, fin)
    assert plain.loss_steps["records_kept"] == 0


def test_a_loss_that_the_records_also_have_stays_recorded_only(built):
    """D145's other branch on the baseline: a recorded follower 8 s behind a commanded aircraft on the records (its own
    flight inserted behind it), the follower responsible: judged on positions that are the records but taken as a
    baseline, the same pair is lost on the records at that step, so it stays ``recorded_only`` — never
    ``records_kept``."""
    from dataclasses import replace

    from traffic_windows.answering import Positions, on_records
    from traffic_windows.kind_names import INSERTED, INSERTED_SUFFIX
    from traffic_windows.scene import MovedScene

    windows, separation, fin = built
    window = windows[0]
    own = window.scene.flight(window.commanded.key)
    key = own.key + INSERTED_SUFFIX
    behind = replace(window, kind=INSERTED, moved=((key, 8.0),),
                     scene=MovedScene(window.scene, added=(own.shifted(8.0, DELTA, key=key),)))
    records = on_records(behind)
    as_baseline = Positions(records.at, records.end_s, False, records.position_at)
    count = _count(behind, separation, fin, as_baseline)
    assert count.loss_steps["recorded_only"] > 0 and count.loss_steps["records_kept"] == 0


def _cases(windows):
    """Fixed inputs of the census (`test_the_step_loop_gives_each_judged_step_and_its_losses` reads the follower behind
    taken as a baseline): each window of a 300 s span and two compressed (the second close
    enough for its commanded aircraft to lose separation from each other), on the records;
    a commanded aircraft placed 8 s ahead of a recorded follower (records_kept); a follower 8 s behind on the records
    taken as a baseline (recorded_only)."""
    from traffic_windows.answering import Positions, on_records
    from traffic_windows.kind_names import INSERTED, INSERTED_SUFFIX
    from traffic_windows.scene import MovedScene

    anchors = Anchors(windows)
    out = [(anchors.window_of(w, 300.0), None) for w in windows]
    out.append((compressed(anchors.window_of(windows[0], 300.0), np.random.default_rng(3), 0.6).window, None))
    out.append((compressed(anchors.window_of(windows[0], 300.0), np.random.default_rng(2), 0.3).window, None))
    b = windows[1]
    follower = b.scene.flight("KXXX:c")

    def ahead_of_c(member, time_s):
        later = time_s + 8.0
        if not follower.start_s <= later <= follower.end_s:
            return None
        return follower.at_step(later, b.scene.interval_s)._replace(key=b.commanded.key, last_step=False)

    out.append((b, Positions(ahead_of_c, follower.end_s - 8.0, False,
                             lambda member, time_s: follower.position_at(time_s + 8.0))))
    own = windows[0].scene.flight(windows[0].commanded.key)
    key = own.key + INSERTED_SUFFIX
    behind = replace(windows[0], kind=INSERTED, moved=((key, 8.0),),
                     scene=MovedScene(windows[0].scene, added=(own.shifted(8.0, DELTA, key=key),)))
    records = on_records(behind)
    as_baseline = Positions(records.at, records.end_s, False, records.position_at)
    out.append((behind, as_baseline))
    out.append((behind, None))                                          # the same on the records themselves
    key2 = key + "2"                                                    # a second copy, 16 s behind
    two = replace(windows[0], kind=INSERTED, moved=((key, 8.0), (key2, 16.0)),
                  scene=MovedScene(windows[0].scene, added=(own.shifted(8.0, DELTA, key=key),
                                                            own.shifted(16.0, DELTA, key=key2))))
    records = on_records(two)
    out += [(two, None), (two, Positions(records.at, records.end_s, False, records.position_at))]

    def over_threshold(member, time_s):                                 # the commanded aircraft judged as landed
        item = as_baseline.at(member, time_s)
        return None if item is None else item._replace(last_step=True)

    out.append((behind, Positions(over_threshold, as_baseline.end_s, False, as_baseline.position_at)))
    return out


def test_the_step_loop_gives_each_judged_step_and_its_losses(built):
    """`judged_steps` on two synthetic windows: a flight alone gives every step from its first predicted step to its
    end, none with a loss; with its own flight inserted 8 s behind on the records (a baseline, the stream's flights
    around them), each loss holds the commanded aircraft and is recorded_only exactly where the commanded aircraft is
    not among the responsible (before the records are read), commanded_answers where it is; the steps with each, and
    every judged step, are the census's counts."""
    from ts_transformer.multi.census import first_step_rows, judged_steps
    from traffic_windows.answering import on_records

    windows, separation, fin = built
    alone = windows[3]
    steps = list(judged_steps(alone, on_records(alone), separation, fin, INSTRUCTION_STEP_S))
    first = int(first_step_rows(alone)[0])
    assert [s.step for s in steps] == list(range(first, first + len(steps))) and len(steps) > 10
    assert all(s.commanded == 1 and s.losses == () for s in steps)
    window, positions = _cases(windows)[-5]                            # the follower 8 s behind, as a baseline
    steps = list(judged_steps(window, positions, separation, fin, INSTRUCTION_STEP_S))
    losses = [x for s in steps for x in s.losses]
    assert any(frozenset(x.keys) == frozenset({window.commanded.key, window.moved[0][0]}) for x in losses)
    assert all(window.commanded.key in x.keys for x in losses)
    assert all((x.pair == "recorded_only") == (0 not in x.loss.responsible) for x in losses)
    count = _count(window, separation, fin, positions)
    for name in ("recorded_only", "commanded_answers"):
        assert sum(any(x.pair == name for x in s.losses) for s in steps) == count.loss_steps[name] > 0
    assert len(steps) == count.steps


def test_d232_an_aircraft_whose_last_row_is_t0_is_not_taken_over(built):
    """Rule 4 (the user, 2026-11-15): an aircraft in the air at t0 whose last row IS t0 crosses its threshold within
    the first step: it stays recorded, counted as `LANDS_AT_T0` (an optimizer test read stopped on 15 such windows:
    one row from t0 makes no start state). One row more and it is taken over."""
    windows, _, _ = built
    a, b, c, _far = windows
    t0 = c.first_step_s

    def ending(record, end_s):
        rows = int(round((end_s - record.start_s) / record.step_s)) + 1
        cut = {name: getattr(record, name)[:rows] for name in ("e_m", "n_m", "height_m", "go_around", "runway_said")}
        return replace(record, **cut)

    for end_s, taken in ((t0, False), (t0 + a.commanded.step_s, True)):
        scene = c.scene.with_flights([ending(f, end_s) if f.key == "KXXX:a" else f for f in c.scene.flights])
        window, recorded = aligned(replace(c, scene=scene), 300.0, Anchors(windows).signal_of)
        keys = [r.key for r in window.commanded_all]
        assert ("KXXX:a" in keys) == taken and "KXXX:b" in keys
        assert recorded == (Counter() if taken else Counter({LANDS_AT_T0: 1}))


def _every(index, given):
    """A start that takes every flight over (`flown_aligned`'s ``not_taken_over``)."""
    return None


def _sentenced(windows):
    """Every flight of the fixture holds a closed-loop sentence."""
    return {w.signal_index for w in windows}


def test_d232_a_window_takes_over_the_aircraft_in_the_air_at_t0_and_records_the_rest(built):
    """D232 (2), MC19, the window rules 3–5: the anchor, every flight that may be commanded whose row 0 is in [the
    anchor's row 0, + L), and every one in the air at t0 whose row 0 is before the anchor's; one that may not be
    commanded recorded and counted; in the order of their row 0, each one's K the Δ rows from its own first predicted
    step to t0, G cleared. The two-tier model replays a commanded aircraft that its start refuses or that holds no
    sentence, counted by reason (`campaign.flyable`)."""
    windows, _, _ = built
    anchors = Anchors(windows)
    a, b, c, far = windows
    t0 = c.first_step_s
    assert a.commanded.end_s >= t0 and b.commanded.end_s >= t0              # both in the air at c's t0
    window, recorded = aligned(c, 300.0, anchors.signal_of)
    assert [r.key for r in window.commanded_all] == ["KXXX:c", "KXXX:a", "KXXX:b"] and not recorded
    k = [round((t0 - x.first_step_s) / DELTA) for x in (a, b)]
    assert window.given_rows().tolist() == [0, *k] and window.join_steps().tolist() == [k[0], 0, k[0] - k[1]]
    assert window.span_s == 300.0 and not any(r.go_around.any() for r in window.commanded_all)
    asked = []

    def refuse_a(index, given):
        asked.append((index, given))
        return "said_rows_end" if index == a.signal_index else None

    refused, why = flown_aligned(c, 300.0, anchors, _sentenced(windows), refuse_a)
    assert [r.key for r in refused.commanded_all] == ["KXXX:c", "KXXX:b"] and why == Counter(said_rows_end=1)
    assert sorted(asked) == sorted([(a.signal_index, k[0]), (b.signal_index, k[1])])
    unsaid, why = aligned(c, 300.0, {key: i for key, i in anchors.signal_of.items() if key != "KXXX:a"})
    assert [r.key for r in unsaid.commanded_all] == ["KXXX:c", "KXXX:b"] and why == Counter({NOT_COMMANDABLE: 1})
    unflown, why = flown_aligned(c, 300.0, anchors, _sentenced(windows) - {a.signal_index}, _every)
    assert [r.key for r in unflown.commanded_all] == ["KXXX:c", "KXXX:b"] and why == Counter({NO_SENTENCE: 1})
    with pytest.raises(ValueError, match="anchor holds a closed-loop sentence"):
        flown_aligned(c, 300.0, anchors, _sentenced(windows) - {c.signal_index}, _every)
    asked.clear()
    unjoined, why = flown_aligned(b, 300.0, anchors, _sentenced(windows) - {c.signal_index}, refuse_a)
    assert [r.key for r in unjoined.commanded_all] == ["KXXX:b"] and why == Counter(said_rows_end=1)
    assert asked == [(a.signal_index, round((b.first_step_s - a.first_step_s) / DELTA))]   # never a joining aircraft
    taken, why = flown_aligned(b, 300.0, anchors, _sentenced(windows) - {c.signal_index}, _every)
    assert [r.key for r in taken.commanded_all] == ["KXXX:b", "KXXX:a"] and why == Counter()   # c replayed, not counted
    joined, _ = aligned(b, 300.0, anchors.signal_of)              # a taken over, c joins at its row 0
    assert [r.key for r in joined.commanded_all] == ["KXXX:b", "KXXX:a", "KXXX:c"]
    assert joined.given_rows().tolist() == [0, round((b.first_step_s - a.first_step_s) / DELTA), 0]
    assert [r.key for r in aligned(far, 1200.0, anchors.signal_of)[0].commanded_all] == ["KXXX:far"]
    with pytest.raises(ValueError, match="chosen on a window of one commanded aircraft"):
        aligned(window, 300.0, anchors.signal_of)


def test_a_flight_the_labeller_refuses_for_its_track_is_no_anchor_and_stays_recorded(tmp_path):
    """The window rule 1 through the artefact (`traffic_windows.commandable.split_not_commandable`): a flight that the
    labeller refuses for its track may not be commanded — it is no anchor, never joins or is taken over, and a window
    counts it recorded at t0 (`NOT_COMMANDABLE`); a vocabulary refusal does not refuse it."""
    from labeller.artefact import load_signals
    from traffic_windows.commandable import split_not_commandable
    from traffic_windows.scene import commandable_windows

    flights = {"train": [straight_in("KXXX:a", train_noon(0.0)), straight_in("KXXX:b", train_noon(120.0)),
                         straight_in("KXXX:c", train_noon(242.0))]}
    spec = scene_artefact(tmp_path / "art", flights, interval_s=DELTA,
                          refused={"KXXX:a": "touch-and-go", "KXXX:b": "altitude out of reach"})
    scenes, signals = airport_scenes(tmp_path / "art", "train", spec, DELTA, load_candidates(tmp_path / "art"),
                                     categories)
    refused = split_not_commandable(tmp_path / "art", "train", load_signals(tmp_path / "art", "train"))
    assert refused == {"KXXX:a": "touch-and-go"}
    windows = commandable_windows(scenes, dict(enumerate(signals)), refused)
    anchors = Anchors(windows)
    assert [w.commanded.key for w in windows] == ["KXXX:b", "KXXX:c"] and "KXXX:a" not in anchors.signal_of
    window, recorded = aligned(windows[1], 300.0, anchors.signal_of)              # c's t0: a and b in the air
    assert [r.key for r in window.commanded_all] == ["KXXX:c", "KXXX:b"] and recorded == Counter({NOT_COMMANDABLE: 1})


def test_d232_the_commanded_aircraft_are_chosen_on_the_kinds_scene_as_it_replays_them(built):
    """D232 (1), (2): in a compressed window each commanded aircraft is its scene's moved record (the earlier ones moved
    later, toward the anchor: fewer given rows), in window D the moved leader is commanded on its moved record, its
    shift the window's; window A's inserted flight is never commanded (no sentence of its own); a joined record not as
    its scene replays it is refused by name."""
    windows, separation, _ = built
    anchors = Anchors(windows)
    a, b, c, far = windows
    real, _ = aligned(c, 300.0, anchors.signal_of)
    squeezed = compressed_window(c, np.random.default_rng(5), c_min=0.8)
    window, _ = aligned(squeezed, 300.0, anchors.signal_of)
    assert [r.key for r in window.commanded_all] == ["KXXX:c", "KXXX:a", "KXXX:b"]
    for item in window.joined:
        key = item.record.key
        assert item.record.first_step_s == squeezed.scene.flight(key).first_step_s
        assert item.shift_s == item.record.first_step_s - squeezed.scene.base.flight(key).first_step_s > 0.0
    assert (window.given_rows() <= real.given_rows()).all() and window.given_rows()[1] < real.given_rows()[1]
    moved = leader_moved_window(c, separation, np.random.default_rng(3), shift_s=(-60.0, 60.0))
    (leader, shift), = moved.moved
    led, _ = aligned(moved, 300.0, anchors.signal_of)
    item = next(j for j in led.joined if j.record.key == leader)
    assert item.shift_s == shift and item.record.first_step_s == moved.scene.flight(leader).first_step_s
    inserted = inserted_window(c, np.random.default_rng(1), landing_shift_s=(-60.0, -60.0), apart_s=3_600.0)
    added, why = aligned(inserted, 300.0, anchors.signal_of)
    assert [r.key for r in added.commanded_all] == ["KXXX:c", "KXXX:a", "KXXX:b"]
    assert inserted.moved[0][0] == "KXXX:far" + INSERTED_SUFFIX and why == Counter({NOT_COMMANDABLE: 1})
    unmoved = replace(window.joined[0], record=real.joined[0].record)
    with pytest.raises(ValueError, match="as its kind's scene replays it"):
        replace(window, joined=(unmoved, *window.joined[1:]))


def test_d232_a_taken_over_aircraft_opens_at_t0_with_its_recorded_runway(built, monkeypatch):
    """D232 (4): a window is left out by a taken-over aircraft judged at t0 on its record, its recorded runway in force;
    every other commanded aircraft at its own first predicted step with no runway in force."""
    import traffic_windows.multi as module

    windows, separation, fin = built
    a, b, c, far = windows
    window, _ = aligned(b, 300.0, Anchors(windows).signal_of)
    seen, judged = [], module.traffic
    monkeypatch.setattr(module, "traffic", lambda aircraft, *rest, **at: seen.append(aircraft.take([0])) or judged(
        aircraft, *rest, **at))
    assert left_out(window, separation, fin, INSTRUCTION_STEP_S) == []
    assert [own.keys[0] for own in seen] == ["KXXX:b", "KXXX:a", "KXXX:c"]
    assert [int(own.runway_index[0]) for own in seen] == [-1, a.commanded.runway_index, -1]
    record, t0 = window.commanded_all[1], b.first_step_s
    row = record.row_at(t0)
    assert np.allclose(seen[1].at[0], [record.e_m[row], record.n_m[row], record.height_m[row]])


def test_d232_the_census_counts_the_takeovers_the_aircraft_left_recorded_and_the_windows_left_out(built, monkeypatch):
    """D232, MC19 (R76): `takeover_summary` counts a window's commanded and taken-over aircraft, each taken-over
    aircraft's given rows, a window's steps before t0, its commanded aircraft squared and the aircraft left recorded at
    t0 by reason; `kind_census` counts the anchors whose kind gives no window and the windows left out by the anchor, by
    a joined aircraft or by a taken-over one; `chosen_anchors` draws N of each airport in signal order."""
    from ts_transformer.experiments import multi_window_census as census
    from ts_transformer.multi.census import takeover_summary

    windows, separation, fin = built
    anchors = Anchors(windows)
    a, b, c, far = windows
    taken, none = aligned(c, 300.0, anchors.signal_of)              # a, b taken over
    joined, _ = aligned(b, 300.0, anchors.signal_of)                # a taken over, c joins
    refused, why = flown_aligned(c, 300.0, anchors, _sentenced(windows),
                                 lambda index, given: "said_rows_end" if index == a.signal_index else None)
    k_ca, k_cb, k_ba = (round((late.first_step_s - early.first_step_s) / DELTA)
                        for late, early in ((c, a), (c, b), (b, a)))
    got = takeover_summary([taken, joined, refused], [none, Counter(), why])
    assert got["windows"] == 3
    assert (got["commanded"]["mean"], got["commanded"]["max"]) == (8 / 3, 3.0)
    assert (got["taken_over"]["mean"], got["taken_over"]["max"]) == (4 / 3, 2.0)
    assert (got["given_rows"]["n"], got["given_rows"]["max"]) == (4, float(k_ca))
    assert got["given_rows"]["mean"] == pytest.approx((k_ca + k_cb + k_ba + k_cb) / 4)
    assert got["steps_before_t0"]["mean"] == pytest.approx((k_ca + k_ba + k_cb) / 3)
    assert (got["commanded_squared"]["mean"], got["commanded_squared"]["max"]) == (22 / 3, 9.0)
    assert got["recorded_at_t0"] == {"said_rows_end": {"aircraft": 1, "windows": 1}}
    assert takeover_summary([], [])["commanded"] == {"n": 0}

    context = {"signals": {}, "sentences": _sentenced(windows), "separations": {"KXXX": separation},
               "finals": {"KXXX": fin}, "step_s": INSTRUCTION_STEP_S}
    stream = [a, b, c]
    real = census.kind_census(stream, "real", 300.0, anchors, _every, context)
    assert real["anchors"] == 3 and real["kept"]["windows"] + real.get("left_out", 0) == 3
    assert census.kind_census(stream, "D", 300.0, anchors, _every, context)["no_window_of_kind"] >= 1   # a: none ahead
    for key, counted in (("KXXX:a", {"left_out": 3, "left_out_by_anchor": 1, "left_out_by_a_taken_over_aircraft": 2,
                                     "left_out_by_a_joined_aircraft": 0}),
                         ("KXXX:c", {"left_out": 3, "left_out_by_anchor": 1, "left_out_by_a_taken_over_aircraft": 0,
                                     "left_out_by_a_joined_aircraft": 2})):
        monkeypatch.setattr(census, "left_out", lambda window, *rest, key=key: [
            k for k, r in enumerate(window.commanded_all) if r.key == key])
        out = census.kind_census(stream, "real", 300.0, anchors, _every, context)
        assert {name: out[name] for name in counted} == counted and out["kept"]["windows"] == 0
    assert census.chosen_anchors(windows, None, np.random.default_rng(0)) == windows
    two = census.chosen_anchors(windows, 2, np.random.default_rng(0))
    assert len(two) == 2 and [w.signal_index for w in two] == sorted(w.signal_index for w in two)
