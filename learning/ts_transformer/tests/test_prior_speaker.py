"""The speaker and its masks (prior design §4, §7 item 3; milestone B4): the procedure masks rule by rule, G, the masks
of a caller, the grammar's column mask, and the same seed giving the same sentence."""

from __future__ import annotations

import dataclasses
import math
import sys

import numpy as np
import pytest
import torch

from final_approach.fas_geometry import course_halfwidth_m, fas_course_geometry
from traffic_scene.final import inside_final, relative_to_threshold
from vocabulary.airport import AirportGeometry
from vocabulary.grammar import InForce, Ungrammatical, apply, column_words, cpp, vocabulary
from vocabulary.words import ALTITUDE, ANGLE, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words
from ts_transformer.prior.batch import collate
from ts_transformer.prior.model import Prior, PriorConfig
from vocabulary.masks.procedure import (PFAF_TAPER_M, PRIMARY_HALF_WIDTH_M, THRESHOLD_TOLERANCE_M,
                                  WIDE_HALF_WIDTH_M, WIDE_TAPER_M, Final, ProcedureMasks, ProcedurePoint,
                                  PROCEDURE_RULES, GoAroundRules, InterceptRules, ProcedureRules, build_legs,
                                  x_ocs_half_width_m)
from ts_transformer.prior.speaker import Position, Speaker
from ts_transformer.repo_layout import REPO_ROOT
from ts_transformer.tests.support import (MISSED_M, PARALLEL_SPACING_M, instruction_spec, parallel_airport,
                                          prior_sentence)

CPU = torch.device("cpu")
FAF_M = 9_000.0


@pytest.fixture(scope="module")
def words():
    return Words(instruction_spec())


def finals():
    geometry = parallel_airport()
    return tuple(Final(geometry, k, FAF_M, fas_course_geometry(3000.0), (), MISSED_M) for k in range(2))


def masks(words, count=1):
    return ProcedureMasks([finals()] * count, words)


def level_words(words, heights):
    return [words.altitude_index(h) for h in heights]


def no_words(count):
    """No altitude and angle words in force before the row, for ``count`` aircraft (`ProcedureMasks.permitted`)."""
    return np.full(count, UNCHANGED, dtype=np.int64), np.full(count, UNCHANGED, dtype=np.int64)


def permitted(m, words, column, *, e, height, runway=0, go_around=False, n=0.0, speed=70.0, altitude=UNCHANGED,
              angle=UNCHANGED):
    return m.permitted(column, np.array([runway]), np.array([go_around]), np.array([e]), np.array([n]),
                       np.array([height]), np.array([speed]), np.array([altitude]), np.array([angle]))[0]


def test_the_ocs_floor_binds_inside_the_faf_and_the_cone(words):
    final = finals()[0]
    m = masks(words)
    e = -5_000.0                                               # 5 km before "09"'s threshold, on its centreline
    edge = float(final.ocs_m(np.array(5_000.0)))
    m.track(np.array([e]), np.array([0.0]), np.array([edge + 200.0]), np.array([False]))
    ok = permitted(m, words, ALTITUDE, e=e, height=edge + 200.0)
    for v in range(words.n_altitude_levels):
        level, band = words.altitude_level_m(v), words.altitude_tolerance_m(v)
        assert ok[1 + v] == (level >= edge - band), (v, level, edge)
    assert ok[1 + words.altitude_no_level_off]
    low = permitted(m, words, ALTITUDE, e=e, height=edge - words.altitude_tolerance_m(words.altitude_no_level_off) - 1)
    assert not low[1 + words.altitude_no_level_off]
    # inside the region only the floor binds, not the DA: 50 m before the threshold (before the OCS's origin: the floor
    # is the threshold's elevation) the floor is below the DA, and a level between them is permitted there
    assert final.ocs_origin_m > 50.0
    near = float(final.ocs_m(np.array(50.0)))
    assert near == pytest.approx(final.threshold_m, abs=1e-6)
    between = [v for v in range(words.n_altitude_levels)
               if near - words.altitude_tolerance_m(v) <= words.altitude_level_m(v)
               < final.decision_m - words.altitude_tolerance_m(v)]
    assert between
    m.track(np.array([-50.0]), np.array([0.0]), np.array([near + 30.0]), np.array([False]))
    ok = permitted(m, words, ALTITUDE, e=-50.0, height=near + 30.0)
    assert all(ok[1 + v] for v in between)

def test_a_level_below_the_da_is_blocked_after_the_join_when_the_aircraft_has_left_the_cone(words):
    """D64: the DA binds wherever the aircraft is not inside the region — also after the join, out of the LPV cone."""
    final = finals()[0]
    m = masks(words)
    e = -5_000.0
    edge = float(final.ocs_m(np.array(5_000.0)))
    m.track(np.array([e]), np.array([0.0]), np.array([edge + 100.0]), np.array([False]))
    assert m.joined[0, 0]
    low = level_words(words, [final.decision_m - 100.0, final.decision_m + 60.0])
    out = permitted(m, words, ALTITUDE, e=e, n=-2_000.0, height=edge + 100.0)       # 2 km right of the final
    assert not out[1 + low[0]] and out[1 + low[1]]
    for v in range(words.n_altitude_levels):
        assert out[1 + v] == (words.altitude_level_m(v) >= final.decision_m - words.altitude_tolerance_m(v))


def test_before_the_join_the_decision_altitude_binds(words):
    final = finals()[0]
    m = masks(words)
    e = -20_000.0                                              # beyond the FAF: never joined
    m.track(np.array([e]), np.array([0.0]), np.array([1_200.0]), np.array([False]))
    ok = permitted(m, words, ALTITUDE, e=e, height=1_200.0)
    for v in range(words.n_altitude_levels):
        assert ok[1 + v] == (words.altitude_level_m(v) >= final.decision_m - words.altitude_tolerance_m(v))
    assert not ok[1 + level_words(words, [0.0])[0]] and ok[1 + level_words(words, [600.0])[0]]


def test_no_climb_below_the_entry_height_before_the_join_and_none_of_it_while_g(words):
    final = finals()[0]
    m = masks(words)
    e, height = -20_000.0, final.entry_m - 100.0
    m.track(np.array([e]), np.array([0.0]), np.array([height]), np.array([False]))
    up = level_words(words, [height + 300.0])[0]
    assert not permitted(m, words, ALTITUDE, e=e, height=height)[1 + up]
    assert not permitted(m, words, ANGLE, e=e, height=height)[1 + words.angle_climb]
    # D14: while G is true the rule does not apply …
    assert permitted(m, words, ALTITUDE, e=e, height=height, go_around=True)[1 + up]
    assert permitted(m, words, ANGLE, e=e, height=height, go_around=True)[1 + words.angle_climb]
    # … and its stretch starts again after the go-around
    m.track(np.array([e]), np.array([0.0]), np.array([final.entry_m + 200.0]), np.array([True]))
    m.track(np.array([e]), np.array([0.0]), np.array([final.entry_m + 200.0]), np.array([False]))
    assert permitted(m, words, ANGLE, e=e, height=final.entry_m + 200.0)[1 + words.angle_climb]


def test_the_row_whose_runway_word_ends_g_starts_the_stretch_again(words):
    """D64: at the row whose runway word ends G (G false after it), the masks read the row's own state — below the
    entry height before the join, "no climb" binds at that row — and keep it after the row, not one row later; a row
    whose word keeps G keeps nothing."""
    final = finals()[0]
    e, low, high = -20_000.0, final.entry_m - 100.0, final.entry_m + 200.0
    climb = 1 + words.angle_climb
    up = 1 + level_words(words, [low + 300.0])[0]
    m = masks(words)
    m.track(np.array([e]), np.array([0.0]), np.array([low]), np.array([True]))         # a row under G
    assert permitted(m, words, ANGLE, e=e, height=low, go_around=True)[climb]         # its word keeps G
    assert not permitted(m, words, ANGLE, e=e, height=low)[climb]                     # its word ends G: this row
    assert not permitted(m, words, ALTITUDE, e=e, height=low)[up]
    m.after_row(np.array([e]), np.array([0.0]), np.array([low]), np.array([False]))
    m.track(np.array([e]), np.array([0.0]), np.array([high]), np.array([False]))
    assert not permitted(m, words, ANGLE, e=e, height=high)[climb]                    # kept: it passed below
    kept_g = masks(words)
    kept_g.track(np.array([e]), np.array([0.0]), np.array([low]), np.array([True]))
    kept_g.after_row(np.array([e]), np.array([0.0]), np.array([low]), np.array([True]))
    kept_g.track(np.array([e]), np.array([0.0]), np.array([high]), np.array([False]))
    assert permitted(kept_g, words, ANGLE, e=e, height=high)[climb]                   # nothing kept under G


def test_a_procedure_mask_never_blocks_unchanged(words):
    """D64: a mask blocks a word when it is said, never "unchanged" — also where the word in force breaks a limit (a
    level under the OCS floor, the aircraft sunk under it with "no level-off" in force, under the DA, a climb barred)."""
    final = finals()[0]
    m = masks(words)
    e = -5_000.0
    edge = float(final.ocs_m(np.array(5_000.0)))
    for height in (edge - 200.0, edge + 200.0):
        m.track(np.array([e]), np.array([0.0]), np.array([height]), np.array([False]))
        assert permitted(m, words, ALTITUDE, e=e, height=height)[0] and permitted(m, words, ANGLE, e=e, height=height)[0]
    sunk = permitted(m, words, ALTITUDE, e=e, height=edge - 200.0)
    assert not sunk[1 + words.altitude_no_level_off] and sunk[0]
    far = ProcedureMasks([finals()], words)
    far.track(np.array([-20_000.0]), np.array([0.0]), np.array([final.entry_m - 300.0]), np.array([False]))
    barred = permitted(far, words, ANGLE, e=-20_000.0, height=final.entry_m - 300.0)
    assert not barred[1 + words.angle_climb] and barred[0]


@pytest.mark.parametrize("faf_m, segment_band_m", [(FAF_M, 40.0), (26_000.0, 70.0)])
def test_at_the_level_nearest_the_entry_height_the_aircraft_may_still_climb(words, faf_m, segment_band_m):
    """D64: "no climb" starts once the aircraft has been below the entry height by more than the band ε of the level
    nearest it — an aircraft held at that level, up to half a step below the entry height, has not passed under it. A
    FAF 26 km out puts the entry height in the 120 m segment (ε 70 m), not the 60 m one (ε 40 m)."""
    geometry = parallel_airport()
    final = Final(geometry, 0, faf_m, fas_course_geometry(3000.0), (), MISSED_M)
    nearest = words.altitude_index(final.entry_m)
    band = words.altitude_tolerance_m(nearest)
    assert band == segment_band_m
    e = -faf_m - 10_000.0
    for below, barred in ((band - 1.0, False), (band + 1.0, True)):
        m = ProcedureMasks([(final, Final(geometry, 1, faf_m, fas_course_geometry(3000.0), (), MISSED_M))], words)
        height = final.entry_m - below
        m.track(np.array([e]), np.array([0.0]), np.array([height]), np.array([False]))
        assert permitted(m, words, ANGLE, e=e, height=height)[1 + words.angle_climb] == (not barred), below


def test_the_threshold_tolerance_mirrors_the_optimizers():
    """`procedure.THRESHOLD_TOLERANCE_M` is a mirror (the optimizer is not on the package's import path), pinned here
    against the optimizer's value."""
    optimization = REPO_ROOT / "optimization"
    if str(optimization) not in sys.path:
        sys.path.insert(0, str(optimization))
    import scenario_solve

    assert THRESHOLD_TOLERANCE_M == scenario_solve.FRAME_ANCHOR_TOLERANCE_M


# ---- the speaker

SMALL = {"d_model": 32, "layers": 2, "heads": 4, "feedforward": 64}


def setup(words, seed=0, count=4, first_step=8, rows=40):
    torch.manual_seed(seed)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL)).eval()
    rng = np.random.default_rng(seed)
    sentences = [prior_sentence(rng, words, candidates=2, rows=rows, first_step=first_step) for _ in range(count)]
    return model, collate(sentences, CPU)


def position(count, row):
    return Position(np.full(count, -15_000.0 + 140.0 * row), np.zeros(count), np.full(count, 700.0 - 4.0 * row),
                    np.full(count, 70.0))


def spread(count, row):
    """Each aircraft its own place: aircraft b 4 km nearer the threshold and 40 m lower than b − 1 (their masks
    differ)."""
    b = np.arange(count)
    return Position(-15_000.0 + 140.0 * row + 4_000.0 * b, np.zeros(count), 700.0 - 4.0 * row - 40.0 * b,
                    np.full(count, 70.0))


def numbers(seed, count, rows):
    """Each aircraft's own uniform numbers, ``[rows, count, 5]``: aircraft b's from (seed, b) alone (D96)."""
    return np.stack([np.random.default_rng([seed, b]).random((rows, len(COLUMNS))) for b in range(count)], axis=1)


def speak(model, rows, words, *, seed, caller=None, count_rows=20, extra=None):
    count = rows.present.shape[0]
    speaker = Speaker(model, words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)], extra)
    drawn = numbers(seed, count, count_rows)
    said = [speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], caller, extra)
            for r in range(first, first + count_rows)]
    return speaker, np.stack(said, axis=1)


def test_the_same_seed_says_the_same_sentence(words):
    model, rows = setup(words)
    _, a = speak(model, rows, words, seed=7)
    _, b = speak(model, rows, words, seed=7)
    _, c = speak(model, rows, words, seed=8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_every_row_said_passes_the_grammar_and_the_first_says_every_column(words):
    model, rows = setup(words, count=6)
    speaker, said = speak(model, rows, words, seed=3, count_rows=30)
    assert (said[:, 0] != UNCHANGED).all() and (said[:, 0, RUNWAY] >= 0).all()
    for b in range(said.shape[0]):
        state = None
        for r in range(said.shape[1]):
            state = apply(state, said[b, r], float(position(1, 8 + r).height_m[0]), words, 2)
        assert state == speaker.in_force[b]
        # the speaker's words in force are the inputs' own walk: the next row's inputs come from it
        runway, go_around, _, levels, _ = speaker.heard[b].inputs(float(rows.time_s[b, 8 + said.shape[1]]))
        assert (runway, go_around, tuple(levels)) == (state.runway, state.go_around,
                                                      (state.altitude, state.angle, state.speed))
    assert all(len(speaker.forbidden[c]) == 30 for c in range(len(COLUMNS)))
    # at the first step the model blocks "unchanged" and "go-around" itself: the masks remove nothing more there
    assert not speaker.forbidden[RUNWAY][0].any()


def test_the_masks_of_a_caller_are_applied(words):
    model, rows = setup(words)
    count = rows.present.shape[0]
    heading = np.zeros((count, 1 + words.n_heading), dtype=bool)
    heading[:, [0, 1 + 3]] = True                              # "unchanged" or heading class 3 only
    speed = np.ones((count, 1 + words.n_speed_levels + 1), dtype=bool)
    speed[:, 1:6] = False
    speaker, said = speak(model, rows, words, seed=1, caller={HEADING: heading, SPEED: speed})
    assert all((value > 0.5).all() for value in speaker.forbidden[HEADING][:1])  # most of the heading words removed
    assert set(np.unique(said[:, :, HEADING])) <= {UNCHANGED, 3} and (said[:, 0, HEADING] == 3).all()
    assert not np.isin(said[:, :, SPEED], range(5)).any()


def test_a_callers_masks_by_column_see_the_words_drawn_before_them(words):
    """the speaker asks the caller for the runway column's mask (with no word drawn), then after the runway
    word for each later column's mask with the row's words drawn so far; a speed mask that keeps only "unchanged"
    after "unchanged" heading binds, and the records hold it."""
    model, rows = setup(words)
    asked = []

    def columns(column, said, permitted, later, at):
        asked.append((column, said.shape[1]))
        out = np.ones_like(permitted)
        if column == SPEED:
            out[said[:, HEADING] == UNCHANGED, 1:] = False
        return out

    count = rows.present.shape[0]
    speaker = Speaker(model, words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    drawn = numbers(5, count, 20)
    said = np.stack([speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], column_masks=columns)
                     for r in range(first, first + 20)], axis=1)
    assert asked[:5] == [(RUNWAY, 0), (HEADING, 1), (ALTITUDE, 2), (ANGLE, 3), (SPEED, 4)] and len(asked) == 5 * 20
    held = said[:, :, HEADING] == UNCHANGED
    assert held.any() and (said[:, :, SPEED][held] == UNCHANGED).all()
    speed = speaker.permitted().masks[SPEED]                  # [B, rows, classes]: class 0 is "unchanged"
    assert not speed[held][:, 1:].any() and speed[~held][:, 1:].any(axis=1).all()


def test_a_callers_runway_mask_by_column_binds(words):
    """a caller's runway mask by column that keeps only "go-around" where the other masks permit it (from the
    second predicted row on) makes those aircraft say it, and the runway records hold the mask."""
    model, rows = setup(words)
    go_around = list(column_words(RUNWAY, words, 1)).index(RUNWAY_GO_AROUND)
    forced = []

    def columns(column, said, permitted, later, at):
        out = np.ones_like(permitted)
        if column == RUNWAY and len(forced) == 1:
            due = permitted[:, go_around]
            out[due] = False
            out[due, go_around] = True
            forced.append(due)
        elif column == RUNWAY:
            forced.append(None)
        return out

    count = rows.present.shape[0]
    speaker = Speaker(model, words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    drawn = numbers(6, count, 2)
    said = np.stack([speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], column_masks=columns)
                     for r in range(first, first + 2)], axis=1)
    due = forced[1]
    assert due.any() and (said[due, 1, RUNWAY] == RUNWAY_GO_AROUND).all()
    runway = speaker.permitted().masks[RUNWAY][:, 1]          # [B, classes] of the second row
    assert (runway[due].sum(axis=1) == 1).all() and runway[due, go_around].all()


def test_no_row_reaches_a_column_with_no_permitted_word(words):
    """D62: the grammar is asked with the later columns' other masks, so random caller masks (each column keeping some
    words) never leave a later column empty, with the procedure masks on (the DA before the join; "no climb" from the
    rows below the entry height; the glidepath edge once inside the FAF)."""
    model, rows = setup(words, count=8, rows=60)
    rng = np.random.default_rng(5)
    count = rows.present.shape[0]
    widths = {HEADING: 1 + words.n_heading, ALTITUDE: 2 + words.n_altitude_levels, ANGLE: 3 + words.n_descent,
              SPEED: 2 + words.n_speed_levels}
    for trial in range(3):
        caller = {c: rng.random((count, w)) < 0.6 for c, w in widths.items()}
        for c in caller:
            caller[c][:, 0] = True
        speak(model, rows, words, seed=trial, caller=caller, count_rows=40)


def test_a_dead_end_raises(words):
    """A caller that permits no word of a column at the first predicted step: the speaker refuses, never says a word
    no mask permits."""
    model, rows = setup(words)
    count = rows.present.shape[0]
    nothing = np.zeros((count, 1 + words.n_heading), dtype=bool)
    nothing[:, 0] = True                                       # only "unchanged", which the first step cannot say
    with pytest.raises(ValueError, match="no permitted word"):
        speak(model, rows, words, seed=0, caller={HEADING: nothing}, count_rows=1)


def test_the_finals_read_from_the_cifp_for_an_airport_of_the_artefact():
    """`airport_finals` on KRDU's live data (read only): one final for each candidate, its FAF 5–20 km out, the entry
    height above the DA, its procedure's legs built (one into the final, every floor above the DA); a
    candidate whose CIFP threshold is more than the tolerance away is refused; one procedure document digest for each
    candidate."""
    from evaluation.cli import DEFAULT_CIFP, DEFAULT_CONFIG
    from trajectory_data_process.harvest.airports import load_airport
    from labeller.airport import airport_geometry
    from labeller.procedure import airport_finals, procedure_digests

    geometry = airport_geometry("KRDU", load_airport("KRDU", config_file=DEFAULT_CONFIG, cifp_file=DEFAULT_CIFP).runways)
    finals_ = airport_finals(geometry)
    assert [f.index for f in finals_] == list(range(len(geometry.candidates)))
    for final in finals_:
        assert 5_000.0 < final.faf_m < 20_000.0 and final.entry_m > final.decision_m > 0.0
        assert sum(leg.into_final for leg in final.legs) == 1
        assert all(leg.floor_m > final.decision_m for leg in final.legs)
    digests = procedure_digests({"KRDU": geometry})["KRDU"]
    assert set(digests) == {c.ident for c in geometry.candidates}
    assert all(len(d) == 64 for d in digests.values())
    data = geometry.to_dict()
    data["candidates"][0]["threshold_n_m"] += THRESHOLD_TOLERANCE_M + 50.0
    with pytest.raises(ValueError, match="from the candidate's"):
        airport_finals(AirportGeometry.from_dict(data))


def test_the_runway_column_asks_the_masks_under_each_runway_word(words):
    """D62 with the procedure masks: the aircraft is on "09"'s final 5 km out (joined: the OCS floor binds), not on
    "09L"'s (the DA binds); a caller permits only the levels between the DA and the floor. Under "09L" they are
    permitted, under "09" (in force) not — so the runway word "09L" is permitted, "unchanged" not. The speaker's mask
    equals the brute force: every completion of the row through `apply`, each word among its masks under the runway
    word asked."""
    from itertools import product

    model, rows = setup(words, count=1)
    speaker = Speaker(model, words, [finals()], capacity=rows.present.shape[1])
    final = finals()[0]
    edge = float(final.ocs_m(np.array(5_000.0)))
    at = Position(np.array([-5_000.0]), np.array([0.0]), np.array([edge + 60.0]), np.array([70.0]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
    speaker._heard[0].state = InForce(runway=0, go_around=False, heading=0, altitude=words.altitude_index(900.0),
                                     angle=words.angle_index(3.0), speed=words.speed_index(75.0))
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    between = [v for v in range(words.n_altitude_levels)
               if final.decision_m < words.altitude_level_m(v) < edge - words.altitude_tolerance_m(v)]
    assert between
    altitude = np.zeros((1, 2 + words.n_altitude_levels), dtype=bool)
    altitude[0, [1 + v for v in between]] = True
    caller = {ALTITUDE: altitude}
    mask = speaker._runway_allowed(at, caller, speaker.procedure)[0]
    runway_words = column_words(RUNWAY, words, 2)
    assert mask[list(runway_words).index(1)] and not mask[list(runway_words).index(UNCHANGED)]
    for w, word in enumerate(runway_words):
        others = {c: m[0] for c, m in speaker._later_masks(np.array([word]), at, speaker.procedure, caller)[1].items()}
        options = [column_words(c, words, 2)[others[c]] for c in range(1, len(COLUMNS))]
        found = False
        for rest in product(*options):
            try:
                apply(speaker.in_force[0], [word, *rest], float(at.height_m[0]), words, 2)
            except Ungrammatical:
                continue
            found = True
            break
        assert mask[w] == found, (word, mask[w], found)


def test_after_its_second_go_around_a_flight_may_not_say_another(words):
    """D68: a caller that permits in the runway column only "go-around" and the candidates (never "unchanged") makes
    each flight alternate go-around and a runway word; with the bound of D68 as a caller mask too, no flight says more
    than 2 go-arounds, and every flight says exactly 2."""
    from ts_transformer.prior.speaker import MOST_GO_AROUNDS, go_around_bound

    model, rows = setup(words, count=3, rows=40)
    count = rows.present.shape[0]
    speaker = Speaker(model, words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    no_unchanged = np.ones((count, 4), dtype=bool)
    no_unchanged[:, 0] = False
    drawn = numbers(4, count, 12)
    for r in range(first, first + 12):
        caller = {RUNWAY: no_unchanged & go_around_bound(speaker.go_arounds, words, 2)}
        said = speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], caller)
        assert (said[:, RUNWAY] != UNCHANGED).all() and (speaker.go_arounds <= MOST_GO_AROUNDS).all()
    assert (speaker.go_arounds == MOST_GO_AROUNDS).all()
    assert go_around_bound(np.array([0, 1, 2]), words, 2)[:, 1].tolist() == [True, True, False]


def test_the_speaker_records_the_words_the_procedure_masks_blocked_and_says_none_of_them(words):
    """B6: at each row said, for each column the procedure masks rule, the words they blocked (the Training view shows
    them): never "unchanged", never a word said; before the join the DA blocks the levels below it."""
    model, rows = setup(words, count=4)
    speaker, said = speak(model, rows, words, seed=5, count_rows=20)
    assert len(speaker.procedure_blocked) == 20
    for r, blocked in enumerate(speaker.procedure_blocked):
        assert set(blocked) == set(ProcedureMasks.columns)
        for column, mask in blocked.items():
            classes = list(column_words(column, words, 2))
            assert mask.shape == (4, len(classes)) and not mask[:, classes.index(UNCHANGED)].any()
            for b in range(4):
                assert not mask[b, classes.index(int(said[b, r, column]))]
    da = finals()[0].decision_m
    below = [v for v in range(words.n_altitude_levels) if words.altitude_level_m(v) < da - words.altitude_tolerance_m(v)]
    assert below
    classes = list(column_words(ALTITUDE, words, 2))
    assert all(speaker.procedure_blocked[0][ALTITUDE][:, classes.index(v)].all() for v in below)


# ---- B9: the interface for the post-training (D96)

def subset(rows, indices):
    """The rows of the aircraft ``indices`` of a batch, in that order."""
    return type(rows)(*(value[list(indices)] for value in rows))


def speak_with(model, rows, words, ids, count_rows, *, seed=11, extra=None):
    """The aircraft ``ids`` of ``rows`` spoken together, each with its own numbers (`numbers`: aircraft b's from (seed,
    b)); the speaker and ``[B, rows, 5]`` words."""
    speaker = Speaker(model, words, [finals()] * len(ids), capacity=8)
    part = subset(rows, ids)
    first = int(part.first[0].nonzero()[0, 0])
    speaker.observe(part.between(0, first), [position(len(ids), r) for r in range(first)], extra)
    drawn = numbers(seed, max(ids) + 1, count_rows)[:, list(ids)]
    said = [speaker.speak(part.between(r, r + 1), position(len(ids), r), drawn[r - first], None, extra)
            for r in range(first, first + count_rows)]
    return speaker, np.stack(said, axis=1)


def test_an_aircraft_says_the_same_words_alone_and_in_a_batch(words):
    """D96 item 2: an aircraft's words depend on its own numbers and inputs only. Each of 6 aircraft spoken alone and
    in the batch of all 6 says the same words at every row (a difference could come only from a number within the float
    tolerance of a boundary, post-training §6.4: counted, none on this batch)."""
    model, rows = setup(words, seed=2, count=6)
    _, together = speak_with(model, rows, words, list(range(6)), 25)
    differ = sum(int((speak_with(model, rows, words, [b], 25)[1][0] != together[b]).any(axis=-1).sum()) for b in range(6))
    assert differ == 0
    _, reversed_ = speak_with(model, rows, words, list(range(5, -1, -1)), 25)
    assert np.array_equal(reversed_[::-1], together)


def test_the_log_probability_under_the_records_is_the_probability_the_speaker_drew_from(words):
    """D96 item 3: teacher-forced on the words the speaker said, under its records of the permitted words, the
    probability of each word is the one it was drawn from (the encodings agree within the float tolerance); a word a
    record blocks has probability 0; gradients flow."""
    from ts_transformer.prior.batch import target_classes
    from ts_transformer.prior.train import masked_log_probability

    model, rows = setup(words, seed=3, count=4)
    speaker = Speaker(model, words, [finals()] * 4, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    drawn_numbers = numbers(11, 4, 20)
    said = np.stack([speaker.speak(rows.between(r, r + 1), spread(4, r), drawn_numbers[r - first])
                     for r in range(first, first + 20)], axis=1)
    first = int(rows.first[0].nonzero()[0, 0])
    part = rows.between(0, first + 20)
    targets = part.targets.clone()
    targets[:, first:] = torch.as_tensor(target_classes(said))
    told = part._replace(targets=targets)
    log_p = masked_log_probability(model, told, speaker.permitted())
    drawn = torch.as_tensor(np.stack(speaker.drawn_probability, axis=1), dtype=torch.float32)
    torch.testing.assert_close(log_p[:, first:].exp(), drawn, rtol=1e-4, atol=1e-6)
    assert (log_p[:, :first] == 0).all()
    log_p[:, first:].sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)
    # a word the records block (not "unchanged", which the model blocks itself at the first step): probability 0 under
    # the records, positive under records that permit every word
    from ts_transformer.prior.speaker import Permitted

    record = speaker.permitted()
    blocked = [k for k in np.flatnonzero(~record.masks[ALTITUDE][0, 0]) if k != 0]
    assert blocked
    targets[0, first, ALTITUDE] = int(blocked[0])
    every = Permitted(tuple(np.ones_like(m) for m in record.masks), record.time_s, record.own, record.temperature)
    with torch.no_grad():
        changed = part._replace(targets=targets)
        assert masked_log_probability(model, changed, record)[0, first, ALTITUDE] == float("-inf")
        assert torch.isfinite(masked_log_probability(model, changed, every)[0, first, ALTITUDE])
        with pytest.raises(ValueError, match="records of 3 aircraft"):
            masked_log_probability(model, changed, record.select([0, 1, 2]))
        later = part._replace(time_s=part.time_s + 1000.0)
        with pytest.raises(ValueError, match="no record of the rows"):
            masked_log_probability(model, later, record)
        with pytest.raises(ValueError, match="another aircraft's records"):          # the records of other aircraft
            masked_log_probability(model, changed, record.select([3, 2, 1, 0]))
        # rows asked from 5 rows after the first said: each reads its own row's record
        asked = told.asked.clone()
        asked[:, first: first + 5] = False
        torch.testing.assert_close(masked_log_probability(model, told._replace(asked=asked), record)[:, first + 5:].exp(),
                                   drawn[:, 5:], rtol=1e-4, atol=1e-6)


def test_a_copy_continued_with_the_same_inputs_and_numbers_says_what_the_original_says(words):
    """D96 item 5: a copy of every aircraft (the same layout) continued with the same inputs and numbers says the same
    words with the same probabilities, bit for bit; a copy of chosen aircraft, repeated, carries their state: records,
    words in force, go-arounds, procedure masks."""
    model, rows = setup(words, seed=4, count=4, rows=50)
    speaker = Speaker(model, words, [finals()] * 4, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    drawn = numbers(5, 4, 30)
    for r in range(first, first + 10):
        speaker.speak(rows.between(r, r + 1), spread(4, r), drawn[r - first])
    assert not (speaker.procedure.joined == speaker.procedure.joined[0]).all()      # the aircraft's masks differ
    twin = speaker.copy(range(4))
    picked = speaker.copy([2, 2, 0])
    assert np.array_equal(picked.permitted().masks[ALTITUDE], speaker.permitted().masks[ALTITUDE][[2, 2, 0]])
    some, every = speaker.permitted([2, 2, 0]), speaker.permitted().select([2, 2, 0])     # D181 (58)
    assert all(np.array_equal(a, b, equal_nan=a.dtype.kind == "f") for a, b in zip(
        (*some.masks, some.time_s, some.own), (*every.masks, every.time_s, every.own)))
    assert picked.in_force == tuple(speaker.in_force[i] for i in (2, 2, 0))
    assert np.array_equal(picked.go_arounds, speaker.go_arounds[[2, 2, 0]])
    assert np.array_equal(picked.procedure.joined, speaker.procedure.joined[[2, 2, 0]])
    chosen = subset(rows, [2, 2, 0])
    for r in range(first + 10, first + 30):
        a = speaker.speak(rows.between(r, r + 1), spread(4, r), drawn[r - first])
        b = twin.speak(rows.between(r, r + 1), spread(4, r), drawn[r - first])
        assert np.array_equal(a, b) and np.array_equal(speaker.drawn_probability[-1], twin.drawn_probability[-1])
        at = spread(4, r)
        c = picked.speak(chosen.between(r, r + 1), Position(*(v[[2, 2, 0]] for v in at)), drawn[r - first][[2, 2, 0]])
        assert np.array_equal(c, a[[2, 2, 0]])        # another layout: the same words (none near a boundary here)
    assert np.array_equal(speaker.permitted().masks[RUNWAY], twin.permitted().masks[RUNWAY])


def whole(past):
    """Each line's rows written as a past without a front holds them: its front's (`Past.front`), then its own
    (multi-aircraft control D190 (2)) — keys, values ``[B, heads, rows, head]`` and present ``[B, rows]``."""
    own = past.rows - past.start
    if past.front is None:
        return past.keys[:, :, :own], past.values[:, :, :own], past.present[:, :own]
    front = past.front
    return (torch.cat((front.keys[front.of], past.keys[:, :, :own]), dim=2),
            torch.cat((front.values[front.of], past.values[:, :, :own]), dim=2),
            torch.cat((front.present[front.of], past.present[:, :own]), dim=1))


def test_a_copy_keeps_its_rows_and_one_step_of_room_in_its_own_storage(words, monkeypatch):
    """D183 (1), (2): a copy's cache is its own storage, allocated once (no clone, no growth: the rows selected into
    it), holding the rows written and one step of room (`CACHE_STEP_ROWS`), whatever the room of the speaker copied;
    multi-aircraft control D190 (2): the copies of one aircraft hold its rows written once, as their front."""
    from ts_transformer.prior.cache import CACHE_STEP_ROWS

    model, rows = setup(words, seed=4, count=4, rows=50)
    speaker = Speaker(model, words, [finals()] * 4, capacity=400)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    drawn = numbers(5, 4, 10)
    for r in range(first, first + 10):
        speaker.speak(rows.between(r, r + 1), spread(4, r), drawn[r - first])
    written = speaker.memory.layers[0].rows
    assert written == first + 10 and speaker.memory.layers[0].keys.shape[2] == 400 and speaker.memory.layers[0].front is None
    clones, grown = [], []
    real = torch.Tensor.clone
    monkeypatch.setattr(torch.Tensor, "clone", lambda self, *a, **k: clones.append(1) or real(self, *a, **k))
    from ts_transformer.prior.cache import Past

    real_grown = Past.grown
    monkeypatch.setattr(Past, "grown", lambda self, capacity: grown.append(1) or real_grown(self, capacity))
    picked = speaker.copy([2, 2, 0])
    monkeypatch.undo()
    assert clones == [] and grown == []                # its storage allocated once, the rows selected into it
    for p, q in zip(speaker.memory.layers, picked.memory.layers):
        assert q.rows == q.start == written and q.front.keys.shape[0] == 2           # aircraft 2's copies: one front
        assert q.keys.shape[2] == q.values.shape[2] == q.present.shape[1] == CACHE_STEP_ROWS
        keys, values, present = whole(q)
        assert torch.equal(keys, p.keys[[2, 2, 0], :, :written]) and torch.equal(values, p.values[[2, 2, 0], :, :written])
        assert torch.equal(present, p.present[[2, 2, 0], :written]) and not q.present.any()
        before = p.keys.clone()
        q.front.keys.add_(1.0)
        q.front.present.zero_()
        assert torch.equal(p.keys, before) and p.present[:, :written].any()        # its own storage


class Recorder(torch.nn.Module):
    """An added module (§7 item 5) whose output is zero; it keeps every input of the caller it is given."""

    def __init__(self, seen):
        super().__init__()
        self.seen = seen

    def forward(self, x, extra):
        self.seen.append(extra)
        return torch.zeros_like(x)


def test_the_speaker_gives_the_added_modules_the_caller_s_input_and_a_zero_module_changes_no_word(words):
    """D96 item 1: every layer's added module gets the caller's input at every row the speaker encodes or says; one
    whose output is zero changes no word."""
    model, rows = setup(words, seed=6, count=3)
    _, plain = speak_with(model, rows, words, [0, 1, 2], 15)
    seen = []
    model.add_at_each_layer(lambda i: Recorder(seen))
    model.eval()                                            # D107: the added modules too
    token = object()
    _, added = speak_with(model, rows, words, [0, 1, 2], 15, extra=token)
    assert np.array_equal(added, plain)
    assert len(seen) == len(model.layers) * (1 + 15) and all(item is token for item in seen)   # observe once, 15 rows


def test_draw_takes_the_first_class_whose_cumulative_probability_passes_the_number():
    from ts_transformer.prior.speaker import draw

    probabilities = torch.tensor([[0.25, 0.0, 0.5, 0.25]] * 6, dtype=torch.float32)     # exact in binary
    numbers_ = np.array([0.0, 0.2499, 0.25, 0.7499, 0.75, 0.999999999])
    assert draw(probabilities, numbers_)[:, 0].tolist() == [0, 0, 2, 2, 3, 3]     # never class 1 (probability 0)
    one = torch.tensor([[0.0, 1.0, 0.0]])
    assert draw(one, np.array([0.999999999]))[:, 0].tolist() == [1]
    # a float sum short of 1: a number past it says the last class of positive probability, never a zero one
    short = torch.tensor([[0.3, 0.6999999, 0.0]], dtype=torch.float32)
    assert draw(short, np.array([0.99999999]))[:, 0].tolist() == [1]


def test_records_of_airports_with_other_numbers_of_candidates_go_with_their_aircraft(words):
    """The runway column's width is a batch's (2 + its most candidates): a speaker of a 2-candidate and a 1-candidate
    aircraft, a copy of the 1-candidate one twice spoken on in a batch of its own width, gives its records; under them
    the log-probability of its words, scored in a batch beside a 2-candidate aircraft, is the probability it drew."""
    import dataclasses

    from ts_transformer.prior.batch import target_classes
    from ts_transformer.prior.speaker import Permitted
    from ts_transformer.prior.train import masked_log_probability

    torch.manual_seed(7)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL)).eval()
    rng = np.random.default_rng(7)
    sentences = [prior_sentence(rng, words, candidates=k, rows=40, first_step=8) for k in (2, 1)]
    rows = collate(sentences, CPU)
    one = dataclasses.replace(parallel_airport(), candidates=parallel_airport().candidates[:1])
    finals_one = (Final(one, 0, FAF_M, fas_course_geometry(3000.0), (), MISSED_M),)
    speaker = Speaker(model, words, [finals(), finals_one], capacity=8)
    speaker.observe(rows.between(0, 8), [spread(2, r) for r in range(8)])
    drawn = numbers(9, 2, 20)
    said = [speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[r - 8]) for r in range(8, 13)]
    copy = speaker.copy([1, 1])
    alone = collate([sentences[1]] * 2, CPU)                                   # the copy's own width: 1 candidate
    for r in range(13, 20):
        at = spread(2, r)
        said.append(copy.speak(alone.between(r, r + 1), Position(*(v[[1, 1]] for v in at)), drawn[r - 8][[1, 1]]))
    copied = copy.permitted()
    assert copied.masks[RUNWAY].shape[-1] == 4 and not copied.masks[RUNWAY][:, 5:, 3].any()   # no candidate 2 after
    for r in range(13, 20):                                     # the original speaks on: the 2-candidate aircraft's rows
        speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[r - 8])
    original = speaker.permitted().select([0])
    first_ = copied.select([0])
    record = Permitted(tuple(np.concatenate(pair) for pair in zip(first_.masks, original.masks)),
                       np.concatenate([first_.time_s, original.time_s]), np.concatenate([first_.own, original.own]),
                       first_.temperature)
    # the copy's first aircraft scored first in a batch with the 2-candidate aircraft (4 runway classes); its words: the
    # original's aircraft 1 to row 12, the copy's from row 13
    told = [said[k][1] for k in range(5)] + [said[k][0] for k in range(5, 12)]
    batch = collate([sentences[1], sentences[0]], CPU).between(0, 20)
    targets = batch.targets.clone()
    targets[0, 8:20] = torch.as_tensor(target_classes(np.stack(told)))
    batch = batch._replace(targets=targets)
    with torch.no_grad():
        log_p = masked_log_probability(model, batch, record)
        torch.testing.assert_close(log_p[0, 8:20].exp(), torch.as_tensor(np.stack(copy.drawn_probability)[:, 0],
                                                                         dtype=torch.float32), rtol=1e-4, atol=1e-6)
        # a record narrower than the batch's classes permits none of the extra ones (here: 3 of 4 runway classes)
        narrow = Permitted(tuple(m[..., :3] if c == RUNWAY else m for c, m in enumerate(record.masks)), record.time_s,
                           record.own, record.temperature)
        torch.testing.assert_close(masked_log_probability(model, batch, narrow)[0], log_p[0])
        # one wider than the batch is refused only when it permits a class past it
        alone_batch = collate([sentences[1]] * 2, CPU).between(0, 20)
        masked_log_probability(model, alone_batch, copied)                    # 4 wide, 3 classes: allowed
        wide = Permitted(tuple(m.copy() for m in copied.masks), copied.time_s, copied.own, copied.temperature)
        wide.masks[RUNWAY][:, 0, 3] = True
        with pytest.raises(ValueError, match="past the batch"):
            masked_log_probability(model, alone_batch, wide)


def test_the_speaker_refuses_a_training_model_and_a_row_not_after_the_last(words):
    model, rows = setup(words, seed=8, count=2)
    with pytest.raises(ValueError, match="training"):
        Speaker(model.train(), words, [finals()] * 2, capacity=8)
    speaker = Speaker(model.eval(), words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(2, r) for r in range(first)])
    speaker.speak(rows.between(first, first + 1), position(2, first), numbers(1, 2, 1)[0])
    speaker.speak(rows.between(first + 1, first + 2), position(2, first + 1), numbers(1, 2, 1)[0])
    with pytest.raises(ValueError, match="time order"):
        speaker.speak(rows.between(first + 1, first + 2), position(2, first + 1), numbers(1, 2, 1)[0])
    model.train()
    with pytest.raises(ValueError, match="training"):
        speaker.speak(rows.between(first + 2, first + 3), position(2, first + 2), numbers(1, 2, 1)[0])
    model.eval()


def test_what_a_loop_reads_of_the_speaker_does_not_change_it(words):
    """D106 item 6: the words in force, the go-arounds said and the number of candidates a loop reads are copies."""
    model, rows = setup(words, seed=9, count=2)
    speaker = Speaker(model, words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(2, r) for r in range(first)])
    said = speaker.speak(rows.between(first, first + 1), position(2, first), numbers(1, 2, 1)[0])
    in_force = speaker.in_force
    heard, go_arounds, candidates = speaker.heard, speaker.go_arounds, speaker.n_candidates
    heard[0].hear(said[1], 500.0, 99.0)                      # another row heard by the copy
    go_arounds[:] = 7
    candidates[:] = 0
    assert speaker.in_force == in_force and (speaker.go_arounds == 0).all() and (speaker.n_candidates == 2).all()
    assert heard[0].state != in_force[0] or heard[0].said_s.max() == 99.0
    assert speaker.heard[0].said_s.max() < 99.0


def test_a_refused_row_leaves_the_speaker_as_it_was(words):
    """A row refused after the speaker began it (here: no word of a column permitted, D62) changes nothing — its cache,
    procedure masks, words heard, go-arounds and records — so the next row is said as by a speaker that never saw it
    (a copy taken before), bit for bit."""
    model, rows = setup(words, seed=10, count=2)
    speaker = Speaker(model, words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(2, r) for r in range(first)])
    drawn = numbers(3, 2, 6)
    for r in range(first, first + 3):
        speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[r - first])
    twin = speaker.copy(range(2))
    r = first + 3
    nothing = np.zeros((2, 1 + words.n_heading), dtype=bool)
    with pytest.raises(ValueError, match="no permitted word"):
        speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[3], {HEADING: nothing})
    assert [p.rows for p in speaker.memory.layers] == [p.rows for p in twin.memory.layers]
    assert speaker.in_force == twin.in_force and np.array_equal(speaker.go_arounds, twin.go_arounds)
    for name in ("joined", "dipped", "cleared"):
        assert np.array_equal(getattr(speaker.procedure, name), getattr(twin.procedure, name)), name
    assert len(speaker.drawn_probability) == len(twin.drawn_probability) == 3
    assert all(len(rows_) == 3 for rows_ in speaker.forbidden.values()) and len(speaker.procedure_blocked) == 3
    a = speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[3])
    b = twin.speak(rows.between(r, r + 1), spread(2, r), drawn[3])
    assert np.array_equal(a, b) and np.array_equal(speaker.drawn_probability[-1], twin.drawn_probability[-1])


def test_a_module_in_training_mode_inside_an_eval_model_is_refused(words):
    """D107: the speaker and the log-probability under its records refuse a model of which any module is in training
    mode — an added module too; the teacher-forced loss (`batch_nll`) does not."""
    from ts_transformer.prior.train import batch_nll, masked_log_probability

    model, rows = setup(words, seed=11, count=2)
    model.layers[1].train()
    with pytest.raises(ValueError, match="D107"):
        Speaker(model, words, [finals()] * 2, capacity=8)
    model.eval()
    speaker = Speaker(model, words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(2, r) for r in range(first)])
    speaker.speak(rows.between(first, first + 1), spread(2, first), numbers(1, 2, 1)[0])
    model.add_at_each_layer(lambda i: Recorder([]))                       # added modules, in training mode
    with pytest.raises(ValueError, match="D107"):
        speaker.speak(rows.between(first + 1, first + 2), spread(2, first + 1), numbers(1, 2, 1)[0])
    told = rows.between(0, first + 1)
    with pytest.raises(ValueError, match="D107"):
        masked_log_probability(model, told, speaker.permitted())
    batch_nll(model, told)                                                # the data term reads either mode
    model.eval()
    masked_log_probability(model, told._replace(targets=told.targets), speaker.permitted())


def test_rows_come_in_time_order_and_none_is_observed_after_one_is_said(words):
    model, rows = setup(words, seed=12, count=2)
    speaker = Speaker(model, words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first - 1), [spread(2, r) for r in range(first - 1)])
    with pytest.raises(ValueError, match="time order"):                   # not after the last observed row
        speaker.observe(rows.between(first - 2, first - 1), [spread(2, first - 2)])
    speaker.observe(rows.between(first - 1, first), [spread(2, first - 1)])
    with pytest.raises(ValueError, match="time order"):                   # the first row said: after it too
        speaker.speak(rows.between(first - 1, first)._replace(first=rows.between(first, first + 1).first),
                      spread(2, first - 1), numbers(1, 2, 1)[0])
    speaker.speak(rows.between(first, first + 1), spread(2, first), numbers(1, 2, 1)[0])
    with pytest.raises(ValueError, match="observed before it"):
        speaker.observe(rows.between(first + 1, first + 2)._replace(first=torch.zeros_like(rows.first[:, :1])),
                        [spread(2, first + 1)])


def test_the_speaker_keeps_the_row_whose_runway_word_ends_g(words):
    """D64 through the speaker: a row said under G whose runway word (a candidate) ends it, below the entry height before
    the join, is kept as the masks' state — the passage below the entry height starts at that row."""
    model, rows = setup(words, seed=13, count=1)
    speaker = Speaker(model, words, [finals()], capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(1, r) for r in range(first)])
    speaker._heard[0].state = InForce(runway=0, go_around=True, heading=0, altitude=words.altitude_index(900.0),
                                     angle=words.angle_index(3.0), speed=words.speed_index(75.0))
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    low = finals()[0].entry_m - 100.0
    at = Position(np.array([-20_000.0]), np.array([0.0]), np.array([low]), np.array([70.0]))
    runway_words = column_words(RUNWAY, words, 2)
    said = speaker.speak(rows.between(first + 1, first + 2), at, numbers(1, 1, 1)[0], {RUNWAY: (runway_words == 0)[None]})
    assert said[0, RUNWAY] == 0 and not speaker.in_force[0].go_around
    assert speaker.procedure.dipped[0, 0] and not speaker.procedure.cleared[0]


def test_the_speaker_refuses_a_row_marked_first_otherwise_and_positions_not_one_for_each_row(words):
    """B12 (§7 item 3): `observe` refuses positions that are not one for each row and each aircraft; `speak` refuses a
    row whose mark of the first predicted step is not, for an aircraft, whether nothing is in force yet (a later row
    marked first would draw without "unchanged" while its record permits it). Both before any change."""
    import torch

    model, rows = setup(words, seed=14, count=2)
    speaker = Speaker(model, words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    with pytest.raises(ValueError, match="one for each of the"):
        speaker.observe(rows.between(0, first), [position(2, r) for r in range(first - 1)])
    with pytest.raises(ValueError, match="one for each of the"):
        speaker.observe(rows.between(0, first), [position(1, r) for r in range(first)])
    speaker.observe(rows.between(0, first), [position(2, r) for r in range(first)])      # the refusals changed nothing
    unmarked = rows.between(first, first + 1)._replace(first=torch.zeros_like(rows.first[:, :1]))
    with pytest.raises(ValueError, match="mark of the first predicted step"):
        speaker.speak(unmarked, position(2, first), numbers(1, 2, 1)[0])
    assert not speaker.permitted_rows and all(state is None for state in speaker.in_force)
    speaker.speak(rows.between(first, first + 1), position(2, first), numbers(1, 2, 1)[0])
    marked = rows.between(first + 1, first + 2)._replace(first=rows.between(first, first + 1).first)
    with pytest.raises(ValueError, match=r"aircraft \[0, 1\]: the row's mark of the first predicted step"):
        speaker.speak(marked, position(2, first + 1), numbers(1, 2, 1)[0])
    assert len(speaker.permitted_rows) == 1
    speaker.speak(rows.between(first + 1, first + 2), position(2, first + 1), numbers(1, 2, 1)[0])


def test_a_row_the_caller_refuses_leaves_the_speaker_as_it_was(words):
    """B12 (§7 item 7, vocabulary D80): when the caller's last step (`accept`: a closed loop's executor) refuses the
    row's words, the speaker keeps nothing of it; the row said again then says what a speaker never refused says."""
    model, rows = setup(words, seed=15, count=2)
    first = int(rows.first[0].nonzero()[0, 0])

    def said(refuse):
        speaker = Speaker(model, words, [finals()] * 2, capacity=8)
        speaker.observe(rows.between(0, first), [position(2, r) for r in range(first)])
        out = []
        for r in range(first, first + 4):
            if refuse and r == first + 1:
                def no(words_row):
                    raise ValueError("the executor refuses the row")
                with pytest.raises(ValueError, match="executor refuses"):
                    speaker.speak(rows.between(r, r + 1), position(2, r), numbers(3, 2, 4)[r - first], accept=no)
                assert len(speaker.permitted_rows) == 1 and len(speaker.drawn_probability) == 1
            out.append(speaker.speak(rows.between(r, r + 1), position(2, r), numbers(3, 2, 4)[r - first]))
        return np.stack(out), np.stack(speaker.drawn_probability), speaker.go_arounds

    a, b = said(False), said(True)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


def test_a_change_of_runway_outside_a_go_around_keeps_each_candidate_s_join_and_passage(words):
    """D122: the masks keep, for each candidate, its join and its passage below its entry height before the join from
    row 0 or the last go-around, whatever runway was in force at those rows — a change of runway outside a go-around
    starts neither again (the new runway has the rows flown under the one before); a go-around does."""
    finals_b = finals()
    masks = ProcedureMasks([finals_b], words)
    far = np.array([-40_000.0]), np.array([0.0])
    low = np.array([masks.entry_low[0, 1] - 50.0])                   # under candidate 1's entry height, not joined
    masks.track(*far, low, np.array([False]))                       # a row flown under runway 0 in force
    masks.after_row(*far, low, np.array([False]))
    assert masks.dipped[0, 1] and not masks.joined[0, 1]
    climb = 1 + words.angle_climb
    # the runway changes to candidate 1 (no go-around): its passage, made under runway 0, bars the climb
    speed = np.array([70.0])
    assert not masks.permitted(ANGLE, np.array([1]), np.array([False]), *far, low, speed, *no_words(1))[0, climb]
    assert ProcedureMasks([finals_b], words).permitted(ANGLE, np.array([1]), np.array([False]), *far, low, speed,
                                                       *no_words(1))[0, climb]
    grid = [(e, n) for e in np.arange(-20_000.0, 0.0, 250.0) for n in np.arange(-3_000.0, 3_000.0, 100.0)
            if finals_b[1].inside(np.array(e), np.array(n)) and not finals_b[0].inside(np.array(e), np.array(n))]
    e, n = (np.array([value]) for value in grid[0])                  # inside candidate 1's region alone
    masks.track(e, n, low, np.array([False]))
    masks.after_row(e, n, low, np.array([False]))
    assert masks.joined[0, 1] and not masks.joined[0, 0]             # joined under runway 0 in force: kept for 1
    masks.track(*far, low, np.array([True]))                        # a go-around starts both again
    assert not masks.joined.any() and not masks.dipped.any()


def _mixed_finals():
    """A 2-candidate and a 1-candidate airport's finals (a batch of both pads the second's arrays)."""
    import dataclasses

    one = dataclasses.replace(parallel_airport(), candidates=parallel_airport().candidates[:1])
    return finals(), (Final(one, 0, FAF_M, fas_course_geometry(3000.0), (), MISSED_M),)


def test_the_masks_open_today_s_set_and_the_one_before_the_ocs_floor():
    """The user, 2026-11-14 (v6 + the models recorded before open): a model recorded under ``procedure-masks-v5`` (the
    glidepath lower edge) opens and speaks under today's masks; no other set opens."""
    from vocabulary.masks.procedure import EARLIER_MASKS, PROCEDURE_MASKS, opens_under_today

    assert (PROCEDURE_MASKS, EARLIER_MASKS) == ("procedure-masks-v6", ("procedure-masks-v5",))
    assert opens_under_today("procedure-masks-v6") and opens_under_today("procedure-masks-v5")
    assert not any(opens_under_today(name) for name in ("procedure-masks-v4", "procedure-masks-v7", "", "another"))


def test_the_ocs_floor_is_the_w_ocs_of_faa_order_8260_58d():
    """The user, 2026-11-14: the masks' floor is the LPV minima's W OCS as FAA Order 8260.58D writes it — its origin on
    the order's example of Formula 3-4-2 (TCH 55 ft, 3.1°: 1154 − 55/tan 3.1° ≈ 138.45 ft, so 200 ft), its elevation on
    the example of Formula 3-4-6 (LTP 1125.4 ft, 5280 ft from the LTP: ≈ 1280.35 ft MSL; the order's examples keep two
    decimals, 1-2-2, so its 1.74° is atan(3.1/102) rounded), the threshold's elevation between the threshold and the
    origin, and below the glidepath everywhere inside the FAF, more so with distance (the plane rises at 1.68° for 3°)."""
    from geokit import FT_M


    data = parallel_airport().to_dict()
    data["candidates"][0]["elevation_m"] = 1125.4 * FT_M
    data["candidates"][0]["vertical_path"] = {**data["candidates"][0]["vertical_path"], "crossing_height_m": 55.0 * FT_M,
                                              "glidepath_deg": 3.1}
    geometry = AirportGeometry.from_dict(data)
    final = Final(geometry, 0, FAF_M, fas_course_geometry(3000.0), (), MISSED_M)
    assert final.ocs_origin_m == pytest.approx(200.0 * FT_M, abs=1e-9)
    assert np.degrees(final.ocs_angle_rad) == pytest.approx(1.74, abs=0.005)
    msl_ft = (float(final.ocs_m(np.array(5280.0 * FT_M))) + geometry.elevation_m) / FT_M
    assert msl_ft == pytest.approx(1280.35, abs=0.1)
    assert np.allclose(final.ocs_m(np.array([0.0, 30.0, 200.0 * FT_M])), final.threshold_m, rtol=0.0, atol=1e-6)
    d = np.linspace(500.0, FAF_M, 50)
    gap = final.glidepath_m(d) - final.ocs_m(d)
    assert (gap > 0.0).all() and (np.diff(gap) > 0.0).all()


def test_the_region_and_the_floor_are_the_procedures(words):
    """B14, D187: the masks read each aircraft's finals as numbers (`procedure.final_values`, read by the C++ masks); on
    points about each final — before and past the threshold and the FAF, on the course, inside and outside the cone's
    edge, and a sweep down its course — a point is inside the region (`Final.inside`, C++ `region`) where it lies between
    the threshold and the FAF and within the LPV cone's half width (`course_halfwidth_m`), and the OCS floor
    (`Final.floor_m`, C++) is the W OCS's definition in Python (`Final.ocs_m`) there and NaN elsewhere,
    for an airport of two candidates and one of one padded beside it; the entry heights less their band are
    `entry_low_m`'s."""
    import math

    from vocabulary.masks.procedure import entry_low_m, final_values

    two, one = _mixed_finals()
    values = final_values([two, one], 2)
    rows = 0
    for b, airport in enumerate((two, one)):
        for k, final in enumerate(airport):
            assert np.array_equal(values[b, k], final.values())
            candidate = final.geometry.candidates[k]
            course = math.radians(candidate.course_deg)
            points, wanted = [], []
            for d in (-300.0, -0.1, 0.1, final.faf_m / 2.0, final.faf_m - 0.1, final.faf_m + 0.1,
                      final.faf_m + 1_000.0, *np.linspace(-300.0, final.faf_m + 1_000.0, 81)):
                half = float(course_halfwidth_m(max(d, 0.0), final.cone))
                for across in (0.0, 0.5, 0.999, 1.001, 3.0, -0.999, -1.001):
                    off = across * half
                    points.append((candidate.threshold_e_m - d * math.sin(course) + off * math.cos(course),
                                   candidate.threshold_n_m - d * math.cos(course) - off * math.sin(course)))
                    wanted.append((0.0 <= d <= final.faf_m and abs(across) < 1.0, d))
            e, n = (np.array(v) for v in zip(*points))
            inside, floor = final.inside(e, n), final.floor_m(e, n)
            assert inside.tolist() == [w for w, _ in wanted], (b, k)
            # the optimizer's judge's region (`traffic_scene.final`, Python) is the same as the masks' (C++)
            before, right, _ = relative_to_threshold(e, n, 0.0, candidate.threshold_e_m, candidate.threshold_n_m,
                                                     candidate.course_deg)
            assert inside.tolist() == inside_final(before, right, final.faf_m, final.cone).tolist(), (b, k)
            d = np.array([d for _, d in wanted])
            assert np.isnan(floor[~inside]).all()
            assert np.allclose(floor[inside], final.ocs_m(d[inside]), rtol=0.0, atol=1e-6)
            assert inside.any() and not inside.all()
            assert final.inside(e[0], n[0]).shape == ()                # one point: its own shape
            rows += len(e)
    assert np.isnan(values[1, 1]).all()                              # the airport of one candidate: padded with NaN
    masks = ProcedureMasks([two, one], words)
    assert masks.entry_low[0].tolist() == [entry_low_m(f, words) for f in two]
    assert masks.entry_low[1, 0] == entry_low_m(one[0], words) and np.isnan(masks.entry_low[1, 1])
    assert rows > 1000


def test_an_aircrafts_procedure_masks_do_not_depend_on_the_other_aircraft_of_its_batch(words):
    """B14: the masks of a batch of 400 aircraft of two airports (one with fewer candidates: its arrays padded) are
    each aircraft's masks alone — random rows inside, outside and at the edge of each final's region (positions drawn
    about the FAF and the cone's edge), heights about the edge, the DA and the entry height, ground speeds of 50 to
    90 m/s, under G held, ended and none, every runway word, over 12 rows, each row's masks asked before its
    `after_row`, with rule 4 on (T 8 s); and a copy (`select`) keeps them. The rules themselves are the tests above, the
    arrays the finals' definition (the test before); positions not in float64 are refused."""
    two, one = _mixed_finals()
    count = 400
    airports = [two if b % 3 else one for b in range(count)]
    rules = ProcedureRules(8.0)
    together = ProcedureMasks(airports, words, rules)
    alone = [ProcedureMasks([airport], words, rules) for airport in airports]
    rng = np.random.default_rng(14)
    final = two[0]
    for row in range(12):
        d = np.where(rng.random(count) < 0.7, rng.uniform(-500.0, FAF_M + 2_000.0, count),
                     FAF_M + rng.normal(0.0, 5.0, count))
        half = course_halfwidth_m(np.maximum(d, 0.0), final.cone)
        off = half * rng.choice([0.0, 0.5, 0.999, 1.0, 1.001, 2.0], count) * rng.choice([-1.0, 1.0], count)
        e, n = -d, off                     # the test airport's courses are 090° from thresholds at e = 0: d before it
        base = rng.choice([final.entry_m, final.decision_m, 200.0, 600.0], count)
        h = base + rng.normal(0.0, 30.0, count)
        v = rng.uniform(50.0, 90.0, count)
        before = rng.random(count) < 0.2
        after = before & (rng.random(count) < 0.5)
        together.track(e, n, h, before)
        for b, m in enumerate(alone):
            m.track(e[b: b + 1], n[b: b + 1], h[b: b + 1], before[b: b + 1])
        runway = np.array([rng.integers(len(a)) for a in airports])
        for go_around in (after, before):
            for column in ProcedureMasks.columns:
                batch = together.permitted(column, runway, go_around, e, n, h, v, *no_words(count))
                single = [m.permitted(column, runway[b: b + 1], go_around[b: b + 1], e[b: b + 1], n[b: b + 1],
                                      h[b: b + 1], v[b: b + 1], *no_words(1))[0] for b, m in enumerate(alone)]
                assert np.array_equal(batch, np.stack(single)), (row, column)
        together.after_row(e, n, h, after)
        for b, m in enumerate(alone):
            m.after_row(e[b: b + 1], n[b: b + 1], h[b: b + 1], after[b: b + 1])
        for b, m in enumerate(alone):
            width = len(airports[b])                                   # the batch pads an airport of fewer candidates
            for attribute in ("joined", "dipped"):
                state = getattr(together, attribute)[b]
                assert np.array_equal(state[:width], getattr(m, attribute)[0]) and not state[width:].any(), (row, b)
            assert together.cleared[b] == m.cleared[0], (row, b)
    assert together.joined.any() and together.dipped.any() and not together.joined.all()   # the rows reach every case
    picked = [3, 3, 0]
    copy = together.select(picked)                                     # a speaker's copy keeps each aircraft's state
    none, kept = np.zeros(len(picked), dtype=np.int64), np.zeros(len(picked), dtype=bool)
    for column in ProcedureMasks.columns:
        single = [alone[b].permitted(column, none[:1], kept[:1], e[b: b + 1], n[b: b + 1], h[b: b + 1],
                                     v[b: b + 1], *no_words(1))[0] for b in picked]
        assert np.array_equal(copy.permitted(column, none, kept, e[picked], n[picked], h[picked], v[picked],
                                             *no_words(len(picked))), np.stack(single))
    assert not together.permitted(HEADING, runway, after, e, n, h, v, *no_words(count))[:, 1:].all()   # rule 4
    with pytest.raises(TypeError, match="float64 positions"):
        masks(words).track(np.array([0.0], dtype=np.float32), np.array([0.0]), np.array([500.0]), np.array([False]))


def _spoken(model, rows, words, cache, count_rows=20):
    """The 4 aircraft of ``rows`` spoken ``count_rows`` rows by a speaker with or without the cache; the speaker and
    ``[B, rows, 5]`` words."""
    speaker = Speaker(model, words, [finals()] * 4, capacity=8, cache=cache)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    drawn = numbers(9, 4, count_rows)
    said = [speaker.speak(rows.between(r, r + 1), spread(4, r), drawn[r - first]) for r in range(first, first + count_rows)]
    return speaker, np.stack(said, axis=1)


def test_a_speaker_without_the_cache_says_what_the_speaker_with_it_says_and_is_never_copied(words):
    """D304: without the cache (`memory.Uncached`: the model on every row again at each row) the speaker says the same
    words with the same numbers, from distributions equal to the float tolerance; it is never copied or joined."""
    model, rows = setup(words, seed=3, count=4, rows=40)
    cached, a = _spoken(model, rows, words, True)
    uncached, b = _spoken(model, rows, words, False)
    assert np.array_equal(a, b)
    np.testing.assert_allclose(np.stack(uncached.drawn_probability), np.stack(cached.drawn_probability), rtol=1e-5)
    for column in cached.forbidden:
        np.testing.assert_allclose(np.stack(uncached.forbidden[column]), np.stack(cached.forbidden[column]),
                                   rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError, match="not copied"):
        uncached.copy([0, 1])
    with pytest.raises(ValueError, match="not joined"):
        Speaker.together([(uncached, [0], 0), (uncached, [1], 0)], CPU, None)


def test_without_the_cache_an_input_of_the_added_modules_for_some_rows_only_is_refused(words):
    """D304: the uncached speaker joins the inputs of the added modules of all its rows; None for some rows and an input
    for others cannot be joined."""
    from ts_transformer.prior.memory import Uncached

    model, rows = setup(words, seed=3, count=4, rows=40)
    _, _, memory = Uncached.empty().extend(model, rows.between(0, 1), None)
    with pytest.raises(ValueError, match="some rows and none for others"):
        memory.extend(model, rows.between(1, 2), object())


# ---- rule 4, the LPV cone (`vocabulary.masks.procedure`: the optional rule, `ProcedureRules`)

#: Rule 4 on at Δ 4 s: T = Δ + the heading lead (the test spec's 4 s).
LATERAL = ProcedureRules(8.0)
#: Rules 4–6 on at Δ 4 s.
FULL = ProcedureRules(8.0, True)


def _turned_finals(course_deg):
    """`finals()` with both candidates' courses turned to ``course_deg`` (the thresholds kept)."""
    import dataclasses

    geometry = parallel_airport()
    turned = dataclasses.replace(geometry, candidates=type(geometry.candidates)(
        dataclasses.replace(c, course_deg=course_deg) for c in geometry.candidates))
    return tuple(Final(turned, k, FAF_M, fas_course_geometry(3000.0), (), MISSED_M) for k in range(2))


def test_the_rules_a_loop_builds_take_t_from_its_interval_and_the_heading_lead(words):
    """The rule set a loop builds (`ProcedureRules.of`, one per name of `PROCEDURE_RULES`): "final" rules 1–3 (no
    optional rule but 12); "lpv-cone" rule 4 with T = Δ + the heading lead; "full" rules 4–6 with the same T; rule 12
    under every name, with T = Δ + the angle lead. Another name is refused, and so are the legs without T."""
    lead, level_off = words.spec.heading_lead_s, 4.0 + words.spec.angle_lead_s
    for name in PROCEDURE_RULES:
        assert ProcedureRules.of(name, 4.0, words.spec).level_off_horizon_s == level_off, name
    assert ProcedureRules.of("final", 4.0, words.spec) == ProcedureRules(level_off_horizon_s=level_off)
    assert ProcedureRules.of("lpv-cone", 4.0, words.spec) == ProcedureRules(4.0 + lead, level_off_horizon_s=level_off)
    assert ProcedureRules.of("full", 4.0, words.spec) == ProcedureRules(4.0 + lead, True, level_off_horizon_s=level_off)
    with pytest.raises(ValueError, match="not one of"):
        ProcedureRules.of("legs", 4.0, words.spec)
    with pytest.raises(ValueError, match="legs"):
        ProcedureRules(None, True)


def test_rule_4_blocks_the_heading_words_whose_straight_run_leaves_the_region(words):
    """Rule 4 on "09"'s final (course 090°): 5 km out on the centreline at 70 m/s (a run of 560 m), the course and the
    reverse stay inside, a right angle either way leaves. Near the FAF
    the reverse leaves (back beyond the FAF); 300 m before the threshold the course leaves (past it). "Unchanged"
    is never blocked; outside the region, under G and with the rule off nothing is. The region is the runway in force's
    (inside "09L"'s alone: blocked under "09L", not under "09"); a faster aircraft runs further."""
    final = finals()[0]
    on, off = ProcedureMasks([finals()], words, LATERAL), ProcedureMasks([finals()], words)
    relative = [words.heading_relative_deg(k) for k in range(words.n_heading)]
    course, back, across = relative.index(0.0), relative.index(180.0), relative.index(90.0)

    def heading(m, e, **kwargs):
        return permitted(m, words, HEADING, e=e, height=500.0, **kwargs)

    mid = heading(on, -5_000.0)
    assert mid[0] and mid[1 + course] and mid[1 + back] and not mid[1 + across]
    assert not mid[1 + relative.index(-90.0)]
    # clockwise from the course: 200 m right of the centreline (south of it), +45° runs further right and leaves,
    # -45° runs back toward it; 200 m left, the other way round
    right, left = heading(on, -5_000.0, n=-200.0), heading(on, -5_000.0, n=200.0)
    assert right[1 + relative.index(-45.0)] and not right[1 + relative.index(45.0)]
    assert left[1 + relative.index(45.0)] and not left[1 + relative.index(-45.0)]
    near_faf = heading(on, -(FAF_M - 300.0))
    assert near_faf[1 + course] and not near_faf[1 + back]
    near_threshold = heading(on, -300.0)
    assert near_threshold[0] and not near_threshold[1 + course] and near_threshold[1 + back]
    assert heading(on, -20_000.0).all() and heading(on, -5_000.0, go_around=True).all() and heading(off, -5_000.0).all()
    beside = PARALLEL_SPACING_M
    assert finals()[1].inside(np.array(-5_000.0), np.array(beside)) and not final.inside(np.array(-5_000.0),
                                                                                           np.array(beside))
    assert heading(on, -5_000.0, n=beside, runway=0).all() and not heading(on, -5_000.0, n=beside, runway=1)[1 + across]
    slow, fast = heading(on, -5_000.0, speed=50.0), heading(on, -5_000.0, speed=90.0)
    assert (fast <= slow).all() and (fast != slow).any()


def test_rule_4_off_blocks_no_heading_word_and_leaves_the_other_columns_as_they_are(words):
    """With the rule off every heading word is permitted everywhere; the altitude and angle columns are the same with
    the rule on and off (rule 4 rules the heading column alone): random rows inside, outside and at the edge of the
    region, under G and not, both runways."""
    rng = np.random.default_rng(4)
    count = 300
    on, off = ProcedureMasks([finals()] * count, words, LATERAL), ProcedureMasks([finals()] * count, words)
    for _ in range(4):
        e, n = rng.uniform(-FAF_M - 1_000.0, 500.0, count), rng.uniform(-600.0, PARALLEL_SPACING_M + 600.0, count)
        h, v = rng.uniform(100.0, 1_200.0, count), rng.uniform(50.0, 90.0, count)
        go_around = rng.random(count) < 0.2
        runway = rng.integers(2, size=count)
        for m in (on, off):
            m.track(e, n, h, go_around)
        assert off.permitted(HEADING, runway, go_around, e, n, h, v, *no_words(count)).all()
        assert not on.permitted(HEADING, runway, go_around, e, n, h, v, *no_words(count)).all()
        for column in (ALTITUDE, ANGLE):
            assert np.array_equal(on.permitted(column, runway, go_around, e, n, h, v, *no_words(count)),
                                  off.permitted(column, runway, go_around, e, n, h, v, *no_words(count))), column
        for m in (on, off):
            m.after_row(e, n, h, go_around)


def test_rule_4_turns_with_the_course(words):
    """Rule 4 depends only on the position relative to the runway: on finals of courses 033° and 271.4°
    (`_turned_finals`), a point at the same distance before the threshold and the same distance right of the
    centreline as on 090°'s permits the same heading words, for points inside each final's region and about its edge,
    ground speeds of 40 to 95 m/s, T for Δ 2, 4 and 8 s, both runways; outside the region every word is permitted."""
    lead = words.spec.heading_lead_s
    rng = np.random.default_rng(33)
    count = 120
    blocked = kept = 0
    for horizon in (2.0 + lead, 4.0 + lead, 8.0 + lead):
        runway = rng.integers(2, size=count)
        d = rng.uniform(-200.0, FAF_M + 200.0, count)
        right = course_halfwidth_m(np.maximum(d, 0.0), finals()[0].cone) * rng.uniform(-1.05, 1.05, count)
        v = rng.uniform(40.0, 95.0, count)
        answers = []
        for course in (90.0, 33.0, 271.4):
            two = _turned_finals(course)
            c = np.radians(course)
            threshold = np.array([[two[k].geometry.candidates[k].threshold_e_m,
                                   two[k].geometry.candidates[k].threshold_n_m] for k in runway])
            e = threshold[:, 0] - d * np.sin(c) + right * np.cos(c)
            n = threshold[:, 1] - d * np.cos(c) - right * np.sin(c)
            m = ProcedureMasks([two] * count, words, ProcedureRules(horizon))
            answers.append(m.permitted(HEADING, runway, np.zeros(count, bool), e, n, np.full(count, 500.0), v,
                                       *no_words(count)))
            outside = ~np.array([bool(two[k].inside(np.array(e[b]), np.array(n[b]))) for b, k in enumerate(runway)])
            assert answers[-1][outside].all()
        assert np.array_equal(answers[0], answers[1]) and np.array_equal(answers[0], answers[2]), horizon
        blocked, kept = blocked + int((~answers[0]).sum()), kept + int(answers[0][:, 1:].sum())
    assert blocked > 1000 and kept > 1000


# ---- rules 7 and 8, the go-around (`vocabulary.masks.procedure`: `ProcedureRules.go_around`; the texts in `procedure.cpp`)

#: Rules 7 and 8 on at Δ 4 s (T = 8 s), rules 4–6 off.
GO_AROUND = ProcedureRules(None, False, GoAroundRules(8.0))
#: Rules 7–9 on at Δ 4 s.
INTERCEPT = ProcedureRules(None, False, GoAroundRules(8.0), InterceptRules(8.0))


def _heading_words(m, words, *, e, n=0.0, go_around=False, speed=70.0):
    """The heading words the masks ``m`` permit one aircraft at ``(e, n)`` under "09" and G ``go_around``, by relative
    heading (deg → permitted); "unchanged" under the key None."""
    row = permitted(m, words, HEADING, e=e, n=n, height=500.0, go_around=go_around, speed=speed)
    return {None: bool(row[0]), **{words.heading_relative_deg(k): bool(row[1 + k]) for k in range(words.n_heading)}}


def _row(m, *, e, n=0.0, before=False, after=False, height=500.0):
    """One row of one aircraft taken on as a speaking loop takes it: G ``before`` the row, ``after`` its runway word."""
    args = (np.array([e]), np.array([n]), np.array([height]))
    m.track(*args, np.array([before]))
    m.after_row(*args, np.array([after]))


def test_the_go_around_rules_are_built_by_their_name(words):
    """``final-go-around`` builds rules 1–3 and 7–8 with T = Δ + the heading lead, and no rule 4–6; the numbers the C++
    reads are the regulations' (`traffic_scene.final`)."""
    lead, level_off = words.spec.heading_lead_s, 4.0 + words.spec.angle_lead_s
    rules = ProcedureRules.of("final-go-around", 4.0, words.spec)
    assert rules == ProcedureRules(None, False, GoAroundRules(4.0 + lead), level_off_horizon_s=level_off)
    assert rules.go_around_values() == {"horizon_s": 8.0, "gate_beyond_faf_m": 1852.0, "gate_min_m": 5 * 1852.0,
                                        "outside_gate_m": 2 * 1852.0, "max_intercept_deg": 30.0,
                                        "straight_to_map": True, "before_da": False, "entry_floor": False,
                                        "missed_altitude": False, "straight_climb": False}
    assert ProcedureRules.of("final", 4.0, words.spec).go_around_values() is None
    assert ProcedureRules.of("final-go-around", 4.0, words.spec).intercept_values() is None
    both = ProcedureRules.of("final-intercept-go-around", 4.0, words.spec)
    assert both == dataclasses.replace(INTERCEPT, level_off_horizon_s=level_off)
    assert both.intercept_values() == {"horizon_s": 8.0, "max_intercept_deg": 30.0}
    assert ProcedureRules.of("final-intercept-da", 4.0, words.spec) == ProcedureRules(
        None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True, entry_floor=True, missed_altitude=True),
        InterceptRules(8.0), level_off)
    assert ProcedureRules.of("final-intercept-missed", 4.0, words.spec) == ProcedureRules(
        None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True, entry_floor=True, missed_altitude=True,
                                   straight_climb=True), InterceptRules(8.0), level_off)


#: D317: rules 8–10 on at Δ 4 s, no rule 7.
DA = ProcedureRules(None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True), InterceptRules(8.0))


def test_the_da_point_is_where_the_glidepath_reaches_the_da(words):
    """`Final.da_point_m`: the published glidepath there is at the DA (to the millimetre), a few hundred metres out."""
    final = finals()[0]
    assert 100.0 < final.da_point_m < 2_000.0
    assert abs(float(final.glidepath_m(np.array(final.da_point_m))) - final.decision_m) < 1e-3


def test_without_rule_7_the_go_around_row_turns_under_rule_8(words):
    """The rule (``final-intercept-da``): the row that says "go-around" 3 km before "09"'s threshold, 50 m right of the
    centreline, is not held to the course — rule 8 rules it from that row: a turn away from the course (+90°, +45°) is
    permitted, one back across it inside the gate (-90°) is not. Under rule 7 only the course is."""
    for rules in (DA, INTERCEPT):
        m = ProcedureMasks([finals()], words, rules)
        _row(m, e=-4_000.0)                                             # joined, no go-around
        m.track(np.array([-3_000.0]), np.array([-50.0]), np.array([400.0]), np.array([False]))
        at = _heading_words(m, words, e=-3_000.0, n=-50.0, go_around=True)
        assert at[None] and at[0.0]
        if rules is DA:
            assert at[90.0] and at[45.0] and not at[-90.0]
        else:
            assert not (at[90.0] or at[45.0] or at[-90.0])


def test_rule_10_permits_the_go_around_only_before_the_da_point(words):
    """Rule 10: on "09"'s final, inside its region, "go-around" is permitted 100 m before the DA point and not
    100 m past it; past it but outside the region (2 km beside the centreline) it is; under the rules before D317
    (``final-intercept-go-around``) it is everywhere."""
    model, rows = setup(words, count=1)
    final = finals()[0]
    runway_words = list(column_words(RUNWAY, words, 2))
    go_around = runway_words.index(RUNWAY_GO_AROUND)

    def sayable(rules, before_m, n=0.0):
        speaker = Speaker(model, words, [finals()], capacity=rows.present.shape[1], rules=rules)
        at = Position(np.array([-before_m]), np.array([n]), np.array([final.decision_m + 10.0]), np.array([70.0]))
        speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
        speaker._heard[0].state = InForce(runway=0, go_around=False, heading=0, altitude=words.altitude_no_level_off,
                                         angle=words.angle_index(3.0), speed=words.speed_index(70.0))
        speaker._hold(speaker._heard)
        return bool(speaker._runway_allowed(at, {}, speaker.procedure)[0, go_around])

    da = final.da_point_m
    assert sayable(DA, da + 100.0) and not sayable(DA, da - 100.0)
    assert sayable(DA, da - 100.0, n=2_000.0)
    assert sayable(INTERCEPT, da - 100.0)


#: Rule 12 at Δ 4 s, every optional rule but it off.
LEVEL_OFF_RULES = 4.0 + 4.0


def _level_off_edge(words, final, floor_m, speed_mps=70.0, angle_deg=3.0):
    """The height under which an aircraft outside the region, "no level-off" in force down the class of
    ``angle_deg``, has its level-off due (rule 12): the floor + the band of "no level-off" + its drop in T."""
    angle = words.angle_index(angle_deg)
    drop = speed_mps * math.tan(math.radians(words.angle_deg(angle))) * LEVEL_OFF_RULES
    return floor_m + words.altitude_tolerance_m(words.altitude_no_level_off) + drop


def test_rule_12_levels_off_a_descent_at_the_floor_outside_the_region(words):
    """Rule 12 (the user, 2026-11-17: "到下限强制改平"): 15 km before "09"'s threshold, outside the region, "no
    level-off" in force down 3°: 1 m under the edge (`_level_off_edge`, the DA as the floor) the altitude column
    permits only the levels at or above the DA within their band — not "unchanged", not "no level-off"; 1 m above
    it, both. With a level in force, or the rule off, "unchanged" stays. Elsewhere outside the region "no level-off"
    is not said more than its band below the floor. Where rule 3 bars the climb (dipped under the entry height before
    the join), a due level-off may climb: the levels above the aircraft and the climb class are permitted."""
    final = finals()[0]
    nlo, angle = words.altitude_no_level_off, words.angle_index(3.0)
    levels = [words.altitude_level_m(k) for k in range(nlo)]
    lawful = [level >= final.decision_m - words.altitude_tolerance_m(k) for k, level in enumerate(levels)]
    edge = _level_off_edge(words, final, final.decision_m)
    on, off = ProcedureRules(level_off_horizon_s=LEVEL_OFF_RULES), ProcedureRules()
    assert not final.inside(np.array(-15_000.0), np.array(0.0))

    def altitude(rules, height, in_force=nlo, column=ALTITUDE):
        return permitted(ProcedureMasks([finals()], words, rules), words, column, e=-15_000.0, height=height,
                         altitude=in_force, angle=angle)

    due = altitude(on, edge - 1.0)
    assert not due[0] and not due[1 + nlo] and due[1:1 + nlo].tolist() == lawful
    assert altitude(on, edge + 1.0)[[0, 1 + nlo]].all()
    assert altitude(off, edge - 1.0)[[0, 1 + nlo]].all()
    assert altitude(on, edge - 1.0, in_force=words.altitude_index(300.0))[0]
    below = final.decision_m - words.altitude_tolerance_m(nlo) - 1.0
    assert not altitude(on, below, in_force=words.altitude_index(60.0))[1 + nlo]
    assert altitude(off, below, in_force=words.altitude_index(60.0))[1 + nlo]
    # rule 3 bars the climb after a dip under the entry height; a due level-off lifts the bar
    dipped = ProcedureMasks([finals()], words, on)
    _row(dipped, e=-15_000.0, height=final.decision_m + 40.0)
    assert dipped.dipped[0, 0] and not dipped.joined[0, 0]
    climb = 1 + words.angle_climb
    a = dict(e=-15_000.0, height=edge - 1.0, angle=angle)
    assert permitted(dipped, words, ANGLE, **a, altitude=nlo)[climb]
    assert not permitted(dipped, words, ANGLE, **a, altitude=words.altitude_index(300.0))[climb]
    assert permitted(dipped, words, ALTITUDE, **a, altitude=nlo)[1:1 + nlo].tolist() == lawful


def test_rule_12_does_not_rule_inside_the_region_nor_a_silent_row(words):
    """Inside the region (2 km before "09"'s threshold, on the centreline) the OCS floor rules (rule 1) and no level-off
    is due; where the masks meet (`Speaker._later_masks`), a due row's altitude column holds no "unchanged" and some
    level — but a silent row (the caller's: only "unchanged") keeps its "unchanged"; the row's runway column still
    permits "unchanged" (a level completes it)."""
    final = finals()[0]
    nlo, angle = words.altitude_no_level_off, words.angle_index(3.0)
    rules = ProcedureRules(level_off_horizon_s=LEVEL_OFF_RULES)
    inside = permitted(ProcedureMasks([finals()], words, rules), words, ALTITUDE, e=-2_000.0,
                       height=float(final.ocs_m(np.array(2_000.0))) + 5.0, altitude=nlo, angle=angle)
    assert inside[0]
    model, rows = setup(words, count=1)
    speaker = Speaker(model, words, [finals()], capacity=rows.present.shape[1], rules=rules)
    edge = _level_off_edge(words, final, final.decision_m)
    at = Position(np.array([-15_000.0]), np.array([0.0]), np.array([edge - 1.0]), np.array([70.0]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
    speaker._heard[0].state = InForce(runway=0, go_around=False, heading=0, altitude=nlo, angle=angle,
                                     speed=words.speed_index(70.0))
    speaker._hold(speaker._heard)
    unchanged = np.array([UNCHANGED])
    together = speaker._later_masks(unchanged, at, speaker.procedure, {})[1][ALTITUDE][0]
    assert not together[0] and together[1:1 + nlo].any()
    silent = cpp.caller_masks(vocabulary(words), np.ones((1, len(column_words(SPEED, words, 2))), bool),
                              np.array([True]), np.array([-1]), 2)
    kept = speaker._later_masks(unchanged, at, speaker.procedure, silent)[1][ALTITUDE][0]
    assert kept[0] and not kept[1:].any()
    assert speaker._runway_allowed(at, {}, speaker.procedure)[0, 0]


def test_rule_11_floors_the_approach_after_a_go_around_at_the_entry_height(words):
    """Rule 11 (the user, 2026-11-17): an aircraft that went around on "09"'s final and ended its go-around 15 km out,
    outside the region, may say no level more than its band under the entry height (the glidepath at the FAF); under
    D317's rules without rule 11, and for an aircraft that never went around, the DA is the floor. One that ends its
    go-around under the entry height (dipped: rule 3 bars the climb) may climb back to it: the levels from the entry
    height up to it and the climb class. Inside the region, after the join, the OCS floor rules again."""
    final = finals()[0]
    nlo = words.altitude_no_level_off
    floors, rules = {}, {}
    for entry_floor in (True, False):
        rules[entry_floor] = ProcedureRules(None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True,
                                                                       entry_floor=entry_floor), InterceptRules(8.0))
        m = ProcedureMasks([finals()], words, rules[entry_floor])
        _row(m, e=-4_000.0, height=300.0)                                   # joined
        _row(m, e=-3_000.0, height=300.0, after=True)                       # "go-around"
        _row(m, e=-15_000.0, height=900.0, before=True)                     # its runway word ends G, outside
        assert m.reapproach[0] and not m.joined[0, 0]
        out = permitted(m, words, ALTITUDE, e=-15_000.0, height=900.0, altitude=words.altitude_index(900.0),
                        angle=words.angle_index(3.0))
        floors[entry_floor] = min(words.altitude_level_m(k) for k in range(nlo) if out[1 + k])
    band = words.altitude_tolerance_m(0)
    assert final.entry_m - band <= floors[True] < final.entry_m - band + 60.0
    assert final.decision_m - band <= floors[False] < final.decision_m - band + 60.0
    fresh = permitted(ProcedureMasks([finals()], words, rules[True]), words, ALTITUDE, e=-15_000.0, height=900.0,
                      altitude=words.altitude_index(900.0), angle=words.angle_index(3.0))
    assert min(words.altitude_level_m(k) for k in range(nlo) if fresh[1 + k]) == floors[False]
    low = ProcedureMasks([finals()], words, rules[True])
    _row(low, e=-4_000.0, height=300.0)
    _row(low, e=-3_000.0, height=250.0, after=True)
    _row(low, e=-15_000.0, height=250.0, before=True)                       # ends G 250 m up, under the entry height
    assert low.dipped[0, 0] and low.reapproach[0]
    a = dict(e=-15_000.0, height=250.0, altitude=words.altitude_index(250.0), angle=words.angle_index(3.0))
    out = permitted(low, words, ALTITUDE, **a)
    said = [words.altitude_level_m(k) for k in range(nlo) if out[1 + k]]
    assert said and min(said) == floors[True] and max(said) < final.entry_m + band + 1.0
    assert permitted(low, words, ANGLE, **a)[1 + words.angle_climb]
    _row(low, e=-6_000.0, height=500.0)                                     # joins the final
    inside = permitted(low, words, ALTITUDE, e=-6_000.0, height=500.0, altitude=words.altitude_index(500.0),
                       angle=words.angle_index(3.0))
    ocs = float(final.ocs_m(np.array(6_000.0)))
    assert min(words.altitude_level_m(k) for k in range(nlo) if inside[1 + k]) < final.entry_m - band
    assert all(words.altitude_level_m(k) >= ocs - words.altitude_tolerance_m(k) for k in range(nlo) if inside[1 + k])


def test_rule_13_holds_a_go_around_at_or_above_the_missed_approach_altitude(words):
    """Rule 13 (the user, 2026-11-17): the row that says "go-around" 3 km before "09"'s threshold, 200 m up, with a
    level under the missed approach altitude M in force, may say only the levels at or above M (within their band), not
    "unchanged"; once a level at M is in force, "unchanged" is sayable again. Out of G, and with rule 13 off, the levels
    under M stay and "unchanged" too."""
    final = finals()[0]
    nlo, low_level = words.altitude_no_level_off, words.altitude_index(200.0)
    at_or_above = [words.altitude_level_m(k) >= final.missed_m - words.altitude_tolerance_m(k) for k in range(nlo)]
    on = ProcedureRules(None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True, missed_altitude=True))
    off = ProcedureRules(None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True))

    def altitude(rules, go_around, in_force):
        m = ProcedureMasks([finals()], words, rules)
        _row(m, e=-4_000.0, height=250.0)                                   # joined
        return permitted(m, words, ALTITUDE, e=-3_000.0, height=200.0, go_around=go_around, altitude=in_force,
                         angle=words.angle_index(3.0))

    said = altitude(on, True, low_level)
    assert not said[0] and said[1:1 + nlo].tolist() == at_or_above and any(at_or_above) and not all(at_or_above)
    assert altitude(on, True, words.altitude_index(final.missed_m))[0]
    for out in (altitude(on, False, low_level), altitude(off, True, low_level)):
        assert out[0] and out[1 + low_level]


def test_rule_14_holds_the_heading_of_a_go_around_under_the_missed_approach_altitude(words):
    """Rule 14: in G, under the missed approach altitude M by more than the band of the level
    nearest M, the only heading word is "unchanged"; at M (within that band) and above it, the headings rule 8 permits;
    out of G, or with rule 14 off, the heading is not held."""
    final = finals()[0]
    band = words.altitude_tolerance_m(words.altitude_index(final.missed_m))
    on = ProcedureRules(None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True, missed_altitude=True,
                                                   straight_climb=True))
    off = ProcedureRules(None, False, GoAroundRules(8.0, straight_to_map=False, before_da=True, missed_altitude=True))

    def headings(rules, go_around, height):
        m = ProcedureMasks([finals()], words, rules)
        _row(m, e=-4_000.0, height=250.0)                                   # joined
        return permitted(m, words, HEADING, e=-3_000.0, height=height, go_around=go_around)

    under = headings(on, True, final.missed_m - band - 1.0)
    assert under[0] and not under[1:].any()
    for out in (headings(on, True, final.missed_m - band + 1.0), headings(on, True, final.missed_m + 300.0),
                headings(on, False, final.missed_m - band - 1.0), headings(off, True, final.missed_m - band - 1.0)):
        assert out[0] and out[1:].any()


def test_rule_7_keeps_a_go_around_on_the_course_until_the_threshold(words):
    """Rule 7 (P/CG MISSED APPROACH a): an aircraft established 3 km before "09"'s threshold says "go-around"; in that
    row and the rows after it, on the final before the threshold, the course (relative 0°) is its only heading word,
    and "unchanged" stays sayable. Past the threshold, and back before it after passing it (turned downwind), rule 7 no
    longer rules (rule 8 does). Off the final but never past the threshold, it still rules. With the rules off nothing
    is blocked."""
    on, off = ProcedureMasks([finals()], words, GO_AROUND), ProcedureMasks([finals()], words)
    for m in (on, off):
        _row(m, e=-4_000.0)                                             # joined, no go-around
        m.track(np.array([-3_000.0]), np.array([0.0]), np.array([400.0]), np.array([False]))
    at = _heading_words(on, words, e=-3_000.0, go_around=True)          # the row that says "go-around"
    assert at[None] and at[0.0] and not any(v for k, v in at.items() if k not in (None, 0.0))
    assert all(_heading_words(off, words, e=-3_000.0, go_around=True).values())
    for m in (on, off):
        m.after_row(np.array([-3_000.0]), np.array([0.0]), np.array([400.0]), np.array([True]))
        _row(m, e=-1_000.0, before=True, after=True)
    later = _heading_words(on, words, e=-1_000.0, go_around=True)
    assert later[0.0] and not later[90.0] and not later[-90.0] and not later[180.0]
    off_final = _heading_words(on, words, e=-1_000.0, n=2_000.0, go_around=True)    # never past it: rule 7
    assert off_final[0.0] and not off_final[180.0] and not off_final[-90.0]
    on.track(np.array([1_000.0]), np.array([0.0]), np.array([600.0]), np.array([True]))  # a row past the threshold
    past = _heading_words(on, words, e=1_000.0, go_around=True)
    assert past[90.0] and past[-90.0] and past[180.0] and past[0.0]
    on.after_row(np.array([1_000.0]), np.array([0.0]), np.array([600.0]), np.array([True]))
    # still in G, turned downwind 3 km north of the centreline, abeam the approach (before the threshold again): rule 7
    # does not rule (rule 8 does: a word towards the course inside the gate is blocked, away from it permitted)
    _row(on, e=-3_000.0, n=3_000.0, before=True, after=True)
    downwind = _heading_words(on, words, e=-3_000.0, n=3_000.0, go_around=True)
    assert downwind[180.0] and downwind[-90.0] and not downwind[90.0]


def test_rule_8_keeps_the_interception_outside_the_approach_gate(words):
    """Rule 8 (7110.65BB 5-9-1 a, 5-9-2 a): after a go-around, before the aircraft joins a final again. "09"'s FAF is
    9 km out: the gate is max(9 km + 1 NM, 5 NM) = 10,852 m, an interception at least 2 NM outside it, 14,556 m. 3 km
    left of the centreline (north): 6 km out a word towards the course (+45°, +90°) meets it inside — blocked; along it
    (0°) or away from it (-90°) meets nothing — permitted. 20 km out +90° and +45° meet it beyond 14,556 m and far
    from the aircraft — permitted. 300 m from the centreline at 20 km, +45° reaches the course within T (560 m at 70
    m/s) at more than 30° — blocked; +30° is permitted. Once the aircraft joins a final the rule ends; with the rules off
    nothing is blocked."""
    on, off = ProcedureMasks([finals()], words, GO_AROUND), ProcedureMasks([finals()], words)
    for m in (on, off):
        _row(m, e=-3_000.0)                                             # joined
        _row(m, e=-2_000.0, after=True)                                 # "go-around"
        _row(m, e=2_000.0, before=True)                                 # past the threshold: a runway word ends G
    near = _heading_words(on, words, e=-6_000.0, n=3_000.0)
    assert near[None] and near[0.0] and near[-90.0] and not near[45.0] and not near[90.0]
    assert all(_heading_words(off, words, e=-6_000.0, n=3_000.0).values())
    far = _heading_words(on, words, e=-20_000.0, n=3_000.0)
    assert far[90.0] and far[45.0] and far[0.0]
    close = _heading_words(on, words, e=-20_000.0, n=300.0)
    assert not close[45.0] and not close[90.0] and close[30.0] and close[0.0]
    closer = _heading_words(on, words, e=-20_000.0, n=200.0)      # +30° reaches it within T (400 m): at 30°, permitted
    assert closer[30.0] and not closer[35.0] and not closer[45.0]
    for m in (on, off):
        _row(m, e=-20_000.0, n=300.0)
        _row(m, e=-8_000.0)                                             # inside the region: joined again
    assert all(_heading_words(on, words, e=-6_000.0, n=3_000.0).values())


def test_rule_9_limits_the_interception_angle_before_the_join(words):
    """Rule 9 (7110.65BB 5-9-2 a, TBL 5-9-1), out of G, before the join: 200 m north of "09"'s centreline 20 km out
    at 70 m/s (T's run 560 m), +30° reaches the course after 400 m — permitted; +35°, +45° and +90° within T and
    steeper — blocked. 3 km north, every word reaches it beyond T — permitted. Unlike rule 8 it does not read where the
    course is met: 10 km out (beyond the FAF, inside the gate), 200 m north, +30° is permitted. Under G rule 7 rules;
    inside the region after the join, and with the rule off (``final-go-around``), it blocks nothing."""
    on, off = ProcedureMasks([finals()], words, INTERCEPT), ProcedureMasks([finals()], words, GO_AROUND)
    for m in (on, off):
        m.track(np.array([-20_000.0]), np.array([200.0]), np.array([800.0]), np.array([False]))
    close = _heading_words(on, words, e=-20_000.0, n=200.0)
    assert close[None] and close[0.0] and close[30.0] and not close[35.0] and not close[45.0] and not close[90.0]
    assert close[-90.0] and close[180.0]                                  # away from the course: meets nothing
    assert all(_heading_words(off, words, e=-20_000.0, n=200.0).values())
    assert all(_heading_words(on, words, e=-20_000.0, n=3_000.0).values())
    inside_gate = _heading_words(on, words, e=-10_000.0, n=200.0)         # beyond the FAF, inside the gate
    assert inside_gate[30.0] and not inside_gate[45.0]
    in_g = _heading_words(on, words, e=-20_000.0, n=200.0, go_around=True)   # under G rule 7 rules, not rule 9
    assert in_g[0.0] and not in_g[30.0] and not in_g[-90.0]
    _row(on, e=-5_000.0)                                                   # joined
    assert all(_heading_words(on, words, e=-5_000.0, n=20.0).values())


def test_the_go_around_state_travels_with_its_aircraft(words):
    """`reapproach` and `passed` are state like the join: a copy of some aircraft (`select`), copies together (`together`) and a
    state set back (`keep`) carry it with each aircraft."""
    m = ProcedureMasks([finals()] * 2, words, GO_AROUND)
    m.track(np.array([-3_000.0, -3_000.0]), np.zeros(2), np.full(2, 400.0), np.array([True, False]))
    assert m.reapproach.tolist() == [True, False]
    assert m.select([1, 0]).reapproach.tolist() == [False, True]
    assert ProcedureMasks.together([(m, [1]), (m, [0, 0])]).reapproach.tolist() == [False, True, True]
    earlier = m.select([0, 1])
    m.track(np.array([-3_000.0, -3_000.0]), np.zeros(2), np.full(2, 400.0), np.array([True, True]))
    m.keep(earlier, np.array([False, True]))
    assert m.reapproach.tolist() == [True, False]
    m.track(np.array([1_000.0, -3_000.0]), np.zeros(2), np.full(2, 400.0), np.array([True, True]))
    assert m.passed[:, 0].tolist() == [True, False]
    assert m.select([1, 0]).passed[:, 0].tolist() == [False, True]
    assert ProcedureMasks.together([(m, [0])]).passed[:, 0].tolist() == [True]


def test_the_runway_column_reads_rule_4_and_unchanged_stays_sayable(words):
    """The runway mask with rule 4 (`speaker.hpp`: the heading column's procedure mask under each runway word): 300 m
    before "09"'s threshold, "09" in force, rule 4 blocks the course and keeps the reverse under "09"; outside "09L"'s
    region it blocks nothing under "09L". A caller that permits only the heading words rule 4 blocks under "09" leaves
    no heading word under "09" — the runway "unchanged" is not sayable — and every one under "09L", which is. With no
    caller, "unchanged" is sayable (the heading's "unchanged" is never blocked). The mask equals the brute force: every
    completion of the row through `apply`, each word among its masks under the runway word asked."""
    from itertools import product

    model, rows = setup(words, count=1)
    speaker = Speaker(model, words, [finals()], capacity=rows.present.shape[1], rules=LATERAL)
    final = finals()[0]
    at = Position(np.array([-300.0]), np.array([0.0]), np.array([final.decision_m + 40.0]), np.array([70.0]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
    speaker._heard[0].state = InForce(runway=0, go_around=False, heading=0, altitude=words.altitude_no_level_off,
                                     angle=words.angle_index(3.0), speed=words.speed_index(70.0))
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    runway_words = column_words(RUNWAY, words, 2)
    held = speaker._later_masks(np.array([UNCHANGED]), at, speaker.procedure, {})[0][HEADING]
    assert held[0, 0] and held[0, 1:].any() and not held[0, 1:].all()
    under_l = speaker._later_masks(np.array([1]), at, speaker.procedure, {})[0][HEADING]
    assert under_l.all()
    assert speaker._runway_allowed(at, {}, speaker.procedure)[0, list(runway_words).index(UNCHANGED)]
    caller = {HEADING: ~held}                                 # the said words rule 4 blocks under "09", no "unchanged"
    mask = speaker._runway_allowed(at, caller, speaker.procedure)[0]
    assert not mask[list(runway_words).index(UNCHANGED)] and mask[list(runway_words).index(1)]
    for w, word in enumerate(runway_words):
        others = {c: m[0] for c, m in speaker._later_masks(np.array([word]), at, speaker.procedure, caller)[1].items()}
        options = [column_words(c, words, 2)[others[c]] for c in range(1, len(COLUMNS))]
        found = False
        for rest in product(*options):
            try:
                apply(speaker.in_force[0], [word, *rest], float(at.height_m[0]), words, 2)
            except Ungrammatical:
                continue
            found = True
            break
        assert mask[w] == found, (word, mask[w], found)


def test_speakers_of_other_rules_are_not_one(words):
    """`ProcedureMasks.together` refuses masks of other rule sets by name; a copy keeps its rules."""
    on, off = ProcedureMasks([finals()], words, LATERAL), ProcedureMasks([finals()], words)
    assert on.select([0, 0]).rules == LATERAL
    assert ProcedureMasks.together([(on, [0]), (on, [0])]).rules == LATERAL
    with pytest.raises(ValueError, match="several rules"):
        ProcedureMasks.together([(on, [0]), (off, [0])])


def test_a_speaker_under_rule_4_never_says_a_blocked_heading_word(words):
    """Rule 4 while speaking: four aircraft flown along "09"'s final from 8 km out (on and beside the centreline) say 20
    rows under it; the rows record blocked heading words (`Speaker.procedure_blocked`), never "unchanged", and no
    aircraft says a word blocked at its row."""
    model, rows = setup(words, seed=5, count=4)
    speaker = Speaker(model, words, [finals()] * 4, capacity=rows.present.shape[1], rules=LATERAL)
    first = int(rows.first[0].nonzero()[0, 0])

    def at(r):
        return Position(np.full(4, -8_000.0 + 140.0 * r), np.array([0.0, 50.0, -80.0, 0.0]), np.full(4, 600.0 - 4.0 * r),
                        np.full(4, 70.0))

    speaker.observe(rows.between(0, first), [at(r) for r in range(first)])
    draws = numbers(5, 4, 20)
    said = [speaker.speak(rows.between(r, r + 1), at(r), draws[r - first]) for r in range(first, first + 20)]
    blocked = np.stack([row[HEADING] for row in speaker.procedure_blocked])          # [rows, aircraft, words]
    classes = list(column_words(HEADING, words, 2))
    assert blocked.any() and not blocked[..., 0].any()
    assert sum(int(row[b, HEADING]) != UNCHANGED for row in said for b in range(4)) > 0
    for r, row in enumerate(said):
        for b in range(4):
            assert not blocked[r, b, classes.index(int(row[b, HEADING]))], (r, b)


# ---- rules 5 and 6, the legs before the FAF (`vocabulary.masks.procedure`: `Leg`, `build_legs`, `ProcedureRules.branches`)

#: A procedure for "09" (FAF 9 km west of its threshold, course 090°): the final branch IF → FAF, and three
#: transitions — WEST → NORTH → IF and NORTH → IF (sharing the leg NORTH → IF) and SOUTH → IF; 90° turns at NORTH and at the IF.
#: Floors above E: 600 m to the FAF, 900 m to the IF, 1500 m to NORTH.
IF_ = ProcedurePoint("IF", -20_000.0, 0.0, 900.0)
FAF_POINT = ProcedurePoint("FAF", -FAF_M, 0.0, 600.0)
NORTH = ProcedurePoint("NORTH", -20_000.0, 12_000.0, 1_500.0)
WEST = ProcedurePoint("WEST", -35_000.0, 12_000.0, None)
SOUTH = ProcedurePoint("SOUTH", -20_000.0, -12_000.0, None)
TO_FAF, WEST_LEG, NORTH_LEG, SOUTH_LEG = range(4)


def procedure_legs():
    return build_legs([IF_, FAF_POINT], [[WEST, NORTH, IF_], [NORTH, IF_], [SOUTH, IF_]], FAF_M)


def branch_finals(legs=None):
    """`finals()` with the procedure's legs on "09" ("09L" has none)."""
    geometry = parallel_airport()
    return (Final(geometry, 0, FAF_M, fas_course_geometry(3000.0), procedure_legs() if legs is None else legs, MISSED_M),
            Final(geometry, 1, FAF_M, fas_course_geometry(3000.0), (), MISSED_M))


def as_set(bits):
    return frozenset(i for i in range(64) if int(bits) >> i & 1)


def at_row(m, e, n, height=1_500.0, go_around=False):
    """One aircraft's row taken on (`track`; G the same after the row)."""
    m.track(np.array([e]), np.array([n]), np.array([height]), np.array([go_around]))


def test_the_legs_are_built_from_the_branches():
    """`build_legs`: the shared leg once; each leg's floor its last fix's, the legs following it, the FAF leg into the
    final; a turn disk at a fix a turn follows, radius the half width there; the primary area 2 NM wide, narrowing from
    2 NM before the PFAF to the X OCS's boundary there."""
    legs = procedure_legs()
    assert len(legs) == 4
    assert [leg.floor_m for leg in legs] == [600.0, 1_500.0, 900.0, 900.0]
    assert [leg.following for leg in legs] == [(), (NORTH_LEG,), (TO_FAF,), (TO_FAF,)]
    assert [leg.into_final for leg in legs] == [True, False, False, False]
    assert np.isnan(legs[TO_FAF].turn_radius_m)
    assert all(legs[i].turn_radius_m == pytest.approx(PRIMARY_HALF_WIDTH_M) for i in (WEST_LEG, NORTH_LEG, SOUTH_LEG))
    to_faf = legs[TO_FAF]
    assert float(to_faf.half_width_at(np.array(to_faf.length_m - PFAF_TAPER_M - 1.0))) == PRIMARY_HALF_WIDTH_M
    assert float(to_faf.half_width_at(np.array(to_faf.length_m))) == pytest.approx(x_ocs_half_width_m(FAF_M))
    on_leg = cpp.legs_region(np.repeat(to_faf.values()[None], 3, axis=0), np.array([-FAF_M - 1.0] * 2 + [-FAF_M + 1.0]),
                             np.array([x_ocs_half_width_m(FAF_M) - 5.0, x_ocs_half_width_m(FAF_M) + 5.0, 0.0]))
    assert on_leg.tolist() == [True, False, False]                       # cut at the FAF: the final's region


def test_a_leg_from_beyond_30_nm_of_the_arp_is_wide_until_its_narrowing_ends():
    """8260.58D Table 1-2-1 note 2: 4 NM each side beyond 30 NM of the ARP (the frame's origin), narrowing at 30° to
    2 NM after it."""
    start = ProcedurePoint("FAR", -70_000.0, 0.0, None)
    legs = build_legs([start, ProcedurePoint("FAF", -FAF_M, 0.0, 600.0)], [], FAF_M)
    leg = legs[0]
    crossing = 70_000.0 - 30 * 1852.0
    assert leg.wide_until_m == pytest.approx(crossing)
    assert float(leg.half_width_at(np.array(crossing - 1.0))) == WIDE_HALF_WIDTH_M
    assert float(leg.half_width_at(np.array(crossing + WIDE_TAPER_M / 2))) == pytest.approx(
        (WIDE_HALF_WIDTH_M + PRIMARY_HALF_WIDTH_M) / 2)
    assert float(leg.half_width_at(np.array(crossing + WIDE_TAPER_M + 1.0))) == PRIMARY_HALF_WIDTH_M


def test_build_legs_refuses_what_the_masks_cannot_read():
    """Refused by name: a shared leg whose branches code other floors, no leg into the FAF, a fix two legs leave, a leg followed by none, a leg whose last fix codes no
    floor, a turn whose fly-by cut leaves the legs' areas (120°; 90° is built above), more than 64 legs."""
    with pytest.raises(ValueError, match="two branches code other floors"):
        build_legs([IF_, FAF_POINT], [[NORTH, IF_], [NORTH, ProcedurePoint("IF", -20_000.0, 0.0, 950.0)]], FAF_M)
    with pytest.raises(ValueError, match="no leg ends at the FAF"):
        build_legs([FAF_POINT], [[NORTH, IF_]], FAF_M)
    with pytest.raises(ValueError, match="fixes two legs leave"):
        build_legs([IF_, FAF_POINT], [[NORTH, IF_], [NORTH, ProcedurePoint("Y", -25_000.0, 0.0, 900.0)]], FAF_M)
    with pytest.raises(ValueError, match="no leg follows it"):
        build_legs([IF_, FAF_POINT], [[SOUTH, ProcedurePoint("Z", -25_000.0, -3_000.0, 900.0)]], FAF_M)
    with pytest.raises(ValueError, match="codes no lowest altitude"):
        build_legs([IF_, FAF_POINT], [[SOUTH, ProcedurePoint("IF", -20_000.0, 0.0, None)]], FAF_M)
    behind = ProcedurePoint("B", -20_000.0 + 10_000.0 * np.cos(np.radians(60.0)), 10_000.0 * np.sin(np.radians(60.0)),
                            None)
    with pytest.raises(ValueError, match="cuts .* inside the fix"):
        build_legs([IF_, FAF_POINT], [[behind, IF_]], FAF_M)
    chain = [ProcedurePoint(f"P{i}", -55_000.0 + 500.0 * i, 0.0, 900.0) for i in range(66)]
    with pytest.raises(ValueError, match="at most 64"):
        build_legs([*chain, FAF_POINT], [], FAF_M)


def test_a_legs_region_is_its_primary_area_and_its_turn_disk():
    """`cpp.legs_region` (the masks' `on_leg`): along each leg, within its half width there and not beyond it; not
    before its start or past its end, except inside the turn disk about its last fix where a turn follows."""
    for leg in procedure_legs():
        along, across = np.array([leg.along_e, leg.along_n]), np.array([leg.along_n, -leg.along_e])
        start = np.array([leg.start_e_m, leg.start_n_m])
        points, wanted = [], []
        for s in (0.25 * leg.length_m, 0.5 * leg.length_m, 0.75 * leg.length_m):
            w = float(leg.half_width_at(np.array(s)))
            for off, inside in ((0.0, True), (w - 5.0, True), (5.0 - w, True), (w + 5.0, False), (-w - 5.0, False)):
                points.append(start + s * along + off * across)
                wanted.append(inside)
        points.append(start - 50.0 * along)                     # before its start (no turn disk there)
        wanted.append(False)
        past = start + (leg.length_m + 0.5 * PRIMARY_HALF_WIDTH_M) * along
        points.append(past)                                      # past its end: inside the turn disk only
        wanted.append(not np.isnan(leg.turn_radius_m))
        if not np.isnan(leg.turn_radius_m):                      # just outside the turn disk
            points.append(start + (leg.length_m + 1.05 * leg.turn_radius_m) * along)
            wanted.append(False)
        points = np.array(points)
        got = cpp.legs_region(np.repeat(leg.values()[None], len(points), axis=0), points[:, 0], points[:, 1])
        assert got.tolist() == wanted, leg


def _walks(rng, count, rows):
    """``count`` aircraft wandering over the procedure's area for ``rows`` rows, 300–900 m a row."""
    e = np.empty((rows, count))
    n = np.empty((rows, count))
    e[0], n[0] = rng.uniform(-38_000.0, -6_000.0, count), rng.uniform(-15_000.0, 15_000.0, count)
    heading = rng.uniform(0.0, 2 * np.pi, count)
    for r in range(1, rows):
        heading = heading + rng.normal(0.0, 0.6, count)
        step = rng.uniform(300.0, 900.0, count)
        e[r], n[r] = e[r - 1] + step * np.sin(heading), n[r - 1] + step * np.cos(heading)
    return e, n


def test_an_aircraft_on_a_transition_converges_on_its_branch(words):
    """The legs it may be on: on the north transition, only its leg; at the IF, where the south transition's turn disk
    overlaps, the north leg and the leg to the FAF — never the south one, which a fresh aircraft there may be on; off
    every leg it may be on, every leg holding it again; a go-around clears them, and the row whose word ends G reads (and keeps) the legs
    holding it there; joining the final ends them."""
    m = ProcedureMasks([branch_finals()], words, FULL)
    at_row(m, -20_000.0, 6_000.0)
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG}
    at_row(m, -20_000.0, 1_000.0)
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG, TO_FAF}
    fresh = ProcedureMasks([branch_finals()], words, FULL)
    at_row(fresh, -20_000.0, 1_000.0)
    assert as_set(fresh.on_legs[0, 0]) == {NORTH_LEG, TO_FAF, SOUTH_LEG}
    at_row(m, -20_000.0, -5_000.0)                             # off both: on the south leg alone, as a fresh aircraft
    assert as_set(m.on_legs[0, 0]) == {SOUTH_LEG}
    at_row(m, -17_000.0, -4_000.0, go_around=True)
    assert m.on_legs[0, 0] == 0
    # the row whose runway word ends G reads the legs holding it there (rules 5 and 6 act on that row), and keeps them:
    # 3 km east of the south leg (the half width 2 NM), at 95 m/s for T 8 s (760 m) east runs off it, west, north and
    # south stay on it; the floor is the south leg's, 900 m
    own = frozenset({SOUTH_LEG})
    relative = [words.heading_relative_deg(k) for k in range(words.n_heading)]
    heading = permitted(m, words, HEADING, e=-17_000.0, n=-4_000.0, height=1_500.0, speed=95.0)
    assert not heading[1 + relative.index(0.0)]
    assert all(heading[1 + relative.index(r)] for r in (180.0, 90.0, -90.0))
    levels = permitted(m, words, ALTITUDE, e=-17_000.0, n=-4_000.0, height=1_500.0)
    floor = 900.0
    assert levels[1:-1].tolist() == [words.altitude_level_m(v) >= floor - words.altitude_tolerance_m(v)
                                     for v in range(words.n_altitude_levels)]
    m.after_row(np.array([-17_000.0]), np.array([-4_000.0]), np.array([1_500.0]), np.array([False]))
    assert as_set(m.on_legs[0, 0]) == own
    at_row(m, -12_000.0, 0.0)
    assert as_set(m.on_legs[0, 0]) == {TO_FAF}
    at_row(m, -8_000.0, 0.0)                                   # joined
    assert m.on_legs[0, 0] == 0 and m.joined[0, 0]
    at_row(m, -12_000.0, 0.0)                                  # back on the leg after joining: the final rules
    assert m.on_legs[0, 0] == 0


def test_rule_5_blocks_the_heading_words_that_run_off_the_legs(words):
    """On the north transition 3 km east of its line (the half width 2 NM), at 95 m/s for T 8 s (760 m): east runs off
    it, west and south stay on it. The same row under "lpv-cone" or "final", under G, or under "09L" (no legs) blocks
    nothing."""
    relative = [words.heading_relative_deg(k) for k in range(words.n_heading)]
    east, west, south = relative.index(0.0), relative.index(180.0), relative.index(90.0)
    here = dict(e=-17_000.0, n=6_000.0, height=1_500.0, speed=95.0)
    m = ProcedureMasks([branch_finals()], words, FULL)
    at_row(m, here["e"], here["n"])
    ok = permitted(m, words, HEADING, **here)
    assert ok[0] and not ok[1 + east] and ok[1 + west] and ok[1 + south]
    # clockwise from the course: near the south leg's first fix, +90° (south) runs back past its start, -90° along it
    first = ProcedureMasks([branch_finals()], words, FULL)
    at_row(first, -20_000.0, -11_500.0)
    near = permitted(first, words, HEADING, e=-20_000.0, n=-11_500.0, height=1_500.0, speed=95.0)
    assert not near[1 + relative.index(90.0)] and near[1 + relative.index(-90.0)]
    for rules in (LATERAL, ProcedureRules()):
        other = ProcedureMasks([branch_finals()], words, rules)
        at_row(other, here["e"], here["n"])
        assert permitted(other, words, HEADING, **here).all()
    assert permitted(m, words, HEADING, **here, go_around=True).all()
    assert permitted(m, words, HEADING, **here, runway=1).all()


def test_rule_6_takes_the_lowest_floor_of_the_legs_an_aircraft_may_be_on(words):
    """On the legs the levels are at or above the lowest floor of the legs it may be on (each level within its band),
    in place of the DA; "no level-off" not more than its band below it. WEST → NORTH alone: 1500 m; with NORTH → IF
    at the turn: 900 m; NORTH → IF and the leg to the FAF at the IF: 600 m. Off the legs, under G, and under the other
    rules the DA binds."""
    nlo = words.altitude_no_level_off

    def floor_after(points, rules=FULL):
        m = ProcedureMasks([branch_finals()], words, rules)
        for e, n in points:
            at_row(m, e, n)
        return m

    def levels(m, e, n, go_around=False):
        return permitted(m, words, ALTITUDE, e=e, n=n, height=1_500.0, go_around=go_around)

    def expected(floor):
        return [True, *[words.altitude_level_m(v) >= floor - words.altitude_tolerance_m(v)
                        for v in range(words.n_altitude_levels)], True]

    final = branch_finals()[0]
    assert [final.legs[i].floor_m for i in (WEST_LEG, NORTH_LEG, TO_FAF)] == [1_500.0, 900.0, 600.0]
    cases = [([(-27_000.0, 12_000.0)], 1_500.0, {WEST_LEG}),
             ([(-27_000.0, 12_000.0), (-19_800.0, 11_500.0)], 900.0, {WEST_LEG, NORTH_LEG}),
             ([(-20_000.0, 6_000.0), (-20_000.0, 1_000.0)], 600.0, {NORTH_LEG, TO_FAF})]
    for points, floor, on in cases:
        m = floor_after(points)
        assert as_set(m.on_legs[0, 0]) == on
        assert levels(m, *points[-1]).tolist() == expected(floor), floor
        eps = words.altitude_tolerance_m(nlo)
        for height, sayable in ((floor - eps + 1.0, True), (floor - eps - 1.0, False)):
            assert permitted(m, words, ALTITUDE, e=points[-1][0], n=points[-1][1], height=height)[1 + nlo] == sayable
    da = final.decision_m
    off = floor_after([(-30_000.0, -14_000.0)])
    assert off.on_legs[0, 0] == 0 and levels(off, -30_000.0, -14_000.0).tolist() == expected(da)
    m = floor_after([(-20_000.0, 6_000.0)])
    assert levels(m, -20_000.0, 6_000.0, go_around=True).tolist() == expected(da)
    for rules in (LATERAL, ProcedureRules()):
        assert levels(floor_after([(-20_000.0, 6_000.0)], rules), -20_000.0, 6_000.0).tolist() == expected(da)


def test_without_the_legs_rules_the_legs_change_no_word(words):
    """Under "final" and "lpv-cone" a final's legs change no word of any column (random rows, both runways, G and
    not), and their state is still taken on (the same masks for a copy made under either)."""
    rng = np.random.default_rng(53)
    count, rows = 150, 12
    e, n = _walks(rng, count, rows)
    for rules in (ProcedureRules(), LATERAL):
        with_legs = ProcedureMasks([branch_finals()] * count, words, rules)
        without = ProcedureMasks([finals()] * count, words, rules)
        for r in range(rows):
            h, v = rng.uniform(100.0, 1_800.0, count), rng.uniform(40.0, 95.0, count)
            go_around, runway = rng.random(count) < 0.1, rng.integers(2, size=count)
            for m in (with_legs, without):
                m.track(e[r], n[r], h, go_around)
            for column in ProcedureMasks.columns:
                assert np.array_equal(with_legs.permitted(column, runway, go_around, e[r], n[r], h, v, *no_words(count)),
                                      without.permitted(column, runway, go_around, e[r], n[r], h, v, *no_words(count))
                                      ), (rules, column)
            for m in (with_legs, without):
                m.after_row(e[r], n[r], h, go_around)


def test_copies_carry_the_legs_an_aircraft_may_be_on(words):
    """`select` and `together` keep each aircraft's legs, also with aircraft of finals without legs in one batch
    (their numbers of legs differ); `keep` sets them back."""
    m = ProcedureMasks([branch_finals(), finals()], words, FULL)
    m.track(np.array([-20_000.0, -20_000.0]), np.array([6_000.0, 6_000.0]), np.full(2, 1_500.0), np.zeros(2, bool))
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG} and m.on_legs[1, 0] == 0
    copy = m.select([1, 0, 0])
    assert copy.on_legs[:, 0].tolist() == [0, m.on_legs[0, 0], m.on_legs[0, 0]]
    joint = ProcedureMasks.together([(m.select([1]), [0]), (m.select([0]), [0])])
    assert joint.on_legs[:, 0].tolist() == [0, m.on_legs[0, 0]]
    where = (np.array([-17_000.0, -17_000.0]), np.array([6_000.0, 6_000.0]), np.full(2, 1_500.0), np.full(2, 95.0),
             *no_words(2))
    assert np.array_equal(joint.permitted(HEADING, np.zeros(2, np.int64), np.zeros(2, bool), *where),
                          m.select([1, 0]).permitted(HEADING, np.zeros(2, np.int64), np.zeros(2, bool), *where))
    earlier = m.select([0, 1])
    m.track(np.array([-20_000.0, -20_000.0]), np.array([-6_000.0, -6_000.0]), np.full(2, 1_500.0), np.zeros(2, bool))
    assert as_set(m.on_legs[0, 0]) == {SOUTH_LEG}
    m.keep(earlier, np.array([True, False]))
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG}


def test_the_runway_column_reads_the_legs_rules(words):
    """The runway mask under rules 4–6 (`speaker.hpp`) on the north transition near its east edge: under "09" rule 5
    blocks the east words, under "09L" (no legs) nothing. A caller permitting only those words leaves no heading word
    under "09" — "unchanged" is not sayable — and every one under "09L". The mask equals the brute force through
    `apply`."""
    from itertools import product

    model, rows = setup(words, count=1)
    speaker = Speaker(model, words, [branch_finals()], capacity=rows.present.shape[1], rules=FULL)
    at = Position(np.array([-17_000.0]), np.array([6_000.0]), np.array([1_500.0]), np.array([95.0]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
    speaker._heard[0].state = InForce(runway=0, go_around=False, heading=0, altitude=words.altitude_no_level_off,
                                     angle=words.angle_index(3.0), speed=words.speed_index(70.0))
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    runway_words = column_words(RUNWAY, words, 2)
    held = speaker._later_masks(np.array([UNCHANGED]), at, speaker.procedure, {})[0][HEADING]
    assert held[0, 0] and held[0, 1:].any() and not held[0, 1:].all()
    assert speaker._later_masks(np.array([1]), at, speaker.procedure, {})[0][HEADING].all()
    caller = {HEADING: ~held}
    mask = speaker._runway_allowed(at, caller, speaker.procedure)[0]
    assert not mask[list(runway_words).index(UNCHANGED)] and mask[list(runway_words).index(1)]
    for w, word in enumerate(runway_words):
        others = {c: m[0] for c, m in speaker._later_masks(np.array([word]), at, speaker.procedure, caller)[1].items()}
        options = [column_words(c, words, 2)[others[c]] for c in range(1, len(COLUMNS))]
        found = False
        for rest in product(*options):
            try:
                apply(speaker.in_force[0], [word, *rest], float(at.height_m[0]), words, 2)
            except Ungrammatical:
                continue
            found = True
            break
        assert mask[w] == found, (word, mask[w], found)


def test_below_a_leg_s_floor_rule_6_lets_an_aircraft_that_dipped_climb_back_to_it(words):
    """Rule 6 over rule 3 (the user, 2026-11-14): an aircraft on the leg to the FAF (floor 600 m) at 450 m, under the
    entry height before joining, more than the band of "no level-off" below the floor: the levels within their band of
    the floor and the climb class are sayable (a grammatical step: the level nearest the floor with the climb), every
    level more than its band above the floor and "no level-off" are not. Back within that band of the floor, rule 3
    bars the climb again (levels up to the aircraft's height). Under "lpv-cone" the DA binds and the climb stays
    barred."""
    final = branch_finals()[0]
    floor = final.legs[TO_FAF].floor_m
    nlo = words.altitude_no_level_off
    assert 450.0 < final.entry_m - words.altitude_tolerance_m(words.altitude_index(final.entry_m))

    def columns(m, height):
        return (permitted(m, words, ALTITUDE, e=-12_000.0, height=height),
                permitted(m, words, ANGLE, e=-12_000.0, height=height))

    def between(low, high):
        bands = [words.altitude_tolerance_m(v) for v in range(words.n_altitude_levels)]
        return [low - bands[v] <= words.altitude_level_m(v) <= high + bands[v] for v in range(words.n_altitude_levels)]

    m = ProcedureMasks([branch_finals()], words, FULL)
    at_row(m, -12_000.0, 0.0, height=450.0)
    levels, angles = columns(m, 450.0)
    assert m.dipped[0, 0] and levels[1:1 + nlo].tolist() == between(floor, floor) and any(between(floor, floor))
    assert not levels[1 + nlo] and angles[1 + words.angle_climb]
    climb = [UNCHANGED, UNCHANGED, words.altitude_index(floor), words.angle_climb, UNCHANGED]
    in_force = InForce(runway=0, go_around=False, heading=0, altitude=nlo, angle=words.angle_index(3.0),
                       speed=words.speed_index(70.0))
    assert apply(in_force, climb, 450.0, words, 2).altitude == words.altitude_index(floor)
    near = floor - words.altitude_tolerance_m(nlo) + 1.0
    at_row(m, -12_000.0, 0.0, height=near)
    levels, angles = columns(m, near)
    assert m.dipped[0, 0] and levels[1:1 + nlo].tolist() == between(floor, near) and levels[1 + nlo]
    assert not angles[1 + words.angle_climb]
    cone = ProcedureMasks([branch_finals()], words, LATERAL)
    at_row(cone, -12_000.0, 0.0, height=450.0)
    levels, angles = columns(cone, 450.0)
    assert levels[1:1 + nlo].tolist() == between(final.decision_m, 450.0) and not angles[1 + words.angle_climb]
