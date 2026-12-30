"""The speaker and its masks (prior design §4, §7 item 3; milestone B4): the procedure masks rule by rule, G, the masks
of a caller, the grammar's column mask, and the same seed giving the same sentence."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch

from final_approach.fas_geometry import fas_course_geometry
from vocabulary.grammar import InForce, Reach as Heights, Ungrammatical, apply, column_words, cpp, vocabulary
from vocabulary.reach import step_angles_deg
from vocabulary.words import (
    ALTITUDE, ANGLE_CLASSES, COLUMNS, DESCENT, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words,
)
from ts_transformer.prior.batch import POSITION_COLUMNS, collate
from ts_transformer.prior.model import Prior, PriorConfig
from vocabulary.airport import AirportGeometry
from vocabulary.masks.procedure import THRESHOLD_TOLERANCE_M, Final, ProcedureMasks, ProcedureRules
from ts_transformer.prior.speaker import NUMBERS_PER_ROW, Position, Speaker
from ts_transformer.tests.support import (DUE_S, MISSED_M, PATH_DEG, instruction_spec, parallel_airport, prior_sentence,
                                          speaker_for, told_rows)
from ts_transformer.tests.test_procedure_masks import (FAF_M, FULL, GO_AROUND, INTERCEPT, INTERCEPT_ONLY, LATERAL,
                                                       branch_finals, finals)

CPU = torch.device("cpu")
#: A path angle of the aircraft placed by hand (deg).
GLIDE_DEG = 3.0
#: The step of a reach wide enough to bind none of the masks tested beside it (s): two minutes.
WIDE_S = 120.0


@pytest.fixture(scope="module")
def spoken_words():
    """The vocabulary the speaker says (with positions: `prior.model.PriorConfig.from_words`)."""
    return Words(instruction_spec())


# ---- the speaker

#: The altitude positions a brute force tries for an altitude word (`completes`): a grid over the band.
TRIED_POSITIONS = np.linspace(0.0, 1.0, 41)


def held_state(words, *, go_around, altitude_m, speed_mps):
    """The words in force of one aircraft under "09" (heading class 0): the altitude class of ``altitude_m`` and the
    speed class of ``speed_mps``."""
    return InForce(runway=0, go_around=go_around, heading=0, altitude=words.altitude_index(altitude_m),
                   speed=words.speed_index(speed_mps), heading_runway=0)


def completes(in_force, runway_word, options, heights, words):
    """Whether some completion of a row passes the grammar (`apply`) with the heights ``heights`` (rule 3, both ways'): the runway
    word, then a word of each later column among ``options``; an altitude word with each position of `TRIED_POSITIONS`
    and those of L and U in its band, "unchanged" with none and with each such position in the class in force."""
    from itertools import product

    for rest in product(*options):
        altitude = int(rest[ALTITUDE - 1])
        band = altitude if altitude != UNCHANGED else (in_force.altitude if in_force is not None else UNCHANGED)
        tried = [np.nan] if altitude == UNCHANGED else []
        if band != UNCHANGED:
            lower = words.band_value(ALTITUDE, band, 0.0)
            width = words.band_value(ALTITUDE, band, 1.0) - lower
            tried += [*TRIED_POSITIONS, *(float(np.clip((h - lower) / width, 0.0, 1.0)) for h in heights
                                          if np.isfinite(h))]
        for p in tried:
            try:
                apply(in_force, [runway_word, *rest], words, 2, p, heights)
            except Ungrammatical:
                continue
            return True
    return False

def later_masks(speaker, runway_words, at, caller):
    """`Speaker._later_masks` of the row at ``at`` under ``runway_words``, with the speaker's reach and masks."""
    return speaker._later_masks(runway_words, at, speaker.reach.arrays(at), speaker.procedure, caller)


def runway_mask(speaker, at, caller):
    """`Speaker._runway_allowed` at ``at``, with the speaker's reach and masks."""
    return speaker._runway_allowed(at, speaker.reach.arrays(at), caller, speaker.procedure)


SMALL = {"d_model": 32, "layers": 2, "heads": 4, "feedforward": 64}


def setup(words, seed=0, count=4, first_step=8, rows=40):
    torch.manual_seed(seed)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL)).eval()
    rng = np.random.default_rng(seed)
    sentences = [prior_sentence(rng, words, candidates=2, rows=rows, first_step=first_step) for _ in range(count)]
    return model, collate(sentences, CPU)


def position(count, row):
    return Position(np.full(count, -15_000.0 + 140.0 * row), np.zeros(count), np.full(count, 700.0 - 4.0 * row),
                    np.full(count, 70.0), np.full(count, PATH_DEG))


def spread(count, row):
    """Each aircraft its own place: aircraft b 4 km nearer the threshold and 40 m lower than b − 1 (their masks
    differ)."""
    b = np.arange(count)
    return Position(-15_000.0 + 140.0 * row + 4_000.0 * b, np.zeros(count), 700.0 - 4.0 * row - 40.0 * b,
                    np.full(count, 70.0), np.full(count, PATH_DEG))


def numbers(seed, count, rows):
    """Each aircraft's own uniform numbers, ``[rows, count, NUMBERS_PER_ROW]``: aircraft b's from (seed, b) alone
    (D96)."""
    return np.stack([np.random.default_rng([seed, b]).random((rows, NUMBERS_PER_ROW)) for b in range(count)], axis=1)


def speak(model, rows, words, *, seed, caller=None, count_rows=20, extra=None):
    speaker, said, _ = speak_positions(model, rows, words, seed=seed, caller=caller, count_rows=count_rows, extra=extra)
    return speaker, said


def speak_positions(model, rows, words, *, seed, caller=None, count_rows=20, extra=None):
    """`speak`, with the positions said: ``(speaker, words [B, rows, 5], positions [B, rows, 5])``; each row's heights
    (`vocabulary.grammar.Reach`, the last `Speaker._later_masks` gave: the one its altitude column read) in
    ``speaker.row_heights``."""
    count = rows.present.shape[0]
    speaker = speaker_for(model, words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)], extra)
    later, seen = speaker._later_masks, []

    def recorded(*args, **kwargs):
        out = later(*args, **kwargs)
        seen.append(out[2])
        return out

    speaker._later_masks = recorded
    drawn = numbers(seed, count, count_rows)
    said, positions, speaker.row_heights = [], [], []
    for r in range(first, first + count_rows):
        said.append(speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], caller, extra))
        positions.append(speaker.positions_row.copy())
        speaker.row_heights.append(seen[-1])
    return speaker, np.stack(said, axis=1), np.stack(positions, axis=1)


def test_the_same_seed_says_the_same_sentence(spoken_words):
    model, rows = setup(spoken_words)
    _, a = speak(model, rows, spoken_words, seed=7)
    _, b = speak(model, rows, spoken_words, seed=7)
    _, c = speak(model, rows, spoken_words, seed=8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_every_row_said_passes_the_grammar_and_the_first_says_every_column(spoken_words):
    model, rows = setup(spoken_words, count=6)
    speaker, said, positions = speak_positions(model, rows, spoken_words, seed=3, count_rows=30)
    assert (said[:, 0] != UNCHANGED).all() and (said[:, 0, RUNWAY] >= 0).all()
    # a class said says its position (every class of the first step), and a position is in its band
    said_classes = said[..., RUNWAY + 1:] != UNCHANGED
    assert not np.isnan(positions[..., RUNWAY + 1:][said_classes]).any()
    assert ((positions[~np.isnan(positions)] >= 0.0) & (positions[~np.isnan(positions)] <= 1.0)).all()
    for b in range(said.shape[0]):
        state = None
        for r in range(said.shape[1]):
            row = speaker.row_heights[r]                           # the heights the row was said under
            state = apply(state, said[b, r], spoken_words, 2, float(positions[b, r, ALTITUDE]),
                          Heights(*(float(h[b]) for h in row)))
        assert state == speaker.in_force[b]
        # the speaker's words in force are the inputs' own walk: the next row's inputs come from it
        runway, go_around, _, levels, _, _ = speaker.heard[b].inputs(float(rows.time_s[b, 8 + said.shape[1]]))
        assert (runway, go_around, tuple(levels)) == (state.runway, state.go_around, (state.altitude, state.speed))
    assert all(len(speaker.forbidden[c]) == 30 for c in range(len(COLUMNS)))
    # at the first step the model blocks "unchanged" and "go-around" itself: the masks remove nothing more there
    assert not speaker.forbidden[RUNWAY][0].any()


def test_the_masks_of_a_caller_are_applied(spoken_words):
    model, rows = setup(spoken_words)
    count = rows.present.shape[0]
    heading = np.zeros((count, 1 + spoken_words.n_heading), dtype=bool)
    heading[:, [0, 1 + 3]] = True                              # "unchanged" or heading class 3 only
    speed = np.ones((count, 1 + spoken_words.n_speed_levels), dtype=bool)
    speed[:, 1:6] = False
    speaker, said = speak(model, rows, spoken_words, seed=1, caller={HEADING: heading, SPEED: speed})
    assert all((value > 0.5).all() for value in speaker.forbidden[HEADING][:1])  # most of the heading words removed
    assert set(np.unique(said[:, :, HEADING])) <= {UNCHANGED, 3} and (said[:, 0, HEADING] == 3).all()
    assert not np.isin(said[:, :, SPEED], range(5)).any()


def test_a_callers_masks_by_column_see_the_words_drawn_before_them(spoken_words):
    """the speaker asks the caller for the runway column's mask (with no word drawn), then after the runway
    word for each later column's mask with the row's words drawn so far; a speed mask that keeps only "unchanged"
    after "unchanged" heading binds, and the records hold it."""
    model, rows = setup(spoken_words)
    asked = []

    def columns(column, said, permitted, later, at, heights):
        asked.append((column, said.shape[1]))
        out = np.ones_like(permitted)
        if column == SPEED:
            out[said[:, HEADING] == UNCHANGED, 1:] = False
        return out

    count = rows.present.shape[0]
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    drawn = numbers(2, count, 20)                               # a seed whose heading is unchanged at some rows
    said = np.stack([speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], column_masks=columns)
                     for r in range(first, first + 20)], axis=1)
    assert asked[:4] == [(RUNWAY, 0), (HEADING, 1), (ALTITUDE, 2), (SPEED, 3)] and len(asked) == 4 * 20
    held = said[:, :, HEADING] == UNCHANGED
    assert held.any() and (said[:, :, SPEED][held] == UNCHANGED).all()
    speed = speaker.permitted().masks[SPEED]                  # [B, rows, classes]: class 0 is "unchanged"
    assert not speed[held][:, 1:].any() and speed[~held][:, 1:].any(axis=1).all()


def test_a_callers_runway_mask_by_column_binds(spoken_words):
    """a caller's runway mask by column that keeps only "go-around" where the other masks permit it (from the
    second predicted row on) makes those aircraft say it, and the runway records hold the mask."""
    model, rows = setup(spoken_words)
    go_around = list(column_words(RUNWAY, spoken_words, 1)).index(RUNWAY_GO_AROUND)
    forced = []

    def columns(column, said, permitted, later, at, heights):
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
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    drawn = numbers(6, count, 2)
    said = np.stack([speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], column_masks=columns)
                     for r in range(first, first + 2)], axis=1)
    due = forced[1]
    assert due.any() and (said[due, 1, RUNWAY] == RUNWAY_GO_AROUND).all()
    runway = speaker.permitted().masks[RUNWAY][:, 1]          # [B, classes] of the second row
    assert (runway[due].sum(axis=1) == 1).all() and runway[due, go_around].all()


def test_an_aircraft_drawn_for_the_forced_go_around_says_it_inside_the_region_before_the_da_point(spoken_words):
    """The forced go-around (`vocabulary.masks.forced`): on "09"'s final, inside its region before the DA point, an
    aircraft drawn for it (`ProcedureMasks.force`) with "09" in force may say only "go-around" (where its other masks
    permit it) and says it, and the speaker's row says so (`Speaker.forced_row`); the aircraft not drawn are not forced;
    after its go-around the draw is spent (the first approach only)."""
    model, rows = setup(spoken_words)
    count = rows.present.shape[0]
    final = finals()[0]
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    inside = Position(np.full(count, -3_000.0), np.zeros(count), np.full(count, float(final.glidepath_m(np.array(3_000.0)))),
                      np.full(count, 70.0), np.full(count, GLIDE_DEG))
    speaker.observe(rows.between(0, first), [inside] * first)
    speaker.speak(rows.between(first, first + 1), inside, numbers(6, count, 2)[0])      # the first step, not forced
    for heard in speaker._heard:                                           # "09" in force, no G
        heard.state = dataclasses.replace(heard.state, runway=0, go_around=False)
    speaker._hold(speaker._heard)
    drawn = np.array([True, False] * (count // 2))
    speaker.procedure.force(drawn)
    assert speaker.procedure.forced_due(np.zeros(count, dtype=np.int64), inside.e_m, inside.n_m).tolist() == drawn.tolist()
    past_da = np.full(count, -(final.da_point_m - 100.0))
    assert not speaker.procedure.forced_due(np.zeros(count, dtype=np.int64), past_da, inside.n_m).any()
    outside = np.full(count, -(final.faf_m + 2_000.0))
    assert not speaker.procedure.forced_due(np.zeros(count, dtype=np.int64), outside, inside.n_m).any()
    assert not speaker.procedure.forced_due(np.full(count, -1, dtype=np.int64), inside.e_m, inside.n_m).any()
    said = speaker.speak(rows.between(first + 1, first + 2), inside, numbers(6, count, 2)[1])
    forced = speaker.forced_row[:, 0]
    assert forced.any() and not forced[~drawn].any() and (said[forced, RUNWAY] == RUNWAY_GO_AROUND).all()
    runway = speaker.permitted().masks[RUNWAY][:, -1]
    go_around = list(column_words(RUNWAY, spoken_words, 2)).index(RUNWAY_GO_AROUND)
    assert (runway[forced].sum(axis=1) == 1).all() and runway[forced, go_around].all()
    speaker.procedure.track(inside.e_m, inside.n_m, inside.height_m, forced)     # G in force: the draw spent
    assert not speaker.procedure.forced[forced].any()
    assert speaker.procedure.select([1, 0]).forced.tolist() == speaker.procedure.forced[[1, 0]].tolist()


def test_a_mixed_forced_go_around_records_the_masks_before_the_forcing_and_the_word_s_weight(spoken_words):
    """Rule 105 (`Speaker.forced_weight`, the user 2026-11-25): a forced aircraft still says only "go-around", but its
    row's runway record holds the masks before the forcing (more words than the go-around: the loss reads the model's
    own probability of it) and its runway word's weight (`Permitted.runway_weight`) is the forced weight; every other
    row and aircraft weighs 1; a copy keeps the weight."""
    model, rows = setup(spoken_words)
    count = rows.present.shape[0]
    final = finals()[0]
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    speaker.forced_weight = 0.5
    first = int(rows.first[0].nonzero()[0, 0])
    inside = Position(np.full(count, -3_000.0), np.zeros(count), np.full(count, float(final.glidepath_m(np.array(3_000.0)))),
                      np.full(count, 70.0), np.full(count, GLIDE_DEG))
    speaker.observe(rows.between(0, first), [inside] * first)
    speaker.speak(rows.between(first, first + 1), inside, numbers(6, count, 2)[0])
    for heard in speaker._heard:
        heard.state = dataclasses.replace(heard.state, runway=0, go_around=False)
    speaker._hold(speaker._heard)
    drawn = np.array([True, False] * (count // 2))
    speaker.procedure.force(drawn)
    said = speaker.speak(rows.between(first + 1, first + 2), inside, numbers(6, count, 2)[1])
    forced = speaker.forced_row[:, 0]
    assert forced.any() and (said[forced, RUNWAY] == RUNWAY_GO_AROUND).all()
    record = speaker.permitted()
    go_around = list(column_words(RUNWAY, spoken_words, 2)).index(RUNWAY_GO_AROUND)
    runway = record.masks[RUNWAY][:, -1]
    assert (runway[forced].sum(axis=1) > 1).all() and runway[forced, go_around].all()
    assert record.runway_weight[forced, -1].tolist() == [0.5] * int(forced.sum())
    assert (record.runway_weight[~forced] == 1.0).all() and (record.runway_weight[:, 0] == 1.0).all()
    assert speaker.copy(range(count)).forced_weight == 0.5


def test_the_forced_runway_column_keeps_only_the_go_around_where_it_is_permitted():
    """`speaker.forced_runway`: a due aircraft whose masks permit "go-around" keeps only it; a due aircraft whose masks
    do not is not forced (its column as it was); an aircraft not due keeps its column."""
    from ts_transformer.prior.batch import RUNWAY_GO_AROUND_CLASS
    from ts_transformer.prior.speaker import forced_runway

    allowed = np.ones((3, RUNWAY_GO_AROUND_CLASS + 3), dtype=bool)
    allowed[1, RUNWAY_GO_AROUND_CLASS] = False
    out, forced = forced_runway(allowed, np.array([True, True, False]))
    assert forced.tolist() == [True, False, False]
    assert out[0].sum() == 1 and out[0, RUNWAY_GO_AROUND_CLASS]
    assert np.array_equal(out[1:], allowed[1:])


def test_no_row_reaches_a_column_with_no_permitted_word(spoken_words):
    """D62: the grammar is asked with the later columns' other masks, so random caller masks (each column keeping some
    words) never leave a later column empty, with the procedure masks on (the DA before the join; "no climb" from the
    rows below the entry height; the glidepath edge once inside the FAF). The caller keeps the altitude classes the
    aircraft's heights reach (500–750 m) and the angle classes: a caller that blocks every class a first step can reach
    leaves no row."""
    model, rows = setup(spoken_words, count=8, rows=60)
    reached = [1 + v for v in range(spoken_words.n_altitude_classes)
               if v < ANGLE_CLASSES or 500.0 <= spoken_words.altitude_level_m(v) <= 750.0]
    rng = np.random.default_rng(5)
    count = rows.present.shape[0]
    widths = {c: len(column_words(c, spoken_words, 2)) for c in (HEADING, ALTITUDE, SPEED)}
    for trial in range(3):
        caller = {c: rng.random((count, w)) < 0.6 for c, w in widths.items()}
        for c, w in widths.items():
            caller[c][:, 0] = True
            caller[c][np.arange(count), rng.integers(1, w, count)] = True   # some word said: the first step says each
        caller[ALTITUDE][:, reached] = True
        speak(model, rows, spoken_words, seed=trial, caller=caller, count_rows=40)


def test_a_dead_end_raises(spoken_words):
    """A caller that permits no word of a column at the first predicted step: the speaker refuses, never says a word
    no mask permits."""
    model, rows = setup(spoken_words)
    count = rows.present.shape[0]
    nothing = np.zeros((count, 1 + spoken_words.n_heading), dtype=bool)
    nothing[:, 0] = True                                       # only "unchanged", which the first step cannot say
    with pytest.raises(ValueError, match="no permitted word"):
        speak(model, rows, spoken_words, seed=0, caller={HEADING: nothing}, count_rows=1)


def test_the_finals_read_from_the_cifp_for_an_airport_of_the_artefact():
    """`airport_finals` on KRDU's live data (read only): one final for each candidate, its FAF 5–20 km out, the entry
    height above the DA, its procedure's legs built (one into the final, every floor above the DA); a
    candidate whose CIFP threshold is more than the tolerance away is refused; one procedure document digest for each
    candidate."""
    from data_roots import CIFP_FILE, RUNWAY_THRESHOLDS_CONFIG
    from trajectory_data_process.harvest.airports import load_airport
    from labeller.airport import airport_geometry
    from labeller.procedure import airport_finals, procedure_digests

    geometry = airport_geometry("KRDU", load_airport("KRDU", config_file=RUNWAY_THRESHOLDS_CONFIG, cifp_file=CIFP_FILE).runways)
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


def test_the_runway_column_asks_the_masks_under_each_runway_word(spoken_words):
    """D62 with the procedure masks: the aircraft is on "09"'s final 5 km out (joined: the OCS floor binds), not on
    "09L"'s (the DA binds); a caller permits only the levels between the DA and the floor. Under "09L" they are
    permitted, under "09" (in force) not — so the runway word "09L" is permitted, "unchanged" not. The speaker's mask
    equals the brute force: every completion of the row through `apply`, each word among its masks under the runway
    word asked. The reach is `WIDE_S`'s: the DA and the floor bind here, not one step's reach."""
    model, rows = setup(spoken_words, count=1)
    speaker = speaker_for(model, spoken_words, [finals()], capacity=rows.present.shape[1], seconds=WIDE_S)
    final = finals()[0]
    edge = float(final.ocs_m(np.array(5_000.0)))
    at = Position(np.array([-5_000.0]), np.array([0.0]), np.array([edge + 60.0]), np.array([70.0]), np.array([GLIDE_DEG]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
    speaker._heard[0].state = held_state(spoken_words, go_around=False, altitude_m=900.0, speed_mps=75.0)
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    between = [v for v in range(ANGLE_CLASSES, spoken_words.n_altitude_classes)
               if final.decision_m < spoken_words.altitude_level_m(v) < edge - spoken_words.altitude_tolerance_m(v)]
    assert between
    altitude = np.zeros((1, len(column_words(ALTITUDE, spoken_words, 2))), dtype=bool)
    altitude[0, [1 + v for v in between]] = True
    caller = {ALTITUDE: altitude}
    mask = runway_mask(speaker, at, caller)[0]
    runway_words = column_words(RUNWAY, spoken_words, 2)
    assert mask[list(runway_words).index(1)] and not mask[list(runway_words).index(UNCHANGED)]
    for w, word in enumerate(runway_words):
        _, later, heights = later_masks(speaker, np.array([word]), at, caller)
        options = [column_words(c, spoken_words, 2)[later[c][0]] for c in range(1, len(COLUMNS))]
        found = completes(speaker.in_force[0], word, options, Heights(*(float(v[0]) for v in heights)), spoken_words)
        assert mask[w] == found, (word, mask[w], found)


def test_after_its_second_go_around_a_flight_may_not_say_another(spoken_words):
    """D68: a caller that permits in the runway column only "go-around" and the candidates (never "unchanged") makes
    each flight alternate go-around and a runway word; with the bound of D68 as a caller mask too, no flight says more
    than 2 go-arounds, and every flight says exactly 2 in 30 rows."""
    from ts_transformer.prior.speaker import MOST_GO_AROUNDS, go_around_bound

    model, rows = setup(spoken_words, count=3, rows=40)
    count = rows.present.shape[0]
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    no_unchanged = np.ones((count, 4), dtype=bool)
    no_unchanged[:, 0] = False
    drawn = numbers(4, count, 30)
    for r in range(first, first + 30):
        caller = {RUNWAY: no_unchanged & go_around_bound(speaker.go_arounds, spoken_words, 2)}
        said = speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], caller)
        assert (said[:, RUNWAY] != UNCHANGED).all() and (speaker.go_arounds <= MOST_GO_AROUNDS).all()
    assert (speaker.go_arounds == MOST_GO_AROUNDS).all()
    assert go_around_bound(np.array([0, 1, 2]), spoken_words, 2)[:, 1].tolist() == [True, True, False]


def test_the_speaker_records_the_words_the_procedure_masks_blocked_and_says_none_of_them(spoken_words):
    """B6: at each row said, for each column the procedure masks rule, the words they blocked (the Training view shows
    them): never "unchanged", never a word said; before the join the DA blocks the levels below it."""
    model, rows = setup(spoken_words, count=4)
    speaker, said = speak(model, rows, spoken_words, seed=5, count_rows=20)
    assert len(speaker.procedure_blocked) == 20
    for r, blocked in enumerate(speaker.procedure_blocked):
        assert set(blocked) == set(ProcedureMasks.columns)
        for column, mask in blocked.items():
            classes = list(column_words(column, spoken_words, 2))
            assert mask.shape == (4, len(classes)) and not mask[:, classes.index(UNCHANGED)].any()
            for b in range(4):
                assert not mask[b, classes.index(int(said[b, r, column]))]
    da = finals()[0].decision_m
    below = [v for v in range(ANGLE_CLASSES, spoken_words.n_altitude_classes)
             if spoken_words.altitude_level_m(v) < da - spoken_words.altitude_tolerance_m(v)]
    assert below
    classes = list(column_words(ALTITUDE, spoken_words, 2))
    assert all(speaker.procedure_blocked[0][ALTITUDE][:, classes.index(v)].all() for v in below)


# ---- B9: the interface for the post-training (D96)

def subset(rows, indices):
    """The rows of the aircraft ``indices`` of a batch, in that order."""
    return type(rows)(*(value[list(indices)] for value in rows))


def speak_with(model, rows, words, ids, count_rows, *, seed=11, extra=None):
    """The aircraft ``ids`` of ``rows`` spoken together, each with its own numbers (`numbers`: aircraft b's from (seed,
    b)); the speaker and ``[B, rows, 5]`` words."""
    speaker = speaker_for(model, words, [finals()] * len(ids), capacity=8)
    part = subset(rows, ids)
    first = int(part.first[0].nonzero()[0, 0])
    speaker.observe(part.between(0, first), [position(len(ids), r) for r in range(first)], extra)
    drawn = numbers(seed, max(ids) + 1, count_rows)[:, list(ids)]
    said = [speaker.speak(part.between(r, r + 1), position(len(ids), r), drawn[r - first], None, extra)
            for r in range(first, first + count_rows)]
    return speaker, np.stack(said, axis=1)


def test_an_aircraft_says_the_same_words_alone_and_in_a_batch(spoken_words):
    """D96 item 2: an aircraft's words depend on its own numbers and inputs only. Each of 6 aircraft spoken alone and
    in the batch of all 6 says the same words at every row (a difference could come only from a number within the float
    tolerance of a boundary, post-training §6.4: counted, none on this batch)."""
    model, rows = setup(spoken_words, seed=2, count=6)
    _, together = speak_with(model, rows, spoken_words, list(range(6)), 25)
    differ = sum(int((speak_with(model, rows, spoken_words, [b], 25)[1][0] != together[b]).any(axis=-1).sum())
                 for b in range(6))
    assert differ == 0
    _, reversed_ = speak_with(model, rows, spoken_words, list(range(5, -1, -1)), 25)
    assert np.array_equal(reversed_[::-1], together)


def test_the_log_probability_under_the_records_is_the_probability_the_speaker_drew_from(spoken_words):
    """D96 item 3: teacher-forced on the words the speaker said, under its records of the permitted words, the
    probability of each word is the one it was drawn from (the encodings agree within the float tolerance); a word a
    record blocks has probability 0; gradients flow."""
    from ts_transformer.prior.train import masked_log_probability

    model, rows = setup(spoken_words, seed=3, count=4)
    speaker = speaker_for(model, spoken_words, [finals()] * 4, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    drawn_numbers = numbers(11, 4, 20)
    said, positions = [], []
    for r in range(first, first + 20):
        said.append(speaker.speak(rows.between(r, r + 1), spread(4, r), drawn_numbers[r - first]))
        positions.append(speaker.positions_row.copy())
    part = rows.between(0, first + 20)
    told = told_rows(part, first, np.stack(said, axis=1), np.stack(positions, axis=1), spoken_words)
    targets = told.targets.clone()
    log_p = masked_log_probability(model, told, speaker.permitted())
    drawn = torch.as_tensor(np.stack(speaker.drawn_probability, axis=1), dtype=torch.float32)
    torch.testing.assert_close(log_p[:, first:, :4].exp(), drawn, rtol=1e-4, atol=1e-6)
    # the position parts as drawn: the "said" where free, the position truncated to its part
    parts = torch.as_tensor(np.stack(speaker.drawn_position_log_p, axis=1), dtype=torch.float32)
    torch.testing.assert_close(log_p[:, first:, 4:], parts, rtol=1e-4, atol=1e-4)
    assert (parts != 0).any()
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
    every = Permitted(tuple(np.ones_like(m) for m in record.masks), record.time_s, record.own, record.temperature,
                      record.runway_weight, record.positions, record.heated)
    with torch.no_grad():
        changed = told._replace(targets=targets)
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
        later_rows = masked_log_probability(model, told._replace(asked=asked), record)[:, first + 5:]
        torch.testing.assert_close(later_rows[..., :4].exp(), drawn[:, 5:], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(later_rows[..., 4:], parts[:, 5:], rtol=1e-4, atol=1e-4)


def test_a_speaker_heating_some_columns_draws_the_others_at_1_and_its_records_score_what_it_drew(spoken_words):
    """Heated columns (the user 2026-12-13): a speaker at temperature 2 heating the heading and speed columns draws
    their classes at 2 and the runway and altitude classes at 1 — teacher-forced under its records (which hold the
    columns) each word's probability is the one it was drawn from, and the runway's and altitude's are their
    probabilities at 1. Records of other heated columns are not one batch; heated columns not in `COLUMNS` order, or
    none, are refused by name."""
    from ts_transformer.prior.speaker import Permitted
    from vocabulary.words import EVERY_COLUMN
    from ts_transformer.prior.train import RecordMasks, log_probability_under, masked_log_probability
    from vocabulary.words import HEADING, RUNWAY, SPEED

    model, rows = setup(spoken_words, seed=3, count=4)
    speaker = speaker_for(model, spoken_words, [finals()] * 4, capacity=8, temperature=2.0, heated=(HEADING, SPEED))
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    drawn_numbers = numbers(11, 4, 20)
    said, positions = [], []
    for r in range(first, first + 20):
        said.append(speaker.speak(rows.between(r, r + 1), spread(4, r), drawn_numbers[r - first]))
        positions.append(speaker.positions_row.copy())
    told = told_rows(rows.between(0, first + 20), first, np.stack(said, axis=1), np.stack(positions, axis=1),
                     spoken_words)
    record = speaker.permitted()
    assert (record.temperature, record.heated) == (2.0, (HEADING, SPEED))
    drawn = torch.as_tensor(np.stack(speaker.drawn_probability, axis=1), dtype=torch.float32)
    with torch.no_grad():
        log_p = masked_log_probability(model, told, record)
        at_1 = log_probability_under(model, told, RecordMasks(told, record), 1.0)
    torch.testing.assert_close(log_p[:, first:, :4].exp(), drawn, rtol=1e-4, atol=1e-6)
    for column in (RUNWAY, ALTITUDE):
        torch.testing.assert_close(at_1[:, first:, column].exp(), drawn[..., column], rtol=1e-4, atol=1e-6)
    assert not torch.allclose(at_1[:, first:, HEADING].exp(), drawn[..., HEADING], rtol=1e-4, atol=1e-6)
    every = dataclasses.replace(record, heated=EVERY_COLUMN)
    with pytest.raises(ValueError, match="one batch has one"):
        Permitted.join([record, every])
    cold = speaker_for(model, spoken_words, [finals()] * 4, capacity=8, temperature=2.0)
    cold.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    with pytest.raises(ValueError, match="different temperatures or heated columns"):
        Speaker.together([(speaker, [0], 0), (cold, [0], 0)], CPU, None)
    for bad in ((SPEED, HEADING), (), (HEADING, HEADING), (4,)):
        with pytest.raises(ValueError, match="heated columns"):
            speaker_for(model, spoken_words, [finals()] * 4, capacity=8, temperature=2.0, heated=bad)


def test_a_copy_continued_with_the_same_inputs_and_numbers_says_what_the_original_says(spoken_words):
    """D96 item 5: a copy of every aircraft (the same layout) continued with the same inputs and numbers says the same
    words with the same probabilities, bit for bit; a copy of chosen aircraft, repeated, carries their state: records,
    words in force, go-arounds, procedure masks."""
    model, rows = setup(spoken_words, seed=4, count=4, rows=50)
    speaker = speaker_for(model, spoken_words, [finals()] * 4, capacity=8)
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
        c = picked.speak(chosen.between(r, r + 1), at.take([2, 2, 0]), drawn[r - first][[2, 2, 0]])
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


def test_a_copy_keeps_its_rows_and_one_step_of_room_in_its_own_storage(spoken_words, monkeypatch):
    """D183 (1), (2): a copy's cache is its own storage, allocated once (no clone, no growth: the rows selected into
    it), holding the rows written and one step of room (`CACHE_STEP_ROWS`), whatever the room of the speaker copied;
    multi-aircraft control D190 (2): the copies of one aircraft hold its rows written once, as their front."""
    from ts_transformer.prior.cache import CACHE_STEP_ROWS

    model, rows = setup(spoken_words, seed=4, count=4, rows=50)
    speaker = speaker_for(model, spoken_words, [finals()] * 4, capacity=400)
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


def test_the_speaker_gives_the_added_modules_the_caller_s_input_and_a_zero_module_changes_no_word(spoken_words):
    """D96 item 1: every layer's added module gets the caller's input at every row the speaker encodes or says; one
    whose output is zero changes no word."""
    model, rows = setup(spoken_words, seed=6, count=3)
    _, plain = speak_with(model, rows, spoken_words, [0, 1, 2], 15)
    seen = []
    model.add_at_each_layer(lambda i: Recorder(seen))
    model.eval()                                            # D107: the added modules too
    token = object()
    _, added = speak_with(model, rows, spoken_words, [0, 1, 2], 15, extra=token)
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


def test_records_of_airports_with_other_numbers_of_candidates_go_with_their_aircraft(spoken_words):
    """The runway column's width is a batch's (2 + its most candidates): a speaker of a 2-candidate and a 1-candidate
    aircraft, a copy of the 1-candidate one twice spoken on in a batch of its own width, gives its records; under them
    the log-probability of its words, scored in a batch beside a 2-candidate aircraft, is the probability it drew."""
    import dataclasses

    from ts_transformer.prior.speaker import Permitted
    from ts_transformer.prior.train import masked_log_probability

    torch.manual_seed(7)
    model = Prior(PriorConfig.from_words(spoken_words, "full", **SMALL)).eval()
    rng = np.random.default_rng(7)
    sentences = [prior_sentence(rng, spoken_words, candidates=k, rows=40, first_step=8) for k in (2, 1)]
    rows = collate(sentences, CPU)
    one = dataclasses.replace(parallel_airport(), candidates=parallel_airport().candidates[:1])
    finals_one = (Final(one, 0, FAF_M, fas_course_geometry(3000.0), (), MISSED_M),)
    speaker = speaker_for(model, spoken_words, [finals(), finals_one], capacity=8)
    speaker.observe(rows.between(0, 8), [spread(2, r) for r in range(8)])
    drawn = numbers(9, 2, 20)
    said, positions = [], []
    for r in range(8, 13):
        said.append(speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[r - 8]))
        positions.append(speaker.positions_row.copy())
    copy = speaker.copy([1, 1])
    alone = collate([sentences[1]] * 2, CPU)                                   # the copy's own width: 1 candidate
    for r in range(13, 20):
        at = spread(2, r)
        said.append(copy.speak(alone.between(r, r + 1), at.take([1, 1]), drawn[r - 8][[1, 1]]))
        positions.append(copy.positions_row.copy())
    copied = copy.permitted()
    assert copied.masks[RUNWAY].shape[-1] == 4 and not copied.masks[RUNWAY][:, 5:, 3].any()   # no candidate 2 after
    for r in range(13, 20):                                     # the original speaks on: the 2-candidate aircraft's rows
        speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[r - 8])
    original = speaker.permitted().select([0])
    first_ = copied.select([0])
    record = Permitted(tuple(np.concatenate(pair) for pair in zip(first_.masks, original.masks)),
                       np.concatenate([first_.time_s, original.time_s]), np.concatenate([first_.own, original.own]),
                       first_.temperature, np.concatenate([first_.runway_weight, original.runway_weight]),
                       np.concatenate([first_.positions, original.positions]), first_.heated)
    # the copy's first aircraft scored first in a batch with the 2-candidate aircraft (4 runway classes); its words: the
    # original's aircraft 1 to row 12, the copy's from row 13
    told = [said[k][1] for k in range(5)] + [said[k][0] for k in range(5, 12)]
    told_positions = [positions[k][1] for k in range(5)] + [positions[k][0] for k in range(5, 12)]
    batch = collate([sentences[1], sentences[0]], CPU).between(0, 20)
    whole = told_rows(batch, 8, np.stack(told)[None], np.stack(told_positions)[None], spoken_words)
    batch = whole._replace(**{name: torch.cat([getattr(whole, name)[:1], getattr(batch, name)[1:]])
                              for name in ("targets", "target_positions")})
    with torch.no_grad():
        log_p = masked_log_probability(model, batch, record)
        torch.testing.assert_close(log_p[0, 8:20, :4].exp(),
                                   torch.as_tensor(np.stack(copy.drawn_probability)[:, 0], dtype=torch.float32),
                                   rtol=1e-4, atol=1e-6)
        # the position parts: as the copy drew them (the "said" where free, the position truncated to its part)
        torch.testing.assert_close(log_p[0, 8:20, 4:],
                                   torch.as_tensor(np.stack(copy.drawn_position_log_p)[:, 0], dtype=torch.float32),
                                   rtol=1e-4, atol=1e-4)
        # a record narrower than the batch's classes permits none of the extra ones (here: 3 of 4 runway classes)
        narrow = Permitted(tuple(m[..., :3] if c == RUNWAY else m for c, m in enumerate(record.masks)), record.time_s,
                           record.own, record.temperature, record.runway_weight, record.positions, record.heated)
        torch.testing.assert_close(masked_log_probability(model, batch, narrow)[0], log_p[0])
        # one wider than the batch is refused only when it permits a class past it
        alone_batch = collate([sentences[1]] * 2, CPU).between(0, 20)
        masked_log_probability(model, alone_batch, copied)                    # 4 wide, 3 classes: allowed
        wide = Permitted(tuple(m.copy() for m in copied.masks), copied.time_s, copied.own, copied.temperature,
                         copied.runway_weight, copied.positions, copied.heated)
        wide.masks[RUNWAY][:, 0, 3] = True
        with pytest.raises(ValueError, match="past the batch"):
            masked_log_probability(model, alone_batch, wide)


def test_the_speaker_refuses_a_training_model_and_a_row_not_after_the_last(spoken_words):
    model, rows = setup(spoken_words, seed=8, count=2)
    with pytest.raises(ValueError, match="training"):
        speaker_for(model.train(), spoken_words, [finals()] * 2, capacity=8)
    speaker = speaker_for(model.eval(), spoken_words, [finals()] * 2, capacity=8)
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


def test_what_a_loop_reads_of_the_speaker_does_not_change_it(spoken_words):
    """D106 item 6: the words in force, the go-arounds said and the number of candidates a loop reads are copies."""
    model, rows = setup(spoken_words, seed=9, count=2)
    speaker = speaker_for(model, spoken_words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(2, r) for r in range(first)])
    said = speaker.speak(rows.between(first, first + 1), position(2, first), numbers(1, 2, 1)[0])
    in_force = speaker.in_force
    heard, go_arounds, candidates = speaker.heard, speaker.go_arounds, speaker.n_candidates
    turn = np.full(len(COLUMNS), UNCHANGED)
    turn[HEADING] = (in_force[0].heading + 1) % spoken_words.n_heading
    at = np.full(len(COLUMNS), np.nan)
    at[HEADING] = at[ALTITUDE] = 0.5                  # a continue class says its altitude position (rule 8)
    heard[0].hear(turn, at, 99.0)                     # another row heard by the copy
    go_arounds[:] = 7
    candidates[:] = 0
    assert speaker.in_force == in_force and (speaker.go_arounds == 0).all() and (speaker.n_candidates == 2).all()
    assert heard[0].state != in_force[0] or heard[0].said_s.max() == 99.0
    assert speaker.heard[0].said_s.max() < 99.0


def test_a_refused_row_leaves_the_speaker_as_it_was(spoken_words):
    """A row refused after the speaker began it (here: no word of a column permitted, D62) changes nothing — its cache,
    procedure masks, words heard, go-arounds and records — so the next row is said as by a speaker that never saw it
    (a copy taken before), bit for bit."""
    model, rows = setup(spoken_words, seed=10, count=2)
    speaker = speaker_for(model, spoken_words, [finals()] * 2, capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(2, r) for r in range(first)])
    drawn = numbers(3, 2, 6)
    for r in range(first, first + 3):
        speaker.speak(rows.between(r, r + 1), spread(2, r), drawn[r - first])
    twin = speaker.copy(range(2))
    r = first + 3
    nothing = np.zeros((2, 1 + spoken_words.n_heading), dtype=bool)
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


def test_a_module_in_training_mode_inside_an_eval_model_is_refused(spoken_words):
    """D107: the speaker and the log-probability under its records refuse a model of which any module is in training
    mode — an added module too; the teacher-forced loss (`batch_nll`) does not."""
    from ts_transformer.prior.train import batch_nll, masked_log_probability

    model, rows = setup(spoken_words, seed=11, count=2)
    model.layers[1].train()
    with pytest.raises(ValueError, match="D107"):
        speaker_for(model, spoken_words, [finals()] * 2, capacity=8)
    model.eval()
    speaker = speaker_for(model, spoken_words, [finals()] * 2, capacity=8)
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


def test_rows_come_in_time_order_and_none_is_observed_after_one_is_said(spoken_words):
    model, rows = setup(spoken_words, seed=12, count=2)
    speaker = speaker_for(model, spoken_words, [finals()] * 2, capacity=8)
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


def test_the_speaker_keeps_the_row_whose_runway_word_ends_g(spoken_words):
    """D64 through the speaker: a row said under G whose runway word (a candidate) ends it, below the entry height before
    the join, is kept as the masks' state — the passage below the entry height starts at that row."""
    model, rows = setup(spoken_words, seed=13, count=1)
    speaker = speaker_for(model, spoken_words, [finals()], capacity=8)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(1, r) for r in range(first)])
    speaker._heard[0].state = held_state(spoken_words, go_around=True, altitude_m=900.0, speed_mps=75.0)
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    low = finals()[0].entry_m - 100.0
    at = Position(np.array([-20_000.0]), np.array([0.0]), np.array([low]), np.array([70.0]), np.array([GLIDE_DEG]))
    runway_words = column_words(RUNWAY, spoken_words, 2)
    said = speaker.speak(rows.between(first + 1, first + 2), at, numbers(1, 1, 1)[0], {RUNWAY: (runway_words == 0)[None]})
    assert said[0, RUNWAY] == 0 and not speaker.in_force[0].go_around
    assert speaker.procedure.dipped[0, 0] and not speaker.procedure.cleared[0]


def test_the_speaker_refuses_a_row_marked_first_otherwise_and_positions_not_one_for_each_row(spoken_words):
    """B12 (§7 item 3): `observe` refuses positions that are not one for each row and each aircraft; `speak` refuses a
    row whose mark of the first predicted step is not, for an aircraft, whether nothing is in force yet (a later row
    marked first would draw without "unchanged" while its record permits it). Both before any change."""
    import torch

    model, rows = setup(spoken_words, seed=14, count=2)
    speaker = speaker_for(model, spoken_words, [finals()] * 2, capacity=8)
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


def test_a_row_the_caller_refuses_leaves_the_speaker_as_it_was(spoken_words):
    """B12 (§7 item 7, vocabulary D80): when the caller's last step (`accept`: a closed loop's executor) refuses the
    row's words, the speaker keeps nothing of it; the row said again then says what a speaker never refused says."""
    model, rows = setup(spoken_words, seed=15, count=2)
    first = int(rows.first[0].nonzero()[0, 0])

    def said(refuse):
        speaker = speaker_for(model, spoken_words, [finals()] * 2, capacity=8)
        speaker.observe(rows.between(0, first), [position(2, r) for r in range(first)])
        out = []
        for r in range(first, first + 4):
            if refuse and r == first + 1:
                def no(words_row, positions_row):
                    raise ValueError("the executor refuses the row")
                with pytest.raises(ValueError, match="executor refuses"):
                    speaker.speak(rows.between(r, r + 1), position(2, r), numbers(3, 2, 4)[r - first], accept=no)
                assert len(speaker.permitted_rows) == 1 and len(speaker.drawn_probability) == 1
            out.append(speaker.speak(rows.between(r, r + 1), position(2, r), numbers(3, 2, 4)[r - first]))
        return np.stack(out), np.stack(speaker.drawn_probability), speaker.go_arounds

    a, b = said(False), said(True)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])














def _spoken(model, rows, words, cache, count_rows=20):
    """The 4 aircraft of ``rows`` spoken ``count_rows`` rows by a speaker with or without the cache; the speaker and
    ``[B, rows, 5]`` words."""
    speaker = speaker_for(model, words, [finals()] * 4, capacity=8, cache=cache)
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [spread(4, r) for r in range(first)])
    drawn = numbers(9, 4, count_rows)
    said = [speaker.speak(rows.between(r, r + 1), spread(4, r), drawn[r - first]) for r in range(first, first + count_rows)]
    return speaker, np.stack(said, axis=1)


def test_a_speaker_without_the_cache_says_what_the_speaker_with_it_says_and_is_never_copied(spoken_words):
    """D304: without the cache (`memory.Uncached`: the model on every row again at each row) the speaker says the same
    words with the same numbers, from distributions equal to the float tolerance; it is never copied or joined."""
    model, rows = setup(spoken_words, seed=3, count=4, rows=40)
    cached, a = _spoken(model, rows, spoken_words, True)
    uncached, b = _spoken(model, rows, spoken_words, False)
    assert np.array_equal(a, b)
    np.testing.assert_allclose(np.stack(uncached.drawn_probability), np.stack(cached.drawn_probability), rtol=1e-5)
    for column in cached.forbidden:
        np.testing.assert_allclose(np.stack(uncached.forbidden[column]), np.stack(cached.forbidden[column]),
                                   rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError, match="not copied"):
        uncached.copy([0, 1])
    with pytest.raises(ValueError, match="not joined"):
        Speaker.together([(uncached, [0], 0), (uncached, [1], 0)], CPU, None)


def test_without_the_cache_an_input_of_the_added_modules_for_some_rows_only_is_refused(spoken_words):
    """D304: the uncached speaker joins the inputs of the added modules of all its rows; None for some rows and an input
    for others cannot be joined."""
    from ts_transformer.prior.memory import Uncached

    model, rows = setup(spoken_words, seed=3, count=4, rows=40)
    _, _, memory = Uncached.empty().extend(model, rows.between(0, 1), None)
    with pytest.raises(ValueError, match="some rows and none for others"):
        memory.extend(model, rows.between(1, 2), object())


# ---- rule 4, the LPV cone (`vocabulary.masks.procedure`: the optional rule, `ProcedureRules`)

















# ---- the go-around group: rules 8, 10, 11, 13 and 14 (`vocabulary.masks.procedure`; the texts in `procedure.cpp`)













def test_rule_10_permits_the_go_around_only_before_the_da_point(spoken_words):
    """Rule 10: on "09"'s final, inside its region, "go-around" is permitted 100 m before the DA point and not
    100 m past it; past it but outside the region (2 km beside the centreline) it is; without the go-around group it
    is everywhere."""
    model, rows = setup(spoken_words, count=1)
    final = finals()[0]
    runway_words = list(column_words(RUNWAY, spoken_words, 2))
    go_around = runway_words.index(RUNWAY_GO_AROUND)

    def sayable(rules, before_m, n=0.0):
        speaker = speaker_for(model, spoken_words, [finals()], capacity=rows.present.shape[1], rules=rules)
        at = Position(np.array([-before_m]), np.array([n]), np.array([final.decision_m + 10.0]), np.array([70.0]), np.array([GLIDE_DEG]))
        speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
        speaker._heard[0].state = held_state(spoken_words, go_around=False, altitude_m=0.0, speed_mps=70.0)
        speaker._hold(speaker._heard)
        return bool(runway_mask(speaker, at, {})[0, go_around])

    da = final.da_point_m
    assert sayable(INTERCEPT, da + 100.0) and not sayable(INTERCEPT, da - 100.0)
    assert sayable(INTERCEPT, da - 100.0, n=2_000.0)
    assert sayable(INTERCEPT_ONLY, da - 100.0)










def test_a_rule_that_blocks_unchanged_does_not_rule_a_silent_row(spoken_words):
    """Where the masks meet (`Speaker._later_masks`), a row under G whose altitude target in force is under the missed
    approach altitude (rule 13) holds no "unchanged" in the altitude column and some class — but a silent row (the
    caller's: only "unchanged") keeps its "unchanged"; the row's runway column still permits "unchanged" (a class
    completes it). Rule 12, the other rule a silent row is kept from, is never due with positions (no "no
    level-off")."""
    model, rows = setup(spoken_words, count=1)
    speaker = speaker_for(model, spoken_words, [finals()], capacity=rows.present.shape[1], rules=GO_AROUND)
    height = MISSED_M - 300.0
    at = Position(np.array([-3_000.0]), np.array([0.0]), np.array([height]), np.array([70.0]), np.array([GLIDE_DEG]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([True]))
    target = height - 100.0
    speaker._heard[0].state = InForce(runway=0, go_around=True, heading=0, altitude=spoken_words.altitude_index(target),
                                     speed=spoken_words.speed_index(70.0), heading_runway=0)
    speaker._hold(speaker._heard)
    unchanged = np.array([UNCHANGED])
    together = later_masks(speaker, unchanged, at, {})[1][ALTITUDE][0]
    assert not together[0] and together[1:].any()
    silent = cpp.caller_masks(vocabulary(spoken_words), np.ones((1, len(column_words(SPEED, spoken_words, 2))), bool),
                              np.array([True]), np.array([-1]), 2)
    kept = later_masks(speaker, unchanged, at, silent)[1][ALTITUDE][0]
    assert kept[0] and not kept[1:].any()
    assert runway_mask(speaker, at, {})[0, 0]

























def test_the_runway_column_reads_rule_4_and_unchanged_stays_sayable(spoken_words):
    """The runway mask with rule 4 (`speaker.hpp`: the heading column's procedure mask under each runway word): 300 m
    before "09"'s threshold, "09" in force, rule 4 blocks the course and keeps the reverse under "09"; outside "09L"'s
    region it blocks nothing under "09L". A caller that permits only the heading words rule 4 blocks under "09" leaves
    no heading word under "09" — the runway "unchanged" is not sayable — and every one under "09L", which is. With no
    caller, "unchanged" is sayable (the heading's "unchanged" is never blocked). The mask equals the brute force: every
    completion of the row through `apply`, each word among its masks under the runway word asked."""
    model, rows = setup(spoken_words, count=1)
    speaker = speaker_for(model, spoken_words, [finals()], capacity=rows.present.shape[1], rules=LATERAL)
    final = finals()[0]
    at = Position(np.array([-300.0]), np.array([0.0]), np.array([final.decision_m + 40.0]), np.array([70.0]), np.array([GLIDE_DEG]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
    speaker._heard[0].state = held_state(spoken_words, go_around=False, altitude_m=0.0, speed_mps=70.0)
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    runway_words = column_words(RUNWAY, spoken_words, 2)
    held = later_masks(speaker, np.array([UNCHANGED]), at, {})[0][HEADING]
    assert held[0, 0] and held[0, 1:].any() and not held[0, 1:].all()
    under_l = later_masks(speaker, np.array([1]), at, {})[0][HEADING]
    assert under_l.all()
    assert runway_mask(speaker, at, {})[0, list(runway_words).index(UNCHANGED)]
    caller = {HEADING: ~held}                                 # the said words rule 4 blocks under "09", no "unchanged"
    mask = runway_mask(speaker, at, caller)[0]
    assert not mask[list(runway_words).index(UNCHANGED)] and mask[list(runway_words).index(1)]
    for w, word in enumerate(runway_words):
        _, later, heights = later_masks(speaker, np.array([word]), at, caller)
        options = [column_words(c, spoken_words, 2)[later[c][0]] for c in range(1, len(COLUMNS))]
        found = completes(speaker.in_force[0], word, options, Heights(*(float(v[0]) for v in heights)), spoken_words)
        assert mask[w] == found, (word, mask[w], found)


def test_speakers_of_other_rules_are_not_one(spoken_words):
    """`ProcedureMasks.together` refuses masks of other rule sets by name; a copy keeps its rules."""
    on = ProcedureMasks([finals()], spoken_words, LATERAL)
    off = ProcedureMasks([finals()], spoken_words, ProcedureRules(due_s=DUE_S))
    assert on.select([0, 0]).rules == LATERAL
    assert ProcedureMasks.together([(on, [0]), (on, [0])]).rules == LATERAL
    with pytest.raises(ValueError, match="several rules"):
        ProcedureMasks.together([(on, [0]), (off, [0])])


def test_a_speaker_under_rule_4_never_says_a_blocked_heading_word(spoken_words):
    """Rule 4 while speaking: four aircraft flown along "09"'s final from 8 km out (on and beside the centreline) say 20
    rows under it; the rows record blocked heading words (`Speaker.procedure_blocked`), never "unchanged", and no
    aircraft says a word blocked at its row."""
    model, rows = setup(spoken_words, seed=5, count=4)
    speaker = speaker_for(model, spoken_words, [finals()] * 4, capacity=rows.present.shape[1], rules=LATERAL)
    first = int(rows.first[0].nonzero()[0, 0])

    def at(r):
        return Position(np.full(4, -8_000.0 + 140.0 * r), np.array([0.0, 50.0, -80.0, 0.0]), np.full(4, 600.0 - 4.0 * r),
                        np.full(4, 70.0), np.full(4, PATH_DEG))

    speaker.observe(rows.between(0, first), [at(r) for r in range(first)])
    draws = numbers(5, 4, 20)
    said = [speaker.speak(rows.between(r, r + 1), at(r), draws[r - first]) for r in range(first, first + 20)]
    blocked = np.stack([row[HEADING] for row in speaker.procedure_blocked])          # [rows, aircraft, words]
    classes = list(column_words(HEADING, spoken_words, 2))
    assert blocked.any() and not blocked[..., 0].any()
    assert sum(int(row[b, HEADING]) != UNCHANGED for row in said for b in range(4)) > 0
    for r, row in enumerate(said):
        for b in range(4):
            assert not blocked[r, b, classes.index(int(row[b, HEADING]))], (r, b)


# ---- rules 5 and 6, the legs before the FAF (`vocabulary.masks.procedure`: `Leg`, `build_legs`, `ProcedureRules.branches`)































def test_the_runway_column_reads_the_legs_rules(spoken_words):
    """The runway mask under rules 4–6 (`speaker.hpp`) on the north transition near its east edge: under "09" rule 5
    blocks the east words, under "09L" (no legs) nothing. A caller permitting only those words leaves no heading word
    under "09" — "unchanged" is not sayable — and every one under "09L". The mask equals the brute force through
    `apply`."""
    model, rows = setup(spoken_words, count=1)
    speaker = speaker_for(model, spoken_words, [branch_finals()], capacity=rows.present.shape[1], rules=FULL)
    at = Position(np.array([-17_000.0]), np.array([6_000.0]), np.array([1_500.0]), np.array([95.0]), np.array([GLIDE_DEG]))
    speaker.procedure.track(at.e_m, at.n_m, at.height_m, np.array([False]))
    speaker._heard[0].state = held_state(spoken_words, go_around=False, altitude_m=0.0, speed_mps=70.0)
    speaker._hold(speaker._heard)                     # what the masks read of it, again
    runway_words = column_words(RUNWAY, spoken_words, 2)
    held = later_masks(speaker, np.array([UNCHANGED]), at, {})[0][HEADING]
    assert held[0, 0] and held[0, 1:].any() and not held[0, 1:].all()
    assert later_masks(speaker, np.array([1]), at, {})[0][HEADING].all()
    caller = {HEADING: ~held}
    mask = runway_mask(speaker, at, caller)[0]
    assert not mask[list(runway_words).index(UNCHANGED)] and mask[list(runway_words).index(1)]
    for w, word in enumerate(runway_words):
        _, later, heights = later_masks(speaker, np.array([word]), at, caller)
        options = [column_words(c, spoken_words, 2)[later[c][0]] for c in range(1, len(COLUMNS))]
        found = completes(speaker.in_force[0], word, options, Heights(*(float(v[0]) for v in heights)), spoken_words)
        assert mask[w] == found, (word, mask[w], found)








def truncated_gaussians(weights, centre, spread):
    """The mixture written out with scipy: each Gaussian truncated to [0, 1] (`scipy.stats.truncnorm`)."""
    from scipy.stats import truncnorm
    return [truncnorm((0.0 - m) / s, (1.0 - m) / s, loc=m, scale=s) for m, s in zip(centre, spread)]


def test_the_truncated_draw_is_the_truncated_mixture_s_quantile_and_its_mass_outside():
    """`truncated_draw`: the component is the first whose cumulative share of the mass inside [low, high] passes the
    component number; the position is that component's quantile inside [low, high] at the place number (the truncated
    Gaussians written out with scipy); the mass outside is 1 − the mixture's mass inside; low = high gives that
    point."""
    from ts_transformer.prior.model import PositionOutput
    from ts_transformer.prior.speaker import truncated_draw

    weights, centre, spread = np.array([0.2, 0.5, 0.3]), np.array([0.1, 0.45, 0.8]), np.array([0.3, 0.05, 0.02])
    out = PositionOutput(torch.zeros(5), torch.tensor(np.log(weights)).repeat(5, 1), torch.tensor(centre).repeat(5, 1),
                         torch.tensor(spread).repeat(5, 1))
    low, high = np.array([0.0, 0.0, 0.3, 0.9, 0.4]), np.array([1.0, 0.2, 0.6, 1.0, 0.4])
    component, place = np.array([0.1, 0.95, 0.5, 0.3, 0.7]), np.array([0.37, 0.91, 0.05, 0.8, 0.2])
    x, outside = truncated_draw(out, component, place, low, high)
    each = truncated_gaussians(weights, centre, spread)
    f_low = np.array([[g.cdf(v) for g in each] for v in low])
    f_high = np.array([[g.cdf(v) for g in each] for v in high])
    mass = weights * (f_high - f_low)
    assert np.allclose(outside[:4], 1.0 - mass[:4].sum(axis=1), atol=1e-12) and outside[4] == 1.0
    for k in range(4):
        m = int(np.searchsorted(np.cumsum(mass[k]) / mass[k].sum(), component[k], side="right"))
        reached = (each[m].cdf(x[k]) - f_low[k, m]) / (f_high[k, m] - f_low[k, m])
        assert low[k] <= x[k] <= high[k] and reached == pytest.approx(place[k], abs=1e-9), k
    assert x[4] == 0.4


@pytest.mark.parametrize("centre, spread, low, high", [(0.5, 0.01, 0.9999, 1.0), (0.2, 0.01, 0.0, 1e-3),
                                                       (0.5, 0.01, 0.0, 0.02), (0.02, 0.01, 0.9, 0.95)])
def test_a_part_many_spreads_from_every_centre_is_drawn_inside_it(centre, spread, low, high):
    """`truncated_draw`: a part 20 to 90 spreads from the only centre holds a mass that Φ(high) − Φ(low) cancels to 0
    in float64 (down to e^-4000); drawn in log space it is drawn inside the part, the mass outside all but 1, and its
    log-probability finite."""
    from ts_transformer.prior.model import PositionOutput, position_log_probability
    from ts_transformer.prior.speaker import truncated_draw

    out = PositionOutput(torch.zeros(1, dtype=torch.float64), torch.zeros(1, 1, dtype=torch.float64),
                         torch.tensor([[centre]]), torch.tensor([[spread]]))
    x, outside = truncated_draw(out, np.array([0.3]), np.array([0.7]), np.array([low]), np.array([high]))
    assert low < x[0] < high and outside[0] == pytest.approx(1.0)
    _, log_p = position_log_probability(out, torch.tensor(x), torch.tensor([low]), torch.tensor([high]),
                                        torch.tensor([False]))
    assert torch.isfinite(log_p).all() and float(log_p[0]) > -np.log(high - low) - 1.0   # the part's own scale


def test_the_position_head_s_density_is_the_truncated_gaussian_mixture():
    """`PositionOutput.log_density` is log Σ w_m g_m(x), each g_m a Gaussian truncated to [0, 1] (scipy); finite at
    the band's ends; the head's spreads are at least `LEAST_SPREAD` and its centres in [0, 1]."""
    from ts_transformer.prior.model import LEAST_SPREAD, PositionHead, PositionOutput

    weights, centre, spread = np.array([0.2, 0.5, 0.3]), np.array([0.1, 0.45, 0.8]), np.array([0.3, 0.05, 0.02])
    out = PositionOutput(torch.zeros(1), torch.tensor(np.log(weights))[None], torch.tensor(centre)[None],
                         torch.tensor(spread)[None])
    each = truncated_gaussians(weights, centre, spread)
    for x in (0.0, 0.37, 0.81, 1.0):
        density = sum(w * g.pdf(x) for w, g in zip(weights, each))
        assert float(out.log_density(torch.tensor([x], dtype=torch.float64))[0]) == pytest.approx(np.log(density))
    head = PositionHead(8, 3)
    with torch.no_grad():
        head.out.bias[7:] = -40.0                                               # softplus → 0: the floor
    o = head(torch.randn(4, 8))
    assert (o.spread >= LEAST_SPREAD).all() and torch.allclose(o.spread, torch.full_like(o.spread, LEAST_SPREAD))
    assert ((o.centre >= 0) & (o.centre <= 1)).all()


def test_a_position_s_probability_is_the_said_where_free_and_the_density_truncated_to_its_part():
    """`model.position_log_probability` (the user 2026-12-08): two terms, the log of the "said" Bernoulli where it was
    free, and the mixture's log density truncated to [low, high] where a new position was said — integrating to 1 over
    the part; each 0 where it was not drawn (not free; none said, or a point); finite with finite gradients at the
    band's edges."""
    from ts_transformer.prior.model import PositionOutput, position_log_probability

    weights, centre, spread = np.array([0.2, 0.5, 0.3]), np.array([0.1, 0.45, 0.8]), np.array([0.3, 0.05, 0.02])
    each = truncated_gaussians(weights, centre, spread)

    def out(n, said=0.4):
        return PositionOutput(torch.full((n,), said, dtype=torch.float64),
                              torch.tensor(np.log(weights)).repeat(n, 1), torch.tensor(centre).repeat(n, 1),
                              torch.tensor(spread).repeat(n, 1))

    def mixture_cdf(x):
        return float(sum(w * g.cdf(x) for w, g in zip(weights, each)))

    low, high = 0.2, 0.65
    x = np.linspace(low, high, 200_001)
    n = len(x)
    said, log_p = position_log_probability(out(n), torch.tensor(x), torch.full((n,), low, dtype=torch.float64),
                                           torch.full((n,), high, dtype=torch.float64), torch.zeros(n, dtype=torch.bool))
    assert (said == 0).all()                                                            # not free: no "said" term
    assert np.trapezoid(np.exp(log_p.numpy()), x) == pytest.approx(1.0, rel=1e-6)      # the truncated density
    density = sum(w * g.pdf(0.37) for w, g in zip(weights, each))
    expected = np.log(density / (mixture_cdf(high) - mixture_cdf(low)))
    f64 = torch.float64                                                   # the records' parts are float64
    free_new = position_log_probability(out(1), torch.tensor([0.37], dtype=f64), torch.tensor([low], dtype=f64),
                                        torch.tensor([high], dtype=f64), torch.tensor([True]))
    assert float(free_new[0][0]) == pytest.approx(np.log(1.0 / (1.0 + np.exp(-0.4))))   # "said", free
    assert float(free_new[1][0]) == pytest.approx(expected)
    free_held = position_log_probability(out(1), torch.tensor([np.nan], dtype=f64), torch.tensor([low], dtype=f64),
                                         torch.tensor([high], dtype=f64), torch.tensor([True]))
    assert float(free_held[0][0]) == pytest.approx(np.log(1.0 / (1.0 + np.exp(0.4))))   # "not said"
    assert float(free_held[1][0]) == 0.0
    nothing = position_log_probability(out(2), torch.tensor([np.nan, 0.3]), torch.tensor([0.0, 0.3]),
                                       torch.tensor([1.0, 0.3]), torch.tensor([False, False]))
    assert nothing[0].tolist() == [0.0, 0.0] and nothing[1].tolist() == [0.0, 0.0]      # held; a point
    # the whole band, at its edges: finite, with finite gradients into the head's outputs
    head = [torch.tensor(v, requires_grad=True) for v in (np.full(3, 0.4), np.log(weights).repeat(3).reshape(3, 3),
                                                          np.tile(centre, (3, 1)), np.tile(spread, (3, 1)))]
    edges = torch.stack(position_log_probability(PositionOutput(*head), torch.tensor([0.0, 1.0, 0.5]), torch.zeros(3),
                                                 torch.ones(3), torch.tensor([False, True, True])))
    edges.sum().backward()
    assert torch.isfinite(edges).all() and all(torch.isfinite(v.grad).all() for v in head)


def altitude_in_force(said, words):
    """``[B, rows]`` each aircraft's altitude class in force after each row it said (its first row says one)."""
    from vocabulary.interval import in_force

    return np.stack([in_force(rows)[:, ALTITUDE] for rows in said])


@pytest.mark.parametrize("logit", [-50.0, 50.0])
def test_a_class_said_says_its_position_and_the_head_decides_the_rest(spoken_words, logit):
    """A row that says a class says its position; under an unchanged class, the head's "said" decides: a logit of −50
    says no position, +50 one in every column once a class is in force — under an angle class and a level class alike
    (no rule 8), except where the altitude value in force lies outside the row's interval of its kind: there a new
    position is said whatever the head says. The class heads lean to "unchanged" (+3) so that every column holds a
    class in force on some rows."""
    model, rows = setup(spoken_words, count=4)
    with torch.no_grad():
        for name in ("heading", "altitude", "speed"):
            model.heads[name].bias[0] += 3.0
    for name in POSITION_COLUMNS:
        with torch.no_grad():
            model.position_heads[name].out.bias[0] = logit
            model.position_heads[name].out.weight[0] = 0.0
    speaker, said, positions = speak_positions(model, rows, spoken_words, seed=1, count_rows=20)
    for column in (HEADING, SPEED):
        words, drawn = said[..., column], ~np.isnan(positions[..., column])
        assert drawn[words != UNCHANGED].all() and (words == UNCHANGED).any()
        assert drawn[words == UNCHANGED].all() if logit > 0 else not drawn[words == UNCHANGED].any()
    words, drawn = said[..., ALTITUDE], ~np.isnan(positions[..., ALTITUDE])
    classes = altitude_in_force(said, spoken_words)
    level = classes >= ANGLE_CLASSES
    kept = words == UNCHANGED
    assert (kept & level).any() and (kept & ~level).any()                       # both kinds held in force
    assert drawn[~kept].all()
    forced = np.zeros_like(kept)                     # the value in force before the row outside its kind's interval
    for b in range(said.shape[0]):
        p = math.nan
        for r in range(said.shape[1]):
            if kept[b, r]:
                value = spoken_words.band_value(ALTITUDE, int(classes[b, r]), p)
                row = speaker.row_heights[r]
                low, high = ((row.lower[b], row.upper[b]) if level[b, r] else (row.angle_lowest[b], row.angle_steepest[b]))
                forced[b, r] = value < np.nan_to_num(low, nan=-np.inf) or value > np.nan_to_num(high, nan=np.inf)
            p = positions[b, r, ALTITUDE] if drawn[b, r] else p
    assert drawn[kept & forced].all()
    assert drawn[kept & ~forced].all() if logit > 0 else not drawn[kept & ~forced].any()


def test_a_part_narrower_than_the_point_width_is_a_point_drawn_and_scored_as_certain():
    """`speaker.point_parts`: a part two computations of one value made 1e-16 wide is the point at its low end — the
    draw gives that point, and its position's log-probability is 0 (certain), not a density over rounding."""
    from ts_transformer.prior.model import POINT_WIDTH, PositionOutput, position_log_probability
    from ts_transformer.prior.speaker import point_parts, truncated_draw

    low = np.array([0.556090870425107, 0.2, 0.3])
    high = point_parts(low, np.array([0.5560908704251076, 0.2 + POINT_WIDTH / 2, 0.3 + 2 * POINT_WIDTH]))
    assert high[0] == low[0] and high[1] == low[1] and high[2] > low[2]
    out = PositionOutput(torch.zeros(3, dtype=torch.float64), torch.zeros(3, 3, dtype=torch.float64),
                         torch.full((3, 3), 0.4, dtype=torch.float64), torch.full((3, 3), 0.1, dtype=torch.float64))
    position, _ = truncated_draw(out, np.full(3, 0.4), np.full(3, 0.7), low, high)
    assert position[0] == low[0] and position[1] == low[1]
    _, log_p = position_log_probability(out, torch.as_tensor(position), torch.as_tensor(low), torch.as_tensor(high),
                                        torch.zeros(3, dtype=torch.bool))
    assert log_p[0] == 0 and log_p[1] == 0 and log_p[2] != 0


def test_a_silent_aircraft_says_no_position_and_a_mask_alone_does_not_silence(spoken_words):
    """D144 (review 12-08): an aircraft the caller marks silent in a column (``silent``) says no new position there —
    none drawn, "said" not free, its position parts' log-probabilities 0; a caller's mask that holds a column to "unchanged" without the mark (a row the speed floor and
    ceiling leave "unchanged" alone) still draws its "said". The "said" heads lean to +50: every free "said" says."""
    model, rows = setup(spoken_words, count=2)
    for name in POSITION_COLUMNS:
        with torch.no_grad():
            model.position_heads[name].out.bias[0] = 50.0
            model.position_heads[name].out.weight[0] = 0.0
    speaker = speaker_for(model, spoken_words, [finals()] * 2, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(2, r) for r in range(first)])
    drawn = numbers(3, 2, 12)
    columns = (HEADING, ALTITUDE, SPEED)
    held = {c: np.zeros((2, len(column_words(c, spoken_words, int(speaker.n_candidates.max())))), dtype=bool)
            for c in columns}
    for c in columns:
        held[c][:, 0] = True                              # "unchanged" alone, for both aircraft
    silent = {c: np.array([True, False]) for c in columns}
    for r in range(first, first + 12):
        quiet = r >= first + 2                            # the first rows say every column (grammar rule 1)
        speaker.speak(rows.between(r, r + 1), position(2, r), drawn[r - first], held if quiet else None,
                      silent=silent if quiet else None)
        if quiet:
            assert np.isnan(speaker.positions_row[0, list(columns)]).all()          # silent: no position
            assert not np.isnan(speaker.positions_row[1, list(columns)]).any()      # held by a mask alone: said
    record = speaker.permitted()
    parts = np.stack(speaker.drawn_position_log_p, axis=1)
    assert (record.positions[0, 2:12, :, 2] == 0).all() and (parts[0, 2:] == 0).all()
    assert (record.positions[1, 2:12, :, 2] == 1).all() and (parts[1, 2:, :3] != 0).all()


def test_an_altitude_target_said_is_within_its_way_s_heights_and_the_mass_cut_is_recorded(spoken_words, monkeypatch):
    """Rule 3: every altitude value the speaker says (a class said, or a position alone) lies within its kind's interval
    at the row (the row's `Heights` from `Speaker._later_masks`: a level class's bounds, reached in one step or not; an
    angle class's angle interval, within the angles one step turns to); `Speaker.truncated_mass` records, at each
    row, the mass of the altitude position's mixture outside the part of its band within that interval where an
    altitude position was drawn (in [0, 1], NaN elsewhere)."""
    model, rows = setup(spoken_words, count=6)
    count, count_rows = 6, 20
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    seen = []
    later = speaker._later_masks

    def recorded(*args, **kwargs):
        out = later(*args, **kwargs)
        seen.append(out[2])
        return out

    monkeypatch.setattr(speaker, "_later_masks", recorded)
    drawn_numbers = numbers(4, count, count_rows)
    said, positions, heights = [], [], []
    for r in range(first, first + count_rows):
        said.append(speaker.speak(rows.between(r, r + 1), position(count, r), drawn_numbers[r - first], None))
        positions.append(speaker.positions_row.copy())
        heights.append(seen[-1])                       # the row's last: the one its altitude column read
    said, positions = np.stack(said, axis=1), np.stack(positions, axis=1)
    truncated = np.stack(speaker.truncated_mass, axis=1)                          # [B, rows]
    drawn = ~np.isnan(positions[..., ALTITUDE])
    assert np.array_equal(~np.isnan(truncated), drawn)
    assert ((truncated[drawn] >= 0.0) & (truncated[drawn] <= 1.0)).all()
    classes = altitude_in_force(said, spoken_words)
    ways = set()
    for b in range(count):
        for r in range(count_rows):
            if not drawn[b, r]:
                continue
            band = int(classes[b, r])
            level = spoken_words.is_level_class(band)
            ways.add(level)
            row = heights[r]
            lower, upper = (row.lower[b], row.upper[b]) if level else (row.angle_lowest[b], row.angle_steepest[b])
            value = spoken_words.band_value(ALTITUDE, band, float(positions[b, r, ALTITUDE]))
            assert np.nan_to_num(lower, nan=-np.inf) - 1e-6 <= value <= np.nan_to_num(upper, nan=np.inf) + 1e-6
            if not level:
                at, reach = position(count, first + r), speaker.reach
                turns = step_angles_deg(float(at.ground_speed_mps[b]), float(at.path_angle_deg[b]), reach.seconds,
                                        reach.normal_accel_max_mps2, reach.angles_deg)
                assert turns[0] - 1e-6 <= value <= turns[1] + 1e-6, (b, r, value)
    assert ways == {False, True}


def test_positions_are_drawn_at_temperature_1_whatever_the_speaker_s_temperature(spoken_words):
    """With the same numbers, a speaker at temperature 2 says the positions of the one at temperature 1 wherever the
    words said so far are the same (the classes take the temperature, the positions do not)."""
    model, rows = setup(spoken_words, count=4)
    first = int(rows.first[0].nonzero()[0, 0])
    drawn = numbers(37, 4, 20)                  # a seed whose first row is the same at both temperatures
    spoken = []
    for temperature in (1.0, 2.0):
        speaker = speaker_for(model, spoken_words, [finals()] * 4, capacity=rows.present.shape[1], temperature=temperature)
        speaker.observe(rows.between(0, first), [position(4, r) for r in range(first)])
        said, positions = [], []
        for r in range(first, first + 20):
            said.append(speaker.speak(rows.between(r, r + 1), position(4, r), drawn[r - first], None))
            positions.append(speaker.positions_row.copy())
        spoken.append((np.stack(said, axis=1), np.stack(positions, axis=1)))
    (words_1, positions_1), (words_2, positions_2) = spoken
    compared = 0
    for b in range(4):
        differ = (words_1[b] != words_2[b]).any(axis=-1)
        same_rows = int(np.argmax(differ)) if differ.any() else len(differ)
        assert np.array_equal(positions_1[b, :same_rows], positions_2[b, :same_rows], equal_nan=True)
        compared += int((~np.isnan(positions_1[b, :same_rows])).sum())
    assert compared > 0


def test_a_level_target_held_under_a_floor_that_rose_above_it_is_said_again(spoken_words, monkeypatch):
    """Under a level class in force the head's "said" decides whether a new altitude position is said — but where the
    bounds have moved off the target held (a floor risen above it), a new position is said whatever the head says, in
    the part of the band within the bounds (the labels' corrector says the clamped target there). The class heads lean
    to a level class at the first step and to "unchanged" after; the altitude's "said" logit is −50."""
    from vocabulary.words import ALTITUDE as A

    model, rows = setup(spoken_words, count=4)
    levels = ANGLE_CLASSES                                            # the first level class
    with torch.no_grad():
        model.heads["altitude"].bias[0] += 40.0                       # "unchanged" wherever it is permitted
        model.heads["altitude"].bias[1 + levels:] += 20.0             # a level class where one must be said
        model.position_heads["altitude"].out.bias[0] = -50.0
        model.position_heads["altitude"].out.weight[0] = 0.0
    count, raised_at = 4, 5
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    later, raise_floor = speaker._later_masks, [False]

    def raised(*args, **kwargs):
        held, others, heights = later(*args, **kwargs)
        if raise_floor[0]:                    # the floor 0.3 of the way from each target held to its band's top
            targets = np.array([spoken_words.band_value(A, int(f.altitude), float(h.positions[A - 1]))
                                for f, h in zip(speaker.in_force, speaker._heard)])
            tops = np.array([spoken_words.band_value(A, int(f.altitude), 1.0) for f in speaker.in_force])
            heights = heights._replace(lower=targets + 0.3 * (tops - targets))
        return held, others, heights

    monkeypatch.setattr(speaker, "_later_masks", raised)
    drawn = numbers(5, count, 10)
    said, positions, held = [], [], []
    for r in range(first, first + 10):
        raise_floor[0] = r - first == raised_at
        held.append([h.positions[A - 1] for h in speaker._heard])
        said.append(speaker.speak(rows.between(r, r + 1), position(count, r), drawn[r - first], None))
        positions.append(speaker.positions_row.copy())
    said, positions = np.stack(said, axis=1), np.stack(positions, axis=1)
    level = altitude_in_force(said, spoken_words) >= levels
    assert level.all() and (said[:, 1:, A] == UNCHANGED).all()       # one level class said, then held
    drawn_at = ~np.isnan(positions[..., A])
    assert drawn_at[:, 0].all() and not drawn_at[:, 1:raised_at].any() and not drawn_at[:, raised_at + 1:].any()
    assert drawn_at[:, raised_at].all()                              # the floor rose above them: said again
    assert (positions[:, raised_at, A] > np.array(held[raised_at])).all()


def test_a_speed_target_is_said_within_the_caller_s_speed_bounds_and_said_again_when_they_leave_it(spoken_words):
    """Mask rule 107 (the user 2026-12-07): under a caller's speed bounds a new speed position is drawn in the part of
    its class's band whose target (`Words.band_value`) lies at or above the floor plus `SPEED_FLOOR_MARGIN_MPS` and at
    or below the ceiling; a position held outside the bounds is said again whatever the head's "said" says. The speed
    class head leans to "unchanged" after the first step and the speed's "said" logit is −50; a later row's ceiling
    falls halfway under the target held; a fresh speaker's first row under floors that leave the top fifth of each
    band says its targets there; bounds not one pair an aircraft are refused."""
    from vocabulary.masks.speed import SPEED_FLOOR_MARGIN_MPS

    model, rows = setup(spoken_words, count=4)
    with torch.no_grad():
        model.heads["speed"].bias[0] += 40.0                          # "unchanged" wherever it is permitted
        model.position_heads["speed"].out.bias[0] = -50.0
        model.position_heads["speed"].out.weight[0] = 0.0
    count, lowered_at = 4, 5
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    first = int(rows.first[0].nonzero()[0, 0])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    drawn = numbers(11, count, 10)
    said, positions, bounds_at = [], [], []
    for r in range(first, first + 10):
        k = r - first
        bounds = np.full((count, 2), np.nan)
        if k == 0:                       # the first class unknown: bounds from every class's band, read after
            bounds = None
        elif k == lowered_at:            # the ceiling halfway from each band's bottom to the target held in it
            held = np.array([spoken_words.band_value(SPEED, int(f.speed), float(h.positions[SPEED - 1]))
                             for f, h in zip(speaker.in_force, speaker._heard)])
            bottom = np.array([spoken_words.band_value(SPEED, int(f.speed), 0.0) for f in speaker.in_force])
            assert (held > bottom).all()
            bounds[:, 1] = (bottom + held) / 2
        bounds_at.append(bounds)
        said.append(speaker.speak(rows.between(r, r + 1), position(count, r), drawn[k], None, speed_bounds=bounds))
        positions.append(speaker.positions_row.copy())
    said, positions = np.stack(said, axis=1), np.stack(positions, axis=1)
    classes = said[:, 0, SPEED]
    assert (classes != UNCHANGED).all() and (said[:, 1:, SPEED] == UNCHANGED).all()    # one class said, then held
    drawn_at = ~np.isnan(positions[..., SPEED])
    assert drawn_at[:, 0].all() and not drawn_at[:, 1:lowered_at].any() and not drawn_at[:, lowered_at + 1:].any()
    assert drawn_at[:, lowered_at].all()                             # the ceiling fell under them: said again
    targets = np.array([spoken_words.band_value(SPEED, int(c), float(p))
                        for c, p in zip(classes, positions[:, lowered_at, SPEED])])
    assert (targets <= bounds_at[lowered_at][:, 1] + 1e-9).all()

    # a floor: every new target at or above it plus the margin, in a fresh speaker with the same numbers
    speaker = speaker_for(model, spoken_words, [finals()] * count, capacity=rows.present.shape[1])
    speaker.observe(rows.between(0, first), [position(count, r) for r in range(first)])
    tops = np.array([spoken_words.band_value(SPEED, int(c), 1.0) for c in classes])
    floors = tops - 0.2 * spoken_words.spec.speed_step_mps - SPEED_FLOOR_MARGIN_MPS
    again = speaker.speak(rows.between(first, first + 1), position(count, first), drawn[0], None,
                          speed_bounds=np.column_stack((floors, np.full(count, np.nan))))
    assert np.array_equal(again[:, SPEED], classes)                  # the bounds move no class
    values = np.array([spoken_words.band_value(SPEED, int(c), float(p))
                       for c, p in zip(classes, speaker.positions_row[:, SPEED])])
    assert (values >= floors + SPEED_FLOOR_MARGIN_MPS - 1e-9).all()
    with pytest.raises(ValueError, match=r"speed bounds of a row: \[4, 2\]"):
        speaker.speak(rows.between(first + 1, first + 2), position(count, first + 1), drawn[1], None,
                      speed_bounds=np.zeros((3, 2)))
