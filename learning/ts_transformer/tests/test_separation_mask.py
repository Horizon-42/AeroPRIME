"""The separation mask (`vocabulary.masks.separation`): its tiers on constructed scenes at the fixture airport, the
masks of the later columns, and the judge's pair rule it shares."""

from __future__ import annotations

import numpy as np
import pytest

from traffic_scene.separation import IN_TRAIL, RADAR_OR_VERTICAL, pair_rule
from traffic_windows.runways import airport_separation
from vocabulary.masks import separation as sm
from vocabulary.grammar import InForce, column_words
from vocabulary.words import (ALTITUDE, ANGLE, ANGLE_LEVEL, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED,
                              Words)
from ts_transformer.tests.post_support import airport, finals
from ts_transformer.tests.support import instruction_spec

SPEC = instruction_spec()
WORDS = Words(SPEC)
GEOMETRY = airport()                      # runway 09 (course 90°, threshold at the origin), elevation 60 m
SEPARATION = airport_separation(GEOMETRY)
CONTEXT = sm.Context(WORDS, GEOMETRY, finals(GEOMETRY, 14_000.0), SEPARATION, sm.Context.times(4.0, sm.HORIZON_S))
N = len(GEOMETRY.candidates)
HEADINGS, ALTITUDES = column_words(HEADING, WORDS, N), column_words(ALTITUDE, WORDS, N)
ANGLES, SPEEDS = column_words(ANGLE, WORDS, N), column_words(SPEED, WORDS, N)
LATER = {c: np.ones(len(column_words(c, WORDS, N)), dtype=bool) for c in (HEADING, ALTITUDE, ANGLE, SPEED)}


def _level(height_m):
    return WORDS.altitude_index(height_m)


def _check(own_at, in_force, partners, *, track_deg=90.0, speed_mps=75.0, context=CONTEXT):
    """The row's check of an aircraft at ``own_at`` (e, n, MSL) on ``track_deg`` at ``speed_mps``, runway 09 in force,
    against ``partners`` (each a dict: at, track, gs and optionally vs, target, runway, cat, either,
    established_only) at
    ``context``."""
    count = len(partners)
    partners_at = sm.predict_partners(
        context, np.array([p["at"] for p in partners], dtype=float).reshape(count, 3),
        np.array([p["track"] for p in partners], dtype=float), np.array([p["gs"] for p in partners], dtype=float),
        np.array([p.get("vs", 0.0) for p in partners]), np.array([p.get("target", np.nan) for p in partners]),
        np.array([p.get("runway", -1) for p in partners]), np.zeros(count, dtype=bool),
        [p.get("cat", "F") for p in partners], np.array([p.get("either", False) for p in partners]),
        np.array([p.get("established_only", False) for p in partners]))
    own = sm.Own(np.array(own_at, dtype=float), track_deg, speed_mps, "F", 0, False, in_force, 70.0)
    return sm.RowCheck(context, own, partners_at)


def _headings(check, height_above_e):
    """The heading mask of the row (runway word "unchanged"), every word permitted by the other masks."""
    return check.heading_mask(UNCHANGED, height_above_e, np.ones(len(HEADINGS), dtype=bool), LATER)


def _due(check, later=None):
    """Whether the row's go-around is due (`RowCheck.go_around_due`), every later word permitted by the other masks
    unless ``later`` says otherwise, at the height of the aircraft above E (60 m)."""
    return check.go_around_due(LATER if later is None else later, float(check.own.at[2]) - 60.0)


def _runway(checks, permitted):
    """`runway_masks` of ``checks`` (one row each), every later word permitted, each at its aircraft's height above E."""
    later = {c: np.tile(LATER[c], (len(checks), 1)) for c in (HEADING, ALTITUDE, ANGLE, SPEED)}
    heights = np.array([float(c.own.at[2]) - 60.0 for c in checks])
    return sm.runway_masks(checks, list(range(len(checks))), permitted, later, heights)


LEVEL_900 = InForce(0, False, 0, _level(900.0), ANGLE_LEVEL, WORDS.speed_index(75.0))


def test_the_pair_rule_is_the_judges():
    """`pair_rule`: in trail on one final the one behind answers and the heights do not count; not both established,
    the joining one answers and they do; neither established, both answer."""
    trail = pair_rule(SEPARATION, "09", "09", True, True, False, "F", "F")
    assert trail.kind == IN_TRAIL and not trail.vertical and trail.responsible == (0,)
    joining = pair_rule(SEPARATION, "09", "09", False, True, False, "F", "F")
    assert joining.kind == RADAR_OR_VERTICAL and joining.vertical and joining.responsible == (0,)
    assert pair_rule(SEPARATION, "09", None, False, False, True, "F", None).responsible == (0, 1)


def test_a_partner_beyond_the_reach_is_not_judged_and_the_row_reads_as_before():
    """The reach (`RowJudge::of`): a partner head-on 60 km ahead at one height (closing at 150 m/s it is ~45 km away
    at 96 s, the aircraft flies at most ~13 km) is left out — the row judges no partner, yet the tier is "heading" as
    with a partner judged and found far (only no other aircraft at all leaves it untiered), and nothing is masked. The
    same partner 10 km ahead is judged, and the row of "unchanged" words is lost."""
    far = dict(at=(35_000.0, 0.0, 960.0), track=270.0, gs=75.0)
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [far])
    assert _headings(check, 900.0).all() and check.tier == "heading" and check._judge.judged == 0
    none = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [])
    assert _headings(none, 900.0).all() and none.tier is None
    near = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [{**far, "at": (-15_000.0, 0.0, 960.0)}])
    assert check._judge.judged == 0 and near._judge.judged == 1
    assert near.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)


def test_tier_1_masks_no_heading_when_the_heights_keep_separation_and_the_later_columns_mask_the_descent_into_it():
    """A partner 1 km beside on the same track, 500 m below, the aircraft level: every heading is safe (tier 1, nothing
    masked); after a level far below, the angles that reach the partner's height band within the horizon (2.5°, 3°,
    4.5°) are masked, 1.5° (188 m in 96 s) and the angle in force are not, and the level stays permitted."""
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [dict(at=(-25_000.0, 1_000.0, 460.0), track=90.0, gs=75.0)])
    assert _headings(check, 900.0).all() and check.tier == "heading" and check.order == sm.HEADING_FIRST
    low = _level(300.0)
    altitudes = check.altitude_mask(UNCHANGED, UNCHANGED, 900.0, ALTITUDES == low, LATER)
    assert altitudes[list(ALTITUDES).index(low)] and altitudes.sum() == 1
    angles = dict(zip(ANGLES.tolist(), check.angle_mask(UNCHANGED, low, np.ones(len(ANGLES), bool))))
    assert angles[1] and angles[UNCHANGED] and not (angles[2] or angles[3] or angles[4])


def test_tier_2_when_no_heading_but_a_level_off_avoids_the_loss():
    """Climbing toward a partner 320 m above, head-on 3 km: every heading under the words in force is lost; levelling
    off at the present height is not (tier 2), so the headings stay permitted and the altitude column keeps the level
    off."""
    climbing = InForce(0, False, 0, _level(1_500.0), WORDS.angle_climb, WORDS.speed_index(75.0))
    check = _check((-25_000.0, 0.0, 960.0), climbing, [dict(at=(-22_000.0, 0.0, 1_280.0), track=270.0, gs=75.0)])
    assert _headings(check, 900.0).all() and check.tier == "heading-vertical"
    here = _level(900.0)
    assert not check.lost(UNCHANGED, here, ANGLE_LEVEL, UNCHANGED)
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)


def test_heading_first_tier_3_when_only_slowing_and_the_heights_avoid_the_loss():
    """Level behind a slower partner on the same track at the same height, 5.7 km: no heading and no (altitude, angle)
    under the speed in force avoids the loss, slowing does (tier "heading-vertical-speed")."""
    level = InForce(0, False, 0, _level(900.0), ANGLE_LEVEL, WORDS.speed_index(80.0))
    check = _check((-30_000.0, 0.0, 960.0), level, [dict(at=(-24_300.0, 0.0, 960.0), track=90.0, gs=60.0)],
                   speed_mps=80.0)
    assert check.order == sm.HEADING_FIRST
    assert _headings(check, 900.0).any() and check.tier == "heading-vertical-speed"


def test_established_in_a_conflict_that_no_speed_avoids_goes_around():
    """an established aircraft 12 km out (outside the cutoff) and a partner crossing at 60° 320 m below: no speed
    under the heights in force avoids the loss, so the go-around is due and the heading column masks nothing (no
    tier; the vertical is not freed on the final)."""
    descending = InForce(0, False, 0, WORDS.altitude_no_level_off, 3, WORDS.speed_index(70.0))
    height = 60.0 + 0.0524 * 12_000.0
    check = _check((-12_000.0, 0.0, height), descending,
                   [dict(at=(-9_500.0, 300.0, height - 320.0), track=60.0, gs=60.0, either=True)], speed_mps=70.0)
    assert check.order == sm.SPEED_FIRST and _due(check)
    assert _headings(check, height - 60.0).all() and check.tier == sm.FALLBACK


def test_no_tier_masks_nothing():
    """Head-on at 5.8 km and the same height: separation is lost within one step whatever is said, so nothing is
    masked (`FALLBACK`)."""
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [dict(at=(-19_200.0, 0.0, 960.0), track=270.0, gs=75.0)])
    assert _headings(check, 900.0).all() and check.tier == sm.FALLBACK
    assert check.speed_mask(UNCHANGED, UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool)).all()


def test_without_other_aircraft_nothing_is_judged():
    """No other aircraft: every word of every column is permitted and the row has no tier (nothing counted)."""
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [])
    assert _headings(check, 900.0).all() and check.tier is None
    assert check.altitude_mask(UNCHANGED, UNCHANGED, 900.0, np.ones(len(ALTITUDES), bool), LATER).all()
    assert check.speed_mask(UNCHANGED, UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool)).all()


def test_a_later_mask_of_another_width_is_refused():
    """The column masks read each later mask as its column's words: one of another width is refused by name."""
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [dict(at=(-25_000.0, 1_000.0, 460.0), track=90.0, gs=75.0)])
    with pytest.raises(ValueError, match="later speed mask"):
        check.heading_mask(UNCHANGED, 900.0, np.ones(len(HEADINGS), bool), {**LATER, SPEED: LATER[SPEED][:-1]})


def test_in_trail_on_the_final_the_speed_is_restricted_first():
    """Both established on 09, the follower at 80 m/s 5.8 km behind a leader at 65 m/s: staying on the course is lost
    under the speed in force (in trail the heights do not count) and saved by slowing. The follower is established, so
    its order is speed first and the row is held: tier "speed" keeps only the heading
    "unchanged", and after it the speed column masks the speeds that close the gap ("unchanged" 80 m/s among them) and keeps 65 m/s."""
    on_final = InForce(0, False, 0, WORDS.altitude_no_level_off, 3, WORDS.speed_index(80.0))
    gap = 5_800.0
    check = _check((-9_000.0 - gap, 0.0, 60.0 + 0.0524 * (9_000.0 + gap)), on_final,
                   [dict(at=(-9_000.0, 0.0, 60.0 + 0.0524 * 9_000.0), track=90.0, gs=65.0, runway=0, vs=-3.4)],
                   speed_mps=80.0)
    assert check.order == sm.SPEED_FIRST
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)
    permitted = _headings(check, 0.0524 * (9_000.0 + gap))
    assert check.tier == "speed" and check.held and _only_unchanged(permitted)
    speeds = dict(zip(SPEEDS.tolist(), check.speed_mask(UNCHANGED, UNCHANGED, UNCHANGED,
                                                        np.ones(len(SPEEDS), dtype=bool))))
    assert speeds[WORDS.speed_index(65.0)] and not speeds[WORDS.speed_index(80.0)] and not speeds[UNCHANGED]


ON_FINAL = InForce(0, False, 0, WORDS.altitude_no_level_off, 3, WORDS.speed_index(80.0))


def _in_trail(follower_m, gap_m, *, go_around=False, context=CONTEXT, established_only=False):
    """A follower ``follower_m`` before 09's threshold on its glidepath at 80 m/s, established, and a leader ``gap_m``
    ahead on the same final at 65 m/s; the row's check with the runway word "unchanged"."""
    leader = -follower_m + gap_m
    check = _check((-follower_m, 0.0, 60.0 + 0.0524 * follower_m), ON_FINAL,
                   [dict(at=(leader, 0.0, 60.0 - 0.0524 * leader), track=90.0, gs=65.0, runway=0, vs=-3.4,
                         established_only=established_only)],
                   speed_mps=80.0, context=context)
    if go_around:
        own = check.own
        check = sm.RowCheck(context, sm.Own(own.at, own.track_deg, own.ground_speed_mps, own.category, own.runway, True,
                                            own.in_force, own.unspecified_mps), check.partners)
    return check


def test_a_go_around_is_due_inside_the_cutoff_when_the_unchanged_row_is_lost():
    """in trail 4 km behind a slower leader, 8 km before the threshold (inside the cutoff, 9,260 m): the
    unchanged row is lost, so a go-around is due. Outside the cutoff (13 km) with a speed that avoids the loss, or far
    enough apart inside it (8 km apart), or the follower already in a go-around: none is due."""
    assert _due(_in_trail(8_000.0, 4_000.0))
    outside = _in_trail(13_000.0, 5_800.0)
    assert outside.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED) and not _due(outside)
    assert not _due(_in_trail(9_000.0, 8_000.0))
    assert not _due(_in_trail(8_000.0, 4_000.0, go_around=True))


def test_the_cutoff_is_the_faf_when_it_is_closer_than_5_nm():
    """The rule (7110.65BB 5-7-1 b4: the FAF or 5 NM, whichever is closer to the runway): with the FAF 7 km out, the
    lost pair 8 km out (inside 5 NM, outside the FAF) that a speed saves has no go-around due, and 6.5 km out a lost
    pair has."""
    faf_7 = sm.Context(WORDS, GEOMETRY, finals(GEOMETRY, 7_000.0), SEPARATION, sm.Context.times(4.0, sm.HORIZON_S))
    outside = _in_trail(8_000.0, 5_800.0, context=faf_7)
    assert outside.order == sm.SPEED_FIRST and outside.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)
    assert not _due(outside) and _due(_in_trail(6_500.0, 4_000.0, context=faf_7))


def test_the_runway_column_forces_a_due_go_around_where_permitted():
    """The rule (`runway_masks`): a row with a go-around due keeps only "go-around" where the other masks permit it,
    and is not masked (reported as not permitted) where they do not; a row with none due keeps every word."""
    due, free = _in_trail(8_000.0, 4_000.0), _in_trail(9_000.0, 8_000.0)
    width = len(column_words(RUNWAY, WORDS, N))
    permitted = np.ones((3, width), dtype=bool)
    permitted[1, list(column_words(RUNWAY, WORDS, N)).index(RUNWAY_GO_AROUND)] = False
    out, states = _runway([due, due, free], permitted)
    go_around = list(column_words(RUNWAY, WORDS, N)).index(RUNWAY_GO_AROUND)
    assert out[0].sum() == 1 and out[0, go_around] and out[1:].all()
    assert states.tolist() == [sm.GO_AROUND_FORCED, sm.GO_AROUND_NOT_PERMITTED, sm.GO_AROUND_NOT_DUE]


def test_a_recorded_partner_is_answered_for_when_either_is_responsible():
    """A partner established on the final ahead and the aircraft joining it from the side closing in: the joining
    aircraft is responsible; with the roles swapped (the partner joining, the aircraft established) only an ``either``
    partner (a recorded one under stage D's rule) makes the loss count."""
    on_final = InForce(0, False, 0, WORDS.altitude_no_level_off, 3, WORDS.speed_index(70.0))
    joining = dict(at=(-12_000.0, 3_000.0, 700.0), track=180.0, gs=70.0, runway=0)
    own_at = (-12_000.0, 0.0, 60.0 + 0.0524 * 12_000.0)
    plain = _check(own_at, on_final, [joining], speed_mps=70.0)
    either = _check(own_at, on_final, [{**joining, "either": True}], speed_mps=70.0)
    assert not plain.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)
    assert either.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)


# ---- the final (module docstring, THE FINAL)


def _only_unchanged(mask):
    return bool(mask[0]) and not mask[1:].any()


def test_outside_the_cutoff_a_conflict_holds_heading_and_height_and_keeps_the_speeds_that_avoid_it():
    """13 km out (outside the cutoff, inside the FAF), 5.8 km behind a slower leader: the unchanged row is lost and
    slowing to 65 m/s saves it. No go-around is due; the heading, altitude and angle columns permit only "unchanged"
    (the row held, tier "speed"), the speed column keeps 65 m/s and not the 80 m/s in force."""
    check = _in_trail(13_000.0, 5_800.0)
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED) and not _due(check)
    height = 0.0524 * 13_000.0
    assert _only_unchanged(_headings(check, height)) and check.held and check.tier == "speed"
    assert _only_unchanged(check.altitude_mask(UNCHANGED, UNCHANGED, height, np.ones(len(ALTITUDES), bool), LATER))
    assert _only_unchanged(check.angle_mask(UNCHANGED, UNCHANGED, np.ones(len(ANGLES), bool)))
    speeds = dict(zip(SPEEDS.tolist(), check.speed_mask(UNCHANGED, UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool))))
    assert speeds[WORDS.speed_index(65.0)] and not speeds[WORDS.speed_index(80.0)] and not speeds[UNCHANGED]


def test_outside_the_cutoff_the_go_around_is_due_when_no_speed_avoids_the_loss():
    """12 km out, 4 km behind the leader (inside the 3 NM minimum already): no speed saves the row, so the
    go-around is due outside the cutoff too. Inside the cutoff it is due."""
    assert _due(_in_trail(12_000.0, 4_000.0))
    assert _due(_in_trail(8_000.0, 4_000.0))


def test_without_a_conflict_or_in_a_go_around_the_row_is_not_held():
    """No conflict (8 km behind, 13 km out), or the row in a go-around: the row is not held, and its heading column
    keeps more than "unchanged"."""
    for follower, gap, go_around in ((13_000.0, 8_000.0, False), (13_000.0, 5_800.0, True)):
        check = _in_trail(follower, gap, go_around=go_around)
        headings = _headings(check, 0.0524 * follower)
        assert not check.held and headings.sum() > 1


def test_the_runway_column_holds_a_conflict_not_due_to_unchanged_or_go_around():
    """`runway_masks`: the held row (13 km out, a speed saves it) keeps only "unchanged" and "go-around"
    (no sidestep to another runway); the due row only "go-around"; a row without a conflict every word."""
    held, due, free = (_in_trail(f, g) for f, g in ((13_000.0, 5_800.0), (12_000.0, 4_000.0),
                                                                   (13_000.0, 8_000.0)))
    words = list(column_words(RUNWAY, WORDS, N))
    permitted = np.ones((3, len(words)), dtype=bool)
    out, states = _runway([held, due, free], permitted)
    assert states.tolist() == [sm.GO_AROUND_HELD, sm.GO_AROUND_FORCED, sm.GO_AROUND_NOT_DUE]
    assert [words[j] for j in np.flatnonzero(out[0])] == [UNCHANGED, RUNWAY_GO_AROUND]
    assert [words[j] for j in np.flatnonzero(out[1])] == [RUNWAY_GO_AROUND] and out[2].all()


def test_a_go_around_under_the_missed_approach_altitude_is_not_masked():
    """In a go-around 8 km out on the glidepath (419 m above E, under M = 700 m), 4 km behind a slower leader: the
    row is lost, yet no word is masked and the row is not judged (rule 14 holds its heading, its speed is not
    managed). Above M: `test_a_go_around_above_the_missed_approach_altitude_takes_the_heading_first_tiers`."""
    check = _in_trail(8_000.0, 4_000.0, go_around=True)
    assert check.order == sm.HEADING_FIRST and check.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)
    assert _headings(check, 0.0524 * 8_000.0).all() and check.tier is None
    assert check.speed_mask(UNCHANGED, UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool)).all()


def test_a_go_around_above_the_missed_approach_altitude_takes_the_heading_first_tiers():
    """In a go-around 20 km out (1,048 m above E, above M), 6.5 km behind a slower leader on the course (closing under
    3 NM within the horizon): the row is lost, and judged heading first — a heading that turns away is permitted, and
    some heading is masked."""
    check = _in_trail(20_000.0, 6_500.0, go_around=True)
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)
    headings = _headings(check, 0.0524 * 20_000.0)
    assert check.tier == "heading" and headings.any() and not headings.all()


# ---- no safe row on the final (module docstring, THE FINAL)


def test_without_a_conflict_a_final_row_with_no_tier_goes_around():
    """Established 14 km out, 7.5 km behind a slower leader: the unchanged row is not lost, and with every word permitted
    the search finds the tier "speed" — no go-around. With the other masks permitting only the heading "unchanged" and
    the speed 100 m/s (which closes under 3 NM), no tier is found (in trail the heights do not count), so the go-around
    is due instead of nothing masked."""
    check = _in_trail(14_000.0, 7_500.0)
    fast = WORDS.speed_index(100.0)
    assert not check.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED) and check.lost(UNCHANGED, UNCHANGED, UNCHANGED, fast)
    assert not _due(check) and check.tier == "speed"
    boxed = {**LATER, HEADING: HEADINGS == UNCHANGED, SPEED: SPEEDS == fast}
    assert _due(check, boxed) and check.tier == sm.FALLBACK


def test_a_conflict_outside_the_cutoff_that_no_permitted_speed_saves_goes_around():
    """13 km out, 5.8 km behind the leader: a conflict that slowing saves is held, not due; with the other masks
    permitting only the speed 100 m/s, no lawful speed saves it, so the go-around is due."""
    check = _in_trail(13_000.0, 5_800.0)
    assert not _due(check) and check.held
    assert _due(check, {**LATER, SPEED: SPEEDS == WORDS.speed_index(100.0)}) and not check.held


def test_an_established_only_partner_is_answered_for_only_where_both_are_established():
    """The rule (`Partners.established_only`): two aircraft not established closing head-on 3 km apart at one height (both
    responsible), and an aircraft joining a partner established on the final from the side (it alone responsible):
    lost, but not where the partner is ``established_only``. Behind a partner on the same final, both established
    (in trail, the one behind responsible): lost, ``established_only`` or not."""
    level = dict(at=(-22_000.0, 0.0, 960.0), track=270.0, gs=75.0)
    assert not _check((-25_000.0, 0.0, 960.0), LEVEL_900, [{**level, "established_only": True}]).lost(
        UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)
    joining = InForce(0, False, 0, WORDS.altitude_no_level_off, 3, WORDS.speed_index(70.0))
    on_final = dict(at=(-12_000.0, 0.0, 60.0 + 0.0524 * 12_000.0), track=90.0, gs=70.0, runway=0)
    assert not _check((-12_000.0, 3_000.0, 700.0), joining, [{**on_final, "established_only": True}],
                      track_deg=180.0, speed_mps=70.0).lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)
    for established_only in (False, True):
        check = _in_trail(13_000.0, 5_800.0, established_only=established_only)
        assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)


def test_the_cpp_established_is_the_python_definition():
    """The C++ judge's test of established (`_masks_cpp.established_at`) against `vocabulary.established.established_at`
    on random points and tracks around the final of 09, across the FAF, the cone's edge and the 10 NM limit."""
    from vocabulary import _masks_cpp
    from vocabulary.established import established_at

    rng = np.random.default_rng(310)
    e, n = rng.uniform(-25_000.0, 2_000.0, 20_000), rng.uniform(-2_500.0, 2_500.0, 20_000)
    track = rng.uniform(40.0, 140.0, 20_000)
    final, candidate = CONTEXT.finals[0], GEOMETRY.candidates[0]
    python = established_at(final, candidate, e, n, track)
    cpp = _masks_cpp.established_at(final.values(), candidate.course_deg, sm._RULES, e, n, track)
    assert python.any() and not python.all()
    np.testing.assert_array_equal(cpp, python)


def _heading_word(relative_deg):
    return next(int(h) for h in HEADINGS if h != UNCHANGED and WORDS.heading_relative_deg(int(h)) == relative_deg)


def test_the_predicted_path_is_the_exact_integral_of_the_velocity():
    """The commanded aircraft's path (`RowCheck.path`) against the motion written out: a straight line at a constant
    speed; a turn at the largest rate at a constant speed (an arc of radius v / ω); and a turn and a change of speed
    together, against a 1 ms midpoint sum of the same velocity."""
    times = CONTEXT.times_s
    rate, accel = SPEC.turn_rate_max_deg_s, SPEC.speed_accel_max_mps2
    start = (-25_000.0, 0.0, 960.0)
    check = _check(start, LEVEL_900, [dict(at=(20_000.0, 20_000.0, 3_000.0), track=0.0, gs=75.0)])
    e, n, track = check.path(UNCHANGED, WORDS.speed_index(75.0))
    np.testing.assert_allclose(e, start[0] + 75.0 * times, rtol=0, atol=1e-9)
    np.testing.assert_allclose(n, 0.0, atol=1e-9)

    e, n, track = check.path(_heading_word(90.0), WORDS.speed_index(75.0))   # to 180°, right, done at 90 / ω s
    theta = np.radians(90.0 + np.minimum(rate * times, 90.0))
    arc = np.minimum(times, 90.0 / rate)
    radius = 75.0 / np.radians(rate)
    expected_e = start[0] + radius * np.sin(np.radians(rate * arc))           # from east, turning right
    expected_n = radius * (np.cos(np.radians(rate * arc)) - 1.0)
    after = times > 90.0 / rate
    expected_e[after] = start[0] + radius
    expected_n[after] = -radius - 75.0 * (times[after] - 90.0 / rate)
    np.testing.assert_allclose(np.degrees(theta), track, atol=1e-9)
    np.testing.assert_allclose(e, expected_e, rtol=0, atol=1e-6)
    np.testing.assert_allclose(n, expected_n, rtol=0, atol=1e-6)

    target = 60.0                                                             # slowing during a left turn of 45°
    e, n, _ = check.path(_heading_word(-45.0), WORDS.speed_index(target))
    dt = 1e-3
    u = np.arange(0.0, times[-1], dt) + dt / 2
    speed = np.where(u < (75.0 - target) / accel, 75.0 - accel * u, target)
    heading = np.radians(90.0 - np.minimum(rate * u, 45.0))
    run_e = np.concatenate(([0.0], np.cumsum(speed * np.sin(heading) * dt)))
    run_n = np.concatenate(([0.0], np.cumsum(speed * np.cos(heading) * dt)))
    at = np.rint(times / dt).astype(int)
    np.testing.assert_allclose(e, start[0] + run_e[at], rtol=0, atol=1e-3)
    np.testing.assert_allclose(n, run_n[at], rtol=0, atol=1e-3)


def test_the_other_aircraft_fly_straight_and_leave_at_their_threshold():
    """`predict_partners`: an aircraft 3 km before 09's threshold on its course at 70 m/s slowing to 60 m/s is on the
    approach clock at the threshold's position less its distance before it, established while before it, and leaves
    the scene at its first judged time past the threshold (marked crossed there); in a go-around it never leaves and is
    never established; without a runway it has no place on the clock."""
    times, accel = CONTEXT.times_s, SPEC.speed_accel_max_mps2
    at = np.array([[-3_000.0, 0.0, 300.0]] * 3)
    partners = sm.predict_partners(CONTEXT, at, np.full(3, 90.0), np.full(3, 70.0), np.zeros(3), np.full(3, 60.0),
                                   np.array([0, 0, -1]), np.array([False, True, False]), ["F"] * 3, np.zeros(3, bool),
                                   np.zeros(3, bool))
    ramp = (70.0 - 60.0) / accel
    run = np.where(times < ramp, 70.0 * times - 0.5 * accel * times ** 2, 70.0 * ramp - 0.5 * accel * ramp ** 2
                   + 60.0 * (times - ramp))
    before = 3_000.0 - run
    clock = SEPARATION.threshold_clock_m("09")
    predicted = partners.predicted
    np.testing.assert_allclose(predicted.along_m[0], clock - before, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(predicted.present[0], before > 0.0)
    np.testing.assert_array_equal(predicted.crossed[0], np.arange(len(times)) == np.argmin(before > 0.0))
    assert predicted.established[0][before > 0.0].all() and not predicted.established[1].any()
    assert predicted.present[1].all() and predicted.present[2].all() and np.isnan(predicted.along_m[2]).all()


def test_partners_taken_from_a_window_predicted_once_are_those_predicted_alone():
    """`Partners.take` (the window loop predicts a window's aircraft once a tick): the aircraft taken, in the order
    taken, are predicted as when they are predicted alone, with the ``either`` and ``established_only`` given; a place outside
    is refused."""
    at = np.array([[-3_000.0, 0.0, 300.0], [-9_000.0, 400.0, 700.0], [2_000.0, -3_000.0, 900.0]])
    fields = (np.array([90.0, 80.0, 0.0]), np.array([70.0, 80.0, 90.0]), np.array([0.0, -3.0, 0.0]),
              np.array([60.0, np.nan, np.nan]), np.array([0, 0, -1]), np.array([False, False, True]), ["F", "D", None])
    whole = sm.predict_partners(CONTEXT, at, *fields, np.zeros(3, bool), np.zeros(3, bool))
    index = [2, 0]
    alone = sm.predict_partners(CONTEXT, at[index], *(f[index] for f in fields[:-1]), [fields[-1][i] for i in index],
                                np.array([True, False]), np.array([False, True]))
    taken = whole.take(index, np.array([True, False]), np.array([False, True]))
    assert ((taken.runway, taken.category, taken.either, taken.established_only)
            == (alone.runway, alone.category, alone.either, alone.established_only))
    for name in ("along_m", "established", "present", "crossed"):
        np.testing.assert_array_equal(getattr(taken.predicted, name), getattr(alone.predicted, name))
    with pytest.raises(IndexError):
        whole.take([3], np.array([False]), np.array([False]))


def test_the_horizon_is_whole_steps():
    assert sm.Context.times(4.0, 96.0)[[0, -1]].tolist() == [4.0, 96.0]
    with pytest.raises(ValueError, match="whole number"):
        sm.Context.times(4.0, 90.0)
