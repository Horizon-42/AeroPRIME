"""The separation mask (`vocabulary.masks.separation`): its tiers on constructed scenes at the fixture airport, the
masks of the later columns, and the judge's rules it shares (`pair_case`: the contract `ifr-arrivals`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from traffic_scene.judge_rules import IFR_ARRIVALS
from traffic_scene.separation import IN_TRAIL, RADAR_OR_VERTICAL
from traffic_windows.runways import airport_separation
from vocabulary.masks import separation as sm
from vocabulary.masks.motion import Motion
from vocabulary.grammar import NO_REACH, InForce, column_words
from vocabulary.words import ALTITUDE, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words
from ts_transformer.tests.post_support import airport, finals
from ts_transformer.tests.support import SEPARATION_MASK_REDESIGN, instruction_spec

SPEC = instruction_spec()
WORDS = Words(SPEC)
GEOMETRY = airport()                      # runway 09 (course 90°, threshold at the origin), elevation 60 m
SEPARATION = airport_separation(GEOMETRY)
CONTEXT = sm.Context(WORDS, GEOMETRY, finals(GEOMETRY, 14_000.0), SEPARATION, sm.Context.times(4.0, sm.HORIZON_S))
#: every aircraft's motion unless a test gives another: the vocabulary's measured values
MOTION = Motion.measured(SPEC)
N = len(GEOMETRY.candidates)
HEADINGS, ALTITUDES = column_words(HEADING, WORDS, N), column_words(ALTITUDE, WORDS, N)
SPEEDS = column_words(SPEED, WORDS, N)
LATER = {c: np.ones(len(column_words(c, WORDS, N)), dtype=bool) for c in (HEADING, ALTITUDE, SPEED)}


def _level(height_m):
    """The level class of the level nearest ``height_m`` above E."""
    return WORDS.level_class(WORDS.altitude_index(height_m))


def _reach(own_at, speed_mps):
    """The heights above E (60 m) one 4 s step reaches from ``own_at`` in level flight at ``speed_mps``, and the angles
    of the angle classes (`vocabulary.grammar.Reach`): with no floor or ceiling, every angle one step turns to."""
    from executor.params import LATER_SETTINGS
    from vocabulary.reach import angle_interval_deg, reach_m

    height, a, angles = float(own_at[2]) - 60.0, LATER_SETTINGS["normal_accel_max_mps2"], SPEC.flyable_angles_deg()
    lower, upper = reach_m(height, speed_mps, 0.0, 4.0, a, angles)
    return lower, upper, *angle_interval_deg(height, speed_mps, 0.0, 4.0, a, angles, (math.nan, math.nan))


def _check(own_at, in_force, partners, *, track_deg=90.0, speed_mps=75.0, context=CONTEXT, motion=MOTION, air=None):
    """The row's check of an aircraft at ``own_at`` (e, n, MSL) on ``track_deg`` at ``speed_mps``, runway 09 in force,
    against ``partners`` (each a dict: at, track, gs and optionally vs, target, runway, cat, either,
    established_only; a departure's departure, since_liftoff and roll, where the commanded aircraft was at its roll
    start) at ``context``; the altitude targets it may say: those one 4 s step reaches (`_reach`)."""
    count = len(partners)
    partners_at = sm.predict_partners(
        context, np.array([p["at"] for p in partners], dtype=float).reshape(count, 3),
        np.array([p["track"] for p in partners], dtype=float), np.array([p["gs"] for p in partners], dtype=float),
        np.array([p.get("vs", 0.0) for p in partners]), np.array([p.get("target", np.nan) for p in partners]),
        np.array([p.get("accel", MOTION.accel_mps2) for p in partners]), np.array([p.get("runway", -1) for p in partners]), np.zeros(count, dtype=bool),
        [p.get("cat", "F") for p in partners], np.array([p.get("either", False) for p in partners]),
        np.array([p.get("established_only", False) for p in partners]), [p.get("departure") for p in partners],
        np.array([p.get("since_liftoff", np.nan) for p in partners]))
    if any("roll" in p for p in partners):  # where the commanded aircraft was at a departure's roll start
        partners_at = partners_at.take(range(count), np.array(partners_at.either), np.array(partners_at.established_only),
                                       [p.get("roll") for p in partners])
    own = sm.Own(np.array(own_at, dtype=float), track_deg, speed_mps, "F", 0, False, in_force, motion, air,
                 _reach(own_at, speed_mps))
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
    later = {c: np.tile(LATER[c], (len(checks), 1)) for c in (HEADING, ALTITUDE, SPEED)}
    heights = np.array([float(c.own.at[2]) - 60.0 for c in checks])
    return sm.runway_masks(checks, list(range(len(checks))), permitted, later, heights)


LEVEL_900 = InForce(0, False, 0, _level(900.0), WORDS.speed_index(75.0), 0)


def test_the_pair_case_is_the_judges():
    """`pair_case`: in trail on one final the one behind answers and the heights do not count; not both established,
    the joining one answers and they do; neither established, both answer."""
    trail = sm.pair_case(SEPARATION, IFR_ARRIVALS, "09", "09", True, True, False, "F", "F")
    assert trail.kind == IN_TRAIL and not trail.vertical and trail.responsible == (0,)
    joining = sm.pair_case(SEPARATION, IFR_ARRIVALS, "09", "09", False, True, False, "F", "F")
    assert joining.kind == RADAR_OR_VERTICAL and joining.vertical and joining.responsible == (0,)
    assert sm.pair_case(SEPARATION, IFR_ARRIVALS, "09", None, False, False, True, "F", None).responsible == (0, 1)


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
    assert near.lost(UNCHANGED, UNCHANGED, UNCHANGED)


def test_tier_1_masks_no_heading_when_the_heights_keep_separation_and_the_later_columns_mask_the_descent_into_it():
    """A partner 1 km beside on the same track, 500 m below, the aircraft level: every heading is safe (tier 1, nothing
    masked); a level far below (300 m: under step targets the height at the next step, past the partner's height band)
    is masked, a level held is not."""
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [dict(at=(-25_000.0, 1_000.0, 460.0), track=90.0, gs=75.0)])
    assert _headings(check, 900.0).all() and check.tier == "heading" and check.order == sm.HEADING_FIRST
    low, here = _level(300.0), _level(900.0)
    altitudes = check.altitude_mask(UNCHANGED, UNCHANGED, 900.0, np.isin(ALTITUDES, (UNCHANGED, low)), LATER)
    assert not altitudes[list(ALTITUDES).index(low)] and altitudes[list(ALTITUDES).index(UNCHANGED)]
    assert check.lost(UNCHANGED, low, UNCHANGED) and not check.lost(UNCHANGED, here, UNCHANGED)


def test_tier_2_when_no_heading_but_a_level_off_avoids_the_loss():
    """Climbing toward a partner 320 m above, head-on 3 km: every heading under the words in force is lost; levelling
    off at the present height is not (tier 2), so the headings stay permitted and the altitude column keeps the level
    off."""
    climbing = InForce(0, False, 0, _level(1_500.0), WORDS.speed_index(75.0), 0)
    check = _check((-25_000.0, 0.0, 960.0), climbing, [dict(at=(-22_000.0, 0.0, 1_280.0), track=270.0, gs=75.0)])
    assert _headings(check, 900.0).all() and check.tier == "heading-vertical"
    here = _level(900.0)
    assert not check.lost(UNCHANGED, here, UNCHANGED)
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED)


@SEPARATION_MASK_REDESIGN
def test_heading_first_tier_3_when_only_slowing_and_the_heights_avoid_the_loss():
    """Level behind a slower partner on the same track at the same height, 5.7 km: no heading and no altitude under the
    speed in force avoids the loss, slowing does (tier "heading-vertical-speed")."""
    level = InForce(0, False, 0, _level(900.0), WORDS.speed_index(80.0), 0)
    check = _check((-30_000.0, 0.0, 960.0), level, [dict(at=(-24_300.0, 0.0, 960.0), track=90.0, gs=60.0)],
                   speed_mps=80.0)
    assert check.order == sm.HEADING_FIRST
    assert _headings(check, 900.0).any() and check.tier == "heading-vertical-speed"


def test_established_in_a_conflict_that_no_speed_avoids_goes_around():
    """an established aircraft 12 km out (outside the cutoff) and a partner crossing at 60° 320 m below: no speed
    under the heights in force avoids the loss, so the go-around is due and the heading column masks nothing (no
    tier; the vertical is not freed on the final)."""
    descending = InForce(0, False, 0, _level(0.0524 * 12_000.0), WORDS.speed_index(70.0), 0)   # its height's level
    height = 60.0 + 0.0524 * 12_000.0
    check = _check((-12_000.0, 0.0, height), descending,
                   [dict(at=(-9_500.0, 300.0, height - 320.0), track=60.0, gs=60.0, either=True)], speed_mps=70.0)
    assert check.order == sm.SPEED_FIRST and _due(check)
    assert _headings(check, height - 60.0).all() and check.tier == sm.FALLBACK


@SEPARATION_MASK_REDESIGN
def test_no_tier_masks_nothing():
    """Head-on at 5.8 km and the same height: separation is lost within one step whatever is said, so nothing is
    masked (`FALLBACK`)."""
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [dict(at=(-19_200.0, 0.0, 960.0), track=270.0, gs=75.0)])
    assert _headings(check, 900.0).all() and check.tier == sm.FALLBACK
    assert check.speed_mask(UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool)).all()


def test_without_other_aircraft_nothing_is_judged():
    """No other aircraft: every word of every column is permitted and the row has no tier (nothing counted)."""
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, [])
    assert _headings(check, 900.0).all() and check.tier is None
    assert check.altitude_mask(UNCHANGED, UNCHANGED, 900.0, np.ones(len(ALTITUDES), bool), LATER).all()
    assert check.speed_mask(UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool)).all()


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
    gap = 5_800.0
    on_final = InForce(0, False, 0, _level(0.0524 * (9_000.0 + gap)), WORDS.speed_index(80.0), 0)
    check = _check((-9_000.0 - gap, 0.0, 60.0 + 0.0524 * (9_000.0 + gap)), on_final,
                   [dict(at=(-9_000.0, 0.0, 60.0 + 0.0524 * 9_000.0), track=90.0, gs=65.0, runway=0, vs=-3.4)],
                   speed_mps=80.0)
    assert check.order == sm.SPEED_FIRST
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED)
    permitted = _headings(check, 0.0524 * (9_000.0 + gap))
    assert check.tier == "speed" and check.held and _only_unchanged(permitted)
    speeds = dict(zip(SPEEDS.tolist(), check.speed_mask(UNCHANGED, UNCHANGED,
                                                        np.ones(len(SPEEDS), dtype=bool))))
    assert speeds[WORDS.speed_index(65.0)] and not speeds[WORDS.speed_index(80.0)] and not speeds[UNCHANGED]


#: Established on 09 at 80 m/s (in trail on the final the heights do not count: any level).
ON_FINAL = InForce(0, False, 0, _level(500.0), WORDS.speed_index(80.0), 0)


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
                                            own.in_force, own.motion, own.air, own.heights), check.partners)
    return check


@SEPARATION_MASK_REDESIGN
def test_a_go_around_is_due_inside_the_cutoff_when_the_unchanged_row_is_lost():
    """in trail 4 km behind a slower leader, 8 km before the threshold (inside the cutoff, 9,260 m): the
    unchanged row is lost, so a go-around is due. Outside the cutoff (13 km) with a speed that avoids the loss, or far
    enough apart inside it (8 km apart), or the follower already in a go-around: none is due."""
    assert _due(_in_trail(8_000.0, 4_000.0))
    outside = _in_trail(13_000.0, 5_800.0)
    assert outside.lost(UNCHANGED, UNCHANGED, UNCHANGED) and not _due(outside)
    assert not _due(_in_trail(9_000.0, 8_000.0))
    assert not _due(_in_trail(8_000.0, 4_000.0, go_around=True))


def test_the_cutoff_is_the_faf_when_it_is_closer_than_5_nm():
    """The rule (7110.65BB 5-7-1 b4: the FAF or 5 NM, whichever is closer to the runway): with the FAF 7 km out, the
    lost pair 8 km out (inside 5 NM, outside the FAF) that a speed saves has no go-around due, and 6.5 km out a lost
    pair has."""
    faf_7 = sm.Context(WORDS, GEOMETRY, finals(GEOMETRY, 7_000.0), SEPARATION, sm.Context.times(4.0, sm.HORIZON_S))
    outside = _in_trail(8_000.0, 5_800.0, context=faf_7)
    assert outside.order == sm.SPEED_FIRST and outside.lost(UNCHANGED, UNCHANGED, UNCHANGED)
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
    on_final = InForce(0, False, 0, _level(0.0524 * 12_000.0), WORDS.speed_index(70.0), 0)
    joining = dict(at=(-12_000.0, 3_000.0, 700.0), track=180.0, gs=70.0, runway=0)
    own_at = (-12_000.0, 0.0, 60.0 + 0.0524 * 12_000.0)
    plain = _check(own_at, on_final, [joining], speed_mps=70.0)
    either = _check(own_at, on_final, [{**joining, "either": True}], speed_mps=70.0)
    assert not plain.lost(UNCHANGED, UNCHANGED, UNCHANGED)
    assert either.lost(UNCHANGED, UNCHANGED, UNCHANGED)


# ---- the final (module docstring, THE FINAL)


def _only_unchanged(mask):
    return bool(mask[0]) and not mask[1:].any()


@SEPARATION_MASK_REDESIGN
def test_outside_the_cutoff_a_conflict_holds_heading_and_height_and_keeps_the_speeds_that_avoid_it():
    """13 km out (outside the cutoff, inside the FAF), 5.8 km behind a slower leader: the unchanged row is lost and
    slowing to 65 m/s saves it. No go-around is due; the heading and altitude columns permit only "unchanged"
    (the row held, tier "speed"), the speed column keeps 65 m/s and not the 80 m/s in force."""
    check = _in_trail(13_000.0, 5_800.0)
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED) and not _due(check)
    height = 0.0524 * 13_000.0
    assert _only_unchanged(_headings(check, height)) and check.held and check.tier == "speed"
    assert _only_unchanged(check.altitude_mask(UNCHANGED, UNCHANGED, height, np.ones(len(ALTITUDES), bool), LATER))
    speeds = dict(zip(SPEEDS.tolist(), check.speed_mask(UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool))))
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


@SEPARATION_MASK_REDESIGN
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
    assert check.order == sm.HEADING_FIRST and check.lost(UNCHANGED, UNCHANGED, UNCHANGED)
    assert _headings(check, 0.0524 * 8_000.0).all() and check.tier is None
    assert check.speed_mask(UNCHANGED, UNCHANGED, np.ones(len(SPEEDS), bool)).all()


@SEPARATION_MASK_REDESIGN
def test_a_go_around_above_the_missed_approach_altitude_takes_the_heading_first_tiers():
    """In a go-around 20 km out (1,048 m above E, above M), 6.5 km behind a slower leader on the course (closing under
    3 NM within the horizon): the row is lost, and judged heading first — a heading that turns away is permitted, and
    some heading is masked."""
    check = _in_trail(20_000.0, 6_500.0, go_around=True)
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED)
    headings = _headings(check, 0.0524 * 20_000.0)
    assert check.tier == "heading" and headings.any() and not headings.all()


# ---- no safe row on the final (module docstring, THE FINAL)


@SEPARATION_MASK_REDESIGN
def test_without_a_conflict_a_final_row_with_no_tier_goes_around():
    """Established 14 km out, 7.5 km behind a slower leader: the unchanged row is not lost, and with every word permitted
    the search finds the tier "speed" — no go-around. With the other masks permitting only the heading "unchanged" and
    the speed 100 m/s (which closes under 3 NM), no tier is found (in trail the heights do not count), so the go-around
    is due instead of nothing masked."""
    check = _in_trail(14_000.0, 7_500.0)
    fast = WORDS.speed_index(100.0)
    assert not check.lost(UNCHANGED, UNCHANGED, UNCHANGED) and check.lost(UNCHANGED, UNCHANGED, fast)
    assert not _due(check) and check.tier == "speed"
    boxed = {**LATER, HEADING: HEADINGS == UNCHANGED, SPEED: SPEEDS == fast}
    assert _due(check, boxed) and check.tier == sm.FALLBACK


@SEPARATION_MASK_REDESIGN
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
        UNCHANGED, UNCHANGED, UNCHANGED)
    joining = InForce(0, False, 0, _level(640.0), WORDS.speed_index(70.0), 0)
    on_final = dict(at=(-12_000.0, 0.0, 60.0 + 0.0524 * 12_000.0), track=90.0, gs=70.0, runway=0)
    assert not _check((-12_000.0, 3_000.0, 700.0), joining, [{**on_final, "established_only": True}],
                      track_deg=180.0, speed_mps=70.0).lost(UNCHANGED, UNCHANGED, UNCHANGED)
    for established_only in (False, True):
        check = _in_trail(13_000.0, 5_800.0, established_only=established_only)
        assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED)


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


def test_the_prediction_reads_the_motion_it_is_given():
    """The mask is bound to no executor (the user, 2026-11-19): it predicts each aircraft by its own `Motion` (a
    randomized executor's flights differ, `executor.variation`). With a turn rate
    of 3°/s and a 30° bank, an aircraft at 75 m/s turns at 3°/s (g tan 30° / V is 4.3°/s there), one at 150 m/s at the
    bank's 2.2°/s; its speed moves at the motion's rate."""
    from aerodynamic_model.common import GRAVITY_MPS2

    motion = Motion(3.0, 30.0, 0.61)
    times = CONTEXT.times_s
    far = [dict(at=(20_000.0, 20_000.0, 3_000.0), track=0.0, gs=75.0)]
    for speed in (75.0, 150.0):
        rate = min(3.0, np.degrees(GRAVITY_MPS2 * np.tan(np.radians(30.0)) / speed))
        assert motion.turn_rate_at_deg_s(speed) == pytest.approx(rate)
        check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, far, speed_mps=speed, motion=motion)
        _, _, track = check.path(_heading_word(90.0), WORDS.speed_index(speed))
        np.testing.assert_allclose(track, 90.0 + np.minimum(rate * times, 90.0), atol=1e-9)
    check = _check((-25_000.0, 0.0, 960.0), LEVEL_900, far, motion=motion)
    e, _, _ = check.path(UNCHANGED, WORDS.speed_index(60.0))
    ramp = (75.0 - 60.0) / 0.61
    run = np.where(times < ramp, 75.0 * times - 0.305 * times ** 2, 75.0 * ramp - 0.305 * ramp ** 2 + 60.0 * (times - ramp))
    np.testing.assert_allclose(e, -25_000.0 + run, rtol=0, atol=1e-6)


def test_the_other_aircraft_fly_straight_and_leave_at_their_threshold():
    """`predict_partners`: an aircraft 3 km before 09's threshold on its course at 70 m/s slowing to 60 m/s is on the
    approach clock at the threshold's position less its distance before it, established while before it, and leaves
    the scene at its first judged time past the threshold (marked crossed there); in a go-around it never leaves and is
    never established; without a runway it has no place on the clock."""
    times, accel = CONTEXT.times_s, SPEC.speed_accel_max_mps2
    at = np.array([[-3_000.0, 0.0, 300.0]] * 3)
    partners = sm.predict_partners(CONTEXT, at, np.full(3, 90.0), np.full(3, 70.0), np.zeros(3), np.full(3, 60.0),
                                   np.full(3, accel), np.array([0, 0, -1]), np.array([False, True, False]), ["F"] * 3,
                                   np.zeros(3, bool), np.zeros(3, bool), [None] * 3, np.full(3, np.nan))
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
              np.array([60.0, np.nan, np.nan]), np.array([0.61, 0.5, 0.43]), np.array([0, 0, -1]), np.array([False, False, True]), ["F", "D", None])
    departing, since = [None, None, "09L"], np.array([np.nan, np.nan, 12.0])
    whole = sm.predict_partners(CONTEXT, at, *fields, np.zeros(3, bool), np.zeros(3, bool), departing, since)
    index = [2, 0]
    alone = sm.predict_partners(CONTEXT, at[index], *(f[index] for f in fields[:-1]), [fields[-1][i] for i in index],
                                np.array([True, False]), np.array([False, True]), [departing[i] for i in index],
                                since[index])
    taken = whole.take(index, np.array([True, False]), np.array([False, True]), [(-5_000.0, 0.0), None])
    assert ((taken.runway, taken.category, taken.either, taken.established_only, taken.departure_runway,
             taken.track_deg) == (alone.runway, alone.category, alone.either, alone.established_only,
                                  alone.departure_runway, alone.track_deg))
    assert taken.since_liftoff_s[0] == 12.0 and np.isnan(taken.since_liftoff_s[1])
    assert taken.own_at_roll == ((-5_000.0, 0.0), None) and alone.own_at_roll == (None, None)
    for name in ("e_m", "n_m", "along_m", "established", "present", "crossed"):
        np.testing.assert_array_equal(getattr(taken.predicted, name), getattr(alone.predicted, name))
    with pytest.raises(IndexError):
        whole.take([3], np.array([False]), np.array([False]), [None])


def test_the_horizon_is_whole_steps():
    assert sm.Context.times(4.0, 96.0)[[0, -1]].tolist() == [4.0, 96.0]
    with pytest.raises(ValueError, match="whole number"):
        sm.Context.times(4.0, 90.0)


def test_each_other_aircraft_ramps_at_its_own_rate():
    """`predict_partners`: two aircraft alike but for their speed change rates (a randomized executor's flights
    differ) slow to their target each at its own rate."""
    times = CONTEXT.times_s
    at = np.array([[-20_000.0, 0.0, 900.0]] * 2)
    partners = sm.predict_partners(CONTEXT, at, np.full(2, 90.0), np.full(2, 80.0), np.zeros(2), np.full(2, 60.0),
                                   np.array([0.61, 0.3]), np.array([0, 0]), np.zeros(2, bool), ["F"] * 2,
                                   np.zeros(2, bool), np.zeros(2, bool), [None] * 2, np.full(2, np.nan))
    for j, accel in enumerate((0.61, 0.3)):
        ramp = (80.0 - 60.0) / accel
        run = np.where(times < ramp, 80.0 * times - 0.5 * accel * times ** 2,
                       80.0 * ramp - 0.5 * accel * ramp ** 2 + 60.0 * (times - ramp))
        np.testing.assert_allclose(partners.predicted.along_m[j] - partners.predicted.along_m[j][0],
                                   run - run[0], rtol=0, atol=1e-9)


def test_w6_under_air_the_path_is_the_air_s_plus_the_wind_and_a_speed_word_its_true_airspeed():
    """W6 (design `docs/wind_air_referenced_words.md`): under an air-referenced vocabulary the commanded aircraft flies
    its heading word at its true airspeed, in the wind held over the horizon; its air velocity is its ground velocity
    less the wind. In a calm the path and the masks are the ground reading's; in a wind the path is the calm one at the
    same air velocity moved by the wind times the time — with the bank's turn rate read at the airspeed — its track the
    ground velocity's direction; a speed word (indicated) is flown at its true airspeed at the height."""
    times = CONTEXT.times_s
    start = (-25_000.0, 0.0, 960.0)
    far = [dict(at=(20_000.0, 20_000.0, 3_000.0), track=0.0, gs=75.0)]
    banked = Motion(turn_rate_deg_s=3.5, bank_max_deg=15.0, accel_mps2=2.5)   # g tan 15° / 75 m/s ≈ 2.0°/s: binds
    assert banked.bank_turn_deg_m_s2 / 75.0 < banked.turn_rate_deg_s
    ground = _check(start, LEVEL_900, far, motion=banked)
    calm = _check(start, LEVEL_900, far, motion=banked, air=(0.0, 0.0, 1.0))
    words = [(UNCHANGED, WORDS.speed_index(75.0)), (_heading_word(90.0), WORDS.speed_index(75.0)),
             (_heading_word(-45.0), WORDS.speed_index(60.0))]
    for h, v in words:
        for a, b in zip(calm.path(h, v), ground.path(h, v)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(_headings(calm, 900.0), _headings(ground, 900.0))

    # heading 090° at 75 m/s true airspeed in a wind to the north at 30 m/s: track atan2(75, 30), ground speed
    # |(75, 30)| = 80.8 m/s (the bank's turn rate at the ground speed would be 7 % slower)
    wind_n = 30.0
    blown = _check(start, LEVEL_900, far, track_deg=float(np.degrees(np.arctan2(75.0, wind_n))),
                   speed_mps=float(np.hypot(75.0, wind_n)), motion=banked, air=(0.0, wind_n, 1.0))
    for h, v in words:
        e, n, _ = blown.path(h, v)
        e0, n0, _ = calm.path(h, v)
        np.testing.assert_allclose(e, e0, rtol=0, atol=1e-6)
        np.testing.assert_allclose(n, n0 + wind_n * times, rtol=0, atol=1e-6)
    _, _, track = blown.path(UNCHANGED, WORDS.speed_index(75.0))
    np.testing.assert_allclose(track, np.degrees(np.arctan2(75.0, wind_n)), atol=1e-9)

    # an indicated 60 m/s flown at 1.2 × 60 m/s true: straight, after the change of speed
    fast = _check(start, LEVEL_900, far, air=(0.0, 0.0, 1.2))
    e, _, _ = fast.path(UNCHANGED, WORDS.speed_index(60.0))
    np.testing.assert_allclose((e[-1] - e[-2]) / (times[-1] - times[-2]), 72.0, rtol=0, atol=1e-9)


def test_w6_under_air_the_run_is_over_the_ground_with_the_tailwind():
    """W6: the answer runs the air's distance plus the present along-track wind. Heading 090° at 75 m/s true airspeed in
    a 10 m/s tailwind, its speed word 75 (indicated, at a true per indicated of 1), is judged as the ground reading's
    aircraft at 85 m/s with the speed word 85: the same heading words lost, which differ from those at 75 m/s."""
    # a leader 6.1 km ahead at one height, 75 m/s: at 85 m/s the aircraft closes inside 3 NM within the horizon
    ahead = [dict(at=(-18_900.0, 0.0, 960.0), track=90.0, gs=75.0)]
    in_force = lambda v: InForce(0, False, 0, _level(900.0), WORDS.speed_index(v), 0)   # noqa: E731
    start = (-25_000.0, 0.0, 960.0)

    def headings(check):    # each heading word, height and speed unchanged: whether the row is lost
        return np.array([check.lost(int(h), UNCHANGED, UNCHANGED) for h in HEADINGS])

    tail = _check(start, in_force(75.0), ahead, speed_mps=85.0, air=(10.0, 0.0, 1.0))
    ground_85 = _check(start, in_force(85.0), ahead, speed_mps=85.0)
    ground_75 = _check(start, in_force(75.0), ahead, speed_mps=75.0)
    np.testing.assert_array_equal(headings(tail), headings(ground_85))
    assert headings(ground_85).any() and not np.array_equal(headings(ground_85), headings(ground_75))


def test_w6_under_air_the_reach_adds_the_wind_s_speed():
    """W6: the reach (`RowJudge::of`) bounds the ground speed, the largest airspeed plus the wind's speed: a partner
    head-on just beyond the calm reach is judged in a 40 m/s wind."""
    start = (-25_000.0, 0.0, 960.0)

    def judged(ahead_m, wind_e):
        partner = [dict(at=(start[0] + ahead_m, 0.0, 960.0), track=270.0, gs=0.0)]
        return _check(start, LEVEL_900, partner, speed_mps=75.0 + wind_e, air=(wind_e, 0.0, 1.0))._judge.judged

    calm_reach = next(d for d in np.arange(60_000.0, 0.0, -250.0) if judged(d, 0.0))   # the farthest judged in a calm
    beyond = calm_reach + 1_000.0
    assert judged(beyond, 0.0) == 0 and judged(beyond, 40.0) == 1


# ---- rule 104: the mask under the campaign's judge contract (design judge_rules.md §6, §8) ---------------------------

def _crossing_airport():
    """The fixture airport's runway 09 (candidate 0) and a runway "36" crossing its approach: its threshold 2,000 m
    before 09's and 1,500 m south of its centreline, course 360°, so the two paths cross 2,000 m before 09's threshold
    and 1,500 m past 36's."""
    from vocabulary.airport import AirportGeometry
    from ts_transformer.tests.support import (INSTRUCTION_AIRPORT_ELEVATION_M, TEST_VERTICAL_PATH, no_terrain,
                                              with_evaluation)

    ends = [{"ident": "09", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 90.0},
            {"ident": "36", "threshold_e_m": -2_000.0, "threshold_n_m": -1_500.0, "course_deg": 0.0}]
    return no_terrain(AirportGeometry.from_dict(with_evaluation({
        "code": "KXXX", "reference": {"lat": 35.0, "lon": -78.0, "elevation_m": INSTRUCTION_AIRPORT_ELEVATION_M},
        "candidates": [{**end, "elevation_m": 100.0, "length_m": 3000.0, "vertical_path": TEST_VERTICAL_PATH}
                       for end in ends], "runway_ends": ends})))


CROSSING = _crossing_airport()
CROSSING_FINALS = finals(CROSSING, 14_000.0)
CROSSING_SEPARATION = airport_separation(CROSSING)


def _as_judged(judge) -> sm.Context:
    return sm.Context(WORDS, CROSSING, CROSSING_FINALS, CROSSING_SEPARATION, CONTEXT.times_s, judge=judge,
                      as_judged=True)


def _judge_answers(context, check, own_at, departure, heading, speed, roll) -> bool:
    """Whether the judge (`traffic_windows.judge.traffic`, `step_losses` under ``context.judge``) finds a loss the
    commanded aircraft answers for on the row's predicted path (`RowCheck.path`, its height held) at the judged times
    before its crossing, and, at its crossing, one of the threshold rules on it (§5.1); the departure (a dict: at,
    track, gs, departure, since_liftoff) flies its straight line, its commanded aircraft was at ``roll`` at its roll
    start."""
    from traffic_scene.separation import answers_over_threshold
    from traffic_windows.judge import step_losses, traffic
    from traffic_windows.recorded import AircraftAt
    from vocabulary.airport import relative_to_runway

    e, n, track = check.path(heading, speed)
    times = context.times_s
    past = [relative_to_runway(e[k], n[k], 0.0, 0.0, CROSSING.candidates[0]).before_threshold_m <= 0.0
            for k in range(len(times))]
    over = past.index(True) if True in past else len(times)
    course = np.radians(departure["track"])
    velocity = departure["gs"] * np.array([np.sin(course), np.cos(course), 0.0])
    for k in range(min(over + 1, len(times))):
        heading_now = np.radians(track[k])
        at = np.array([[e[k], n[k], own_at[2]], np.asarray(departure["at"]) + velocity * times[k]])
        before = at - 2.0 * np.array([[75.0 * np.sin(heading_now), 75.0 * np.cos(heading_now), 0.0], velocity])
        aircraft = AircraftAt(keys=("own", "departure"), at=at, before=before, known=np.ones(2, bool),
                              runway_index=np.array([0, -1]), category=("F", "F"),
                              last_step=np.array([k == over, False]), go_around=np.zeros(2, bool),
                              departure_runway=(None, departure["departure"]),
                              since_liftoff_s=np.array([np.nan, departure["since_liftoff"] + times[k]]),
                              kind=("arrival", "departure"), departure_turn_deg=np.full((2, 2), np.nan))
        scene = traffic(aircraft, CROSSING, context.separation, CROSSING_FINALS, 2.0, time_s=1.0e6 + times[k],
                        position_at=lambda key, time_s: roll if key == "own" else None)
        losses = step_losses(scene, aircraft.last_step, context.separation, context.judge)
        if k == over and any(answers_over_threshold(loss, 0) for loss in losses):
            return True
        if k < over and any(0 in loss.responsible for loss in losses):
            return True
    return False


def _rows_against_the_judge(own_at, departure, roll):
    """Every (heading, speed) row, altitude unchanged, under rule 104 with `ifr-departures-v2`: the mask's
    verdict and the judge's (`_judge_answers`)."""
    from traffic_scene.judge_rules import IFR_DEPARTURES_V2

    context = _as_judged(IFR_DEPARTURES_V2)
    check = _check(own_at, LEVEL_900, [{**departure, "roll": roll}], speed_mps=75.0, context=context)
    return {(h, s): (check.lost(h, UNCHANGED, s), _judge_answers(context, check, own_at, departure, h, s,
                                                                          roll))
            for h in HEADINGS.tolist() for s in SPEEDS.tolist()}


def test_rule_104_holds_an_arrival_before_a_crossing_the_preceding_departure_has_not_passed_as_the_judge_does():
    """J8 (3-10-4 a) under rule 104: a departure off 36, airborne, 200 m past its threshold at 20 m/s and 440 m above,
    preceding (the arrival was 9 km out at its roll start): the arrival established on 09, 5.6 km out, stays more than
    2,000 m before its threshold until the departure passes the crossing (1,500 m past 36's) within its minute. The
    mask's verdict on every heading and speed is the judge's on the predicted path; some rows are lost (the present
    speed), some are not (slowing down)."""
    departure = dict(at=(-2_000.0, -1_300.0, 1_400.0), track=0.0, gs=20.0, runway=-1, departure="36",
                     since_liftoff=0.0)
    verdicts = _rows_against_the_judge((-5_600.0, 0.0, 960.0), departure, (-9_000.0, 0.0))
    assert all(mask == judge for mask, judge in verdicts.values())
    assert verdicts[UNCHANGED, UNCHANGED][0] and not verdicts[UNCHANGED, WORDS.speed_index(60.0)][0]


def test_rule_104_holds_a_landing_arrival_to_the_departure_ahead_on_its_runway_as_the_judge_does():
    """J14 (3-10-3 a2) under rule 104, at the arrival's crossing: a departure off 09 just airborne 400 m past the
    threshold is within 6,000 ft of it when the arrival 1.5 km out at 75 m/s crosses, 20 s later, at 50 m/s (1,400 m),
    not at 80 m/s (2,000 m); before the crossing the pair is J5's, the release (no minimum in the mask), and after it
    the arrival has landed (no pair judged). The mask's verdict on every heading and speed is the judge's."""
    for gs, lost in ((50.0, True), (80.0, False)):
        departure = dict(at=(400.0, 0.0, 1_400.0), track=90.0, gs=gs, runway=-1, departure="09", since_liftoff=0.0)
        verdicts = _rows_against_the_judge((-1_500.0, 0.0, 160.0), departure, (-5_000.0, 0.0))
        assert all(mask == judge for mask, judge in verdicts.values())
        assert verdicts[UNCHANGED, UNCHANGED][0] == lost


def test_rule_104_refuses_the_estimated_release_and_rule_102_reads_a_departure_by_the_radar_rule():
    """`Context` under rule 104 refuses `ifr-departures-v1` (J16 reads the ground speed on the path, no table) and
    `ifr-departures-v3` (departures before their lift-off: not built yet); under
    rule 102 (`ifr-arrivals`) a departure has no timed table (`departure_tables`)."""
    from traffic_scene.judge_rules import IFR_DEPARTURES_V1

    with pytest.raises(ValueError, match="J16"):
        _as_judged(IFR_DEPARTURES_V1)
    from traffic_scene.judge_rules import IFR_DEPARTURES_V3
    with pytest.raises(ValueError, match="before their lift-off yet"):         # the user 2026-11-24: not built yet
        _as_judged(IFR_DEPARTURES_V3)
    departure = dict(at=(200.0, 0.0, 1_400.0), track=90.0, gs=50.0, runway=-1, departure="09", since_liftoff=0.0)
    check = _check((-1_500.0, 0.0, 160.0), LEVEL_900, [departure])
    tables = sm.departure_tables(CONTEXT, 0, check.partners)
    assert not tables["timed"].any() and not tables["over_lost"].any()


def test_a_partner_stands_between_a_leader_and_the_commanded_aircraft_by_the_leader_s_runway():
    """`Context.rules_of`'s ``between`` (J13, §2.1): partner m can stand between leader j and the commanded aircraft
    when m's runway is one with j's (here 09 and 09L, 891 m apart, are not one); an aircraft with no runway never."""
    partners = sm.predict_partners(CONTEXT, np.array([[-6_000.0, 0.0, 700.0], [-6_000.0, 891.0, 700.0],
                                                      [-6_000.0, -3_000.0, 700.0]]),
                                   np.full(3, 90.0), np.full(3, 70.0), np.zeros(3), np.full(3, np.nan),
                                   np.full(3, 0.61), np.array([0, 1, -1]), np.zeros(3, bool), ["F"] * 3,
                                   np.zeros(3, bool), np.zeros(3, bool), [None] * 3, np.full(3, np.nan))
    between = CONTEXT.rules_of("09L", "F", partners)[4]
    np.testing.assert_array_equal(between, [[True, False, False], [False, True, False], [False, False, False]])


@SEPARATION_MASK_REDESIGN
def test_rule_104_judges_no_pair_after_the_arrival_s_crossing_the_whole_horizon_does():
    """A departure off 09 at the arrival's height, 400 m past the threshold at 80 m/s (J14 kept at the crossing): under
    rule 104 the row is not lost, as the judge finds (the landed arrival answers only for the threshold rules); the same
    tables judged over the whole horizon (``as_judged`` False, as rule 102 judges) lose it after the crossing, by the
    radar rule."""
    from traffic_scene.judge_rules import IFR_DEPARTURES_V2

    departure = dict(at=(400.0, 0.0, 160.0), track=90.0, gs=80.0, runway=-1, departure="09", since_liftoff=0.0)
    verdicts = _rows_against_the_judge((-1_500.0, 0.0, 160.0), departure, (-5_000.0, 0.0))
    assert verdicts[UNCHANGED, UNCHANGED] == (False, False)
    whole = sm.Context(WORDS, CROSSING, CROSSING_FINALS, CROSSING_SEPARATION, CONTEXT.times_s, judge=IFR_DEPARTURES_V2)
    check = _check((-1_500.0, 0.0, 160.0), LEVEL_900, [{**departure, "roll": (-5_000.0, 0.0)}], context=whole)
    assert check.lost(UNCHANGED, UNCHANGED, UNCHANGED)


def test_under_step_targets_the_height_is_the_level_from_the_first_judged_time():
    """THE PREDICTION under step targets (handover §3 item 7): the level is the height at the next step, so at every
    judged time the height is the level. A partner 1 km beside on the same track, 500 m below: a level at its height
    loses separation, the level held keeps it."""
    spec = instruction_spec()
    words = Words(spec)
    context = sm.Context(words, GEOMETRY, finals(GEOMETRY, 14_000.0), SEPARATION, sm.Context.times(4.0, sm.HORIZON_S))
    in_force = InForce(0, False, 0, words.altitude_index(900.0), words.speed_index(75.0), 0)
    own = sm.Own(np.array((-25_000.0, 0.0, 960.0)), 90.0, 75.0, "F", 0, False, in_force, Motion.measured(spec), None,
                 NO_REACH)
    partner = sm.predict_partners(context, np.array([(-25_000.0, 1_000.0, 460.0)]), np.array([90.0]),
                                  np.array([75.0]), np.zeros(1), np.full(1, np.nan), np.array([MOTION.accel_mps2]),
                                  np.array([-1]), np.zeros(1, dtype=bool), ["F"], np.zeros(1, dtype=bool),
                                  np.zeros(1, dtype=bool), [None], np.full(1, np.nan))
    check = sm.RowCheck(context, own, partner)
    assert check.lost(UNCHANGED, words.altitude_index(400.0), UNCHANGED)
    assert not check.lost(UNCHANGED, words.altitude_index(900.0), UNCHANGED)