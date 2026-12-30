"""Stage C, C3: "established", the separation judge on v4 and the speed-word mask (post-training §3, §8 C3; D92, D279)."""

from __future__ import annotations


import numpy as np
import pytest
from geokit import NM_M

from dataclasses import replace

from final_approach.fas_geometry import course_halfwidth_m
from traffic_scene.final import ESTABLISHED_OUTER_M, OUTSIDE_SCALE
from traffic_scene.separation import RADAR_OR_VERTICAL, IN_TRAIL
from vocabulary.grammar import column_words
from vocabulary.spec import ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M
from vocabulary.words import SPEED, UNCHANGED, Words
from traffic_windows.established import established
from traffic_windows.recorded import Aircraft, AircraftAt
from traffic_windows.runways import airport_separation
from vocabulary import _masks_cpp as cpp
from vocabulary.masks.speed import along_course_speeds, least_gap_check, speed_check, speed_floor_check
from traffic_windows.judge import commanded_loss, joined, traffic
from traffic_windows.motion import motion
from ts_transformer.tests.post_support import FAF_M, airport, finals
from ts_transformer.tests.support import instruction_spec

SPEC = instruction_spec()
WORDS = Words(SPEC)


def _one(key, e, n=0.0, h=600.0, *, track_deg=90.0, speed=75.0, runway=0, known=True, category="F", last=False,
         go_around=False):
    """One aircraft at ``(e, n, h)`` that moved ``speed`` m/s on ``track_deg`` in the 2 s before."""
    angle = np.radians(track_deg)
    before = (e - 2.0 * speed * np.sin(angle), n - 2.0 * speed * np.cos(angle), h + 3.0) if known else (0.0, 0.0, 0.0)
    return Aircraft(key=key, at=(e, n, h), before=before, known=known, runway_index=runway, category=category,
                    last_step=last, go_around=go_around)


def _set(*items):
    return AircraftAt.of(list(items))


def test_established_is_g_false_inside_the_region_or_on_the_course_and_lined_up():
    geometry = airport()
    fin = finals(geometry)
    out = FAF_M + 500.0
    half = OUTSIDE_SCALE * float(course_halfwidth_m(out, fin[0].cone))         # D279: half scale beyond the FAF
    aircraft = _set(_one("in", -5_000.0), _one("beyond_faf", -out), _one("off", -5_000.0, n=2_000.0),
                    _one("turning", -5_000.0, track_deg=90.0 + 21.0), _one("lined", -5_000.0, track_deg=90.0 - 19.0),
                    _one("no_runway", -5_000.0, runway=-1), _one("row0", -5_000.0, known=False),
                    _one("beyond_half", -out, n=half - 5.0), _one("beyond_off", -out, n=half + 5.0),
                    _one("beyond_10nm", -(ESTABLISHED_OUTER_M + 100.0)),
                    _one("beyond_turning", -out, track_deg=90.0 + 21.0))
    got = established(aircraft, geometry, fin, 2.0)
    assert got.tolist() == [True, True, False, False, True, False, False,             # within 20° (TBL 5-9-1)
                            True, False, False, False]                                # on the course to 10 NM (D279)
    in_go_around = replace(aircraft, go_around=np.ones(len(got), dtype=bool))
    assert not established(in_go_around, geometry, fin, 2.0).any()                    # G true


def test_established_reads_one_row_and_is_the_same_for_every_aircraft():
    geometry = airport()
    fin = finals(geometry)
    rng = np.random.default_rng(0)
    items = [_one(f"a{k}", float(rng.uniform(-9_500, 0)), float(rng.uniform(-400, 400)),
                  track_deg=float(rng.uniform(40, 140)), runway=int(rng.integers(0, 2))) for k in range(40)]
    together = established(_set(*items), geometry, fin, 2.0)
    alone = [bool(established(_set(item), geometry, fin, 2.0)[0]) for item in items]
    assert together.tolist() == alone and together.any() and not together.all()
    # the commanded aircraft (first of a joined set) reads the same as a recorded one
    own = _set(items[3])
    both = joined(own, _set(*items[3:5]))
    assert established(both, geometry, fin, 2.0)[0] == together[3]


def test_the_judge_on_v4_makes_the_joining_commanded_aircraft_answer():
    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry)
    leader = _one("leader", -6_000.0, h=500.0)                                  # established on 09
    joiner = _one("me", -7_000.0, n=-3_000.0, h=600.0, track_deg=45.0)           # turning in, not established
    scene = traffic(joined(_set(joiner), _set(leader)), geometry, separation, fin, 2.0)
    assert scene.established.tolist() == [False, True]
    assert scene.runway == ("09", "09")
    assert scene.along_m[1] - scene.along_m[0] == pytest.approx(1_000.0)
    loss = commanded_loss(scene, np.zeros(2, dtype=bool), separation)
    assert loss.kind == RADAR_OR_VERTICAL and loss.responsible == (0,)
    # the same two the other way round: the recorded aircraft joins behind an established commanded one — not ours
    me = _one("me", -6_000.0, h=500.0)
    other = _one("other", -7_000.0, n=-3_000.0, h=600.0, track_deg=45.0)
    scene = traffic(joined(_set(me), _set(other)), geometry, separation, fin, 2.0)
    assert commanded_loss(scene, np.zeros(2, dtype=bool), separation) is None
    # in trail on one final, the aircraft behind answers
    scene = traffic(joined(_set(_one("me", -7_000.0)), _set(_one("lead", -3_000.0, h=300.0))),
                    geometry, separation, fin, 2.0)
    loss = commanded_loss(scene, np.zeros(2, dtype=bool), separation)
    assert loss.kind == IN_TRAIL and loss.responsible == (0,)


def test_the_wake_at_the_threshold_counts_only_when_the_commanded_aircraft_follows():
    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry)
    heavy = _one("heavy", -50.0, h=115.0, category="B", last=True)              # over its threshold now
    me = _one("me", -50.0 - 11.0 * NM_M, h=900.0, category="F")                  # 11 NM behind: B → F needs 5 NM
    scene = traffic(joined(_set(me), _set(heavy)), geometry, separation, fin, 2.0)
    assert scene.established.tolist() == [False, True]                           # 11 NM out: beyond 10 NM (D279)
    assert commanded_loss(scene, np.array([False, True]), separation) is None
    close = _one("me", -50.0 - 4.0 * NM_M, h=500.0, category="F")                # 4 NM behind, inside the FAF
    scene = traffic(joined(_set(close), _set(heavy)), geometry, separation, fin, 2.0)
    assert scene.established.all()
    loss = commanded_loss(scene, np.array([False, True]), separation)
    assert loss is not None and loss.responsible == (0,)


#: A FAF far enough out that an aircraft more than 5 NM from its threshold (where the mask applies) is inside its final,
#: not only on the course outside it (D279).
FAR_FAF_M = 14_000.0


def _speed_scene(me_e, leader_e, *, me_speed=75.0, leader_speed=65.0, me_track=90.0, leader_category="F"):
    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry, FAR_FAF_M)
    aircraft = joined(_set(_one("me", me_e, h=700.0, speed=me_speed, track_deg=me_track)),
                      _set(_one("leader", leader_e, h=400.0, speed=leader_speed, category=leader_category)))
    scene = traffic(aircraft, geometry, separation, fin, 2.0)
    return scene, along_course_speeds(motion(aircraft.at, aircraft.before, aircraft.known, 2.0).ground_speed_mps,
                                      scene), separation


def test_the_speed_mask_masks_the_words_that_close_the_gap():
    scene, speeds, separation = _speed_scene(-12_000.0, -5_000.0)
    assert scene.established.all()
    check = speed_check(scene, speeds, separation, WORDS, len(airport().candidates))
    words_of = column_words(SPEED, WORDS, 2)
    assert check.applies and check.leader == 1 and not check.fallback
    assert check.required_m == pytest.approx(3.0 * NM_M)
    assert check.permitted[list(words_of).index(UNCHANGED)] and check.permitted[-1]          # unchanged, unspecified
    level = [k for k, w in enumerate(words_of) if w not in (UNCHANGED, WORDS.speed_unspecified)]
    fast = max(level, key=lambda k: WORDS.speed_mps(int(words_of[k])))
    slow = min(level, key=lambda k: WORDS.speed_mps(int(words_of[k])))
    assert not check.permitted[fast] and check.permitted[slow]
    assert all(check.permitted[k] == (check.gaps_m[k] >= check.required_m) for k in level)


def test_the_speed_mask_masks_nothing_outside_its_conditions_or_when_every_word_falls_short():
    n = len(airport().candidates)
    every = np.ones(len(column_words(SPEED, WORDS, n)), dtype=bool)
    for scene, speeds, separation in (_speed_scene(-12_000.0, -5_000.0, me_track=150.0),     # not lined up
                                      _speed_scene(-(ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M - 200.0), -2_800.0),
                                      _speed_scene(-12_000.0, -13_000.0)):                  # nobody ahead
        check = speed_check(scene, speeds, separation, WORDS, n)
        assert not check.applies and np.array_equal(check.permitted, every)
    # the aircraft next ahead not established (turning in, 2 km ahead): nothing masked, though an established one is
    # 6 km ahead (the mask reads the aircraft next ahead, §3)
    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry, FAR_FAF_M)
    aircraft = joined(_set(_one("me", -12_000.0, h=700.0)),
                      _set(_one("joiner", -10_000.0, n=-1_500.0, h=650.0, track_deg=50.0), _one("lead", -6_000.0, h=400.0)))
    scene = traffic(aircraft, geometry, separation, fin, 2.0)
    assert scene.established.tolist() == [True, False, True]
    speeds = along_course_speeds(motion(aircraft.at, aircraft.before, aircraft.known, 2.0).ground_speed_mps, scene)
    check = speed_check(scene, speeds, separation, WORDS, n)
    assert not check.applies and np.array_equal(check.permitted, every)
    # a heavy leader 1 km from its threshold, 8.5 km ahead: B → F needs 5 NM (9,260 m) when it crosses (TBL 5-5-2)
    scene, speeds, separation = _speed_scene(-9_500.0, -1_000.0, leader_category="B")
    check = speed_check(scene, speeds, separation, WORDS, n)
    assert check.applies and check.fallback and np.array_equal(check.permitted, every)
    # an established leader not moving toward its threshold (a held recorded position): its crossing is not predicted
    scene, speeds, separation = _speed_scene(-12_000.0, -5_000.0)
    for still in (0.0, -3.0):
        check = speed_check(scene, np.array([speeds[0], still]), separation, WORDS, n)
        assert not check.applies and check.leader == 1 and np.array_equal(check.permitted, every)


def test_the_speed_mask_applies_on_the_course_beyond_the_faf_to_10_nm():
    # D279: the mask reads the judge's "established", so with the FAF at 9,000 m it applies to an aircraft on the course
    # 12 km out (beyond the FAF, within 10 NM), and not to one 19 km out (beyond 10 NM)
    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry)
    n = len(geometry.candidates)
    for me_e, applies in ((-12_000.0, True), (-(ESTABLISHED_OUTER_M + 500.0), False)):
        aircraft = joined(_set(_one("me", me_e, h=700.0)), _set(_one("leader", -5_000.0, h=400.0, speed=65.0)))
        scene = traffic(aircraft, geometry, separation, fin, 2.0)
        speeds = along_course_speeds(motion(aircraft.at, aircraft.before, aircraft.known, 2.0).ground_speed_mps, scene)
        assert speed_check(scene, speeds, separation, WORDS, n).applies == applies


def test_the_ramp_reaches_its_target_and_holds_it():
    assert cpp.ramp_distance(10.0, 70.0, 70.0, 1.0) == pytest.approx(700.0)
    assert cpp.ramp_distance(30.0, 70.0, 60.0, 1.0) == pytest.approx(70 * 10 - 50 + 60 * 20)
    for target in (55.0, 70.0, 85.0):
        t = cpp.ramp_time(5_000.0, 70.0, target, 0.8)
        assert cpp.ramp_distance(t, 70.0, target, 0.8) == pytest.approx(5_000.0)
    with pytest.raises(ValueError):
        cpp.ramp_time(1_000.0, -5.0, 60.0, 1.0)


def test_every_loss_of_a_step_with_its_responsible_and_the_commanded_aircrafts_first():
    """Multi-aircraft control D149 (post-training §9 item 3): `step_losses` gives every loss of a step — the pairs and the
    wake at the threshold — each with the ones the rules make responsible; `commanded_loss` is the first that aircraft
    0 answers for (`answered_loss`), as before."""
    from traffic_windows.judge import answered_loss, scene_aircraft, step_losses

    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry)
    heavy = _one("heavy", -50.0, h=115.0, category="B", last=True)              # over its threshold now
    close = _one("me", -50.0 - 4.0 * NM_M, h=500.0, category="F")                # 4 NM behind: B → F needs 5 NM
    other = _one("other", -50.0 - 4.5 * NM_M, h=520.0, category="F")             # 0.5 NM behind "me": in trail
    aircraft = scene_aircraft(_set(close, other), _set(heavy))
    scene = traffic(aircraft, geometry, separation, fin, 2.0)
    over = np.array([False, False, True])
    found = step_losses(scene, over, separation)
    assert found and all(loss.responsible for loss in found)
    assert any(set(loss.responsible) == {1} for loss in found)                   # "other" behind "me" answers
    from traffic_scene.separation import AT_THRESHOLD

    wake = [loss for loss in found if loss.kind == AT_THRESHOLD]
    assert [(loss.i, loss.j, loss.responsible) for loss in wake] == [(2, 0, (0,))]     # the wake behind the heavy
    first = next(loss for loss in found if 0 in loss.responsible)                # the first that "me" answers for
    assert answered_loss(found, 0) is first and commanded_loss(scene, over, separation) == first
    assert answered_loss(found, 2) is None
    with pytest.raises(ValueError, match="one commanded aircraft"):
        joined(_set(close, other), _set(heavy))


# ---- the rule LEAST_GAP (D307)
def _brute_least_gap(gap0, crossing, leader, leader_target, own, own_target, accel, n=200_001):
    t = np.linspace(0.0, crossing, n)
    ramp = np.vectorize(cpp.ramp_distance)
    return float((gap0 + ramp(t, leader, leader_target, accel) - ramp(t, own, own_target, accel)).min())


def test_the_least_gap_is_the_least_over_the_whole_horizon():
    accel = WORDS.spec.speed_accel_max_mps2
    # constant speeds: the gap shrinks to the crossing (own faster) or holds (own slower)
    assert cpp.least_gap(5_000.0, 100.0, 70.0, 70.0, 80.0, 80.0, accel) == pytest.approx(4_000.0)
    assert cpp.least_gap(5_000.0, 100.0, 70.0, 70.0, 60.0, 60.0, accel) == pytest.approx(5_000.0)
    # own faster and slowing below the leader: the least gap where the two speeds are equal, before the crossing
    cases = [(5_000.0, 120.0, 70.0, 70.0, 90.0, 60.0), (5_000.0, 120.0, 80.0, 62.0, 75.0, 65.0),
             (3_000.0, 40.0, 70.0, 60.0, 80.0, 50.0), (8_000.0, 300.0, 85.0, 65.0, 90.0, 90.0)]
    for gap0, crossing, leader, leader_target, own, own_target in cases:
        got = cpp.least_gap(gap0, crossing, leader, leader_target, own, own_target, accel)
        assert got == pytest.approx(_brute_least_gap(gap0, crossing, leader, leader_target, own, own_target, accel),
                                    abs=1e-3)
    gap0, crossing, leader, own, own_target = cases[0][:3] + cases[0][4:]
    assert cpp.least_gap(gap0, crossing, leader, leader, own, own_target, accel) < gap0 - (
        cpp.ramp_distance(crossing, own, own_target, accel) - leader * crossing)    # below the crossing's


def _least(scene, speeds, separation, targets, unspecified=60.0):
    return least_gap_check(scene, speeds, targets, unspecified, separation, WORDS, len(airport().candidates))


def test_least_gap_applies_inside_5_nm_and_predicts_unchanged_and_unspecified():
    words_of = list(column_words(SPEED, WORDS, len(airport().candidates)))
    unchanged, unspecified = words_of.index(UNCHANGED), words_of.index(WORDS.speed_unspecified)
    # inside 5 NM (the old rule's bound): the rule applies
    scene, speeds, separation = _speed_scene(-(ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M - 200.0), -2_800.0)
    assert scene.established.all() and not speed_check(scene, speeds, separation, WORDS, len(airport().candidates)
                                                         ).applies
    check = _least(scene, speeds, separation, np.array([speeds[0], speeds[1]]))
    assert check.applies and check.leader == 1 and not check.held_leader
    # unchanged flies the word in force (its target), unspecified the pilot's own speed: both predicted
    assert np.isfinite(check.gaps_m[unchanged]) and np.isfinite(check.gaps_m[unspecified])
    fast = _least(scene, speeds, separation, np.array([90.0, speeds[1]]), unspecified=90.0)
    assert not fast.fallback and not fast.permitted[unchanged] and not fast.permitted[unspecified]
    slow = _least(scene, speeds, separation, np.array([55.0, speeds[1]]), unspecified=55.0)
    assert slow.permitted[unchanged] and slow.permitted[unspecified]
    # a type without a published approach speed: "unspecified" not predicted, never masked; nor unchanged without a
    # target in force (a go-around)
    unknown = _least(scene, speeds, separation, np.array([np.nan, speeds[1]]), unspecified=np.nan)
    assert np.isnan(unknown.gaps_m[unchanged]) and np.isnan(unknown.gaps_m[unspecified])
    assert unknown.permitted[unchanged] and unknown.permitted[unspecified]
    assert all(unknown.permitted[k] == (unknown.gaps_m[k] >= unknown.required_m)
               for k in range(len(words_of)) if np.isfinite(unknown.gaps_m[k]) and not unknown.fallback)


def test_least_gap_holds_a_leader_without_a_target_and_slows_one_with_it():
    scene, speeds, separation = _speed_scene(-12_000.0, -5_000.0)
    held = _least(scene, speeds, separation, np.array([speeds[0], np.nan]))
    same = _least(scene, speeds, separation, np.array([speeds[0], speeds[1]]))
    assert held.applies and held.held_leader and not same.held_leader
    assert np.allclose(held.gaps_m, same.gaps_m, equal_nan=True)
    slowing = _least(scene, speeds, separation, np.array([speeds[0], speeds[1] - 10.0]))
    assert np.all(slowing.gaps_m <= same.gaps_m + 1e-9) and np.any(slowing.gaps_m < same.gaps_m - 1.0)


def test_least_gap_masks_nothing_outside_its_conditions():
    n = len(airport().candidates)
    every = np.ones(len(column_words(SPEED, WORDS, n)), dtype=bool)
    for scene, speeds, separation in (_speed_scene(-12_000.0, -5_000.0, me_track=150.0),     # not lined up
                                      _speed_scene(-12_000.0, -13_000.0)):                  # nobody ahead
        check = _least(scene, speeds, separation, np.array([speeds[0], speeds[1]]))
        assert not check.applies and np.array_equal(check.permitted, every)
    scene, speeds, separation = _speed_scene(-12_000.0, -5_000.0)
    check = _least(scene, np.array([speeds[0], 0.0]), separation, np.array([speeds[0], speeds[1]]))
    assert not check.applies and np.array_equal(check.permitted, every)


def test_d320_the_speed_floor_masks_every_speed_value_below_it_and_nothing_else():
    """D320: under a floor of 67.5 m/s every speed value below it is masked, every value at or above it, "unchanged"
    and "unspecified" are permitted; with no floor (NaN: a type with no published approach speed) every word is."""
    words_of = column_words(SPEED, WORDS, 1)
    permitted = speed_floor_check(67.5, WORDS, 1)
    for k, w in enumerate(words_of):
        target = None if w == UNCHANGED else WORDS.speed_mps(int(w))
        assert permitted[k] == (target is None or target >= 67.5), (w, target)
    assert not permitted.all() and permitted[1:].any()
    assert speed_floor_check(float("nan"), WORDS, 1).all()


def test_d320_the_floor_is_the_lower_edge_of_the_executors_own_window():
    """`executor.speed.approach_floor_ias_mps` is the lower edge of the window whose middle the C++ law flies as
    "unspecified" (load factor 1): middle = (floor + upper edge) / 2, the upper edge the published upper speed scaled
    by sqrt(m / MALW) plus the gate's additive margin; it scales with sqrt(m); NaN for a type with no published speed."""
    import math
    from executor.speed import approach_floor_ias_mps, approach_speeds, unspecified_ias_mps
    from judge.speed_gate import SPEED_GATE_UPPER_ADDITIVE_MS

    for typecode in ("A320", "B738", "CRJ9"):
        _, high, malw = approach_speeds(typecode)
        for mass in (0.8 * malw, malw):
            upper = high * math.sqrt(mass / malw) + SPEED_GATE_UPPER_ADDITIVE_MS
            floor = approach_floor_ias_mps(typecode, mass)
            assert (floor + upper) / 2.0 == pytest.approx(unspecified_ias_mps(typecode, mass), abs=1e-9)
        assert approach_floor_ias_mps(typecode, 0.81 * malw) == pytest.approx(
            approach_floor_ias_mps(typecode, 0.9 * malw) * math.sqrt(0.9))
    assert math.isnan(approach_floor_ias_mps("ZZZZ", 50_000.0))
