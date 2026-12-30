"""Stage C, C3: "established", the separation judge on v4 and the speed-word mask (post-training §3, §8 C3; D92, D279)."""

from __future__ import annotations


import numpy as np
import pytest
from geokit import NM_M

from dataclasses import replace

from final_approach.fas_geometry import course_halfwidth_m
from traffic_scene.judge_rules import IFR_ARRIVALS, IFR_DEPARTURES_V1, IFR_DEPARTURES_V2
from traffic_scene.final import ESTABLISHED_OUTER_M, OUTSIDE_SCALE
from traffic_scene.separation import DEPARTURE_ARRIVAL, DEPARTURE_ROLL_S, DEPARTURE_RULES_S, IN_TRAIL, RADAR_OR_VERTICAL, judged_pairs
from vocabulary.grammar import column_words
from vocabulary.words import SPEED, UNCHANGED, Words
from traffic_windows.established import established
from traffic_windows.recorded import Aircraft, AircraftAt, Recorded
from traffic_windows.runways import airport_separation
from vocabulary import _masks_cpp as cpp
from vocabulary.masks.speed import speed_ceiling_checks, speed_floor_checks
from traffic_windows.judge import commanded_loss, joined, traffic
from ts_transformer.tests.post_support import FAF_M, airport, finals
from ts_transformer.tests.support import instruction_spec

SPEC = instruction_spec()
WORDS = Words(SPEC)


def NOWHERE(key: str, time_s: float):
    """`traffic_windows.judge.PositionAt` of a scene of arrivals: no release is asked."""
    raise AssertionError(f"a release asked of {key} in a scene of arrivals")


def _one(key, e, n=0.0, h=600.0, *, track_deg=90.0, speed=75.0, runway=0, known=True, category="F", last=False,
         go_around=False):
    """One aircraft at ``(e, n, h)`` that moved ``speed`` m/s on ``track_deg`` in the 2 s before."""
    angle = np.radians(track_deg)
    before = (e - 2.0 * speed * np.sin(angle), n - 2.0 * speed * np.cos(angle), h + 3.0) if known else (0.0, 0.0, 0.0)
    return Aircraft(key=key, at=(e, n, h), before=before, known=known, runway_index=runway, category=category,
                    last_step=last, go_around=go_around)


def _set(*items):
    return AircraftAt.of(list(items))


def test_a_record_is_where_it_was_between_its_rows_and_nowhere_before_them():
    """`Recorded.position_at` (the release's lookup): linear between its 2 s rows, None before row 0, refused after its
    last row."""
    record = Recorded(key="K:a", airport="K", runway_index=0, category="F", typecode="B738", start_s=100.0, step_s=2.0,
                      first_step_s=116.0, landing_s=110.0, e_m=np.array([0.0, 140.0, 300.0]), n_m=np.array([0.0, 10.0, 0.0]),
                      height_m=np.full(3, 600.0), go_around=np.zeros(3, bool), runway_said=np.zeros(3, np.int16))
    assert record.position_at(101.0) == pytest.approx((70.0, 5.0)) and record.position_at(104.0) == (300.0, 0.0)
    assert record.position_at(99.0) is None
    with pytest.raises(ValueError, match="no row at"):
        record.position_at(104.5)


def test_the_release_reads_where_the_arrival_was_at_the_roll_start_and_holds_over_the_minute():
    """judge_rules.md §4 M2, finding 1: the arrival's distance before its threshold at the departure's roll start, read
    from where it was then (the caller's lookup) on the approach clock as now; +inf where it was not in the air; none
    for a departure past its minute or an aircraft with no runway in force. An arrival that slows after the roll start
    keeps the same release over the minute under v2; v1's estimate falls with its speed."""
    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry)
    ident = geometry.candidates[0].ident
    liftoff, asked = 1_000.0, []
    where = {"arr": (-9_000.0, 0.0)}                     # where the arrival was at the roll start

    def position_at(key, time_s):
        asked.append((key, time_s))
        return where.get(key)

    def at(since, arrival_e, speed):
        departure = _one("dep", 2_000.0, runway=-1, track_deg=90.0)._replace(departure_runway=ident,
                                                                            since_liftoff_s=since, kind="departure")
        aircraft = _set(_one("arr", arrival_e, speed=speed), departure, _one("free", -20_000.0, runway=-1))
        return aircraft, traffic(aircraft, geometry, separation, fin, 2.0, time_s=liftoff + since, position_at=position_at)

    _, scene = at(20.0, -5_000.0, 75.0)
    assert asked == [("arr", liftoff - DEPARTURE_ROLL_S)]                   # the roll start, the arrival only
    placed = traffic(_set(_one("there", -9_000.0)), geometry, separation, fin, 2.0, time_s=0.0, position_at=NOWHERE)
    assert scene.before_at_roll_m[1, 0] == pytest.approx(separation.threshold_clock_m(ident) - placed.along_m[0])
    assert np.isnan(scene.before_at_roll_m[1, 2]) and np.isnan(scene.before_at_roll_m[0]).all()
    # 8 s later, the arrival slower: the same release under v2, a smaller estimate under v1
    first = [p for p in judged_pairs(scene, separation, IFR_DEPARTURES_V2) if p.kind == DEPARTURE_ARRIVAL]
    _, later = at(28.0, -5_000.0 + 8.0 * 50.0, 50.0)
    second = [p for p in judged_pairs(later, separation, IFR_DEPARTURES_V2) if p.kind == DEPARTURE_ARRIVAL]
    assert len(first) == len(second) == 1 and first[0].distance_m == second[0].distance_m
    estimated = [p for p in judged_pairs(later, separation, IFR_DEPARTURES_V1) if p.kind == DEPARTURE_ARRIVAL]
    assert estimated[0].distance_m < second[0].distance_m
    # not in the air at the roll start: +inf; past the departure's minute: no release asked
    where.clear()
    assert at(20.0, -5_000.0, 75.0)[1].before_at_roll_m[1, 0] == np.inf
    asked.clear()
    assert np.isnan(at(DEPARTURE_RULES_S, -5_000.0, 75.0)[1].before_at_roll_m).all() and asked == []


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
    scene = traffic(joined(_set(joiner), _set(leader)), geometry, separation, fin, 2.0, time_s=0.0, position_at=NOWHERE)
    assert scene.established.tolist() == [False, True]
    assert scene.runway == ("09", "09")
    assert scene.along_m[1] - scene.along_m[0] == pytest.approx(1_000.0)
    loss = commanded_loss(scene, np.zeros(2, dtype=bool), separation, IFR_ARRIVALS)
    assert loss.kind == RADAR_OR_VERTICAL and loss.responsible == (0,)
    # the same two the other way round: the recorded aircraft joins behind an established commanded one — not ours
    me = _one("me", -6_000.0, h=500.0)
    other = _one("other", -7_000.0, n=-3_000.0, h=600.0, track_deg=45.0)
    scene = traffic(joined(_set(me), _set(other)), geometry, separation, fin, 2.0, time_s=0.0, position_at=NOWHERE)
    assert commanded_loss(scene, np.zeros(2, dtype=bool), separation, IFR_ARRIVALS) is None
    # in trail on one final, the aircraft behind answers
    scene = traffic(joined(_set(_one("me", -7_000.0)), _set(_one("lead", -3_000.0, h=300.0))),
                    geometry, separation, fin, 2.0, time_s=0.0, position_at=NOWHERE)
    loss = commanded_loss(scene, np.zeros(2, dtype=bool), separation, IFR_ARRIVALS)
    assert loss.kind == IN_TRAIL and loss.responsible == (0,)


def test_the_wake_at_the_threshold_counts_only_when_the_commanded_aircraft_follows():
    geometry = airport()
    separation, fin = airport_separation(geometry), finals(geometry)
    heavy = _one("heavy", -50.0, h=115.0, category="B", last=True)              # over its threshold now
    me = _one("me", -50.0 - 11.0 * NM_M, h=900.0, category="F")                  # 11 NM behind: B → F needs 5 NM
    scene = traffic(joined(_set(me), _set(heavy)), geometry, separation, fin, 2.0, time_s=0.0, position_at=NOWHERE)
    assert scene.established.tolist() == [False, True]                           # 11 NM out: beyond 10 NM (D279)
    assert commanded_loss(scene, np.array([False, True]), separation, IFR_ARRIVALS) is None
    close = _one("me", -50.0 - 4.0 * NM_M, h=500.0, category="F")                # 4 NM behind, inside the FAF
    scene = traffic(joined(_set(close), _set(heavy)), geometry, separation, fin, 2.0, time_s=0.0, position_at=NOWHERE)
    assert scene.established.all()
    loss = commanded_loss(scene, np.array([False, True]), separation, IFR_ARRIVALS)
    assert loss is not None and loss.responsible == (0,)


def test_the_ramp_reaches_its_target_and_holds_it():
    assert cpp.ramp_distance(10.0, 70.0, 70.0, 1.0) == pytest.approx(700.0)
    assert cpp.ramp_distance(30.0, 70.0, 60.0, 1.0) == pytest.approx(70 * 10 - 50 + 60 * 20)
    ramp = 15.0 / 0.8                                                   # 70 → 85 m/s at 0.8 m/s²
    assert cpp.ramp_distance(30.0, 70.0, 85.0, 0.8) == pytest.approx(70 * ramp + 0.4 * ramp ** 2 + 85 * (30 - ramp))
    assert cpp.ramp_distance(10.0, 70.0, 85.0, 0.8) == pytest.approx(70 * 10 + 0.4 * 10 ** 2)   # still ramping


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
    scene = traffic(aircraft, geometry, separation, fin, 2.0, time_s=0.0, position_at=NOWHERE)
    over = np.array([False, False, True])
    found = step_losses(scene, over, separation, IFR_ARRIVALS)
    assert found and all(loss.responsible for loss in found)
    assert any(set(loss.responsible) == {1} for loss in found)                   # "other" behind "me" answers
    from traffic_scene.separation import AT_THRESHOLD

    wake = [loss for loss in found if loss.kind == AT_THRESHOLD]
    assert [(loss.i, loss.j, loss.responsible) for loss in wake] == [(2, 0, (0,))]     # the wake behind the heavy
    first = next(loss for loss in found if 0 in loss.responsible)                # the first that "me" answers for
    assert answered_loss(found, 0) is first and commanded_loss(scene, over, separation, IFR_ARRIVALS) == first
    assert answered_loss(found, 2) is None
    with pytest.raises(ValueError, match="one commanded aircraft"):
        joined(_set(close, other), _set(heavy))


def test_d320_the_speed_floor_masks_every_speed_value_below_it_and_its_margin_and_nothing_else():
    """D320 and the margin (the user 2026-12-01): under a lower edge of 69.5 m/s every speed value below 69.5 m/s +
    `SPEED_FLOOR_MARGIN_MPS` is masked (70 m/s too: within the margin), every value at or above it and "unchanged" are
    permitted; with no floor (NaN: a type with no published approach speed) every word is."""
    from vocabulary.masks.speed import SPEED_FLOOR_MARGIN_MPS

    words_of = column_words(SPEED, WORDS, 1)
    permitted, free = speed_floor_checks(np.array([69.5, np.nan]), WORDS, 1)
    for k, w in enumerate(words_of):
        target = None if w == UNCHANGED else WORDS.speed_mps(int(w))
        assert permitted[k] == (target is None or target >= 69.5 + SPEED_FLOOR_MARGIN_MPS), (w, target)
    assert not permitted[list(words_of).index(WORDS.speed_index(70.0))]
    assert not permitted.all() and permitted[1:].any()
    assert free.all()


def test_the_speed_ceiling_masks_every_speed_value_above_it_and_unchanged_above_it():
    """Rule 106 (the user 2026-12-01): under a ceiling of 82.5 m/s every speed value above it is masked and every value
    at or below it permitted; "unchanged" is permitted while the word in force is at or below the ceiling (80 m/s) and
    masked while it is above (90 m/s: the ceiling acts on the speed in force too); with no ceiling (NaN: no window, or
    not on the final) every word is, "unchanged" included."""
    words_of = column_words(SPEED, WORDS, 1)
    below, above, free = speed_ceiling_checks(np.array([82.5, 82.5, np.nan]), np.array([80.0, 90.0, 90.0]), WORDS, 1)
    for k, w in enumerate(words_of):
        target = None if w == UNCHANGED else WORDS.speed_mps(int(w))
        assert below[k] == (target is None or target <= 82.5), (w, target)
        assert above[k] == (target is not None and target <= 82.5), (w, target)
    assert not below.all() and below[1:].any() and below[0] and not above[0]
    assert free.all()


def test_w6_the_speed_floor_is_the_true_airspeed_at_height_for_ground_words_and_the_published_one_for_air_words():
    """W6: a ground-referenced speed word (a ground speed flown as the true airspeed) is compared with the floor as the
    true airspeed at the height; an air-referenced one (an indicated airspeed) with the floor as published."""
    from dataclasses import replace
    from types import SimpleNamespace

    from executor.speed import ApproachWindow
    from ts_transformer.campaign.speaking_loop import SpeakingLoop
    from vocabulary.words import Words

    window = ApproachWindow.of("A320", 60_000.0)
    height = 3_000.0
    assert window.floor_tas_mps(height) > window.floor_ias_mps + 5.0      # a step of the speed words apart at least
    held, said, at = np.array([0]), np.array([True]), np.array([[0.0, 0.0, height]])
    for frame, expected in (("ground", window.floor_tas_mps(height)), ("air", window.floor_ias_mps)):
        words = Words(replace(WORDS.spec, words_frame=frame))
        loop = SimpleNamespace(words=words, approach_windows=[window])
        mask, floors = SpeakingLoop._speed_floor(loop, held, said, at)
        np.testing.assert_array_equal(mask[0], speed_floor_checks(np.array([expected]), words, 1)[0])
        assert floors.tolist() == [expected]                          # the floor itself, for rule 107
    loop = SimpleNamespace(words=Words(replace(WORDS.spec, words_frame="air")), approach_windows=[window])
    mask, floors = SpeakingLoop._speed_floor(loop, held, np.array([False]), at)
    assert mask.all() and np.isnan(floors).all()                       # a flight not saying its row


def test_the_speed_ceiling_binds_only_on_the_final_out_of_a_go_around():
    """Rule 106: a flight that says its row inside the region of its runway in force (`Final.inside`), out of G, is
    given no speed word above its window's upper edge (as the true airspeed at its height for ground words, as
    published for air words), and no "unchanged" while its word in force is above the edge; outside the region, in G,
    before its first word or not saying its row, every word."""
    from dataclasses import replace
    from types import SimpleNamespace

    from executor.speed import ApproachWindow
    from ts_transformer.campaign.speaking_loop import SpeakingLoop
    from vocabulary.grammar import InForce
    from vocabulary.words import Words

    window = ApproachWindow.of("A320", 60_000.0)
    height = 300.0

    class Region:
        def __init__(self, inside):
            self.answer = inside

        def inside(self, e, n):
            return np.array(self.answer)

    def ceiling(frame, inside, go_around=False, before=True, says=True, speed=0):
        words = Words(replace(WORDS.spec, words_frame=frame))
        in_force = InForce(0, go_around, 0, 0, speed, 0) if before else None
        loop = SimpleNamespace(words=words, approach_windows=[window], finals=[[Region(inside)]],
                               speaker=SimpleNamespace(in_force=[in_force]))
        at = SimpleNamespace(e_m=np.array([0.0]), n_m=np.array([0.0]))
        mask, ceilings = SpeakingLoop._speed_ceiling(loop, np.array([0]), np.array([says]),
                                                     np.array([[0.0, 0.0, height]]), at)
        assert np.isnan(ceilings[0]) == mask[0].all()                 # the ceiling, for rule 107, where it binds
        return mask[0], words

    for frame, edge in (("ground", window.ceiling_tas_mps(height)), ("air", window.ceiling_ias_mps)):
        for speed in (0, WORDS.n_speed_levels - 1):                    # 20 m/s, 250 m/s in force
            got, words = ceiling(frame, True, speed=speed)
            np.testing.assert_array_equal(got, speed_ceiling_checks(np.array([edge]),
                                                                    np.array([words.speed_mps(speed)]), words, 1)[0])
            assert not got.all() and got[0] == (speed == 0)
            assert SpeakingLoop._speed_ceiling(
                SimpleNamespace(words=words, approach_windows=[window], finals=[[Region(True)]],
                                speaker=SimpleNamespace(in_force=[InForce(0, False, 0, 0, speed, 0)])),
                np.array([0]), np.array([True]), np.array([[0.0, 0.0, height]]),
                SimpleNamespace(e_m=np.array([0.0]), n_m=np.array([0.0])))[1].tolist() == [edge]
    for free in (dict(inside=False), dict(inside=True, go_around=True), dict(inside=True, before=False),
                 dict(inside=True, says=False)):
        assert ceiling("air", **free)[0].all(), free


def test_the_speed_target_part_is_the_part_of_the_band_within_the_floor_margin_and_the_ceiling():
    """Rule 107 (the user 2026-12-07): the part of a speed class's band, in positions, whose target lies at or above
    the floor plus `SPEED_FLOOR_MARGIN_MPS` and at or below the ceiling; a bound that does not bind (NaN) leaves its end
    of the band; a ceiling under the band leaves its bottom point, a floor over it its top; a part the bounds leave
    empty is the floor's point."""
    from vocabulary.masks.speed import SPEED_FLOOR_MARGIN_MPS, speed_target_part

    c = WORDS.speed_index(75.0)                                        # the band [72.5, 77.5)
    step = WORDS.spec.speed_step_mps
    nan = np.nan
    floors = np.array([nan, 73.0 - SPEED_FLOOR_MARGIN_MPS, nan, 73.0 - SPEED_FLOOR_MARGIN_MPS, nan, 80.0, 75.0])
    ceilings = np.array([nan, nan, 76.0, 76.0, 70.0, nan, 74.0])
    low, high = speed_target_part(np.full(len(floors), c), floors, ceilings, WORDS)
    expected_low = [0.0, 0.5 / step, 0.0, 0.5 / step, 0.0, 1.0, (75.0 + SPEED_FLOOR_MARGIN_MPS - 72.5) / step]
    expected_high = [1.0, 1.0, 3.5 / step, 3.5 / step, 0.0, 1.0, expected_low[-1]]
    np.testing.assert_allclose(low, expected_low)
    np.testing.assert_allclose(high, expected_high)
    for k in (1, 2, 3):
        assert WORDS.band_value(SPEED, c, float(low[k])) >= np.nan_to_num(floors[k] + SPEED_FLOOR_MARGIN_MPS,
                                                                          nan=-np.inf) - 1e-9
        assert WORDS.band_value(SPEED, c, float(high[k])) <= np.nan_to_num(ceilings[k], nan=np.inf) + 1e-9


def test_rule_107_gives_no_speed_bounds_to_a_row_the_caller_holds_to_unchanged():
    """Rule 107 (the user 2026-12-01 for rule 106, kept for 107): a row the caller's speed mask holds to "unchanged"
    alone (a silent aircraft's) gets no bounds, so its speed target is kept; every other row its floor and ceiling; no
    caller mask: every row its bounds."""
    from vocabulary.masks.speed import target_bounds

    floors, ceilings = np.array([60.0, 61.0]), np.array([80.0, np.nan])
    caller = np.array([[True, False, False], [True, True, False]])
    np.testing.assert_array_equal(target_bounds(floors, ceilings, caller), [[np.nan, np.nan], [61.0, np.nan]])
    np.testing.assert_array_equal(target_bounds(floors, ceilings, None), [[60.0, 80.0], [61.0, np.nan]])


def test_a_row_the_caller_holds_to_unchanged_keeps_it_under_the_speed_ceiling():
    """Rule 106 joined to the caller's speed mask (`masks.speed.with_silent_rows`): a row the caller permits only
    "unchanged" (a silent aircraft's) keeps "unchanged" even where the ceiling refuses it (its word in force above the
    edge); any other row is the two masks together."""
    from vocabulary.masks.speed import with_silent_rows

    ceiling = np.array([[False, True, True, False], [False, True, True, False]])
    caller = np.array([[True, False, False, False], [True, True, False, True]])
    np.testing.assert_array_equal(with_silent_rows(ceiling, caller),
                                  [[True, False, False, False], [False, True, False, False]])
    assert not ceiling[0, 0]                                          # the ceiling itself is not changed


def test_w6_the_air_motion_reads_each_flight_s_wind_at_its_own_row_s_recorded_time():
    """W6: under an air-referenced vocabulary each flight held reads its wind at its own row's recorded time: the UTC
    time of its start (its executor's cycle 0) moved by its own Δ rows from that start, or its row 0's when it has not
    joined; at its own height; the airspeed is its ground velocity less that wind. A wind that grows 1 m/s an hour
    east tells the times apart."""
    from dataclasses import replace
    from types import SimpleNamespace

    from executor.in_wind import FlightWinds
    from labeller.artefact import STATE_COLUMNS
    from ts_transformer.campaign.speaking_loop import SpeakingLoop
    from ts_transformer.tests.support import uniform_wind
    from vocabulary.words import Words

    field = uniform_wind(0.0, 0.0, "2026-06-01T12:00:00Z")
    field.east_mps[:, :] = ((field.times_s - field.times_s[0]) / 3600.0)[:, None]
    start_utc = np.array([field.times_s[100] + 7.0, field.times_s[200] + 11.0], dtype=np.float64)
    words = Words(replace(WORDS.spec, words_frame="air"))
    every, start = 2, 5
    interval_s = every * words.spec.step_s
    loop = SimpleNamespace(words=words, loop=SimpleNamespace(winds=FlightWinds([field, field], start_utc)),
                           _slot=np.array([1, 0]), every=every, start=start, given=np.array([2, 0]),
                           own_row=lambda: np.array([start + 2 + 3, -1]))
    at = np.zeros((2, len(STATE_COLUMNS)))
    at[:, STATE_COLUMNS.index("height_m")] = 500.0
    at[:, STATE_COLUMNS.index("track_deg")] = 90.0
    at[:, STATE_COLUMNS.index("ground_speed_mps")] = 70.0
    airspeed, east, north = SpeakingLoop._air_motion(loop, np.array([0, 1]), at)
    # flight 0 (slot 1, two rows given): 3 Δ rows after its start; flight 1 (slot 0) not joined: its row 0, the start's
    # row less its start and given rows
    times = np.array([start_utc[1] + 3 * interval_s, start_utc[0] - start * interval_s])
    np.testing.assert_allclose(east, (times - field.times_s[0]) / 3600.0, atol=1e-9)
    np.testing.assert_array_equal(north, 0.0)
    np.testing.assert_allclose(airspeed, 70.0 - east, atol=1e-9)
    ground = SimpleNamespace(words=Words(replace(WORDS.spec, words_frame="ground")))
    assert SpeakingLoop._air_motion(ground, np.array([0, 1]), at) is None
