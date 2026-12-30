"""The spacing waste of a commanded aircraft's landing (`multi.spacing`, multi-aircraft control D277)."""

from __future__ import annotations

import pytest

from geokit import NM_M
from traffic_scene.runway_schedule import Separation
from ts_transformer.multi import spacing
from ts_transformer.multi.spacing import LEADER, RECORD, CommandedLanding, Landing, wastes
from ts_transformer.multi.timing import starts_s
from ts_transformer.tests.test_multi_windows import built  # noqa: F401

#: one runway "09" and its close parallel "09R" separated as one, its threshold 0.5 NM further along the course, an
#: independent "27"; 3 NM radar, B → F 5 NM wake; the separation's own speed (90 m/s) is never read
SEPARATION = Separation(same_nm=3.0, speed_mps=90.0, relations={frozenset(("09", "09R")): "single"},
                        wake_nm={("B", "F"): 5.0}, along_nm={"09": 0.0, "09R": 0.5, "27": 0.0})
SPEED = 70.0
RADAR_S = 3.0 * NM_M / SPEED                     # 79.4 s


def _commanded(runway, time_s, record_s, category="F", speed_mps=SPEED):
    return CommandedLanding(Landing(runway, time_s, category), record_s, speed_mps)


def test_a_landing_wastes_its_lateness_that_its_leader_does_not_force():
    """D277: max(0, min(t − t_rec, (a − a_l) − g)); with no leader the lateness alone; a landing at or before its
    record, or held back to the minimum by its leader, wastes nothing; an aircraft that did not land has None and is
    nobody's leader; every distance (g, a threshold's place on the approach clock) a time at the aircraft's own
    crossing speed."""
    leader = Landing("09", 1000.0, "F")
    assert wastes([_commanded("09", 1030.0, 1000.0)], [], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [30.0]               # no leader
    assert wastes([_commanded("09", 990.0, 1000.0)], [], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [0.0]                # early
    # 120 s behind a recorded leader, 50 s late: 120 − 79.4 s of the gap is wasted, less than its lateness
    assert wastes([_commanded("09", 1120.0, 1070.0)], [leader], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [pytest.approx(120.0 - RADAR_S)]
    # 200 s behind it, 50 s late: the lateness is the waste
    assert wastes([_commanded("09", 1200.0, 1150.0)], [leader], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [pytest.approx(50.0)]
    # held back to the minimum: late by 60 s, but its leader forces it
    assert wastes([_commanded("09", 1000.0 + RADAR_S, 1000.0 + RADAR_S - 60.0)], [leader], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [
        pytest.approx(0.0, abs=1e-9)]
    # the wake minimum behind a category B leader, 5 NM
    heavy = Landing("09", 1000.0, "B")
    assert wastes([_commanded("09", 1200.0, 1100.0)], [heavy], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [
        pytest.approx(200.0 - 5.0 * NM_M / SPEED)]
    # at its own crossing speed, 60 m/s: the 5 NM take longer
    assert wastes([_commanded("09", 1200.0, 1100.0, speed_mps=60.0)], [heavy], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [
        pytest.approx(200.0 - 5.0 * NM_M / 60.0)]
    # a category not known gives the radar minimum alone
    assert wastes([_commanded("09", 1120.0, 1070.0, category=None)], [heavy], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [
        pytest.approx(120.0 - RADAR_S)]
    # the leader is the latest landing before it on a runway separated as one: 09R counts, its threshold 0.5 NM along
    # the course passed 0.5 NM / v earlier on the approach clock; 27 does not count
    stagger_s = 0.5 * NM_M / SPEED
    assert wastes([_commanded("09", 1120.0, 1000.0)], [Landing("09R", 1000.0, "F")], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [
        pytest.approx(120.0 + stagger_s - RADAR_S)]
    assert wastes([_commanded("09", 1120.0, 1070.0)], [Landing("27", 1100.0, "F")], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [50.0]
    # two commanded aircraft: the second's leader is the first at its landing in the loop; one not landed is None
    pair = wastes([_commanded("09", 1000.0, 1000.0), None, _commanded("09", 1100.0, 1050.0)], [], SEPARATION, margin=0.0, reference=RECORD, cap=None)
    assert pair == [0.0, None, pytest.approx(100.0 - RADAR_S)]
    # the latest landing before it leads, not an earlier one
    assert wastes([_commanded("09", 1300.0, 1200.0)], [leader, Landing("09", 1150.0, "F")], SEPARATION, margin=0.0, reference=RECORD, cap=None) == [
        pytest.approx(150.0 - RADAR_S)]


def test_d282_a_margin_of_k_times_the_minimum_wastes_nothing_and_leaves_the_lateness_alone():
    """D282: max(0, min(t − t_rec, (a − a_l) − (1 + k)·g)): a gap up to (1 + k)·g wastes nothing, the rest of a gap
    beyond it does, and lateness with no leader, or less than the gap's excess, is unchanged."""
    leader = Landing("09", 1000.0, "F")
    k = 0.2
    # 120 s behind the leader, 50 s late: the gap less 1.2 g (95.3 s) is wasted, 24.7 s, in place of 40.6 s at k = 0
    assert wastes([_commanded("09", 1120.0, 1070.0)], [leader], SEPARATION, margin=k, reference=RECORD, cap=None) == [
        pytest.approx(120.0 - 1.2 * RADAR_S)]
    # inside the margin: 1.1 g behind it, late by 60 s, wastes nothing
    assert wastes([_commanded("09", 1000.0 + 1.1 * RADAR_S, 1000.0 + 1.1 * RADAR_S - 60.0)], [leader], SEPARATION,
                  margin=k, reference=RECORD, cap=None) == [0.0]
    # far behind it, or with no leader: the lateness alone, as at k = 0
    assert wastes([_commanded("09", 1200.0, 1150.0)], [leader], SEPARATION, margin=k, reference=RECORD, cap=None) == [
        pytest.approx(50.0)]
    assert wastes([_commanded("09", 1030.0, 1000.0)], [], SEPARATION, margin=k, reference=RECORD, cap=None) == [30.0]
    # behind a category B leader the margin is k of the wake minimum
    heavy = Landing("09", 1000.0, "B")
    assert wastes([_commanded("09", 1200.0, 1100.0)], [heavy], SEPARATION, margin=k, reference=RECORD, cap=None) == [
        pytest.approx(200.0 - 1.2 * 5.0 * NM_M / SPEED)]


def test_d298_against_the_leader_alone_the_whole_gap_above_the_minimum_is_wasted_and_the_record_is_not_read():
    """D298, `LEADER`: max(0, (a − a_l) − (1 + k)·g): a landing before its record wastes the gap it leaves open, a
    late one its whole gap and not its lateness alone, a gap inside the margin nothing, and an aircraft with no leader
    on its runway nothing however late; a reference of no name is refused."""
    leader = Landing("09", 1000.0, "F")
    k = 0.2
    # 190 s behind the leader and 10 s before its record: nothing against the record, the gap less 1.2 g against it
    early = [_commanded("09", 1190.0, 1200.0)]
    assert wastes(early, [leader], SEPARATION, margin=k, reference=RECORD, cap=None) == [0.0]
    assert wastes(early, [leader], SEPARATION, margin=k, reference=LEADER, cap=None) == [pytest.approx(190.0 - 1.2 * RADAR_S)]
    # 200 s behind it and 50 s late: the whole gap's excess, where the record gives the 50 s
    assert wastes([_commanded("09", 1200.0, 1150.0)], [leader], SEPARATION, margin=k, reference=LEADER, cap=None) == [
        pytest.approx(200.0 - 1.2 * RADAR_S)]
    # the record does not change it
    assert wastes([_commanded("09", 1200.0, 1150.0)], [leader], SEPARATION, margin=k, reference=LEADER, cap=None) == wastes(
        [_commanded("09", 1200.0, 900.0)], [leader], SEPARATION, margin=k, reference=LEADER, cap=None)
    # inside the margin: nothing; no leader, or only a landing on an independent runway: nothing, however late
    assert wastes([_commanded("09", 1000.0 + 1.1 * RADAR_S, 900.0)], [leader], SEPARATION, margin=k,
                  reference=LEADER, cap=None) == [0.0]
    assert wastes([_commanded("09", 1300.0, 1000.0)], [], SEPARATION, margin=k, reference=LEADER, cap=None) == [0.0]
    assert wastes([_commanded("09", 1300.0, 1000.0)], [Landing("27", 1000.0, "F")], SEPARATION, margin=k,
                  reference=LEADER, cap=None) == [0.0]
    # a commanded leader at its landing in the loop, a draw's own: the follower's waste follows it
    first, second = wastes([_commanded("09", 1000.0, 1000.0), _commanded("09", 1150.0, 1100.0)], [], SEPARATION,
                           margin=0.0, reference=LEADER, cap=None)
    assert first == 0.0 and second == pytest.approx(150.0 - RADAR_S)
    with pytest.raises(ValueError, match="waste reference 'window' is none of"):
        wastes(early, [leader], SEPARATION, margin=k, reference="window", cap=None)


def test_d298_a_cap_of_c_times_the_minimum_bounds_the_gaps_part_and_not_the_lateness():
    """D298, the cap c: the gap's part is min((a − a_l) − (1 + k)·g, c·g): a gap inside the cap is unchanged, a gap
    beyond it wastes c·g wherever the aircraft lands there (two draws beyond it do not differ), a wake pair's cap is
    its own minimum's; against the record the lateness is not capped, with no leader either; a cap not above 0 is
    refused."""
    leader = Landing("09", 1000.0, "F")
    k = 0.2
    inside = [_commanded("09", 1000.0 + 2.0 * RADAR_S, 900.0)]
    assert wastes(inside, [leader], SEPARATION, margin=k, reference=LEADER, cap=1.0) == wastes(
        inside, [leader], SEPARATION, margin=k, reference=LEADER, cap=None) == [pytest.approx(0.8 * RADAR_S)]
    for time_s in (1000.0 + 2.3 * RADAR_S, 1600.0):                    # beyond (1 + k + c)·g: the cap, the same
        assert wastes([_commanded("09", time_s, 900.0)], [leader], SEPARATION, margin=k, reference=LEADER,
                      cap=1.0) == [pytest.approx(RADAR_S)]
    assert wastes([_commanded("09", 1600.0, 900.0)], [leader], SEPARATION, margin=k, reference=LEADER, cap=0.5) == [
        pytest.approx(0.5 * RADAR_S)]
    assert wastes([_commanded("09", 1900.0, 900.0)], [Landing("09", 1000.0, "B")], SEPARATION, margin=k,
                  reference=LEADER, cap=1.0) == [pytest.approx(5.0 * NM_M / SPEED)]
    # against the record: the smaller of the lateness and the capped gap; with no leader the lateness, uncapped
    assert wastes([_commanded("09", 1600.0, 1300.0)], [leader], SEPARATION, margin=k, reference=RECORD, cap=1.0) == [
        pytest.approx(RADAR_S)]
    assert wastes([_commanded("09", 1600.0, 1570.0)], [leader], SEPARATION, margin=k, reference=RECORD, cap=1.0) == [
        pytest.approx(30.0)]
    assert wastes([_commanded("09", 1600.0, 1300.0)], [], SEPARATION, margin=k, reference=RECORD, cap=1.0) == [300.0]
    for wrong in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="waste cap .*: above 0, or None"):
            wastes(inside, [leader], SEPARATION, margin=k, reference=LEADER, cap=wrong)


def test_a_windows_wastes_count_each_crossing_from_the_aircrafts_start_among_its_recorded_landings(built):
    """`window_wastes` on an aligned window whose two aircraft are taken over: each crossing counted from the
    aircraft's start (`multi.timing.starts_s`), each record's landing its t_rec, the crossing speed its own; on c's own
    window the recorded aircraft (a, b: the scene's flights in the air from the window's row 0 to its last landing) at
    their recorded landings, b c's leader."""
    from traffic_windows.multi import Anchors, aligned
    from traffic_windows.runways import airport_separation

    windows, _, _ = built
    a, b, c, _ = windows
    window, _ = aligned(c, 300.0, Anchors(windows).signal_of)      # a and b taken over
    geometry = c.scene.geometry
    separation = airport_separation(geometry)
    late_s = [12.0, 0.0, 30.0]
    crossings = [{"runway_index": r.runway_index, "at_row": (r.landing_s + late - start) / 1.0,
                  "evaluation": {"speed_mps": SPEED}}
                 for r, start, late in zip(window.commanded_all, starts_s(window), late_s)]
    got = spacing.window_wastes(window, crossings, separation, geometry, 1.0, margin=0.0, reference=RECORD, cap=None)
    landings = [_commanded(geometry.candidates[r.runway_index].ident, r.landing_s + late, r.landing_s, r.category)
                for r, late in zip(window.commanded_all, late_s)]
    assert got == pytest.approx(wastes(landings, [], separation, margin=0.0, reference=RECORD, cap=None))
    assert got[0] == pytest.approx(12.0)              # c lands last in the stream, 120 s apart: its lateness
    assert spacing.window_wastes(window, [None, crossings[1], crossings[2]], separation, geometry, 1.0, margin=0.0,
                                 reference=RECORD, cap=None)[0] is None
    # c's own window (stage C's): a and b recorded, b its leader at its recorded landing, 122 s ahead on the records;
    # at 40 m/s the 3 NM take 139 s, so the leader holds part of c's 200 s of lateness
    late = 200.0
    (alone,) = spacing.window_wastes(c, [{"runway_index": c.commanded.runway_index,
                                          "at_row": c.commanded.landing_s + late - c.commanded.first_step_s,
                                          "evaluation": {"speed_mps": 40.0}}], separation, geometry, 1.0, margin=0.0,
                                     reference=RECORD, cap=None)
    runway = geometry.candidates[c.commanded.runway_index].ident
    g = separation.distance_nm(geometry.candidates[b.commanded.runway_index].ident, b.commanded.category, runway,
                               c.commanded.category) * NM_M / 40.0
    assert alone == pytest.approx(c.commanded.landing_s + late - b.commanded.landing_s - g) and alone < late
