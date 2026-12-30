"""Loss of separation at one instant between arrivals (`traffic_scene.separation`, multi-aircraft design §3.2): the
rules J1–J4 and J13 (`traffic_scene.judge_rules`), the contract `ifr-arrivals`."""

import math

import numpy as np
import pytest
from geokit import FT_M, NM_M

from traffic_scene.runway_schedule import (
    CWT_DIRECTLY_BEHIND_NM,
    CWT_ON_APPROACH_NM,
    DEPENDENT,
    INDEPENDENT,
    SAME,
    SINGLE,
    UNRELATED,
    Separation,
)
from traffic_scene.separation import (
    AT_THRESHOLD,
    DIAGONAL,
    IN_TRAIL,
    NO_RUNWAY,
    RADAR_OR_VERTICAL,
    Traffic,
    judged_pairs,
    losses,
    margins,
    next_ahead,
    next_behind,
    step_judged,
    step_losses,
)
from traffic_scene.judge_rules import IFR_ARRIVALS

RADAR_M = 3.0 * NM_M
VERTICAL_M = 1_000.0 * FT_M
#: One runway "R", a pair separated as one "S1"/"S2", a dependent parallel pair "L1"/"L2" (1.0 NM diagonal), an
#: independent pair "I1"/"I2", all landing east, the second of each pair north of (left of) the first; "X" is a runway
#: of another direction.
SEPARATION = Separation(same_nm=3.0, speed_mps=70.0,
                        relations={frozenset(("S1", "S2")): SINGLE, frozenset(("L1", "L2")): DEPENDENT,
                                   frozenset(("I1", "I2")): INDEPENDENT},
                        spacing_nm={frozenset(("S1", "S2")): 0.1, frozenset(("L1", "L2")): 0.6,
                                    frozenset(("I1", "I2")): 1.5},
                        right_nm={("S1", "S2"): -0.1, ("S2", "S1"): 0.1, ("L1", "L2"): -0.6, ("L2", "L1"): 0.6,
                                  ("I1", "I2"): -1.5, ("I2", "I1"): 1.5},
                        diagonal_nm={frozenset(("L1", "L2")): 1.0}, wake_nm=CWT_ON_APPROACH_NM)
#: The airport and the contract every judgement here reads.
JUDGE = (SEPARATION, IFR_ARRIVALS)


def wake_at_threshold(scene: Traffic, leader: int, separation: Separation):
    """J13's loss on ``leader`` over its threshold (`step_losses`' threshold part), None without one."""
    found = [loss for loss in step_losses(scene, [leader], separation, IFR_ARRIVALS) if loss.kind == AT_THRESHOLD]
    assert len(found) <= 1
    return found[0] if found else None


def traffic(*aircraft) -> Traffic:
    """Each aircraft: (east m, north m, height m, runway, established, category[, track less course °[, metres right of
    the centreline]]); on the approach clock at its east; on its centreline, flying its course, unless said otherwise."""
    e, n, h, runway, established, category, angle, right = zip(*((*a, 0.0, 0.0)[:8] for a in aircraft))

    def said(values) -> np.ndarray:
        return np.array([x if r is not None else np.nan for x, r in zip(values, runway)], dtype=float)

    return Traffic(np.array(e, float), np.array(n, float), np.array(h, float), tuple(runway), said(e), said(angle),
                   said(right), np.array(established, bool), tuple(category))


def test_the_wake_tables_are_transcribed_as_the_order_prints_them():
    """TBL 5-5-2 is TBL 5-5-1 except the cells printed bold in the literature (larger at the threshold)."""
    larger = {pair for pair in CWT_ON_APPROACH_NM if CWT_ON_APPROACH_NM[pair] != CWT_DIRECTLY_BEHIND_NM.get(pair)}
    assert larger == {("B", "I"), ("C", "I"), ("D", "H"), ("D", "I"), ("F", "I")}
    assert all(CWT_ON_APPROACH_NM[pair] >= value for pair, value in CWT_DIRECTLY_BEHIND_NM.items())


def test_in_trail_on_one_final_is_horizontal_only_and_the_one_behind_answers():
    # F behind F 5 km on the same final: under 3 NM although 400 m apart vertically
    found = losses(traffic((-5_000, 0, 700, "R", True, "F"), (-10_000, 0, 300, "R", True, "F")), *JUDGE)
    assert [(loss.kind, loss.responsible) for loss in found] == [(IN_TRAIL, (1,))]      # the one 10 km out
    assert found[0].required_m == pytest.approx(RADAR_M)
    # 6 km: clear of 3 NM; behind a B the directly-behind wake minimum (5 NM) binds
    assert losses(traffic((-4_000, 0, 700, "R", True, "F"), (-10_000, 0, 700, "R", True, "F")), *JUDGE) == []
    wake = losses(traffic((-2_000, 0, 700, "R", True, "B"), (-10_000, 0, 700, "R", True, "F")), *JUDGE)
    assert wake[0].required_m == pytest.approx(5.0 * NM_M) and wake[0].responsible == (1,)


def test_a_pair_not_both_established_keeps_radar_or_vertical_and_the_joining_one_answers():
    joining = losses(traffic((-5_000, 0, 700, "R", True, "F"), (-9_000, 1_000, 600, "R", False, "F")), *JUDGE)
    assert [(loss.kind, loss.responsible) for loss in joining] == [(RADAR_OR_VERTICAL, (1,))]
    stacked = traffic((-5_000, 0, 700, "R", False, "F"), (-9_000, 1_000, 700 + VERTICAL_M + 1, "R", False, "F"))
    assert losses(stacked, *JUDGE) == []                                   # vertically separated
    converging = losses(traffic((0, 4_000, 900, None, False, "F"), (0, 0, 800, "R", False, "F")), *JUDGE)
    assert [(loss.relation, loss.responsible) for loss in converging] == [(NO_RUNWAY, (0, 1))]


def test_parallel_finals_dependent_by_the_diagonal_independent_not_at_all():
    diagonal = losses(traffic((-5_000, 0, 700, "L1", True, "F"), (-6_000, 1_100, 700, "L2", True, "F")), *JUDGE)
    assert [(loss.kind, loss.responsible) for loss in diagonal] == [(DIAGONAL, (1,))]
    assert diagonal[0].distance_m == pytest.approx(math.hypot(1_000, 1_100))
    assert diagonal[0].required_m == pytest.approx(1.0 * NM_M)                  # the dependent minimum
    assert losses(traffic((-5_000, 0, 700, "I1", True, "F"), (-5_100, 800, 700, "I2", True, "F")), *JUDGE) == []


def test_an_untyped_aircraft_in_trail_is_judged_on_the_radar_minimum_and_says_so():
    found = losses(traffic((-2_000, 0, 700, "R", True, None), (-7_000, 0, 700, "R", True, "F")), *JUDGE)
    assert found[0].required_m == pytest.approx(RADAR_M) and not found[0].wake_known


def test_at_the_threshold_the_established_one_next_behind_must_be_the_on_approach_wake_minimum():
    # a D over the threshold, an H 9 km behind: TBL 5-5-2 wants 6 NM (TBL 5-5-1 only 5)
    scene = traffic((0, 0, 50, "R", True, "D"), (-9_000, 0, 550, "R", True, "H"), (-12_000, 0, 700, "R", True, "H"))
    loss = wake_at_threshold(scene, 0, SEPARATION)
    assert (loss.kind, loss.j, loss.responsible, loss.relation) == (AT_THRESHOLD, 1, (1,), SAME)
    assert loss.required_m == pytest.approx(6.0 * NM_M) and loss.distance_m == pytest.approx(9_000)
    # not yet established, another runway, an untyped follower: not judged
    assert wake_at_threshold(traffic((0, 0, 50, "R", True, "D"), (-9_000, 0, 550, "R", False, "H")), 0, SEPARATION) is None
    assert wake_at_threshold(traffic((0, 0, 50, "R", True, "D"), (-9_000, 0, 550, "I1", True, "H")), 0, SEPARATION) is None
    assert wake_at_threshold(traffic((0, 0, 50, "R", True, "D"), (-9_000, 0, 550, "R", True, None)), 0, SEPARATION) is None


def test_in_trail_uses_the_directly_behind_table_and_the_one_runway_radar_minimum():
    # D before H: 5 NM directly behind (TBL 5-5-1), 6 NM only at the threshold (TBL 5-5-2)
    assert losses(traffic((0, 0, 700, "R", True, "D"), (-9_500, 0, 700, "R", True, "H")), *JUDGE) == []
    close = losses(traffic((0, 0, 700, "R", True, "D"), (-9_000, 0, 700, "R", True, "H")), *JUDGE)
    assert close[0].required_m == pytest.approx(5.0 * NM_M)
    # a pair separated as one is in trail too
    single = losses(traffic((-5_000, 0, 700, "S1", True, "F"), (-9_000, 150, 700, "S2", True, "F")), *JUDGE)
    assert [(loss.kind, loss.relation, loss.responsible) for loss in single] == [(IN_TRAIL, SINGLE, (1,))]
    # the one-runway radar minimum is the Separation's (2.5 NM where authorized, 5-5-4 j)
    reduced = Separation(same_nm=2.5, speed_mps=70.0, wake_nm=CWT_ON_APPROACH_NM)
    pair = traffic((0, 0, 700, "R", True, "F"), (-2.6 * NM_M, 0, 700, "R", True, "F"))
    assert losses(pair, reduced, IFR_ARRIVALS) == [] and losses(pair, *JUDGE)[0].required_m == pytest.approx(RADAR_M)


def test_outside_the_diagonal_or_stacked_vertically_parallel_finals_keep_separation():
    # 2.5 km apart: inside 3 NM, outside the 1.0 NM diagonal
    assert losses(traffic((-5_000, 0, 700, "L1", True, "F"), (-7_300, 1_000, 700, "L2", True, "F")), *JUDGE) == []
    stacked = traffic((-5_000, 0, 700, "L1", True, "F"), (-6_000, 1_100, 700 + VERTICAL_M + 1, "L2", True, "F"))
    assert losses(stacked, *JUDGE) == []


def test_established_on_runways_of_other_directions_is_radar_or_vertical_both_answering():
    found = losses(traffic((-3_000, 0, 700, "R", True, "F"), (-3_000, 3_000, 700, "X", True, "F")), *JUDGE)
    assert [(loss.kind, loss.relation, loss.responsible) for loss in found] == [(RADAR_OR_VERTICAL, UNRELATED, (0, 1))]


def test_the_vertical_minimum_is_1000_ft():
    below = losses(traffic((0, 4_000, 900, None, False, "F"), (0, 0, 900 + 200, "R", False, "F")), *JUDGE)
    assert below[0].vertical_m == pytest.approx(200) and below[0].relation == NO_RUNWAY
    assert losses(traffic((0, 4_000, 900, None, False, "F"), (0, 0, 900 + VERTICAL_M + 0.01, "R", False, "F")),
                  *JUDGE) == []


def test_at_the_threshold_only_the_on_approach_table_binds_and_exactly_the_minimum_is_enough():
    # F behind F: the table is blank at the threshold, so 3 km is not judged there (in trail judges it)
    assert wake_at_threshold(traffic((0, 0, 50, "R", True, "F"), (-3_000, 0, 250, "R", True, "F")), 0, SEPARATION) is None
    exactly = traffic((0, 0, 50, "R", True, "D"), (-6.0 * NM_M, 0, 550, "R", True, "H"))
    assert wake_at_threshold(exactly, 0, SEPARATION) is None
    across = wake_at_threshold(traffic((0, 0, 50, "S1", True, "D"), (-9_000, 150, 550, "S2", True, "H")), 0, SEPARATION)
    assert across.relation == SINGLE


NAN = float("nan")


@pytest.mark.parametrize("runway, along, angle, right, established", [
    (None, 0.0, NAN, NAN, False),        # on the approach clock with no runway in force
    ("R", NAN, 0.0, 0.0, False),         # a runway in force, not on the approach clock
    ("R", 0.0, NAN, 0.0, False),         # a runway in force, no track less its course
    ("R", 0.0, 0.0, NAN, False),         # a runway in force, no distance off its centreline
    (None, NAN, 0.0, NAN, False),        # a track less a course with no runway in force
    (None, NAN, NAN, 0.0, False),        # a distance off a centreline with no runway in force
    ("R", 0.0, 190.0, 0.0, False),       # a track less its course outside [-180, 180]
    ("R", 0.0, -340.0, 0.0, False),
    (None, NAN, NAN, NAN, True),         # established with no runway
])
def test_traffic_refuses_a_broken_contract(runway, along, angle, right, established):
    with pytest.raises(ValueError):
        Traffic(np.zeros(1), np.zeros(1), np.zeros(1), (runway,), np.array([along]), np.array([angle]),
                np.array([right]), np.array([established]), ("F",))


def test_turned_in_parallels_and_established_crossing_finals_are_judged_as_written():
    """The user, 2026-11-01: no visual approach is assumed. Two aircraft turned in to parallels 2,500 ft or more apart
    within 30° keep the IFR minima (radar or vertical while one joins, the diagonal once both are established on
    dependent parallels), and two aircraft established on finals of other directions keep radar or vertical (those two:
    `test_parallel_finals_dependent_by_the_diagonal_independent_not_at_all`,
    `test_established_on_runways_of_other_directions_is_radar_or_vertical_both_answering`)."""
    for runways in (("I1", "I2"), ("L1", "L2")):
        turning_in = traffic((-8_000, 0, 700, runways[0], True, "F"), (-9_000, 1_800, 800, runways[1], False, "F", 20.0,
                                                                         -500.0))
        assert [(loss.kind, loss.responsible) for loss in losses(turning_in, *JUDGE)] == [(RADAR_OR_VERTICAL, (1,))]


def test_next_behind_and_ahead_find_the_neighbours_on_the_runway_or_its_close_pair():
    scene = traffic((0, 0, 50, "S1", True, "F"), (-4_000, 150, 250, "S2", True, "F"), (-3_000, 0, 200, "S1", False, "F"),
                    (-2_000, 1_800, 150, "I1", True, "F"))
    assert next_behind(scene, 0, SEPARATION) == 1
    assert next_ahead(scene, 1, SEPARATION) == 2 and next_ahead(scene, 0, SEPARATION) is None   # established or not


def test_a_pairs_margin_is_under_1_exactly_where_it_has_lost_separation():
    """Multi-aircraft design §6.6 step 8 item 9: the go-around's reward reads each aircraft's tightest margin — the
    horizontal distance over its minimum and, where vertical separation counts, the vertical over 1,000 ft, the larger;
    a pair the rules leave alone has none."""
    random = np.random.default_rng(11)
    runways = [None, "R", "S1", "S2", "L1", "L2", "I1", "I2", "X"]
    for _ in range(2_000):
        aircraft = []
        for _ in range(3):
            runway = runways[random.integers(len(runways))]
            aircraft.append((random.uniform(-12_000, 0), random.uniform(-3_000, 3_000), random.uniform(0, 900), runway,
                             runway is not None and bool(random.integers(2)), "FDH"[random.integers(3)],
                             random.uniform(-180, 180), random.uniform(-2_000, 2_000)))
        scene = traffic(*aircraft)
        pairs = judged_pairs(scene, *JUDGE)
        assert [p.loss() for p in pairs if p.lost] == losses(scene, *JUDGE)
        assert all(p.lost == (p.margin < 1.0) for p in pairs)
        tightest = margins(pairs, 3)
        for k in range(3):
            mine = [p.margin for p in pairs if k in (p.i, p.j)]
            assert tightest[k] == (min(mine) if mine else np.inf)
    # in trail: horizontal only, against the wake minimum (F behind F: none, the radar minimum)
    trail = judged_pairs(traffic((-5_000, 0, 700, "R", True, "F"), (-5_000 - 2 * RADAR_M, 0, 0, "R", True, "F")),
                         *JUDGE)
    assert [(p.kind, p.margin) for p in trail] == [(IN_TRAIL, pytest.approx(2.0))]
    # radar or vertical: the larger of the two shares
    apart = judged_pairs(traffic((-5_000, 0, 700, "R", True, "F"), (-5_000, RADAR_M / 2, 700 + 2 * VERTICAL_M, None,
                                                                     False, "F")), *JUDGE)
    assert [(p.kind, p.margin) for p in apart] == [(RADAR_OR_VERTICAL, pytest.approx(2.0))]


def test_a_step_is_judged_once_into_its_pairs_and_its_losses():
    """`step_judged`: the instant's pairs, lost or not (`judged_pairs`), and its losses (`step_losses`: the pairs lost,
    then the on-approach wake minimum behind each aircraft over its threshold)."""
    # a D over the threshold, an H 9 km behind (lost at the threshold only), an F close behind the H (lost in trail)
    scene = traffic((0, 0, 50, "R", True, "D"), (-9_000, 0, 550, "R", True, "H"),
                    (-9_000 - RADAR_M / 2, 0, 700, "R", True, "F"))
    pairs, found = step_judged(scene, [0], *JUDGE)
    assert pairs == judged_pairs(scene, *JUDGE) and any(not p.lost for p in pairs)
    assert found == step_losses(scene, [0], *JUDGE)
    assert found == [*losses(scene, *JUDGE), wake_at_threshold(scene, 0, SEPARATION)]
    assert [x.kind for x in found].count(AT_THRESHOLD) == 1 and len(found) >= 2
    assert step_judged(scene, [], *JUDGE) == (pairs, losses(scene, *JUDGE))
