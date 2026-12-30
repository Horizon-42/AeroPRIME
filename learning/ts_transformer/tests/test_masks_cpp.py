"""The seam between the masks' C++ (`simulation/vocabulary/cpp/`, the module `_masks_cpp`) and their Python faces
(`simulation/vocabulary/grammar.py`, `simulation/vocabulary/masks/procedure.py`): the constants the C++ writes again,
the names and orders both sides key by, and the refusals of the binding. The rules themselves are the tests of the
faces (`test_instruction_labeller`, `test_procedure_masks`)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vocabulary.grammar import cpp, in_force_arrays, vocabulary
from vocabulary.words import ALTITUDE, HEADING, SPEED, UNCHANGED, Words
from vocabulary.masks.contracts import PROCEDURE_RULES, Rule
from vocabulary.masks.procedure import ALWAYS_ON, ProcedureMasks, ProcedureRules, final_values
from ts_transformer.tests.support import DUE_S, instruction_spec
from ts_transformer.tests.test_procedure_masks import finals


def step_reach(lower: float, upper: float) -> tuple:
    """One level aircraft's reach as `later_masks` takes it: [lower, upper], its path angle (0) and the reach's model."""
    return np.array([lower]), np.array([upper]), np.array([0.0]), 8.0, 1.524, -10.5, 7.0


@pytest.fixture(scope="module")
def words():
    return Words(instruction_spec())


def test_the_constants_and_names_are_the_python_ones(words):
    """The levels, bands and band edges the C++ reads are the words' own; the finals' numbers are built in the C++
    field order. (The words' constants, the columns' order and the rules' names are checked when `vocabulary.grammar`
    is imported.)"""
    v = vocabulary(words)
    assert vocabulary(words) is v                                   # built once per Words
    from vocabulary.words import ANGLE_CLASSES

    levels = range(ANGLE_CLASSES, words.n_altitude_classes)       # an angle class has no level: NaN
    assert all(math.isnan(x) for x in v.levels[:ANGLE_CLASSES] + v.bands[:ANGLE_CLASSES])
    assert v.levels[ANGLE_CLASSES:] == [words.altitude_level_m(i) for i in levels]
    assert v.bands[ANGLE_CLASSES:] == [words.altitude_tolerance_m(i) for i in levels]
    values = final_values([finals()], 2)
    assert values.shape == (1, 2, len(cpp.FINAL_FIELDS))
    final = finals()[1]
    assert values[0, 1, cpp.FINAL_FIELDS.index("faf_m")] == final.faf_m
    assert values[0, 1, cpp.FINAL_FIELDS.index("decision_m")] == final.decision_m


def test_the_cpp_rules_are_the_contracts_rules():
    """The C++ `Rule` (`procedure.hpp`) is a MIRROR of `vocabulary.masks.contracts.Rule`'s procedure rules: the same
    names and numbers."""
    assert dict(cpp.RULES) == {rule.name: int(rule) for rule in PROCEDURE_RULES}


def test_the_binding_refuses_wrong_shapes_by_name(words):
    """Every array is checked once, in the binding: a wrong shape is a ValueError naming the array."""
    v = vocabulary(words)
    in_force = in_force_arrays([None, None])
    height, candidates, nan2 = np.array([500.0, 600.0]), np.array([2, 2]), np.full(2, np.nan)
    reach = (nan2, nan2, nan2, nan2)
    with pytest.raises(ValueError, match="said must have the shape"):
        cpp.column_mask(v, in_force, np.zeros((2, 2), np.int64), HEADING, reach, candidates, [None] * 4)
    with pytest.raises(ValueError, match="angle lowest must have the shape"):
        cpp.column_mask(v, in_force, np.zeros((2, 1), np.int64), HEADING, (nan2, nan2, nan2[:1], nan2), candidates,
                        [None] * 4)
    with pytest.raises(ValueError, match="one entry per column"):
        cpp.column_mask(v, in_force, np.zeros((2, 1), np.int64), HEADING, reach, candidates, [None] * 5)
    with pytest.raises(ValueError, match="the mask of column 2"):
        cpp.column_mask(v, in_force, np.zeros((2, 1), np.int64), HEADING, reach, candidates,
                        [None, None, np.ones((2, 3), bool), None])
    with pytest.raises(ValueError, match="in_force runway"):
        cpp.column_mask(v, (in_force[0], in_force[1][:1], *in_force[2:]), np.zeros((2, 1), np.int64), HEADING,
                        reach, candidates, [None] * 4)
    with pytest.raises(ValueError, match="a column is 0..3"):
        cpp.column_mask(v, in_force, np.zeros((2, 4), np.int64), 4, reach, candidates, [None] * 4)
    masks = ProcedureMasks([finals()] * 2, words, ProcedureRules(due_s=DUE_S))
    values, joined, dipped, cleared, entry_low, legs, following, on_legs, reapproach = masks.arrays()
    rest = (legs, following, on_legs, reapproach)
    zero, nothing = np.zeros(2), np.full(2, UNCHANGED, dtype=np.int64)

    def permitted(procedure, column=ALTITUDE, speed=zero, horizon=None, rules=None):
        cpp.procedure_permitted(v, column, procedure, candidates, np.zeros(2, np.int64), np.zeros(2, bool), zero, zero,
                                height, speed, nothing,
                                rules or ProcedureRules(ALWAYS_ON | ({Rule.LPV_CONE} if horizon else set()),
                                                        horizon, due_s=DUE_S).values())

    with pytest.raises(ValueError, match="procedure finals must have the shape"):
        permitted((values[..., :-1], joined, dipped, cleared, entry_low, *rest))
    with pytest.raises(ValueError, match="procedure entry_low"):
        permitted((values, joined, dipped, cleared, entry_low[:, :1], *rest))
    with pytest.raises(ValueError, match="procedure legs must have the shape"):
        permitted((values, joined, dipped, cleared, entry_low, legs[..., :-1], following, on_legs, reapproach))
    with pytest.raises(ValueError, match="procedure next"):
        permitted((values, joined, dipped, cleared, entry_low, legs, following[..., None], on_legs, reapproach))
    with pytest.raises(ValueError, match="procedure on_legs"):
        permitted((values, joined, dipped, cleared, entry_low, legs, following, on_legs[:1], reapproach))
    with pytest.raises(ValueError, match="procedure reapproach"):
        permitted((values, joined, dipped, cleared, entry_low, legs, following, on_legs, reapproach[:1]))
    with pytest.raises(ValueError, match="ground_speed_mps must have the shape"):
        permitted((values, joined, dipped, cleared, entry_low, *rest), HEADING, zero[:1], 8.0)
    with pytest.raises(ValueError, match="altitude_in_force must have the shape"):
        cpp.procedure_permitted(v, ALTITUDE, masks.arrays(), candidates, np.zeros(2, np.int64), np.zeros(2, bool),
                                zero, zero, height, zero, nothing[:1], ProcedureRules(due_s=DUE_S).values())
    with pytest.raises(ValueError, match="the heading and altitude columns"):
        permitted(masks.arrays(), SPEED)
    for wrong in ({**ProcedureRules(due_s=DUE_S).values(), "straight_climb": True}, {"rules": [1]},     # a key more, keys missing
                  {**ProcedureRules(due_s=DUE_S).values(), "rules": [7]}, {**ProcedureRules(due_s=DUE_S).values(), "rules": [12]},
                  {**ProcedureRules(due_s=DUE_S).values(), "rules": [17]}):                              # no such rule
        with pytest.raises(ValueError, match="rule"):
            permitted(masks.arrays(), rules=wrong)
    with pytest.raises(ValueError, match="one count per column"):
        cpp.Vocabulary(levels=[1.0], bands=[1.0], lowers=[0.0], widths=[2.0], class_counts=[0, 1, 1, 1, 1],
                       heading_relative_deg=[0.0])
    with pytest.raises(ValueError, match="one value per altitude class"):
        cpp.Vocabulary(levels=[1.0, 2.0], bands=[1.0], lowers=[0.0, 1.5], widths=[1.5, 1.0], class_counts=[0, 1, 2, 3],
                       heading_relative_deg=[0.0])
    with pytest.raises(ValueError, match="one angle per heading class"):
        cpp.Vocabulary(levels=[1.0], bands=[1.0], lowers=[0.0], widths=[2.0], class_counts=[0, 2, 1, 3],
                       heading_relative_deg=[0.0])


def test_the_procedure_masks_refuse_a_runway_beyond_the_candidates_and_other_columns(words):
    masks = ProcedureMasks([finals()], words, ProcedureRules(due_s=DUE_S))
    at = (np.array([0.0]), np.array([0.0]), np.array([500.0]), np.array([70.0]), np.array([UNCHANGED]))
    with pytest.raises(IndexError, match="beyond an aircraft's candidates"):
        masks.permitted(ALTITUDE, np.array([2]), np.array([False]), *at)
    with pytest.raises(ValueError, match="rule the heading and altitude columns"):
        masks.permitted(SPEED, np.array([0]), np.array([False]), *at)
    assert ProcedureMasks.columns == (HEADING, ALTITUDE)
    floor, ceiling = masks.bounds(np.array([0]), np.array([False]), *at)
    assert floor.shape == ceiling.shape == (1,) and not math.isnan(floor[0])


def test_a_floor_and_a_ceiling_closer_than_every_ramp_permit_no_angle():
    """`reach::angle_interval_deg`: where no angle keeps both its ramp's lowest point above the floor and its highest
    under the ceiling (here 3.85 m apart at 80 m/s from a 3° descent: every ramp spreads wider), the interval is
    empty — not the one angle the floor's bisection stops at (the 2026-12-07 review: (2.8068, 2.8068), whose ramp
    peaks 1.27 m above the ceiling)."""
    from vocabulary.reach import angle_interval_deg, ramp_height_m, stop_height_m

    h, v, gamma, seconds, a, angles, bounds = 1000.0, 80.0, 3.0, 2.0, 1.5, (-15.0, 10.0), (986.76, 990.61)
    assert angle_interval_deg(h, v, gamma, seconds, a, angles, bounds) == (math.inf, -math.inf)
    for angle in np.linspace(-15.0, 10.0, 501):                     # none would do
        ramp = [ramp_height_m(h, v, gamma, float(angle), seconds * k / 50) for k in range(1, 51)]
        heights = [*ramp, stop_height_m(ramp[-1], v, float(angle), a)]
        assert not (min(heights) >= bounds[0] and max(heights) <= bounds[1])


def test_an_angle_class_keeps_its_ramp_within_the_bounds_and_a_level_class_holds(words):
    """The two kinds of an altitude class (`Words`, THE TWO KINDS; stage B handover §2.4): an aircraft descending at 6°
    and 70 m/s, 70 m above a floor, may say a level class anywhere above the floor, reached in one step or not (the
    executor captures it), and an angle class only at the angles whose ramp and stop point stay above the floor
    (`reach::angle_interval_deg`): the steepest ones are cut. The masks permit the classes by their own kind's
    interval; a value said outside it is out of reach; a row may hold either kind (no position said)."""
    from vocabulary.grammar import InForce, Reach, Ungrammatical, apply, column_mask
    from vocabulary.reach import angle_interval_deg, ramp_height_m, stop_height_m, step_angles_deg
    from vocabulary.words import ANGLE_CLASSES, CLIMB, DESCENT, LEVEL_FLIGHT

    h, v, gamma, seconds, a, angles = 400.0, 70.0, 6.0, 8.0, 1.524, (-10.5, 7.0)
    floor = h - 70.0
    step = step_angles_deg(v, gamma, seconds, a, angles)
    kept = angle_interval_deg(h, v, gamma, seconds, a, angles, (floor, math.nan))
    assert step[0] == kept[0] < kept[1] < step[1]                  # the ramp cuts the steepest angles
    for angle, inside in ((kept[1], True), (kept[1] + 0.05, False)):
        end = ramp_height_m(h, v, gamma, angle, seconds)
        assert (min(end, stop_height_m(end, v, angle, a)) >= floor - 1e-6) == inside
    level = (floor, math.nan)                                      # a level class: the bounds alone
    heights = Reach(*level, *kept)
    joined = [InForce(0, False, UNCHANGED, DESCENT, UNCHANGED, 0)]
    mask = column_mask(joined, np.array([[UNCHANGED, UNCHANGED]]), ALTITUDE,
                       tuple(np.array([x]) for x in heights), [2], words)[0, 1:]       # [classes…]
    top, bottom = words.lower[ALTITUDE] + words.width[ALTITUDE], words.lower[ALTITUDE]
    n = ANGLE_CLASSES
    expected = np.concatenate(((top[:n] >= kept[0]) & (bottom[:n] <= kept[1]), top[n:] >= level[0]))
    expected[DESCENT] = False                                      # rule 7: the class in force is not said again
    assert mask.tolist() == expected.tolist()
    assert mask[LEVEL_FLIGHT] and mask[CLIMB]                     # a = 1.524: the step turns 10°
    # a value said: an angle steeper than the interval is out of reach, a level above the floor is not
    index, position = words.angle_word(kept[1] + 0.5)
    with pytest.raises(Ungrammatical, match="out of reach"):
        apply(joined[0], [UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED], words, 2, position, heights)
    apply(joined[0], [UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED], words, 2,
          words.band_position(ALTITUDE, DESCENT, kept[1] - 0.5), heights)
    word, position = words.level_word(floor + 100.0)
    apply(joined[0], [UNCHANGED, UNCHANGED, word, UNCHANGED], words, 2, position, heights)
    # holding: no position said, under either kind
    apply(joined[0], [UNCHANGED] * 4, words, 2)
    apply(InForce(0, False, UNCHANGED, words.level_class(words.altitude_index(h)), UNCHANGED, 0), [UNCHANGED] * 4,
          words, 2)


def test_the_top_of_the_grid_is_a_ceiling_of_both_kinds(words):
    """`Vocabulary::top_m` (the user, 2026-12-06: the open top band deleted, the grid top a real ceiling): an aircraft
    climbing at 6° and 100 m/s 60 m under the top, with no procedure rule bounding it, has the top as the level classes'
    upper end and the procedure's floor as their lower end, the steepest climbs cut from its angles (the ramp and the
    stop point after it must stay under the top), and the procedure masks' ceiling is the top."""
    from vocabulary.reach import angle_interval_deg, reach_m, step_angles_deg

    v = vocabulary(words)
    top = float(words.lower[ALTITUDE][-1] + words.width[ALTITUDE][-1])
    h, speed, gamma = top - 60.0, 100.0, -6.0                       # climbing: descending positive
    lower, upper = reach_m(h, speed, gamma, 8.0, 1.524, (-10.5, 7.0))
    assert upper > top
    rules = ProcedureRules(due_s=DUE_S)
    masks = ProcedureMasks([finals()], words, rules)
    e, n = np.array([-30_000.0]), np.array([0.0])
    masks.track(e, n, np.array([h]), np.array([False]))
    reach = (np.array([lower]), np.array([upper]), np.array([gamma]), 8.0, 1.524, -10.5, 7.0)
    _, _, (low, high, lowest, steepest) = cpp.later_masks(
        v, in_force_arrays([None]), np.array([h]), reach, np.array([2]), masks.arrays(), e, n, np.array([speed]),
        rules.values(), [None] * 4, np.array([0], dtype=np.int64))
    floor, ceiling = masks.bounds(np.array([0]), np.array([False]), e, n, np.array([h]), np.array([speed]),
                                  np.array([UNCHANGED]))
    assert float(ceiling[0]) == pytest.approx(top) and float(floor[0]) < lower
    assert float(high[0]) == pytest.approx(top) and float(low[0]) == pytest.approx(float(floor[0]))
    step = step_angles_deg(speed, gamma, 8.0, 1.524, (-10.5, 7.0))
    assert step[0] < float(lowest[0]) <= float(steepest[0]) == pytest.approx(step[1])
    assert (float(lowest[0]), float(steepest[0])) == pytest.approx(
        angle_interval_deg(h, speed, gamma, 8.0, 1.524, (-10.5, 7.0), (float(floor[0]), top)))


def test_a_stop_point_within_the_bounds_leaves_a_level_target_and_every_angle_permitted_stays_within(words):
    """THE STOP-POINT INVARIANT (stage B handover §2.4): wherever the aircraft and its stop point lie within the floor
    and the ceiling, the level classes have a target — so a row always has a word (D62) —, and every angle the angle
    classes permit keeps its ramp's end and the stop point after it within them (an empty interval leaves the level
    classes). Random states, both directions. (That every word permitted keeps the next row so: `test_autopilot`, flown
    by the executor.)"""
    from vocabulary.reach import angle_interval_deg, ramp_height_m, reach_m, stop_height_m

    rng = np.random.default_rng(0)
    seconds, a, angles = 8.0, 1.524, (-10.5, 7.0)
    some = 0
    for _ in range(2000):
        h, v, gamma = rng.uniform(100, 5000), rng.uniform(50, 160), rng.uniform(-10, 7)
        stop = stop_height_m(h, v, gamma, a)
        floor = min(h, stop) - rng.uniform(0, 200)
        ceiling = max(h, stop) + rng.uniform(0, 200)
        lower, upper = reach_m(h, v, gamma, seconds, a, angles)
        assert max(lower, floor) <= min(upper, ceiling)
        lowest, steepest = angle_interval_deg(h, v, gamma, seconds, a, angles, (floor, ceiling))
        if lowest > steepest:
            continue
        some += 1
        for angle in rng.uniform(lowest, steepest, 3):
            end = ramp_height_m(h, v, gamma, angle, seconds)
            assert lower - 1e-6 <= end <= upper + 1e-6               # the ramp ends within the reach
            after = stop_height_m(end, v, angle, a)
            assert floor - 1e-6 <= min(end, after) and max(end, after) <= ceiling + 1e-6
    assert some > 1000


def test_a_floor_out_of_reach_is_the_highest_height_the_step_reaches(words):
    """`within_reach` (`procedure.hpp`; the user, 2026-12-06): where the step cannot reach the procedure's floor — an
    aircraft 100 m under rule 1's OCS, 5 km before "09"'s threshold, whose step reaches 50 m under it at most — the floor is
    the highest height the step reaches, the procedure's altitude mask permits the classes reaching it (the reach's
    ceiling is grammar rule 3's), and the level classes' lower end is that one height (their upper the top of the
    grid); where the step reaches the floor, the floor stands."""
    v = vocabulary(words)
    final = finals()[0]
    ocs = float(final.ocs_m(np.array(5_000.0 - 70.0 * DUE_S)))
    rules = ProcedureRules(due_s=DUE_S)

    def later(height, lower, upper):
        masks = ProcedureMasks([finals()], words, rules)
        e, n = np.array([-5_000.0]), np.array([0.0])
        masks.track(e, n, np.array([height]), np.array([False]))
        procedure, _, (low, high, _, _) = cpp.later_masks(
            v, in_force_arrays([None]), np.array([height]), step_reach(lower, upper), np.array([2]),
            masks.arrays(), e, n, np.array([70.0]), rules.values(), [None] * 4, np.array([0], dtype=np.int64))
        return procedure[ALTITUDE][0], float(low[0]), float(high[0])

    reached = ocs - 50.0
    top = float(words.lower[ALTITUDE][-1] + words.width[ALTITUDE][-1])
    said, low, high = later(ocs - 100.0, ocs - 150.0, reached)
    assert low == reached and high == pytest.approx(top)
    from vocabulary.words import ANGLE_CLASSES

    upper = (words.lower[ALTITUDE] + words.width[ALTITUDE])[ANGLE_CLASSES:]
    # the level classes by their band; the angle classes are left to grammar rule 3's angles
    assert said[1 + ANGLE_CLASSES:].tolist() == (upper >= reached).tolist() and not said[1:].all()
    assert said[1: 1 + ANGLE_CLASSES].all()
    said, low, high = later(ocs - 10.0, ocs - 100.0, ocs + 100.0)
    assert low == pytest.approx(ocs) and high == pytest.approx(top)


def test_a_ceiling_under_the_reach_is_its_lowest_height_and_a_floor_above_a_ceiling_wins(words):
    """`within_reach`'s other two parts, on a go-around row 5 km before "09"'s threshold under the missed approach
    altitude M (rule 13: the ceiling M, the floor the height now): a step whose lowest height is above M gives the level
    classes' upper end that lowest height; and
    where M lies under rule 1's floor (a final whose M is published under its OCS), the floor wins — the ceiling is
    raised to it."""
    from vocabulary.grammar import InForce
    from ts_transformer.tests.test_procedure_masks import GO_AROUND_RULES
    from vocabulary.masks.procedure import Final
    from vocabulary.words import RUNWAY_GO_AROUND
    from final_approach.fas_geometry import fas_course_geometry
    from ts_transformer.tests.support import parallel_airport
    from ts_transformer.tests.test_procedure_masks import FAF_M

    v = vocabulary(words)
    rules = ProcedureRules(ALWAYS_ON | GO_AROUND_RULES, 8.0, due_s=DUE_S)
    joined = InForce(0, False, UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)

    def later(airport_finals, height, lower, upper):
        masks = ProcedureMasks([airport_finals], words, rules)
        e, n = np.array([-5_000.0]), np.array([0.0])
        masks.track(e, n, np.array([height]), np.array([False]))
        _, _, (low, high, _, _) = cpp.later_masks(
            v, in_force_arrays([joined]), np.array([height]), step_reach(lower, upper), np.array([2]),
            masks.arrays(), e, n, np.array([70.0]), rules.values(), [None] * 4,
            np.array([RUNWAY_GO_AROUND], dtype=np.int64))
        return float(low[0]), float(high[0])

    missed = finals()[0].missed_m
    low, high = later(finals(), 200.0, missed + 20.0, missed + 100.0)        # under M, the step reaches above it
    assert low == pytest.approx(200.0) and high == missed + 20.0
    ocs = float(finals()[0].ocs_m(np.array(5_000.0 - 70.0 * DUE_S)))
    low_m = tuple(Final(parallel_airport(), k, FAF_M, fas_course_geometry(3000.0), (), ocs - 50.0) for k in range(2))
    low, high = later(low_m, ocs - 80.0, ocs - 120.0, ocs + 100.0)          # M under the OCS: the floor wins
    assert low == pytest.approx(ocs) and high == pytest.approx(ocs)
