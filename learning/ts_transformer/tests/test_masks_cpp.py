"""The seam between the masks' C++ (`simulation/vocabulary/cpp/`, the module `_masks_cpp`) and their Python faces
(`simulation/vocabulary/grammar.py`, `simulation/vocabulary/masks/procedure.py`, `prior/speaker.py`): the constants the C++ writes again, the names
and orders both sides key by, and the refusals of the binding. The rules themselves are the tests of the faces
(`test_instruction_labeller`, `test_prior_speaker`)."""
from __future__ import annotations

import numpy as np
import pytest

from vocabulary.grammar import cpp, in_force_arrays, vocabulary
from vocabulary.words import ALTITUDE, ANGLE, HEADING, SPEED, UNCHANGED, Words
from vocabulary.masks.procedure import ProcedureMasks, final_values
from ts_transformer.tests.support import instruction_spec
from ts_transformer.tests.test_prior_speaker import finals


@pytest.fixture(scope="module")
def words():
    return Words(instruction_spec())


def test_the_constants_and_names_are_the_python_ones(words):
    """The levels and bands the C++ reads are the words' own; the finals' numbers are built in the C++ field order. (The
    words' constants, the columns' order and the rules' names are checked when `vocabulary.grammar` is imported.)"""
    v = vocabulary(words)
    assert vocabulary(words) is v                                   # built once per Words
    assert v.levels[:-1] == [words.altitude_level_m(i) for i in range(words.altitude_no_level_off)]
    assert np.isnan(v.levels[-1]) and v.bands[-1] == words.altitude_tolerance_m(words.altitude_no_level_off)
    values = final_values([finals()], 2)
    assert values.shape == (1, 2, len(cpp.FINAL_FIELDS))
    final = finals()[1]
    assert values[0, 1, cpp.FINAL_FIELDS.index("faf_m")] == final.faf_m
    assert values[0, 1, cpp.FINAL_FIELDS.index("decision_m")] == final.decision_m


def test_the_binding_refuses_wrong_shapes_by_name(words):
    """Every array is checked once, in the binding: a wrong shape is a ValueError naming the array."""
    v = vocabulary(words)
    in_force = in_force_arrays([None, None])
    height, candidates = np.array([500.0, 600.0]), np.array([2, 2])
    with pytest.raises(ValueError, match="said must have the shape"):
        cpp.column_mask(v, in_force, np.zeros((2, 2), np.int64), HEADING, height, candidates, [None] * 5)
    with pytest.raises(ValueError, match="height_m must have the shape"):
        cpp.column_mask(v, in_force, np.zeros((2, 1), np.int64), HEADING, height[:1], candidates, [None] * 5)
    with pytest.raises(ValueError, match="one entry per column"):
        cpp.column_mask(v, in_force, np.zeros((2, 1), np.int64), HEADING, height, candidates, [None] * 4)
    with pytest.raises(ValueError, match="the mask of column 2"):
        cpp.column_mask(v, in_force, np.zeros((2, 1), np.int64), HEADING, height, candidates,
                        [None, None, np.ones((2, 3), bool), None, None])
    with pytest.raises(ValueError, match="in_force runway"):
        cpp.column_mask(v, (in_force[0], in_force[1][:1], *in_force[2:]), np.zeros((2, 1), np.int64), HEADING,
                        height, candidates, [None] * 5)
    masks = ProcedureMasks([finals()] * 2, words)
    values, joined, dipped, cleared, entry_low, legs, following, on_legs, reapproach, passed = masks.arrays()
    rest = (legs, following, on_legs, reapproach, passed)
    zero, nothing = np.zeros(2), np.full(2, UNCHANGED, dtype=np.int64)

    def permitted(procedure, column=ALTITUDE, speed=zero, horizon=None):
        cpp.procedure_permitted(v, column, procedure, candidates, np.zeros(2, np.int64), np.zeros(2, bool), zero, zero,
                                height, speed, nothing, nothing, horizon, False, None, None, None)

    with pytest.raises(ValueError, match="procedure finals must have the shape"):
        permitted((values[..., :-1], joined, dipped, cleared, entry_low, *rest))
    with pytest.raises(ValueError, match="procedure entry_low"):
        permitted((values, joined, dipped, cleared, entry_low[:, :1], *rest))
    with pytest.raises(ValueError, match="procedure legs must have the shape"):
        permitted((values, joined, dipped, cleared, entry_low, legs[..., :-1], following, on_legs, reapproach, passed))
    with pytest.raises(ValueError, match="procedure next"):
        permitted((values, joined, dipped, cleared, entry_low, legs, following[..., None], on_legs, reapproach, passed))
    with pytest.raises(ValueError, match="procedure on_legs"):
        permitted((values, joined, dipped, cleared, entry_low, legs, following, on_legs[:1], reapproach, passed))
    with pytest.raises(ValueError, match="procedure reapproach"):
        permitted((values, joined, dipped, cleared, entry_low, legs, following, on_legs, reapproach[:1], passed))
    with pytest.raises(ValueError, match="procedure passed"):
        permitted((values, joined, dipped, cleared, entry_low, legs, following, on_legs, reapproach, passed[:1]))
    with pytest.raises(ValueError, match="ground_speed_mps must have the shape"):
        permitted((values, joined, dipped, cleared, entry_low, *rest), HEADING, zero[:1], 8.0)
    with pytest.raises(ValueError, match="altitude_in_force must have the shape"):
        cpp.procedure_permitted(v, ALTITUDE, masks.arrays(), candidates, np.zeros(2, np.int64), np.zeros(2, bool),
                                zero, zero, height, zero, nothing[:1], nothing, None, False, None, None, None)
    with pytest.raises(ValueError, match="levels and bands"):
        cpp.Vocabulary(levels=[1.0, float("nan")], bands=[1.0], no_level_off=1, n_descent=1, angle_climb=2,
                       class_counts=[0, 1, 2, 3, 4], heading_relative_deg=[0.0], angle_deg=[0.0, 3.0, -1.0])
    with pytest.raises(ValueError, match="one angle per heading class"):
        cpp.Vocabulary(levels=[1.0, float("nan")], bands=[1.0, 1.0], no_level_off=1, n_descent=1, angle_climb=2,
                       class_counts=[0, 2, 2, 3, 4], heading_relative_deg=[0.0], angle_deg=[0.0, 3.0, -1.0])
    with pytest.raises(ValueError, match="one angle per angle class"):
        cpp.Vocabulary(levels=[1.0, float("nan")], bands=[1.0, 1.0], no_level_off=1, n_descent=1, angle_climb=2,
                       class_counts=[0, 1, 2, 3, 4], heading_relative_deg=[0.0], angle_deg=[0.0, 3.0])


def test_the_procedure_masks_refuse_a_runway_beyond_the_candidates_and_other_columns(words):
    masks = ProcedureMasks([finals()], words)
    at = (np.array([0.0]), np.array([0.0]), np.array([500.0]), np.array([70.0]), np.array([UNCHANGED]),
          np.array([UNCHANGED]))
    with pytest.raises(IndexError, match="beyond an aircraft's candidates"):
        masks.permitted(ALTITUDE, np.array([2]), np.array([False]), *at)
    with pytest.raises(ValueError, match="rule the heading, altitude and angle columns"):
        masks.permitted(SPEED, np.array([0]), np.array([False]), *at)
    assert ProcedureMasks.columns == (HEADING, ALTITUDE, ANGLE)
