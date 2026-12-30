"""The shared crossing interpolation, the landing-structure test and the crossing-span marker contract."""

from __future__ import annotations

import math

import pytest

from final_approach.crossing import (
    FITTED_TAIL_KIND,
    SHORT_LINE_BRACKET_KIND,
    PlaneCrossing,
    bracket_fraction,
    interpolate_channels,
    parallel_cross_limit_m,
    plane_crossing,
    validate_crossing_span,
    within_landing_structure,
)


def test_bracket_fraction_is_the_zero_crossing_of_the_along_coordinate():
    assert bracket_fraction(-100.0, 100.0) == pytest.approx(0.5)
    assert bracket_fraction(-30.0, 90.0) == pytest.approx(0.25)
    assert bracket_fraction(0.0, 50.0) == 0.0


@pytest.mark.parametrize("before, after", [(10.0, 100.0), (-100.0, -1.0), (5.0, 5.0)])
def test_bracket_fraction_refuses_a_non_bracketing_segment(before, after):
    with pytest.raises(ValueError, match="bracket"):
        bracket_fraction(before, after)


def test_interpolate_channels_blends_linearly_and_wraps_angles_on_the_short_arc():
    before = {"alt": 100.0, "psi": math.pi - 0.1, "V": 70.0}
    after = {"alt": 90.0, "psi": -math.pi + 0.1, "V": 68.0}
    blended = interpolate_channels(
        before, after, 0.5, keys=("alt", "psi", "V"), angular_keys=("psi",)
    )
    assert blended["alt"] == pytest.approx(95.0)
    assert blended["V"] == pytest.approx(69.0)
    # Short arc across the ±π seam — a plain blend would return 0 (the long way).
    assert blended["psi"] == pytest.approx(math.pi, abs=1e-12)


def test_interpolate_channels_rejects_bad_fraction_and_unknown_angular_keys():
    state = {"psi": 0.0}
    with pytest.raises(ValueError, match="fraction"):
        interpolate_channels(state, state, 1.5, keys=("psi",))
    with pytest.raises(ValueError, match="angular"):
        interpolate_channels(state, state, 0.5, keys=("psi",), angular_keys=("gamma",))


def test_validate_crossing_span_accepts_both_kinds_and_names_the_offence():
    assert validate_crossing_span(
        {"kind": SHORT_LINE_BRACKET_KIND, "left_index": 3, "fraction": 0.4, "alt_msl_m": 120.0}, 10
    ) == SHORT_LINE_BRACKET_KIND
    assert validate_crossing_span(
        {"kind": FITTED_TAIL_KIND, "start_index": 9, "v_source": "x"}, 10
    ) == FITTED_TAIL_KIND

    with pytest.raises(ValueError, match="left_index"):
        validate_crossing_span(
            {"kind": SHORT_LINE_BRACKET_KIND, "left_index": 9, "fraction": 0.4, "alt_msl_m": 120.0}, 10
        )
    with pytest.raises(ValueError, match="fraction"):
        validate_crossing_span(
            {"kind": SHORT_LINE_BRACKET_KIND, "left_index": 3, "fraction": 0.0, "alt_msl_m": 120.0}, 10
        )
    # A bracket without a fittable line carries a null altitude; a missing or non-finite one is refused.
    assert validate_crossing_span(
        {"kind": SHORT_LINE_BRACKET_KIND, "left_index": 3, "fraction": 0.4, "alt_msl_m": None}, 10
    ) == SHORT_LINE_BRACKET_KIND
    with pytest.raises(ValueError, match="alt_msl_m is required"):
        validate_crossing_span({"kind": SHORT_LINE_BRACKET_KIND, "left_index": 3, "fraction": 0.4}, 10)
    with pytest.raises(ValueError, match="alt_msl_m must be"):
        validate_crossing_span(
            {"kind": SHORT_LINE_BRACKET_KIND, "left_index": 3, "fraction": 0.4, "alt_msl_m": math.nan}, 10
        )
    # Exactly one appended row is the current contract.
    with pytest.raises(ValueError, match="exactly one"):
        validate_crossing_span({"kind": FITTED_TAIL_KIND, "start_index": 8}, 10)
    with pytest.raises(ValueError, match="start_index"):
        validate_crossing_span({"kind": FITTED_TAIL_KIND, "start_index": 0}, 1)
    with pytest.raises(ValueError, match="kind"):
        validate_crossing_span({"kind": "surprise"}, 10)


def test_a_plane_crossing_blends_the_cross_offset_and_the_height_at_the_bracket_fraction():
    crossing = plane_crossing((-30.0, 90.0), (10.0, 50.0), (20.0, 0.0))
    assert crossing == PlaneCrossing(0.25, 20.0, 15.0)
    with pytest.raises(ValueError, match="bracket"):
        plane_crossing((10.0, 90.0), (0.0, 0.0), (0.0, 0.0))


@pytest.mark.parametrize("cross_m, height_m, inside", [
    (100.0, 100.0, True),        # on both edges: inside
    (-100.0, -100.0, True),      # below the threshold counts as within too
    (100.1, 0.0, False), (0.0, -100.1, False),
])
def test_the_landing_structure_holds_both_edges_and_both_signs(cross_m, height_m, inside):
    assert within_landing_structure(PlaneCrossing(0.5, cross_m, height_m), 100.0, 100.0) is inside


def test_a_parallel_halves_the_cross_limit_and_nothing_else_does():
    # a parallel 400 m right, the opposite end of another runway (course + 180°) 100 m left, the far end of this
    # runway on the centreline, a crossing runway 50 m off at 90°
    others = [(302.0, 400.0), (122.0, -100.0), (300.0, 0.0), (30.0, 50.0)]
    assert parallel_cross_limit_m(300.0, others, 1000.0, 5.0) == 200.0
    assert parallel_cross_limit_m(300.0, others, 150.0, 5.0) == 150.0          # the fallback caps it
    assert parallel_cross_limit_m(300.0, others, 1000.0, 1.0) == 1000.0        # 2° apart is no parallel at 1°
    assert parallel_cross_limit_m(359.0, [(3.0, -228.4)], 1000.0, 5.0) == pytest.approx(114.2)   # across north
