"""The final segment's vertical gate around the FAF (README §4b), through the optimizer's entry point."""

from dataclasses import replace

import numpy as np

from optimization.approach_constraints import examples
from optimization.approach_constraints.segments import segment_violations_from_components
from optimization.approach_constraints.vertical import glidepath_altitude


def _row(viol, suffix):
    return np.ravel(viol[[k for k in viol if k.endswith(suffix)][0]])


def test_vertical_gate_binds_the_glidepath_only_inside_the_faf():
    # With d_faf_m set, the glidepath window binds only from the FAF toward the runway; UPSTREAM of the FAF (an early
    # FAC join) the published pre-FAF floor applies.
    final = examples.build_example_segments()[-1]        # d_faf_m = PFAF, prefaf_floor = 700 m
    lpv = final.lpv
    d_faf = lpv.d_faf_m
    # Two nodes ON the course: one 4 km UPSTREAM of the FAF at 720 m — above the 700 m floor but below the extended
    # glidepath window — and one downstream 100 m below the glidepath (below_m = 60).
    n = np.array([d_faf + 4000.0, d_faf - 2000.0])
    e = np.zeros(2)
    h = np.array([720.0, float(glidepath_altitude(d_faf - 2000.0, lpv)) - 100.0])
    viol = segment_violations_from_components(final, n, e, h, np.zeros(2))
    low, floor = _row(viol, "glidepath_low"), _row(viol, "prefaf_floor")
    assert low[0] <= 0.0          # upstream: the window does not bind
    assert low[1] > 0.0           # downstream: 100 m low is a violation
    assert floor[0] <= 0.0        # upstream: above the published floor
    assert floor[1] <= 0.0        # downstream: the floor row is inactive

    below_floor = segment_violations_from_components(
        final, np.array([d_faf + 4000.0]), np.zeros(1), np.array([600.0]), np.zeros(1))
    assert _row(below_floor, "prefaf_floor")[0] > 0.0    # 600 m < the 700 m floor

    # Without d_faf_m: no floor row, and the window binds everywhere.
    ungated = replace(final, lpv=replace(lpv, d_faf_m=None, prefaf_floor_m=None))
    viol_off = segment_violations_from_components(ungated, n, e, h, np.zeros(2))
    assert not any(k.endswith("prefaf_floor") for k in viol_off)
    assert _row(viol_off, "glidepath_low")[0] > 0.0
