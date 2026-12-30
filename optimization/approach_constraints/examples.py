"""A synthetic, straight-in LPV approach — so the tests have something concrete.

Everything is laid out in the ``(n, e)`` frame (frame.py), with the final approach course along
``+n`` (the aircraft flies south toward the LTP at the origin). The geometry mirrors the
8260.58D FAS data block: FPAP behind the threshold, GARP 1000 ft beyond that, a 3° glidepath.
"""

from __future__ import annotations

import math

import numpy as np

from geokit import FT_M, NM_M

from .segments import LpvFinalSpec, SegmentKind, SegmentSpec, StepDown

# FAS geometry (metres along +n; e = 0 on the centerline).
_L_RWY = 3000.0
_FPAP_N = -_L_RWY
_GARP_N = -(_L_RWY + 305.0)
_D_GARP_LTP = _L_RWY + 305.0
_COURSE_WIDTH = max(350.0 * FT_M, math.tan(math.radians(1.5)) * _D_GARP_LTP)  # ≈ 106.7 m

_PFAF_N = 5.0 * NM_M
_IF_N = 10.0 * NM_M
_IAF_N = 15.0 * NM_M
_START_N = 20.0 * NM_M

_TDZE = 120.0
_TCH = 50.0 * FT_M          # ≈ 15.24 m
_GPA = 3.0


def _lpv_spec() -> LpvFinalSpec:
    return LpvFinalSpec(
        ltp_ne=np.array([0.0, 0.0]),
        fpap_ne=np.array([_FPAP_N, 0.0]),
        garp_ne=np.array([_GARP_N, 0.0]),
        course_width_m=_COURSE_WIDTH,
        tdze_m=_TDZE,
        tch_m=_TCH,
        radius_m=6_380_000.0,          # the earth's radius of curvature along the course (≈ 6,380 km)
        gpa_deg=_GPA,
        # Flexible-join vertical gate (README §4b): glidepath window binds from the PFAF toward
        # the runway; upstream the intermediate leg's 700 m floor is the published minimum.
        d_faf_m=_PFAF_N,
        prefaf_floor_m=700.0,
    )


def build_example_segments() -> list[SegmentSpec]:
    rnp1 = 1.0 * NM_M  # 1 × RNP corridor half-width (design-doc §3.2 "reference path" choice)
    pfaf = np.array([_PFAF_N, 0.0])
    return [
        SegmentSpec(SegmentKind.FEEDER, [_START_N, 0.0], [_IAF_N, 0.0],
                    "START", "IAF", halfwidth_m=rnp1, max_descent_deg=4.7),
        SegmentSpec(SegmentKind.INITIAL, [_IAF_N, 0.0], [_IF_N, 0.0],
                    "IAF", "IF", halfwidth_m=rnp1, max_descent_deg=4.7),
        SegmentSpec(SegmentKind.INTERMEDIATE, [_IF_N, 0.0], pfaf,
                    "IF", "PFAF", halfwidth_m=rnp1, max_descent_deg=3.0,
                    step_downs=[StepDown(s_from_start_m=4630.0, min_alt_m=700.0)]),
        SegmentSpec(SegmentKind.FINAL_LPV, pfaf, [0.0, 0.0],
                    "PFAF", "LTP", lpv=_lpv_spec()),
    ]
