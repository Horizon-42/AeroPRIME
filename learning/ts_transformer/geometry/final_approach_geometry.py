"""Where a flight crosses the landing threshold ON THE FINAL (contract C3, `threshold_crossing_mask`, read by
`data/series.py`), in the threshold-anchored chart, and the geometry it stands on. Under the ``enu`` chart, with
``ψ`` the runway course (math-ENU) and ``d`` the along-course distance back from the threshold::

    d          = −(e·cos ψ + n·sin ψ)
    xt         =   e·sin ψ − n·cos ψ            + = RIGHT of the inbound course (approach_constraints.lateral's convention)
    hw(d)      =   cw · (d + d_GARP) / d_GARP   final_approach.fas_geometry, one source with the optimizer

A row is on the final when it sits inside the full-scale cone (``MEMBERSHIP_K``, floored at ``MEMBERSHIP_FLOOR_M``
near the threshold) AND its direction runs within ``ALIGNMENT_MAX_DEG`` of the course. The corridor bounds, the
soft gates, the truth gate and the crossing index of the one-tier paths were deleted on 2026-11-15 with no live caller.
"""

from __future__ import annotations

import math

import torch

from final_approach.fas_geometry import course_halfwidth_m, fas_course_geometry

# A mirror of the optimizer's intercept limit (``approach_constraints.segments.STANDARD_INTERCEPT_MAX_DEG``):
# ``optimization`` is not on this package's import path; tests/test_final_approach_geometry.py asserts they are equal.
ALIGNMENT_MAX_DEG = 30.0

MEMBERSHIP_K = 1.0            # "on the final" = inside the FULL-SCALE cone …
MEMBERSHIP_FLOOR_M = 500.0    # … or within 500 m of the centreline: the cone's HALF-width is 107 m
                              # at the threshold, and a track biased by 250–350 m must still count as on the final
_STEP_FLOOR_M = 1.0           # a shorter position step has no direction to align

FAS = fas_course_geometry()   # runway length unknown → the 9023 ft floor, as the optimizer
_COS_ALIGNMENT = math.cos(math.radians(ALIGNMENT_MAX_DEG))


def runway_axes(
    e: torch.Tensor, n: torch.Tensor, psi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(d, xt)`` of chart positions ``[B, N]`` for runway courses ``psi`` ``[B]``."""
    ue, un = torch.cos(psi).unsqueeze(-1), torch.sin(psi).unsqueeze(-1)
    return -(e * ue + n * un), e * un - n * ue


def corridor_halfwidth(d: torch.Tensor) -> torch.Tensor:
    """Full-scale LPV half-width at ``d`` back from the threshold (the LTP width past it)."""
    return course_halfwidth_m(d.clamp(min=0.0), FAS)


def alignment_cosine(v_e: torch.Tensor, v_n: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """cos of the angle between a chart direction ``[B, N]`` and the runway course."""
    ue, un = torch.cos(psi).unsqueeze(-1), torch.sin(psi).unsqueeze(-1)
    # Clamp BEFORE the square root: sqrt has an infinite gradient at zero.
    length = torch.sqrt((v_e * v_e + v_n * v_n).clamp(min=_STEP_FLOOR_M**2))
    return (v_e * ue + v_n * un) / length


def membership_halfwidth(d: torch.Tensor) -> torch.Tensor:
    """How far off the centreline a row may sit and still be "on the final"."""
    return (MEMBERSHIP_K * corridor_halfwidth(d)).clamp(min=MEMBERSHIP_FLOOR_M)


def hard_aligned(cos_align: torch.Tensor) -> torch.Tensor:
    return cos_align >= _COS_ALIGNMENT


def hard_on_final(d: torch.Tensor, xt: torch.Tensor, cos_align: torch.Tensor) -> torch.Tensor:
    return (xt.abs() <= membership_halfwidth(d)) & hard_aligned(cos_align)


def threshold_crossing_mask(
    d: torch.Tensor, xt: torch.Tensor, cos_align: torch.Tensor
) -> torch.Tensor:
    """Rows ``[B, N]`` that cross the landing threshold ON THE FINAL.

    At or past the threshold plane (``d ≤ 0``) AND on the final there — the ``on-final``
    gate itself, so the cone, its floor and the 30° alignment are read from the gate rather
    than restated beside it.

    ``d ≤ 0`` ALONE is not the crossing, and the difference is not academic (2026-09-09). A
    vectored flight's downwind runs parallel to the runway course and opposite it, several
    kilometres abeam, and passes ``d = 0`` out there — so the plane-only rule fired ABEAM.
    Measured on ``l3e_path_stretch_20260908/L3e_stack_p60s_pred_val``, 96.5 % of the vectored
    cuts it made lay more than 1 km from the threshold (median ``|xt|`` 8.7 km, a median
    1.75 km above it), while the straight-in cuts were clean (``|xt|`` p95 50 m). The cone is
    what rejects the abeam pass; the alignment is what rejects a plane crossed on a heading
    that is not the final's.

    ``cos_align`` is the caller's (`data/series.py`: the observed track's direction). ``MEMBERSHIP_FLOOR_M`` decides
    whether a row counts at all, so a straight-in carrying a lateral bias wider than 500 m reads as never having landed.
    """
    return (d <= 0.0) & hard_on_final(d, xt, cos_align)
