"""The threshold crossing on the final (contract C3, `threshold_crossing_mask`, read by `data/series.py`) and the
geometry it stands on — the runway axes, the cone and the alignment, the optimizer's, checked side by side."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TS_DIR.parents[1]
OPTIMIZATION_DIR = REPO_ROOT / "optimization"
for path in (REPO_ROOT, OPTIMIZATION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ts_transformer.geometry.final_approach_geometry as fag  # noqa: E402
from approach_constraints import lateral, segments  # noqa: E402
from approach_constraints.segments import LpvFinalSpec  # noqa: E402


def _lpv(psi: float) -> LpvFinalSpec:
    # approach_constraints works in (n, e); the GARP/FPAP sit PAST the LTP along the course.
    inbound_ne = np.array([math.sin(psi), math.cos(psi)])
    return LpvFinalSpec(
        ltp_ne=np.zeros(2),
        fpap_ne=fag.FAS.d_fpap_m * inbound_ne,
        garp_ne=fag.FAS.d_garp_m * inbound_ne,
        course_width_m=fag.FAS.course_width_m,
        tdze_m=100.0 - 17.0,
        tch_m=17.0,
        gpa_deg=3.0,
    )


def test_the_mirrored_constants_equal_the_optimizer_defaults():
    assert fag.ALIGNMENT_MAX_DEG == segments.STANDARD_INTERCEPT_MAX_DEG


@pytest.mark.parametrize("psi_deg", [45.0, -135.0, 0.0, 100.0])
def test_axes_and_halfwidth_agree_with_approach_constraints(psi_deg):
    psi = math.radians(psi_deg)
    lpv = _lpv(psi)
    rng = np.random.default_rng(int(psi_deg) + 1000)
    e = rng.uniform(-20_000, 20_000, size=200)
    n = rng.uniform(-20_000, 20_000, size=200)
    d_torch, xt_torch = fag.runway_axes(
        torch.tensor(e)[None], torch.tensor(n)[None], torch.tensor([psi], dtype=torch.float64)
    )
    d_ref = lateral.fac_distance_to_ltp(n, e, lpv)
    xt_ref = lateral.fac_cross_track(n, e, lpv)
    assert np.allclose(d_torch[0].numpy(), d_ref, atol=1e-6)
    # approach_constraints measures cross-track from the GARP→LTP axis (which runs
    # opposite to the inbound course), so its sign convention lands on the same side as
    # this chart's and the readouts': positive to the RIGHT of the inbound course.
    assert np.allclose(xt_torch[0].numpy(), xt_ref, atol=1e-6)

    upstream = d_ref >= 0.0
    hw_ref = lateral.lpv_course_halfwidth(n[upstream], e[upstream], lpv)
    hw_torch = fag.corridor_halfwidth(d_torch[0][torch.tensor(upstream)])
    assert np.allclose(hw_torch.numpy(), hw_ref, rtol=1e-9)


def test_the_cone_holds_its_width_past_the_threshold():
    past = torch.tensor([[-500.0, 0.0, 500.0]])
    assert torch.allclose(fag.corridor_halfwidth(past)[0, :2], torch.full((2,), fag.FAS.course_width_m))


def test_on_final_membership_wants_the_cone_and_the_heading():
    psi = torch.tensor([0.0])                       # course along +e
    d = torch.tensor([[10_000.0, 10_000.0, 10_000.0, 10_000.0]])
    hw = fag.corridor_halfwidth(d)
    xt = torch.tensor([[0.0, 0.0, 3.0 * hw[0, 0], 0.0]])
    v_e = torch.tensor([[70.0, -70.0, 70.0, 70.0]])
    v_n = torch.tensor([[0.0, 0.0, 0.0, 70.0]])     # 4th row: 45° off course
    cos_align = fag.alignment_cosine(v_e, v_n, psi)
    hard = fag.hard_on_final(d, xt, cos_align)
    assert hard.tolist() == [[True, False, False, False]]


def test_the_threshold_crossing_is_the_plane_AND_the_final_scoped_to_the_first_run():
    """Where a trajectory LANDS.

    Four flights, hand-placed, with the alignment passed in directly:

    * a straight-in that overshoots: the crossing is the first row past the plane;
    * a DOWNWIND — parallel to the course, opposite it, 8 km abeam — that passes ``d = 0``
      out there. The plane-only rule cut every one of those; the cone rejects it;
    * one that crosses the plane WIDE of the cone and only then comes inside — its four
      rows straddle ``MEMBERSHIP_FLOOR_M`` (900 and 700 m out, then 400 and 200 m in), which
      past the plane IS the cone: the crossing is where it is on the final, not where it
      passed the plane;
    * one aligned across the plane and briefly off course after it: the run ends at the row
      that leaves the final, not at the end of the record.
    """
    d = torch.tensor([
        [3_000.0, 1_000.0, -200.0, -900.0],       # straight in, over the threshold
        [-2_000.0, -1_000.0, 0.0, 1_000.0],       # downwind: d RISES through zero, abeam
        [-100.0, -300.0, -600.0, -900.0],         # past the plane, wide, then inside
        [500.0, -100.0, -200.0, -800.0],          # crosses, wanders off course, comes back
    ])
    xt = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [8_000.0, 8_000.0, 8_000.0, 8_000.0],
        [900.0, 700.0, 400.0, 200.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    cos_align = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0, -1.0],                 # flying the reciprocal
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 0.5, 1.0],                     # 60° off on the third row
    ])
    crossing = fag.threshold_crossing_mask(d, xt, cos_align)
    assert crossing.tolist() == [
        [False, False, True, True],
        [False, False, False, False],
        [False, False, True, True],
        [False, True, False, True],
    ]
