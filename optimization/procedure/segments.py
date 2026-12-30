"""Translate a canonical :class:`ProcedureConstraint` into constraints-package ``SegmentSpec``s.

The one construction of a procedure's legs for every constrained solve: the backend's multiphase
request and the batch's constrained-IAF mode both call :func:`build_constraint_segments`.

Geometry, all in the target-anchored ``(n, e)`` metric frame (origin = the LTP = the optimizer
target), matching the optimizer's Normalized decision state:

- **Final (LPV)** segment(s): from the FAF to the threshold. The FAS data block is not in the
  ProcedureConstraint, so it is derived: ``LTP = (0,0)``; the cone of the runway's length
  (`final_approach.fas_geometry.fas_course_geometry`; the length from the CIFP Runway record,
  `harvest.airports.runway_lengths_m`, as the judge's finals: architecture review 1.3, 2026-11-20 — until then the
  9023 ft floor): ``FPAP`` ``max(runway length, 9023 ft)`` past the LTP along the inbound course, ``GARP`` 1000 ft
  beyond it, ``course_width = max(350 ft, tan(1.5°)·d_GARP)`` (8260.58D Formula 3-1-1). The glidepath uses the
  procedure's coded GPA and TCH, both required (the CIFP codes no path point, so no TCH, for KRDU RW32 and KSMF RW35R:
  their constrained solves are refused, user 2026-11-04), as a straight line in space over the curved earth
  (`final_approach.glidepath`, the radius of curvature along the course at the target: architecture review 1.4).
- **Non-final** legs: an RNP box corridor (default 1.0 NM), a step-down floor from the END
  waypoint's at-or-above altitude, and a descent-gradient cap.

(At-or-below / block-altitude ceilings are a documented follow-up — only floors are enforced.)
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from geokit import FT_M, NM_M

import optimization.approach_constraints as ac
from optimization.approach_constraints import geometry as _geo
from .constraint import ProcedureConstraint
# The FAS cone (FPAP/GARP distances, course width) is defined ONCE in the data→modeling
# seam, because the learned model's final-approach corridor evaluates the same cone.
from final_approach.fas_geometry import fas_course_geometry
from final_approach.glidepath import curvature_radius_m
from trajectory_data_process.harvest.airports import runway_lengths_m
from data_roots import CIFP_FILE

_DEFAULT_RNP_NM = 1.0          # RNP APCH initial/intermediate lateral accuracy
_INTERMEDIATE_CAP_DEG = 3.0    # ≈ 318 ft/NM
_INITIAL_CAP_DEG = 4.7         # ≈ 500 ft/NM
# Defaults sourced from the approach_constraints package (the single source of truth):
# glidepath vertical-window half-tolerances, the lateral design margin, and the FAA standard
# PFAF intercept limit (data-validation check).
_DEFAULT_BELOW_M = ac.DEFAULT_GLIDEPATH_BELOW_M
_DEFAULT_ABOVE_M = ac.DEFAULT_GLIDEPATH_ABOVE_M
_DEFAULT_K_MARGIN = ac.DEFAULT_K_MARGIN
_MAX_INTERCEPT_DEG = ac.STANDARD_INTERCEPT_MAX_DEG


def _floor_alt_m(waypoint) -> float | None:
    """The at-or-above floor (m MSL) coded at a waypoint, or None."""
    alt = waypoint.altitude
    if alt is None or alt.min_ft_msl is None:
        return None
    return alt.min_ft_msl * FT_M


def _faf_index(pc: ProcedureConstraint) -> int:
    """Index of the FAF waypoint; a procedure without one is refused (every IAF path on this machine has one,
    2026-11-03: 168 paths of 64 documents)."""
    for i, wp in enumerate(pc.waypoints):
        if "FAF" in wp.role.upper():
            return i
    raise ValueError(f"procedure {pc.procedure_uid} branch {pc.branch_id}: no FAF waypoint")


@lru_cache(maxsize=None)
def _runway_lengths_m(airport: str) -> dict[str, float]:
    """Each runway end's length at ``airport`` (the CIFP Runway records), read once a process."""
    return runway_lengths_m(airport, cifp_file=CIFP_FILE)


def runway_length_m(pc: ProcedureConstraint) -> float:
    """The length of the runway ``pc`` lands on (its document's ``RW05L`` read as ``05L``); a procedure that names no
    runway is refused."""
    if pc.runway_ident is None or not pc.runway_ident.startswith("RW"):
        raise ValueError(f"procedure {pc.procedure_uid}: no runway ident (got {pc.runway_ident!r})")
    return _runway_lengths_m(pc.airport_icao)[pc.runway_ident[2:]]


def _lpv_spec(faf_ne: np.ndarray, target_lat_deg: float, target_alt_m: float, pc: ProcedureConstraint,
             below_m: float, above_m: float, prefaf_floor_m: float | None):
    if pc.glidepath is None:
        raise ValueError(f"procedure {pc.procedure_uid}: no coded glidepath angle")
    if pc.glidepath.tch_ft is None:
        raise ValueError(f"procedure {pc.procedure_uid}: no coded threshold crossing height (no CIFP path point)")
    ltp = np.array([0.0, 0.0])
    norm = float(np.hypot(faf_ne[0], faf_ne[1]))
    if norm == 0.0:
        raise ValueError(f"procedure {pc.procedure_uid}: the FAF is at the threshold")
    # inbound unit vector: from the FAF toward the LTP (= -faf_ne / |faf_ne|)
    inbound = -faf_ne / norm
    fas = fas_course_geometry(runway_length_m(pc))
    fpap = fas.d_fpap_m * inbound                      # FPAP is past the LTP, inbound direction
    garp = fas.d_garp_m * inbound                      # |LTP → GARP|
    course_width = fas.course_width_m
    gpa = pc.glidepath.angle_deg
    tch_m = pc.glidepath.tch_ft * FT_M
    # The optimizer's terminal node is pinned to the target, so the glidepath must pass through
    # the target altitude AT the threshold (d = 0): glidepath(0) = tdze + tch = target_alt.
    # Hence tdze = target_alt - tch (the target altitude is taken as the LTP+TCH aim point).
    # d_faf_m / prefaf_floor_m drive the flexible-join VERTICAL GATE (approach_constraints
    # README §4b): the glidepath window binds from the FAF toward the runway; upstream of the
    # FAF the published FAF crossing minimum applies. The GARP/LTP/FAF are collinear by
    # construction here, so the FAF's along-course distance back from the LTP is |faf_ne|.
    return ac.LpvFinalSpec(
        ltp_ne=ltp,
        fpap_ne=fpap,
        garp_ne=garp,
        course_width_m=course_width,
        tdze_m=target_alt_m - tch_m,
        tch_m=tch_m,
        # the inbound course (compass) is the bearing of ``inbound``, (n, e)
        radius_m=curvature_radius_m(target_lat_deg, float(np.degrees(np.arctan2(inbound[1], inbound[0])))),
        gpa_deg=gpa,
        below_m=below_m,
        above_m=above_m,
        d_faf_m=norm,
        prefaf_floor_m=prefaf_floor_m,
    )


def build_constraint_segments(
    pc: ProcedureConstraint,
    target_lat_deg: float,
    target_lon_deg: float,
    target_alt_m: float,
    *,
    rnp_nm: float = _DEFAULT_RNP_NM,
    k_margin: float = _DEFAULT_K_MARGIN,
    glidepath_below_m: float = _DEFAULT_BELOW_M,
    glidepath_above_m: float = _DEFAULT_ABOVE_M,
) -> list:
    """Build the ``SegmentSpec`` list from a ProcedureConstraint anchored at the target (LTP).

    Fixes are in the target ``(n,e)`` frame — the frame the optimizer solves in (it validates the
    anchoring at construction). The optimizer maps one PHASE per segment and prepends an
    unconstrained start→first-fix transition phase when the start is away from the first fix, so
    the start does NOT need to coincide with the procedure. A procedure with fewer than two
    waypoints has no leg and is refused.
    """
    wps = pc.waypoints
    if len(wps) < 2:
        raise ValueError(f"procedure {pc.procedure_uid!r} has {len(wps)} waypoint(s): no leg to constrain")
    frame = ac.TargetFrame(target_lat_deg, target_lon_deg)
    ne = [frame.to_ne(wp.lat_deg, wp.lon_deg) for wp in wps]

    faf = _faf_index(pc)
    dists = [wp.distance_from_start_m for wp in wps]
    rnp_half = rnp_nm * NM_M

    # (#6) Derive the FAS geometry ONCE, from the FAF, and share it across every final leg — the
    # FAS (FPAP/GARP/course width/glidepath) is one record per approach, not per leg. The FAF's
    # own at-or-above altitude is the published pre-FAF floor for the flexible-join gate.
    final_lpv = _lpv_spec(
        np.asarray(ne[faf], dtype=float), target_lat_deg, target_alt_m, pc, glidepath_below_m, glidepath_above_m,
        prefaf_floor_m=_floor_alt_m(wps[faf]),
    )

    # (#5) Data-validation: warn if the intermediate→final intercept at the PFAF exceeds 30°.
    if faf >= 1:
        intercept = _geo.intercept_angle_deg(
            _geo.course_bearing(ne[faf - 1], ne[faf]),   # intermediate (IF→FAF) track
            _geo.course_bearing(ne[faf], ne[-1]),        # final approach course (FAF→threshold)
        )
        if float(intercept) > _MAX_INTERCEPT_DEG:
            warnings.warn(
                f"PFAF intercept angle {float(intercept):.0f}° exceeds {_MAX_INTERCEPT_DEG:.0f}° "
                f"at '{wps[faf].ident}' — the coded procedure may be irregular.",
                stacklevel=2,
            )

    segments: list = []
    for j in range(len(wps) - 1):
        a_ne, b_ne = ne[j], ne[j + 1]
        if j >= faf:  # FAF onward -> the LPV final segment(s); share the one FAS spec
            seg = ac.SegmentSpec(
                ac.SegmentKind.FINAL_LPV,
                start_ne=a_ne,
                end_ne=b_ne,
                start_ident=wps[j].ident,
                end_ident=wps[j + 1].ident,
                k_margin=k_margin,
                lpv=final_lpv,
            )
        else:
            kind = (
                ac.SegmentKind.INTERMEDIATE
                if j == faf - 1
                else ac.SegmentKind.INITIAL
            )
            floor = _floor_alt_m(wps[j + 1])
            # "at or above the END waypoint's floor over the whole leg": the step-down covers
            # the leg's coded along-track length.
            step_downs = (
                [ac.StepDown(s_from_start_m=dists[j + 1] - dists[j], min_alt_m=floor)]
                if floor is not None
                else []
            )
            cap = _INTERMEDIATE_CAP_DEG if kind is ac.SegmentKind.INTERMEDIATE else _INITIAL_CAP_DEG
            seg = ac.SegmentSpec(
                kind,
                start_ne=a_ne,
                end_ne=b_ne,
                start_ident=wps[j].ident,
                end_ident=wps[j + 1].ident,
                k_margin=k_margin,
                halfwidth_m=rnp_half,
                step_downs=step_downs,
                max_descent_deg=cap,
            )
        segments.append(seg)
    return segments
