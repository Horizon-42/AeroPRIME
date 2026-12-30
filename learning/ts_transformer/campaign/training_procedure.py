"""The airport's procedure file of the Training view: each candidate runway's final as the procedure masks read it, one
file an airport, beside the indexes of the sets (`PROCEDURE_FILE`), which the views of every stage's sets draw. The
procedure is the runways', not a set's: the user, 2026-11-14 (a set's sample held its own copy until then, sample v6 of
stage B and v8 of stages C and D). Written by the exports of stages B, C and D (`write_procedure`) where there is none,
left as it is where it holds the same text, refused where it holds another.

Design: vocabulary.md §4 (the masks), frontend.md (the procedure layer).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from final_approach.fas_geometry import course_halfwidth_m
from labeller import training_files as stage_a_files
from vocabulary.airport import AirportGeometry, RunwayCandidate
from vocabulary.masks.procedure import PROCEDURE_MASKS, Final

#: MIRROR of the frontend's reader of the procedure file (`data/trainingProcedure.ts`); a name changes with the file's
#: shape, on both sides, in the same change. v1: per candidate the outline of the region the masks rule, the OCS floor
#: along the course, the DA point and the entry point at the FAF (heights MSL).
PROCEDURE_SCHEMA = "aeroviz-training-procedure-v1"
PROCEDURE_FILE = "procedure_v1.json"
#: The points along each final its region's outline and its OCS floor are drawn with.
OUTLINE_POINTS = 61


# ---- the procedure's limits (the views draw them, they compute none)
def runway_point(candidate: RunwayCandidate, before_m: np.ndarray, right_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The airport frame's east and north of the points ``before_m`` before the threshold along the course and ``right_m``
    right of it (the inverse of `vocabulary.airport.relative_to_runway`)."""
    course = math.radians(candidate.course_deg)
    along_e, along_n = math.sin(course), math.cos(course)
    return (candidate.threshold_e_m - before_m * along_e + right_m * along_n,
            candidate.threshold_n_m - before_m * along_n - right_m * along_e)


def placed(geometry: AirportGeometry, e: np.ndarray, n: np.ndarray) -> dict[str, list[float]]:
    lat, lon = geometry.frame.latlon_from_horizontal(e, n)
    return {"eM": stage_a_files.rounded(e, 1), "nM": stage_a_files.rounded(n, 1),
            "latDeg": stage_a_files.rounded(lat, 7), "lonDeg": stage_a_files.rounded(lon, 7)}


def procedure_block(finals: Sequence[Final]) -> list[dict[str, Any]]:
    """Each candidate's final as the procedure masks read it (`labeller.procedure`; heights MSL): the outline of its region
    (inside the FAF and the LPV cone), the OCS floor along the course inside it (its points: the outline's, and the W
    OCS's origin, where it starts to rise; its origin and angle beside them), the DA where the glidepath reaches it and
    the entry height at the FAF."""
    out = []
    for final in finals:
        geometry = final.geometry
        candidate = geometry.candidates[final.index]
        elevation = geometry.elevation_m
        before = np.linspace(0.0, final.faf_m, OUTLINE_POINTS)
        half = course_halfwidth_m(before, final.cone)
        ring_before = np.concatenate((before, before[::-1], before[:1]))
        ring_right = np.concatenate((half, -half[::-1], half[:1]))
        glidepath = final.glidepath_m(before)
        da_before = float(np.interp(final.decision_m, glidepath, before))
        floor_before = np.union1d(before, [final.ocs_origin_m])
        out.append({
            "index": final.index, "ident": candidate.ident, "fafBeforeThresholdM": round(final.faf_m, 1),
            "region": placed(geometry, *runway_point(candidate, ring_before, ring_right)),
            "ocsFloor": {"originBeforeThresholdM": round(final.ocs_origin_m, 1),
                         "angleDeg": round(math.degrees(final.ocs_angle_rad), 4),
                         "beforeThresholdM": stage_a_files.rounded(floor_before, 1),
                         **placed(geometry, *runway_point(candidate, floor_before, np.zeros_like(floor_before))),
                         "heightMslM": stage_a_files.rounded(final.ocs_m(floor_before) + elevation, 1)},
            "decision": {"beforeThresholdM": round(da_before, 1), "heightMslM": round(final.decision_m + elevation, 1),
                         **placed(geometry, *runway_point(candidate, np.array([da_before]), np.zeros(1)))},
            "entry": {"beforeThresholdM": round(final.faf_m, 1), "heightMslM": round(final.entry_m + elevation, 1),
                      **placed(geometry, *runway_point(candidate, np.array([final.faf_m]), np.zeros(1)))}})
    return out


def procedure_text(finals: Sequence[Final]) -> str:
    """The airport's procedure file (`serialise`'s text): its airport, the masks it is read by, the candidates in order
    and each one's limits (`procedure_block`)."""
    geometry = finals[0].geometry
    if [final.index for final in finals] != list(range(len(geometry.candidates))):
        raise ValueError(f"{geometry.code}: the finals are not every candidate's, in the candidates' order")
    return stage_a_files.serialise({"schema": PROCEDURE_SCHEMA, "airport": geometry.code, "masks": PROCEDURE_MASKS,
                                    "candidates": [c.ident for c in geometry.candidates],
                                    "procedure": procedure_block(finals)})


def require_procedure(training: Path, text: str) -> None:
    """The airport's procedure file can be written (`labeller.training_files.require_same_or_absent`); a run asks it of
    every airport before it writes any."""
    stage_a_files.require_same_or_absent(training / PROCEDURE_FILE, text)


def write_procedure(training: Path, text: str) -> Path:
    """The airport's procedure file, written where there is none, left where it holds ``text``, refused otherwise."""
    stage_a_files.write_same_or_absent(training / PROCEDURE_FILE, text)
    return training / PROCEDURE_FILE
