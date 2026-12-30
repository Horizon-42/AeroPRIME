"""An aircraft against a runway, and established on its final: the geometric definition (the two-tier design's D92,
post_training §3) of the optimizer's judge (`optimization/traffic/runways.py`); the two-tier scene reads its angle limit
and `relative_to_threshold`, and computes the final's region in C++ (`prior/procedure.Final.inside`, code review §5.5),
the same region as `inside_final` (`ts_transformer/tests/test_prior_speaker.py`, the region test).

An aircraft is on the final of its runway when it is inside the final — before the threshold and at most the FAF's
distance before it, along the course, and within the LPV cone's full-scale half-width there (8260.58D; the cone of the
runway's length, `final_approach.fas_geometry.fas_course_geometry`). It is established when its track is within
`ESTABLISHED_MAX_ANGLE_DEG` of the course and it is either inside the final or on the course outside it
(`on_course_outside`): beyond the FAF, at most `ESTABLISHED_OUTER_M` before the threshold, and within
`OUTSIDE_SCALE` of the cone's full-scale half-width there (the two-tier design's D279; the procedure masks keep the
final's region alone). What is not geometry stays with the caller: no go-around,
a known track, which runway is in force. Positions are east/north metres in one local frame, tracks compass degrees.
"""

from __future__ import annotations

import math

import numpy as np

from geokit import NM_M

from final_approach.fas_geometry import FasCourseGeometry, course_halfwidth_m

#: 7110.65BB 5-9-2 a, TBL 5-9-1, "Distance from interception point to approach gate: Less than 2 miles or triple
#: simultaneous approaches in use — Maximum interception angle: 20 degrees" (`docs/literature/arrival_separation/` §8;
#: the user's decision, 2026-10-05: the row that holds inside the FAF; kept on the course outside it, 2026-11-07, D279).
ESTABLISHED_MAX_ANGLE_DEG = 20.0
#: 7110.65BB 5-5-4 j, "aircraft established on the final approach course within 10 NM of the landing runway": how far
#: before the threshold an aircraft on the course outside the FAF is established (the user's decision, 2026-11-07, D279).
ESTABLISHED_OUTER_M = 10.0 * NM_M
#: Outside the FAF, the share of the cone's full-scale half-width within which an aircraft is on the course: half scale,
#: "within half full scale deflection for the ILS, VOR and GNSS" (AIP Australia ENR 1.5 para 1.22.2 Note, the ICAO
#: wording; no FAA text gives a number: `docs/literature/arrival_separation/established_and_wide_parallels.md` Q1.8;
#: the user's decision, 2026-11-07, D279).
OUTSIDE_SCALE = 0.5

# The approach after a go-around (the procedure masks' rule 8, `vocabulary.masks.procedure.GoAroundRules`; the user,
# 2026-11-16). The texts: `docs/literature/go_around/README.md`.
#: P/CG APPROACH GATE (FAA Order JO 7110.65BB, Change 3): "The gate will be established along the final approach course
#: 1 mile from the final approach fix on the side away from the airport ..."
APPROACH_GATE_BEYOND_FAF_M = 1.0 * NM_M
#: ... "and will be no closer than 5 miles from the landing threshold."
APPROACH_GATE_MIN_M = 5.0 * NM_M
#: 7110.65BB 5-9-1 a: "vector arriving aircraft to intercept the final approach course: a. At least 2 miles outside the
#: approach gate" (its closer conditions 1 and 2 "do not apply to RNAV aircraft being vectored for a GPS or RNAV
#: approach").
INTERCEPT_OUTSIDE_GATE_M = 2.0 * NM_M
#: 7110.65BB 5-9-2 a, TBL 5-9-1, "Distance from interception point to approach gate: 2 miles or more — Maximum
#: interception angle: 30 degrees" (5-9-1 a leaves no interception closer, where the table gives 20 degrees).
MAX_INTERCEPT_DEG = 30.0


def relative_to_threshold(e_m, n_m, track_deg, threshold_e_m: float, threshold_n_m: float, course_deg: float
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(before, right, track − course)`` of aircraft at ``(e_m, n_m)`` against a threshold and its landing course
    (compass): the distance still before the threshold along the course (negative past it), the distance right of the
    extended centreline looking along the course, and the track less the course in [−180, 180)."""
    course = math.radians(course_deg)
    along_e, along_n = math.sin(course), math.cos(course)      # unit vector along the course
    de = np.asarray(e_m) - threshold_e_m
    dn = np.asarray(n_m) - threshold_n_m
    return (-(de * along_e + dn * along_n), de * along_n - dn * along_e,
            (np.asarray(track_deg) - course_deg + 180.0) % 360.0 - 180.0)


def inside_final(before_m, right_m, faf_m: float, cone: FasCourseGeometry) -> np.ndarray:
    """Inside the final: ``0 ≤ before ≤ faf_m`` and ``|right| ≤`` the cone's half-width at ``before``. ``before_m`` is
    the distance still before the threshold along the course, ``right_m`` the distance off the course (either sign)."""
    before = np.asarray(before_m)
    return (before >= 0.0) & (before <= faf_m) & (np.abs(right_m) <= course_halfwidth_m(before, cone))


def on_course_outside(before_m, right_m, faf_m: float, cone: FasCourseGeometry) -> np.ndarray:
    """On the course outside the final: ``faf_m < before ≤ ESTABLISHED_OUTER_M`` and ``|right| ≤ OUTSIDE_SCALE ×`` the
    cone's half-width at ``before`` (arguments as `inside_final`'s)."""
    before = np.asarray(before_m)
    return ((before > faf_m) & (before <= ESTABLISHED_OUTER_M)
            & (np.abs(right_m) <= OUTSIDE_SCALE * course_halfwidth_m(before, cone)))


def established(before_m, right_m, track_minus_course_deg, faf_m: float, cone: FasCourseGeometry) -> np.ndarray:
    """Inside the final (`inside_final`) or on the course outside it (`on_course_outside`), and the track within
    `ESTABLISHED_MAX_ANGLE_DEG` of the course (the difference in degrees, any wrap)."""
    angle = (np.asarray(track_minus_course_deg) + 180.0) % 360.0 - 180.0
    return ((inside_final(before_m, right_m, faf_m, cone) | on_course_outside(before_m, right_m, faf_m, cone))
            & (np.abs(angle) <= ESTABLISHED_MAX_ANGLE_DEG))
