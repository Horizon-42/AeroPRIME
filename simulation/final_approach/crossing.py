"""Shared threshold-plane crossing interpolation: one fraction, one channel blend; and the one landing-structure test.

A sampled trajectory crosses the threshold plane between two samples, and every
resolver in this project answers it with the SAME two-point operation: a fraction
along the bracketing segment from the signed along-track coordinates, then a
linear blend of each channel at that fraction (angles blended on the shortest
arc). The harvest's direct threshold bracket, the evaluator's computed-record
crossing, and the ts dataset's supervision truncation each used to hand-roll it —
three copies of one formula, each one edit away from disagreeing.

Where a crossing counts as a landing on a runway is one rule too (`plane_crossing`, `within_landing_structure`,
`parallel_cross_limit_m`): the harvest's direct bracket, the labeller's landing passages and the landing judge all
read it here (they used to restate it: architecture step 2.8, 2026-11-11).

Pure stdlib on purpose (this package's charter): callers bring their own
projection and their own channel mappings.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

from geokit import wrap180_deg

#: Two runway ends whose courses differ by at most this are parallels: a crossing of one must lie within half their
#: spacing of its centreline (`parallel_cross_limit_m`). A classification bound, not a regulation constant.
MAX_PARALLEL_COURSE_DELTA_DEG = 5.0

# ── The crossing-span marker: a record says WHERE its threshold crossing lives ──
#
# Serialized under record ``source["crossing_span"]`` by observed-record producers
# and validated here — the ONE schema both the producer side (flight_scenarios)
# and the reading side (evaluation) import, same seam pattern as
# ``event_contract.validate_event``. Computed records never carry one: their
# crossing is derived by the evaluator from the raw states, so the artifact under
# test cannot author the quantity it is graded on.
CROSSING_SPAN_KEY = "crossing_span"
SHORT_LINE_BRACKET_KIND = "short_line_bracket"
FITTED_TAIL_KIND = "fitted_tail"


def validate_crossing_span(marker: Mapping[str, Any], state_count: int) -> str:
    """Validate one serialized marker against its record's state count; return kind.

    ``short_line_bracket``: the instrument-selected direct bracket —
    ``left_index``/``left_index + 1`` must both be real states and ``fraction``
    must be a genuine interpolation, in (0, 1]; ``alt_msl_m`` is the crossing's
    altitude read from the short final line before it
    (``fit.short_line_threshold_height_m``), a finite number, or null when no line
    was fittable.
    ``fitted_tail``: states from ``start_index`` on are inferred; exactly one
    appended crossing row is the current contract, so ``start_index`` names the
    last state and at least one measured row must precede it.
    Extra keys (``v_source``, ``time_source``, …) are producer audit metadata and
    ride through untouched.
    """
    kind = marker.get("kind")
    if kind == SHORT_LINE_BRACKET_KIND:
        left = marker.get("left_index")
        fraction = marker.get("fraction")
        if "alt_msl_m" not in marker:
            raise ValueError("crossing_span.alt_msl_m is required (null when no slope carried it)")
        alt = marker["alt_msl_m"]
        if alt is not None and (
            isinstance(alt, bool)
            or not isinstance(alt, (int, float))
            or not math.isfinite(float(alt))
        ):
            raise ValueError(f"crossing_span.alt_msl_m must be a finite number or null, got {alt!r}")
        if (
            isinstance(left, bool)
            or not isinstance(left, int)
            or not 0 <= left < state_count - 1
        ):
            raise ValueError(
                f"crossing_span.left_index must name a bracketing state pair "
                f"inside {state_count} states, got {left!r}"
            )
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not math.isfinite(float(fraction))
            or not 0.0 < float(fraction) <= 1.0
        ):
            raise ValueError(
                f"crossing_span.fraction must lie in (0, 1], got {fraction!r}"
            )
        return kind
    if kind == FITTED_TAIL_KIND:
        start = marker.get("start_index")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or not 1 <= start < state_count
        ):
            raise ValueError(
                f"crossing_span.start_index must leave at least one measured state "
                f"and name an existing one, got {start!r} of {state_count}"
            )
        if start != state_count - 1:
            raise ValueError(
                "crossing_span currently appends exactly one inferred crossing row; "
                f"start_index {start} of {state_count} states leaves "
                f"{state_count - start}"
            )
        return kind
    raise ValueError(f"crossing_span has unsupported kind {kind!r}")


def bracket_fraction(before_along_m: float, after_along_m: float) -> float:
    """Fraction of the segment at which the along-track coordinate reaches zero.

    Requires a genuine bracket — ``before <= 0 <= after`` with positive span —
    because a fraction computed from a non-bracketing segment is an
    extrapolation wearing interpolation's name.
    """
    span = after_along_m - before_along_m
    if not (before_along_m <= 0.0 <= after_along_m) or span <= 0.0:
        raise ValueError(
            f"segment [{before_along_m:.3f}, {after_along_m:.3f}] m does not "
            "bracket the threshold plane"
        )
    return -before_along_m / span


class PlaneCrossing(NamedTuple):
    """Where a segment crosses the threshold plane: the fraction of the way from its first point, and the offset
    across the centreline and the height above the threshold there (in the caller's frame and datum)."""

    fraction: float
    cross_m: float
    height_m: float


def plane_crossing(along_m: tuple[float, float], cross_m: tuple[float, float],
                   height_m: tuple[float, float]) -> PlaneCrossing:
    """The crossing of the segment between two points, each given by its along-course coordinate (signed, negative
    before the plane), its cross offset and its height: both blended linearly at `bracket_fraction` (which refuses a
    segment that does not bracket the plane)."""
    fraction = bracket_fraction(*along_m)
    return PlaneCrossing(fraction, cross_m[0] + fraction * (cross_m[1] - cross_m[0]),
                         height_m[0] + fraction * (height_m[1] - height_m[0]))


def within_landing_structure(crossing: PlaneCrossing, max_cross_m: float, max_height_m: float) -> bool:
    """Whether a crossing can be a landing on the runway: within ``max_cross_m`` of its centreline (see
    `parallel_cross_limit_m`) and within ``max_height_m`` of its threshold's height, above or below."""
    return abs(crossing.cross_m) <= max_cross_m and abs(crossing.height_m) <= max_height_m


def course_difference_deg(left_deg: float, right_deg: float) -> float:
    """The unsigned difference of two courses, degrees in [0, 180]."""
    return abs(wrap180_deg(left_deg - right_deg))


def parallel_cross_limit_m(course_deg: float, others: Iterable[tuple[float, float]], limit_m: float,
                           max_course_delta_deg: float) -> float:
    """How far off a runway end's centreline a crossing may lie and still be a landing on it: ``limit_m``, and no
    more than half the spacing to any parallel, so a crossing lies in one runway's half of the pair.

    ``others`` holds every OTHER runway end of the airport (never this one) as (its course, its threshold's offset
    across this end's centreline), the offset in the caller's own frame; an end whose course differs by more than
    ``max_course_delta_deg`` is no parallel, and one on the centreline (the far end of this runway) sets no bound."""
    halves = [abs(cross) / 2.0 for course, cross in others
              if course_difference_deg(course_deg, course) <= max_course_delta_deg and abs(cross) > 0.0]
    return min([limit_m, *halves])


def interpolate_channels(
    before: Mapping[str, float],
    after: Mapping[str, float],
    fraction: float,
    *,
    keys: Sequence[str],
    angular_keys: Sequence[str] = (),
) -> dict[str, float]:
    """Blend the named channels linearly at ``fraction``; angles take the short arc.

    ``angular_keys`` must be a subset of ``keys``: an angle blended as a plain
    number reads a due-west heading reached on the other branch as a 2π swing.
    """
    missing_angular = set(angular_keys) - set(keys)
    if missing_angular:
        raise ValueError(f"angular keys {sorted(missing_angular)} are not in keys")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction {fraction} is outside [0, 1]")
    blended = {
        key: before[key] + (after[key] - before[key]) * fraction for key in keys
    }
    for key in angular_keys:
        blended[key] = before[key] + (
            math.remainder(after[key] - before[key], math.tau) * fraction
        )
    return blended
