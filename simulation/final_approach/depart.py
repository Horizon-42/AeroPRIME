"""Which runway did this track take off from? The mirror of `assign`: a relative comparison, never a quality gate.

The user's decision (2026-11-20, "两者是对称的"): a departure runway is assigned by the arrival's logic, mirrored.

THE MIRROR
----------
* The screen (`DepartureScreen`, the mirror of `LandingScreen`): the track starts low near a threshold and climbs.
  The stored track starts at lift-off (`harvest.tracks` cuts a flight where it leaves the ground), so its first sample
  is the start of the climb.
* The FIRST OUTBOUND RUN after lift-off (the mirror of `fit._final_inbound_run`): the track is reversed in time and its
  along-track coordinate negated, so that a departure on runway X reads as an arrival to X's threshold flown backward.
  The fitter of the arrivals then walks forward from the runway (backward in the reversed track), stops on a reversal,
  and keeps the straight part from the runway out (`fit._straight_final_suffix`: it stops on a turn). The same code
  fits both, so the two cannot drift apart.
* One arg-min over every runway frame by the median absolute cross-track (`assign.AMBIGUITY_MARGIN_M` calls a tie).
  The direction of travel picks the end: a departure on X moves along X's course (`SegmentFit.approaching` of the
  mirrored fit).

THE ASYMMETRIES (stated, not hidden)
------------------------------------
* The lift-off point is along the runway, not at a threshold: the window starts at the departure threshold
  (along 0) and reaches `DEPARTURE_WINDOW_M[1]` beyond it (a runway length and the first climb).
* ADS-B often starts a departure some height above the runway: the screen reads the first sample's height
  generously (`DepartureScreen.max_start_height_m`, the landing screen's own value).
* The fitted climb line is read at the departure threshold. A departure lifts off down the runway, so the line reads
  at or below the threshold elevation there; only an upper bound is a classification bound
  (`DepartureScreen.max_threshold_height_m`, the mirror of `LandingScreen.max_crossing_height_m`, one-sided).
* An RNAV departure turns early, so the straight run can be short. Its length is recorded (`SegmentFit.span_m`); a
  run shorter than the fitter's `min_span_m` is `unassignable` (a coverage fact, counted).

NO QUALITY FILTERING. The outcomes are facts: ``departed``, ``ambiguous``, ``unassignable``, ``not_departure``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from final_approach.assign import AMBIGUITY_MARGIN_M
from final_approach.fit import DEFAULT_MIN_SAMPLES, DEFAULT_MIN_SPAN_M, SegmentFit, fit_projected_segment
from final_approach.frame import Projected, RunwayFrame, TrackPoint

#: The along-track window of the outbound run in the frame of the departure threshold, m: from the threshold (0) to a
#: runway length and the first climb beyond it (the longest runway of the six airports is 3.6 km).
DEPARTURE_WINDOW_M = (0.0, 10_000.0)

DepartureOutcome = Literal["departed", "ambiguous", "unassignable", "not_departure"]


@dataclass(frozen=True)
class DepartureScreen:
    """Did this track take off at this airport at all, direction and runway aside (the mirror of `LandingScreen`).

    ``start_radius_m``: the first sample is within this distance of some threshold (a lift-off is along the runway,
    and ADS-B often starts after it: 5 km covers the longest runway and the first climb). ``max_start_height_m``: its
    height above that threshold, the landing screen's generous value. ``climb_margin_m``: the track climbs at least
    this much above its first sample (the mirror of the landing screen's descent margin). ``max_threshold_height_m``:
    the fitted climb line read at the departure threshold is at most this above it (one-sided: a departure reads at or
    below the threshold there) — an aircraft climbing across the field high above it took off elsewhere. The
    ``structure_radius_m``: the fitted run lies within this of the centreline (the landing screen's
    ``threshold_radius_m``).

    Datum: track altitudes and the frames' elevations share one datum (the package contract).
    """

    start_radius_m: float = 5000.0
    max_start_height_m: float = 1500.0
    climb_margin_m: float = 300.0
    max_threshold_height_m: float = 100.0
    structure_radius_m: float = 1000.0


@dataclass(frozen=True)
class DepartureAssignment:
    """The verdict and every number that produced it (the mirror of `assign.Assignment`). ``fit`` is the winning
    runway's MIRRORED fit: its along-track axis points from the far side back to the threshold, so ``span_m`` is the
    straight run's length, ``height_at_threshold_m`` the climb line at the departure threshold and
    ``first_sample_index`` / ``last_sample_index`` index the REVERSED track (`run_indices` gives the track's own)."""

    outcome: DepartureOutcome
    runway: str | None
    fit: SegmentFit | None
    scores: Mapping[str, float]
    margin_m: float | None
    reason: str | None = None

    def run_indices(self, samples: int) -> tuple[int, int]:
        """The first and last sample of the straight outbound run, as indices of the track of ``samples`` samples in
        time order."""
        if self.fit is None:
            raise ValueError(f"a {self.outcome} departure has no outbound run")
        return samples - 1 - self.fit.last_sample_index, samples - 1 - self.fit.first_sample_index


def _mirrored(projected: Sequence[Projected]) -> list[Projected]:
    """The track reversed in time, along and cross negated (a right-handed frame looking back at the threshold)."""
    return [Projected(-p.along_m, -p.cross_m, p.height_m) for p in reversed(projected)]


def departure_screen_reason(points: Sequence[TrackPoint], frames: Sequence[RunwayFrame], *,
                            screen: DepartureScreen = DepartureScreen()) -> str | None:
    """Why the airport-level departure screen failed, or None (the mirror of `assign.landing_screen_reason`).
    ``frames`` must be non-empty."""
    if len(points) < 2:
        return "fewer than 2 samples"
    first = points[0]
    distance, frame = min(((f.distance_m(first), f) for f in frames), key=lambda item: item[0])
    if distance > screen.start_radius_m:
        return f"first sample {distance:.0f} m from the nearest threshold > {screen.start_radius_m:.0f} m"
    height = frame.project(first).height_m
    if height > screen.max_start_height_m:
        return f"first sample {height:.0f} m above {frame.ident} > {screen.max_start_height_m:.0f} m"
    climb = max(p.alt_m for p in points[1:]) - first.alt_m
    if climb < screen.climb_margin_m:
        return f"climbed {climb:.0f} m < {screen.climb_margin_m:.0f} m"
    return None


def assign_departure_runway(points: Sequence[TrackPoint], frames: Sequence[RunwayFrame], *,
                            screen: DepartureScreen = DepartureScreen(),
                            window_m: tuple[float, float] = DEPARTURE_WINDOW_M,
                            min_samples: int = DEFAULT_MIN_SAMPLES,
                            min_span_m: float = DEFAULT_MIN_SPAN_M) -> DepartureAssignment:
    """Assign ``points`` (time-ordered, from lift-off) to at most one of ``frames`` (the airport's FULL threshold list:
    the arg-min can only exclude a competitor it was shown).

    ``not_departure``  the screen failed, or every aligned run is far above the threshold (it took off elsewhere);
    ``unassignable``   it departed, but no runway yielded a fittable straight outbound run inside the structure (a
                       coverage fact: e.g. an early turn);
    ``ambiguous``      two runways within `AMBIGUITY_MARGIN_M` of each other;
    ``departed``       one runway wins outright.
    """
    reason = departure_screen_reason(points, frames, screen=screen)
    if reason is not None:
        return DepartureAssignment("not_departure", None, None, {}, None, reason)
    mirrored_window = (-window_m[1], -window_m[0])
    fits: dict[str, SegmentFit] = {}
    high: dict[str, float] = {}
    outside: dict[str, tuple[float, float]] = {}
    for frame in frames:
        fit = fit_projected_segment(_mirrored(frame.project_all(points)), frame.ident, window_m=mirrored_window,
                                    min_samples=min_samples, min_span_m=min_span_m)
        # The mirrored fit "approaches" the threshold exactly when the track moved along this end's course.
        if fit is None or not fit.approaching:
            continue
        if fit.height_at_threshold_m > screen.max_threshold_height_m:
            high[frame.ident] = fit.height_at_threshold_m
            continue
        if (fit.median_abs_cross_m > screen.structure_radius_m
                or abs(fit.cross_at_threshold_m) > screen.structure_radius_m):
            outside[frame.ident] = (fit.median_abs_cross_m, fit.cross_at_threshold_m)
            continue
        fits[frame.ident] = fit
    if not fits:
        if high:
            ident, height = min(high.items(), key=lambda kv: kv[1])
            return DepartureAssignment(
                "not_departure", None, None, {}, None,
                f"nearest runway {ident}: the climb line is {height:+.0f} m above its threshold "
                f"(limit {screen.max_threshold_height_m:.0f} m) — it took off elsewhere")
        if outside:
            ident, (median, intercept) = min(outside.items(), key=lambda kv: max(abs(kv[1][0]), abs(kv[1][1])))
            return DepartureAssignment(
                "unassignable", None, None, {}, None,
                f"nearest fitted runway {ident} lies outside the structure (median {median:.0f} m, threshold "
                f"intercept {intercept:+.0f} m; limit {screen.structure_radius_m:.0f} m)")
        return DepartureAssignment(
            "unassignable", None, None, {}, None,
            f"no runway yielded a straight outbound run in [{window_m[0]:.0f}, {window_m[1]:.0f}] m")
    scores = {ident: fit.median_abs_cross_m for ident, fit in fits.items()}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    best, best_score = ranked[0]
    margin = ranked[1][1] - best_score if len(ranked) > 1 else None
    if margin is not None and margin < AMBIGUITY_MARGIN_M:
        return DepartureAssignment(
            "ambiguous", None, None, scores, margin,
            f"{best} ({best_score:.0f} m) and {ranked[1][0]} ({ranked[1][1]:.0f} m) differ by {margin:.0f} m "
            f"< {AMBIGUITY_MARGIN_M:.0f} m")
    return DepartureAssignment("departed", best, fits[best], scores, margin)
