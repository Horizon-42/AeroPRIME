import {
  classifyGeoPointAgainstHorizontalPlateRoutes,
  classifyPointAgainstHorizontalPlateRoutes,
  type HorizontalPlateContainment,
  type HorizontalPlateSegmentAssessment,
} from "../utils/procedureSegmentAssessment";
import type { GeoPoint } from "../utils/procedureGeoMath";
import type {
  HorizontalPlateRoute,
  RunwayFrame,
  RunwayProfilePoint,
} from "../utils/runwayProfileGeometry";

export interface ApproachViewSample extends RunwayProfilePoint {
  timeIso: string;
  segmentAssessment: HorizontalPlateSegmentAssessment;
}

export interface ApproachViewTrack {
  /** The entity id (the flight_key) — the selection/cache/colour identity, not display text. */
  flightId: string;
  /** Display callsign (the entity name); flightId when the source has none. */
  name?: string;
  color: string;
  current: ApproachViewSample;
  trail: ApproachViewSample[];
  isSelected: boolean;
}

export interface SampledRunwayPoint extends RunwayProfilePoint {
  geoPosition: GeoPoint;
  timeIso: string;
}

export function routeIsActive(
  route: HorizontalPlateRoute,
  procedureVisibility: Record<string, boolean>,
): boolean {
  return procedureVisibility[route.branchId] ?? route.defaultVisible;
}

export function activeHorizontalPlateRoutes(
  routes: HorizontalPlateRoute[],
  procedureVisibility: Record<string, boolean>,
): HorizontalPlateRoute[] {
  return routes.filter((route) => routeIsActive(route, procedureVisibility));
}

export function colorForFlightId(flightId: string): string {
  let hash = 0;
  for (let index = 0; index < flightId.length; index += 1) {
    hash = (hash * 31 + flightId.charCodeAt(index)) >>> 0;
  }
  return `hsl(${hash % 360} 72% 58%)`;
}

function classifyProfilePoint(
  point: SampledRunwayPoint,
  routes: HorizontalPlateRoute[],
  runwayFrame: RunwayFrame,
): HorizontalPlateSegmentAssessment | null {
  return (
    classifyGeoPointAgainstHorizontalPlateRoutes(
      point.geoPosition,
      routes,
      runwayFrame,
    ) ??
    classifyPointAgainstHorizontalPlateRoutes(
      point,
      routes,
    )
  );
}

function toApproachViewSample(
  point: SampledRunwayPoint,
  segmentAssessment: HorizontalPlateSegmentAssessment,
): ApproachViewSample {
  const { geoPosition: _geoPosition, ...profilePoint } = point;
  return {
    ...profilePoint,
    segmentAssessment,
  };
}

/** Classify one sampled point against the active procedure, or null if unclassifiable. */
export function classifyApproachViewSample(
  point: SampledRunwayPoint,
  activePlateRoutes: HorizontalPlateRoute[],
  runwayFrame: RunwayFrame,
): ApproachViewSample | null {
  const assessment = classifyProfilePoint(point, activePlateRoutes, runwayFrame);
  return assessment ? toApproachViewSample(point, assessment) : null;
}

/** Classify a whole track's samples (drops any unclassifiable). This is the expensive,
 *  currentTime-INDEPENDENT part — the caller caches it per entity so it runs once, not per
 *  clock tick (each point does a protection-surface + nearest-segment projection). */
export function classifyTrackSamples(
  points: SampledRunwayPoint[],
  activePlateRoutes: HorizontalPlateRoute[],
  runwayFrame: RunwayFrame,
): ApproachViewSample[] {
  return points
    .map((point) => classifyApproachViewSample(point, activePlateRoutes, runwayFrame))
    .filter((sample): sample is ApproachViewSample => sample !== null);
}

/**
 * Whether a track flies this procedure — some sample reaches PRIMARY containment. Used to keep
 * unrelated traffic out while still drawing the full approach (in AND out of the corridor) of
 * the aircraft that do fly it. A min-time solve that cuts the corner is out-of-corridor until
 * it joins the final approach; plotting only the in-corridor points left just that segment.
 */
export function trackEngagesProcedure(trail: ApproachViewSample[]): boolean {
  return trail.some((sample) => sample.segmentAssessment.containment === "PRIMARY");
}

/** Selected track first, then by flight id — the panel's stable draw/list order. */
export function sortApproachViewTracksBySelection(tracks: ApproachViewTrack[]): ApproachViewTrack[] {
  return [...tracks].sort((left, right) => {
    if (left.isSelected === right.isSelected) {
      return left.flightId.localeCompare(right.flightId);
    }
    return left.isSelected ? -1 : 1;
  });
}

export interface ApproachViewTrackRun {
  /** The containment tier of this stretch. PRIMARY and SECONDARY are both CONTAINED (the
   *  panel draws them solid, primary brighter); only OUTSIDE is drawn dashed/dimmed — so a
   *  secondary-protection stretch never reads as an out-of-corridor breach. */
  containment: HorizontalPlateContainment;
  points: ApproachViewSample[];
}

/**
 * Split a track's ordered samples into contiguous runs of one containment tier, so the panel
 * can draw each stretch in its own style. Consecutive runs share their boundary point, so the
 * rendered polyline has no gap where the track crosses a containment edge.
 */
export function splitTrackByContainment(trail: ApproachViewSample[]): ApproachViewTrackRun[] {
  const runs: ApproachViewTrackRun[] = [];
  for (let index = 0; index < trail.length; index += 1) {
    const containment = trail[index].segmentAssessment.containment;
    const lastRun = runs[runs.length - 1];
    if (!lastRun || lastRun.containment !== containment) {
      const points: ApproachViewSample[] = [];
      if (lastRun) points.push(trail[index - 1]); // bridge the two runs — no visual gap
      runs.push({ containment, points });
    }
    runs[runs.length - 1].points.push(trail[index]);
  }
  return runs;
}
