/**
 * approachView/plotKit.ts
 * -----------------------
 * What the approach view's plots share: the plot domain over tracks, plate routes and reference marks, the distance and
 * height labels, which runway reference marks are drawn, a track as an SVG path. Distance ticks and labels are
 * `utils/chartDistance.ts`.
 */

import type { ApproachViewTrack } from "../../hooks/useApproachView";
import type {
  HorizontalPlateAssessmentSegment,
  HorizontalPlateRoute,
  RunwayProfilePoint,
  RunwayReferenceMark,
} from "../../utils/runwayProfileGeometry";
import { formatDistance, type DistanceUnit } from "../../utils/chartDistance";
import { FEET_TO_METERS as METERS_PER_FOOT } from "../../utils/procedureGeoMath";

interface PlotDomain {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

export function formatIsoTime(iso: string | null): string {
  if (!iso) return "No active simulation time";
  return iso.replace("T", " ").replace(".000Z", "Z");
}

export function collectViewDomain(
  mode: "side" | "top",
  plateRoutes: HorizontalPlateRoute[],
  referenceMarks: RunwayReferenceMark[],
  tracks: ApproachViewTrack[],
): PlotDomain {
  const xValues = [0];
  const yValues = [0];
  const pushPoint = (point: RunwayProfilePoint) => {
    xValues.push(point.xM);
    yValues.push(mode === "side" ? point.zM : point.yM);
  };
  const pushTopBand = (points: RunwayProfilePoint[], halfWidthM: number | null | undefined) => {
    if (mode !== "top" || typeof halfWidthM !== "number" || !Number.isFinite(halfWidthM)) return;
    points.forEach((point) => {
      yValues.push(point.yM + halfWidthM, point.yM - halfWidthM);
    });
  };

  plateRoutes.forEach((route) => {
    route.points.forEach((point) => {
      pushPoint(point);
      pushTopBand([point], route.halfWidthM);
    });
    (route.assessmentSegments ?? []).forEach((segment) => {
      segment.points.forEach(pushPoint);
      pushTopBand(segment.points, segment.primaryHalfWidthM);
      pushTopBand(segment.points, segment.secondaryHalfWidthM);
      if (segment.finalVerticalReference) {
        segment.finalVerticalReference.points.forEach(pushPoint);
        pushTopBand(segment.finalVerticalReference.points, segment.finalVerticalReference.halfWidthM);
      }
      if (segment.lnavVnavOcs) {
        segment.lnavVnavOcs.points.forEach(pushPoint);
        pushTopBand(segment.lnavVnavOcs.points, segment.lnavVnavOcs.primaryHalfWidthM);
        pushTopBand(segment.lnavVnavOcs.points, segment.lnavVnavOcs.secondaryHalfWidthM);
      }
      (segment.precisionSurfaces ?? []).forEach((surface) => {
        surface.points.forEach(pushPoint);
      });
    });
  });

  referenceMarks.forEach((mark) => {
    xValues.push(mark.xM);
  });

  // Grow the domain to fit the plotted tracks — otherwise a whole track that runs beyond the
  // procedure extent (a corner-cut's cross-track, or a sample from farther out / higher than
  // the IF) is clipped by the plot rect, hiding the very out-of-corridor stretch we draw.
  tracks.forEach((track) => {
    track.trail.forEach((sample) => pushPoint(sample));
  });

  const minX = Math.min(...xValues, -250);
  const maxX = Math.max(...xValues, 250);
  const xPadding = Math.max(120, (maxX - minX) * 0.08);

  if (mode === "side") {
    const minY = Math.min(...yValues, 0);
    const maxY = Math.max(...yValues, 120);
    const yPadding = Math.max(40, (maxY - minY) * 0.1);
    return {
      minX: minX - xPadding,
      maxX: maxX + xPadding,
      minY: Math.min(0, minY - yPadding),
      maxY: maxY + yPadding,
    };
  }

  const maxAbsY = Math.max(...yValues.map((value) => Math.abs(value)), 180);
  const yPadding = Math.max(50, maxAbsY * 0.14);
  return {
    minX: minX - xPadding,
    maxX: maxX + xPadding,
    minY: -(maxAbsY + yPadding),
    maxY: maxAbsY + yPadding,
  };
}

function formatFeet(valueM: number): string {
  return `${Math.round(valueM / METERS_PER_FOOT).toLocaleString()} ft`;
}

export function formatSignedFeet(valueM: number): string {
  const prefix = valueM > 0 ? "+" : "";
  return `${prefix}${formatFeet(valueM)}`;
}

export function formatProfileAxisValue(
  mode: "side" | "top",
  valueM: number,
  distanceUnit: DistanceUnit,
): string {
  return mode === "side" ? formatFeet(valueM) : formatDistance(valueM, distanceUnit);
}

export function routeLabel(route: HorizontalPlateRoute): string {
  if (route.branchType.toLowerCase() === "transition") {
    return `${route.transitionIdent ?? route.branchIdent} transition`;
  }
  return `${route.procedureName} final`;
}

export function segmentDebugLabel(segment: HorizontalPlateAssessmentSegment, index: number): string {
  const segmentKey = segment.segmentId.split(":").slice(-1)[0] ?? `${index + 1}`;
  return `S${index + 1} ${segmentKey}`;
}

export function selectVisibleReferenceMarks(
  marks: RunwayReferenceMark[],
  plotX: (value: number) => number,
): RunwayReferenceMark[] {
  const accepted: RunwayReferenceMark[] = [];

  marks.forEach((mark) => {
    const pixelX = plotX(mark.xM);
    const conflicts = accepted.some((acceptedMark) => {
      const acceptedPixelX = plotX(acceptedMark.xM);
      return Math.abs(pixelX - acceptedPixelX) < 44;
    });
    if (!conflicts) {
      accepted.push(mark);
    }
  });

  return [...accepted].sort((left, right) => right.xM - left.xM);
}

export function referenceMarkKey(mark: RunwayReferenceMark): string {
  return `${mark.label}|${mark.detail}|${Math.round(mark.xM)}|${Math.round(mark.yM)}|${Math.round(mark.zM)}`;
}

function referencePriority(role: string, branchType?: string): number {
  const normalizedRole = role.toUpperCase();
  const rolePriority =
    normalizedRole === "FAF"
      ? 6
      : normalizedRole === "MAPT"
        ? 5
        : normalizedRole === "IF"
          ? 4
          : normalizedRole === "IAF"
            ? 3
            : 2;
  return rolePriority + ((branchType ?? "final").toLowerCase() === "final" ? 1 : 0);
}

export function buildSideReferenceMarks(
  routes: HorizontalPlateRoute[],
  thresholdMarks: RunwayReferenceMark[],
): RunwayReferenceMark[] {
  const routeMarks = routes.flatMap((route) =>
    route.points.map((point) => ({
      xM: point.xM,
      yM: point.yM,
      zM: point.zM,
      label: point.fixIdent,
      detail: point.role,
      priority: referencePriority(point.role, route.branchType),
    })),
  );

  return [...thresholdMarks, ...routeMarks].sort((left, right) => {
    if (left.priority === right.priority) return right.xM - left.xM;
    return right.priority - left.priority;
  });
}

export function routeHasEstimatedVerticalGeometry(route: HorizontalPlateRoute): boolean {
  return (route.assessmentSegments ?? []).some(
    (segment) =>
      Boolean(segment.finalVerticalReference) ||
      Boolean(segment.lnavVnavOcs) ||
      (segment.precisionSurfaces ?? []).length > 0,
  );
}

export function plotPointPath(
  points: RunwayProfilePoint[],
  domain: PlotDomain,
  plotWidth: number,
  plotHeight: number,
  marginLeft: number,
  marginTop: number,
  mode: "side" | "top",
): string {
  const xSpan = Math.max(1, domain.maxX - domain.minX);
  const ySpan = Math.max(1, domain.maxY - domain.minY);
  const plotX = (value: number) =>
    marginLeft + ((domain.maxX - value) / xSpan) * plotWidth;
  const plotY = (value: number) =>
    marginTop + ((domain.maxY - value) / ySpan) * plotHeight;

  return points
    .map((point, index) => {
      const x = plotX(point.xM);
      const y = plotY(mode === "side" ? point.zM : point.yM);
      return `${index === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(" ");
}
