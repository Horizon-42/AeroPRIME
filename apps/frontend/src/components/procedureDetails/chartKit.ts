/**
 * procedureDetails/chartKit.ts
 * ----------------------------
 * What the plan view and the vertical profile share: their sizes, the scales (equal aspect in plan), which fix gets a
 * label, the branch's points cut into drawn segments, the missed approach's outbound arrow. Distance ticks and labels are
 * `utils/chartDistance.ts`.
 */

import type { ProcedureBranchPolyline, ProcedureChartPoint } from "../../utils/procedureDetailsGeometry";

export const SVG_WIDTH = 1120;
export const PLAN_SVG_HEIGHT = 680;
export const PROFILE_SVG_HEIGHT = 420;
export const SVG_PADDING_X = 64;
export const SVG_PADDING_Y = 44;
export const PLAN_AXIS_TICK_COUNT = 10;
export const PLAN_FIX_SYMBOL_SIZE = 7;
export const PLAN_SELECTED_FIX_SYMBOL_SIZE = 8;
export const PROFILE_AXIS_TICK_COUNT = 8;
export const PROFILE_FIX_SYMBOL_SIZE = 6;
export const PROFILE_SELECTED_FIX_SYMBOL_SIZE = 7;
export const MISSED_OUTBOUND_ARROW_START_GAP_PX = 92;
const MISSED_OUTBOUND_PROJECTED_LENGTH_M = 6400;
const IMPORTANT_FIX_ROLES = new Set(["IAF", "IF", "FAF", "MAPT", "MAHF"]);

export function chartScale(
  values: number[],
  minTarget: number,
  maxTarget: number,
): (value: number) => number {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1);
  return (value: number) => minTarget + ((value - min) / span) * (maxTarget - minTarget);
}

export function chartDomain(values: number[], paddingRatio = 0.08): { min: number; max: number } {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1);
  return {
    min: min - span * paddingRatio,
    max: max + span * paddingRatio,
  };
}

export function equalAspectChartDomains(
  xDomain: { min: number; max: number },
  yDomain: { min: number; max: number },
  plotWidth: number,
  plotHeight: number,
): { xDomain: { min: number; max: number }; yDomain: { min: number; max: number } } {
  const xSpan = Math.max(xDomain.max - xDomain.min, 1);
  const ySpan = Math.max(yDomain.max - yDomain.min, 1);
  const metersPerPixel = Math.max(xSpan / plotWidth, ySpan / plotHeight);
  const targetXSpan = metersPerPixel * plotWidth;
  const targetYSpan = metersPerPixel * plotHeight;
  const xCenter = (xDomain.min + xDomain.max) / 2;
  const yCenter = (yDomain.min + yDomain.max) / 2;

  return {
    xDomain: {
      min: xCenter - targetXSpan / 2,
      max: xCenter + targetXSpan / 2,
    },
    yDomain: {
      min: yCenter - targetYSpan / 2,
      max: yCenter + targetYSpan / 2,
    },
  };
}

function isImportantFixRole(role: string): boolean {
  return IMPORTANT_FIX_ROLES.has(role.toUpperCase());
}

export function shouldShowPointLabel(
  point: ProcedureChartPoint,
  focusedFixId: string | null,
  focusedBranchId: string | null,
): boolean {
  return (
    point.fixId === focusedFixId ||
    point.branchId === focusedBranchId ||
    isImportantFixRole(point.role)
  );
}

function pointRole(point: ProcedureChartPoint): string {
  return point.role.toUpperCase();
}

function profileAnchorIndex(points: ProcedureChartPoint[]): number {
  const maptIndex = points.findIndex((point) => pointRole(point) === "MAPT");
  if (maptIndex >= 0) return maptIndex;
  return points.reduce((bestIndex, point, index) => {
    const best = points[bestIndex];
    return Math.hypot(point.xM, point.yM) < Math.hypot(best.xM, best.yM) ? index : bestIndex;
  }, 0);
}

interface StationedProfilePoint {
  point: ProcedureChartPoint;
  stationM: number;
}

export function stationedProfilePoints(points: ProcedureChartPoint[]): StationedProfilePoint[] {
  if (points.length === 0) return [];
  const anchor = points[profileAnchorIndex(points)];
  return points.map((point) => ({
    point,
    stationM: point.distanceM - anchor.distanceM,
  }));
}

export function splitPlanBranchPoints(branch: ProcedureBranchPolyline): {
  approachPoints: ProcedureChartPoint[];
  missedPoints: ProcedureChartPoint[];
} {
  if (branch.branchRole.toLowerCase() === "missed") {
    return { approachPoints: [], missedPoints: branch.points };
  }

  const missedStartIndex = branch.points.findIndex((point) => pointRole(point) === "MAPT");
  if (missedStartIndex < 0 || missedStartIndex === branch.points.length - 1) {
    return { approachPoints: branch.points, missedPoints: [] };
  }

  return {
    approachPoints: branch.points.slice(0, missedStartIndex + 1),
    missedPoints: branch.points.slice(missedStartIndex),
  };
}

export function planSegments(
  points: ProcedureChartPoint[],
): Array<{ from: ProcedureChartPoint; to: ProcedureChartPoint; isOutbound: boolean }> {
  return points.slice(1).map((point, index) => ({
    from: points[index],
    to: point,
    isOutbound: index === points.length - 2,
  }));
}

export function clippedSegmentCoords(
  from: { xM: number; yM: number },
  to: { xM: number; yM: number },
  scaleX: (value: number) => number,
  scaleY: (value: number) => number,
  endGap = 15,
  startGap = 8,
): { x1: number; y1: number; x2: number; y2: number } {
  const rawX1 = scaleX(from.xM);
  const rawY1 = scaleY(from.yM);
  const rawX2 = scaleX(to.xM);
  const rawY2 = scaleY(to.yM);
  const dx = rawX2 - rawX1;
  const dy = rawY2 - rawY1;
  const length = Math.hypot(dx, dy);

  if (length <= 4) {
    return { x1: rawX1, y1: rawY1, x2: rawX2, y2: rawY2 };
  }

  const ux = dx / length;
  const uy = dy / length;
  const effectiveStartGap = Math.min(startGap, length * 0.35);
  const effectiveEndGap = Math.min(endGap, length * 0.35);

  return {
    x1: rawX1 + ux * effectiveStartGap,
    y1: rawY1 + uy * effectiveStartGap,
    x2: rawX2 - ux * effectiveEndGap,
    y2: rawY2 - uy * effectiveEndGap,
  };
}

export function missedOutboundArrowForPoints(
  missedPoints: ProcedureChartPoint[],
): {
  anchor: ProcedureChartPoint;
  target: { xM: number; yM: number };
  hasTerminalFix: boolean;
} | null {
  if (missedPoints.length < 2) return null;

  const startsAtMapt = pointRole(missedPoints[0]) === "MAPT";
  const anchorIndex = startsAtMapt ? 1 : 0;
  const anchor = missedPoints[anchorIndex];
  const procedureTarget = missedPoints[anchorIndex + 1];

  if (procedureTarget) {
    return { anchor, target: procedureTarget, hasTerminalFix: true };
  }

  const previous = missedPoints[anchorIndex - 1];
  if (!previous) return null;

  const dx = anchor.xM - previous.xM;
  const dy = anchor.yM - previous.yM;
  const length = Math.hypot(dx, dy);
  if (length === 0) return null;

  const ux = dx / length;
  const uy = dy / length;
  return {
    anchor,
    target: {
      xM: anchor.xM + ux * MISSED_OUTBOUND_PROJECTED_LENGTH_M,
      yM: anchor.yM + uy * MISSED_OUTBOUND_PROJECTED_LENGTH_M,
    },
    hasTerminalFix: false,
  };
}

export function missedInboundSegments(
  segments: Array<{ from: ProcedureChartPoint; to: ProcedureChartPoint; isOutbound: boolean }>,
  arrow: ReturnType<typeof missedOutboundArrowForPoints>,
): Array<{ from: ProcedureChartPoint; to: ProcedureChartPoint; isOutbound: boolean }> {
  if (!arrow) return segments;
  return segments.filter((segment) => segment.to.fixId === arrow.anchor.fixId);
}
