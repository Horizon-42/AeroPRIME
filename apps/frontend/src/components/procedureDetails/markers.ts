/**
 * procedureDetails/markers.ts
 * ---------------------------
 * The marks the plan view draws over the branches, built from the procedure document and its render bundle: RF arcs'
 * centres and radii, the missed approach's sections and legs, its turn (debug) and its CA end points; and the branch a
 * page opens on.
 */

import type { ProcedureDetailDocument } from "../../data/procedureDetails";
import type { ProcedureRenderBundle } from "../../data/procedureRenderBundle";
import { pointToEastNorth, type ProcedureBranchPolyline, type ProcedureChartPoint } from "../../utils/procedureDetailsGeometry";
import { METERS_PER_NM } from "../../utils/procedureGeoMath";
import { formatFixRef } from "./text";

export interface RfPlanMarker {
  branchId: string;
  legId: string;
  centerX: number;
  centerY: number;
  endpointX: number;
  endpointY: number;
  radiusM: number;
  label: string;
}

export interface MissedSectionMarker {
  branchId: string;
  segmentId: string;
  point: ProcedureChartPoint;
  label: string;
}

export interface MissedLegMarker {
  branchId: string;
  legId: string;
  point: ProcedureChartPoint;
  label: string;
  courseTarget?: { xM: number; yM: number };
}

export interface MissedTurnDebugMarker {
  branchId: string;
  segmentId: string;
  point: ProcedureChartPoint;
  label: string;
}

export interface MissedTurnDebugPrimitiveMarker {
  branchId: string;
  segmentId: string;
  primitiveId: string;
  points: Array<{ xM: number; yM: number }>;
  label: string;
}

export interface MissedCaEndpointMarker {
  branchId: string;
  legId: string;
  focusFixId: string;
  point: ProcedureChartPoint;
  label: string;
}

const MISSED_LEG_MARKER_TYPES = new Set(["CA", "DF", "HM", "HA", "HF"]);

export function buildRfPlanMarkers(
  document: ProcedureDetailDocument | null,
  polylines: ProcedureBranchPolyline[],
): RfPlanMarker[] {
  if (!document) return [];
  const origin =
    document.runway.threshold ??
    document.fixes.find((fix) => fix.position)?.position ?? {
      lon: 0,
      lat: 0,
    };
  const pointByBranchAndFix = new Map(
    polylines.flatMap((branch) =>
      branch.points.map((point) => [`${branch.branchId}:${point.fixId}`, point] as const),
    ),
  );

  return document.branches.flatMap((branch) =>
    branch.legs.flatMap((leg): RfPlanMarker[] => {
      if (
        leg.path.pathTerminator.toUpperCase() !== "RF" ||
        typeof leg.path.centerLatDeg !== "number" ||
        !Number.isFinite(leg.path.centerLatDeg) ||
        typeof leg.path.centerLonDeg !== "number" ||
        !Number.isFinite(leg.path.centerLonDeg) ||
        typeof leg.path.arcRadiusNm !== "number" ||
        !Number.isFinite(leg.path.arcRadiusNm)
      ) {
        return [];
      }
      const endpoint = pointByBranchAndFix.get(`${branch.branchId}:${leg.path.endFixRef}`);
      if (!endpoint) return [];

      const center = pointToEastNorth(
        leg.path.centerLonDeg,
        leg.path.centerLatDeg,
        origin.lon,
        origin.lat,
      );
      return [
        {
          branchId: branch.branchId,
          legId: leg.legId,
          centerX: center.east,
          centerY: center.north,
          endpointX: endpoint.xM,
          endpointY: endpoint.yM,
          radiusM: leg.path.arcRadiusNm * METERS_PER_NM,
          label: leg.path.centerFixRef ? formatFixRef(leg.path.centerFixRef) : "RF center",
        },
      ];
    }),
  );
}

export function buildMissedLegMarkers(
  document: ProcedureDetailDocument | null,
  renderBundle: ProcedureRenderBundle | null,
  polylines: ProcedureBranchPolyline[],
): MissedLegMarker[] {
  if (!document || !renderBundle) return [];
  const origin =
    document.runway.threshold ??
    document.fixes.find((fix) => fix.position)?.position ?? {
      lon: 0,
      lat: 0,
    };
  const branchByScopedId = new Map(
    polylines.map((branch) => [scopedBranchIdFor(document, branch), branch]),
  );
  const pointByBranchAndFix = new Map(
    polylines.flatMap((branch) =>
      branch.points.map((point) => [`${branch.branchId}:${point.fixId}`, point] as const),
    ),
  );

  return renderBundle.branchBundles.flatMap((branchBundle) => {
    const branch = branchByScopedId.get(branchBundle.branchId);
    if (!branch) return [];

    return branchBundle.segmentBundles.flatMap((segmentBundle): MissedLegMarker[] => {
      if (
        segmentBundle.segment.segmentType !== "MISSED_S1" &&
        segmentBundle.segment.segmentType !== "MISSED_S2"
      ) {
        return [];
      }

      const courseGuideByLegId = new Map(
        segmentBundle.missedCourseGuides.map((guide) => [guide.legId, guide] as const),
      );

      return segmentBundle.legs.flatMap((leg): MissedLegMarker[] => {
        if (!MISSED_LEG_MARKER_TYPES.has(leg.legType)) return [];

        const anchorPoint =
          (leg.endFixId ? pointByBranchAndFix.get(`${branch.branchId}:${leg.endFixId}`) : undefined) ??
          (leg.startFixId ? pointByBranchAndFix.get(`${branch.branchId}:${leg.startFixId}`) : undefined);
        if (!anchorPoint) return [];

        const courseGuide = courseGuideByLegId.get(leg.legId);
        const projectedTarget = courseGuide
          ? pointToEastNorth(
              courseGuide.geoPositions[1].lonDeg,
              courseGuide.geoPositions[1].latDeg,
              origin.lon,
              origin.lat,
            )
          : null;

        return [
          {
            branchId: branch.branchId,
            legId: leg.legId,
            point: anchorPoint,
            label: courseGuide ? `CA ${courseGuide.courseDeg.toFixed(0)} deg` : `${leg.legType} leg`,
            courseTarget: projectedTarget
              ? { xM: projectedTarget.east, yM: projectedTarget.north }
              : undefined,
          },
        ];
      });
    });
  });
}

function procedurePackageIdFor(document: ProcedureDetailDocument): string {
  return `${document.airport.icao.toUpperCase()}-${document.procedure.procedureIdent.toUpperCase()}-${
    document.runway.ident ?? "UNKNOWN"
  }`;
}

export function scopedBranchIdForKey(document: ProcedureDetailDocument, branchKey: string): string {
  return `${procedurePackageIdFor(document)}:branch:${branchKey.toUpperCase()}`;
}

function scopedBranchIdFor(document: ProcedureDetailDocument, branch: ProcedureBranchPolyline): string {
  return scopedBranchIdForKey(document, branch.branchKey);
}

export function buildMissedSectionMarkers(
  document: ProcedureDetailDocument | null,
  renderBundle: ProcedureRenderBundle | null,
  polylines: ProcedureBranchPolyline[],
): MissedSectionMarker[] {
  if (!document || !renderBundle) return [];
  const branchByScopedId = new Map(
    polylines.map((branch) => [scopedBranchIdFor(document, branch), branch]),
  );

  return renderBundle.branchBundles.flatMap((branchBundle) => {
    const branch = branchByScopedId.get(branchBundle.branchId);
    if (!branch) return [];

    return branchBundle.segmentBundles.flatMap((segmentBundle): MissedSectionMarker[] => {
      if (segmentBundle.segment.segmentType !== "MISSED_S2") return [];
      const splitFixId = segmentBundle.segment.startFixId;
      if (!splitFixId) return [];
      const point = branch.points.find((candidate) => candidate.fixId === splitFixId);
      if (!point) return [];

      return [
        {
          branchId: branch.branchId,
          segmentId: segmentBundle.segment.segmentId,
          point,
          label: "S1/S2",
        },
      ];
    });
  });
}

export function buildMissedTurnDebugMarkers(
  document: ProcedureDetailDocument | null,
  renderBundle: ProcedureRenderBundle | null,
  polylines: ProcedureBranchPolyline[],
): MissedTurnDebugMarker[] {
  if (!document || !renderBundle) return [];
  const branchByScopedId = new Map(
    polylines.map((branch) => [scopedBranchIdFor(document, branch), branch]),
  );

  return renderBundle.branchBundles.flatMap((branchBundle) => {
    const branch = branchByScopedId.get(branchBundle.branchId);
    if (!branch) return [];

    return branchBundle.segmentBundles.flatMap((segmentBundle): MissedTurnDebugMarker[] => {
      const debugPoint = segmentBundle.missedTurnDebugPoint;
      if (!debugPoint) return [];
      const point = branch.points.find((candidate) => candidate.fixId === debugPoint.anchorFixId);
      if (!point) return [];

      return [
        {
          branchId: branch.branchId,
          segmentId: segmentBundle.segment.segmentId,
          point,
          label: "Turn debug",
        },
      ];
    });
  });
}

export function buildMissedTurnDebugPrimitiveMarkers(
  document: ProcedureDetailDocument | null,
  renderBundle: ProcedureRenderBundle | null,
  polylines: ProcedureBranchPolyline[],
): MissedTurnDebugPrimitiveMarker[] {
  if (!document || !renderBundle) return [];
  const origin =
    document.runway.threshold ??
    document.fixes.find((fix) => fix.position)?.position ?? {
      lon: 0,
      lat: 0,
    };
  const branchByScopedId = new Map(
    polylines.map((branch) => [scopedBranchIdFor(document, branch), branch]),
  );

  return renderBundle.branchBundles.flatMap((branchBundle) => {
    const branch = branchByScopedId.get(branchBundle.branchId);
    if (!branch) return [];

    return branchBundle.segmentBundles.flatMap((segmentBundle): MissedTurnDebugPrimitiveMarker[] =>
      segmentBundle.missedTurnDebugPrimitives.flatMap((primitive): MissedTurnDebugPrimitiveMarker[] => {
        const points = primitive.geoPositions.map((point) => {
          const projected = pointToEastNorth(point.lonDeg, point.latDeg, origin.lon, origin.lat);
          return { xM: projected.east, yM: projected.north };
        });
        if (points.length < 2) return [];
        return [
          {
            branchId: branch.branchId,
            segmentId: segmentBundle.segment.segmentId,
            primitiveId: primitive.primitiveId,
            points,
            label: primitive.debugType === "TIA_BOUNDARY" ? "Turn TIA" : "Turn debug primitive",
          },
        ];
      }),
    );
  });
}

export function buildMissedCaEndpointMarkers(
  document: ProcedureDetailDocument | null,
  renderBundle: ProcedureRenderBundle | null,
  polylines: ProcedureBranchPolyline[],
): MissedCaEndpointMarker[] {
  if (!document || !renderBundle) return [];
  const origin =
    document.runway.threshold ??
    document.fixes.find((fix) => fix.position)?.position ?? {
      lon: 0,
      lat: 0,
    };
  const branchByScopedId = new Map(
    polylines.map((branch) => [scopedBranchIdFor(document, branch), branch]),
  );
  const pointByBranchAndFix = new Map(
    polylines.flatMap((branch) =>
      branch.points.map((point) => [`${branch.branchId}:${point.fixId}`, point] as const),
    ),
  );

  return renderBundle.branchBundles.flatMap((branchBundle) => {
    const branch = branchByScopedId.get(branchBundle.branchId);
    if (!branch) return [];

    return branchBundle.segmentBundles.flatMap((segmentBundle): MissedCaEndpointMarker[] =>
      segmentBundle.missedCaEndpoints.flatMap((endpoint): MissedCaEndpointMarker[] => {
        const anchorPoint = pointByBranchAndFix.get(`${branch.branchId}:${endpoint.startFixId}`);
        if (!anchorPoint) return [];

        const endpointGeo = endpoint.geoPositions[1];
        const projected = pointToEastNorth(endpointGeo.lonDeg, endpointGeo.latDeg, origin.lon, origin.lat);
        const point: ProcedureChartPoint = {
          ...anchorPoint,
          fixId: `${endpoint.startFixId}:ca-endpoint:${endpoint.legId}`,
          ident: "CA END",
          role: "CA_ENDPOINT_ESTIMATE",
          lon: endpointGeo.lonDeg,
          lat: endpointGeo.latDeg,
          altitudeFt: endpoint.targetAltitudeFtMsl,
          geometryAltitudeFt: endpoint.targetAltitudeFtMsl,
          altM: endpointGeo.altM,
          legType: "CA",
          xM: projected.east,
          yM: projected.north,
          distanceM: anchorPoint.distanceM + endpoint.distanceNm * METERS_PER_NM,
        };

        return [
          {
            branchId: branch.branchId,
            legId: endpoint.legId,
            focusFixId: endpoint.startFixId,
            point,
            label: "CA end est",
          },
        ];
      }),
    );
  });
}

export function selectedBranchDefaultId(document: ProcedureDetailDocument | null): string | null {
  if (!document) return null;
  return (
    document.branches.find((branch) => branch.branchIdent === document.procedure.baseBranchIdent)
      ?.branchId ??
    document.branches[0]?.branchId ??
    null
  );
}
