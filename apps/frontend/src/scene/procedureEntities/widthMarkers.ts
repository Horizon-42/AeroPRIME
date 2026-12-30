/**
 * procedureEntities/widthMarkers.ts
 * ---------------------------------
 * The width measurements drawn across a segment's envelope and the final OEA: a rib at a station with its half-widths
 * in NM, the final OEA's taper and PFAF station markers.
 */

import * as Cesium from "cesium";
import type { ProcedureDisplayLevel, ProcedureEntityAnnotation } from "../../data/procedureAnnotations";
import type { ProcedureProtectionSurface } from "../../data/procedureProtectionSurfaces";
import type { BranchGeometryBundle, ProcedureRenderBundle, ProcedureSegmentRenderBundle } from "../../data/procedureRenderBundle";
import type { GeoPoint } from "../../utils/procedureGeoMath";
import type { VariableWidthRibbonGeometry } from "../../utils/procedureSurfaceGeometry";
import {
  annotationBase,
  param,
  segmentParams,
  sourceRefsFromSegment,
  surfaceSegmentParams,
} from "./annotationText";
import {
  addMeasurementLabel,
  addPoint,
  addPolyline,
  elevatedPoint,
  pointAtStationFromSamples,
  procedureEntityShow,
} from "./entityKit";
import {
  FINAL_OEA_PRIMARY_WIDTH_COLOR,
  FINAL_OEA_SECONDARY_WIDTH_COLOR,
  FINAL_OEA_STATION_MARKERS,
  FINAL_OEA_STATION_MARKER_HEIGHT_OFFSET_M,
  FINAL_OEA_WIDTH_RIB_HEIGHT_OFFSET_M,
  PROCEDURE_MEASUREMENT_LABEL_PREFIX,
} from "./style";

function interpolatedHalfWidthNm(
  samples: Array<{ stationNm: number; halfWidthNm: number }>,
  stationNm: number,
): number | null {
  if (samples.length === 0) return null;
  if (samples.length === 1 || stationNm <= samples[0].stationNm) return samples[0].halfWidthNm;

  for (let index = 0; index < samples.length - 1; index += 1) {
    const start = samples[index];
    const end = samples[index + 1];
    if (stationNm <= end.stationNm || index === samples.length - 2) {
      const spanNm = end.stationNm - start.stationNm;
      const ratio = spanNm <= 1e-9
        ? 0
        : Math.min(1, Math.max(0, (stationNm - start.stationNm) / spanNm));
      return start.halfWidthNm + (end.halfWidthNm - start.halfWidthNm) * ratio;
    }
  }

  return samples[samples.length - 1].halfWidthNm;
}

function interpolatedSurfaceWidthSample(
  samples: ProcedureProtectionSurface["lateral"]["widthSamples"],
  stationNm: number,
): ProcedureProtectionSurface["lateral"]["widthSamples"][number] | null {
  if (samples.length === 0) return null;
  if (samples.length === 1 || stationNm <= samples[0].stationNm) return samples[0];

  for (let index = 0; index < samples.length - 1; index += 1) {
    const start = samples[index];
    const end = samples[index + 1];
    if (stationNm <= end.stationNm || index === samples.length - 2) {
      const spanNm = end.stationNm - start.stationNm;
      const ratio = spanNm <= 1e-9
        ? 0
        : Math.min(1, Math.max(0, (stationNm - start.stationNm) / spanNm));
      return {
        stationNm,
        primaryHalfWidthNm:
          start.primaryHalfWidthNm +
          (end.primaryHalfWidthNm - start.primaryHalfWidthNm) * ratio,
        secondaryOuterHalfWidthNm:
          start.secondaryOuterHalfWidthNm === undefined ||
          end.secondaryOuterHalfWidthNm === undefined
            ? undefined
            : start.secondaryOuterHalfWidthNm +
              (end.secondaryOuterHalfWidthNm - start.secondaryOuterHalfWidthNm) * ratio,
      };
    }
  }

  return samples[samples.length - 1];
}

function finalOeaWidthSamplesFromRibbons(
  primary: VariableWidthRibbonGeometry,
  secondaryOuter: VariableWidthRibbonGeometry | null,
): ProcedureProtectionSurface["lateral"]["widthSamples"] {
  return primary.halfWidthNmSamples.map((sample) => ({
    stationNm: sample.stationNm,
    primaryHalfWidthNm: sample.halfWidthNm,
    secondaryOuterHalfWidthNm: secondaryOuter
      ? (interpolatedHalfWidthNm(secondaryOuter.halfWidthNmSamples, sample.stationNm) ?? undefined)
      : undefined,
  }));
}

function formatWidthNm(halfWidthNm: number): string {
  const rounded = Math.round((halfWidthNm + Number.EPSILON) * 100) / 100;
  const text = rounded.toFixed(2).replace(/\.?0+$/, "");
  return `${text} NM`;
}

function surfaceWidthLabel(
  sample: ProcedureProtectionSurface["lateral"]["widthSamples"][number] | null,
): string | null {
  if (!sample) return null;
  const primary = `P half ${formatWidthNm(sample.primaryHalfWidthNm)}`;
  const secondary = sample.secondaryOuterHalfWidthNm === undefined
    ? null
    : `S outer ${formatWidthNm(sample.secondaryOuterHalfWidthNm)}`;
  return secondary ? `${primary}\n${secondary}` : primary;
}

function addSurfaceWidthRib(args: {
  viewer: Cesium.Viewer;
  id: string;
  name: string;
  ribbon: ProcedureProtectionSurface["lateral"]["primary"] | null;
  stationNm: number;
  visible: boolean;
  material: Cesium.Color;
  annotation?: ProcedureEntityAnnotation;
}): string[] {
  if (!args.ribbon) return [];
  const left = pointAtStationFromSamples(
    args.ribbon.leftGeoBoundary,
    args.ribbon.halfWidthNmSamples,
    args.stationNm,
  );
  const right = pointAtStationFromSamples(
    args.ribbon.rightGeoBoundary,
    args.ribbon.halfWidthNmSamples,
    args.stationNm,
  );
  if (!left || !right) return [];

  addPolyline(
    args.viewer,
    args.id,
    args.name,
    [
      elevatedPoint(left, FINAL_OEA_WIDTH_RIB_HEIGHT_OFFSET_M),
      elevatedPoint(right, FINAL_OEA_WIDTH_RIB_HEIGHT_OFFSET_M),
    ],
    args.visible,
    3,
    args.material,
    args.annotation,
  );
  return [args.id];
}

export function addFinalOeaStationMarkers(args: {
  viewer: Cesium.Viewer;
  bundle: ProcedureRenderBundle;
  branchBundle: BranchGeometryBundle;
  segmentBundle: ProcedureSegmentRenderBundle | null;
  baseId: string;
  segmentName: string;
  centerline: GeoPoint[];
  primary: ProcedureProtectionSurface["lateral"]["primary"];
  secondaryOuter: ProcedureProtectionSurface["lateral"]["secondaryOuter"];
  widthSamples: ProcedureProtectionSurface["lateral"]["widthSamples"];
  visible: boolean;
  annotationVisible: boolean;
  displayLevel: ProcedureDisplayLevel;
  diagnostics: string[];
}): string[] {
  const ids: string[] = [];
  if (args.centerline.length === 0 || args.widthSamples.length === 0) return ids;

  FINAL_OEA_STATION_MARKERS.forEach((marker) => {
    const point = pointAtStationFromSamples(args.centerline, args.widthSamples, marker.stationNm);
    if (!point) return;

    const widthSample = interpolatedSurfaceWidthSample(args.widthSamples, marker.stationNm);
    const widthLabel = surfaceWidthLabel(widthSample);
    const markerId = `${args.baseId}-oea-station-${marker.key}`;
    const annotation = annotationBase({
      entityId: markerId,
      label: widthLabel ? `${marker.label}\n${widthLabel}` : marker.label,
      title: `${args.segmentName} ${marker.label} LNAV OEA station`,
      kind: "FINAL_OEA",
      status: "SOURCE_BACKED",
      bundle: args.bundle,
      branchBundle: args.branchBundle,
      segment: args.segmentBundle?.segment,
      legs: args.segmentBundle?.legs,
      parameters: [
        ...surfaceSegmentParams(args.segmentBundle),
        param(
          "Station",
          `${marker.stationNm >= 0 ? "+" : ""}${marker.stationNm.toFixed(1)} NM from PFAF`,
        ),
        param("Marker", marker.description),
        param("Primary half-width", widthSample ? formatWidthNm(widthSample.primaryHalfWidthNm) : null),
        param(
          "Secondary outer half-width",
          widthSample?.secondaryOuterHalfWidthNm === undefined
            ? null
            : formatWidthNm(widthSample.secondaryOuterHalfWidthNm),
        ),
        param("Taper rule", "FAA 8260.58D formula 3-2-1; fixed width after PFAF +1.0 NM"),
      ],
      diagnostics: args.diagnostics,
    });
    addPoint(
      args.viewer,
      markerId,
      `${args.segmentName} ${marker.label} LNAV OEA station`,
      point,
      procedureEntityShow(args.visible, annotation, args.displayLevel),
      marker.pixelSize,
      marker.color,
      FINAL_OEA_STATION_MARKER_HEIGHT_OFFSET_M,
      annotation,
    );
    ids.push(markerId);

    const labelId = addMeasurementLabel(
      args.viewer,
      `${PROCEDURE_MEASUREMENT_LABEL_PREFIX}${markerId}`,
      `${args.segmentName} ${marker.label} LNAV OEA width label`,
      elevatedPoint(point, FINAL_OEA_STATION_MARKER_HEIGHT_OFFSET_M),
      widthLabel ? `${marker.label}\n${widthLabel}` : marker.label,
      procedureEntityShow(args.visible, annotation, args.displayLevel),
      annotation,
    );
    if (labelId) ids.push(labelId);

    ids.push(
      ...addSurfaceWidthRib({
        viewer: args.viewer,
        id: `${markerId}-primary-width`,
        name: `${args.segmentName} ${marker.label} LNAV OEA primary width`,
        ribbon: args.primary,
        stationNm: marker.stationNm,
        visible: procedureEntityShow(args.visible, annotation, args.displayLevel),
        material: FINAL_OEA_PRIMARY_WIDTH_COLOR,
        annotation,
      }),
    );
    if (args.secondaryOuter) {
      ids.push(
        ...addSurfaceWidthRib({
          viewer: args.viewer,
          id: `${markerId}-secondary-outer-width`,
          name: `${args.segmentName} ${marker.label} LNAV OEA secondary outer width`,
          ribbon: args.secondaryOuter,
          stationNm: marker.stationNm,
          visible: procedureEntityShow(args.visible, annotation, args.displayLevel),
          material: FINAL_OEA_SECONDARY_WIDTH_COLOR,
          annotation,
        }),
      );
    }
  });

  return ids;
}

function widthMarkerStations(
  samples: Array<{ stationNm: number }>,
): Array<{ key: string; label: string; stationNm: number }> {
  if (samples.length === 0) return [];
  const startStationNm = samples[0].stationNm;
  const endStationNm = samples[samples.length - 1].stationNm;
  const candidates = [
    { key: "start", label: "Start", stationNm: startStationNm },
    { key: "mid", label: "Mid", stationNm: (startStationNm + endStationNm) / 2 },
    { key: "end", label: "End", stationNm: endStationNm },
  ];
  return candidates.filter(
    (candidate, index) =>
      candidates.findIndex(
        (other) => Math.abs(other.stationNm - candidate.stationNm) < 1e-6,
      ) === index,
  );
}

export function addSegmentEnvelopeWidthMarkers(args: {
  viewer: Cesium.Viewer;
  bundle: ProcedureRenderBundle;
  branchBundle: BranchGeometryBundle;
  segmentBundle: ProcedureSegmentRenderBundle;
  baseId: string;
  segmentName: string;
  primary: ProcedureProtectionSurface["lateral"]["primary"] | null | undefined;
  secondaryOuter: ProcedureProtectionSurface["lateral"]["secondaryOuter"];
  visible: boolean;
  displayLevel: ProcedureDisplayLevel;
  diagnostics: string[];
}): string[] {
  const ids: string[] = [];
  const primary = args.primary;
  const secondaryOuter = args.secondaryOuter ?? null;
  if (!primary || primary.halfWidthNmSamples.length === 0) return ids;

  const widthSamples = finalOeaWidthSamplesFromRibbons(
    primary,
    secondaryOuter,
  );
  const centerline = args.segmentBundle.segmentGeometry.centerline.geoPositions;
  widthMarkerStations(primary.halfWidthNmSamples).forEach((marker) => {
    const point = pointAtStationFromSamples(
      centerline,
      primary.halfWidthNmSamples,
      marker.stationNm,
    );
    if (!point) return;

    const widthSample = interpolatedSurfaceWidthSample(widthSamples, marker.stationNm);
    const widthLabel = surfaceWidthLabel(widthSample);
    const markerId = `${args.baseId}-envelope-width-${marker.key}`;
    const annotation = annotationBase({
      entityId: markerId,
      label: widthLabel ? `${marker.label}\n${widthLabel}` : marker.label,
      title: `${args.segmentName} ${marker.label.toLowerCase()} envelope width`,
      kind: "SEGMENT_ENVELOPE_PRIMARY",
      status: args.segmentBundle.segmentGeometry.diagnostics.some(
        (diagnostic) => diagnostic.code === "ESTIMATED_CA_GEOMETRY",
      )
        ? "ESTIMATED"
        : "SOURCE_BACKED",
      bundle: args.bundle,
      branchBundle: args.branchBundle,
      segment: args.segmentBundle.segment,
      legs: args.segmentBundle.legs,
      parameters: [
        ...segmentParams(args.segmentBundle.segment, args.segmentBundle.legs),
        param("Station", `${marker.stationNm.toFixed(2)} NM from segment start`),
        param("Primary half-width", widthSample ? formatWidthNm(widthSample.primaryHalfWidthNm) : null),
        param(
          "Secondary outer half-width",
          widthSample?.secondaryOuterHalfWidthNm === undefined
            ? null
            : formatWidthNm(widthSample.secondaryOuterHalfWidthNm),
        ),
      ],
      diagnostics: args.diagnostics,
      sourceRefs: sourceRefsFromSegment(args.segmentBundle.segment),
    });
    const visibleAtLevel = procedureEntityShow(args.visible, annotation, args.displayLevel);
    addPoint(
      args.viewer,
      markerId,
      `${args.segmentName} ${marker.label.toLowerCase()} envelope width`,
      point,
      visibleAtLevel,
      7,
      FINAL_OEA_PRIMARY_WIDTH_COLOR,
      FINAL_OEA_STATION_MARKER_HEIGHT_OFFSET_M,
      annotation,
    );
    ids.push(markerId);

    const labelId = addMeasurementLabel(
      args.viewer,
      `${PROCEDURE_MEASUREMENT_LABEL_PREFIX}${markerId}`,
      `${args.segmentName} ${marker.label.toLowerCase()} envelope width label`,
      elevatedPoint(point, FINAL_OEA_STATION_MARKER_HEIGHT_OFFSET_M),
      widthLabel ? `${marker.label}\n${widthLabel}` : marker.label,
      visibleAtLevel,
      annotation,
    );
    if (labelId) ids.push(labelId);

    ids.push(
      ...addSurfaceWidthRib({
        viewer: args.viewer,
        id: `${markerId}-primary-width`,
        name: `${args.segmentName} ${marker.label.toLowerCase()} primary envelope width`,
        ribbon: primary,
        stationNm: marker.stationNm,
        visible: visibleAtLevel,
        material: FINAL_OEA_PRIMARY_WIDTH_COLOR,
        annotation,
      }),
    );
    if (secondaryOuter) {
      ids.push(
        ...addSurfaceWidthRib({
          viewer: args.viewer,
          id: `${markerId}-secondary-outer-width`,
          name: `${args.segmentName} ${marker.label.toLowerCase()} secondary envelope width`,
          ribbon: secondaryOuter,
          stationNm: marker.stationNm,
          visible: visibleAtLevel,
          material: FINAL_OEA_SECONDARY_WIDTH_COLOR,
          annotation,
        }),
      );
    }
  });

  return ids;
}
