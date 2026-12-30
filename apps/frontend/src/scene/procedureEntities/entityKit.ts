/**
 * procedureEntities/entityKit.ts
 * ------------------------------
 * Whether an entity shows (its branch, its annotation's display level, labels on/off), and the building blocks every procedure entity is made of: a lifted point, a polyline, a point, a ribbon (polygon, edges,
 * cross ribs), an annotation label and a width measurement label; each adds one Cesium entity and returns its id.
 */

import * as Cesium from "cesium";
import {
  attachProcedureAnnotation,
  isProcedureAnnotationVisibleAtDisplayLevel,
  type ProcedureDisplayLevel,
  type ProcedureEntityAnnotation,
} from "../../data/procedureAnnotations";
import { interpolateGreatCircle, type GeoPoint } from "../../utils/procedureGeoMath";
import type { VariableWidthRibbonGeometry } from "../../utils/procedureSurfaceGeometry";
import { OUTLINE_COLOR, PROCEDURE_ANNOTATION_LABEL_PREFIX } from "./style";

export function elevatedPoint(point: GeoPoint, altitudeOffsetM: number): GeoPoint {
  return { ...point, altM: point.altM + altitudeOffsetM };
}

function geoToCartesian(point: GeoPoint, altitudeOffsetM = 0): Cesium.Cartesian3 {
  return Cesium.Cartesian3.fromDegrees(
    point.lonDeg,
    point.latDeg,
    point.altM + altitudeOffsetM,
  );
}

export function addPolyline(
  viewer: Cesium.Viewer,
  id: string,
  name: string,
  points: GeoPoint[],
  visible: boolean,
  width: number,
  material: Cesium.Color,
  annotation?: ProcedureEntityAnnotation,
): void {
  if (points.length < 2) return;
  const entity = viewer.entities.add({
    id,
    name,
    show: visible,
    polyline: {
      positions: Cesium.Cartesian3.fromDegreesArrayHeights(
        points.flatMap((point) => [point.lonDeg, point.latDeg, point.altM]),
      ),
      width,
      material,
    },
  });
  if (annotation) attachProcedureAnnotation(entity, annotation);
}

export function addPoint(
  viewer: Cesium.Viewer,
  id: string,
  name: string,
  point: GeoPoint,
  visible: boolean,
  pixelSize: number,
  color: Cesium.Color,
  altitudeOffsetM = 0,
  annotation?: ProcedureEntityAnnotation,
  alwaysOnTop = false,
): void {
  const entity = viewer.entities.add({
    id,
    name,
    show: visible,
    position: geoToCartesian(point, altitudeOffsetM),
    point: {
      pixelSize,
      color,
      outlineColor: OUTLINE_COLOR,
      outlineWidth: 2,
      // PointGraphics has no eyeOffset, so a marker that must stay at its true altitude
      // wins the depth test instead of being lifted out of the geometry it collides with.
      ...(alwaysOnTop ? { disableDepthTestDistance: Number.POSITIVE_INFINITY } : {}),
    },
  });
  if (annotation) attachProcedureAnnotation(entity, annotation);
}

export function representativePoint(points: GeoPoint[]): GeoPoint | null {
  if (points.length === 0) return null;
  return points[Math.floor((points.length - 1) / 2)];
}

export function pointAtStationFromSamples(
  centerline: GeoPoint[],
  samples: Array<{ stationNm: number }>,
  stationNm: number,
): GeoPoint | null {
  const count = Math.min(centerline.length, samples.length);
  if (count === 0) return null;
  if (count === 1 || stationNm <= samples[0].stationNm) return centerline[0];

  for (let index = 0; index < count - 1; index += 1) {
    const startStationNm = samples[index].stationNm;
    const endStationNm = samples[index + 1].stationNm;
    if (stationNm <= endStationNm || index === count - 2) {
      const spanNm = endStationNm - startStationNm;
      const ratio = spanNm <= 1e-9
        ? 0
        : Math.min(1, Math.max(0, (stationNm - startStationNm) / spanNm));
      return interpolateGreatCircle(centerline[index], centerline[index + 1], ratio);
    }
  }

  return centerline[count - 1];
}

export function procedureEntityShow(
  baseVisible: boolean,
  annotation: ProcedureEntityAnnotation | null,
  displayLevel: ProcedureDisplayLevel,
  isLabel = false,
  annotationVisible = false,
): boolean {
  return (
    baseVisible &&
    isProcedureAnnotationVisibleAtDisplayLevel(annotation, displayLevel) &&
    (!isLabel || annotationVisible)
  );
}

export function entityIdSuffix(value: string): string {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

export function addAnnotationLabel(
  viewer: Cesium.Viewer,
  annotation: ProcedureEntityAnnotation,
  anchor: GeoPoint | null,
  visible: boolean,
  eyeOffsetM?: number,
): string | null {
  if (!anchor) return null;
  const id = `${PROCEDURE_ANNOTATION_LABEL_PREFIX}${annotation.entityId}`;
  // eyeOffsetM anchors the label AT the geo point and separates it in eye space instead,
  // for labels whose anchor altitude is meaningful data rather than draped decoration.
  const entity = viewer.entities.add({
    id,
    name: `${annotation.title} label`,
    show: visible,
    position: geoToCartesian(anchor, eyeOffsetM === undefined ? 18 : 0),
    label: {
      text: annotation.label,
      font: "12px sans-serif",
      fillColor: Cesium.Color.WHITE,
      outlineColor: Cesium.Color.BLACK,
      outlineWidth: 3,
      showBackground: true,
      backgroundColor: Cesium.Color.BLACK.withAlpha(0.55),
      scale: 0.9,
      ...(eyeOffsetM === undefined
        ? {}
        : { eyeOffset: new Cesium.Cartesian3(0, eyeOffsetM, 0) }),
    },
  });
  attachProcedureAnnotation(entity, annotation);
  return id;
}

export function addMeasurementLabel(
  viewer: Cesium.Viewer,
  id: string,
  name: string,
  anchor: GeoPoint | null,
  text: string,
  visible: boolean,
  annotation?: ProcedureEntityAnnotation,
): string | null {
  if (!anchor || !text) return null;
  const entity = viewer.entities.add({
    id,
    name,
    show: visible,
    position: geoToCartesian(anchor, 18),
    label: {
      text,
      font: "12px sans-serif",
      fillColor: Cesium.Color.WHITE,
      outlineColor: Cesium.Color.BLACK,
      outlineWidth: 3,
      showBackground: true,
      backgroundColor: Cesium.Color.BLACK.withAlpha(0.66),
      scale: 0.95,
    },
  });
  if (annotation) attachProcedureAnnotation(entity, annotation);
  return id;
}

export function addRibbonPolygon(
  viewer: Cesium.Viewer,
  id: string,
  name: string,
  ribbon: VariableWidthRibbonGeometry | undefined,
  visible: boolean,
  material: Cesium.Color,
  altitudeOffsetM = 0,
  annotation?: ProcedureEntityAnnotation,
): void {
  if (!ribbon || ribbon.leftGeoBoundary.length < 2 || ribbon.rightGeoBoundary.length < 2) return;
  const polygonPoints = [...ribbon.leftGeoBoundary, ...ribbon.rightGeoBoundary.slice().reverse()];
  const entity = viewer.entities.add({
    id,
    name,
    show: visible,
    polygon: {
      hierarchy: new Cesium.PolygonHierarchy(
        polygonPoints.map((point) => geoToCartesian(point, altitudeOffsetM)),
      ),
      material,
      perPositionHeight: true,
      outline: true,
      outlineColor: OUTLINE_COLOR,
    },
  });
  if (annotation) attachProcedureAnnotation(entity, annotation);
}

export function addRibbonBoundaryPolylines(
  viewer: Cesium.Viewer,
  id: string,
  name: string,
  ribbon: VariableWidthRibbonGeometry | undefined,
  visible: boolean,
  material: Cesium.Color,
  altitudeOffsetM: number,
  annotation?: ProcedureEntityAnnotation,
): string[] {
  if (!ribbon || ribbon.leftGeoBoundary.length < 2 || ribbon.rightGeoBoundary.length < 2) return [];
  const leftId = `${id}-left`;
  const rightId = `${id}-right`;
  addPolyline(
    viewer,
    leftId,
    `${name} left boundary`,
    ribbon.leftGeoBoundary.map((point) => elevatedPoint(point, altitudeOffsetM)),
    visible,
    3,
    material,
    annotation,
  );
  addPolyline(
    viewer,
    rightId,
    `${name} right boundary`,
    ribbon.rightGeoBoundary.map((point) => elevatedPoint(point, altitudeOffsetM)),
    visible,
    3,
    material,
    annotation,
  );
  return [leftId, rightId];
}

export function addRibbonCrossRibs(
  viewer: Cesium.Viewer,
  id: string,
  name: string,
  ribbon: VariableWidthRibbonGeometry | undefined,
  visible: boolean,
  material: Cesium.Color,
  altitudeOffsetM: number,
  annotation?: ProcedureEntityAnnotation,
): string[] {
  if (!ribbon || ribbon.leftGeoBoundary.length < 2 || ribbon.rightGeoBoundary.length < 2) return [];

  const ribIds: string[] = [];
  const lastIndex = Math.min(ribbon.leftGeoBoundary.length, ribbon.rightGeoBoundary.length) - 1;
  const indexes = Array.from(
    new Set([
      0,
      Math.round(lastIndex * 0.25),
      Math.round(lastIndex * 0.5),
      Math.round(lastIndex * 0.75),
      lastIndex,
    ]),
  ).filter((index) => index >= 0 && index <= lastIndex);

  indexes.forEach((index) => {
    const ribId = `${id}-rib-${index}`;
    addPolyline(
      viewer,
      ribId,
      `${name} station rib ${index}`,
      [
        elevatedPoint(ribbon.leftGeoBoundary[index], altitudeOffsetM),
        elevatedPoint(ribbon.rightGeoBoundary[index], altitudeOffsetM),
      ],
      visible,
      2,
      material,
      annotation,
    );
    ribIds.push(ribId);
  });

  return ribIds;
}
