/**
 * procedureEntities/protectionSurfaceEntities.ts
 * ----------------------------------------------
 * A branch's protection surfaces in 3D (final OEA, LNAV/VNAV OCS, precision final surfaces, missed sections), each with
 * its annotation and, when asked, its width measurements.
 */

import * as Cesium from "cesium";
import type { ProcedureDisplayLevel } from "../../data/procedureAnnotations";
import type { BranchGeometryBundle, ProcedureRenderBundle } from "../../data/procedureRenderBundle";
import {
  annotationBase,
  diagnosticsForProtectionSurface,
  param,
  precisionSurfaceLabel,
  protectionSurfaceAnnotationStatus,
  protectionSurfaceParams,
  segmentBaseEntityId,
  segmentBundleForSurface,
  surfaceSegmentParams,
} from "./annotationText";
import {
  addAnnotationLabel,
  addRibbonBoundaryPolylines,
  addRibbonCrossRibs,
  addRibbonPolygon,
  entityIdSuffix,
  procedureEntityShow,
  representativePoint,
} from "./entityKit";
import {
  LNAV_VNAV_OCS_EDGE_COLOR,
  LNAV_VNAV_OCS_EDGE_HEIGHT_OFFSET_M,
  LNAV_VNAV_OCS_HEIGHT_OFFSET_M,
  LNAV_VNAV_OCS_PRIMARY_COLOR,
  LNAV_VNAV_OCS_RIB_COLOR,
  LNAV_VNAV_OCS_RIB_HEIGHT_OFFSET_M,
  LNAV_VNAV_OCS_SECONDARY_COLOR,
  LNAV_VNAV_OCS_SECONDARY_EDGE_COLOR,
  MISSED_CA_ESTIMATED_SURFACE_COLOR,
  MISSED_CONNECTOR_SURFACE_COLOR,
  MISSED_SURFACE_COLOR,
  MISSED_SURFACE_HEIGHT_OFFSET_M,
  OEA_HEIGHT_OFFSET_M,
  PRECISION_FINAL_SURFACE_COLOR,
  PRECISION_FINAL_SURFACE_HEIGHT_OFFSET_M,
  PRIMARY_COLOR,
  PROCEDURE_SEGMENT_ENTITY_PREFIX,
  SECONDARY_COLOR,
  TURNING_MISSED_DEBUG_HEIGHT_OFFSET_M,
  TURNING_MISSED_DEBUG_SURFACE_COLOR,
  TURNING_MISSED_PRIMITIVE_COLOR,
} from "./style";
import { addFinalOeaStationMarkers } from "./widthMarkers";

export function addBranchProtectionSurfaceEntities(
  viewer: Cesium.Viewer,
  bundle: ProcedureRenderBundle,
  branchBundle: BranchGeometryBundle,
  visible: boolean,
  annotationVisible: boolean,
  widthMeasurementVisible: boolean,
  displayLevel: ProcedureDisplayLevel,
): string[] {
  const ids: string[] = [];
  const protectionSurfaces = branchBundle.protectionSurfaces ?? [];
  const missedConnectorSurfaces = protectionSurfaces.filter(
    (surface) => surface.kind === "MISSED_CONNECTOR",
  );

  protectionSurfaces.forEach((surface) => {
    const segmentBundle = segmentBundleForSurface(branchBundle, surface);
    const baseId = segmentBaseEntityId(bundle, surface.segmentId);
    const segmentName = `${bundle.procedureName} ${segmentBundle?.segment.segmentType ?? surface.kind}`;
    const diagnostics = diagnosticsForProtectionSurface(surface, segmentBundle);
    const status = protectionSurfaceAnnotationStatus(surface);
    const commonParameters = [
      ...surfaceSegmentParams(segmentBundle),
      ...protectionSurfaceParams(surface),
    ];

    if (surface.kind === "FINAL_LNAV_OEA") {
      const primaryId = `${baseId}-oea-primary`;
      const annotation = annotationBase({
        entityId: primaryId,
        label: "LNAV OEA",
        title: `${segmentName} LNAV OEA primary`,
        kind: "FINAL_OEA",
        status,
        bundle,
        branchBundle,
        segment: segmentBundle?.segment,
        legs: segmentBundle?.legs,
        parameters: commonParameters,
        diagnostics,
      });
      addRibbonPolygon(
        viewer,
        primaryId,
        `${segmentName} LNAV OEA primary`,
        surface.lateral.primary,
        procedureEntityShow(visible, annotation, displayLevel),
        PRIMARY_COLOR,
        OEA_HEIGHT_OFFSET_M,
        annotation,
      );
      ids.push(primaryId);
      const labelId = addAnnotationLabel(
        viewer,
        annotation,
        representativePoint(surface.lateral.primary.leftGeoBoundary),
        procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
      );
      if (labelId) ids.push(labelId);

      if (surface.lateral.secondaryOuter) {
        const secondaryId = `${baseId}-oea-secondary`;
        const secondaryAnnotation = {
          ...annotation,
          entityId: secondaryId,
          title: `${segmentName} LNAV OEA secondary`,
        };
        addRibbonPolygon(
          viewer,
          secondaryId,
          `${segmentName} LNAV OEA secondary`,
          surface.lateral.secondaryOuter,
          procedureEntityShow(visible, secondaryAnnotation, displayLevel),
          SECONDARY_COLOR,
          OEA_HEIGHT_OFFSET_M,
          secondaryAnnotation,
        );
        ids.push(secondaryId);
      }
      ids.push(
        ...addFinalOeaStationMarkers({
          viewer,
          bundle,
          branchBundle,
          segmentBundle,
          baseId,
          segmentName,
          centerline: surface.centerline.geoPositions,
          primary: surface.lateral.primary,
          secondaryOuter: surface.lateral.secondaryOuter,
          widthSamples: surface.lateral.widthSamples,
          visible: visible && widthMeasurementVisible,
          annotationVisible,
          displayLevel,
          diagnostics,
        }),
      );
      return;
    }

    if (surface.kind === "FINAL_LNAV_VNAV_OCS") {
      const primaryId = `${baseId}-lnav-vnav-ocs-primary`;
      const annotation = annotationBase({
        entityId: primaryId,
        label: "LNAV/VNAV OCS",
        title: `${segmentName} LNAV/VNAV OCS primary`,
        kind: "LNAV_VNAV_OCS",
        status,
        bundle,
        branchBundle,
        segment: segmentBundle?.segment,
        legs: segmentBundle?.legs,
        parameters: commonParameters,
        diagnostics,
      });
      addRibbonPolygon(
        viewer,
        primaryId,
        `${segmentName} LNAV/VNAV OCS primary`,
        surface.lateral.primary,
        procedureEntityShow(visible, annotation, displayLevel),
        LNAV_VNAV_OCS_PRIMARY_COLOR,
        LNAV_VNAV_OCS_HEIGHT_OFFSET_M,
        annotation,
      );
      ids.push(primaryId);
      ids.push(
        ...addRibbonBoundaryPolylines(
          viewer,
          `${baseId}-lnav-vnav-ocs-primary-boundary`,
          `${segmentName} LNAV/VNAV OCS primary`,
          surface.lateral.primary,
          procedureEntityShow(visible, annotation, displayLevel),
          LNAV_VNAV_OCS_EDGE_COLOR,
          LNAV_VNAV_OCS_EDGE_HEIGHT_OFFSET_M,
          annotation,
        ),
        ...addRibbonCrossRibs(
          viewer,
          `${baseId}-lnav-vnav-ocs-primary`,
          `${segmentName} LNAV/VNAV OCS primary`,
          surface.lateral.primary,
          procedureEntityShow(visible, annotation, displayLevel),
          LNAV_VNAV_OCS_RIB_COLOR,
          LNAV_VNAV_OCS_RIB_HEIGHT_OFFSET_M,
          annotation,
        ),
      );
      const labelId = addAnnotationLabel(
        viewer,
        annotation,
        representativePoint(surface.centerline.geoPositions),
        procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
      );
      if (labelId) ids.push(labelId);

      if (surface.lateral.secondaryOuter) {
        const secondaryId = `${baseId}-lnav-vnav-ocs-secondary`;
        const secondaryAnnotation = {
          ...annotation,
          entityId: secondaryId,
          title: `${segmentName} LNAV/VNAV OCS secondary`,
        };
        addRibbonPolygon(
          viewer,
          secondaryId,
          `${segmentName} LNAV/VNAV OCS secondary`,
          surface.lateral.secondaryOuter,
          procedureEntityShow(visible, secondaryAnnotation, displayLevel),
          LNAV_VNAV_OCS_SECONDARY_COLOR,
          LNAV_VNAV_OCS_HEIGHT_OFFSET_M,
          secondaryAnnotation,
        );
        ids.push(secondaryId);
        ids.push(
          ...addRibbonBoundaryPolylines(
            viewer,
            `${baseId}-lnav-vnav-ocs-secondary-boundary`,
            `${segmentName} LNAV/VNAV OCS secondary`,
            surface.lateral.secondaryOuter,
            procedureEntityShow(visible, secondaryAnnotation, displayLevel),
            LNAV_VNAV_OCS_SECONDARY_EDGE_COLOR,
            LNAV_VNAV_OCS_EDGE_HEIGHT_OFFSET_M,
            secondaryAnnotation,
          ),
        );
      }
      return;
    }

    if (surface.kind === "FINAL_PRECISION_DEBUG") {
      const label = precisionSurfaceLabel(surface);
      const surfaceId = `${baseId}-precision-${surface.surfaceId.slice(surface.segmentId.length + 1)}`;
      const annotation = annotationBase({
        entityId: surfaceId,
        label: `${label} estimate`,
        title: `${segmentName} ${label} debug estimate`,
        kind: "PRECISION_SURFACE",
        status,
        bundle,
        branchBundle,
        segment: segmentBundle?.segment,
        legs: segmentBundle?.legs,
        parameters: commonParameters,
        diagnostics,
      });
      addRibbonPolygon(
        viewer,
        surfaceId,
        `${segmentName} ${label} debug estimate`,
        surface.lateral.primary,
        procedureEntityShow(visible, annotation, displayLevel),
        PRECISION_FINAL_SURFACE_COLOR,
        PRECISION_FINAL_SURFACE_HEIGHT_OFFSET_M,
        annotation,
      );
      ids.push(surfaceId);
      const labelId = addAnnotationLabel(
        viewer,
        annotation,
        representativePoint(surface.centerline.geoPositions),
        procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
      );
      if (labelId) ids.push(labelId);
      return;
    }

    if (surface.kind === "TURNING_MISSED_DEBUG") {
      const suffix = entityIdSuffix(
        surface.surfaceId.slice(surface.segmentId.length + 1) || surface.surfaceId,
      );
      const surfaceEntityId = `${baseId}-turning-missed-debug-${suffix}`;
      const annotation = annotationBase({
        entityId: surfaceEntityId,
        label: "Turning missed debug",
        title: `${segmentName} turning missed debug surface`,
        kind: "TURNING_MISSED_DEBUG",
        status,
        bundle,
        branchBundle,
        segment: segmentBundle?.segment,
        legs: segmentBundle?.legs,
        parameters: [
          param("Geometry meaning", "Debug placeholder only; not certified TIA, wind spiral, or TERPS protection"),
          ...commonParameters,
        ],
        diagnostics,
      });
      addRibbonPolygon(
        viewer,
        surfaceEntityId,
        `${segmentName} turning missed debug surface`,
        surface.lateral.primary,
        procedureEntityShow(visible, annotation, displayLevel),
        TURNING_MISSED_DEBUG_SURFACE_COLOR,
        TURNING_MISSED_DEBUG_HEIGHT_OFFSET_M,
        annotation,
      );
      ids.push(surfaceEntityId);
      ids.push(
        ...addRibbonBoundaryPolylines(
          viewer,
          `${surfaceEntityId}-boundary`,
          `${segmentName} turning missed debug surface`,
          surface.lateral.primary,
          procedureEntityShow(visible, annotation, displayLevel),
          TURNING_MISSED_PRIMITIVE_COLOR,
          TURNING_MISSED_DEBUG_HEIGHT_OFFSET_M + 2,
          annotation,
        ),
      );
      const labelId = addAnnotationLabel(
        viewer,
        annotation,
        representativePoint(surface.centerline.geoPositions),
        procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
      );
      if (labelId) ids.push(labelId);
      return;
    }

    if (surface.kind === "MISSED_SECTION_1" || surface.kind === "MISSED_SECTION_2_STRAIGHT") {
      const estimated = surface.status !== "SOURCE_BACKED";
      const color = estimated ? MISSED_CA_ESTIMATED_SURFACE_COLOR : MISSED_SURFACE_COLOR;
      const name = estimated
        ? `${segmentName} CA estimated missed section`
        : `${segmentName} missed section`;
      const primaryId = `${baseId}-missed-surface-primary`;
      const annotation = annotationBase({
        entityId: primaryId,
        label: estimated ? "Missed CA estimate" : "Missed surface",
        title: `${name} primary`,
        kind: "MISSED_SURFACE",
        status,
        bundle,
        branchBundle,
        segment: segmentBundle?.segment,
        legs: segmentBundle?.legs,
        parameters: commonParameters,
        diagnostics,
      });
      addRibbonPolygon(
        viewer,
        primaryId,
        `${name} primary`,
        surface.lateral.primary,
        procedureEntityShow(visible, annotation, displayLevel),
        color,
        MISSED_SURFACE_HEIGHT_OFFSET_M,
        annotation,
      );
      ids.push(primaryId);
      const labelId = addAnnotationLabel(
        viewer,
        annotation,
        representativePoint(surface.lateral.primary.leftGeoBoundary),
        procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
      );
      if (labelId) ids.push(labelId);

      if (surface.lateral.secondaryOuter) {
        const secondaryId = `${baseId}-missed-surface-secondary`;
        const secondaryAnnotation = {
          ...annotation,
          entityId: secondaryId,
          title: `${name} secondary`,
        };
        addRibbonPolygon(
          viewer,
          secondaryId,
          `${name} secondary`,
          surface.lateral.secondaryOuter,
          procedureEntityShow(visible, secondaryAnnotation, displayLevel),
          color,
          MISSED_SURFACE_HEIGHT_OFFSET_M,
          secondaryAnnotation,
        );
        ids.push(secondaryId);
      }
      return;
    }

    if (surface.kind === "MISSED_CONNECTOR") {
      const connectorIndex = missedConnectorSurfaces.findIndex(
        (candidate) => candidate.surfaceId === surface.surfaceId,
      );
      const index = connectorIndex < 0 ? 0 : connectorIndex;
      const baseConnectorId =
        `${PROCEDURE_SEGMENT_ENTITY_PREFIX}${bundle.packageId}-${branchBundle.branchId}` +
        `-missed-connector-surface-${index}`;
      const targetFixNote = surface.lateral.notes.find((note) => note.startsWith("Target fix "));
      const targetFixLabel = targetFixNote
        ?.replace(/^Target fix\s+/, "")
        .replace(/\.$/, "");
      const primaryId = `${baseConnectorId}-primary`;
      const annotation = annotationBase({
        entityId: primaryId,
        label: targetFixLabel ? `Connector to ${targetFixLabel}` : "Missed connector",
        title: `${bundle.procedureName} estimated missed connector surface`,
        kind: "MISSED_CONNECTOR_SURFACE",
        status,
        bundle,
        branchBundle,
        segment: segmentBundle?.segment,
        legs: segmentBundle?.legs,
        parameters: [
          param("Source CA leg", surface.sourceLegIds.join(", ")),
          param("Target fix", targetFixLabel),
          param("Distance", `${surface.centerline.geodesicLengthNm.toFixed(2)} NM`),
          param("Geometry meaning", "Estimated connector surface; not certified TERPS construction"),
          ...commonParameters,
        ],
        diagnostics,
      });
      addRibbonPolygon(
        viewer,
        primaryId,
        `${bundle.procedureName} estimated missed connector surface primary`,
        surface.lateral.primary,
        procedureEntityShow(visible, annotation, displayLevel),
        MISSED_CONNECTOR_SURFACE_COLOR,
        MISSED_SURFACE_HEIGHT_OFFSET_M,
        annotation,
      );
      ids.push(primaryId);

      const labelId = addAnnotationLabel(
        viewer,
        annotation,
        representativePoint(surface.lateral.primary.leftGeoBoundary),
        procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
      );
      if (labelId) ids.push(labelId);

      if (surface.lateral.secondaryOuter) {
        const secondaryId = `${baseConnectorId}-secondary`;
        const secondaryAnnotation = {
          ...annotation,
          entityId: secondaryId,
          title: `${bundle.procedureName} estimated missed connector surface secondary`,
        };
        addRibbonPolygon(
          viewer,
          secondaryId,
          `${bundle.procedureName} estimated missed connector surface secondary`,
          surface.lateral.secondaryOuter,
          procedureEntityShow(visible, secondaryAnnotation, displayLevel),
          MISSED_CONNECTOR_SURFACE_COLOR,
          MISSED_SURFACE_HEIGHT_OFFSET_M,
          secondaryAnnotation,
        );
        ids.push(secondaryId);
      }
    }
  });

  return ids;
}
