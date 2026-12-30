/**
 * procedureEntities/segmentEntities.ts
 * ------------------------------------
 * One segment's entities: its centreline, primary and secondary envelope, final OEA and surfaces, turn fill, connectors,
 * missed-approach surfaces and CA guides, the fixes' labels and altitude constraint markers.
 */

import * as Cesium from "cesium";
import {
  altitudeConstraintLabel,
  altitudeConstraintReferenceFt,
  altitudeConstraintText,
  type DisplayAltitudeConstraint,
} from "../../data/altitudeConstraints";
import type { ProcedureDisplayLevel } from "../../data/procedureAnnotations";
import type { ProcedurePackage, ProcedurePackageFix } from "../../data/procedurePackage";
import type { BranchGeometryBundle, ProcedureRenderBundle, ProcedureSegmentRenderBundle } from "../../data/procedureRenderBundle";
import { buildFinalVerticalReferenceRibbon, finalVerticalReferencePoints } from "../../data/procedureVerticalGuidance";
import type { GeoPoint } from "../../utils/procedureGeoMath";
import {
  annotationBase,
  compactSegmentType,
  formatSourceRef,
  isFinalSegment,
  param,
  protectionSurfaceForSegment,
  segmentParams,
  sourceRefsFromLegs,
  sourceRefsFromSegment,
} from "./annotationText";
import {
  addAnnotationLabel,
  addPoint,
  addPolyline,
  addRibbonBoundaryPolylines,
  addRibbonCrossRibs,
  addRibbonPolygon,
  elevatedPoint,
  procedureEntityShow,
  representativePoint,
} from "./entityKit";
import {
  ALIGNED_CONNECTOR_FILL_HEIGHT_OFFSET_M,
  ALIGNED_CONNECTOR_LINE_HEIGHT_OFFSET_M,
  ALTITUDE_CONSTRAINT_LABEL_EYE_OFFSET_M,
  ALTITUDE_CONSTRAINT_LEADER_LENGTH_M,
  CA_CENTERLINE_COLOR,
  CA_CENTERLINE_HEIGHT_OFFSET_M,
  CA_COURSE_GUIDE_COLOR,
  CA_COURSE_GUIDE_HEIGHT_OFFSET_M,
  CA_ENDPOINT_COLOR,
  CA_ENDPOINT_HEIGHT_OFFSET_M,
  CENTERLINE_COLOR,
  CONNECTOR_COLOR,
  CONNECTOR_HEIGHT_OFFSET_M,
  CONNECTOR_LINE_COLOR,
  ENVELOPE_HEIGHT_OFFSET_M,
  FINAL_SURFACE_STATUS_COLOR,
  FINAL_SURFACE_STATUS_HEIGHT_OFFSET_M,
  FINAL_VERTICAL_REFERENCE_BAND_COLOR,
  FINAL_VERTICAL_REFERENCE_BAND_HEIGHT_OFFSET_M,
  FINAL_VERTICAL_REFERENCE_COLOR,
  FINAL_VERTICAL_REFERENCE_HEIGHT_OFFSET_M,
  PRIMARY_COLOR,
  PROCEDURE_SEGMENT_ENTITY_PREFIX,
  SECONDARY_COLOR,
  TURNING_MISSED_DEBUG_COLOR,
  TURNING_MISSED_DEBUG_HEIGHT_OFFSET_M,
  TURN_FILL_COLOR,
} from "./style";
import { addSegmentEnvelopeWidthMarkers } from "./widthMarkers";

function altitudeConstraintColor(
  constraint: DisplayAltitudeConstraint | null | undefined,
  alpha: number,
): Cesium.Color {
  if (constraint?.kind === "AT_OR_ABOVE") return Cesium.Color.CYAN.withAlpha(alpha);
  if (constraint?.kind === "AT_OR_BELOW") return Cesium.Color.ORANGE.withAlpha(alpha);
  if (constraint?.kind === "WINDOW") return Cesium.Color.MAGENTA.withAlpha(alpha);
  if (constraint?.kind === "UNKNOWN") return Cesium.Color.WHITE.withAlpha(alpha);
  return Cesium.Color.LIME.withAlpha(alpha);
}

function fixGeoPointAtAltitude(fix: ProcedurePackageFix, altitudeFtMsl: number): GeoPoint | null {
  if (
    typeof fix.lonDeg !== "number" ||
    typeof fix.latDeg !== "number" ||
    !Number.isFinite(fix.lonDeg) ||
    !Number.isFinite(fix.latDeg)
  ) {
    return null;
  }
  return {
    lonDeg: fix.lonDeg,
    latDeg: fix.latDeg,
    altM: altitudeFtMsl * 0.3048,
  };
}

function importantFixRole(fix: ProcedurePackageFix): string | null {
  const importantRoles = ["IAF", "IF", "PFAF", "FAF", "MAP", "MAHF", "RWY", "FROP"];
  return fix.role.find((role) => importantRoles.includes(role)) ?? null;
}

export function addFixLabelEntities(
  viewer: Cesium.Viewer,
  bundle: ProcedureRenderBundle,
  branchBundle: BranchGeometryBundle,
  pkg: ProcedurePackage,
  visible: boolean,
  annotationVisible: boolean,
  displayLevel: ProcedureDisplayLevel,
): string[] {
  const ids: string[] = [];
  pkg.sharedFixes.forEach((fix) => {
    const role = importantFixRole(fix);
    if (!role || fix.latDeg === null || fix.lonDeg === null) return;
    const entityId = `${PROCEDURE_SEGMENT_ENTITY_PREFIX}${bundle.packageId}-fix-${fix.fixId}`;
    const annotation = annotationBase({
      entityId,
      label: `${role} ${fix.ident}`,
      title: `${fix.ident} procedure fix`,
      kind: "FIX",
      status: "SOURCE_BACKED",
      bundle,
      branchBundle,
      parameters: [
        param("Fix", fix.ident),
        param("Role", fix.role.join(", ")),
        param("Elevation", fix.altFtMsl === null ? null : `${fix.altFtMsl} ft`),
      ],
      sourceRefs: fix.sourceRefs.map(formatSourceRef),
    });
    const labelId = addAnnotationLabel(
      viewer,
      annotation,
      { lonDeg: fix.lonDeg, latDeg: fix.latDeg, altM: (fix.altFtMsl ?? 0) * 0.3048 },
      procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
    );
    if (labelId) ids.push(labelId);
  });
  return ids;
}

export function addSegmentEntities(
  viewer: Cesium.Viewer,
  bundle: ProcedureRenderBundle,
  branchBundle: BranchGeometryBundle,
  segmentBundle: ProcedureSegmentRenderBundle,
  pkg: ProcedurePackage | null,
  visible: boolean,
  annotationVisible: boolean,
  widthMeasurementVisible: boolean,
  displayLevel: ProcedureDisplayLevel,
): string[] {
  const ids: string[] = [];
  const baseId = `${PROCEDURE_SEGMENT_ENTITY_PREFIX}${bundle.packageId}-${segmentBundle.segment.segmentId}`;
  const segmentName = `${bundle.procedureName} ${segmentBundle.segment.segmentType}`;
  const segmentDiagnostics = segmentBundle.diagnostics.map((diagnostic) => diagnostic.message);
  const centerlineEstimated = segmentBundle.segmentGeometry.diagnostics.some(
    (diagnostic) => diagnostic.code === "ESTIMATED_CA_GEOMETRY",
  );
  const centerlineId = `${baseId}-centerline`;
  const centerlineAnnotation = annotationBase({
    entityId: centerlineId,
    label: compactSegmentType(segmentBundle.segment.segmentType),
    title: `${segmentName} centerline`,
    kind: "SEGMENT_CENTERLINE",
    status: centerlineEstimated ? "ESTIMATED" : "SOURCE_BACKED",
    bundle,
    branchBundle,
    segment: segmentBundle.segment,
    legs: segmentBundle.legs,
    parameters: segmentParams(segmentBundle.segment, segmentBundle.legs),
    diagnostics: segmentDiagnostics,
    sourceRefs: sourceRefsFromLegs(segmentBundle.legs),
  });
  addPolyline(
    viewer,
    centerlineId,
    `${segmentName} centerline`,
    segmentBundle.segmentGeometry.centerline.geoPositions,
    procedureEntityShow(visible, centerlineAnnotation, displayLevel),
    4,
    CENTERLINE_COLOR,
    centerlineAnnotation,
  );
  ids.push(centerlineId);
  const centerlineLabelId = addAnnotationLabel(
    viewer,
    centerlineAnnotation,
    representativePoint(segmentBundle.segmentGeometry.centerline.geoPositions),
    procedureEntityShow(visible, centerlineAnnotation, displayLevel, true, annotationVisible),
  );
  if (centerlineLabelId) ids.push(centerlineLabelId);

  if (isFinalSegment(segmentBundle.segment)) {
    const verticalReferencePoints = finalVerticalReferencePoints(
      segmentBundle,
      branchBundle.protectionSurfaces,
    );
    if (verticalReferencePoints.length >= 2) {
      const verticalReferenceBandId = `${baseId}-final-vertical-reference-band`;
      const verticalReferenceId = `${baseId}-final-vertical-reference`;
      const estimatedFromThreshold =
        !protectionSurfaceForSegment(
          branchBundle,
          segmentBundle.segment.segmentId,
          "FINAL_LNAV_VNAV_OCS",
        ) &&
        typeof segmentBundle.segment.verticalRule?.tchFt !== "number";
      const verticalReferenceAnnotation = annotationBase({
        entityId: verticalReferenceId,
        label: `GPA ${segmentBundle.segment.verticalRule?.gpaDeg?.toFixed(1) ?? "?"} deg`,
        title: `${segmentName} final vertical reference`,
        kind: "FINAL_VERTICAL_REFERENCE",
        status: "ESTIMATED",
        bundle,
        branchBundle,
        segment: segmentBundle.segment,
        legs: segmentBundle.legs,
        parameters: [
          ...segmentParams(segmentBundle.segment, segmentBundle.legs),
          param("GPA", `${segmentBundle.segment.verticalRule?.gpaDeg} deg`),
          param("TCH", segmentBundle.segment.verticalRule?.tchFt === undefined
            ? "Not available"
            : `${segmentBundle.segment.verticalRule.tchFt} ft`),
          param("Basis", estimatedFromThreshold ? "Threshold/MAPt elevation estimate" : "GPA/TCH surface centerline"),
        ],
        diagnostics: estimatedFromThreshold
          ? [
              ...segmentDiagnostics,
              "TCH is not available; final vertical reference is anchored at runway/MAPt elevation.",
            ]
          : segmentDiagnostics,
        sourceRefs: sourceRefsFromSegment(segmentBundle.segment),
      });
      const referenceRibbon = buildFinalVerticalReferenceRibbon(
        segmentBundle,
        verticalReferencePoints,
        branchBundle.protectionSurfaces,
      );
      addRibbonPolygon(
        viewer,
        verticalReferenceBandId,
        `${segmentName} final vertical reference band`,
        referenceRibbon ?? undefined,
        procedureEntityShow(visible, verticalReferenceAnnotation, displayLevel),
        FINAL_VERTICAL_REFERENCE_BAND_COLOR,
        FINAL_VERTICAL_REFERENCE_BAND_HEIGHT_OFFSET_M,
        verticalReferenceAnnotation,
      );
      ids.push(verticalReferenceBandId);
      addPolyline(
        viewer,
        verticalReferenceId,
        `${segmentName} final vertical reference`,
        verticalReferencePoints.map((point) =>
          elevatedPoint(point, FINAL_VERTICAL_REFERENCE_HEIGHT_OFFSET_M),
        ),
        procedureEntityShow(visible, verticalReferenceAnnotation, displayLevel),
        5,
        FINAL_VERTICAL_REFERENCE_COLOR,
        verticalReferenceAnnotation,
      );
      ids.push(verticalReferenceId);
      const verticalReferenceLabelId = addAnnotationLabel(
        viewer,
        verticalReferenceAnnotation,
        representativePoint(
          verticalReferencePoints.map((point) =>
            elevatedPoint(point, FINAL_VERTICAL_REFERENCE_HEIGHT_OFFSET_M),
          ),
        ),
        procedureEntityShow(visible, verticalReferenceAnnotation, displayLevel, true, annotationVisible),
      );
      if (verticalReferenceLabelId) ids.push(verticalReferenceLabelId);
    }
  }

  if (pkg) {
    const fixById = new Map(pkg.sharedFixes.map((fix) => [fix.fixId, fix]));
    segmentBundle.legs.forEach((leg) => {
      const constraint = leg.requiredAltitude;
      const altitudeFtMsl = altitudeConstraintReferenceFt(constraint);
      const endFix = leg.endFixId ? fixById.get(leg.endFixId) : undefined;
      if (altitudeFtMsl === null || !endFix) return;
      const point = fixGeoPointAtAltitude(endFix, altitudeFtMsl);
      if (!point) return;

      const constraintId = `${baseId}-altitude-${leg.legId}`;
      const constraintLabel = altitudeConstraintLabel(endFix.ident, constraint);
      const constraintAnnotation = annotationBase({
        entityId: constraintId,
        label: constraintLabel,
        title: `${segmentName} altitude constraint`,
        kind: "ALTITUDE_CONSTRAINT",
        status: "SOURCE_BACKED",
        bundle,
        branchBundle,
        segment: segmentBundle.segment,
        legs: segmentBundle.legs,
        leg,
        parameters: [
          param("Fix", endFix.ident),
          param("Constraint type", constraint?.kind),
          param("Constraint", altitudeConstraintText(constraint)),
          param("Min altitude", constraint?.minFtMsl === undefined ? null : `${constraint.minFtMsl} ft MSL`),
          param("Max altitude", constraint?.maxFtMsl === undefined ? null : `${constraint.maxFtMsl} ft MSL`),
          param("Source text", constraint?.sourceText),
          param("Leg", leg.legType),
        ],
        diagnostics: segmentDiagnostics,
        sourceRefs: (leg.sourceRefs ?? []).map(formatSourceRef),
      });
      addPoint(
        viewer,
        constraintId,
        `${segmentName} altitude ${endFix.ident} ${Math.round(altitudeFtMsl)} ft`,
        point,
        procedureEntityShow(visible, constraintAnnotation, displayLevel),
        9,
        altitudeConstraintColor(constraint, 0.98),
        0,
        constraintAnnotation,
        true,
      );
      ids.push(constraintId);
      const linkId = `${constraintId}-link`;
      addPolyline(
        viewer,
        linkId,
        `${segmentName} altitude constraint link ${endFix.ident}`,
        // Leader hangs BELOW the datum so the dot itself is the altitude being stated.
        [
          elevatedPoint(point, -ALTITUDE_CONSTRAINT_LEADER_LENGTH_M),
          point,
        ],
        procedureEntityShow(visible, constraintAnnotation, displayLevel),
        2,
        altitudeConstraintColor(constraint, 0.48),
        constraintAnnotation,
      );
      ids.push(linkId);
      const constraintLabelId = addAnnotationLabel(
        viewer,
        constraintAnnotation,
        point,
        procedureEntityShow(visible, constraintAnnotation, displayLevel, true, annotationVisible),
        ALTITUDE_CONSTRAINT_LABEL_EYE_OFFSET_M,
      );
      if (constraintLabelId) ids.push(constraintLabelId);
    });
  }

  const primaryId = `${baseId}-envelope-primary`;
  const primaryAnnotation = annotationBase({
    entityId: primaryId,
    label: "Primary",
    title: `${segmentName} primary envelope`,
    kind: "SEGMENT_ENVELOPE_PRIMARY",
    status: centerlineEstimated ? "ESTIMATED" : "SOURCE_BACKED",
    bundle,
    branchBundle,
    segment: segmentBundle.segment,
    legs: segmentBundle.legs,
    parameters: [
      ...segmentParams(segmentBundle.segment, segmentBundle.legs),
      param("Surface meaning", "Lateral protection footprint"),
      param("Vertical meaning", "Not OCS; not a vertical clearance surface"),
    ],
    diagnostics: segmentDiagnostics,
    sourceRefs: sourceRefsFromSegment(segmentBundle.segment),
  });
  addRibbonPolygon(
    viewer,
    primaryId,
    `${segmentName} primary envelope`,
    segmentBundle.segmentGeometry.primaryEnvelope,
    procedureEntityShow(visible, primaryAnnotation, displayLevel),
    PRIMARY_COLOR,
    ENVELOPE_HEIGHT_OFFSET_M,
    primaryAnnotation,
  );
  ids.push(primaryId);

  const secondaryId = `${baseId}-envelope-secondary`;
  const secondaryAnnotation = annotationBase({
    entityId: secondaryId,
    label: "Secondary",
    title: `${segmentName} secondary envelope`,
    kind: "SEGMENT_ENVELOPE_SECONDARY",
    status: centerlineEstimated ? "ESTIMATED" : "SOURCE_BACKED",
    bundle,
    branchBundle,
    segment: segmentBundle.segment,
    legs: segmentBundle.legs,
    parameters: [
      ...segmentParams(segmentBundle.segment, segmentBundle.legs),
      param("Surface meaning", "Secondary lateral protection footprint"),
      param("Vertical meaning", "Not OCS; not a vertical clearance surface"),
    ],
    diagnostics: segmentDiagnostics,
    sourceRefs: sourceRefsFromSegment(segmentBundle.segment),
  });
  addRibbonPolygon(
    viewer,
    secondaryId,
    `${segmentName} secondary envelope`,
    segmentBundle.segmentGeometry.secondaryEnvelope,
    procedureEntityShow(visible, secondaryAnnotation, displayLevel),
    SECONDARY_COLOR,
    ENVELOPE_HEIGHT_OFFSET_M,
    secondaryAnnotation,
  );
  ids.push(secondaryId);

  if (!protectionSurfaceForSegment(branchBundle, segmentBundle.segment.segmentId, "FINAL_LNAV_OEA")) {
    ids.push(
      ...addSegmentEnvelopeWidthMarkers({
        viewer,
        bundle,
        branchBundle,
        segmentBundle,
        baseId,
        segmentName,
        primary: segmentBundle.segmentGeometry.primaryEnvelope,
        secondaryOuter: segmentBundle.segmentGeometry.secondaryEnvelope ?? null,
        visible: visible && widthMeasurementVisible,
        displayLevel,
        diagnostics: segmentDiagnostics,
      }),
    );
  }

  segmentBundle.segmentGeometry.turnJunctions.forEach((junction) => {
    const turnPrimaryId = `${baseId}-turn-${junction.turnPointIndex}-primary`;
    const turnPrimaryAnnotation = annotationBase({
      entityId: turnPrimaryId,
      label: "Turn fill",
      title: `${segmentName} visual turn fill primary`,
      kind: "TURN_FILL",
      status: "VISUAL_FILL_ONLY",
      bundle,
      branchBundle,
      segment: segmentBundle.segment,
      legs: segmentBundle.legs,
      parameters: [
        param("Turn", `${Math.round(junction.turnAngleDeg)} deg ${junction.turnDirection}`),
        param("Station", `${junction.stationNm.toFixed(2)} NM`),
      ],
      diagnostics: segmentDiagnostics,
    });
    addRibbonPolygon(
      viewer,
      turnPrimaryId,
      `${segmentName} visual turn fill primary`,
      junction.primaryPatch.ribbon,
      procedureEntityShow(visible, turnPrimaryAnnotation, displayLevel),
      TURN_FILL_COLOR,
      CONNECTOR_HEIGHT_OFFSET_M,
      turnPrimaryAnnotation,
    );
    ids.push(turnPrimaryId);

    if (junction.secondaryPatch) {
      const turnSecondaryId = `${baseId}-turn-${junction.turnPointIndex}-secondary`;
      const turnSecondaryAnnotation = {
        ...turnPrimaryAnnotation,
        entityId: turnSecondaryId,
        title: `${segmentName} visual turn fill secondary`,
      };
      addRibbonPolygon(
        viewer,
        turnSecondaryId,
        `${segmentName} visual turn fill secondary`,
        junction.secondaryPatch.ribbon,
        procedureEntityShow(visible, turnSecondaryAnnotation, displayLevel),
        TURN_FILL_COLOR,
        CONNECTOR_HEIGHT_OFFSET_M,
        turnSecondaryAnnotation,
      );
      ids.push(turnSecondaryId);
    }
  });

  if (
    segmentBundle.finalSurfaceStatus &&
    segmentBundle.finalSurfaceStatus.missingSurfaceTypes.length > 0
  ) {
    const statusPoint = representativePoint(segmentBundle.segmentGeometry.centerline.geoPositions);
    if (statusPoint) {
      const statusId = `${baseId}-final-surface-status`;
      const statusAnnotation = annotationBase({
        entityId: statusId,
        label: `Missing: ${segmentBundle.finalSurfaceStatus.missingSurfaceTypes.join(", ")}`,
        title: `${segmentName} missing final surfaces`,
        kind: "MISSING_FINAL_SURFACE",
        status: "MISSING_SOURCE",
        bundle,
        branchBundle,
        segment: segmentBundle.segment,
        legs: segmentBundle.legs,
        parameters: [
          param("Requested", segmentBundle.finalSurfaceStatus.requestedModes.join(", ")),
          param("Constructed", segmentBundle.finalSurfaceStatus.constructedSurfaceTypes.join(", ")),
          param("Missing", segmentBundle.finalSurfaceStatus.missingSurfaceTypes.join(", ")),
        ],
        diagnostics: [...segmentDiagnostics, ...segmentBundle.finalSurfaceStatus.notes],
      });
      addPoint(
        viewer,
        statusId,
        `${segmentName} missing final surfaces: ${segmentBundle.finalSurfaceStatus.missingSurfaceTypes.join(", ")}`,
        statusPoint,
        procedureEntityShow(visible, statusAnnotation, displayLevel),
        11,
        FINAL_SURFACE_STATUS_COLOR,
        FINAL_SURFACE_STATUS_HEIGHT_OFFSET_M,
        statusAnnotation,
      );
      ids.push(statusId);
      const statusLabelId = addAnnotationLabel(
        viewer,
        statusAnnotation,
        elevatedPoint(statusPoint, FINAL_SURFACE_STATUS_HEIGHT_OFFSET_M),
        procedureEntityShow(visible, statusAnnotation, displayLevel, true, annotationVisible),
      );
      if (statusLabelId) ids.push(statusLabelId);
    }
  }

  if (segmentBundle.alignedConnector) {
    const connectorPrimaryId = `${baseId}-connector-primary`;
    const connectorAnnotation = annotationBase({
      entityId: connectorPrimaryId,
      label: "Connector",
      title: `${segmentName} aligned connector primary`,
      kind: "ALIGNED_CONNECTOR",
      status: "ESTIMATED",
      bundle,
      branchBundle,
      segment: segmentBundle.segment,
      legs: segmentBundle.legs,
      parameters: segmentParams(segmentBundle.segment, segmentBundle.legs),
      diagnostics: segmentDiagnostics,
    });
    addRibbonPolygon(
      viewer,
      connectorPrimaryId,
      `${segmentName} aligned connector primary`,
      segmentBundle.alignedConnector.primary,
      procedureEntityShow(visible, connectorAnnotation, displayLevel),
      CONNECTOR_COLOR,
      ALIGNED_CONNECTOR_FILL_HEIGHT_OFFSET_M,
      connectorAnnotation,
    );
    ids.push(connectorPrimaryId);
    const connectorLabelId = addAnnotationLabel(
      viewer,
      connectorAnnotation,
      representativePoint(segmentBundle.alignedConnector.primary.leftGeoBoundary),
      procedureEntityShow(visible, connectorAnnotation, displayLevel, true, annotationVisible),
    );
    if (connectorLabelId) ids.push(connectorLabelId);

    const connectorSecondaryId = `${baseId}-connector-secondary`;
    const connectorSecondaryAnnotation = {
      ...connectorAnnotation,
      entityId: connectorSecondaryId,
      title: `${segmentName} aligned connector secondary`,
    };
    addRibbonPolygon(
      viewer,
      connectorSecondaryId,
      `${segmentName} aligned connector secondary`,
      segmentBundle.alignedConnector.secondaryOuter,
      procedureEntityShow(visible, connectorSecondaryAnnotation, displayLevel),
      CONNECTOR_COLOR,
      ALIGNED_CONNECTOR_FILL_HEIGHT_OFFSET_M,
      connectorSecondaryAnnotation,
    );
    ids.push(connectorSecondaryId);

    ids.push(
      ...addRibbonBoundaryPolylines(
        viewer,
        `${baseId}-connector-primary-boundary`,
        `${segmentName} aligned connector primary`,
        segmentBundle.alignedConnector.primary,
        procedureEntityShow(visible, connectorAnnotation, displayLevel),
        CONNECTOR_LINE_COLOR,
        ALIGNED_CONNECTOR_LINE_HEIGHT_OFFSET_M,
        connectorAnnotation,
      ),
      ...addRibbonCrossRibs(
        viewer,
        `${baseId}-connector-primary`,
        `${segmentName} aligned connector primary`,
        segmentBundle.alignedConnector.primary,
        procedureEntityShow(visible, connectorAnnotation, displayLevel),
        CONNECTOR_LINE_COLOR,
        ALIGNED_CONNECTOR_LINE_HEIGHT_OFFSET_M,
        connectorAnnotation,
      ),
      ...addRibbonBoundaryPolylines(
        viewer,
        `${baseId}-connector-secondary-boundary`,
        `${segmentName} aligned connector secondary`,
        segmentBundle.alignedConnector.secondaryOuter,
        procedureEntityShow(visible, connectorSecondaryAnnotation, displayLevel),
        CONNECTOR_LINE_COLOR,
        ALIGNED_CONNECTOR_LINE_HEIGHT_OFFSET_M,
        connectorSecondaryAnnotation,
      ),
    );
  }

  segmentBundle.missedCourseGuides.forEach((guide) => {
    const guideId = `${baseId}-ca-course-guide-${guide.legId}`;
    const leg = segmentBundle.legs.find((candidate) => candidate.legId === guide.legId);
    const guideAnnotation = annotationBase({
      entityId: guideId,
      label: `CA guide ${Math.round(guide.courseDeg)} deg`,
      title: `${segmentName} CA course guide`,
      kind: "CA_COURSE_GUIDE",
      status: "SOURCE_BACKED",
      bundle,
      branchBundle,
      segment: segmentBundle.segment,
      legs: segmentBundle.legs,
      leg,
      parameters: [
        param("Course", `${guide.courseDeg} deg`),
        param("Guide length", `${guide.guideLengthNm} NM`),
        param("Required altitude", guide.requiredAltitudeFtMsl === null ? null : `${guide.requiredAltitudeFtMsl} ft`),
        param("Start fix", guide.startFixId),
      ],
      diagnostics: segmentDiagnostics,
    });
    addPolyline(
      viewer,
      guideId,
      `${segmentName} CA course guide ${Math.round(guide.courseDeg)} deg`,
      guide.geoPositions.map((point) => elevatedPoint(point, CA_COURSE_GUIDE_HEIGHT_OFFSET_M)),
      procedureEntityShow(visible, guideAnnotation, displayLevel),
      5,
      CA_COURSE_GUIDE_COLOR,
      guideAnnotation,
    );
    ids.push(guideId);
    const guideLabelId = addAnnotationLabel(
      viewer,
      guideAnnotation,
      representativePoint(guide.geoPositions.map((point) => elevatedPoint(point, CA_COURSE_GUIDE_HEIGHT_OFFSET_M))),
      procedureEntityShow(visible, guideAnnotation, displayLevel, true, annotationVisible),
    );
    if (guideLabelId) ids.push(guideLabelId);
  });

  segmentBundle.missedCaCenterlines.forEach((centerline) => {
    const centerlineId = `${baseId}-ca-centerline-${centerline.legId}`;
    const leg = segmentBundle.legs.find((candidate) => candidate.legId === centerline.legId);
    const caCenterlineAnnotation = annotationBase({
      entityId: centerlineId,
      label: "CA centerline estimate",
      title: `${segmentName} CA estimated centerline`,
      kind: "CA_CENTERLINE",
      status: "ESTIMATED",
      bundle,
      branchBundle,
      segment: segmentBundle.segment,
      legs: segmentBundle.legs,
      leg,
      parameters: [
        param("Source endpoint", centerline.sourceEndpointStatus),
        param("Length", `${centerline.geodesicLengthNm.toFixed(2)} NM`),
      ],
      diagnostics: [...segmentDiagnostics, ...centerline.notes],
    });
    addPolyline(
      viewer,
      centerlineId,
      `${segmentName} CA estimated centerline`,
      centerline.geoPositions.map((point) => elevatedPoint(point, CA_CENTERLINE_HEIGHT_OFFSET_M)),
      procedureEntityShow(visible, caCenterlineAnnotation, displayLevel),
      4,
      CA_CENTERLINE_COLOR,
      caCenterlineAnnotation,
    );
    ids.push(centerlineId);
    const centerlineLabelId = addAnnotationLabel(
      viewer,
      caCenterlineAnnotation,
      representativePoint(centerline.geoPositions.map((point) => elevatedPoint(point, CA_CENTERLINE_HEIGHT_OFFSET_M))),
      procedureEntityShow(visible, caCenterlineAnnotation, displayLevel, true, annotationVisible),
    );
    if (centerlineLabelId) ids.push(centerlineLabelId);
  });

  segmentBundle.missedCaEndpoints.forEach((endpoint) => {
    const endpointId = `${baseId}-ca-endpoint-${endpoint.legId}`;
    const leg = segmentBundle.legs.find((candidate) => candidate.legId === endpoint.legId);
    const endpointAnnotation = annotationBase({
      entityId: endpointId,
      label: `CA ${Math.round(endpoint.targetAltitudeFtMsl)} ft`,
      title: `${segmentName} CA estimated endpoint`,
      kind: "CA_ENDPOINT",
      status: "ESTIMATED",
      bundle,
      branchBundle,
      segment: segmentBundle.segment,
      legs: segmentBundle.legs,
      leg,
      parameters: [
        param("Course", `${endpoint.courseDeg} deg`),
        param("Target altitude", `${endpoint.targetAltitudeFtMsl} ft`),
        param("Start altitude", `${endpoint.startAltitudeFtMsl} ft`),
        param("Climb gradient", `${endpoint.climbGradientFtPerNm} ft/NM`),
        param("Distance", `${endpoint.distanceNm.toFixed(2)} NM`),
      ],
      diagnostics: [...segmentDiagnostics, ...endpoint.notes],
    });
    addPoint(
      viewer,
      endpointId,
      `${segmentName} CA estimated endpoint ${Math.round(endpoint.targetAltitudeFtMsl)} ft`,
      endpoint.geoPositions[1],
      procedureEntityShow(visible, endpointAnnotation, displayLevel),
      10,
      CA_ENDPOINT_COLOR,
      CA_ENDPOINT_HEIGHT_OFFSET_M,
      endpointAnnotation,
    );
    ids.push(endpointId);
    const endpointLabelId = addAnnotationLabel(
      viewer,
      endpointAnnotation,
      elevatedPoint(endpoint.geoPositions[1], CA_ENDPOINT_HEIGHT_OFFSET_M),
      procedureEntityShow(visible, endpointAnnotation, displayLevel, true, annotationVisible),
    );
    if (endpointLabelId) ids.push(endpointLabelId);
  });

  if (segmentBundle.missedTurnDebugPoint) {
    const turnDebugId = `${baseId}-turning-missed-anchor`;
    const debugAnnotation = annotationBase({
      entityId: turnDebugId,
      label: "Turning missed debug",
      title: `${segmentName} turning missed debug anchor`,
      kind: "TURNING_MISSED_DEBUG",
      status: "DEBUG_ESTIMATE",
      bundle,
      branchBundle,
      segment: segmentBundle.segment,
      legs: segmentBundle.legs,
      parameters: [
        param("Anchor", segmentBundle.missedTurnDebugPoint.anchorFixId),
        param("Triggers", segmentBundle.missedTurnDebugPoint.triggerLegTypes.join(", ")),
      ],
      diagnostics: segmentDiagnostics,
    });
    addPoint(
      viewer,
      turnDebugId,
      `${segmentName} turning missed debug anchor`,
      segmentBundle.missedTurnDebugPoint.geoPosition,
      procedureEntityShow(visible, debugAnnotation, displayLevel),
      12,
      TURNING_MISSED_DEBUG_COLOR,
      TURNING_MISSED_DEBUG_HEIGHT_OFFSET_M,
      debugAnnotation,
    );
    ids.push(turnDebugId);
    const debugLabelId = addAnnotationLabel(
      viewer,
      debugAnnotation,
      elevatedPoint(segmentBundle.missedTurnDebugPoint.geoPosition, TURNING_MISSED_DEBUG_HEIGHT_OFFSET_M),
      procedureEntityShow(visible, debugAnnotation, displayLevel, true, annotationVisible),
    );
    if (debugLabelId) ids.push(debugLabelId);
  }

  return ids;
}
