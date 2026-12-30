/**
 * procedureSceneEntityRenderer.ts
 * -------------------------------
 * A procedure branch in 3D: `renderProcedureBranchEntities` adds every entity of one branch (its segments, turn junctions,
 * protection surfaces, vertical profile and the missed approach's CA→MAHF connector) and returns their ids. The pieces
 * live in `procedureEntities/`; this file keeps the branch's order, its visibility and the entity id tests.
 */

import * as Cesium from "cesium";
import type { ProcedureDisplayLevel } from "../data/procedureAnnotations";
import type { ProcedurePackage } from "../data/procedurePackage";
import type { BranchGeometryBundle, ProcedureRenderBundle } from "../data/procedureRenderBundle";
import { branchVerticalProfileSections, buildVerticalProfileRibbon } from "../data/procedureVerticalGuidance";
import type { ProcedureBranchRenderArgs } from "./procedureSceneRenderer";
import {
  annotationBase,
  compactSegmentType,
  param,
  sourceRefsFromLegs,
} from "./procedureEntities/annotationText";
import {
  addAnnotationLabel,
  addPolyline,
  addRibbonPolygon,
  elevatedPoint,
  procedureEntityShow,
  representativePoint,
} from "./procedureEntities/entityKit";
import { addBranchProtectionSurfaceEntities } from "./procedureEntities/protectionSurfaceEntities";
import { addFixLabelEntities, addSegmentEntities } from "./procedureEntities/segmentEntities";
import {
  CA_MAHF_CONNECTOR_COLOR,
  CA_MAHF_CONNECTOR_HEIGHT_OFFSET_M,
  CONNECTOR_HEIGHT_OFFSET_M,
  PROCEDURE_ANNOTATION_LABEL_PREFIX,
  PROCEDURE_MEASUREMENT_LABEL_PREFIX,
  PROCEDURE_SEGMENT_ENTITY_PREFIX,
  SEGMENT_VERTICAL_PROFILE_AID_COLOR,
  SEGMENT_VERTICAL_PROFILE_HEIGHT_OFFSET_M,
  TURN_FILL_COLOR,
} from "./procedureEntities/style";

export function isProcedureAnnotationLabelId(entityId: string): boolean {
  return entityId.startsWith(PROCEDURE_ANNOTATION_LABEL_PREFIX);
}

export function isProcedureMeasurementEntityId(entityId: string): boolean {
  return (
    entityId.startsWith(PROCEDURE_MEASUREMENT_LABEL_PREFIX) ||
    entityId.includes("-oea-station-") ||
    entityId.includes("-envelope-width-")
  );
}

function addBranchTurnJunctionEntities(
  viewer: Cesium.Viewer,
  bundle: ProcedureRenderBundle,
  branchBundle: BranchGeometryBundle,
  visible: boolean,
  annotationVisible: boolean,
  displayLevel: ProcedureDisplayLevel,
): string[] {
  const ids: string[] = [];

  branchBundle.turnJunctions.forEach((junction) => {
    const baseId = `${PROCEDURE_SEGMENT_ENTITY_PREFIX}${bundle.packageId}-${junction.geometryId}`;
    const junctionName = `${bundle.procedureName} visual inter-segment turn fill`;

    const primaryId = `${baseId}-primary`;
    const primaryAnnotation = annotationBase({
      entityId: primaryId,
      label: "Inter-segment turn fill",
      title: `${junctionName} primary`,
      kind: "TURN_FILL",
      status: "VISUAL_FILL_ONLY",
      bundle,
      branchBundle,
      parameters: [
        param("From", junction.fromSegmentId),
        param("To", junction.toSegmentId),
        param("Turn", `${Math.round(junction.turnAngleDeg)} deg ${junction.turnDirection}`),
      ],
    });
    addRibbonPolygon(
      viewer,
      primaryId,
      `${junctionName} primary`,
      junction.primaryPatch.ribbon,
      procedureEntityShow(visible, primaryAnnotation, displayLevel),
      TURN_FILL_COLOR,
      CONNECTOR_HEIGHT_OFFSET_M,
      primaryAnnotation,
    );
    ids.push(primaryId);
    const labelId = addAnnotationLabel(
      viewer,
      primaryAnnotation,
      representativePoint(junction.primaryPatch.ribbon.leftGeoBoundary),
      procedureEntityShow(visible, primaryAnnotation, displayLevel, true, annotationVisible),
    );
    if (labelId) ids.push(labelId);

    if (junction.secondaryPatch) {
      const secondaryId = `${baseId}-secondary`;
      const secondaryAnnotation = {
        ...primaryAnnotation,
        entityId: secondaryId,
        title: `${junctionName} secondary`,
      };
      addRibbonPolygon(
        viewer,
        secondaryId,
        `${junctionName} secondary`,
        junction.secondaryPatch.ribbon,
        procedureEntityShow(visible, secondaryAnnotation, displayLevel),
        TURN_FILL_COLOR,
        CONNECTOR_HEIGHT_OFFSET_M,
        secondaryAnnotation,
      );
      ids.push(secondaryId);
    }
  });

  return ids;
}

function addBranchVerticalProfileEntity(
  viewer: Cesium.Viewer,
  bundle: ProcedureRenderBundle,
  branchBundle: BranchGeometryBundle,
  pkg: ProcedurePackage | null,
  visible: boolean,
  annotationVisible: boolean,
  displayLevel: ProcedureDisplayLevel,
): string[] {
  const verticalProfileSections = branchVerticalProfileSections(branchBundle, pkg);
  if (verticalProfileSections.length === 0) return [];

  const ids: string[] = [];
  const baseEntityId =
    `${PROCEDURE_SEGMENT_ENTITY_PREFIX}${bundle.packageId}-${branchBundle.branchId}` +
    "-vertical-profile";
  const hasMultipleSections = verticalProfileSections.length > 1;

  verticalProfileSections.forEach((section, index) => {
    const verticalProfileRibbon = buildVerticalProfileRibbon(
      `${branchBundle.branchId}:vertical-profile:${section.sectionId}`,
      section.points,
    );
    if (!verticalProfileRibbon) return;

    const entityId = hasMultipleSections ? `${baseEntityId}-${index + 1}` : baseEntityId;
    const sectionSegmentIdSet = new Set(section.segmentIds);
    const sectionSegmentBundles = branchBundle.segmentBundles.filter((segmentBundle) =>
      sectionSegmentIdSet.has(segmentBundle.segment.segmentId),
    );
    const sectionLegs = sectionSegmentBundles.flatMap((segmentBundle) => segmentBundle.legs);
    const diagnostics = sectionSegmentBundles.flatMap((segmentBundle) =>
      segmentBundle.diagnostics.map((diagnostic) => diagnostic.message),
    );
    const profileTitle = `${bundle.procedureName} ${branchBundle.branchName} fix vertical profile aid`;
    const annotation = annotationBase({
      entityId,
      label: "Profile aid",
      title: hasMultipleSections ? `${profileTitle} ${index + 1}` : profileTitle,
      kind: "SEGMENT_VERTICAL_PROFILE",
      status: "PROFILE_AID",
      bundle,
      branchBundle,
      legs: sectionLegs,
      parameters: [
        param("Fixes", section.points.map((point) => point.fixIdent).join(" -> ")),
        param("Segments", section.segmentTypes.map(compactSegmentType).join(" -> ")),
        param("Aid type", "Fix altitude profile"),
        param("Width basis", "Primary footprint width for readability"),
        param("Protection meaning", "Display aid only; not OEA, OCS, TERPS, or a protected surface"),
      ],
      diagnostics,
      sourceRefs: sourceRefsFromLegs(sectionLegs),
    });

    addRibbonPolygon(
      viewer,
      entityId,
      annotation.title,
      verticalProfileRibbon,
      procedureEntityShow(visible, annotation, displayLevel),
      SEGMENT_VERTICAL_PROFILE_AID_COLOR,
      SEGMENT_VERTICAL_PROFILE_HEIGHT_OFFSET_M,
      annotation,
    );
    ids.push(entityId);

    const labelId = addAnnotationLabel(
      viewer,
      annotation,
      representativePoint(section.points),
      procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
    );
    if (labelId) ids.push(labelId);
  });

  return ids;
}

function addBranchMissedCaMahfConnectorEntities(
  viewer: Cesium.Viewer,
  bundle: ProcedureRenderBundle,
  branchBundle: BranchGeometryBundle,
  visible: boolean,
  annotationVisible: boolean,
  displayLevel: ProcedureDisplayLevel,
): string[] {
  const ids: string[] = [];
  (branchBundle.missedCaMahfConnectors ?? []).forEach((connector, index) => {
    const connectorId =
      `${PROCEDURE_SEGMENT_ENTITY_PREFIX}${bundle.packageId}-${branchBundle.branchId}` +
      `-ca-mahf-connector-${index}`;
    const annotation = annotationBase({
      entityId: connectorId,
      label: `CA to ${connector.targetFixIdent}`,
      title: `${bundle.procedureName} estimated CA to MAHF connector`,
      kind: "CA_MAHF_CONNECTOR",
      status: "ESTIMATED",
      bundle,
      branchBundle,
      parameters: [
        param("Source CA leg", connector.sourceLegId),
        param("Endpoint status", connector.sourceEndpointStatus),
        param("Target fix", `${connector.targetFixIdent} ${connector.targetFixRole}`),
        param("Distance", `${connector.geodesicLengthNm.toFixed(2)} NM`),
        param("Geometry meaning", "Estimated continuity connector; not source-coded leg geometry"),
      ],
      diagnostics: connector.notes,
    });
    addPolyline(
      viewer,
      connectorId,
      `${bundle.procedureName} estimated CA to ${connector.targetFixIdent} connector`,
      connector.geoPositions.map((point) =>
        elevatedPoint(point, CA_MAHF_CONNECTOR_HEIGHT_OFFSET_M),
      ),
      procedureEntityShow(visible, annotation, displayLevel),
      4,
      CA_MAHF_CONNECTOR_COLOR,
      annotation,
    );
    ids.push(connectorId);
    const labelId = addAnnotationLabel(
      viewer,
      annotation,
      representativePoint(
        connector.geoPositions.map((point) =>
          elevatedPoint(point, CA_MAHF_CONNECTOR_HEIGHT_OFFSET_M),
        ),
      ),
      procedureEntityShow(visible, annotation, displayLevel, true, annotationVisible),
    );
    if (labelId) ids.push(labelId);
  });
  return ids;
}

function packageBranchDefaultVisible(
  pkg: ProcedurePackage | null,
  branchId: string,
): boolean {
  return pkg?.branches.find((branch) => branch.branchId === branchId)?.legacy.defaultVisible ?? true;
}

export function procedureBranchVisible(
  pkg: ProcedurePackage | null,
  branchId: string,
  procedureVisibility: Record<string, boolean>,
): boolean {
  return procedureVisibility[branchId] ?? packageBranchDefaultVisible(pkg, branchId);
}

function addProcedureBranchEntities(
  viewer: Cesium.Viewer,
  bundle: ProcedureRenderBundle,
  branchBundle: BranchGeometryBundle,
  branchIndex: number,
  pkg: ProcedurePackage | null,
  visible: boolean,
  annotationVisible: boolean,
  widthMeasurementVisible: boolean,
  displayLevel: ProcedureDisplayLevel,
): string[] {
  const ids: string[] = [];
  if (pkg && branchIndex === 0) {
    ids.push(
      ...addFixLabelEntities(
        viewer,
        bundle,
        branchBundle,
        pkg,
        visible,
        annotationVisible,
        displayLevel,
      ),
    );
  }
  branchBundle.segmentBundles.forEach((segmentBundle) => {
    ids.push(
      ...addSegmentEntities(
        viewer,
        bundle,
        branchBundle,
        segmentBundle,
        pkg,
        visible,
        annotationVisible,
        widthMeasurementVisible,
        displayLevel,
      ),
    );
  });
  ids.push(
    ...addBranchVerticalProfileEntity(
      viewer,
      bundle,
      branchBundle,
      pkg,
      visible,
      annotationVisible,
      displayLevel,
    ),
    ...addBranchTurnJunctionEntities(
      viewer,
      bundle,
      branchBundle,
      visible,
      annotationVisible,
      displayLevel,
    ),
    // All OEA/OCS/missed/turning protection surfaces now cross the unified
    // ProcedureProtectionSurface seam. Segment bundles still carry legacy
    // geometry for builders and diagnostics, but rendering does not read those
    // fields directly.
    ...addBranchProtectionSurfaceEntities(
      viewer,
      bundle,
      branchBundle,
      visible,
      annotationVisible,
      widthMeasurementVisible,
      displayLevel,
    ),
    ...addBranchMissedCaMahfConnectorEntities(
      viewer,
      bundle,
      branchBundle,
      visible,
      annotationVisible,
      displayLevel,
    ),
  );
  return ids;
}

export function renderProcedureBranchEntities(args: ProcedureBranchRenderArgs): string[] {
  return addProcedureBranchEntities(
    args.viewer,
    args.bundle,
    args.branchBundle,
    args.branchIndex,
    args.pkg,
    args.visible,
    args.annotationVisible,
    args.widthMeasurementVisible,
    args.displayLevel,
  );
}
