/**
 * procedureEntities/annotationText.ts
 * -----------------------------------
 * What a procedure entity's annotation says: its source records, its parameters (a segment's, a protection surface's),
 * its status, and the bundle, surface and diagnostics a segment's entities belong to.
 */

import {
  procedureAnnotationMeaning,
  type ProcedureAnnotationKind,
  type ProcedureAnnotationStatus,
  type ProcedureEntityAnnotation,
} from "../../data/procedureAnnotations";
import type { ProcedurePackageLeg, ProcedureSegment, SourceRef } from "../../data/procedurePackage";
import type { ProcedureProtectionSurface } from "../../data/procedureProtectionSurfaces";
import type { BranchGeometryBundle, ProcedureRenderBundle, ProcedureSegmentRenderBundle } from "../../data/procedureRenderBundle";
import { PROCEDURE_SEGMENT_ENTITY_PREFIX } from "./style";

export function sourceRefsFromSegment(segment: ProcedureSegment): string[] {
  return (segment.sourceRefs ?? []).map(formatSourceRef);
}

export function sourceRefsFromLegs(legs: ProcedurePackageLeg[]): string[] {
  return [...new Set(legs.flatMap((leg) => (leg.sourceRefs ?? []).map(formatSourceRef)))];
}

export function formatSourceRef(ref: SourceRef): string {
  return ref.rawRef ?? [ref.docId, ref.chapter, ref.section, ref.paragraph, ref.figure, ref.formula]
    .filter(Boolean)
    .join(" ");
}

export function param(label: string, value: unknown): { label: string; value: string } | null {
  if (value === null || value === undefined || value === "") return null;
  if (typeof value === "number") return { label, value: Number.isInteger(value) ? String(value) : value.toFixed(2) };
  return { label, value: String(value) };
}

export function isFinalSegment(segment: ProcedureSegment): boolean {
  return segment.segmentType.startsWith("FINAL");
}

export function compactSegmentType(segmentType: string | undefined): string {
  if (segmentType === "FINAL_RNAV_GPS") return "FINAL RNAV(GPS)";
  return (segmentType ?? "UNKNOWN").replace(/_/g, " ");
}

export function annotationBase(args: {
  entityId: string;
  label: string;
  title: string;
  kind: ProcedureAnnotationKind;
  status: ProcedureAnnotationStatus;
  bundle: ProcedureRenderBundle;
  branchBundle: BranchGeometryBundle;
  segment?: ProcedureSegment;
  legs?: ProcedurePackageLeg[];
  leg?: ProcedurePackageLeg;
  parameters?: Array<{ label: string; value: string } | null>;
  diagnostics?: string[];
  sourceRefs?: string[];
}): ProcedureEntityAnnotation {
  return {
    entityId: args.entityId,
    label: args.label,
    title: args.title,
    kind: args.kind,
    status: args.status,
    airportId: args.bundle.airportId,
    runwayId: args.branchBundle.runwayId,
    procedureUid: args.bundle.packageId,
    procedureId: args.bundle.procedureId,
    procedureName: args.bundle.procedureName,
    branchId: args.branchBundle.branchId,
    branchName: args.branchBundle.branchName,
    branchRole: args.branchBundle.branchRole,
    segmentId: args.segment?.segmentId,
    segmentType: args.segment?.segmentType,
    legId: args.leg?.legId,
    legType: args.leg?.legType,
    meaning: procedureAnnotationMeaning(args.kind, args.status),
    parameters: (args.parameters ?? []).filter(
      (item): item is { label: string; value: string } => item !== null,
    ),
    diagnostics: args.diagnostics ?? [],
    sourceRefs:
      args.sourceRefs ??
      (args.leg
        ? (args.leg.sourceRefs ?? []).map(formatSourceRef)
        : args.segment
          ? sourceRefsFromSegment(args.segment)
          : []),
  };
}

export function segmentParams(
  segment: ProcedureSegment,
  legs: ProcedurePackageLeg[],
): Array<{ label: string; value: string } | null> {
  return [
    param("Segment", compactSegmentType(segment.segmentType)),
    param("Nav spec", segment.navSpec),
    param("XTT", `${segment.xttNm} NM`),
    param("ATT", `${segment.attNm} NM`),
    param("Width", segment.widthChangeMode),
    param("Legs", legs.map((leg) => leg.legType).join(", ")),
  ];
}

function formatEnumLabel(value: string): string {
  return value.replace(/_/g, " ");
}

function formatNmRange(values: number[]): string | null {
  if (values.length === 0) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (Math.abs(max - min) < 1e-6) return `${min.toFixed(2)} NM`;
  return `${min.toFixed(2)}-${max.toFixed(2)} NM`;
}

export function protectionSurfaceParams(
  surface: ProcedureProtectionSurface | null,
): Array<{ label: string; value: string } | null> {
  if (!surface) return [];
  return [
    param("Surface kind", formatEnumLabel(surface.kind)),
    param("Surface status", formatEnumLabel(surface.status)),
    param("Lateral rule", surface.lateral.rule),
    param(
      "Primary half-width",
      formatNmRange(surface.lateral.widthSamples.map((sample) => sample.primaryHalfWidthNm)),
    ),
    param(
      "Secondary outer half-width",
      formatNmRange(
        surface.lateral.widthSamples
          .map((sample) => sample.secondaryOuterHalfWidthNm)
          .filter((value): value is number => typeof value === "number" && Number.isFinite(value)),
      ),
    ),
    param("Vertical kind", formatEnumLabel(surface.vertical.kind)),
    param("Vertical origin", formatEnumLabel(surface.vertical.origin)),
    param("Climb gradient", surface.vertical.slopeFtPerNm === undefined
      ? null
      : `${surface.vertical.slopeFtPerNm} ft/NM`),
  ];
}

export function protectionSurfaceAnnotationStatus(
  surface: ProcedureProtectionSurface,
): ProcedureAnnotationStatus {
  if (surface.status === "SOURCE_BACKED") return "SOURCE_BACKED";
  if (surface.status === "DEBUG_ESTIMATE") return "DEBUG_ESTIMATE";
  if (surface.status === "MISSING_SOURCE") return "MISSING_SOURCE";
  return "ESTIMATED";
}

export function segmentBundleForSurface(
  branchBundle: BranchGeometryBundle,
  surface: ProcedureProtectionSurface,
): ProcedureSegmentRenderBundle | null {
  return branchBundle.segmentBundles.find(
    (segmentBundle) => segmentBundle.segment.segmentId === surface.segmentId,
  ) ?? null;
}

export function protectionSurfaceForSegment(
  branchBundle: BranchGeometryBundle,
  segmentId: string,
  kind: ProcedureProtectionSurface["kind"],
): ProcedureProtectionSurface | null {
  return branchBundle.protectionSurfaces.find(
    (surface) => surface.segmentId === segmentId && surface.kind === kind,
  ) ?? null;
}

export function segmentBaseEntityId(
  bundle: ProcedureRenderBundle,
  segmentId: string,
): string {
  return `${PROCEDURE_SEGMENT_ENTITY_PREFIX}${bundle.packageId}-${segmentId}`;
}

export function diagnosticsForProtectionSurface(
  surface: ProcedureProtectionSurface,
  segmentBundle: ProcedureSegmentRenderBundle | null,
): string[] {
  const surfaceDiagnostics = (surface.diagnostics ?? []).map((diagnostic) => diagnostic.message);
  if (surfaceDiagnostics.length > 0) return surfaceDiagnostics;
  return segmentBundle?.diagnostics.map((diagnostic) => diagnostic.message) ?? [];
}

export function surfaceSegmentParams(
  segmentBundle: ProcedureSegmentRenderBundle | null,
): Array<{ label: string; value: string } | null> {
  return segmentBundle
    ? segmentParams(segmentBundle.segment, segmentBundle.legs)
    : [];
}

export function precisionSurfaceLabel(surface: ProcedureProtectionSurface): string {
  const suffix = surface.surfaceId.slice(surface.segmentId.length + 1);
  return suffix.replace(/-/g, " ").toUpperCase();
}
