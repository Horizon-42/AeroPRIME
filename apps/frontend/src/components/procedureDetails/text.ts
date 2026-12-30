/**
 * procedureDetails/text.ts
 * ------------------------
 * The Procedures page's wording: numbers in their units, a fix reference without its prefix, what a leg does, the name of
 * a branch, a role or path terminator's meaning from the glossary.
 */

import type { ProcedureDetailBranch, ProcedureDetailFix, ProcedureDetailLeg } from "../../data/procedureDetails";
import { formatTermBrief, isSpecificFixRole, termDetails } from "../../data/procedureTerms";
import type { FinalApproachSurfaceType } from "../../utils/procedureSurfaceGeometry";

export function buildFaaChartUrl(faaCode: string): string {
  return `https://www.faa.gov/air_traffic/flight_info/aeronav/procedures/application/?event=procedure.results&nasrId=${encodeURIComponent(
    faaCode,
  )}#searchResultsTop`;
}

export function formatRunway(runwayIdent: string | null | undefined): string {
  if (!runwayIdent) return "Unknown runway";
  return runwayIdent.startsWith("RW") ? `RWY ${runwayIdent.slice(2)}` : runwayIdent;
}

export function formatAltitudeFt(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Not available";
  return `${Math.round(value).toLocaleString()} ft`;
}

export function formatHeightFt(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Not available";
  return `${value.toFixed(1)} ft`;
}

export function formatAngleDeg(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Not available";
  return `${value.toFixed(2)} deg`;
}

/** Each final-approach surface by its name in the criteria (FAA Order 8260.58): an LNAV OEA, the LNAV/VNAV OCS, the
 *  W, X and Y surfaces of an LPV or GLS final, the RNP AR template. */
const FINAL_SURFACE_NAME: Record<FinalApproachSurfaceType, string> = {
  LNAV_FINAL_OEA: "LNAV OEA",
  LNAV_VNAV_OCS: "LNAV/VNAV OCS",
  LPV_W: "LPV W",
  LPV_X: "LPV X",
  LPV_Y: "LPV Y",
  GLS_W: "GLS W",
  GLS_X: "GLS X",
  GLS_Y: "GLS Y",
  RNP_AR_FINAL_TEMPLATE: "RNP AR final template",
};

/** Final-approach surfaces by name, "none" for none. */
export function formatSurfaceTypes(types: FinalApproachSurfaceType[]): string {
  return types.length > 0 ? types.map((type) => FINAL_SURFACE_NAME[type]).join(", ") : "none";
}

/** A fix's kind as the procedure details write it (`kind`), in words; a kind without a name is refused by name. */
const FIX_KIND_NAME: Record<string, string> = {
  named_fix: "Named fix",
  final_approach_fix: "Final approach fix",
  missed_hold_fix: "Missed-approach holding fix",
  runway_threshold: "Runway threshold",
};

export function formatFixKind(kind: string): string {
  const name = FIX_KIND_NAME[kind];
  if (name === undefined) throw new Error(`fix kind ${JSON.stringify(kind)} has no display name`);
  return name;
}

/** Where a final's vertical profile comes from (`basis`), in words; a basis without a name is refused by name. */
const VERTICAL_BASIS_NAME: Record<string, string> = {
  cifp_leg_constraints: "CIFP leg altitude constraints",
};

export function formatVerticalBasis(basis: string): string {
  const name = VERTICAL_BASIS_NAME[basis];
  if (name === undefined) throw new Error(`vertical profile basis ${JSON.stringify(basis)} has no display name`);
  return name;
}

export function formatCoordinate(value: number | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Not available";
  return value.toFixed(6);
}

export function formatFixRef(fixRef: string | null | undefined): string {
  if (!fixRef) return "Unknown fix";
  return fixRef.replace(/^fix:/, "");
}

export function roleMeaning(role: string): string {
  return termDetails(role.toUpperCase()).definition;
}

function terminatorMeaning(pathTerminator: string): string {
  return termDetails(`${pathTerminator.toUpperCase()}_TERMINATOR`).definition;
}

function hasNamedLegEndpoint(leg: ProcedureDetailLeg): boolean {
  const endFix = leg.path.endFixRef;
  return Boolean(endFix && formatFixRef(endFix).trim());
}

function legActionLabel(leg: ProcedureDetailLeg): string {
  const pathTerminator = leg.path.pathTerminator.toUpperCase();
  const altitudeText = formatAltitudeFt(
    leg.constraints.geometryAltitudeFt ?? leg.constraints.altitude?.valueFt,
  );

  if (pathTerminator === "CA") return `Course to ${altitudeText}`;
  if (pathTerminator === "VA") return `Heading to ${altitudeText}`;
  if (pathTerminator === "FA") return `Fix to ${altitudeText}`;
  if (pathTerminator === "DF") return "Direct to fix";
  if (pathTerminator === "CF") return "Course to fix";
  if (pathTerminator === "TF") return "Track to fix";
  if (pathTerminator === "IF") return "Initial fix";
  if (pathTerminator === "HM") return "Hold to manual termination";
  if (pathTerminator === "HF") return "Hold to fix";
  if (pathTerminator === "HA") return "Hold to altitude";
  return `${pathTerminator} leg`;
}

export function legEndpointLabel(leg: ProcedureDetailLeg, endFix: ProcedureDetailFix | null): string {
  if (endFix) return endFix.ident;
  if (hasNamedLegEndpoint(leg)) {
    return formatFixRef(leg.path.endFixRef);
  }
  return legActionLabel(leg);
}

export function legRoleLabel(leg: ProcedureDetailLeg): string {
  if (isSpecificFixRole(leg.roleAtEnd)) return formatTermBrief(leg.roleAtEnd);
  return legActionLabel(leg);
}

function branchRoleLabel(branchRole: string): string {
  return branchRole === "final" ? "Final segment" : "Transition segment";
}

export function branchDisplayLabel(branch: ProcedureDetailBranch): string {
  if (branch.transitionIdent) return branch.transitionIdent;
  return branch.branchIdent;
}

export function branchTypeDisplayLabel(branch: ProcedureDetailBranch): string {
  const typePrefix = branch.procedureType
    ? `Approach route type ${branch.procedureType}`
    : "Approach route type";
  return `${typePrefix} · ${branchRoleLabel(branch.branchRole)}`;
}

export function focusedLegDescription(leg: ProcedureDetailLeg): string {
  const pathTermMeaning = terminatorMeaning(leg.path.pathTerminator);
  if (isSpecificFixRole(leg.roleAtEnd)) {
    return `${pathTermMeaning} This leg ends at the ${leg.roleAtEnd} point.`;
  }
  if (!hasNamedLegEndpoint(leg)) {
    return `${pathTermMeaning} This leg does not terminate at a named fix.`;
  }
  return pathTermMeaning;
}

export function legRfMetadataLabels(leg: ProcedureDetailLeg): string[] {
  if (leg.path.pathTerminator.toUpperCase() !== "RF") return [];

  const labels: string[] = [];
  if (leg.path.turnDirection) labels.push(`Turn ${leg.path.turnDirection}`);
  if (typeof leg.path.arcRadiusNm === "number" && Number.isFinite(leg.path.arcRadiusNm)) {
    labels.push(`Radius ${leg.path.arcRadiusNm.toFixed(2)} NM`);
  }
  if (leg.path.centerFixRef) {
    labels.push(`Center ${formatFixRef(leg.path.centerFixRef)}`);
  } else if (
    typeof leg.path.centerLatDeg === "number" &&
    Number.isFinite(leg.path.centerLatDeg) &&
    typeof leg.path.centerLonDeg === "number" &&
    Number.isFinite(leg.path.centerLonDeg)
  ) {
    labels.push(
      `Center ${formatCoordinate(leg.path.centerLatDeg)}, ${formatCoordinate(leg.path.centerLonDeg)}`,
    );
  }
  return labels;
}
