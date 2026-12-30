/**
 * ProcedureDetailsPage.tsx
 * ------------------------
 * The Procedures page (`/procedure-details?airport=…&runway=…&procedureUid=…`): pick an airport, runway and procedure;
 * read its plan view, vertical profile, leg sequence, fixes and terms. The page loads the index, the chart manifest and
 * the procedure document, keeps the selection (selected and previewed fix and branch) in the URL and its state, and
 * derives what the focused branch and fix show; the charts and cards are in `procedureDetails/`.
 */

import { useEffect, useMemo, useRef, useState } from "react";

import { useApp } from "../context/AppContext";
import {
  procedureChartsIndexUrl,
  procedureDetailsDocumentUrl,
  procedureDetailsIndexUrl,
  type ProcedureChartManifestEntry,
  type ProcedureChartsManifest,
  type ProcedureDetailDocument,
  type ProcedureDetailsIndexManifest,
  type ProcedureDetailsIndexRunwaySummary,
} from "../data/procedureDetails";
import { normalizeProcedurePackage } from "../data/procedurePackageAdapter";
import { buildProcedureRenderBundle, loadAirportWOcs } from "../data/procedureRenderBundle";
import type { AirportWOcs } from "../data/trainingProcedure";
import { contextualTerms, groupedTerms, procedureFamilyName } from "../data/procedureTerms";
import { fetchJson, isMissingJsonAsset } from "../utils/fetchJson";
import { navigateWithinApp } from "../utils/navigation";
import { procedureDisplayLevelOptions, type ProcedureDisplayLevel } from "../data/procedureAnnotations";
import { appSearchParams, isDeveloperView, keepDeveloperView } from "../utils/appUrl";
import {
  buildProcedureBranchPolylines,
  buildRunwayMarker,
  findFix,
  procedureBranchForFix,
} from "../utils/procedureDetailsGeometry";
import { buildFinalVerticalProfileOverlays } from "../utils/procedureVerticalProfileOverlay";
import {
  DataNotesCard,
  FinalVerticalDataCard,
  FocusedFixCard,
  FocusedSequenceCard,
  KeyTermsCard,
  ReferenceLinksCard,
} from "./procedureDetails/ProcedureDetailsCards";
import { ProcedurePlanView } from "./procedureDetails/ProcedurePlanView";
import { ProcedureVerticalProfile } from "./procedureDetails/ProcedureVerticalProfile";
import type { DistanceUnit } from "../utils/chartDistance";
import {
  buildMissedCaEndpointMarkers,
  buildMissedLegMarkers,
  buildMissedSectionMarkers,
  buildMissedTurnDebugMarkers,
  buildMissedTurnDebugPrimitiveMarkers,
  buildRfPlanMarkers,
  scopedBranchIdForKey,
  selectedBranchDefaultId,
} from "./procedureDetails/markers";
import { formatAltitudeFt, formatRunway } from "./procedureDetails/text";

function readRouteParams(): {
  airport: string | null;
  runway: string | null;
  procedureUid: string | null;
} {
  const search = appSearchParams();
  return {
    airport: search.get("airport"),
    runway: search.get("runway"),
    procedureUid: search.get("procedureUid"),
  };
}

function localChartForProcedure(
  charts: ProcedureChartManifestEntry[],
  procedureUid: string | null,
  runwayIdent: string | null,
): ProcedureChartManifestEntry | null {
  if (procedureUid) {
    const exact = charts.find((chart) => chart.procedureUid === procedureUid);
    if (exact) return exact;
  }
  if (runwayIdent) {
    return charts.find((chart) => chart.runwayIdent === runwayIdent) ?? null;
  }
  return null;
}

export default function ProcedureDetailsPage() {
  const initialParams = useRef(readRouteParams()).current;
  const {
    airports,
    activeAirportCode,
    setActiveAirportCode,
  } = useApp();
  const [selectedAirportCode, setSelectedAirportCode] = useState(
    initialParams.airport ?? activeAirportCode,
  );
  const [selectedRunwayIdent, setSelectedRunwayIdent] = useState<string | null>(
    initialParams.runway,
  );
  const [selectedProcedureUid, setSelectedProcedureUid] = useState<string | null>(
    initialParams.procedureUid,
  );
  const [selectedFixId, setSelectedFixId] = useState<string | null>(null);
  const [selectedBranchId, setSelectedBranchId] = useState<string | null>(null);
  const [previewFixId, setPreviewFixId] = useState<string | null>(null);
  const [previewBranchId, setPreviewBranchId] = useState<string | null>(null);
  const [selectedGlossaryTerm, setSelectedGlossaryTerm] = useState<string | null>(null);
  const [distanceUnit, setDistanceUnit] = useState<DistanceUnit>("nm");
  const [detailsDisplayLevel, setDetailsDisplayLevel] =
    useState<ProcedureDisplayLevel>("PROTECTION");
  const [indexManifest, setIndexManifest] = useState<ProcedureDetailsIndexManifest | null>(null);
  const [chartsManifest, setChartsManifest] = useState<ProcedureChartsManifest | null>(null);
  const [procedureDocument, setProcedureDocument] = useState<ProcedureDetailDocument | null>(null);
  // the airport's exported W OCS by runway (the LPV finals' W surface); null until read
  const [airportWOcs, setAirportWOcs] = useState<ReadonlyMap<string, AirportWOcs> | null>(null);
  const [isLoadingIndex, setLoadingIndex] = useState(false);
  const [indexError, setIndexError] = useState<string | null>(null);
  const [isMissingIndex, setMissingIndex] = useState(false);
  const [procedureError, setProcedureError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedAirportCode && activeAirportCode) {
      setSelectedAirportCode(activeAirportCode);
    }
  }, [activeAirportCode, selectedAirportCode]);

  useEffect(() => {
    if (!selectedAirportCode || selectedAirportCode === activeAirportCode) return;
    setActiveAirportCode(selectedAirportCode);
  }, [activeAirportCode, selectedAirportCode, setActiveAirportCode]);

  useEffect(() => {
    if (!selectedAirportCode) return;
    setLoadingIndex(true);
    setIndexError(null);
    setMissingIndex(false);
    setIndexManifest(null);
    setChartsManifest({ airport: selectedAirportCode, researchUseOnly: true, charts: [] });
    setProcedureDocument(null);
    setSelectedBranchId(null);
    setSelectedFixId(null);
    setPreviewFixId(null);
    setPreviewBranchId(null);
    setSelectedGlossaryTerm(null);

    fetchJson<ProcedureDetailsIndexManifest>(procedureDetailsIndexUrl(selectedAirportCode))
      .then((manifest) => {
        setIndexManifest(manifest);
      })
      .catch((error) => {
        if (isMissingJsonAsset(error)) {
          setMissingIndex(true);
          return;
        }
        setIndexError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => setLoadingIndex(false));

    setAirportWOcs(null);
    loadAirportWOcs(selectedAirportCode)
      .then((wOcs) => setAirportWOcs(wOcs))
      .catch((error) => console.error("[ProcedureDetailsPage] Failed to load the procedure file:", error));

    fetchJson<ProcedureChartsManifest>(procedureChartsIndexUrl(selectedAirportCode))
      .then((manifest) => setChartsManifest(manifest))
      .catch((error) => {
        if (isMissingJsonAsset(error)) {
          setChartsManifest({ airport: selectedAirportCode, researchUseOnly: true, charts: [] });
          return;
        }
        console.error("[ProcedureDetailsPage] Failed to load chart manifest:", error);
      });
  }, [selectedAirportCode]);

  useEffect(() => {
    if (!indexManifest) return;
    const runwayStillExists = indexManifest.runways.some(
      (runway) => runway.runwayIdent === selectedRunwayIdent,
    );
    if (!runwayStillExists) {
      setSelectedRunwayIdent(indexManifest.runways[0]?.runwayIdent ?? null);
    }
  }, [indexManifest, selectedRunwayIdent]);

  const selectedRunway = useMemo<ProcedureDetailsIndexRunwaySummary | null>(() => {
    return (
      indexManifest?.runways.find((runway) => runway.runwayIdent === selectedRunwayIdent) ?? null
    );
  }, [indexManifest, selectedRunwayIdent]);

  useEffect(() => {
    if (!selectedRunway) return;
    const procedureStillExists = selectedRunway.procedures.some(
      (procedure) => procedure.procedureUid === selectedProcedureUid,
    );
    if (!procedureStillExists) {
      setSelectedProcedureUid(selectedRunway.procedures[0]?.procedureUid ?? null);
    }
  }, [selectedProcedureUid, selectedRunway]);

  useEffect(() => {
    if (!selectedAirportCode || !selectedProcedureUid) return;
    setProcedureDocument(null);
    setProcedureError(null);
    setSelectedBranchId(null);
    setSelectedFixId(null);
    setPreviewFixId(null);
    setPreviewBranchId(null);
    fetchJson<ProcedureDetailDocument>(
      procedureDetailsDocumentUrl(selectedAirportCode, selectedProcedureUid),
    )
      .then((document) => setProcedureDocument(document))
      .catch((error) => {
        setProcedureError(error instanceof Error ? error.message : String(error));
      });
  }, [selectedAirportCode, selectedProcedureUid]);

  useEffect(() => {
    if (!procedureDocument) {
      setSelectedFixId(null);
      setSelectedBranchId(null);
      return;
    }
    const defaultFix =
      procedureDocument.runway.landingThresholdFixRef ?? procedureDocument.fixes[0]?.fixId ?? null;
    setSelectedFixId((current) => {
      if (current && procedureDocument.fixes.some((fix) => fix.fixId === current)) return current;
      return defaultFix;
    });
    setSelectedBranchId((current) => {
      if (current && procedureDocument.branches.some((branch) => branch.branchId === current)) {
        return current;
      }
      return selectedBranchDefaultId(procedureDocument);
    });
  }, [procedureDocument]);

  useEffect(() => {
    if (!selectedAirportCode) return;
    const params = new URLSearchParams();
    params.set("airport", selectedAirportCode);
    if (selectedRunwayIdent) params.set("runway", selectedRunwayIdent);
    if (selectedProcedureUid) params.set("procedureUid", selectedProcedureUid);
    window.history.replaceState({}, "", keepDeveloperView(`/procedure-details?${params.toString()}`));
  }, [selectedAirportCode, selectedProcedureUid, selectedRunwayIdent]);

  const polylines = useMemo(
    () => (procedureDocument ? buildProcedureBranchPolylines(procedureDocument) : []),
    [procedureDocument],
  );
  const runwayMarker = useMemo(
    () => (procedureDocument ? buildRunwayMarker(procedureDocument, polylines) : null),
    [procedureDocument, polylines],
  );
  const rfMarkers = useMemo(
    () => buildRfPlanMarkers(procedureDocument, polylines),
    [procedureDocument, polylines],
  );
  const finalVerticalOverlays = useMemo(
    () => (procedureDocument ? buildFinalVerticalProfileOverlays(procedureDocument, polylines) : []),
    [polylines, procedureDocument],
  );
  const procedureRenderBundle = useMemo(
    () =>
      procedureDocument && airportWOcs
        ? buildProcedureRenderBundle(normalizeProcedurePackage(procedureDocument), airportWOcs)
        : null,
    [procedureDocument, airportWOcs],
  );
  const missedSectionMarkers = useMemo(
    () => buildMissedSectionMarkers(procedureDocument, procedureRenderBundle, polylines),
    [polylines, procedureDocument, procedureRenderBundle],
  );
  const missedLegMarkers = useMemo(
    () => buildMissedLegMarkers(procedureDocument, procedureRenderBundle, polylines),
    [polylines, procedureDocument, procedureRenderBundle],
  );
  const missedTurnDebugMarkers = useMemo(
    () => buildMissedTurnDebugMarkers(procedureDocument, procedureRenderBundle, polylines),
    [polylines, procedureDocument, procedureRenderBundle],
  );
  const missedTurnDebugPrimitiveMarkers = useMemo(
    () => buildMissedTurnDebugPrimitiveMarkers(procedureDocument, procedureRenderBundle, polylines),
    [polylines, procedureDocument, procedureRenderBundle],
  );
  const missedCaEndpointMarkers = useMemo(
    () => buildMissedCaEndpointMarkers(procedureDocument, procedureRenderBundle, polylines),
    [polylines, procedureDocument, procedureRenderBundle],
  );
  const selectedFixBranches = useMemo(
    () => procedureBranchForFix(procedureDocument ?? null, selectedFixId),
    [procedureDocument, selectedFixId],
  );
  const localChart = useMemo(
    () =>
      localChartForProcedure(
        chartsManifest?.charts ?? [],
        procedureDocument?.procedureUid ?? selectedProcedureUid,
        procedureDocument?.runway.ident ?? selectedRunwayIdent,
      ),
    [chartsManifest?.charts, procedureDocument, selectedProcedureUid, selectedRunwayIdent],
  );

  const fallbackAirportCode = selectedAirportCode.replace(/^[KCAP]/, "") || selectedAirportCode;
  const researchAirportCode = procedureDocument?.airport.faa ?? fallbackAirportCode;
  const focusedFixId = previewFixId ?? selectedFixId;
  const focusedFix = useMemo(
    () => findFix(procedureDocument ?? null, focusedFixId),
    [procedureDocument, focusedFixId],
  );
  const focusedFixBranches = useMemo(
    () => procedureBranchForFix(procedureDocument ?? null, focusedFixId),
    [procedureDocument, focusedFixId],
  );
  const focusedBranchId =
    previewBranchId ??
    selectedBranchId ??
    focusedFixBranches[0]?.branchId ??
    selectedBranchDefaultId(procedureDocument);
  const focusedBranch = useMemo(
    () =>
      procedureDocument?.branches.find((branch) => branch.branchId === focusedBranchId) ?? null,
    [focusedBranchId, procedureDocument],
  );
  const focusedPolyline = useMemo(
    () => polylines.find((branch) => branch.branchId === focusedBranchId) ?? null,
    [focusedBranchId, polylines],
  );
  const focusedBranchWarnings = useMemo(
    () =>
      Array.from(
        new Set([
          ...(focusedBranch?.warnings ?? []),
          ...(focusedPolyline?.warnings ?? []),
        ]),
      ),
    [focusedBranch?.warnings, focusedPolyline?.warnings],
  );
  const focusedLegs = focusedBranch?.legs ?? [];
  const focusedScopedBranchId =
    procedureDocument && focusedBranch
      ? scopedBranchIdForKey(
          procedureDocument,
          focusedBranch.branchKey ?? focusedBranch.branchIdent,
        )
      : null;
  const focusedRenderDiagnostics = useMemo(() => {
    if (!procedureRenderBundle) return [];
    if (!focusedScopedBranchId) return procedureRenderBundle.diagnostics;
    const focusedLegIds = new Set(focusedLegs.map((leg) => leg.legId));
    return procedureRenderBundle.diagnostics.filter((diagnostic) => {
      if (diagnostic.segmentId?.startsWith(focusedScopedBranchId)) return true;
      if (diagnostic.legId && focusedLegIds.has(diagnostic.legId)) return true;
      return !diagnostic.segmentId && !diagnostic.legId;
    });
  }, [focusedLegs, focusedScopedBranchId, procedureRenderBundle]);
  const focusedFinalSurfaceStatuses = useMemo(() => {
    if (!procedureRenderBundle) return [];
    return procedureRenderBundle.branchBundles
      .filter((branchBundle) =>
        focusedScopedBranchId ? branchBundle.branchId === focusedScopedBranchId : true,
      )
      .flatMap((branchBundle) =>
        branchBundle.segmentBundles
          .map((segmentBundle) => segmentBundle.finalSurfaceStatus)
          .filter((status): status is NonNullable<typeof status> => status !== null),
      );
  }, [focusedScopedBranchId, procedureRenderBundle]);
  const focusedMissingFinalSurfaceStatuses = focusedFinalSurfaceStatuses.filter(
    (status) => status.missingSurfaceTypes.length > 0,
  );
  const focusedMissedSectionSurfaces = useMemo(() => {
    if (!procedureRenderBundle) return [];
    return procedureRenderBundle.branchBundles
      .filter((branchBundle) =>
        focusedScopedBranchId ? branchBundle.branchId === focusedScopedBranchId : true,
      )
      .flatMap((branchBundle) =>
        branchBundle.protectionSurfaces.filter(
          (surface) =>
            surface.kind === "MISSED_SECTION_1" ||
            surface.kind === "MISSED_SECTION_2_STRAIGHT",
        ),
      );
  }, [focusedScopedBranchId, procedureRenderBundle]);
  const focusedFixTerminalLeg = useMemo(
    () =>
      focusedLegs.find(
        (leg) =>
          leg.path.endFixRef === focusedFixId || leg.termination.fixRef === focusedFixId,
      ) ?? null,
    [focusedFixId, focusedLegs],
  );
  const focusedLeg = useMemo(
    () =>
      focusedFixTerminalLeg ??
      focusedLegs.find(
        (leg) =>
          leg.path.endFixRef === focusedFixId ||
          leg.path.startFixRef === focusedFixId ||
          leg.termination.fixRef === focusedFixId,
      ) ?? null,
    [focusedFixId, focusedFixTerminalLeg, focusedLegs],
  );
  const focusedFixProcedureAltitudeFt =
    focusedFixTerminalLeg?.constraints.altitude?.valueFt ?? null;
  const focusedFixProfileAltitudeFt =
    focusedFixTerminalLeg?.constraints.geometryAltitudeFt ?? focusedFixProcedureAltitudeFt;
  const focusedFixHasProfileRepair =
    typeof focusedFixProfileAltitudeFt === "number" &&
    focusedFixProfileAltitudeFt !== focusedFixProcedureAltitudeFt;
  const primaryVerticalProfile = procedureDocument?.verticalProfiles[0] ?? null;
  const glossaryTerms = useMemo(
    () => contextualTerms(procedureDocument, focusedFix, focusedBranch),
    [procedureDocument, focusedFix, focusedBranch],
  );
  const glossaryTermGroups = useMemo(() => groupedTerms(glossaryTerms), [glossaryTerms]);

  useEffect(() => {
    if (glossaryTerms.length === 0) {
      setSelectedGlossaryTerm(null);
      return;
    }
    setSelectedGlossaryTerm((current) => {
      if (current && glossaryTerms.includes(current)) return current;
      return focusedFix?.roleHints[0] ?? glossaryTerms[0];
    });
  }, [focusedFix, glossaryTerms]);

  const activeGlossaryTerm = selectedGlossaryTerm ?? glossaryTerms[0] ?? null;
  const isPreviewMode = previewFixId !== null || previewBranchId !== null;

  function handleSelectFix(fixId: string, branchId: string) {
    setSelectedFixId(fixId);
    setSelectedBranchId(branchId);
    setPreviewFixId(null);
    setPreviewBranchId(null);
  }

  function handlePreviewFix(fixId: string | null, branchId: string | null) {
    setPreviewFixId(fixId);
    setPreviewBranchId(branchId);
  }

  function clearPreview() {
    setPreviewFixId(null);
    setPreviewBranchId(null);
  }

  function handleSelectBranch(branchId: string) {
    setSelectedBranchId(branchId);
    setPreviewBranchId(null);

    const currentFixIsOnBranch = selectedFixBranches.some((branch) => branch.branchId === branchId);
    if (!currentFixIsOnBranch) {
      const firstPoint = polylines.find((branch) => branch.branchId === branchId)?.points[0];
      if (firstPoint) {
        setSelectedFixId(firstPoint.fixId);
      }
    }
  }

  return (
    <div className="procedure-details-page">
      <header className="procedure-details-header">
        <div className="procedure-details-header-title">
          <p className="procedure-details-eyebrow">AeroViz-4D Research Companion</p>
          <h1>Procedure Details</h1>
        </div>

        <label className="procedure-details-airport-select">
          <span>Airport</span>
          <select
            value={selectedAirportCode}
            onChange={(event) => {
              const nextAirport = event.target.value;
              setSelectedAirportCode(nextAirport);
              setSelectedRunwayIdent(null);
              setSelectedProcedureUid(null);
              setSelectedFixId(null);
              setSelectedBranchId(null);
              setSelectedGlossaryTerm(null);
              clearPreview();
            }}
          >
            {airports.map((airport) => (
              <option key={airport.code} value={airport.code}>
                {airport.code} - {airport.name}
              </option>
            ))}
          </select>
        </label>

        <div className="procedure-details-header-actions">
          <button
            type="button"
            className="procedure-details-nav-button"
            onClick={() => navigateWithinApp("/")}
          >
            Back to 3D scene
          </button>
        </div>
      </header>

      {isLoadingIndex ? <div className="procedure-details-loading">Loading procedure details…</div> : null}
      {indexError ? <div className="procedure-details-error">{indexError}</div> : null}
      {isMissingIndex ? (
        <div className="procedure-details-empty-state">
          <h2>No procedure-details dataset yet for {selectedAirportCode}</h2>
          <p>
            This airport already exists in the airport catalog, but the richer per-procedure export has
            not been generated yet. The route, profile, and details views all use this canonical
            data layer so the user experience stays consistent.
          </p>
        </div>
      ) : null}

      {!isLoadingIndex && !isMissingIndex && indexManifest ? (
        <div className="procedure-details-workspace">
          <aside className="procedure-details-sidebar">
            <section className="procedure-details-card procedure-details-selector-card">
              <p className="procedure-details-overview-label">Airport Context</p>
              <h2>{indexManifest.airportName}</h2>
              <p className="procedure-details-sidebar-meta">
                {indexManifest.airport} · cycle {indexManifest.sourceCycle ?? "Unknown"}
              </p>
            </section>

            <section className="procedure-details-card procedure-details-selector-card">
              <div className="procedure-details-card-head">
                <h3>Runways</h3>
                <span className="procedure-details-meta-pill">
                  {indexManifest.runways.length}
                </span>
              </div>
              <div className="procedure-details-runway-list">
                {indexManifest.runways.map((runway) => (
                  <button
                    type="button"
                    key={runway.runwayIdent}
                    className={`procedure-details-runway-button ${
                      runway.runwayIdent === selectedRunwayIdent ? "is-active" : ""
                    }`}
                    onClick={() => {
                      setSelectedRunwayIdent(runway.runwayIdent);
                      setSelectedProcedureUid(runway.procedures[0]?.procedureUid ?? null);
                      setSelectedBranchId(null);
                      setSelectedFixId(null);
                      clearPreview();
                    }}
                  >
                    <span>{formatRunway(runway.runwayIdent)}</span>
                    <small>
                      {runway.procedures.length}{" "}
                      {runway.procedures.length === 1 ? "procedure" : "procedures"}
                    </small>
                  </button>
                ))}
              </div>
            </section>

            <section className="procedure-details-card procedure-details-selector-card">
              <div className="procedure-details-card-head">
                <h3>Procedures</h3>
                {selectedRunway ? (
                  <span className="procedure-details-meta-pill">
                    {formatRunway(selectedRunway.runwayIdent)}
                  </span>
                ) : null}
              </div>
              <div className="procedure-details-procedure-list">
                {selectedRunway?.procedures.map((procedure) => (
                  <button
                    type="button"
                    key={procedure.procedureUid}
                    className={`procedure-details-procedure-button ${
                      procedure.procedureUid === selectedProcedureUid ? "is-active" : ""
                    }`}
                    onClick={() => {
                      setSelectedProcedureUid(procedure.procedureUid);
                      setSelectedBranchId(null);
                      setSelectedFixId(null);
                      clearPreview();
                    }}
                  >
                    <span>{procedure.chartName}</span>
                    <small>
                      {procedure.approachModes.join(" / ") || "Mode data unavailable"}
                    </small>
                  </button>
                )) ?? <p>Select a runway to see its procedures.</p>}
              </div>
            </section>

            {procedureDocument ? (
              <ReferenceLinksCard
                procedureDocument={procedureDocument}
                selectedAirportCode={selectedAirportCode}
                researchAirportCode={researchAirportCode}
                localChart={localChart}
              />
            ) : null}

            {procedureDocument ? (
              <DataNotesCard
                procedureDocument={procedureDocument}
                focusedBranchWarnings={focusedBranchWarnings}
                focusedMissingFinalSurfaceStatuses={focusedMissingFinalSurfaceStatuses}
                focusedMissedSectionSurfaces={focusedMissedSectionSurfaces}
                focusedRenderDiagnostics={focusedRenderDiagnostics}
              />
            ) : null}
          </aside>

          <main className="procedure-details-main">
            {procedureError ? <div className="procedure-details-error">{procedureError}</div> : null}
            {!procedureDocument ? (
              <div className="procedure-details-loading">Loading selected procedure…</div>
            ) : (
              <>
                <section className="procedure-details-procedure-bar">
                  <div className="procedure-details-procedure-bar-title">
                    <p className="procedure-details-overview-label">Selected Procedure</p>
                    <h2>{procedureDocument.procedure.chartName}</h2>
                  </div>
                  <div className="procedure-details-procedure-bar-facts">
                    <span>
                      <em>Runway</em>
                      {formatRunway(procedureDocument.runway.ident)}
                    </span>
                    <span>
                      <em>Modes</em>
                      {procedureDocument.procedure.approachModes.join(" / ") || "Unavailable"}
                    </span>
                    <span>
                      <em>Family</em>
                      {procedureFamilyName(procedureDocument.procedure.procedureFamily)}
                    </span>
                    <span>
                      <em>Threshold</em>
                      {formatAltitudeFt(procedureDocument.runway.threshold?.elevationFt)}
                    </span>
                    <span>
                      <em>Base branch</em>
                      {procedureDocument.procedure.baseBranchIdent}
                    </span>
                    <span>
                      <em>Focus</em>
                      {focusedFix?.ident ?? "—"}
                    </span>
                  </div>
                  <div className="procedure-details-unit-switch" role="group" aria-label="Distance unit">
                    {(["nm", "m"] as const).map((unit) => (
                      <button
                        key={unit}
                        type="button"
                        className={distanceUnit === unit ? "is-active" : ""}
                        onClick={() => setDistanceUnit(unit)}
                      >
                        {unit === "nm" ? "NM" : "m"}
                      </button>
                    ))}
                  </div>
                  <div
                    className="procedure-details-unit-switch"
                    role="group"
                    aria-label="Procedure details display level"
                  >
                    {procedureDisplayLevelOptions(isDeveloperView()).map((option) => (
                      <button
                        key={option.value}
                        type="button"
                        className={detailsDisplayLevel === option.value ? "is-active" : ""}
                        title={option.description}
                        onClick={() => setDetailsDisplayLevel(option.value)}
                      >
                        {option.label}
                      </button>
                    ))}
                  </div>
                </section>

                <section className="procedure-details-chart-stack">
                  <div className="procedure-details-card procedure-details-chart-card">
                    <div className="procedure-details-chart-frame-head">
                      <div>
                        <p className="procedure-details-overview-label">Plan View</p>
                        <h3>Horizontal layout of the published approach</h3>
                        <p className="procedure-details-section-intro">
                          Transition branches stay visible, but the focused branch and fix are
                          emphasized so the geometry is easier to read. Grid labels show
                          east/north offsets in {distanceUnit === "nm" ? "nautical miles" : "meters"} from the local origin.
                        </p>
                      </div>

                      <div className="procedure-details-chart-legend">
                        <span className="procedure-details-legend-item">
                          <i className="is-final" />
                          Final
                        </span>
                        <span className="procedure-details-legend-item">
                          <i className="is-transition" />
                          Transition
                        </span>
                        <span className="procedure-details-legend-item">
                          <i className="is-missed" />
                          Missed
                        </span>
                        <span className="procedure-details-legend-item">
                          <i className="is-runway" />
                          Runway
                        </span>
                      </div>
                    </div>
                    <ProcedurePlanView
                      polylines={polylines}
                      runwayMarker={runwayMarker}
                      rfMarkers={rfMarkers}
                      missedSectionMarkers={missedSectionMarkers}
                      missedLegMarkers={missedLegMarkers}
                      missedTurnDebugMarkers={missedTurnDebugMarkers}
                      missedTurnDebugPrimitiveMarkers={missedTurnDebugPrimitiveMarkers}
                      missedCaEndpointMarkers={missedCaEndpointMarkers}
                      focusedFixId={focusedFixId}
                      focusedBranchId={focusedBranchId}
                      procedureDisplayLevel={detailsDisplayLevel}
                      distanceUnit={distanceUnit}
                      onPreviewFix={handlePreviewFix}
                      onSelectFix={handleSelectFix}
                      onPreviewBranch={setPreviewBranchId}
                      onSelectBranch={handleSelectBranch}
                    />
                  </div>

                  <div className="procedure-details-card procedure-details-chart-card">
                    <div className="procedure-details-chart-frame-head">
                      <div>
                        <p className="procedure-details-overview-label">Vertical Profile</p>
                        <h3>Vertical profile aligned to the runway/MAPt</h3>
                        <p className="procedure-details-section-intro">
                          The horizontal axis is rebased at the runway/MAPt: approach fixes are
                          shown inbound on the negative side in {distanceUnit === "nm" ? "nautical miles" : "meters"}, and
                          missed-approach fixes continue outbound on the positive side. Altitudes
                          are shown in feet and repaired for display when source altitude
                          constraints are missing.
                        </p>
                      </div>
                    </div>
                    <ProcedureVerticalProfile
                      polylines={polylines}
                      finalVerticalOverlays={finalVerticalOverlays}
                      missedSectionMarkers={missedSectionMarkers}
                      missedLegMarkers={missedLegMarkers}
                      missedTurnDebugMarkers={missedTurnDebugMarkers}
                      missedCaEndpointMarkers={missedCaEndpointMarkers}
                      focusedFixId={focusedFixId}
                      focusedBranchId={focusedBranchId}
                      procedureDisplayLevel={detailsDisplayLevel}
                      distanceUnit={distanceUnit}
                      onPreviewFix={handlePreviewFix}
                      onSelectFix={handleSelectFix}
                      onPreviewBranch={setPreviewBranchId}
                      onSelectBranch={handleSelectBranch}
                    />
                  </div>
                </section>

                <FocusedSequenceCard
                  procedureDocument={procedureDocument}
                  focusedBranch={focusedBranch}
                  focusedBranchId={focusedBranchId}
                  focusedLeg={focusedLeg}
                  focusedLegs={focusedLegs}
                  focusedFixId={focusedFixId}
                  focusedFinalSurfaceStatuses={focusedFinalSurfaceStatuses}
                  setPreviewBranchId={setPreviewBranchId}
                  clearPreview={clearPreview}
                  handleSelectBranch={handleSelectBranch}
                  handlePreviewFix={handlePreviewFix}
                  handleSelectFix={handleSelectFix}
                />
              </>
            )}
          </main>

          {procedureDocument ? (
            <aside className="procedure-details-inspector">
              <FocusedFixCard
                focusedFix={focusedFix}
                isPreviewMode={isPreviewMode}
                activeGlossaryTerm={activeGlossaryTerm}
                setSelectedGlossaryTerm={setSelectedGlossaryTerm}
                focusedFixProcedureAltitudeFt={focusedFixProcedureAltitudeFt}
                focusedFixProfileAltitudeFt={focusedFixProfileAltitudeFt}
                focusedFixHasProfileRepair={focusedFixHasProfileRepair}
                focusedFixBranches={focusedFixBranches}
              />

              <FinalVerticalDataCard primaryVerticalProfile={primaryVerticalProfile} />

              <KeyTermsCard
                glossaryTermGroups={glossaryTermGroups}
                activeGlossaryTerm={activeGlossaryTerm}
                procedureDocument={procedureDocument}
                setSelectedGlossaryTerm={setSelectedGlossaryTerm}
              />
            </aside>
          ) : null}
        </div>
      ) : null}

      <footer className="procedure-details-footer" role="contentinfo">
        Research use only. Always use the official FAA or local published chart for operational decisions.
      </footer>
    </div>
  );
}
