/**
 * ApproachViewPanel.tsx
 * ---------------------
 * The approach view: the selected landing runway's approach in the runway frame, split (vertical + plan) or one of
 * them, with the loaded tracks against the procedure's routes. The data is `useApproachView`; each plot is a
 * `ProfilePlot` (`approachView/`).
 */

import { useState } from "react";
import { useApp, type ApproachViewMode } from "../context/AppContext";
import { useApproachView } from "../hooks/useApproachView";
import { normalizeRunwayIdent } from "../utils/runwayIdent";
import { ProfilePlot } from "./approachView/ProfilePlot";
import {
  formatIsoTime,
  formatSignedFeet,
} from "./approachView/plotKit";
import {
  type DistanceUnit,
  formatDistance,
  formatSignedDistance,
} from "../utils/chartDistance";

export default function ApproachViewPanel() {
  const {
    activeAirportCode,
    isApproachViewOpen,
    selectedRunway,
    approachViewMode,
    setApproachViewOpen,
    setApproachViewMode,
    procedureDisplayLevel,
  } = useApp();
  // The approach view's runway is the global Landing-Runway selection (RW-prefixed spelling);
  // there is no separate profile-runway selection.
  const approachRunwayIdent = selectedRunway ? normalizeRunwayIdent(selectedRunway) : null;
  const approachView = useApproachView();
  // "Linked" iff a trajectory source belonging to the CURRENT tab is loaded — the hook
  // owns that decision (same source-selection the approach view plots), so the indicator can
  // never disagree with what is drawn.
  const trajectorySourceLinked = approachView.sourceLinked;
  const [distanceUnit, setDistanceUnit] = useState<DistanceUnit>("nm");

  // Needs a specific runway: "All runways" (null) has no single approach view to show.
  if (!isApproachViewOpen || !approachRunwayIdent) return null;

  const viewModes: Array<{ label: string; value: ApproachViewMode }> = [
    { label: "Split", value: "split" },
    { label: "Vertical", value: "side-xz" },
    { label: "Plan", value: "top-xy" },
  ];

  const routeCount = approachView.plateRoutes.length;
  const trackCount = approachView.aircraftTracks.length;
  const assessmentTrack =
    approachView.aircraftTracks.find((track) => track.isSelected) ?? approachView.aircraftTracks[0];
  const assessmentStatus = assessmentTrack
    ? `${assessmentTrack.name ?? assessmentTrack.flightId}: ${assessmentTrack.current.segmentAssessment.activeSegmentId} · ` +
      `station ${formatDistance(assessmentTrack.current.segmentAssessment.stationM, distanceUnit)} · ` +
      `xtrack ${formatSignedDistance(
        assessmentTrack.current.segmentAssessment.crossTrackErrorM,
        distanceUnit,
      )}` +
      (
        assessmentTrack.current.segmentAssessment.verticalErrorM !== null
          ? ` · verr ${formatSignedFeet(assessmentTrack.current.segmentAssessment.verticalErrorM)}`
          : ""
      )
    : null;
  const statusText =
    approachView.error ??
    (approachView.isLoading
      ? "Loading approach view..."
      : routeCount === 0
        ? "No RNAV arrival branches were found for this runway."
        : trackCount === 0
          ? "No aircraft are inside the RNAV horizontal plate at the current simulation time."
          : assessmentStatus) ??
    "\u00a0";
  const statusClassName = [
    "approach-view-status",
    approachView.error ? "approach-view-error" : null,
    !approachView.error && !approachView.isLoading && trackCount === 0 ? "approach-view-empty" : null,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <aside className="approach-view-panel" aria-label="Approach view">
      <header className="approach-view-panel-header">
        <div>
          <h3>
            {activeAirportCode} {approachRunwayIdent} approach view
          </h3>
          <p>
            Time: {formatIsoTime(approachView.currentTimeIso)}{" "}
            {approachView.sourceCycle ? `· CIFP ${approachView.sourceCycle}` : ""}
          </p>
        </div>

        <div className="approach-view-panel-actions">
          <div className="approach-view-modes" role="tablist" aria-label="Approach view mode">
            {viewModes.map((mode) => (
              <button
                key={mode.value}
                type="button"
                className={approachViewMode === mode.value ? "active" : ""}
                onClick={() => setApproachViewMode(mode.value)}
              >
                {mode.label}
              </button>
            ))}
          </div>
          <div className="approach-view-unit-switch" role="group" aria-label="Distance unit">
            {(["nm", "m"] as const).map((unit) => (
              <button
                key={unit}
                type="button"
                className={distanceUnit === unit ? "active" : ""}
                onClick={() => setDistanceUnit(unit)}
              >
                {unit === "nm" ? "NM" : "m"}
              </button>
            ))}
          </div>
          <button type="button" onClick={() => setApproachViewOpen(false)}>
            Close
          </button>
        </div>
      </header>

      <div className="approach-view-summary">
        <span>{routeCount} active RNAV branches in plate</span>
        <span>{trackCount} aircraft currently inside plate</span>
        <span>{trajectorySourceLinked ? "CZML linked" : "CZML missing"}</span>
      </div>

      <p className="approach-view-procedure-list">
        {approachView.procedureNames.join(" · ") || "\u00a0"}
      </p>

      <p className={statusClassName} title={statusText.trim() || undefined}>
        {statusText}
      </p>

      {!approachView.isLoading && !approachView.error && routeCount > 0 ? (
        <div
          className={`approach-view-plots approach-view-plots-${approachViewMode}`}
        >
          {approachViewMode !== "top-xy" ? (
            <ProfilePlot
              title="Vertical profile"
              subtitle="Runway-aligned x-z profile: follows the active procedure branch selected in the 3D procedure panel"
              mode="side"
              displayLevel={procedureDisplayLevel}
              distanceUnit={distanceUnit}
              tracks={approachView.aircraftTracks}
              plateRoutes={approachView.plateRoutes}
              referenceMarks={approachView.referenceMarks}
            />
          ) : null}
          {approachViewMode !== "side-xz" ? (
            <ProfilePlot
              title="Plan view"
              subtitle="Runway-centered x-y plate: shows active procedure branches selected in the 3D procedure panel"
              mode="top"
              displayLevel={procedureDisplayLevel}
              distanceUnit={distanceUnit}
              tracks={approachView.aircraftTracks}
              plateRoutes={approachView.plateRoutes}
              referenceMarks={approachView.referenceMarks}
            />
          ) : null}
        </div>
      ) : null}
    </aside>
  );
}
