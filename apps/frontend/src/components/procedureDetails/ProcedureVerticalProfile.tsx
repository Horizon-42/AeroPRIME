/**
 * procedureDetails/ProcedureVerticalProfile.tsx
 * ---------------------------------------------
 * The vertical profile of the focused branch: altitude against distance along the track to the anchor (the MAPt, else
 * the point nearest the runway), the fixes' constraints and the final segment's glidepath and surfaces.
 */

import { isProcedureElementShown } from "../../data/procedureAnnotations";
import type { ProcedureChartPoint } from "../../utils/procedureDetailsGeometry";
import type { FinalVerticalProfileOverlay } from "../../utils/procedureVerticalProfileOverlay";
import type { SvgChartProps } from "./ProcedurePlanView";
import {
  PROFILE_AXIS_TICK_COUNT,
  PROFILE_FIX_SYMBOL_SIZE,
  PROFILE_SELECTED_FIX_SYMBOL_SIZE,
  PROFILE_SVG_HEIGHT,
  SVG_PADDING_X,
  SVG_PADDING_Y,
  SVG_WIDTH,
  chartDomain,
  chartScale,
  shouldShowPointLabel,
  splitPlanBranchPoints,
  stationedProfilePoints,
} from "./chartKit";
import {
  distanceTickStepM,
  distanceUnitLabel,
  formatSignedDistance,
  ticksByStep,
} from "../../utils/chartDistance";

interface VerticalProfileProps extends Omit<SvgChartProps, "runwayMarker" | "rfMarkers" | "missedTurnDebugPrimitiveMarkers"> {
  finalVerticalOverlays: FinalVerticalProfileOverlay[];
}

export function ProcedureVerticalProfile({
  polylines,
  finalVerticalOverlays,
  missedSectionMarkers,
  missedLegMarkers,
  missedTurnDebugMarkers,
  missedCaEndpointMarkers,
  focusedFixId,
  focusedBranchId,
  procedureDisplayLevel,
  distanceUnit,
  onPreviewFix,
  onSelectFix,
  onPreviewBranch,
  onSelectBranch,
}: VerticalProfileProps) {
  const allPoints = polylines.flatMap((branch) => branch.points);
  if (allPoints.length === 0) {
    return (
      <div className="procedure-details-empty-chart">
        No altitude-supported samples are available for the vertical profile yet.
      </div>
    );
  }

  const overlayPathPoints = finalVerticalOverlays.flatMap((overlay) =>
    overlay.glidepathReference?.points ?? [],
  );
  const overlayConstraintPoints = finalVerticalOverlays.flatMap((overlay) => overlay.constraintPoints);
  const rawAltitudes = [
    ...allPoints.map((point) => point.altitudeFt ?? 0),
    ...overlayPathPoints.map((point) => point.altitudeFt),
    ...overlayConstraintPoints.map((point) => point.altitudeFt),
  ];
  const altitudeDomain = chartDomain(rawAltitudes, 0.14);
  const stationedBranches = polylines.map((branch) => ({
    branch,
    stationedPoints: stationedProfilePoints(branch.points),
  }));
  const allStations = [
    ...stationedBranches.flatMap((branch) =>
      branch.stationedPoints.map((entry) => entry.stationM),
    ),
    ...overlayPathPoints.map((point) => point.stationM),
    ...overlayConstraintPoints.map((point) => point.stationM),
  ];
  const stationDomain = chartDomain(allStations.length > 0 ? allStations : [0], 0.1);
  const stationTickStep = distanceTickStepM(
    stationDomain.max - stationDomain.min,
    PROFILE_AXIS_TICK_COUNT,
    distanceUnit,
  );
  const stationTicks = ticksByStep(stationDomain, stationTickStep);
  const scaleX = chartScale(
    [stationDomain.min, stationDomain.max],
    SVG_PADDING_X,
    SVG_WIDTH - SVG_PADDING_X,
  );
  const scaleY = chartScale(
    [Math.max(0, altitudeDomain.min), altitudeDomain.max],
    PROFILE_SVG_HEIGHT - SVG_PADDING_Y,
    SVG_PADDING_Y,
  );
  const axisTicks = 5;
  const minAltitudeFt = Math.max(0, altitudeDomain.min);
  const maxAltitudeFt = altitudeDomain.max;
  const zeroStationX =
    stationDomain.min <= 0 && stationDomain.max >= 0 ? scaleX(0) : null;

  return (
    <svg
      className="procedure-details-chart-svg"
      viewBox={`0 0 ${SVG_WIDTH} ${PROFILE_SVG_HEIGHT}`}
      role="img"
      aria-label="Procedure vertical profile"
      onMouseLeave={() => {
        onPreviewFix(null, null);
        onPreviewBranch(null);
      }}
    >
      {Array.from({ length: axisTicks + 1 }, (_, index) => {
        const ratio = index / axisTicks;
        const y = SVG_PADDING_Y + ratio * (PROFILE_SVG_HEIGHT - SVG_PADDING_Y * 2);
        const altitude = Math.round(maxAltitudeFt - (maxAltitudeFt - minAltitudeFt) * ratio);
        return (
          <g key={`y-${index}`}>
            <line
              x1={SVG_PADDING_X}
              y1={y}
              x2={SVG_WIDTH - SVG_PADDING_X}
              y2={y}
              className="procedure-details-grid-line"
            />
            <text x={SVG_PADDING_X - 12} y={y + 4} className="procedure-details-axis-label">
              {altitude.toLocaleString()} ft
            </text>
          </g>
        );
      })}

      {stationTicks.map((tick) => {
        const x = scaleX(tick);
        return (
          <g key={`profile-x-${tick}`}>
            <line
              x1={x}
              y1={SVG_PADDING_Y}
              x2={x}
              y2={PROFILE_SVG_HEIGHT - SVG_PADDING_Y}
              className="procedure-details-grid-line"
            />
            <text
              x={x}
              y={PROFILE_SVG_HEIGHT - SVG_PADDING_Y + 22}
              className="procedure-details-axis-label is-centered"
            >
              {formatSignedDistance(tick, distanceUnit)}
            </text>
          </g>
        );
      })}

      {zeroStationX !== null ? (
        <g>
          <line
            x1={zeroStationX}
            y1={SVG_PADDING_Y}
            x2={zeroStationX}
            y2={PROFILE_SVG_HEIGHT - SVG_PADDING_Y}
            className="procedure-details-axis-line procedure-details-profile-threshold-line"
          />
          <text
            x={zeroStationX + 8}
            y={SVG_PADDING_Y + 18}
            className="procedure-details-axis-title"
          >
            MAPT / RWY
          </text>
        </g>
      ) : null}

      <text
        x={SVG_WIDTH - SVG_PADDING_X}
        y={PROFILE_SVG_HEIGHT - 10}
        className="procedure-details-axis-title"
      >
        Along-track distance from MAPT / runway ({distanceUnitLabel(distanceUnit)})
      </text>
      <text
        x={18}
        y={SVG_PADDING_Y}
        transform={`rotate(-90 18 ${SVG_PADDING_Y})`}
        className="procedure-details-axis-title is-vertical"
      >
        Procedure altitude (ft)
      </text>

      {finalVerticalOverlays.map((overlay) => {
        const isFocused = !focusedBranchId || overlay.branchId === focusedBranchId;
        const showGlidepath = isProcedureElementShown(
          "FINAL_VERTICAL_REFERENCE",
          "ESTIMATED",
          procedureDisplayLevel,
        );
        const showConstraints = isProcedureElementShown(
          "FINAL_ALTITUDE_CONSTRAINT",
          "SOURCE_BACKED",
          procedureDisplayLevel,
        );
        const glidepathD = overlay.glidepathReference?.points
          .map((point, index) => {
            const x = scaleX(point.stationM);
            const y = scaleY(point.altitudeFt);
            return `${index === 0 ? "M" : "L"} ${x} ${y}`;
          })
          .join(" ");

        return (
          <g
            key={overlay.profileId}
            className={`procedure-details-final-vertical-overlay ${
              isFocused ? "is-focused" : "is-muted"
            }`}
          >
            {showGlidepath && glidepathD ? (
              <path
                d={glidepathD}
                className="procedure-details-final-glidepath-reference"
              />
            ) : null}
            {showGlidepath && overlay.glidepathReference ? (
              <text
                x={scaleX(overlay.glidepathReference.points[0].stationM)}
                y={scaleY(overlay.glidepathReference.points[0].altitudeFt) - 12}
                className="procedure-details-final-glidepath-label"
              >
                GPA {overlay.glidepathReference.gpaDeg.toFixed(1)} deg
                {overlay.glidepathReference.estimated ? " est" : ""}
              </text>
            ) : null}
            {showConstraints ? overlay.constraintPoints.map((point) => {
              const x = scaleX(point.stationM);
              const y = scaleY(point.altitudeFt);
              const selected = point.fixRef === focusedFixId;
              return (
                <g
                  key={`${overlay.profileId}-${point.fixRef}`}
                  className={`procedure-details-final-constraint-marker ${
                    selected ? "is-selected" : ""
                  }`}
                  onMouseEnter={() => onPreviewFix(point.fixRef, overlay.branchId)}
                  onClick={() => onSelectFix(point.fixRef, overlay.branchId)}
                >
                  <path d={`M ${x} ${y - 7} L ${x + 7} ${y + 6} L ${x - 7} ${y + 6} Z`} />
                  <text x={x + 10} y={y + 4}>
                    {point.ident} {Math.round(point.altitudeFt).toLocaleString()} ft
                  </text>
                </g>
              );
            }) : null}
          </g>
        );
      })}

      {stationedBranches.map(({ branch, stationedPoints }) => {
        const isFocused = !focusedBranchId || branch.branchId === focusedBranchId;
        const { approachPoints, missedPoints } = splitPlanBranchPoints(branch);
        const stationByPointKey = new Map(
          stationedPoints.map((entry) => [
            `${entry.point.branchId}-${entry.point.fixId}-${entry.point.distanceM}`,
            entry.stationM,
          ]),
        );
        const stationForPoint = (point: ProcedureChartPoint) =>
          stationByPointKey.get(`${point.branchId}-${point.fixId}-${point.distanceM}`) ??
          point.distanceM;
        const profilePath = (points: ProcedureChartPoint[]) =>
          points
            .map((point, index) => {
              const x = scaleX(stationForPoint(point));
              const y = scaleY(point.altitudeFt ?? 0);
              return `${index === 0 ? "M" : "L"} ${x} ${y}`;
            })
            .join(" ");
        const approachPathD = profilePath(approachPoints);
        const missedPathD = profilePath(missedPoints);

        return (
          <g key={branch.branchId}>
            {approachPoints.length >= 2 ? (
              <path
                d={approachPathD}
                className={`procedure-details-branch-line procedure-details-branch-${branch.branchRole} ${
                  isFocused ? "is-focused" : "is-muted"
                }`}
                onMouseEnter={() => onPreviewBranch(branch.branchId)}
                onClick={() => onSelectBranch(branch.branchId)}
              />
            ) : null}
            {missedPoints.length >= 2 ? (
              <path
                d={missedPathD}
                className={`procedure-details-branch-line procedure-details-missed-line ${
                  isFocused ? "is-focused" : "is-muted"
                }`}
                onMouseEnter={() => onPreviewBranch(branch.branchId)}
                onClick={() => onSelectBranch(branch.branchId)}
              />
            ) : null}
            {approachPoints.length < 2 && missedPoints.length < 2 ? (
              <path
                d={profilePath(branch.points)}
                className={`procedure-details-branch-line procedure-details-branch-${branch.branchRole} ${
                  isFocused ? "is-focused" : "is-muted"
                }`}
                onMouseEnter={() => onPreviewBranch(branch.branchId)}
                onClick={() => onSelectBranch(branch.branchId)}
              />
            ) : null}
            {branch.points.map((point) => {
              const selected = point.fixId === focusedFixId;
              const showLabel = shouldShowPointLabel(point, focusedFixId, focusedBranchId);
              const symbolSize = selected
                ? PROFILE_SELECTED_FIX_SYMBOL_SIZE
                : PROFILE_FIX_SYMBOL_SIZE;
              const x = scaleX(stationForPoint(point));
              const y = scaleY(point.altitudeFt ?? 0);
              return (
                <g
                  key={`${branch.branchId}-${point.fixId}`}
                  onMouseEnter={() => onPreviewFix(point.fixId, point.branchId)}
                  onClick={() => onSelectFix(point.fixId, point.branchId)}
                >
                  <rect
                    x={x - symbolSize}
                    y={y - symbolSize}
                    width={symbolSize * 2}
                    height={symbolSize * 2}
                    className={`procedure-details-fix-point ${selected ? "is-selected" : ""} ${
                      isFocused ? "is-focused" : "is-muted"
                    }`}
                  />
                  <circle
                    cx={x}
                    cy={y}
                    r={selected ? 6.2 : 5.4}
                    className={`procedure-details-fix-center ${selected ? "is-selected" : ""} ${
                      isFocused ? "is-focused" : "is-muted"
                    }`}
                  />
                  {showLabel ? (
                    <text
                      x={x}
                      y={y - 12}
                      className={`procedure-details-fix-label is-centered ${
                        selected ? "is-selected" : ""
                      } ${isFocused ? "is-focused" : "is-muted"}`}
                    >
                      {point.ident}
                    </text>
                  ) : null}
                </g>
              );
            })}
            {isProcedureElementShown("MISSED_SURFACE", "SOURCE_BACKED", procedureDisplayLevel)
              ? missedSectionMarkers
              .filter((marker) => marker.branchId === branch.branchId)
              .map((marker) => {
                const isFocusedMarker = !focusedBranchId || marker.branchId === focusedBranchId;
                const x = scaleX(stationForPoint(marker.point));
                const y = scaleY(marker.point.altitudeFt ?? 0);
                return (
                  <g
                    key={`profile-missed-section-${marker.segmentId}`}
                    className={`procedure-details-missed-section-marker ${
                      isFocusedMarker ? "is-focused" : "is-muted"
                    }`}
                    onMouseEnter={() => onPreviewFix(marker.point.fixId, marker.branchId)}
                    onClick={() => onSelectFix(marker.point.fixId, marker.branchId)}
                  >
                    <circle cx={x} cy={y} r={7} />
                    <text x={x + 10} y={y - 10}>{marker.label}</text>
                  </g>
                );
              })
              : null}
            {missedLegMarkers
              .filter((marker) => marker.branchId === branch.branchId)
              .map((marker) => {
                const isFocusedMarker = !focusedBranchId || marker.branchId === focusedBranchId;
                const x = scaleX(stationForPoint(marker.point));
                const y = scaleY(marker.point.altitudeFt ?? 0);
                return (
                  <g
                    key={`profile-missed-leg-${marker.legId}`}
                    className={`procedure-details-missed-leg-marker ${
                      isFocusedMarker ? "is-focused" : "is-muted"
                    }`}
                    onMouseEnter={() => onPreviewFix(marker.point.fixId, marker.branchId)}
                    onClick={() => onSelectFix(marker.point.fixId, marker.branchId)}
                  >
                    <rect x={x - 14} y={y + 10} width={54} height={18} rx={4} />
                    <text x={x - 8} y={y + 23}>{marker.label}</text>
                  </g>
                );
              })}
            {isProcedureElementShown("TURNING_MISSED_DEBUG", "DEBUG_ESTIMATE", procedureDisplayLevel)
              ? missedTurnDebugMarkers
              .filter((marker) => marker.branchId === branch.branchId)
              .map((marker) => {
                const isFocusedMarker = !focusedBranchId || marker.branchId === focusedBranchId;
                const x = scaleX(stationForPoint(marker.point));
                const y = scaleY(marker.point.altitudeFt ?? 0);
                return (
                  <g
                    key={`profile-missed-turn-debug-${marker.segmentId}`}
                    className={`procedure-details-turning-missed-marker ${
                      isFocusedMarker ? "is-focused" : "is-muted"
                    }`}
                    onMouseEnter={() => onPreviewFix(marker.point.fixId, marker.branchId)}
                    onClick={() => onSelectFix(marker.point.fixId, marker.branchId)}
                  >
                    <circle cx={x} cy={y} r={9} />
                    <path d={`M ${x - 4} ${y + 1} Q ${x} ${y - 6} ${x + 5} ${y - 1}`} />
                    <text x={x + 11} y={y - 9}>{marker.label}</text>
                  </g>
                );
              })
              : null}
            {isProcedureElementShown("CA_ENDPOINT", "ESTIMATED", procedureDisplayLevel)
              ? missedCaEndpointMarkers
              .filter((marker) => marker.branchId === branch.branchId)
              .map((marker) => {
                const isFocusedMarker = !focusedBranchId || marker.branchId === focusedBranchId;
                const x = scaleX(stationForPoint(marker.point));
                const y = scaleY(marker.point.altitudeFt ?? 0);
                return (
                  <g
                    key={`profile-missed-ca-endpoint-${marker.legId}`}
                    className={`procedure-details-ca-endpoint-marker ${
                      isFocusedMarker ? "is-focused" : "is-muted"
                    }`}
                    onMouseEnter={() => onPreviewFix(marker.focusFixId, marker.branchId)}
                    onClick={() => onSelectFix(marker.focusFixId, marker.branchId)}
                  >
                    <circle cx={x} cy={y} r={7} />
                    <text x={x + 10} y={y - 9}>{marker.label}</text>
                  </g>
                );
              })
              : null}
          </g>
        );
      })}
    </svg>
  );
}
