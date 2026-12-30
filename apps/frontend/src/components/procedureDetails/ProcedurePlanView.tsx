/**
 * procedureDetails/ProcedurePlanView.tsx
 * --------------------------------------
 * The plan view of a procedure: every branch east/north of the runway at equal aspect, its fixes (the focused one and the
 * key roles labelled), the runway, RF arcs and the missed approach's marks; hover previews a fix, a click selects it.
 */

import { isProcedureElementShown, type ProcedureDisplayLevel } from "../../data/procedureAnnotations";
import type { ProcedureBranchPolyline, ProcedureRunwayMarker } from "../../utils/procedureDetailsGeometry";
import {
  MISSED_OUTBOUND_ARROW_START_GAP_PX,
  PLAN_AXIS_TICK_COUNT,
  PLAN_FIX_SYMBOL_SIZE,
  PLAN_SELECTED_FIX_SYMBOL_SIZE,
  PLAN_SVG_HEIGHT,
  SVG_PADDING_X,
  SVG_PADDING_Y,
  SVG_WIDTH,
  chartDomain,
  chartScale,
  clippedSegmentCoords,
  equalAspectChartDomains,
  missedInboundSegments,
  missedOutboundArrowForPoints,
  planSegments,
  shouldShowPointLabel,
  splitPlanBranchPoints,
} from "./chartKit";
import {
  type DistanceUnit,
  distanceTickStepM,
  distanceUnitLabel,
  formatSignedDistance,
  ticksByStep,
} from "../../utils/chartDistance";
import type {
  MissedCaEndpointMarker,
  MissedLegMarker,
  MissedSectionMarker,
  MissedTurnDebugMarker,
  MissedTurnDebugPrimitiveMarker,
  RfPlanMarker,
} from "./markers";

export interface SvgChartProps {
  polylines: ProcedureBranchPolyline[];
  runwayMarker: ProcedureRunwayMarker | null;
  rfMarkers: RfPlanMarker[];
  missedSectionMarkers: MissedSectionMarker[];
  missedLegMarkers: MissedLegMarker[];
  missedTurnDebugMarkers: MissedTurnDebugMarker[];
  missedTurnDebugPrimitiveMarkers: MissedTurnDebugPrimitiveMarker[];
  missedCaEndpointMarkers: MissedCaEndpointMarker[];
  focusedFixId: string | null;
  focusedBranchId: string | null;
  procedureDisplayLevel: ProcedureDisplayLevel;
  distanceUnit: DistanceUnit;
  onPreviewFix: (fixId: string | null, branchId: string | null) => void;
  onSelectFix: (fixId: string, branchId: string) => void;
  onPreviewBranch: (branchId: string | null) => void;
  onSelectBranch: (branchId: string) => void;
}

export function ProcedurePlanView({
  polylines,
  runwayMarker,
  rfMarkers,
  missedSectionMarkers,
  missedLegMarkers,
  missedTurnDebugMarkers,
  missedTurnDebugPrimitiveMarkers,
  missedCaEndpointMarkers,
  focusedFixId,
  focusedBranchId,
  procedureDisplayLevel,
  distanceUnit,
  onPreviewFix,
  onSelectFix,
  onPreviewBranch,
  onSelectBranch,
}: SvgChartProps) {
  const allPoints = polylines.flatMap((branch) => branch.points);
  if (allPoints.length === 0) {
    return (
      <div className="procedure-details-empty-chart">
        No positioned fixes available for the plan view yet.
      </div>
    );
  }

  const missedOutboundArrowTargets = polylines.flatMap((branch) => {
    const { missedPoints } = splitPlanBranchPoints(branch);
    const arrow = missedOutboundArrowForPoints(missedPoints);
    return arrow ? [arrow.target] : [];
  });
  const rfDomainPoints = rfMarkers.flatMap((marker) => [
    { xM: marker.centerX, yM: marker.centerY },
    { xM: marker.centerX - marker.radiusM, yM: marker.centerY },
    { xM: marker.centerX + marker.radiusM, yM: marker.centerY },
    { xM: marker.centerX, yM: marker.centerY - marker.radiusM },
    { xM: marker.centerX, yM: marker.centerY + marker.radiusM },
  ]);
  const domainPoints = [
    ...allPoints,
    ...missedOutboundArrowTargets,
    ...rfDomainPoints,
    ...missedSectionMarkers.map((marker) => marker.point),
    ...missedLegMarkers.map((marker) => marker.point),
    ...missedLegMarkers.flatMap((marker) => marker.courseTarget ? [marker.courseTarget] : []),
    ...missedTurnDebugMarkers.map((marker) => marker.point),
    ...missedTurnDebugPrimitiveMarkers.flatMap((marker) => marker.points),
    ...missedCaEndpointMarkers.map((marker) => marker.point),
  ];
  const plotWidth = SVG_WIDTH - SVG_PADDING_X * 2;
  const plotHeight = PLAN_SVG_HEIGHT - SVG_PADDING_Y * 2;
  const rawXDomain = chartDomain(domainPoints.map((point) => point.xM), 0.18);
  const rawYDomain = chartDomain(domainPoints.map((point) => point.yM), 0.18);
  const { xDomain, yDomain } = equalAspectChartDomains(
    rawXDomain,
    rawYDomain,
    plotWidth,
    plotHeight,
  );
  const scaleX = chartScale(
    [xDomain.min, xDomain.max],
    SVG_PADDING_X,
    SVG_WIDTH - SVG_PADDING_X,
  );
  const scaleY = chartScale(
    [yDomain.min, yDomain.max],
    PLAN_SVG_HEIGHT - SVG_PADDING_Y,
    SVG_PADDING_Y,
  );
  const planTickStep = distanceTickStepM(
    Math.max(xDomain.max - xDomain.min, yDomain.max - yDomain.min),
    PLAN_AXIS_TICK_COUNT,
    distanceUnit,
  );
  const xTicks = ticksByStep(xDomain, planTickStep);
  const yTicks = ticksByStep(yDomain, planTickStep);
  const zeroY = yDomain.min <= 0 && yDomain.max >= 0 ? scaleY(0) : null;
  const zeroX = xDomain.min <= 0 && xDomain.max >= 0 ? scaleX(0) : null;

  return (
    <svg
      className="procedure-details-chart-svg"
      viewBox={`0 0 ${SVG_WIDTH} ${PLAN_SVG_HEIGHT}`}
      role="img"
      aria-label="Procedure plan view"
      onMouseLeave={() => {
        onPreviewFix(null, null);
        onPreviewBranch(null);
      }}
    >
      <defs>
        <marker
          id="procedure-details-arrowhead"
          viewBox="0 0 10 10"
          refX="7"
          refY="5"
          markerWidth="3.4"
          markerHeight="3.4"
          orient="auto-start-reverse"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" className="procedure-details-arrowhead" />
        </marker>
        <marker
          id="procedure-details-missed-outbound-arrowhead"
          viewBox="0 0 12 12"
          refX="8.5"
          refY="6"
          markerWidth="3.8"
          markerHeight="3.8"
          orient="auto-start-reverse"
        >
          <path d="M 1 1 L 11 6 L 1 11 z" className="procedure-details-arrowhead" />
        </marker>
      </defs>

      <rect
        x={SVG_PADDING_X}
        y={SVG_PADDING_Y}
        width={plotWidth}
        height={plotHeight}
        className="procedure-details-plot-frame"
      />

      {xTicks.map((tick) => {
        const x = scaleX(tick);
        return (
          <g key={`plan-x-${tick}`}>
            <line
              x1={x}
              y1={SVG_PADDING_Y}
              x2={x}
              y2={PLAN_SVG_HEIGHT - SVG_PADDING_Y}
              className="procedure-details-grid-line"
            />
            <line
              x1={x}
              y1={PLAN_SVG_HEIGHT - SVG_PADDING_Y}
              x2={x}
              y2={PLAN_SVG_HEIGHT - SVG_PADDING_Y + 6}
              className="procedure-details-axis-tick"
            />
            <text
              x={x}
              y={PLAN_SVG_HEIGHT - SVG_PADDING_Y + 24}
              className="procedure-details-axis-label is-centered"
            >
              {formatSignedDistance(tick, distanceUnit)}
            </text>
          </g>
        );
      })}

      {yTicks.map((tick) => {
        const y = scaleY(tick);
        return (
          <g key={`plan-y-${tick}`}>
            <line
              x1={SVG_PADDING_X}
              y1={y}
              x2={SVG_WIDTH - SVG_PADDING_X}
              y2={y}
              className="procedure-details-grid-line"
            />
            <line
              x1={SVG_PADDING_X - 6}
              y1={y}
              x2={SVG_PADDING_X}
              y2={y}
              className="procedure-details-axis-tick"
            />
            <text x={SVG_PADDING_X - 12} y={y + 4} className="procedure-details-axis-label">
              {formatSignedDistance(tick, distanceUnit)}
            </text>
          </g>
        );
      })}

      {zeroY !== null ? (
        <line
          x1={SVG_PADDING_X}
          y1={zeroY}
          x2={SVG_WIDTH - SVG_PADDING_X}
          y2={zeroY}
          className="procedure-details-axis-line"
        />
      ) : null}
      {zeroX !== null ? (
        <line
          x1={zeroX}
          y1={SVG_PADDING_Y}
          x2={zeroX}
          y2={PLAN_SVG_HEIGHT - SVG_PADDING_Y}
          className="procedure-details-axis-line"
        />
      ) : null}

      <text
        x={SVG_WIDTH - SVG_PADDING_X}
        y={PLAN_SVG_HEIGHT - 10}
        className="procedure-details-axis-title"
      >
        East offset from origin ({distanceUnitLabel(distanceUnit)})
      </text>
      <text
        x={18}
        y={SVG_PADDING_Y}
        transform={`rotate(-90 18 ${SVG_PADDING_Y})`}
        className="procedure-details-axis-title is-vertical"
      >
        North offset from origin ({distanceUnitLabel(distanceUnit)})
      </text>

      {polylines.map((branch) => {
        const isFocused = !focusedBranchId || branch.branchId === focusedBranchId;
        const { approachPoints, missedPoints } = splitPlanBranchPoints(branch);
        const approachSegments = planSegments(approachPoints);
        const missedSegments = planSegments(missedPoints);
        const missedOutboundArrow = missedOutboundArrowForPoints(missedPoints);
        const missedLinkSegments = missedInboundSegments(missedSegments, missedOutboundArrow);

        return (
          <g key={branch.branchId}>
            {approachSegments.map((segment, index) => (
              (() => {
                const coords = clippedSegmentCoords(segment.from, segment.to, scaleX, scaleY, 28, 14);
                return (
                  <line
                    key={`${branch.branchId}-approach-${segment.from.fixId}-${segment.to.fixId}-${index}`}
                    x1={coords.x1}
                    y1={coords.y1}
                    x2={coords.x2}
                    y2={coords.y2}
                    className={`procedure-details-branch-line procedure-details-branch-${branch.branchRole} ${
                      isFocused ? "is-focused" : "is-muted"
                    }`}
                    markerEnd="url(#procedure-details-arrowhead)"
                    onMouseEnter={() => onPreviewBranch(branch.branchId)}
                    onClick={() => onSelectBranch(branch.branchId)}
                  />
                );
              })()
            ))}
            {missedLinkSegments.map((segment, index) => {
              const coords = clippedSegmentCoords(
                segment.from,
                segment.to,
                scaleX,
                scaleY,
                28,
                18,
              );
              return (
                <line
                  key={`${branch.branchId}-missed-${segment.from.fixId}-${segment.to.fixId}-${index}`}
                  x1={coords.x1}
                  y1={coords.y1}
                  x2={coords.x2}
                  y2={coords.y2}
                  className={`procedure-details-branch-line procedure-details-missed-line ${
                    isFocused ? "is-focused" : "is-muted"
                  }`}
                  onMouseEnter={() => onPreviewBranch(branch.branchId)}
                  onClick={() => onSelectBranch(branch.branchId)}
                />
              );
            })}
            {missedOutboundArrow
              ? (() => {
                  const coords = clippedSegmentCoords(
                    missedOutboundArrow.anchor,
                    missedOutboundArrow.target,
                    scaleX,
                    scaleY,
                    missedOutboundArrow.hasTerminalFix ? 28 : 0,
                    MISSED_OUTBOUND_ARROW_START_GAP_PX,
                  );
                  return (
                    <line
                      key={`${branch.branchId}-missed-outbound-arrow`}
                      x1={coords.x1}
                      y1={coords.y1}
                      x2={coords.x2}
                      y2={coords.y2}
                      className={`procedure-details-branch-line procedure-details-missed-line is-outbound ${
                        isFocused ? "is-focused" : "is-muted"
                      }`}
                      markerEnd="url(#procedure-details-missed-outbound-arrowhead)"
                      onMouseEnter={() => onPreviewBranch(branch.branchId)}
                      onClick={() => onSelectBranch(branch.branchId)}
                    />
                  );
                })()
              : null}
          </g>
        );
      })}

      {isProcedureElementShown("MISSED_SURFACE", "SOURCE_BACKED", procedureDisplayLevel)
        ? missedSectionMarkers.map((marker) => {
        const isFocused = !focusedBranchId || marker.branchId === focusedBranchId;
        const x = scaleX(marker.point.xM);
        const y = scaleY(marker.point.yM);
        return (
          <g
            key={`missed-section-${marker.segmentId}`}
            className={`procedure-details-missed-section-marker ${
              isFocused ? "is-focused" : "is-muted"
            }`}
            onMouseEnter={() => onPreviewFix(marker.point.fixId, marker.branchId)}
            onClick={() => onSelectFix(marker.point.fixId, marker.branchId)}
          >
            <circle cx={x} cy={y} r={8} />
            <text x={x + 11} y={y - 10}>{marker.label}</text>
          </g>
        );
        })
        : null}

      {missedLegMarkers.map((marker) => {
        const isFocused = !focusedBranchId || marker.branchId === focusedBranchId;
        const x = scaleX(marker.point.xM);
        const y = scaleY(marker.point.yM);
        const courseTarget = marker.courseTarget
          ? { x: scaleX(marker.courseTarget.xM), y: scaleY(marker.courseTarget.yM) }
          : null;
        return (
          <g
            key={`missed-leg-${marker.legId}`}
            className={`procedure-details-missed-leg-marker ${
              isFocused ? "is-focused" : "is-muted"
            }`}
            onMouseEnter={() => onPreviewFix(marker.point.fixId, marker.branchId)}
            onClick={() => onSelectFix(marker.point.fixId, marker.branchId)}
          >
            {courseTarget ? (
              <line
                x1={x}
                y1={y}
                x2={courseTarget.x}
                y2={courseTarget.y}
                className="procedure-details-ca-course-ray"
              />
            ) : null}
            <rect x={x - 14} y={y + 11} width={54} height={18} rx={4} />
            <text x={x - 8} y={y + 24}>{marker.label}</text>
          </g>
        );
      })}

      {isProcedureElementShown("TURNING_MISSED_DEBUG", "DEBUG_ESTIMATE", procedureDisplayLevel)
        ? missedTurnDebugMarkers.map((marker) => {
        const isFocused = !focusedBranchId || marker.branchId === focusedBranchId;
        const x = scaleX(marker.point.xM);
        const y = scaleY(marker.point.yM);
        return (
          <g
            key={`missed-turn-debug-${marker.segmentId}`}
            className={`procedure-details-turning-missed-marker ${
              isFocused ? "is-focused" : "is-muted"
            }`}
            onMouseEnter={() => onPreviewFix(marker.point.fixId, marker.branchId)}
            onClick={() => onSelectFix(marker.point.fixId, marker.branchId)}
          >
            <circle cx={x} cy={y} r={11} />
            <path d={`M ${x - 5} ${y + 1} Q ${x} ${y - 7} ${x + 6} ${y - 1}`} />
            <text x={x + 13} y={y + 4}>{marker.label}</text>
          </g>
        );
        })
        : null}

      {isProcedureElementShown("CA_ENDPOINT", "ESTIMATED", procedureDisplayLevel)
        ? missedCaEndpointMarkers.map((marker) => {
        const isFocused = !focusedBranchId || marker.branchId === focusedBranchId;
        const x = scaleX(marker.point.xM);
        const y = scaleY(marker.point.yM);
        return (
          <g
            key={`missed-ca-endpoint-${marker.legId}`}
            className={`procedure-details-ca-endpoint-marker ${
              isFocused ? "is-focused" : "is-muted"
            }`}
            onMouseEnter={() => onPreviewFix(marker.focusFixId, marker.branchId)}
            onClick={() => onSelectFix(marker.focusFixId, marker.branchId)}
          >
            <circle cx={x} cy={y} r={8} />
            <text x={x + 11} y={y - 9}>{marker.label}</text>
          </g>
        );
        })
        : null}

      {runwayMarker ? (
        <g className="procedure-details-runway">
          <line
            x1={scaleX(runwayMarker.x1)}
            y1={scaleY(runwayMarker.y1)}
            x2={scaleX(runwayMarker.x2)}
            y2={scaleY(runwayMarker.y2)}
            className="procedure-details-runway-casing"
          />
          <line
            x1={scaleX(runwayMarker.x1)}
            y1={scaleY(runwayMarker.y1)}
            x2={scaleX(runwayMarker.x2)}
            y2={scaleY(runwayMarker.y2)}
            className="procedure-details-runway-bar"
          />
          <circle
            cx={scaleX(runwayMarker.centerX)}
            cy={scaleY(runwayMarker.centerY)}
            r={5}
            className="procedure-details-runway-threshold"
          />
        </g>
      ) : null}

      {rfMarkers.map((marker) => {
        const isFocused = !focusedBranchId || marker.branchId === focusedBranchId;
        const centerX = scaleX(marker.centerX);
        const centerY = scaleY(marker.centerY);
        const endpointX = scaleX(marker.endpointX);
        const endpointY = scaleY(marker.endpointY);
        const radiusPx = Math.abs(scaleX(marker.centerX + marker.radiusM) - centerX);
        return (
          <g
            key={marker.legId}
            className={`procedure-details-rf-marker ${isFocused ? "is-focused" : "is-muted"}`}
          >
            <circle
              cx={centerX}
              cy={centerY}
              r={radiusPx}
              className="procedure-details-rf-radius"
            />
            <line
              x1={centerX}
              y1={centerY}
              x2={endpointX}
              y2={endpointY}
              className="procedure-details-rf-radius-line"
            />
            <circle
              cx={centerX}
              cy={centerY}
              r={5.5}
              className="procedure-details-rf-center"
            />
            <text
              x={centerX + 9}
              y={centerY - 9}
              className="procedure-details-rf-label"
            >
              RF center {marker.label}
            </text>
          </g>
        );
      })}

      {isProcedureElementShown("TURNING_MISSED_DEBUG", "DEBUG_ESTIMATE", procedureDisplayLevel)
        ? missedTurnDebugPrimitiveMarkers.map((marker) => {
        const isFocused = !focusedBranchId || marker.branchId === focusedBranchId;
        const pathData = marker.points
          .map((point, index) => `${index === 0 ? "M" : "L"} ${scaleX(point.xM)} ${scaleY(point.yM)}`)
          .join(" ");
        const labelPoint = marker.points[Math.floor((marker.points.length - 1) / 2)];
        return (
          <g
            key={`missed-turn-debug-primitive-${marker.primitiveId}`}
            className={`procedure-details-turning-missed-primitive ${
              isFocused ? "is-focused" : "is-muted"
            }`}
            onMouseEnter={() => onPreviewBranch(marker.branchId)}
            onClick={() => onSelectBranch(marker.branchId)}
          >
            <path d={pathData} />
            {marker.label === "Turn TIA" ? (
              <text x={scaleX(labelPoint.xM) + 7} y={scaleY(labelPoint.yM) - 7}>
                {marker.label}
              </text>
            ) : null}
          </g>
        );
        })
        : null}

      {polylines.map((branch) => {
        const isFocused = !focusedBranchId || branch.branchId === focusedBranchId;
        return (
          <g key={`${branch.branchId}-fixes`}>
            {branch.points.map((point) => {
              const selected = point.fixId === focusedFixId;
              const showLabel = shouldShowPointLabel(point, focusedFixId, focusedBranchId);
              const x = scaleX(point.xM);
              const y = scaleY(point.yM);
              return (
                <g
                  key={`${branch.branchId}-${point.fixId}`}
                  onMouseEnter={() => onPreviewFix(point.fixId, point.branchId)}
                  onClick={() => onSelectFix(point.fixId, point.branchId)}
                >
                  <rect
                    x={x - (selected ? PLAN_SELECTED_FIX_SYMBOL_SIZE : PLAN_FIX_SYMBOL_SIZE)}
                    y={y - (selected ? PLAN_SELECTED_FIX_SYMBOL_SIZE : PLAN_FIX_SYMBOL_SIZE)}
                    width={(selected ? PLAN_SELECTED_FIX_SYMBOL_SIZE : PLAN_FIX_SYMBOL_SIZE) * 2}
                    height={(selected ? PLAN_SELECTED_FIX_SYMBOL_SIZE : PLAN_FIX_SYMBOL_SIZE) * 2}
                    className={`procedure-details-fix-point ${selected ? "is-selected" : ""} ${
                      isFocused ? "is-focused" : "is-muted"
                    }`}
                  />
                  <circle
                    cx={x}
                    cy={y}
                    r={selected ? 7 : 6.1}
                    className={`procedure-details-fix-center ${selected ? "is-selected" : ""} ${
                      isFocused ? "is-focused" : "is-muted"
                    }`}
                  />
                  {showLabel ? (
                    <text
                      x={x + 10}
                      y={y - 10}
                      className={`procedure-details-fix-label ${selected ? "is-selected" : ""} ${
                        isFocused ? "is-focused" : "is-muted"
                      }`}
                    >
                      {point.ident}
                    </text>
                  ) : null}
                </g>
              );
            })}
          </g>
        );
      })}
    </svg>
  );
}
