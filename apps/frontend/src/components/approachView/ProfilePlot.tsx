/**
 * approachView/ProfilePlot.tsx
 * ----------------------------
 * One plot of the approach view in the runway frame: the side view (height against distance to the threshold) or the
 * top view (cross-track against distance); the tracks inside and outside the procedure's protection, the plate routes
 * with their segments and altitude constraints, the runway reference marks.
 */

import { isProcedureElementShown, type ProcedureDisplayLevel } from "../../data/procedureAnnotations";
import { useMemo } from "react";
import type { ApproachViewTrack } from "../../hooks/useApproachView";
import type { HorizontalPlateRoute, RunwayReferenceMark } from "../../utils/runwayProfileGeometry";
import { altitudeConstraintClassName, altitudeConstraintLabel } from "../../data/altitudeConstraints";
import { splitTrackByContainment } from "../../data/approachViewAnalysis";
import {
  buildSideReferenceMarks,
  collectViewDomain,
  formatProfileAxisValue,
  plotPointPath,
  referenceMarkKey,
  routeHasEstimatedVerticalGeometry,
  routeLabel,
  segmentDebugLabel,
  selectVisibleReferenceMarks,
} from "./plotKit";
import {
  type DistanceUnit,
  distanceTickStepM,
  distanceUnitLabel,
  formatDistance,
  ticksByStep,
} from "../../utils/chartDistance";

interface ProfilePlotProps {
  title: string;
  subtitle: string;
  mode: "side" | "top";
  displayLevel: ProcedureDisplayLevel;
  distanceUnit: DistanceUnit;
  tracks: ApproachViewTrack[];
  plateRoutes: HorizontalPlateRoute[];
  referenceMarks: RunwayReferenceMark[];
}

export function ProfilePlot({
  title,
  subtitle,
  mode,
  displayLevel,
  distanceUnit,
  tracks,
  plateRoutes,
  referenceMarks,
}: ProfilePlotProps) {
  const width = 760;
  const height = 340;
  const marginLeft = 60;
  const marginRight = 18;
  const marginTop = 22;
  const marginBottom = 126;
  const plotWidth = width - marginLeft - marginRight;
  const plotHeight = height - marginTop - marginBottom;
  const displayedPlateRoutes = useMemo(
    () => {
      if (mode !== "side") return plateRoutes;
      const selectedTransitions = plateRoutes.filter(
        (route) => route.branchType.toLowerCase() === "transition",
      );
      const finalVerticalRoutes = plateRoutes.filter(
        (route) =>
          route.branchType.toLowerCase() === "final" && routeHasEstimatedVerticalGeometry(route),
      );
      if (selectedTransitions.length === 0) {
        return plateRoutes.filter((route) => route.branchType.toLowerCase() === "final");
      }
      const displayedByRouteId = new Map<string, HorizontalPlateRoute>();
      [...selectedTransitions, ...finalVerticalRoutes].forEach((route) => {
        displayedByRouteId.set(route.routeId, route);
      });
      return [...displayedByRouteId.values()];
    },
    [mode, plateRoutes],
  );
  const displayedReferenceMarks = useMemo(
    () => {
      if (mode !== "side") return referenceMarks;
      return buildSideReferenceMarks(
        displayedPlateRoutes,
        referenceMarks.filter((mark) => mark.detail === "Threshold"),
      );
    },
    [displayedPlateRoutes, mode, referenceMarks],
  );
  const domain = useMemo(
    () => collectViewDomain(mode, displayedPlateRoutes, displayedReferenceMarks, tracks),
    [displayedPlateRoutes, displayedReferenceMarks, mode, tracks],
  );

  const xSpan = Math.max(1, domain.maxX - domain.minX);
  const ySpan = Math.max(1, domain.maxY - domain.minY);
  const plotClipId = `approach-view-plot-clip-${mode}`;
  const plotX = (value: number) => marginLeft + ((domain.maxX - value) / xSpan) * plotWidth;
  const plotY = (value: number) => marginTop + ((domain.maxY - value) / ySpan) * plotHeight;
  const zeroX = plotX(0);
  const zeroY = plotY(0);
  const yScale = plotHeight / ySpan;
  const xTicks = useMemo(
    () => ticksByStep(
      { min: domain.minX, max: domain.maxX },
      distanceTickStepM(domain.maxX - domain.minX, 7, distanceUnit),
    ),
    [domain.maxX, domain.minX, distanceUnit],
  );
  const visibleReferenceMarks = useMemo(
    () => selectVisibleReferenceMarks(displayedReferenceMarks, plotX),
    [displayedReferenceMarks, plotX],
  );
  const labeledReferenceMarkKeys = useMemo(
    () => new Set(visibleReferenceMarks.map(referenceMarkKey)),
    [visibleReferenceMarks],
  );
  const routeLabelReferenceMarks = useMemo(
    () =>
      visibleReferenceMarks.filter((mark) => mark.detail !== "Threshold"),
    [visibleReferenceMarks],
  );
  const plottedReferenceMarks = displayedReferenceMarks.filter(
    (mark) => mark.detail === "Threshold",
  );
  // Keep the embedded approach view aligned with the same semantic display levels as the 3D procedure layer.
  const showProtectionGeometry = isProcedureElementShown(
    "SEGMENT_ENVELOPE_PRIMARY",
    "SOURCE_BACKED",
    displayLevel,
  );
  const showFinalVerticalReferenceGeometry = isProcedureElementShown(
    "FINAL_VERTICAL_REFERENCE",
    "ESTIMATED",
    displayLevel,
  );
  const showOcsGeometry = isProcedureElementShown(
    "LNAV_VNAV_OCS",
    "ESTIMATED",
    displayLevel,
  );
  const showAltitudeConstraintGeometry = isProcedureElementShown(
    "ALTITUDE_CONSTRAINT",
    "SOURCE_BACKED",
    displayLevel,
  );
  // the masks' W OCS (read from the airport's procedure file) is a protection surface; the segment labels are debug aids
  const showWOcs = isProcedureElementShown("PRECISION_SURFACE", "SOURCE_BACKED", displayLevel);
  const showSegmentDebugLabels = displayLevel === "DEBUG";

  return (
    <section className="approach-view-plot">
      <header>
        <h4>{title}</h4>
        <p>{subtitle}</p>
      </header>

      <svg
        className="approach-view-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={title}
      >
        <defs>
          <clipPath id={plotClipId}>
            <rect x={marginLeft} y={marginTop} width={plotWidth} height={plotHeight} rx={10} />
          </clipPath>
        </defs>
        <rect
          x={marginLeft}
          y={marginTop}
          width={plotWidth}
          height={plotHeight}
          rx={10}
          className="approach-view-plot-frame"
        />

        <line
          x1={marginLeft}
          y1={marginTop + plotHeight}
          x2={marginLeft + plotWidth}
          y2={marginTop + plotHeight}
          className="approach-view-axis"
        />
        <line
          x1={marginLeft}
          y1={marginTop}
          x2={marginLeft}
          y2={marginTop + plotHeight}
          className="approach-view-axis"
        />

        {xTicks.map((tick) => {
          const tickX = plotX(tick);
          return (
            <g key={`x-tick-${mode}-${tick}`}>
              <line
                x1={tickX}
                y1={marginTop}
                x2={tickX}
                y2={marginTop + plotHeight}
                className="approach-view-grid-line"
              />
              <line
                x1={tickX}
                y1={marginTop + plotHeight}
                x2={tickX}
                y2={marginTop + plotHeight + 6}
                className="approach-view-axis"
              />
              <text
                x={tickX}
                y={marginTop + plotHeight + 22}
                textAnchor="middle"
                className="approach-view-axis-tick"
              >
                {formatDistance(tick, distanceUnit)}
              </text>
            </g>
          );
        })}

        <line
          x1={zeroX}
          y1={marginTop}
          x2={zeroX}
          y2={marginTop + plotHeight}
          className="approach-view-threshold-line"
        />
        <text x={zeroX + 6} y={marginTop + 14} className="approach-view-threshold-label">
          Threshold
        </text>

        {mode === "top" ? (
          <>
            <line
              x1={marginLeft}
              y1={zeroY}
              x2={marginLeft + plotWidth}
              y2={zeroY}
              className="approach-view-centerline"
            />
            <text x={marginLeft + 8} y={zeroY - 8} className="approach-view-centerline-label">
              Centerline y = 0
            </text>
          </>
        ) : (
          <>
            <line
              x1={marginLeft}
              y1={zeroY}
              x2={marginLeft + plotWidth}
              y2={zeroY}
              className="approach-view-ground-line"
            />
            <text x={marginLeft + 8} y={zeroY - 8} className="approach-view-centerline-label">
              Threshold elevation z = 0
            </text>
          </>
        )}

        {plottedReferenceMarks.map((mark) => {
          const markX = plotX(mark.xM);
          const markY = plotY(mode === "side" ? mark.zM : mark.yM);
          const label = `${mark.label} · ${mark.detail}`;
          const shouldLabel = labeledReferenceMarkKeys.has(referenceMarkKey(mark));
          return (
            <g key={`${mode}-mark-${referenceMarkKey(mark)}`}>
              <line
                x1={markX}
                y1={marginTop}
                x2={markX}
                y2={marginTop + plotHeight}
                className="approach-view-reference-line"
              />
              <circle
                cx={markX}
                cy={markY}
                r={4.1}
                className="approach-view-reference-point"
                data-fix-ident={mark.label}
              />
              <line
                x1={markX}
                y1={marginTop + plotHeight}
                x2={markX}
                y2={marginTop + plotHeight + 20}
                className="approach-view-reference-tick"
              />
              {shouldLabel ? (
                <text
                  x={markX + 4}
                  y={marginTop + plotHeight + 56}
                  transform={`rotate(-28 ${markX + 4} ${marginTop + plotHeight + 56})`}
                  textAnchor="start"
                  className="approach-view-reference-label"
                >
                  {label}
                </text>
              ) : null}
            </g>
          );
        })}

        {routeLabelReferenceMarks.map((mark) => {
          const markX = plotX(mark.xM);
          const label = `${mark.label} · ${mark.detail}`;
          return (
            <g key={`${mode}-route-label-${referenceMarkKey(mark)}`}>
              <line
                x1={markX}
                y1={marginTop}
                x2={markX}
                y2={marginTop + plotHeight}
                className="approach-view-reference-line"
              />
              <line
                x1={markX}
                y1={marginTop + plotHeight}
                x2={markX}
                y2={marginTop + plotHeight + 20}
                className="approach-view-reference-tick"
              />
              <text
                x={markX + 4}
                y={marginTop + plotHeight + 56}
                transform={`rotate(-28 ${markX + 4} ${marginTop + plotHeight + 56})`}
                textAnchor="start"
                className="approach-view-reference-label"
              >
                {label}
              </text>
            </g>
          );
        })}

        {displayedPlateRoutes.map((route) => {
          const d = plotPointPath(
            route.points,
            domain,
            plotWidth,
            plotHeight,
            marginLeft,
            marginTop,
            mode,
          );
          const assessmentSegments = (route.assessmentSegments ?? []).filter(
            (segment) => segment.points.length >= 2,
          );
          const bandWidth = mode === "top" ? Math.max(2, route.halfWidthM * yScale * 2) : 2;
          const labelPoint = route.points[Math.max(0, Math.floor((route.points.length - 1) / 2))];
          const labelX = labelPoint ? plotX(labelPoint.xM) : 0;
          const labelY = labelPoint ? plotY(mode === "side" ? labelPoint.zM : labelPoint.yM) : 0;
          const isTransition = route.branchType.toLowerCase() === "transition";
          return (
            <g key={`${mode}-${route.routeId}`}>
              {mode === "top" && showProtectionGeometry && assessmentSegments.length === 0 ? (
                <path
                  d={d}
                  className="approach-view-route-band"
                  clipPath={`url(#${plotClipId})`}
                  style={{ strokeWidth: bandWidth }}
                />
              ) : null}
              {mode === "top" && showProtectionGeometry
                ? assessmentSegments.map((segment, index) => {
                    const segmentPath = plotPointPath(
                      segment.points,
                      domain,
                      plotWidth,
                      plotHeight,
                      marginLeft,
                      marginTop,
                      mode,
                    );
                    return (
                      <g key={`${route.routeId}-assessment-band-${segment.segmentId}-${index}`}>
                        {segment.secondaryHalfWidthM ? (
                          <path
                            d={segmentPath}
                            className="approach-view-assessment-secondary-band"
                            clipPath={`url(#${plotClipId})`}
                            style={{
                              strokeWidth: Math.max(2, segment.secondaryHalfWidthM * yScale * 2),
                            }}
                          />
                        ) : null}
                        <path
                          d={segmentPath}
                          className="approach-view-assessment-primary-band"
                          clipPath={`url(#${plotClipId})`}
                          style={{
                            strokeWidth: Math.max(2, segment.primaryHalfWidthM * yScale * 2),
                          }}
                        />
                      </g>
                    );
                  })
                : null}
              {showOcsGeometry
                ? assessmentSegments
                    .filter((segment) => segment.lnavVnavOcs)
                    .map((segment, index) => {
                      const ocs = segment.lnavVnavOcs;
                      if (!ocs) return null;
                      const segmentPath = plotPointPath(
                        ocs.points,
                        domain,
                        plotWidth,
                        plotHeight,
                        marginLeft,
                        marginTop,
                        mode,
                      );
                      return (
                        <g key={`${route.routeId}-lnav-vnav-ocs-${segment.segmentId}-${index}`}>
                          {mode === "top" ? (
                            <>
                              {ocs.secondaryHalfWidthM ? (
                                <path
                                  d={segmentPath}
                                  className="approach-view-lnav-vnav-ocs-secondary-band"
                                  clipPath={`url(#${plotClipId})`}
                                  style={{
                                    strokeWidth: Math.max(2, ocs.secondaryHalfWidthM * yScale * 2),
                                  }}
                                />
                              ) : null}
                              <path
                                d={segmentPath}
                                className="approach-view-lnav-vnav-ocs-primary-band"
                                clipPath={`url(#${plotClipId})`}
                                style={{
                                  strokeWidth: Math.max(2, ocs.primaryHalfWidthM * yScale * 2),
                                }}
                              />
                            </>
                          ) : (
                            <path
                              d={segmentPath}
                              className="approach-view-lnav-vnav-ocs-line"
                              clipPath={`url(#${plotClipId})`}
                              data-segment-id={segment.segmentId}
                            />
                          )}
                        </g>
                      );
                    })
                : null}
              {showFinalVerticalReferenceGeometry
                ? assessmentSegments
                    .filter((segment) => segment.finalVerticalReference)
                    .map((segment, index) => {
                      const reference = segment.finalVerticalReference;
                      if (!reference) return null;
                      const referencePath = plotPointPath(
                        reference.points,
                        domain,
                        plotWidth,
                        plotHeight,
                        marginLeft,
                        marginTop,
                        mode,
                      );
                      const labelPoint =
                        reference.points[Math.max(0, Math.floor((reference.points.length - 1) / 2))];
                      const referenceLabelX = labelPoint ? plotX(labelPoint.xM) + 7 : 0;
                      const referenceLabelY = labelPoint
                        ? plotY(mode === "side" ? labelPoint.zM : labelPoint.yM) - 9
                        : 0;
                      return (
                        <g key={`${route.routeId}-final-vertical-reference-${segment.segmentId}-${index}`}>
                          {mode === "top" ? (
                            <path
                              d={referencePath}
                              className="approach-view-final-vertical-reference-band"
                              clipPath={`url(#${plotClipId})`}
                              style={{
                                strokeWidth: Math.max(2, reference.halfWidthM * yScale * 2),
                              }}
                              data-segment-id={segment.segmentId}
                            />
                          ) : null}
                          <path
                            d={referencePath}
                            className={
                              mode === "side"
                                ? "approach-view-final-vertical-reference-line"
                                : "approach-view-final-vertical-reference-plan-line"
                            }
                            clipPath={`url(#${plotClipId})`}
                            data-segment-id={segment.segmentId}
                          />
                          <text
                            x={referenceLabelX}
                            y={referenceLabelY}
                            className="approach-view-final-vertical-reference-label"
                            data-segment-id={segment.segmentId}
                          >
                            {reference.label}
                          </text>
                        </g>
                      );
                    })
                : null}
              <path
                d={d}
                className={`approach-view-route-line ${
                  isTransition ? "is-transition" : "is-final"
                }`}
              />
              {route.points.map((point, index) => (
                <circle
                  key={`${route.routeId}-point-${point.fixIdent}-${index}`}
                  cx={plotX(point.xM)}
                  cy={plotY(mode === "side" ? point.zM : point.yM)}
                  r={4.1}
                  className="approach-view-reference-point"
                  data-route-id={route.routeId}
                  data-fix-ident={point.fixIdent}
                />
              ))}
              {mode === "side" && showAltitudeConstraintGeometry
                ? route.points
                    .filter((point) => point.altitudeConstraint !== null)
                    .map((point, index) => {
                      const constraint = point.altitudeConstraint;
                      if (!constraint) return null;
                      const cx = plotX(point.xM);
                      const cy = plotY(point.zM);
                      const constraintClassName = altitudeConstraintClassName(constraint);
                      const label = altitudeConstraintLabel(point.fixIdent, constraint);
                      return (
                        <g key={`${route.routeId}-altitude-constraint-${point.fixIdent}-${index}`}>
                          <line
                            x1={cx}
                            y1={marginTop}
                            x2={cx}
                            y2={marginTop + plotHeight}
                            className={`approach-view-altitude-constraint-station-line ${constraintClassName}`}
                          />
                          <line
                            x1={cx}
                            y1={plotY(0)}
                            x2={cx}
                            y2={cy}
                            className={`approach-view-altitude-constraint-link ${constraintClassName}`}
                          />
                          <circle
                            cx={cx}
                            cy={cy}
                            r={5.2}
                            className={`approach-view-altitude-constraint-point ${constraintClassName}`}
                            data-constraint-route-id={route.routeId}
                            data-constraint-fix-ident={point.fixIdent}
                          />
                          <text
                            x={cx + 7}
                            y={cy - 7}
                            className={`approach-view-altitude-constraint-label ${constraintClassName}`}
                          >
                            {label}
                          </text>
                        </g>
                      );
                    })
                : null}
              {mode === "top" && isTransition ? (
                <text
                  x={labelX + 7}
                  y={labelY - 7}
                  className="approach-view-route-label is-transition"
                >
                  {routeLabel(route)}
                </text>
              ) : null}
              {showWOcs || showSegmentDebugLabels
                ? assessmentSegments.flatMap((segment, index) => {
                    const precisionSurfaceEntries = (showWOcs ? segment.precisionSurfaces ?? [] : []).map(
                      (surface, surfaceIndex) => {
                        const surfacePath = plotPointPath(
                          surface.points,
                          domain,
                          plotWidth,
                          plotHeight,
                          marginLeft,
                          marginTop,
                          mode,
                        );
                        const surfacePoint =
                          surface.points[Math.floor((surface.points.length - 1) / 2)];
                        return (
                          <g
                            key={`${route.routeId}-precision-surface-${segment.segmentId}-${surface.surfaceType}-${surfaceIndex}`}
                          >
                            <path
                              d={surfacePath}
                              className="approach-view-precision-surface-line"
                              clipPath={`url(#${plotClipId})`}
                              data-segment-id={segment.segmentId}
                            />
                            {surfacePoint ? (
                              <text
                                x={plotX(surfacePoint.xM) + 6}
                                y={plotY(mode === "side" ? surfacePoint.zM : surfacePoint.yM) + 12}
                                className="approach-view-precision-surface-label"
                                data-segment-id={segment.segmentId}
                              >
                                {surface.label}
                              </text>
                            ) : null}
                          </g>
                        );
                      },
                    );
                    const point = segment.points[Math.floor((segment.points.length - 1) / 2)];
                    if (!point || !showSegmentDebugLabels) return precisionSurfaceEntries;
                    const textX = plotX(point.xM) + 6;
                    const textY = plotY(mode === "side" ? point.zM : point.yM) - 10;
                    return [
                      ...precisionSurfaceEntries,
                      <text
                        key={`${route.routeId}-segment-debug-${segment.segmentId}-${index}`}
                        x={textX}
                        y={textY}
                        className="approach-view-segment-debug-label"
                        data-segment-id={segment.segmentId}
                      >
                        {segmentDebugLabel(segment, index)}
                      </text>,
                    ];
                  })
                : null}
            </g>
          );
        })}

        {tracks.map((track) => {
          const currentYValue = mode === "side" ? track.current.zM : track.current.yM;
          const cx = plotX(track.current.xM);
          const cy = plotY(currentYValue);
          // Draw the whole track, split into containment runs so each stretch carries its own
          // style: PRIMARY and SECONDARY are both CONTAINED (solid, primary brighter); only
          // OUTSIDE is dashed + dimmed. So a corner-cut reads as out-of-corridor while a
          // secondary-protection stretch is not mistaken for a containment breach.
          const runs = splitTrackByContainment(track.trail);
          return (
            <g key={`${mode}-${track.flightId}`}>
              {runs.map((run, runIndex) => {
                const outside = run.containment === "OUTSIDE";
                const primary = run.containment === "PRIMARY";
                return (
                  <path
                    key={runIndex}
                    className={`approach-view-track-run approach-view-track-run-${run.containment.toLowerCase()}`}
                    d={plotPointPath(run.points, domain, plotWidth, plotHeight, marginLeft, marginTop, mode)}
                    fill="none"
                    stroke={track.color}
                    strokeWidth={track.isSelected ? 3.2 : 2.2}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeDasharray={outside ? "6 5" : undefined}
                    opacity={
                      primary
                        ? track.isSelected ? 0.96 : 0.74
                        : outside
                          ? track.isSelected ? 0.5 : 0.34
                          : track.isSelected ? 0.82 : 0.6
                    }
                    clipPath={`url(#${plotClipId})`}
                  />
                );
              })}
              <circle
                cx={cx}
                cy={cy}
                r={track.isSelected ? 5.2 : 3.8}
                fill={track.color}
                stroke="rgba(15, 23, 42, 0.95)"
                strokeWidth={track.isSelected ? 2 : 1.4}
                clipPath={`url(#${plotClipId})`}
              />
              {track.isSelected ? (
                <text
                  x={cx + 8}
                  y={cy - 8}
                  className="approach-view-flight-label"
                  clipPath={`url(#${plotClipId})`}
                >
                  {track.name ?? track.flightId}
                </text>
              ) : null}
            </g>
          );
        })}

        <text
          x={marginLeft + plotWidth / 2}
          y={height - 12}
          textAnchor="middle"
          className="approach-view-axis-label"
        >
          x: approach distance from threshold ({distanceUnitLabel(distanceUnit)})
        </text>
        <text
          x={18}
          y={marginTop + plotHeight / 2}
          textAnchor="middle"
          transform={`rotate(-90 18 ${marginTop + plotHeight / 2})`}
          className="approach-view-axis-label"
        >
          {mode === "side"
            ? "z: height above threshold (ft)"
            : `y: lateral offset from centerline (${distanceUnitLabel(distanceUnit)})`}
        </text>

        <text x={18} y={marginTop + 10} className="approach-view-axis-tick">
          {formatProfileAxisValue(mode, domain.maxY, distanceUnit)}
        </text>
        <text x={18} y={marginTop + plotHeight} className="approach-view-axis-tick">
          {formatProfileAxisValue(mode, domain.minY, distanceUnit)}
        </text>
      </svg>
    </section>
  );
}
