/**
 * useObservedTrajectoryLayer.ts
 * -----------------------------
 * Observed-layer hook: load one bounded backend response, paint terminal
 * verdicts, and synchronise the Cesium clock.
 *
 * What this hook does:
 *   1. Loads the bounded observed response into a CzmlDataSource.
 *   2. Reads the clock interval embedded in the CZML "document" packet.
 *   3. Writes those times into viewer.clock so the timeline bar shows the
 *      correct start/end, and animation begins from the start.
 *   4. Draws every flight through the viewer's one pose (`scene/drawnTracks.ts`): its whole track a static line and its
 *      aircraft a point, both in its verdict's colour; the selected flight alone an aircraft model with its label
 *      (the user, 2026-11-03: an aircraft no one controls is a point; the selected one a model, to see which is followed).
 *   5. Returns the selected roster and compact evaluation metadata.
 *
 * Key Cesium concepts:
 *   • CzmlDataSource  — loads and drives animated entities from CZML.
 *   • viewer.clock    — the master simulation clock (a Cesium.Clock instance).
 *   • JulianDate      — Cesium's internal time representation (Julian Day Number).
 *                       Always use Cesium.JulianDate methods; never raw Date math.
 *   • viewer.timeline — the UI bar at the bottom; call `.zoomTo()` to set range.
 *
 * 📖 Tutorial: see docs/apps/frontend/04-czml-loader.md
 */

import { useEffect, useRef, useState } from "react";
import * as Cesium from "cesium";
import { useApp } from "../context/AppContext";
import { fetchJson, isMissingJsonAsset } from "../utils/fetchJson";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { TRAJECTORY_PATH_WIDTH, TRAJECTORY_THICK_PATH_WIDTH } from "../utils/trajectoryRenderModel";
import { AIRCRAFT_MODEL_URI } from "../utils/aircraftOrientation";
import { czmlPacketsById, czmlTrackIn } from "../data/czmlTrack";
import { drawTracks, pathCss, type TrackDrawing } from "../scene/drawnTracks";
import { TRAFFIC_POINT_PX } from "../scene/aircraftPoint";
import { addDataSourceHidden } from "../utils/cesiumDataSource";
import { summarizeObservedCzml, type ObservedFlightSummary } from "../utils/observedFlightSummary";
import {
  OBSERVED_FITTED_TAIL_COLORS,
  OBSERVED_FITTED_TAIL_OUTLINE_COLORS,
  OBSERVED_VERDICT_COLORS,
} from "../utils/observedVerdictColors";
import {
  NO_OBSERVED_VERDICTS,
  isObservedTrajectoryResponse,
  decodeObservedVerdicts,
  type ObservedEvaluationSummary,
  type ObservedVerdict,
  type ObservedVerdicts,
} from "../data/observedTracks";

const LAYER_NAME = "observed-trajectories";

// ── Return type ───────────────────────────────────────────────────────────────
export interface ObservedTrajectoryLayerState {
  isLoaded: boolean;
  /** IDs of all aircraft entities found in the CZML (excludes "document") */
  flightIds: string[];
  /** Per-flight duration + initial ground speed, keyed by flight id (for the flight list). */
  flightSummaries: Record<string, ObservedFlightSummary>;
  /** Non-fatal data issue that should be shown to the user. */
  warning: string | null;
  error: string | null;
  /** Terminal verdicts and counts delivered with the bounded trajectory response. */
  observedVerdicts: ObservedVerdicts;
  /** Compact observed aggregate; the full report is loaded only when Details opens. */
  observedEvaluation: ObservedEvaluationSummary | null;
}

/**
 * Load a bounded observed-trajectory response and drive the Cesium clock from it.
 *
 * Loading is keyed on `responseUrl` only. The URL already encodes airport, runway,
 * verdict, and sample limit; `visible` can hide/reveal the loaded source without a reload.
 *
 * @param responseUrl - backend URL for one runway/verdict/sample selection ("" = none)
 * @param visible - whether the layer should be shown (still gated by the Trajectories toggle)
 */
export function useObservedTrajectoryLayer(
  responseUrl: string,
  visible: boolean = true,
): ObservedTrajectoryLayerState {
  const {
    viewer,
    layers,
    autoReplay,
    selectedFlightId,
    setSelectedFlightId,
    setTrajectoryDataSource,
    thickTrajectories,
  } = useApp();
  // "Thick tracks": every line drawn wider, the drawn layer's lines rebuilt without a reload
  const lineWidthPx = thickTrajectories ? TRAJECTORY_THICK_PATH_WIDTH : null;
  const lineWidthRef = useRef<number | null>(lineWidthPx);
  const drawingRef = useRef<TrackDrawing | null>(null);
  useEffect(() => {
    if (lineWidthRef.current === lineWidthPx) return;
    lineWidthRef.current = lineWidthPx;
    drawingRef.current?.setLineWidth(lineWidthPx);
  }, [lineWidthPx]);
  // Hold a direct reference — the CZML document packet can overwrite the
  // datasource name, making getByName() unreliable for visibility sync.
  const dsRef = useRef<Cesium.CzmlDataSource | null>(null);
  const [state, setState] = useState<ObservedTrajectoryLayerState>({
    isLoaded: false,
    flightIds: [],
    flightSummaries: {},
    warning: null,
    error: null,
    observedVerdicts: NO_OBSERVED_VERDICTS,
    observedEvaluation: null,
  });

  useEffect(() => {
    if (!viewer || !responseUrl) {
      setTrajectoryDataSource(null);
      setState(emptyState());
      return;
    }

    // We need to hold a reference to the DataSource so we can clean it up.
    let dataSource: Cesium.CzmlDataSource | undefined;
    let cancelled = false;

    setState(emptyState());
    setTrajectoryDataSource(null);
    viewer.trackedEntity = undefined;
    setSelectedFlightId(null);

    // ── Step 1: Fetch once, then hand the parsed packet array to Cesium.
    // This preserves the missing-asset guard without downloading the CZML twice, and lets us read
    // the flight-list facts (duration + initial ground speed) straight off the raw packets — the
    // observed CZML carries no `availability`, so Cesium entities have none to derive duration from.
    const ds = new Cesium.CzmlDataSource(LAYER_NAME);
    let flightSummaries: Record<string, ObservedFlightSummary> = {};
    let observedVerdicts = NO_OBSERVED_VERDICTS;
    let verdictsByFlightId: ReadonlyMap<string, ObservedVerdict> | null = null;
    let packets: unknown[] = [];
    let drawing: TrackDrawing | null = null;
    let observedEvaluation: ObservedEvaluationSummary | null = null;
    fetchJson<unknown>(responseUrl)
      .then((response) => {
        if (!isObservedTrajectoryResponse(response)) {
          throw new Error(`${responseUrl} is not an observed-trajectories-v2 response`);
        }
        flightSummaries = summarizeObservedCzml(response.czml);
        const decodedVerdicts = decodeObservedVerdicts(response.verdicts);
        observedVerdicts = decodedVerdicts.summary;
        verdictsByFlightId = decodedVerdicts.byFlightId;
        observedEvaluation = response.evaluation;
        packets = response.czml;
        return ds.load(response.czml);
      })
      .then((loadedDs) => {
        if (cancelled) return;

        // ── Inside .then(ds => { ... }): ─────────────────────────────────────────

        const ids = loadedDs.entities.values
          .filter((e) => e.id !== "document")
          .map((e) => e.id);

        if (ids.length === 0) {
          const warning =
            `No trajectory entities were found in ${responseUrl}. ` +
            "The globe will stay open, but playback is disabled until CZML data is generated.";

          console.warn(`[useObservedTrajectoryLayer] ${warning}`);
          viewer.trackedEntity = undefined;
          setSelectedFlightId(null);
          setTrajectoryDataSource(null);
          setState({
            isLoaded: true,
            flightIds: [],
            flightSummaries: {},
            warning,
            error: null,
            observedVerdicts,
            observedEvaluation,
          });
          return;
        }

        const byId = czmlPacketsById(packets);
        const tracks = [];
        for (const entity of loadedDs.entities.values) {
          if (entity.id === "document") continue;
          // a response without verdicts keeps the colour its CZML wrote on the track
          let css = pathCss(entity);
          if (verdictsByFlightId !== null) {
            const verdict = verdictsByFlightId.get(entity.id) ?? "undecided";
            paintObservedEntity(entity, verdict);
            css = OBSERVED_VERDICT_COLORS[verdict];
          }
          entity.model = undefined;                   // the selected flight's alone (the render effect)
          tracks.push({ entity, ...czmlTrackIn(byId, entity.id), point: { css, px: TRAFFIC_POINT_PX },
            line: { css, widthPx: TRAJECTORY_PATH_WIDTH } });
        }

        dataSource = loadedDs;
        dsRef.current = loadedDs;
        // Add hidden: the render-model pass below configures every selected entity before the
        // visibility-sync effect reveals the source, preventing a one-frame unstyled flash.
        addDataSourceHidden(viewer, loadedDs);
        drawing = drawTracks(viewer, loadedDs, tracks, lineWidthRef.current);
        drawingRef.current = drawing;
        setTrajectoryDataSource(loadedDs);

        let warning: string | null = null;
        if (loadedDs.clock) {
          const startTime = loadedDs.clock.startTime.clone();
          const stopTime = loadedDs.clock.stopTime.clone();

          if (Cesium.JulianDate.lessThan(startTime, stopTime)) {
            viewer.clock.startTime = startTime;
            viewer.clock.stopTime = stopTime;
            viewer.clock.currentTime = startTime.clone();
            viewer.clock.clockRange = autoReplay
              ? Cesium.ClockRange.LOOP_STOP
              : Cesium.ClockRange.CLAMPED;
            viewer.clock.multiplier = 60;
            viewer.clock.shouldAnimate = true;
            viewer.timeline?.zoomTo(viewer.clock.startTime, viewer.clock.stopTime);
          } else {
            warning =
              `The CZML clock interval in ${responseUrl} has no duration. ` +
              "Trajectory entities were loaded, but playback timing was not changed.";
            console.warn(`[useObservedTrajectoryLayer] ${warning}`);
          }
        }

        // Keep camera fixed at the airport by default; tracking starts only
        // when the user clicks a flight row in FlightTable.
        viewer.trackedEntity = undefined;
        setSelectedFlightId(null);

        setState({
          isLoaded: true,
          flightIds: ids,
          flightSummaries,
          warning,
          error: null,
          observedVerdicts,
          observedEvaluation,
        });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (isMissingJsonAsset(err)) {
          const warning =
            `${responseUrl} was not found. ` +
            "The globe will stay open, but playback is disabled until CZML data is generated.";
          console.warn(`[useObservedTrajectoryLayer] ${warning}`);
          viewer.trackedEntity = undefined;
          setSelectedFlightId(null);
          setTrajectoryDataSource(null);
          setState({
            ...emptyState(),
            isLoaded: true,
            warning,
          });
          return;
        }

        const message = err instanceof Error ? err.message : String(err);
        setTrajectoryDataSource(null);
        setState({ ...emptyState(), error: message });
      });

    // ── Cleanup ───────────────────────────────────────────────────────────────
    return () => {
      cancelled = true;
      dsRef.current = null;
      setTrajectoryDataSource(null);
      drawing?.destroy();
      if (drawingRef.current === drawing) drawingRef.current = null;
      if (dataSource && isCesiumViewerUsable(viewer)) {
        viewer.dataSources.remove(dataSource, true);
        viewer.trackedEntity = undefined;
      }
    };
  }, [viewer, responseUrl, setSelectedFlightId, setTrajectoryDataSource]);

  // ── Sync visibility (toggles the loaded layer's show WITHOUT reloading) ──────
  useEffect(() => {
    if (dsRef.current) dsRef.current.show = visible && layers.trajectories;
  }, [visible, layers.trajectories, state.isLoaded]);

  // ── The selected flight: an aircraft model and its label ────────────────────
  // Every other flight is its point and line (`drawTracks`); labels at scale are the single biggest Cesium cost, so the
  // selected flight's alone shows. Re-runs on selection change so the tracked aircraft always shows its model + label.
  useEffect(() => {
    const ds = dsRef.current;
    if (!ds || !state.isLoaded || !visible) return;
    for (const entity of ds.entities.values) {
      if (entity.id === "document") continue;
      entity.show = true;
      const selected = entity.id === selectedFlightId;
      if (selected !== (entity.model !== undefined)) {
        entity.model = selected ? new Cesium.ModelGraphics({
          uri: AIRCRAFT_MODEL_URI, scale: 3.0, minimumPixelSize: 32, maximumScale: 20_000, runAnimations: false,
        }) : undefined;
      }
      if (entity.label) {
        entity.label.show = new Cesium.ConstantProperty(selected);
      }
    }
  }, [
    visible,
    state.isLoaded,
    state.flightIds,
    selectedFlightId,
  ]);
  return state;
}

function emptyState(): ObservedTrajectoryLayerState {
  return {
    isLoaded: false,
    flightIds: [],
    flightSummaries: {},
    warning: null,
    error: null,
    observedVerdicts: NO_OBSERVED_VERDICTS,
    observedEvaluation: null,
  };
}

/** The verdict's colours on what the CZML draws beside the track (its point and line are `drawTracks`'). */
function paintObservedEntity(entity: Cesium.Entity, verdict: ObservedVerdict): void {
  const color = Cesium.Color.fromCssColorString(OBSERVED_VERDICT_COLORS[verdict]);
  if (entity.polyline) {
    entity.polyline.material = new Cesium.ColorMaterialProperty(color);
  }
  if (entity.polylineVolume) {
    const fittedColor = Cesium.Color.fromCssColorString(OBSERVED_FITTED_TAIL_COLORS[verdict]);
    const fittedOutlineColor = Cesium.Color.fromCssColorString(
      OBSERVED_FITTED_TAIL_OUTLINE_COLORS[verdict],
    );
    entity.polylineVolume.material = new Cesium.ColorMaterialProperty(fittedColor);
    entity.polylineVolume.outlineColor = new Cesium.ConstantProperty(fittedOutlineColor);
  }
}
