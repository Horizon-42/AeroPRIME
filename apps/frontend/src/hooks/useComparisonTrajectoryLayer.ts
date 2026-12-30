/**
 * Comparison trajectory layer.
 *
 * The comparison index is the sole sampling authority. Once it selects a roster,
 * this hook asks the backend for those exact observed flight keys and loads only the
 * result CZML files needed by the same groups. References and results therefore cannot
 * drift apart through independent sampling.
 *
 * Its source is a published category (Evaluate, `comparisonSource`).
 */

import { useEffect, useRef, useState } from "react";
import * as Cesium from "cesium";
import { useApp, type ComparisonKind } from "../context/AppContext";
import { isComparisonIndex, type ComparisonGroup } from "../data/airportData";
import {
  isObservedTrajectoryResponse,
  observedReferenceTracksUrl,
  type ObservedTrajectoryResponse,
} from "../data/observedTracks";
import { AEROVIZ_BACKEND_URL } from "../pilot/pilotClient";
import { addDataSourceHidden } from "../utils/cesiumDataSource";
import { fetchJson, isMissingJsonAsset } from "../utils/fetchJson";
import { fetchComparisonIndex, fetchComparisonPackets } from "../data/comparisonFetch";
import {
  comparisonSourceKey,
  comparisonSourceOf,
} from "../utils/comparisonSource";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import {
  summarizeObservedCzml,
  type ObservedFlightSummary,
} from "../utils/observedFlightSummary";
import { OBSERVED_VERDICT_COLORS } from "../utils/observedVerdictColors";
import { PREDICTION_OTHER_RUNWAY_COLOR } from "../utils/trajectoryRenderModel";
import {
  LOSS_AFTER_COLOR,
  LOSS_SCENE_OTHER_PASS_COLOR,
  LOSS_SCENE_REFERENCE_COLOR,
  isLossScene,
  lossTimesByGroup,
  referenceLossTimesByGroup,
} from "../utils/comparisonLoss";
import { comparisonSampleRng, selectComparisonGroups } from "../utils/sampleTrajectories";
import {
  COMPARISON_KIND_ALPHA,
  COMPARISON_KIND_COLORS,
  DEFAULT_MODEL_BUDGET,
  TRAJECTORY_PATH_WIDTH,
  TRAJECTORY_THICK_PATH_WIDTH,
  planTrajectoryModels,
} from "../utils/trajectoryRenderModel";
import { TRAFFIC_POINT_PX } from "../scene/aircraftPoint";
import { drawTracks, pathCss, type TrackDrawing } from "../scene/drawnTracks";
import { czmlPacketsById, czmlTrackIn } from "../data/czmlTrack";

type ComparisonStatus = ComparisonGroup["status"];

const COMPARISON_KIND_PREFIXES: ReadonlyArray<readonly [string, ComparisonKind]> = [
  ["opt-", "optimizer"],
  ["sim-", "simulator"],
  ["look-", "lookback"],
  ["pred-", "predicted"],
];

export interface ComparisonTrajectoryLayerState {
  isLoaded: boolean;
  flightIds: string[];
  flightSummaries: Record<string, ObservedFlightSummary>;
  warning: string | null;
  error: string | null;
}

function emptyState(): ComparisonTrajectoryLayerState {
  return {
    isLoaded: false,
    flightIds: [],
    flightSummaries: {},
    warning: null,
    error: null,
  };
}

/** The entity id prefix encodes its result kind. */
export function kindOfEntityId(id: string): ComparisonKind {
  for (const [prefix, kind] of COMPARISON_KIND_PREFIXES) {
    if (id.startsWith(prefix)) return kind;
  }
  return "simulator";
}

function groupOfEntityId(id: string): string | null {
  for (const [prefix] of COMPARISON_KIND_PREFIXES) {
    if (id.startsWith(prefix)) return id.slice(prefix.length);
  }
  return null;
}

function cssColor(css: string, alpha: number): Cesium.Color {
  return Cesium.Color.fromCssColorString(css).withAlpha(alpha);
}

function comparisonKindColor(kind: ComparisonKind): Cesium.Color {
  return cssColor(COMPARISON_KIND_COLORS[kind], COMPARISON_KIND_ALPHA[kind]);
}

/**
 * The terminal-verdict colour for a prediction group, at the caller's alpha.
 *
 * Both halves of a forecast — the predictor input window (`look-`) and the forecast itself
 * (`pred-`) — take this colour, so the pair reads as one track whose hue is its verdict. The
 * alpha is what separates them, which is why it is a parameter rather than a constant.
 * In a loss scene (`utils/comparisonLoss.ts`) a pass that answered for no loss is light green.
 */
function predictionOutcomeColor(
  status: ComparisonStatus | undefined,
  alpha: number,
  passOfAnother: boolean,
): Cesium.Color | null {
  if (status === "solved") {
    return cssColor(passOfAnother ? LOSS_SCENE_OTHER_PASS_COLOR : OBSERVED_VERDICT_COLORS.pass, alpha);
  }
  if (status === "otherRunway") {
    return cssColor(PREDICTION_OTHER_RUNWAY_COLOR, alpha);
  }
  if (status === "offTarget" || status === "failed") {
    return cssColor(OBSERVED_VERDICT_COLORS.fail, alpha);
  }
  if (status === "indeterminate") {
    return cssColor(OBSERVED_VERDICT_COLORS.undecided, alpha);
  }
  return null;
}

function entityStatus(
  entity: Cesium.Entity,
  statusByGroup?: ReadonlyMap<string, ComparisonStatus>,
): ComparisonStatus | undefined {
  const group = groupOfEntityId(entity.id);
  const indexed = group ? statusByGroup?.get(group) : undefined;
  if (indexed) return indexed;
  const raw = entity.properties?.status?.getValue(Cesium.JulianDate.now());
  return raw === "solved" || raw === "offTarget" || raw === "indeterminate" || raw === "failed" ||
    raw === "otherRunway"
    ? raw
    : undefined;
}

/**
 * Apply the result render policy. Prediction paths carry their terminal outcome:
 * pass is green, fail is red, and indeterminate is gray. Predictor input takes the SAME
 * outcome colour as the forecast it feeds, only faded (`COMPARISON_KIND_ALPHA.lookback`):
 * an input window in an unrelated hue reads as a third kind of result rather than as the
 * first half of the track it belongs to. Groups with no terminal verdict fall back to the
 * shared purple, still faded on the input half.
 */
export function applyComparisonRenderModel(
  entity: Cesium.Entity,
  shownEntityIds: Set<string>,
  statusByGroup?: ReadonlyMap<string, ComparisonStatus>,
  lossTimes: ReadonlyMap<string, number> = new Map(),
  lossScene = lossTimes.size > 0,
): void {
  if (entity.id === "document") return;
  const kind = kindOfEntityId(entity.id);
  const status = entityStatus(entity, statusByGroup);
  const group = groupOfEntityId(entity.id);
  // a loss scene (`utils/comparisonLoss.ts`, the whole index's): a commanded aircraft that answered for no loss
  const passOfAnother = lossScene && group !== null && !lossTimes.has(group);

  if (entity.path) {
    entity.path.width = new Cesium.ConstantProperty(TRAJECTORY_PATH_WIDTH);
    const predictionColor =
      kind === "predicted" || kind === "lookback"
        ? predictionOutcomeColor(status, COMPARISON_KIND_ALPHA[kind], passOfAnother)
        : null;
    // Optimizer replay CZML deliberately bakes yellow into an off-target result.
    // Every other path is painted from the frontend's single colour contract.
    const keepBakedOptimizerFailure =
      status === "offTarget" && (kind === "optimizer" || kind === "simulator");
    if (!keepBakedOptimizerFailure) {
      const color = predictionColor ?? comparisonKindColor(kind);
      entity.path.material = new Cesium.ColorMaterialProperty(color);
      if (entity.label) entity.label.fillColor = new Cesium.ConstantProperty(color);
    }
  }
  if (entity.label) entity.label.show = new Cesium.ConstantProperty(false);

  if (kind === "lookback") return;                  // a line alone (`drawComparisonSource`)
  if (!shownEntityIds.has(entity.id)) return;
  if (entity.model) {
    entity.model.runAnimations = new Cesium.ConstantProperty(false);
    return;
  }
  if (!entity.position) return;
  // oriented by the track's pose (`drawComparisonSource`); its point is drawn only while it has no model
  entity.model = new Cesium.ModelGraphics({
    uri: "/models/aircraft.glb",
    scale: 3,
    minimumPixelSize: 32,
    runAnimations: false,
  });
}

/** Apply the one reference contract: exact observed trajectory, white — grey in a loss scene (`utils/comparisonLoss.ts`). */
export function applyComparisonReferenceRenderModel(
  entity: Cesium.Entity,
  modelIds: ReadonlySet<string>,
  lossScene = false,
): void {
  if (entity.id === "document") return;
  const color = lossScene
    ? cssColor(LOSS_SCENE_REFERENCE_COLOR, COMPARISON_KIND_ALPHA.reference)
    : comparisonKindColor("reference");
  if (entity.path) {
    entity.path.width = new Cesium.ConstantProperty(TRAJECTORY_PATH_WIDTH);
    entity.path.material = new Cesium.ColorMaterialProperty(color);
  }
  if (entity.label) {
    entity.label.fillColor = new Cesium.ConstantProperty(color);
    entity.label.show = new Cesium.ConstantProperty(false);
  }
  if (entity.model) {
    entity.model.show = new Cesium.ConstantProperty(modelIds.has(entity.id));
    entity.model.runAnimations = new Cesium.ConstantProperty(false);
  }
}

/**
 * ``source``'s tracks drawn through the viewer's one pose (`scene/drawnTracks.ts`): ``packets`` are the CZML it was
 * loaded from (each entity's track is its packet's); each line in the colour the render contract put on its path, its
 * point the same colour opaque — a forecast's input window has none. A track of a group in ``lossTimes`` (s on the
 * group's clock, its packets' too; a result by its group, a reference by its id, the group's key) is red from its loss of
 * separation on, at its line's alpha (`utils/comparisonLoss.ts`).
 * Every line ``lineWidthPx`` wide, or `TRAJECTORY_PATH_WIDTH` (null).
 */
export function drawComparisonSource(viewer: Cesium.Viewer, source: Cesium.DataSource, packets: unknown[],
  lossTimes: ReadonlyMap<string, number> = new Map(), lineWidthPx: number | null = null): TrackDrawing {
  const byId = czmlPacketsById(packets);
  const tracks = [];
  for (const entity of source.entities.values) {
    if (entity.id === "document") continue;
    const css = pathCss(entity);
    const lostS = lossTimes.get(groupOfEntityId(entity.id) ?? entity.id);
    const alpha = Cesium.Color.fromCssColorString(css).alpha;
    tracks.push({
      entity, ...czmlTrackIn(byId, entity.id),
      point: kindOfEntityId(entity.id) === "lookback" ? null
        : { css: Cesium.Color.fromCssColorString(css).withAlpha(1).toCssColorString(), px: TRAFFIC_POINT_PX },
      line: {
        css, widthPx: TRAJECTORY_PATH_WIDTH,
        ...(lostS === undefined ? {} : { after: { fromS: lostS, css: cssColor(LOSS_AFTER_COLOR, alpha).toCssColorString() } }),
      },
    });
  }
  return drawTracks(viewer, source, tracks, lineWidthPx);
}

/**
 * The backend's arrival window for these flight keys. A comparison group is drawn from records anchored
 * at terminal-ring entry, and a full-track answer to the same request has a different time origin that
 * nothing downstream can tell — it just renders the group kilometres ahead of its own reference — so
 * anything but the arrival window is refused here rather than drawn as a silently wrong overlay.
 */
async function fetchArrivalWindow(
  airport: string,
  flightKeys: string[],
): Promise<ObservedTrajectoryResponse> {
  const url = observedReferenceTracksUrl({ backendUrl: AEROVIZ_BACKEND_URL, airport, flightKeys });
  const response = await fetchJson<unknown>(url);
  if (!isObservedTrajectoryResponse(response)) {
    throw new Error(`${url} is not an observed-trajectories-v2 response`);
  }
  if (response.trackWindow !== "arrival") {
    throw new Error(
      `${url} returned the "${response.trackWindow}" track window; ` +
        "the comparison reference requires the arrival window",
    );
  }
  return response;
}

/** Prefixes that mark a result entity (exact references use their bare flight key). */
export function isComparisonEntity(entity: Cesium.Entity | undefined): entity is Cesium.Entity {
  const id = entity?.id;
  return typeof id === "string" && COMPARISON_KIND_PREFIXES.some(([prefix]) => id.startsWith(prefix));
}

type ClockBounds = { start: Cesium.JulianDate | null; stop: Cesium.JulianDate | null };

function includeSpan(start: Cesium.JulianDate, stop: Cesium.JulianDate, bounds: ClockBounds): void {
  if (!bounds.start || Cesium.JulianDate.lessThan(start, bounds.start)) {
    bounds.start = start.clone();
  }
  if (!bounds.stop || Cesium.JulianDate.greaterThan(stop, bounds.stop)) {
    bounds.stop = stop.clone();
  }
}

function includeClock(
  clock: Cesium.DataSourceClock | undefined,
  bounds: ClockBounds,
): void {
  if (clock) includeSpan(clock.startTime, clock.stopTime, bounds);
}

/** Put the viewer's clock on `start .. stop`, at `start`, playing. */
function setViewerClock(viewer: Cesium.Viewer, start: Cesium.JulianDate, stop: Cesium.JulianDate): void {
  if (!Cesium.JulianDate.lessThan(start, stop)) return;
  viewer.clock.startTime = start;
  viewer.clock.stopTime = stop;
  viewer.clock.currentTime = start.clone();
  viewer.clock.multiplier = 60;
  viewer.clock.shouldAnimate = true;
  viewer.timeline?.zoomTo(start, stop);
}

export function useComparisonTrajectoryLayer(): ComparisonTrajectoryLayerState {
  const {
    viewer,
    layers,
    mode,
    trajectoryComparison,
    trajectoryComparisonCategory,
    trajectoryComparisonKinds,
    activeAirportCode,
    selectedRunway,
    trajectorySampleCount,
    thickTrajectories,
    setSelectedFlightId,
    setTrajectoryDataSource,
  } = useApp();
  // "Thick tracks": every line drawn wider, the drawn layers' lines rebuilt without a reload
  const lineWidthPx = thickTrajectories ? TRAJECTORY_THICK_PATH_WIDTH : null;
  const lineWidthRef = useRef<number | null>(lineWidthPx);
  const drawingsRef = useRef<ReadonlyMap<Cesium.DataSource, TrackDrawing>>(new Map());
  useEffect(() => {
    if (lineWidthRef.current === lineWidthPx) return;
    lineWidthRef.current = lineWidthPx;
    for (const drawing of drawingsRef.current.values()) drawing.setLineWidth(lineWidthPx);
  }, [lineWidthPx]);
  const source = comparisonSourceOf({
    mode,
    trajectoryComparison,
    trajectoryComparisonCategory,
    activeAirportCode,
  });
  const sourceKey = source === null ? null : comparisonSourceKey(source);
  const enabled = !!viewer && source !== null;
  const visible = enabled && layers.trajectories;

  const resultSourcesRef = useRef<Cesium.CzmlDataSource[]>([]);
  const referenceSourceRef = useRef<Cesium.CzmlDataSource | null>(null);
  const shownResultIdsRef = useRef<Set<string>>(new Set());
  const referenceIdsRef = useRef<Set<string>>(new Set());
  const [loadVersion, setLoadVersion] = useState(0);
  const [state, setState] = useState<ComparisonTrajectoryLayerState>(emptyState);
  // The runway selector and the sample count choose WHICH groups of a published index are drawn, so a change reloads.
  useEffect(() => {
    if (!viewer || !enabled || source === null || sourceKey === null) {
      setState(emptyState());
      return;
    }
    const loadSource = source;
    const airportCode = loadSource.airportCode;
    let cancelled = false;
    const abort = new AbortController();          // the result files still downloading when the load is left
    const added: Cesium.CzmlDataSource[] = [];
    const drawings = new Map<Cesium.DataSource, TrackDrawing>();
    drawingsRef.current = drawings;
    let lossTimes: ReadonlyMap<string, number> = new Map();     // the index's, once read
    let referenceLossTimes: ReadonlyMap<string, number> = new Map();
    let lossScene = false;
    /** ``source`` on the viewer, hidden until the visibility effect shows it, its tracks drawn from ``packets``, red
     *  from ``times`` (by group). */
    const addDrawn = (source: Cesium.CzmlDataSource, packets: unknown[], times: ReadonlyMap<string, number> = lossTimes) => {
      addDataSourceHidden(viewer, source);
      added.push(source);
      drawings.set(source, drawComparisonSource(viewer, source, packets, times, lineWidthRef.current));
    };

    setState(emptyState());
    setTrajectoryDataSource(null);
    setSelectedFlightId(null);
    viewer.trackedEntity = undefined;

    (async () => {
      try {
        const rawIndex = await fetchComparisonIndex(loadSource.airportCode, loadSource.categoryDir);
        if (!isComparisonIndex(rawIndex)) {
          throw new Error(`${airportCode}/${sourceKey} comparison index is invalid`);
        }
        if (cancelled) return;
        // the whole index's, as the legend's: a loss scene whatever groups are drawn (`utils/comparisonLoss.ts`)
        lossTimes = lossTimesByGroup(rawIndex.groups);
        referenceLossTimes = referenceLossTimesByGroup(rawIndex.groups);
        lossScene = isLossScene(rawIndex.groups);

        const selection = selectComparisonGroups(rawIndex, selectedRunway, trajectorySampleCount,
          comparisonSampleRng(loadSource.airportCode, loadSource.categoryDir, selectedRunway));
        if (selection.groups.length === 0) {
          setState({
            ...emptyState(),
            isLoaded: true,
            warning: "No comparison trajectories match the current runway.",
          });
          return;
        }

        const flightKeys = selection.groups.map((group) => group.group);
        // The result files' packets are asked at once with the references (neither waits for the other); each one's
        // failure is its file's, counted below.
        const packetRequests = selection.files.map((file) => {
          const ids = selection.groups.filter((group) => group.czml === file).flatMap((group) => group.entities);
          return fetchComparisonPackets(loadSource, file, ids, abort.signal).then(
            (czml) => ({ file, czml, error: null }),
            (error: unknown) => ({ file, czml: null, error }),
          );
        });
        const referenceResponse = await fetchArrivalWindow(airportCode, flightKeys);
        const referenceCzml = referenceResponse.czml;
        const referenceSource = await new Cesium.CzmlDataSource(
          `comparison-reference-${sourceKey}`,
        ).load(referenceCzml);
        if (cancelled || !isCesiumViewerUsable(viewer)) return;

        const referenceIds = referenceSource.entities.values
          .filter((entity) => entity.id !== "document")
          .map((entity) => entity.id);
        const modelIds = planTrajectoryModels(referenceIds, null, DEFAULT_MODEL_BUDGET).modelIds;
        const bounds: ClockBounds = { start: null, stop: null };
        for (const entity of referenceSource.entities.values) {
          applyComparisonReferenceRenderModel(entity, modelIds, lossScene);
        }
        addDrawn(referenceSource, referenceCzml, referenceLossTimes);

        // The backend's document clock is the references' (0 .. the longest).
        includeClock(referenceSource.clock, bounds);
        const statusByGroup = new Map(
          selection.groups.map((group) => [group.group, group.status]),
        );
        const resultSources: Cesium.CzmlDataSource[] = [];
        const failedFiles: string[] = [];

        // Every file at once, each only the drawn groups' packets (`fetchComparisonPackets`).
        const files = await Promise.all(packetRequests.map(async (pending) => {
          const { file, czml, error: fetchError } = await pending;
          try {
            if (czml === null) throw fetchError;
            const loaded = await new Cesium.CzmlDataSource(`comparison-${sourceKey}-${file}`).load(czml);
            return { file, czml, loaded };
          } catch (error) {
            if (!cancelled && !isMissingJsonAsset(error)) {
              console.warn(`[comparison] failed to load ${file}`, error);
            }
            return { file, czml: null, loaded: null };
          }
        }));
        if (cancelled || !isCesiumViewerUsable(viewer)) return;
        for (const { file, czml, loaded } of files) {
          if (loaded === null) {
            failedFiles.push(file);
            continue;
          }
          for (const entity of loaded.entities.values) {
            applyComparisonRenderModel(entity, selection.shownEntityIds, statusByGroup, lossTimes, lossScene);
          }
          addDrawn(loaded, czml);
          resultSources.push(loaded);
          includeClock(loaded.clock, bounds);
        }

        referenceSourceRef.current = referenceSource;
        resultSourcesRef.current = resultSources;
        shownResultIdsRef.current = selection.shownEntityIds;
        referenceIdsRef.current = new Set(referenceIds);

        const loadWarning = failedFiles.length > 0
          ? `${failedFiles.length} comparison trajectory file(s) could not be loaded.`
          : null;
        setTrajectoryDataSource(referenceSource);
        setState({
          isLoaded: true,
          flightIds: referenceIds,
          flightSummaries: summarizeObservedCzml(referenceResponse.czml),
          warning: loadWarning,
          error: null,
        });
        setLoadVersion((version) => version + 1);

        if (bounds.start && bounds.stop) setViewerClock(viewer, bounds.start, bounds.stop);
      } catch (error) {
        if (cancelled) return;
        const message = error instanceof Error ? error.message : String(error);
        setState({ ...emptyState(), isLoaded: true, error: message });
        setTrajectoryDataSource(null);
      }
    })();

    return () => {
      cancelled = true;
      abort.abort();
      for (const drawing of drawings.values()) drawing.destroy();
      if (isCesiumViewerUsable(viewer)) {
        for (const source of added) viewer.dataSources.remove(source, true);
        viewer.trackedEntity = undefined;
      }
      resultSourcesRef.current = [];
      referenceSourceRef.current = null;
      shownResultIdsRef.current = new Set();
      referenceIdsRef.current = new Set();
      setTrajectoryDataSource(null);
    };
  }, [
    viewer,
    enabled,
    activeAirportCode,
    sourceKey,
    selectedRunway,
    trajectorySampleCount,
    setSelectedFlightId,
    setTrajectoryDataSource,
  ]);

  useEffect(() => {
    const referenceSource = referenceSourceRef.current;
    if (referenceSource) {
      referenceSource.show = visible && trajectoryComparisonKinds.reference;
    }
    for (const source of resultSourcesRef.current) {
      source.show = visible;
      for (const entity of source.entities.values) {
        if (entity.id === "document") continue;
        entity.show =
          shownResultIdsRef.current.has(entity.id) &&
          trajectoryComparisonKinds[kindOfEntityId(entity.id)];
      }
    }
  }, [visible, loadVersion, trajectoryComparisonKinds]);

  useEffect(() => {
    if (!viewer || !visible) return;
    const handler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
    const labelled = new Set<Cesium.Entity>();
    let hovered: Cesium.Entity | null = null;
    let pinned: Cesium.Entity | null = null;

    const setLabelShown = (entity: Cesium.Entity, show: boolean) => {
      if (entity.label) entity.label.show = new Cesium.ConstantProperty(show);
    };
    const refresh = () => {
      const desired = new Set<Cesium.Entity>();
      if (hovered) desired.add(hovered);
      if (pinned) desired.add(pinned);
      for (const entity of labelled) if (!desired.has(entity)) setLabelShown(entity, false);
      for (const entity of desired) if (!labelled.has(entity)) setLabelShown(entity, true);
      labelled.clear();
      desired.forEach((entity) => labelled.add(entity));
    };
    const pickComparison = (position: Cesium.Cartesian2): Cesium.Entity | null => {
      const picked = viewer.scene.pick(position);
      const entity = picked && picked.id;
      return isComparisonEntity(entity) ||
        (entity instanceof Cesium.Entity &&
          referenceIdsRef.current.has(entity.id))
        ? entity
        : null;
    };

    handler.setInputAction((movement: { endPosition: Cesium.Cartesian2 }) => {
      hovered = pickComparison(movement.endPosition);
      refresh();
    }, Cesium.ScreenSpaceEventType.MOUSE_MOVE);
    handler.setInputAction((movement: { position: Cesium.Cartesian2 }) => {
      const clicked = pickComparison(movement.position);
      pinned = clicked === pinned ? null : clicked;
      refresh();
    }, Cesium.ScreenSpaceEventType.LEFT_CLICK);

    return () => {
      handler.destroy();
      for (const entity of labelled) setLabelShown(entity, false);
    };
  }, [viewer, visible, loadVersion]);

  return state;
}
