import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useApp } from "../context/AppContext";
import {
  fetchRunwayThresholdTargets,
  type RunwayThresholdTarget,
} from "../data/runwayThresholdTargets";
import {
  fetchRnavInitialFixCandidates,
  type RnavInitialFixCandidate,
} from "../data/rnavInitialFixCandidates";
import { usePilotAircraft } from "../hooks/usePilotAircraft";
import { useLiveFlight } from "../pilot/useLiveFlight";
import PilotFlightHistory from "./PilotFlightHistory";
import TrackVisibilityList, { toggledKeys } from "./TrackVisibilityList";
import { useDynamicsComparisonPlayback } from "../hooks/useDynamicsComparisonPlayback";
import DynamicsComparisonCharts from "./DynamicsComparisonCharts";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import PilotInitialStateOverlay, {
  EnglishNumberInput,
  formatCoord,
  formatNumberInputValue,
  type PilotInitialEditableKey,
} from "./PilotInitialStateOverlay";
import PilotRealtimeStatePanel from "./PilotRealtimeStatePanel";
import PilotAircraftCard, { thousands } from "./PilotAircraftCard";
import PilotWindCard from "./PilotWindCard";
import { useFlyWind, usePublishFlyWind } from "../wind/useFlyWind";
import {
  usePilotInitialPlacement,
  type PilotInitialPlacementPosition,
} from "../hooks/usePilotInitialPlacement";
import {
  fetchFlyCatalog,
  type FlyCatalog,
  type PilotAircraftConfig,
  type PilotAircraftType,
  type PilotCommand,
  type PilotLimits,
  type PilotResetState,
  type PilotSnapshot,
} from "../pilot/pilotClient";
import { knotsToMetresPerSecond } from "../utils/procedureGeoMath";
import { wrapDegrees360 } from "../utils/procedureGeoMath";
import type { TrajectorySample } from "../pilot/trajectorySample";
import {
  runDynamicsComparison,
  averageDynamicsComparisonHistory,
  clearDynamicsComparisonHistory,
  fetchDynamicsComparisonHistoryCount,
  type DynamicsComparisonAverage,
  type DynamicsComparisonDeltas,
  type DynamicsComparisonResult,
} from "../pilot/dynamicsComparisonClient";
import { shownHeadingDeg } from "../utils/aircraftOrientation";
import { bareRunwayIdent } from "../utils/runwayIdent";
import { countText } from "../utils/countText";

// A level 45° turn (n = 1/cos 45°) at 30 % thrust: the demo the panel opens with.
const DEFAULT_BANK_DEG = 45;
const DEFAULT_LOAD_FACTOR = 1.414214;
const DEFAULT_THRUST_FRACTION = 0.3;
const DEFAULT_CONTROLS: PilotCommand = makeDefaultControls();
const EMPTY_AIRCRAFT: PilotAircraftConfig[] = [];
const DEFAULT_INTEGRATOR_DT_S = 0.2;
const MAX_TRAIL_POINTS = 360;
const DEFAULT_COMPARISON_DURATION_S = 240;
const DEFAULT_COMPARISON_DT_S = 0.1;
/** Stable empty-samples reference so the playback hook deps don't churn. */
const EMPTY_SAMPLES: TrajectorySample[] = [];
/** The pilot's commands step by these (buttons; the keys step a smaller amount). */
const COMMAND_STEP: Record<keyof PilotCommand, number> = { thrustFraction: 0.02, bankDeg: 5, loadFactor: 0.05 };
const KEY_STEP: Record<keyof PilotCommand, number> = { thrustFraction: 0.01, bankDeg: 3, loadFactor: 0.05 };
interface PlacementBackup {
  initialState: PilotResetState;
  isInitialPreviewVisible: boolean;
}

interface PilotPanelProps {
  /**
   * The panel stays mounted but out of sight, its scene off (no playback on the clock, no live-state readout): the
   * other tasks show their own panels, and a task switch must not lose what was set up here. Showing it again releases
   * the playbacks, as any task switch does.
   */
  hidden?: boolean;
}

export default function PilotPanel({ hidden = false }: PilotPanelProps) {
  const {
    activeAirportCode,
    airport,
    viewer,
    setPilotTransport,
  } = useApp();
  const [isInitialEditorOpen, setIsInitialEditorOpen] = useState(false);
  const [isPlacingInitialPosition, setIsPlacingInitialPosition] = useState(false);
  const [isInitialPreviewVisible, setIsInitialPreviewVisible] = useState(false);
  const [isFollowing, setIsFollowing] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Why the aircraft catalog did not load: held apart from `error`, which every action clears, so it stays on screen
  // for as long as there is no aircraft — in the very modes whose target reads "— (no aircraft)".
  const [catalogError, setCatalogError] = useState<string | null>(null);
  // the catalog is asked for once per mount, and again by the alert's Retry (the backend may come up after the page)
  const [catalogAttempt, setCatalogAttempt] = useState<number>(0);
  // The offered types and the actuators' limits (one request; null until it answers).
  const [catalog, setCatalog] = useState<FlyCatalog | null>(null);
  const aircraftConfigs = catalog?.aircraft ?? EMPTY_AIRCRAFT;
  const limits: PilotLimits | null = catalog?.limits ?? null;
  const [controls, setControls] = useState<PilotCommand>(DEFAULT_CONTROLS);
  // The wind the next flight starts in (the Wind card); null while it is not known: nothing starts.
  const wind = useFlyWind(activeAirportCode);
  const windSetting = wind.setting;
  const [integratorDtS, setIntegratorDtS] = useState(DEFAULT_INTEGRATOR_DT_S);
  // The state the comparison's CZML playback samples at the clock time, apart from the live flight's (the backend sim's):
  // one is never read as the other.
  const [playbackSnapshot, setPlaybackSnapshot] = useState<PilotSnapshot | null>(null);
  const [runwayTargets, setRunwayTargets] = useState<RunwayThresholdTarget[]>([]);
  // The runway whose published RNAV fixes are offered as starts (and that guides a placement on the map).
  const [startRunwayId, setStartRunwayId] = useState("");

  // Fly's second run, the dynamics comparison: the panel's controls held fixed and the start
  // flown four ways, replayed as a multi-system CZML with a pop-up deviation chart.
  const [comparisonDurationS, setComparisonDurationS] = useState(
    DEFAULT_COMPARISON_DURATION_S,
  );
  const [comparisonDtS, setComparisonDtS] = useState(DEFAULT_COMPARISON_DT_S);
  const [comparisonResult, setComparisonResult] =
    useState<DynamicsComparisonResult | null>(null);
  const [isComparisonPlaying, setIsComparisonPlaying] = useState(false);
  const [hiddenComparisonKeys, setHiddenComparisonKeys] = useState<string[]>([]);
  // The comparison's playback is LOADED (its CZML on the clock) exactly while the panel is shown AND it has a result
  // (the playback hook loads it paused; Play animates).
  const isComparisonPlaybackActive = !hidden && comparisonResult != null;
  const live = useLiveFlight({
    controls, integratorDtS, wind: windSetting, onStep: (stepError) => setError(stepError === null ? null : toErrorMessage(stepError)),
  });
  const isFlying = live.phase === "flying";
  const trail = useMemo(() => live.poses.slice(-MAX_TRAIL_POINTS), [live.poses]);
  // The state of the run on screen: the live flight, or the loaded playback's sample.
  const snapshot = isComparisonPlaybackActive ? playbackSnapshot : live.snapshot;
  // A/C/D deviations vs the reference B at the current clock time, overlaid on
  // the Live-State readout during a comparison playback.
  const [comparisonDeltas, setComparisonDeltas] =
    useState<DynamicsComparisonDeltas | null>(null);
  const [isChartsOpen, setIsChartsOpen] = useState(false);
  // Run history (#2/#3): count of stored runs + the backend-averaged result.
  // `chartMode` selects which chart the overlay shows: this run vs the average.
  const [comparisonHistoryCount, setComparisonHistoryCount] = useState(0);
  const [averagedComparison, setAveragedComparison] =
    useState<DynamicsComparisonAverage | null>(null);
  const [chartMode, setChartMode] = useState<"run" | "average">("run");

  const placementBackupRef = useRef<PlacementBackup | null>(null);

  const [initialState, setInitialState] = useState<PilotResetState>(() =>
    makeDefaultInitialState(null, null),
  );
  // The runway's published RNAV fixes and the runway they were read for (null: none read).
  const [rnavFixes, setRnavFixes] = useState<{
    runwayIdent: string;
    candidates: RnavInitialFixCandidate[];
  } | null>(null);
  const rnavInitialFixCandidates = rnavFixes?.candidates ?? [];
  const [selectedRnavInitialFixKey, setSelectedRnavInitialFixKey] = useState("");

  const selectedAircraft = aircraftConfigs.find(
    (config) => config.code === initialState.aircraftType,
  ) ?? null;
  const selectedStartRunway = runwayTargets.find((target) => target.id === startRunwayId);
  const placementGuidance = useMemo(
    () =>
      selectedAircraft && selectedStartRunway
        ? {
            aircraft: selectedAircraft,
            runway: selectedStartRunway,
          }
        : null,
    [selectedAircraft, selectedStartRunway],
  );
  // Invalidate any computed/loaded dynamics comparison. Used whenever an input
  // feeding the comparison changes, so a stale CZML/chart never stays on screen.
  // The run's chart is drawn only beside its result, so it goes with it; the averaged
  // history chart does not depend on the panel's inputs and stays.
  const clearComparisonPlayback = useCallback(() => {
    setComparisonResult(null);
    setIsComparisonPlaying(false);
  }, []);

  // An edited start ends the live flight that was flown from another.
  const { end: endLive, clear: clearLive, hold: holdLive } = live;
  const endForInitialEdit = useCallback(() => {
    clearComparisonPlayback();
    endLive();
  }, [clearComparisonPlayback, endLive]);

  const updateInitialPosition = useCallback(
    (position: PilotInitialPlacementPosition) => {
      // Keeps the RNAV IF selection: the selector names the fix the start was taken from; the start may move off it.
      setInitialState((current) => ({
        ...current,
        lon: clamp(position.lon, -180, 180),
        lat: clamp(position.lat, -90, 90),
        altM: position.altM ?? current.altM,
        headingDeg: position.headingDeg ?? current.headingDeg,
        flightPathDeg: position.flightPathDeg ?? current.flightPathDeg,
        speedMps: selectedAircraft
          ? defaultInitialSpeedMps(selectedAircraft)
          : current.speedMps,
      }));
      endForInitialEdit();
    },
    [endForInitialEdit, selectedAircraft],
  );

  const finishInitialPlacement = useCallback(() => {
    placementBackupRef.current = null;
    setIsInitialPreviewVisible(true);
    setIsPlacingInitialPosition(false);
  }, []);

  const cancelInitialPlacement = useCallback(() => {
    const backup = placementBackupRef.current;
    if (backup) {
      setInitialState(backup.initialState);
      setIsInitialPreviewVisible(backup.isInitialPreviewVisible);
    }

    placementBackupRef.current = null;
    setIsPlacingInitialPosition(false);
    setIsInitialEditorOpen(false);
  }, []);

  const openInitialEditor = useCallback(() => {
    if (isFlying || isComparisonPlaying || isBusy || aircraftConfigs.length === 0) return;

    setError(null);
    setIsInitialEditorOpen(true);
    setIsInitialPreviewVisible(true);
    endForInitialEdit();
  }, [
    aircraftConfigs.length,
    endForInitialEdit,
    isBusy,
    isFlying,
    isComparisonPlaying,
  ]);

  const closeInitialEditor = useCallback(() => {
    if (isPlacingInitialPosition) {
      cancelInitialPlacement();
      return;
    }

    setIsInitialEditorOpen(false);
  }, [cancelInitialPlacement, isPlacingInitialPosition]);

  const toggleInitialPlacement = useCallback(() => {
    if (isPlacingInitialPosition) {
      cancelInitialPlacement();
      return;
    }

    if (isFlying || isComparisonPlaying || isBusy || aircraftConfigs.length === 0) return;

    placementBackupRef.current = {
      initialState,
      isInitialPreviewVisible,
    };
    setError(null);
    setIsInitialEditorOpen(true);
    setIsInitialPreviewVisible(true);
    setIsPlacingInitialPosition(true);
  }, [
    cancelInitialPlacement,
    initialState,
    isInitialPreviewVisible,
    isBusy,
    isFlying,
    isComparisonPlaying,
    isPlacingInitialPosition,
    aircraftConfigs.length,
  ]);

  // Hidden (another task is shown): no globe click may move this panel's start, so an active placement is
  // cancelled (its backup restored) and neither the placement nor its preview is drawn.
  useEffect(() => {
    if (hidden && isPlacingInitialPosition) cancelInitialPlacement();
  }, [hidden, isPlacingInitialPosition, cancelInitialPlacement]);

  usePilotInitialPlacement({
    enabled: !hidden && isPlacingInitialPosition,
    // The static "START" preview marks the chosen start state while setting up.
    // Hide it once a live flight or a playback holds the screen (a loaded comparison
    // samples its state only while it plays, so without its own guard the START aircraft
    // would sit at the origin while the per-system models fly away).
    previewVisible: !hidden && (isPlacingInitialPosition ||
      ((isInitialEditorOpen || isInitialPreviewVisible || live.phase === "leftAtStart") &&
        !live.isLive &&
        !playbackSnapshot &&
        !isComparisonPlaybackActive)),
    initialState,
    placementGuidance,
    onPositionChange: updateInitialPosition,
    onFinish: finishInitialPlacement,
    onCancel: cancelInitialPlacement,
  });

  // The hand-built aircraft + trail are only for the live flight. The comparison draws its aircraft and colored
  // trajectories from a CZML instead.
  usePilotAircraft({
    enabled: live.isLive && !hidden,
    trail,
    clock: live.clock,
    follow: isFollowing,
  });

  // Drive the live readout from the reference-B rollout under the command the comparison held.
  const comparisonCommand = comparisonResult?.command ?? null;
  const handleComparisonSample = useCallback(
    (sample: TrajectorySample | null) => {
      if (!sample || comparisonCommand === null) {
        setPlaybackSnapshot(null);
        return;
      }
      setPlaybackSnapshot(
        trajectorySampleToSnapshot(
          sample,
          comparisonCommand,
          initialState.aircraftType,
          initialState.massKg,
        ),
      );
    },
    [comparisonCommand, initialState.aircraftType, initialState.massKg],
  );

  useDynamicsComparisonPlayback({
    enabled: isComparisonPlaybackActive,
    czml: comparisonResult?.playback.czml ?? null,
    hiddenKeys: hiddenComparisonKeys,
    follow: isFollowing,
    samples: comparisonResult?.playback.samples ?? EMPTY_SAMPLES,
    onSample: handleComparisonSample,
    chart: comparisonResult?.chart ?? null,
    onDeltas: setComparisonDeltas,
  });

  useEffect(() => {
    const aircraft = catalog?.aircraft.find((config) => config.code === catalog.defaultAircraft) ?? null;
    placementBackupRef.current = null;
    setInitialState(makeDefaultInitialState(airport, aircraft));
    setRnavFixes(null);
    setSelectedRnavInitialFixKey("");
    setControls(makeDefaultControls());
    setIsInitialEditorOpen(false);
    setIsPlacingInitialPosition(false);
    setIsInitialPreviewVisible(false);
    clearLive();                         // the history belongs to its airport
    setComparisonDurationS(DEFAULT_COMPARISON_DURATION_S);
    setComparisonDtS(DEFAULT_COMPARISON_DT_S);
    setAveragedComparison(null);
    setComparisonHistoryCount(0);
    clearComparisonPlayback();
  }, [airport, catalog, clearComparisonPlayback, clearLive]);

  useEffect(() => {
    let cancelled = false;

    void fetchFlyCatalog()
      .then((nextCatalog) => {
        if (cancelled) return;
        setCatalog(nextCatalog);
        setCatalogError(null);
      })
      .catch((configError: unknown) => {
        if (cancelled) return;
        // the catalog stays as it is (null: it is set only on success) — a new value would re-run the reset
        // effect keyed on it and wipe what the user set up while the catalog was asked for
        setCatalogError(toErrorMessage(configError));
      });

    return () => {
      cancelled = true;
    };
  }, [catalogAttempt]);

  useEffect(() => {
    if (!activeAirportCode) {
      setRunwayTargets([]);
      setStartRunwayId("");
      return;
    }

    let cancelled = false;
    void fetchRunwayThresholdTargets(activeAirportCode)
      .then((targets) => {
        if (cancelled) return;
        setRunwayTargets(targets);
        setStartRunwayId((current) =>
          (targets.find((target) => target.id === current) ?? targets[0])?.id ?? "");
      })
      .catch((runwayError: unknown) => {
        if (cancelled) return;
        setRunwayTargets([]);
        setStartRunwayId("");
        setError(toErrorMessage(runwayError));
      });

    return () => {
      cancelled = true;
    };
  }, [activeAirportCode]);

  // Read per runway; a task switch keeps the list and the picked fix (the start may sit on it).
  useEffect(() => {
    if (!activeAirportCode || !selectedStartRunway) {
      setRnavFixes(null);
      setSelectedRnavInitialFixKey("");
      return;
    }

    let cancelled = false;
    const runwayIdent = selectedStartRunway.runwayIdent;
    setRnavFixes(null);
    setSelectedRnavInitialFixKey("");

    void fetchRnavInitialFixCandidates(activeAirportCode, runwayIdent)
      .then((candidates) => {
        if (cancelled) return;
        setRnavFixes({ runwayIdent, candidates });
      })
      .catch((initialError: unknown) => {
        if (cancelled) return;
        setError(toErrorMessage(initialError));
      });

    return () => {
      cancelled = true;
    };
  }, [activeAirportCode, selectedStartRunway]);

  // Refresh the stored-run count when the panel is shown, so the Average button
  // reflects history from earlier sessions too (count is server-side).
  useEffect(() => {
    if (hidden) return;
    let cancelled = false;
    void fetchDynamicsComparisonHistoryCount()
      .then((count) => {
        if (!cancelled) setComparisonHistoryCount(count);
      })
      .catch(() => {
        // Non-critical: leave the count as-is if the backend is unreachable.
      });
    return () => {
      cancelled = true;
    };
  }, [hidden]);

  useEffect(() => {
    if (!live.isLive || hidden) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (isEditableTarget(event.target)) return;

      let handled = true;
      switch (event.key.toLowerCase()) {
        case "arrowleft":
        case "a":
          nudgeControl("bankDeg", KEY_STEP.bankDeg);
          break;
        case "arrowright":
        case "d":
          nudgeControl("bankDeg", -KEY_STEP.bankDeg);
          break;
        case "arrowup":
        case "w":
          nudgeControl("loadFactor", KEY_STEP.loadFactor);
          break;
        case "arrowdown":
        case "s":
          nudgeControl("loadFactor", -KEY_STEP.loadFactor);
          break;
        case "q":
          nudgeControl("thrustFraction", -KEY_STEP.thrustFraction);
          break;
        case "e":
          nudgeControl("thrustFraction", KEY_STEP.thrustFraction);
          break;
        case " ":
          changeControls((current) => ({ ...current, bankDeg: 0, loadFactor: 1 }));
          break;
        default:
          handled = false;
      }

      if (handled) event.preventDefault();
    };

    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [hidden, live.isLive, limits]);

  // The wind layer draws the wind the live flight is in (the one of its last reset), else the card's setting; a recorded
  // wind at the live flight's time (its start before it flies).
  usePublishFlyWind(live.wind ?? windSetting, live.snapshot?.utcS ?? null);

  /** A new live flight from the panel's inputs. Offered only with a known wind (`canBegin`). */
  const beginFlight = () => live.begin(initialState, controls, windSetting!);

  async function startPilot() {
    placementBackupRef.current = null;
    setIsInitialEditorOpen(false);
    setIsPlacingInitialPosition(false);
    clearComparisonPlayback();
    setIsBusy(true);
    setError(null);
    try {
      // Resume only a live session the backend holds (`isLive`); otherwise start afresh.
      if (!live.isLive) await beginFlight();
      live.fly();
    } catch (startError: unknown) {
      setError(toErrorMessage(startError));
    } finally {
      setIsBusy(false);
    }
  }

  async function resetPilot() {
    placementBackupRef.current = null;
    setIsInitialEditorOpen(false);
    setIsPlacingInitialPosition(false);
    clearComparisonPlayback();
    live.hold();                         // before the request: no step flies the flight reset
    setIsBusy(true);
    setError(null);
    try {
      await beginFlight();
    } catch (resetError: unknown) {
      setError(toErrorMessage(resetError));
    } finally {
      setIsBusy(false);
    }
  }

  function stopPilot() {
    placementBackupRef.current = null;
    setIsInitialEditorOpen(false);
    setIsPlacingInitialPosition(false);
    live.end();
    setError(null);
  }

  // Every edit of the controls goes through here: a computed comparison flew the controls
  // as they were, so it no longer describes the panel once they change.
  function changeControls(update: (current: PilotCommand) => PilotCommand) {
    setControls(update);
    clearComparisonPlayback();
  }

  // A command is set inside its box (the backend refuses one outside); the catalog that holds the boxes is loaded
  // before any control is enabled.
  function updateControl(key: keyof PilotCommand, value: number) {
    if (!Number.isFinite(value) || limits === null) return;
    const [min, max] = commandBounds(limits, key);
    changeControls((current) => ({ ...current, [key]: clamp(value, min, max) }));
  }

  function nudgeControl(key: keyof PilotCommand, delta: number) {
    if (limits === null) return;
    const [min, max] = commandBounds(limits, key);
    changeControls((current) => ({ ...current, [key]: clamp(current[key] + delta, min, max) }));
  }

  function updateInitialField(
    key: PilotInitialEditableKey,
    value: number,
    min: number,
    max: number,
  ) {
    if (!Number.isFinite(value) || isFlying || isComparisonPlaying) return;

    // Field edits keep the RNAV IF selection (as updateInitialPosition).
    setInitialState((current) => ({ ...current, [key]: clamp(value, min, max) }));
    setIsInitialPreviewVisible(true);
    endForInitialEdit();
  }

  function updateAircraftType(aircraftType: PilotAircraftType) {
    if (isFlying || isComparisonPlaying) return;

    const aircraft = aircraftConfigs.find((config) => config.code === aircraftType);
    if (!aircraft) return;

    setInitialState((current) => ({
      ...current,
      aircraftType: aircraft.code,
      massKg: aircraft.massKg,
      speedMps: defaultInitialSpeedMps(aircraft),
    }));
    setIsInitialPreviewVisible(true);
    endForInitialEdit();
  }

  function updateIntegratorDt(value: number) {
    if (!Number.isFinite(value)) return;
    setIntegratorDtS(clamp(value, 0.02, 0.5));
  }

  // On each task switch (the top bar's): release the clock, close the editor and pause the live flight; the computed
  // comparison is KEPT, so returning replays it without recomputing.
  const previousHiddenRef = useRef(hidden);
  useEffect(() => {
    if (previousHiddenRef.current === hidden) return;
    previousHiddenRef.current = hidden;
    if (isPlacingInitialPosition) return;
    setIsComparisonPlaying(false);
    setIsChartsOpen(false);
    setIsInitialEditorOpen(false);
    setError(null);
  }, [hidden]);

  // hidden, the flight never flies on (a Start still asked for when the task was left is held too)
  useEffect(() => {
    if (hidden) holdLive();
  }, [hidden, isFlying, holdLive]);

  function updateStartRunway(runwayThresholdId: string) {
    setStartRunwayId(runwayThresholdId);
    setSelectedRnavInitialFixKey("");
  }

  function updateRnavInitialFix(candidateKey: string) {
    if (isFlying || isComparisonPlaying) return;

    setSelectedRnavInitialFixKey(candidateKey);
    const candidate = rnavInitialFixCandidates.find(
      (current) => current.key === candidateKey,
    );
    if (!candidate || !selectedAircraft) return;

    try {
      const speedMps = initialSpeedMpsForAircraft(selectedAircraft);
      setInitialState((current) =>
        makeInitialStateFromRnavFix(candidate, selectedAircraft, current, speedMps)
      );
      setIsInitialPreviewVisible(true);
      endForInitialEdit();
      setError(null);
    } catch (initialError: unknown) {
      setError(toErrorMessage(initialError));
    }
  }

  // ── Dynamics comparison handlers ──────────────────────────────────────────
  function updateComparisonDuration(value: number) {
    if (!Number.isFinite(value)) return;
    setComparisonDurationS(clamp(value, 5, 600));
    clearComparisonPlayback();
  }

  function updateComparisonDt(value: number) {
    if (!Number.isFinite(value)) return;
    setComparisonDtS(clamp(value, 0.05, 1));
    clearComparisonPlayback();
  }

  async function computeComparison() {
    if (!hasAircraftConfigs) return;

    // The comparison takes the screen from the live flight, which ends.
    stopPilot();
    setIsBusy(true);
    clearComparisonPlayback();
    setError(null);
    try {
      const result = await runDynamicsComparison({
        initialState,
        command: controls,
        durationS: comparisonDurationS,
        dtS: comparisonDtS,
      });
      setComparisonResult(result);
      setComparisonHistoryCount(result.historyCount);
      setChartMode("run");
      setIsChartsOpen(true);
    } catch (comparisonError: unknown) {
      setComparisonResult(null);
      setError(toErrorMessage(comparisonError));
    } finally {
      setIsBusy(false);
    }
  }

  async function showAveragedHistory() {
    setIsBusy(true);
    setError(null);
    try {
      const averaged = await averageDynamicsComparisonHistory();
      setAveragedComparison(averaged);
      setComparisonHistoryCount(averaged.runCount);
      setChartMode("average");
      setIsChartsOpen(true);
    } catch (averageError: unknown) {
      setError(toErrorMessage(averageError));
    } finally {
      setIsBusy(false);
    }
  }

  async function clearComparisonHistory() {
    setIsBusy(true);
    setError(null);
    try {
      const count = await clearDynamicsComparisonHistory();
      setComparisonHistoryCount(count);
      setAveragedComparison(null);
      if (chartMode === "average") setIsChartsOpen(false);
    } catch (clearError: unknown) {
      setError(toErrorMessage(clearError));
    } finally {
      setIsBusy(false);
    }
  }

  function toggleRunCharts() {
    if (runChartOpen) {
      setIsChartsOpen(false);
      return;
    }
    setChartMode("run");
    setIsChartsOpen(true);
  }

  // Compute already ended the live flight: a loaded comparison and a live session never coexist.
  function playComparison() {
    if (!comparisonResult) return;

    setError(null);
    setIsComparisonPlaying(true);
    if (isCesiumViewerUsable(viewer)) {
      viewer.clock.shouldAnimate = true;
    }
  }

  function pauseComparison() {
    setIsComparisonPlaying(false);
    if (isCesiumViewerUsable(viewer)) {
      viewer.clock.shouldAnimate = false;
    }
  }

  function resetComparisonReplay() {
    // Only meaningful once the comparison CZML is loaded (Effect 1 sets the
    // clock). Before first Play the clock belongs to another mode, so do nothing.
    if (!isComparisonPlaybackActive) return;
    setIsComparisonPlaying(false);
    setError(null);
    if (isCesiumViewerUsable(viewer)) {
      viewer.clock.shouldAnimate = false;
      viewer.clock.currentTime = viewer.clock.startTime.clone();
    }
  }

  function toggleComparisonSystem(key: string) {
    setHiddenComparisonKeys((current) => toggledKeys(current, key));
  }


  const statusLabel = isPlacingInitialPosition
    ? "Placing"
    : isBusy
      ? "Computing"
      : isComparisonPlaying
        ? "Playing"
        : isFlying
          ? "Flying"
          : isComparisonPlaybackActive || snapshot
            ? "Paused"
            : "Standby";
  const hasAircraftConfigs = aircraftConfigs.length > 0;
  // a new flight needs its inputs: the aircraft and the wind
  const canBegin = hasAircraftConfigs && windSetting !== null;
  const initialControlsDisabled = isFlying || isComparisonPlaying || isBusy || !hasAircraftConfigs;
  const comparisonControlsDisabled = isBusy || isComparisonPlaying || !hasAircraftConfigs;
  // The controls are frozen while a backend request runs (Compute, Start, Reset): the
  // reply then always answers the controls on screen. They wait for the catalog, which holds their boxes.
  const controlsDisabled = isBusy || limits === null;
  const runChartOpen = isChartsOpen && chartMode === "run" && comparisonResult !== null;

  // ── Fly's live-flight transport for the shared bottom bar ────────────────────
  // The live aircraft runs on the manual sim loop (`isFlying`), NOT viewer.clock,
  // so the bottom bar's generic clock Play/Reset can't drive it. Publish the sim
  // transport to context — via stable, ref-backed callbacks so the effect doesn't
  // churn — while the live flight is Fly's run on screen; a loaded comparison is a
  // clock playback, so the transport is withdrawn (null) and the bar drives the clock.
  // A layout effect: published before the first paint of Fly, so the bar never shows a
  // frame of the clock transport on entering it.
  const pilotTransportImplRef = useRef({ startPilot, resetPilot, isFlying });
  pilotTransportImplRef.current = { startPilot, resetPilot, isFlying };
  const bottomTogglePilotPlay = useCallback(() => {
    const impl = pilotTransportImplRef.current;
    if (impl.isFlying) holdLive();
    else void impl.startPilot();
  }, [holdLive]);
  const bottomResetPilot = useCallback(() => {
    void pilotTransportImplRef.current.resetPilot();
  }, []);
  useLayoutEffect(() => {
    if (hidden || isComparisonPlaybackActive) return undefined;
    setPilotTransport({
      running: isFlying,
      playPauseDisabled: isBusy || isPlacingInitialPosition || (!live.isOnTheWay && !canBegin),
      resetDisabled: isBusy || isPlacingInitialPosition || !canBegin,
      togglePlay: bottomTogglePilotPlay,
      reset: bottomResetPilot,
    });
    return () => setPilotTransport(null);
  }, [
    hidden,
    isComparisonPlaybackActive,
    isFlying,
    isBusy,
    isPlacingInitialPosition,
    live.isOnTheWay,
    canBegin,
    bottomTogglePilotPlay,
    bottomResetPilot,
    setPilotTransport,
  ]);

  return (
    <div className="pilot-panel" hidden={hidden}>
      <PilotRealtimeStatePanel
        snapshot={snapshot}
        visible={!hidden && snapshot !== null}
        comparisonDeltas={isComparisonPlaybackActive ? comparisonDeltas : null}
        comparisonSystems={isComparisonPlaybackActive ? comparisonResult?.systems ?? null : null}
      />

      <header className="pilot-panel-header">
        <div className="pilot-panel-header-main">
          <div className="pilot-panel-title-block">
            <h3>Fly</h3>
          </div>
          <span className={`pilot-status pilot-status-${statusLabel.toLowerCase()}`}>
            {statusLabel}
          </span>
        </div>
      </header>

      <section className="pilot-initial-summary" aria-label="Initial aircraft state summary">
        <div className="pilot-initial-summary-header">
          <h4>Initial Aircraft</h4>
          <button
            type="button"
            onClick={openInitialEditor}
            disabled={initialControlsDisabled}
          >
            Edit
          </button>
        </div>

        <dl className="pilot-initial-position">
          <div>
            <dt>Lat</dt>
            <dd>{formatCoord(initialState.lat, "N", "S")}</dd>
          </div>
          <div>
            <dt>Lon</dt>
            <dd>{formatCoord(initialState.lon, "E", "W")}</dd>
          </div>
        </dl>

        <dl className="pilot-initial-readouts">
          <div>
            <dt>Altitude</dt>
            <dd>{initialState.altM.toFixed(0)} m</dd>
          </div>
          <div>
            <dt>Type</dt>
            <dd>{initialState.aircraftType}</dd>
          </div>
          <div>
            <dt>Heading</dt>
            <dd>{shownHeadingDeg(initialState.headingDeg).toFixed(0)}°</dd>
          </div>
          <div>
            <dt>Path angle</dt>
            <dd>{initialState.flightPathDeg.toFixed(1)}°</dd>
          </div>
          <div>
            <dt>Speed</dt>
            <dd>{initialState.speedMps.toFixed(1)} m/s</dd>
          </div>
          <div>
            <dt>Mass</dt>
            <dd>{thousands(initialState.massKg)} kg</dd>
          </div>
        </dl>
      </section>

      <PilotAircraftCard
        aircraftConfigs={aircraftConfigs}
        limits={limits}
        selected={selectedAircraft}
        disabled={initialControlsDisabled}
        onChange={updateAircraftType}
      />

      <PilotWindCard
        wind={wind}
        airport={activeAirportCode}
        disabled={initialControlsDisabled}
        awaitsReset={live.awaitsReset}
      />

      <PilotInitialStateOverlay
        open={isInitialEditorOpen}
        isPlacing={isPlacingInitialPosition}
        state={initialState}
        rnavInitialFixCandidates={rnavInitialFixCandidates}
        selectedRnavInitialFixKey={selectedRnavInitialFixKey}
        disabled={initialControlsDisabled}
        onClose={closeInitialEditor}
        onPlaceToggle={toggleInitialPlacement}
        onFieldChange={updateInitialField}
        onRnavInitialFixChange={updateRnavInitialFix}
      />

          <section className="pilot-optimization-row" aria-label="Start fix runway">
            <label>
              <span>RNAV runway</span>
              <select
                className="pilot-select-input"
                value={startRunwayId}
                disabled={initialControlsDisabled || runwayTargets.length === 0}
                onChange={(event) => updateStartRunway(event.target.value)}
              >
                {runwayTargets.length === 0 ? <option value="">—</option> : null}
                {runwayTargets.map((target) => (
                  <option key={target.id} value={target.id}>
                    {bareRunwayIdent(target.runwayIdent)}
                  </option>
                ))}
              </select>
            </label>
          </section>
          <p className="dyncmp-hint">
            Set the start via <strong>Edit</strong> above (fields / place on map); the
            runway&apos;s published RNAV fixes are offered there as starts.
          </p>

          <section className="pilot-control-zone" aria-label="Pilot controls">
            <h4 className="pilot-panel-section-title">Controls</h4>
            <CommandStepper
              label="Bank"
              unit="°"
              value={controls.bankDeg}
              bounds={limits === null ? null : commandBounds(limits, "bankDeg")}
              step={COMMAND_STEP.bankDeg}
              disabled={controlsDisabled}
              decreaseTitle="Bank right"
              increaseTitle="Bank left"
              onCommit={(value) => updateControl("bankDeg", value)}
              onNudge={(direction) => nudgeControl("bankDeg", direction * COMMAND_STEP.bankDeg)}
            />
            <CommandStepper
              label="Load factor"
              unit="g"
              value={controls.loadFactor}
              bounds={limits === null ? null : commandBounds(limits, "loadFactor")}
              step={COMMAND_STEP.loadFactor}
              disabled={controlsDisabled}
              decreaseTitle="Reduce load factor"
              increaseTitle="Increase load factor"
              onCommit={(value) => updateControl("loadFactor", value)}
              onNudge={(direction) => nudgeControl("loadFactor", direction * COMMAND_STEP.loadFactor)}
            />
            <CommandStepper
              label="Thrust"
              unit="%"
              scale={100}
              value={controls.thrustFraction}
              bounds={limits === null ? null : commandBounds(limits, "thrustFraction")}
              step={COMMAND_STEP.thrustFraction}
              disabled={controlsDisabled}
              decreaseTitle="Reduce thrust"
              increaseTitle="Increase thrust"
              onCommit={(value) => updateControl("thrustFraction", value)}
              onNudge={(direction) => nudgeControl("thrustFraction", direction * COMMAND_STEP.thrustFraction)}
            />
            <p className="dyncmp-hint">
              Thrust is a share of the installed maximum (negative: speed brakes, flaps and gear); the
              engines give at most the ceiling at the aircraft&apos;s speed and height. Each command is
              followed through a first-order lag, the bank at most at the roll rate — the dynamics the Solve
              optimizer flies.
            </p>

            <div className="pilot-options-row">
              <label className="pilot-checkbox-label">
                <input
                  type="checkbox"
                  checked={isFollowing}
                  onChange={(event) => setIsFollowing(event.target.checked)}
                />
                Follow camera
              </label>
            </div>
          </section>

          <section className="pilot-control-zone" aria-label="Live flight">
            <h4 className="pilot-panel-section-title">Live flight</h4>
            <div className="pilot-actions">
              <button
                className="pilot-primary-button"
                onClick={startPilot}
                disabled={isBusy || isFlying || isPlacingInitialPosition || (!live.isOnTheWay && !canBegin)}
              >
                {/* a flight at its start (a Reset) is started, not resumed (the user, 2026-11-04) */}
                {live.phase === "paused" ? "Resume" : "Start"}
              </button>
              <button
                onClick={live.hold}
                disabled={!isFlying || isBusy || isPlacingInitialPosition}
              >
                Pause
              </button>
              <button
                onClick={resetPilot}
                disabled={isBusy || isPlacingInitialPosition || !canBegin}
              >
                Reset
              </button>
              <button
                onClick={stopPilot}
                disabled={!live.isLive || isPlacingInitialPosition}
              >
                End
              </button>
            </div>
            <div className="pilot-options-row">
              <label>
                <span>dt</span>
                <EnglishNumberInput
                  value={integratorDtS}
                  min={0.02}
                  max={0.5}
                  step="0.02"
                  disabled={false}
                  onCommit={updateIntegratorDt}
                />
              </label>
            </div>
          </section>

          <PilotFlightHistory key={activeAirportCode} flights={live.history} drawn={!hidden} />

          <section className="pilot-control-zone" aria-label="Dynamics comparison">
            <h4 className="pilot-panel-section-title">Compare dynamics</h4>
            <div className="pilot-optimization-row">
              <label>
                <span>Duration</span>
                <EnglishNumberInput
                  value={comparisonDurationS}
                  min={5}
                  max={600}
                  step="10"
                  disabled={comparisonControlsDisabled}
                  onCommit={updateComparisonDuration}
                />
              </label>
              <label>
                <span>dt</span>
                <EnglishNumberInput
                  value={comparisonDtS}
                  min={0.05}
                  max={1}
                  step="0.05"
                  disabled={comparisonControlsDisabled}
                  onCommit={updateComparisonDt}
                />
              </label>
            </div>

            <div className="pilot-actions">
              <button
                className="pilot-primary-button"
                onClick={computeComparison}
                disabled={
                  isBusy ||
                  isComparisonPlaying ||
                  isPlacingInitialPosition ||
                  !hasAircraftConfigs
                }
              >
                Compute
              </button>
              <button
                onClick={playComparison}
                disabled={
                  isBusy ||
                  isComparisonPlaying ||
                  isPlacingInitialPosition ||
                  !comparisonResult
                }
              >
                Play
              </button>
              <button
                onClick={pauseComparison}
                disabled={!isComparisonPlaying || isBusy || isPlacingInitialPosition}
              >
                Pause
              </button>
              <button
                onClick={resetComparisonReplay}
                disabled={isBusy || isPlacingInitialPosition || !isComparisonPlaybackActive}
              >
                Reset
              </button>
            </div>

            <div className="pilot-options-row">
              <button
                type="button"
                onClick={toggleRunCharts}
                disabled={!comparisonResult}
              >
                {runChartOpen ? "Hide charts" : "Show charts"}
              </button>
            </div>

            <div className="pilot-actions dyncmp-history-actions">
              <button
                type="button"
                onClick={showAveragedHistory}
                disabled={isBusy || comparisonHistoryCount === 0}
                title="Average the deviation of all stored runs (computed on the backend)"
              >
                Average history ({comparisonHistoryCount})
              </button>
              <button
                type="button"
                onClick={clearComparisonHistory}
                disabled={isBusy || comparisonHistoryCount === 0}
              >
                Clear history
              </button>
            </div>

            {comparisonResult ? (
              <>
                <TrackVisibilityList
                  label="Trajectory visibility"
                  tracks={comparisonResult.systems.map(({ key, label, colorRgba: [r, g, b, a] }) => ({
                    key, label, css: `rgba(${r}, ${g}, ${b}, ${(a / 255).toFixed(3)})`,
                  }))}
                  hiddenKeys={hiddenComparisonKeys}
                  onChange={setHiddenComparisonKeys}
                />
                <dl className="pilot-plan-readouts">
                  <div>
                    <dt>Duration</dt>
                    <dd>{formatNumberInputValue(comparisonResult.durationS)} s</dd>
                  </div>
                  <div>
                    <dt>dt</dt>
                    <dd>{formatNumberInputValue(comparisonResult.dtS)} s</dd>
                  </div>
                  <div>
                    <dt>Speed</dt>
                    <dd>{comparisonResult.playback.multiplier}x</dd>
                  </div>
                </dl>
                {comparisonResult.command.thrustFraction < controls.thrustFraction ? (
                  <p className="dyncmp-hint dyncmp-hint-warn" role="status">
                    Thrust held at the engines&apos; ceiling at the start,{" "}
                    {formatNumberInputValue(comparisonResult.command.thrustFraction * 100)} % (set{" "}
                    {formatNumberInputValue(controls.thrustFraction * 100)} %).
                  </p>
                ) : null}
                {comparisonResult.durationS < comparisonResult.requestedDurationS - 0.5 ? (
                  <p className="dyncmp-hint dyncmp-hint-warn" role="status">
                    Flight reached the ground after {formatNumberInputValue(comparisonResult.durationS)} s
                    (requested {formatNumberInputValue(comparisonResult.requestedDurationS)} s) — horizon truncated.
                  </p>
                ) : null}
              </>
            ) : (
              <p className="dyncmp-hint">
                Compute holds the commands above fixed for the duration and flies the start
                five ways behind the same actuator lag (A fixed tangent, B re-anchored, C/D
                geodetic ± transport, F the Solve optimizer&apos;s dynamics) to compare the drift.
                It ends a live flight; editing a command clears the result.
              </p>
            )}
          </section>

      {catalogError ? (
        <div className="pilot-error" role="alert">
          The aircraft catalog did not load: {catalogError}{" "}
          <button type="button" onClick={() => setCatalogAttempt((attempt) => attempt + 1)}>Retry</button>
        </div>
      ) : null}
      {error ? <div className="pilot-error" role="alert">{error}</div> : null}

      {!hidden && isChartsOpen && chartMode === "average" && averagedComparison ? (
        <DynamicsComparisonCharts
          chart={averagedComparison.chart}
          systems={averagedComparison.systems}
          hiddenKeys={hiddenComparisonKeys}
          onToggleSystem={toggleComparisonSystem}
          onClose={() => setIsChartsOpen(false)}
          subtitle={`Mean deviation across ${countText(averagedComparison.runCount, "stored run")}, resampled onto a common distance grid (backend-averaged).`}
        />
      ) : !hidden && runChartOpen && comparisonResult ? (
        <DynamicsComparisonCharts
          chart={comparisonResult.chart}
          systems={comparisonResult.systems}
          hiddenKeys={hiddenComparisonKeys}
          onToggleSystem={toggleComparisonSystem}
          onClose={() => setIsChartsOpen(false)}
        />
      ) : null}
    </div>
  );
}

function makeDefaultInitialState(
  airport: { lon: number; lat: number } | null,
  aircraft: PilotAircraftConfig | null,
): PilotResetState {
  return {
    lon: airport?.lon ?? -78.7873,
    lat: airport?.lat ?? 35.878659,
    altM: 1000,
    speedMps: defaultInitialSpeedMps(aircraft),
    headingDeg: 0,
    flightPathDeg: 0,
    massKg: aircraft?.massKg ?? 0,
    aircraftType: aircraft?.code ?? "",
  };
}

function makeDefaultControls(): PilotCommand {
  return {
    thrustFraction: DEFAULT_THRUST_FRACTION,
    bankDeg: DEFAULT_BANK_DEG,
    loadFactor: DEFAULT_LOAD_FACTOR,
  };
}

/** The box a command is set in (the actuators' limits, `simulation/aerodynamic_model/actuators.py`). */
function commandBounds(limits: PilotLimits, key: keyof PilotCommand): [number, number] {
  if (key === "bankDeg") return [-limits.maxBankDeg, limits.maxBankDeg];
  return key === "thrustFraction" ? limits.thrustFraction : limits.loadFactor;
}

/** One command: − / its value / +. `scale` shows a fraction as a percentage. */
function CommandStepper({
  label,
  unit,
  value,
  bounds,
  step,
  scale = 1,
  disabled,
  decreaseTitle,
  increaseTitle,
  onCommit,
  onNudge,
}: {
  label: string;
  unit: string;
  value: number;
  bounds: [number, number] | null;
  step: number;
  scale?: number;
  disabled: boolean;
  decreaseTitle: string;
  increaseTitle: string;
  onCommit: (value: number) => void;
  onNudge: (direction: 1 | -1) => void;
}) {
  return (
    <div className="pilot-stepper-row">
      <button disabled={disabled} onClick={() => onNudge(-1)} title={decreaseTitle}>
        −
      </button>
      <label>
        <span>{label} ({unit})</span>
        <EnglishNumberInput
          value={value * scale}
          min={(bounds?.[0] ?? 0) * scale}
          max={(bounds?.[1] ?? 0) * scale}
          step={String(step * scale)}
          disabled={disabled}
          onCommit={(shown) => onCommit(shown / scale)}
        />
      </label>
      <button disabled={disabled} onClick={() => onNudge(1)} title={increaseTitle}>
        +
      </button>
    </div>
  );
}

function defaultInitialSpeedMps(aircraft: PilotAircraftConfig | null): number {
  return aircraft
    ? initialSpeedMpsForAircraft(aircraft)
    : knotsToMetresPerSecond(170);
}

function initialSpeedMpsForAircraft(aircraft: PilotAircraftConfig): number {
  if (!Number.isFinite(aircraft.terminalSpeedKt)) {
    throw new Error(
      `Aircraft spec ${aircraft.code} is missing terminalSpeedKt; cannot set RNAV IF initial speed.`,
    );
  }
  return knotsToMetresPerSecond(aircraft.terminalSpeedKt + 25);
}

function makeInitialStateFromRnavFix(
  candidate: RnavInitialFixCandidate,
  aircraft: PilotAircraftConfig,
  fallback: PilotResetState,
  speedMps: number,
): PilotResetState {
  return {
    ...fallback,
    lon: candidate.lon,
    lat: candidate.lat,
    altM: candidate.altM,
    headingDeg: wrapDegrees360(candidate.headingDeg),
    flightPathDeg: 0,
    speedMps,
    massKg: aircraft.massKg,
    aircraftType: aircraft.code,
  };
}

function trajectorySampleToSnapshot(
  sample: TrajectorySample,
  command: PilotCommand,
  aircraftType: PilotAircraftType,
  massKg: number,
): PilotSnapshot {
  return {
    ok: true,
    elapsedS: sample.t,
    state: {
      lon: sample.lon,
      lat: sample.lat,
      altM: sample.altM,
      speedMps: sample.speedMps,
      headingDeg: sample.headingDeg,
      flightPathDeg: sample.flightPathDeg,
      massKg,
      aircraftType,
    },
    command,
    actuators: {
      thrustFraction: sample.thrustFraction,
      bankDeg: sample.bankDeg,
      loadFactor: sample.loadFactor,
    },
    thrustN: sample.thrustN,
    thrustCeilingFraction: sample.thrustCeilingFraction,
    aero: {
      liftCoefficient: sample.liftCoefficient,
      dragCoefficient: sample.dragCoefficient,
      actualLoadFactor: sample.actualLoadFactor,
    },
    utcS: null,
    wind: null,
  };
}

function toErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function isEditableTarget(target: EventTarget | null): boolean {
  return target instanceof HTMLInputElement ||
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement;
}
