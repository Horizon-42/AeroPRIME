/**
 * useSolveSession.ts
 * ------------------
 * The state of the Solve task (design `docs/apps/frontend/38-solve-view.md` §4): the model line (opened on the backend
 * when first shown; about 8 s: it holds the scenes for both solvers), the scenes of the airport, the scene picked, the
 * mode, the solver, the model, the controlled aircraft, every aircraft's edit, the aircraft selected for editing, and
 * the answer of the last solve. The two-tier model answers a request; the optimizer runs a job on the backend, asked
 * every `OPTIMIZER_POLL_MS` until it ends, and can be cancelled.
 *
 * An answer belongs to what was solved: any change of scene, mode, solver, model or edit drops it (the map then shows
 * the edited starts again), and cancels an optimizer job still running. Every async continuation is checked against
 * the request it answers.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DEFAULT_OPTIMIZER_SETTINGS,
  DEFAULT_SOLVE_SPAN_S,
  NO_TRAINED_EDIT,
  SOLVE_DEFAULT_MODEL,
  editsForMode,
  fetchSolveLines,
  fetchSolveScene,
  fetchSolveScenes,
  freeEditOf,
  openSolveLine,
  runSolve,
  startOptimizer,
  fetchOptimizerJob,
  cancelOptimizerJob,
  beaconCancelOptimizerJob,
  SolveRequestError,
  type OptimizerProgress,
  type OptimizerSettings,
  trainedEditOf,
  type SolveAircraft,
  type SolveAnswer,
  type SolveEdit,
  type SolveLine,
  type SolveMode,
  type SolveModel,
  type SolveScene,
  type SolveSceneSummary,
  type SolveSolver,
  type SolveSpanS,
} from "../data/solve";

/** How often a line that is opening is asked again. */
export const SOLVE_LINE_POLL_MS = 2000;
/** How often a running optimizer job is asked how far it is. */
export const OPTIMIZER_POLL_MS = 2000;

export type Loadable<T> =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ready"; value: T }
  | { status: "error"; error: string };

export interface SolveSession {
  lines: Loadable<SolveLine[]>;
  line: SolveLine | null;
  spanS: SolveSpanS;
  setSpanS: (span: SolveSpanS) => void;
  scenes: Loadable<SolveSceneSummary[]>;
  anchor: string | null;
  pickScene: (anchor: string) => void;
  scene: Loadable<SolveScene>;
  model: SolveModel;
  setModel: (model: SolveModel) => void;
  /** The aircraft of modes single and multiOne. */
  controlled: string | null;
  setControlled: (key: string) => void;
  /** The aircraft the mode shows (single: the controlled one alone). */
  shown: SolveAircraft[];
  edits: Record<string, SolveEdit>;
  editOf: (key: string) => SolveEdit;
  setEdit: (key: string, edit: SolveEdit) => void;
  resetEdits: () => void;
  free: boolean;
  setFree: (free: boolean) => void;
  selected: string | null;
  select: (key: string | null) => void;
  seed: number;
  setSeed: (seed: number) => void;
  /** The optimizer's settings (a change drops the answer, as a model's does). */
  optimizerSettings: OptimizerSettings;
  setOptimizerSettings: (settings: OptimizerSettings) => void;
  solve: () => void;
  /** Stop a solve in flight (the optimizer's job is cancelled on the backend). */
  cancel: () => void;
  /** The optimizer job's progress while it runs (null otherwise), and when it started (ms, `Date.now`). */
  progress: OptimizerProgress | null;
  runningSinceMs: number | null;
  /** Open the line again (after the backend closed it idle, or it failed); the scene is kept. */
  reopen: () => void;
  running: boolean;
  answer: SolveAnswer | null;
  solveError: string | null;
}

/** The aircraft a mode may control alone: not taken over (it is in the air at t0 on its record). */
export function controllable(aircraft: SolveAircraft): boolean {
  return aircraft.role !== "takenOver";
}

/** ``mode`` and ``solver`` are the Solve task's (its header); the model follows the mode by default; ``windOn`` the page's
 *  wind switch, sent with each two-tier run. */
export function useSolveSession(
  airport: string, active: boolean, mode: SolveMode, solver: SolveSolver, windOn: boolean,
): SolveSession {
  const [lines, setLines] = useState<Loadable<SolveLine[]>>({ status: "idle" });
  const [spanS, setSpanS] = useState<SolveSpanS>(DEFAULT_SOLVE_SPAN_S);
  const [scenes, setScenes] = useState<Loadable<SolveSceneSummary[]>>({ status: "idle" });
  const [anchor, setAnchor] = useState<string | null>(null);
  const [scene, setScene] = useState<Loadable<SolveScene>>({ status: "idle" });
  const [model, setModelState] = useState<SolveModel>(SOLVE_DEFAULT_MODEL[mode]);
  const [controlled, setControlledState] = useState<string | null>(null);
  const [edits, setEdits] = useState<Record<string, SolveEdit>>({});
  const [free, setFreeState] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [seed, setSeedState] = useState(0);
  const [optimizerSettings, setOptimizerSettingsState] = useState<OptimizerSettings>(DEFAULT_OPTIMIZER_SETTINGS);
  const [running, setRunning] = useState(false);
  const [answer, setAnswer] = useState<SolveAnswer | null>(null);
  const [solveError, setSolveError] = useState<string | null>(null);
  const solveAbort = useRef<AbortController | null>(null);
  // the optimizer job of the solve in flight (cancelled with it)
  const job = useRef<string | null>(null);
  const [progress, setProgress] = useState<OptimizerProgress | null>(null);
  const [runningSinceMs, setRunningSinceMs] = useState<number | null>(null);
  // a rise opens the line again; the line, its scenes and the scene stay on the page meanwhile
  const [openEpoch, setOpenEpoch] = useState(0);
  // a rise asks for the picked scene again (it found the line closed, and the line is open again)
  const [sceneRetry, setSceneRetry] = useState(0);
  const reopen = useCallback(() => {
    setLines((previous) => (previous.status === "ready"
      ? { status: "ready", value: previous.value.map((l, i) => (i === 0 ? { ...l, state: "opening", error: null } : l)) }
      : { status: "loading" }));
    setOpenEpoch((epoch) => epoch + 1);
  }, []);
  /** A request answered 503 found the line not open (closed idle by the backend, or failed): open it again. */
  const failed = useCallback((error: unknown): string => {
    if (error instanceof SolveRequestError && error.status === 503) reopen();
    return error instanceof Error ? error.message : String(error);
  }, [reopen]);

  const line = lines.status === "ready" ? lines.value[0] ?? null : null;
  const lineReady = line?.state === "ready";

  // the answer belongs to what was solved
  const dropAnswer = useCallback(() => {
    solveAbort.current?.abort();
    solveAbort.current = null;
    if (job.current !== null) {
      // a job that ended meanwhile answers its own state; a cancel the backend never hears leaves the job to end, and
      // the next start says it is busy
      void cancelOptimizerJob(job.current).catch(() => undefined);
      job.current = null;
    }
    setProgress(null);
    setRunningSinceMs(null);
    setRunning(false);
    setAnswer(null);
    setSolveError(null);
  }, []);

  // ── the line: listed, opened, polled until ready ──
  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    let timer: number | undefined;
    // the first poll opens a closed line (a failed one only when asked again: `reopen`); later polls wait for it; a
    // failed poll while it opens is asked again, a failed first poll is the page's error
    const poll = async (first: boolean) => {
      try {
        const listed = await fetchSolveLines();
        if (cancelled) return;
        setLines({ status: "ready", value: listed });
        const head = listed[0];
        if (head === undefined) return;
        if (first && (head.state === "closed" || (head.state === "failed" && openEpoch > 0))) {
          await openSolveLine(head.id);
          if (!cancelled) timer = window.setTimeout(() => void poll(false), SOLVE_LINE_POLL_MS);
          return;
        }
        if (head.state === "opening" || head.state === "closed") {
          timer = window.setTimeout(() => void poll(false), SOLVE_LINE_POLL_MS);
        }
      } catch (error) {
        if (cancelled) return;
        if (first) setLines({ status: "error", error: error instanceof Error ? error.message : String(error) });
        else timer = window.setTimeout(() => void poll(false), SOLVE_LINE_POLL_MS);
      }
    };
    setLines((previous) => (previous.status === "ready" ? previous : { status: "loading" }));
    void poll(true);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [active, openEpoch]);

  // ── the scenes of the airport ──
  const lineId = line?.id ?? null;
  const scenesKey = useRef<string | null>(null);
  useEffect(() => {
    // another line, airport or length: another list, nothing picked; the same line opened again keeps the pick
    const key = `${lineId}|${airport}|${spanS}`;
    if (scenesKey.current !== key) {
      scenesKey.current = key;
      setAnchor(null);
    }
    if (!lineReady || lineId === null || !airport) {
      setScenes({ status: "idle" });
      return;
    }
    if (!line?.airports.includes(airport)) {
      setScenes({ status: "error", error: `The two-tier model has no scenes at ${airport}: it was trained on ${line?.airports.join(", ")}.` });
      return;
    }
    let cancelled = false;
    setScenes({ status: "loading" });
    fetchSolveScenes(lineId, airport, spanS)
      .then((value) => { if (!cancelled) setScenes({ status: "ready", value }); })
      .catch((error: unknown) => {
        if (!cancelled) setScenes({ status: "error", error: failed(error) });
      });
    return () => { cancelled = true; };
    // `line` is read for its airports only; its id and readiness are the dependencies (not whether the panel is shown:
    // a hidden panel keeps its scene)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lineReady, lineId, airport, spanS]);

  // ── the scene picked ──
  useEffect(() => {
    dropAnswer();
    setEdits({});
    setSelected(null);
    if (anchor === null || lineId === null) {
      setScene({ status: "idle" });
      setControlledState(null);
      return;
    }
    let cancelled = false;
    setScene({ status: "loading" });
    fetchSolveScene(lineId, anchor, spanS)
      .then((value) => {
        if (cancelled) return;
        setScene({ status: "ready", value });
        setControlledState(value.anchor);
        setSelected(value.anchor);
      })
      .catch((error: unknown) => {
        if (!cancelled) setScene({ status: "error", error: failed(error) });
      });
    return () => { cancelled = true; };
  }, [anchor, lineId, spanS, dropAnswer, failed, sceneRetry]);

  // a scene that failed while the line was closed is asked for again once the line is open
  const sceneFailed = scene.status === "error";
  useEffect(() => {
    if (lineReady && sceneFailed) setSceneRetry((n) => n + 1);
    // only the line becoming ready asks again; a scene that fails on an open line stays failed
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lineReady]);

  const sceneValue = scene.status === "ready" ? scene.value : null;

  const shown = useMemo(() => {
    if (sceneValue === null) return [];
    if (mode === "single") return sceneValue.aircraft.filter((a) => a.key === controlled);
    return sceneValue.aircraft;
  }, [sceneValue, mode, controlled]);

  const editOf = useCallback((key: string) => edits[key] ?? NO_TRAINED_EDIT, [edits]);

  const setEdit = useCallback((key: string, edit: SolveEdit) => {
    dropAnswer();
    setEdits((previous) => ({ ...previous, [key]: edit }));
  }, [dropAnswer]);

  const resetEdits = useCallback(() => {
    dropAnswer();
    setEdits({});
  }, [dropAnswer]);

  // another mode: its own model by default, and no answer of the other
  useEffect(() => {
    dropAnswer();
    setModelState(SOLVE_DEFAULT_MODEL[mode]);
  }, [mode, dropAnswer]);

  // another solver: no answer of the other
  useEffect(() => dropAnswer(), [solver, dropAnswer]);
  // the wind switched: a two-tier answer was flown under the other switch (the optimizer flies no wind: its job and
  // answer stay)
  const solverNow = useRef(solver);
  solverNow.current = solver;
  useEffect(() => {
    if (solverNow.current === "twoTier") dropAnswer();
  }, [windOn, dropAnswer]);

  const setModel = useCallback((next: SolveModel) => {
    dropAnswer();
    setModelState(next);
  }, [dropAnswer]);

  const setControlled = useCallback((key: string) => {
    dropAnswer();
    setControlledState(key);
    setSelected(key);
  }, [dropAnswer]);

  const setOptimizerSettings = useCallback((next: OptimizerSettings) => {
    dropAnswer();
    setOptimizerSettingsState(next);
  }, [dropAnswer]);

  const setSeed = useCallback((next: number) => {
    dropAnswer();
    setSeedState(next);
  }, [dropAnswer]);

  // the switch converts every edit: free keeps what is on the map; trained takes the nearest trained edit
  const setFree = useCallback((next: boolean) => {
    if (sceneValue === null) {
      setFreeState(next);
      return;
    }
    dropAnswer();
    setFreeState(next);
    setEdits((previous) => {
      const out: Record<string, SolveEdit> = {};
      for (const aircraft of sceneValue.aircraft) {
        const edit = previous[aircraft.key];
        if (!edit) continue;
        out[aircraft.key] = next
          ? freeEditOf(aircraft.start, edit, sceneValue.reference)
          : trainedEditOf(aircraft.start, edit, sceneValue.reference, sceneValue.trainedRange);
      }
      return out;
    });
  }, [sceneValue, dropAnswer]);

  const pickScene = useCallback((next: string) => setAnchor(next), []);

  const solve = useCallback(() => {
    if (sceneValue === null || lineId === null || controlled === null) return;
    dropAnswer();
    const abort = new AbortController();
    solveAbort.current = abort;
    setRunning(true);
    setRunningSinceMs(Date.now());
    const request = {
      line: lineId,
      mode,
      anchor: sceneValue.anchor,
      spanS: sceneValue.spanS,
      controlled: mode === "multiAll" ? null : controlled,
      edits: editsForMode(mode, sceneValue, controlled, edits),
    };
    const ended = (error: unknown) => {
      if (solveAbort.current !== abort) return;
      job.current = null;
      setSolveError(failed(error));
      setProgress(null);
      setRunning(false);
    };
    if (solver === "twoTier") {
      runSolve({ ...request, model, seed, windOn }, abort.signal)
        .then((value) => {
          if (solveAbort.current !== abort) return;
          setAnswer(value);
          setRunning(false);
        })
        .catch(ended);
      return;
    }
    // the optimizer: a job, asked until it ends; a failed ask is asked again, an unknown job ends the solve
    const ask = (id: string) => {
      if (solveAbort.current !== abort) return;
      fetchOptimizerJob(id)
        .then((status) => {
          if (solveAbort.current !== abort) return;
          setProgress(status.progress);
          if (status.state === "running") {
            window.setTimeout(() => ask(id), OPTIMIZER_POLL_MS);
            return;
          }
          job.current = null;
          setProgress(null);
          setRunning(false);
          if (status.state === "done") setAnswer(status.answer);
          else if (status.state === "failed") setSolveError(status.error);
          else setSolveError("The optimizer's job was cancelled.");
        })
        .catch((error: unknown) => {
          if (error instanceof SolveRequestError && error.status === 404) ended(error);
          else if (solveAbort.current === abort) window.setTimeout(() => ask(id), OPTIMIZER_POLL_MS);
        });
    };
    startOptimizer({ ...request, settings: optimizerSettings })
      .then(({ jobId }) => {
        if (solveAbort.current !== abort) {
          void cancelOptimizerJob(jobId).catch(() => undefined);
          return;
        }
        job.current = jobId;
        ask(jobId);
      })
      .catch(ended);
  }, [sceneValue, lineId, controlled, mode, solver, model, edits, seed, windOn, optimizerSettings, dropAnswer, failed]);

  const cancel = dropAnswer;

  // leaving the task or the airport stops a solve in flight (and its optimizer job); so does leaving the page, by a
  // beacon (a reload would otherwise leave a job the new page cannot cancel, and every start would be refused)
  useEffect(() => {
    const leaving = () => {
      if (job.current !== null) beaconCancelOptimizerJob(job.current);
    };
    window.addEventListener("pagehide", leaving);
    return () => {
      window.removeEventListener("pagehide", leaving);
      dropAnswer();
    };
  }, [dropAnswer]);

  return {
    lines, line, spanS, setSpanS, scenes, anchor, pickScene, scene, model, setModel, controlled,
    setControlled, shown, edits, editOf, setEdit, resetEdits, free, setFree, selected, select: setSelected, seed, optimizerSettings, setOptimizerSettings,
    setSeed, solve, cancel, progress, runningSinceMs, reopen, running, answer, solveError,
  };
}
