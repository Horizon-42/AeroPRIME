/**
 * solve.ts
 * --------
 * The Solve task's two-tier model, as the backend serves it (`apps/aeroviz_backend/solve/`, design
 * `docs/apps/frontend/38-solve-view.md` §2–§3):
 *
 *   GET  /solve/lines                          the model lines: id, label, state (closed | opening | ready | failed)
 *   POST /solve/open      {line}               start a line's worker (about 8 s); 503 on any other route until ready
 *   GET  /solve/scenes?line=&airport=&span=    the scenes of an airport: each anchored on a select-day arrival
 *   GET  /solve/scene?line=&anchor=&span=      one scene: its aircraft (role, start, observed rows), candidates, traffic
 *   POST /solve/run       {line, mode, anchor, spanS, model, controlled, edits, seed, windOn}  the scene flown
 *
 * Heights are MSL; a candidate carries its HAE − MSL offset (the globe draws HAE). Times are UTC seconds.
 *
 * An edit is drawn on the page with the airport frame's own projection, which the scene gives
 * (`reference.metresPerDegLat/Lon`): east = (lon − lon0) · mLon, north = (lat − lat0) · mLat. So the page draws the
 * start the backend will fly, with no mirror of the frame.
 */

import { AEROVIZ_BACKEND_URL } from "../pilot/pilotClient";
import type { TrainingAttitude } from "./trainingAttitude";
import { TRAINING_SET_KIND_NAME } from "./trainingText";
import { wrapDegrees360 } from "../utils/procedureGeoMath";

/** The modes (design U2): one aircraft alone; one aircraft controlled in its recorded traffic; every aircraft of the
 *  scene controlled. A MIRROR of `engine.MODES` (pinned by `apps/aeroviz_backend/tests/test_solve_page_mirrors.py`). */
export const SOLVE_MODES = ["single", "multiOne", "multiAll"] as const;
export type SolveMode = typeof SOLVE_MODES[number];

/** The two-tier models (design U4). A MIRROR of `engine.MODELS` (pinned). */
export const SOLVE_MODELS = ["base", "singleControl", "multiControl"] as const;
export type SolveModel = typeof SOLVE_MODELS[number];

/** Each mode's model by default (design C4). A MIRROR of `engine.DEFAULT_MODEL` (pinned). */
export const SOLVE_DEFAULT_MODEL: Record<SolveMode, SolveModel> = {
  single: "base",
  multiOne: "singleControl",
  multiAll: "multiControl",
};

/** The spans of a scene, in seconds. A MIRROR of `engine.SPANS_S` (pinned). */
export const SOLVE_SPANS_S = [300, 600, 1200] as const;
export type SolveSpanS = typeof SOLVE_SPANS_S[number];
export const DEFAULT_SOLVE_SPAN_S: SolveSpanS = 600;

export const SOLVE_MODE_LABELS: Record<SolveMode, { short: string; title: string }> = {
  single: { short: "Single", title: "One aircraft flies alone: no other aircraft in the sky" },
  multiOne: {
    short: "One in traffic",
    title: "One aircraft is controlled; every other aircraft flies its recorded track",
  },
  multiAll: { short: "All in traffic", title: "Every aircraft of the scene is controlled together" },
};

/** The two-tier model's models by the names the Learning view gives them (the user, 2026-11-14: one name per model). */
export const SOLVE_MODEL_LABELS: Record<SolveModel, string> = {
  base: TRAINING_SET_KIND_NAME.B,
  singleControl: TRAINING_SET_KIND_NAME.C,
  multiControl: TRAINING_SET_KIND_NAME.D,
};

export type SolveLineState = "closed" | "opening" | "ready" | "failed";

export interface SolveLine {
  id: string;
  label: string;
  state: SolveLineState;
  error: string | null;
  airports: string[];
}

export interface SolveSceneSummary {
  anchor: string;
  callsign: string;
  type: string;
  row0Utc: number;
  aircraft: number;
  takenOver: number;
  runways: string[];
}

export interface SolveStart {
  latDeg: number;
  lonDeg: number;
  heightMslM: number;
  headingDeg: number;
  speedMps: number;
  pathAngleDeg: number;
}

export interface SolvePositions {
  latDeg: number[];
  lonDeg: number[];
  heightMslM: number[];
}

/** anchor: the scene's clock; joins: enters after it; takenOver: in the air at t0 (flies its record to t0, then is
 *  commanded in mode multiAll); recorded: not in the scene's commanded set. */
export type SolveRole = "anchor" | "joins" | "takenOver";

export interface SolveAircraft {
  key: string;
  callsign: string;
  type: string;
  category: string | null;
  runway: string;
  role: SolveRole;
  /** Its first predicted step after the anchor's, in seconds (negative: taken over). */
  entryOffsetS: number;
  start: SolveStart;
  observed: SolvePositions;
  editable: boolean;
}

export interface SolveTrack extends SolvePositions {
  key: string;
  callsign: string;
  category: string | null;
  runway: string;
  times: number[];
}

export interface SolveCandidate {
  index: number;
  ident: string;
  latDeg: number;
  lonDeg: number;
  courseDeg: number;
  elevationM: number;
  haeMinusMslM: number;
}

export interface SolveReference {
  latDeg: number;
  lonDeg: number;
  metresPerDegLat: number;
  metresPerDegLon: number;
}

export interface SolveTrainedRange {
  turnDeg: number;
  heightM: number;
  speedScale: number;
  entryShiftS: number;
}

export interface SolveScene {
  airport: string;
  anchor: string;
  spanS: number;
  intervalS: number;
  row0Utc: number;
  t0Utc: number;
  step0Utc: number;
  observationS: number;
  candidates: SolveCandidate[];
  trainedRange: SolveTrainedRange;
  aircraft: SolveAircraft[];
  recorded: SolveTrack[];
  reference: SolveReference;
}

export interface SolveFlown extends SolvePositions {
  key: string;
  callsign: string;
  outcome: string;
  goArounds: number;
  givenRows: number;
  startUtc: number;
  saidRunway: string | null;
  landing: { runway: string; utc: number } | null;
  loss: { utc: number; other: string | null } | null;
  trained: boolean;
  free: boolean;
  times: number[];
  /** The attitude at each point, computed by the backend as Learning's (`training_attitude.attitude_payload`): the
   *  two-tier model's observed rows in the observed flight's, its flown rows in the executor's; the optimizer's in its
   *  plant's actuators. */
  attitude: TrainingAttitude;
}

/** Who flies the scene: the two-tier model or the optimizer (the Solve task's header). */
export type SolveSolver = "twoTier" | "optimizer";

interface SolveAnswerBase {
  airport: string;
  mode: SolveMode;
  anchor: string;
  spanS: number;
  t0Utc: number;
  step0Utc: number;
  computeS: number;
  aircraft: SolveFlown[];
  recorded: SolveTrack[];
}

/** The two-tier model's answer (`engine.Line.solve`). */
export interface TwoTierAnswer extends SolveAnswerBase {
  solver: "twoTier";
  model: SolveModel;
  line: string;
  seed: number;
}

/** A commanded aircraft the optimizer did not fly (no flight model, or no path found): it flew its record, drawn with
 *  the recorded traffic. */
export interface SolveNotFlown {
  key: string;
  callsign: string;
  reason: string;
}

/** The optimizer's answer (`optimizer_job.py`): every flown aircraft lands on its threshold (no go-around). */
export interface OptimizerAnswer extends SolveAnswerBase {
  solver: "optimizer";
  notFlown: SolveNotFlown[];
}

export type SolveAnswer = TwoTierAnswer | OptimizerAnswer;

// ── edits ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/** The fields of each kind of edit: a MIRROR of `apps/aeroviz_backend/solve/worker.py` `EDIT_FIELDS` (+ `entryShiftS`,
 *  `runway`, `kind`); the worker refuses any other field by name. */

/** A trained edit: a turn about the airport reference (positive clockwise: the heading turns with it), a height change
 *  and a speed scale, each within the trained range. */
export interface TrainedEdit {
  kind: "trained";
  turnDeg: number;
  heightM: number;
  speedScale: number;
  entryShiftS: number;
  runway: string | null;
}

/** A free edit: the start where the user put it. */
export interface FreeEdit {
  kind: "free";
  latDeg: number;
  lonDeg: number;
  headingDeg: number;
  heightMslM: number;
  speedMps: number;
  entryShiftS: number;
  runway: string | null;
}

export type SolveEdit = TrainedEdit | FreeEdit;

export const NO_TRAINED_EDIT: TrainedEdit = {
  kind: "trained", turnDeg: 0, heightM: 0, speedScale: 1, entryShiftS: 0, runway: null,
};

/** Whether an edit changes nothing (it is then not sent). */
export function isNoEdit(edit: SolveEdit): boolean {
  return edit.kind === "trained" && edit.turnDeg === 0 && edit.heightM === 0 && edit.speedScale === 1
    && edit.entryShiftS === 0 && edit.runway === null;
}

/** The free edit at the start a trained edit gives (the switch to free editing keeps what is on the map). */
export function freeEditOf(start: SolveStart, edit: SolveEdit, reference: SolveReference): FreeEdit {
  if (edit.kind === "free") return edit;
  const moved = editedStart(start, edit, reference);
  return {
    kind: "free", latDeg: moved.latDeg, lonDeg: moved.lonDeg, headingDeg: moved.headingDeg,
    heightMslM: moved.heightMslM, speedMps: moved.speedMps, entryShiftS: edit.entryShiftS, runway: edit.runway,
  };
}

/** A free edit back in the trained range: the nearest trained edit (the turn about the reference to the free edit's
 *  bearing, its height and speed clipped). */
export function trainedEditOf(start: SolveStart, edit: SolveEdit, reference: SolveReference,
  range: SolveTrainedRange): TrainedEdit {
  if (edit.kind === "trained") return edit;
  const [e0, n0] = horizontalOf(start.latDeg, start.lonDeg, reference);
  const [e1, n1] = horizontalOf(edit.latDeg, edit.lonDeg, reference);
  const turn = wrap180(compassBearingDeg(e1, n1) - compassBearingDeg(e0, n0));
  return {
    kind: "trained",
    turnDeg: clampTo(turn, range.turnDeg),
    heightM: clampTo(edit.heightMslM - start.heightMslM, range.heightM),
    speedScale: 1 + clampTo(edit.speedMps / start.speedMps - 1, range.speedScale),
    entryShiftS: clampTo(edit.entryShiftS, range.entryShiftS),
    runway: edit.runway,
  };
}

/** The start an edit gives (the backend's `Move`, turned about the reference, then shifted). */
export function editedStart(start: SolveStart, edit: SolveEdit, reference: SolveReference): SolveStart {
  if (edit.kind === "free") {
    return { ...start, latDeg: edit.latDeg, lonDeg: edit.lonDeg, headingDeg: edit.headingDeg,
      heightMslM: edit.heightMslM, speedMps: edit.speedMps };
  }
  const [e, n] = horizontalOf(start.latDeg, start.lonDeg, reference);
  const [te, tn] = turnedClockwise(e, n, edit.turnDeg);
  const [latDeg, lonDeg] = latLonOf(te, tn, reference);
  return { ...start, latDeg, lonDeg, headingDeg: wrapDegrees360(start.headingDeg + edit.turnDeg),
    heightMslM: start.heightMslM + edit.heightM, speedMps: start.speedMps * edit.speedScale };
}

/** Whether an edit is inside the trained range (a free edit is checked by what it amounts to). */
export function editInTrainedRange(start: SolveStart, edit: SolveEdit, reference: SolveReference,
  range: SolveTrainedRange): boolean {
  if (Math.abs(edit.entryShiftS) > range.entryShiftS + 1e-9) return false;
  if (edit.kind === "trained") return true;
  const nearest = trainedEditOf(start, edit, reference, range);
  const back = editedStart(start, nearest, reference);
  const [e0, n0] = horizontalOf(back.latDeg, back.lonDeg, reference);
  const [e1, n1] = horizontalOf(edit.latDeg, edit.lonDeg, reference);
  return Math.hypot(e1 - e0, n1 - n0) < 1
    && Math.abs(wrap180(edit.headingDeg - back.headingDeg)) < 0.05
    && Math.abs(edit.heightMslM - back.heightMslM) < 0.01
    && Math.abs(edit.speedMps - back.speedMps) < 0.001;
}

/** A start's move as the backend reads an edit (`engine.edit_of` → `autopilot.start.Move`): a turn about the airport
 *  reference, then a shift, a height change and a speed scale. */
export interface SolveMove {
  turnDeg: number;
  shiftEastM: number;
  shiftNorthM: number;
  heightM: number;
  speedScale: number;
}

export function moveOf(start: SolveStart, edit: SolveEdit, reference: SolveReference): SolveMove {
  if (edit.kind === "trained") {
    return { turnDeg: edit.turnDeg, shiftEastM: 0, shiftNorthM: 0, heightM: edit.heightM, speedScale: edit.speedScale };
  }
  const turnDeg = wrap180(edit.headingDeg - start.headingDeg);
  const [e0, n0] = horizontalOf(start.latDeg, start.lonDeg, reference);
  const [e1, n1] = horizontalOf(edit.latDeg, edit.lonDeg, reference);
  const [te, tn] = turnedClockwise(e0, n0, turnDeg);
  return { turnDeg, shiftEastM: e1 - te, shiftNorthM: n1 - tn, heightM: edit.heightMslM - start.heightMslM,
    speedScale: edit.speedMps / start.speedMps };
}

/** An aircraft's observed rows (its last row its start) moved as the backend moves them (a drawing of
 *  `autopilot.start.moved_signals`: turned, shifted, raised, then stretched about the last row by the speed scale). */
export function movedRows(rows: SolvePositions, move: SolveMove, reference: SolveReference): SolvePositions {
  const count = rows.latDeg.length;
  const e: number[] = [];
  const n: number[] = [];
  const h: number[] = [];
  for (let i = 0; i < count; i += 1) {
    const [e0, n0] = horizontalOf(rows.latDeg[i], rows.lonDeg[i], reference);
    const [te, tn] = turnedClockwise(e0, n0, move.turnDeg);
    e.push(te + move.shiftEastM);
    n.push(tn + move.shiftNorthM);
    h.push(rows.heightMslM[i] + move.heightM);
  }
  const out: SolvePositions = { latDeg: [], lonDeg: [], heightMslM: [] };
  const last = count - 1;
  for (let i = 0; i < count; i += 1) {
    const k = move.speedScale;
    const [latDeg, lonDeg] = latLonOf(e[last] + k * (e[i] - e[last]), n[last] + k * (n[i] - n[last]), reference);
    out.latDeg.push(latDeg);
    out.lonDeg.push(lonDeg);
    out.heightMslM.push(h[last] + k * (h[i] - h[last]));
  }
  return out;
}

/** The airport's HAE − MSL (the globe draws HAE): the candidates' mean; the geoid moves a few centimetres across an
 *  airport, and every height drawn here is MSL plus it. */
export function sceneHaeMinusMslM(scene: Pick<SolveScene, "candidates">): number {
  return scene.candidates.reduce((sum, c) => sum + c.haeMinusMslM, 0) / scene.candidates.length;
}

/** One colour an aircraft of a scene, by its place in the scene (never pink: the recorded traffic's; never red: a
 *  failure's). */
export const SOLVE_AIRCRAFT_COLORS = ["#38bdf8", "#fbbf24", "#a3e635", "#a78bfa", "#fb923c", "#2dd4bf", "#60a5fa",
  "#e5e7eb"] as const;

export function solveColorOf(scene: SolveScene, key: string): string {
  const index = scene.aircraft.findIndex((a) => a.key === key);
  return SOLVE_AIRCRAFT_COLORS[(index < 0 ? 0 : index) % SOLVE_AIRCRAFT_COLORS.length];
}

/** An entry shift on the row grid: a whole number of Δ. */
export function snapShiftS(shiftS: number, intervalS: number): number {
  return Math.round(shiftS / intervalS) * intervalS;
}

/** The entry shifts an aircraft may take in mode multiAll: its entry stays in the scene's [0, span) — the highest a
 *  whole number of Δ that keeps it below the span (an entry is not on the Δ grid). */
export function shiftBoundsS(aircraft: SolveAircraft, scene: SolveScene): [number, number] {
  const step = scene.intervalS;
  return [-aircraft.entryOffsetS, Math.ceil((scene.spanS - aircraft.entryOffsetS) / step) * step - step];
}

export function horizontalOf(latDeg: number, lonDeg: number, reference: SolveReference): [number, number] {
  return [(lonDeg - reference.lonDeg) * reference.metresPerDegLon, (latDeg - reference.latDeg) * reference.metresPerDegLat];
}

export function latLonOf(eastM: number, northM: number, reference: SolveReference): [number, number] {
  return [reference.latDeg + northM / reference.metresPerDegLat, reference.lonDeg + eastM / reference.metresPerDegLon];
}

/** A point turned clockwise (seen from above) about the origin: the backend's `moved_signals`. */
export function turnedClockwise(e: number, n: number, turnDeg: number): [number, number] {
  const c = Math.cos(turnDeg * Math.PI / 180);
  const s = Math.sin(turnDeg * Math.PI / 180);
  return [e * c + n * s, n * c - e * s];
}

export function compassBearingDeg(e: number, n: number): number {
  return wrapDegrees360(Math.atan2(e, n) * 180 / Math.PI);
}

export function wrap180(deg: number): number {
  return wrapDegrees360(deg + 180) - 180;
}

function clampTo(value: number, bound: number): number {
  return Math.max(-bound, Math.min(bound, value));
}

// ── the backend ───────────────────────────────────────────────────────────────────────────────────────────────────

/** An answer of the Solve routes that is not 200: its status, and the line's state for a 503. */
export class SolveRequestError extends Error {
  readonly status: number;
  readonly state: SolveLineState | null;

  constructor(message: string, status: number, state: SolveLineState | null) {
    super(message);
    this.name = "SolveRequestError";
    this.status = status;
    this.state = state;
  }
}

async function solveFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${AEROVIZ_BACKEND_URL}${path}`, init);
  const text = await response.text();
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    throw new SolveRequestError(`HTTP ${response.status} from ${path}: not JSON`, response.status, null);
  }
  if (!response.ok) {
    const record = body as { error?: unknown; state?: unknown };
    const message = typeof record.error === "string" ? record.error : `HTTP ${response.status} from ${path}`;
    const state = typeof record.state === "string" ? record.state as SolveLineState : null;
    throw new SolveRequestError(message, response.status, state);
  }
  return body as T;
}

function post<T>(path: string, payload: unknown, signal?: AbortSignal): Promise<T> {
  return solveFetch<T>(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload), signal,
  });
}

export async function fetchSolveLines(): Promise<SolveLine[]> {
  return (await solveFetch<{ lines: SolveLine[] }>("/solve/lines")).lines;
}

export function openSolveLine(line: string): Promise<{ id: string; state: SolveLineState }> {
  return post("/solve/open", { line });
}

export async function fetchSolveScenes(line: string, airport: string, spanS: number): Promise<SolveSceneSummary[]> {
  const query = new URLSearchParams({ line, airport, span: String(spanS) });
  return (await solveFetch<{ scenes: SolveSceneSummary[] }>(`/solve/scenes?${query}`)).scenes;
}

export function fetchSolveScene(line: string, anchor: string, spanS: number): Promise<SolveScene> {
  const query = new URLSearchParams({ line, anchor, span: String(spanS) });
  return solveFetch<SolveScene>(`/solve/scene?${query}`);
}

export interface SolveRunRequest {
  line: string;
  mode: SolveMode;
  anchor: string;
  spanS: number;
  model: SolveModel;
  controlled: string | null;
  edits: Record<string, SolveEdit>;
  seed: number;
  /** The page's wind switch (`AppContext.windOn`): off, the model's wind inputs and the executor's wind are zero (an
   *  air-referenced line; a ground-referenced one flies the same either way). */
  windOn: boolean;
}

export function runSolve(request: SolveRunRequest, signal?: AbortSignal): Promise<TwoTierAnswer> {
  return post<TwoTierAnswer>("/solve/run", request, signal);
}

/** The optimizer's collocation defects (`optimizer_settings.py`). A MIRROR of `optimization_run_config.FITTING_SCHEMES`'s
 *  keys (pinned by `apps/aeroviz_backend/tests/test_solve_page_mirrors.py`). */
export const OPTIMIZER_FITTINGS = ["hs", "trapezoidal", "rk4"] as const;
export type OptimizerFitting = typeof OPTIMIZER_FITTINGS[number];

export const OPTIMIZER_FITTING_LABELS: Record<OptimizerFitting, { short: string; title: string }> = {
  hs: { short: "Hermite–Simpson", title: "Cubic between the nodes, 4th order: the batch's method" },
  trapezoidal: {
    short: "Trapezoidal",
    title: "Linear between the nodes, 2nd order: cheaper, but its replay can drift far from the plan",
  },
  rk4: { short: "RK4", title: "An explicit 4th-order step a segment (the replay's own one-step map)" },
};

/** The optimizer's settings (`optimizer_settings.py`): the collocation defect, the control segments a procedure leg, the
 *  state nodes a control segment (null: the optimizer's, about a 3 s step, at most 16) and IPOPT's iteration cap. */
export interface OptimizerSettings {
  fitting: OptimizerFitting;
  nSegPerPhase: number;
  stateSubsteps: number | null;
  maxIterations: number;
}

/** The library's defaults. A MIRROR of `scenario_solve.DEFAULT_FITTING`, `DEFAULT_N_SEG_PER_PHASE` and
 *  `DEFAULT_MAX_ITERATIONS` (pinned). */
export const DEFAULT_OPTIMIZER_SETTINGS: OptimizerSettings = { fitting: "hs", nSegPerPhase: 3, stateSubsteps: null, maxIterations: 3000 };

/** The optimizer's request: the two-tier one without the model, the seed (it draws nothing) and the wind switch (it flies
 *  without wind), with its settings. */
export type OptimizerRequest = Omit<SolveRunRequest, "model" | "seed" | "windOn"> & { settings: OptimizerSettings };

/** What the optimizer job is doing: its phase, and how many of its aircraft are done (`total` null before it knows). */
export interface OptimizerProgress {
  phase: string;
  done: number;
  total: number | null;
}

/** An optimizer job (`optimizer_jobs.py`): running (with its progress), done (with the answer), failed (with the
 *  reason) or cancelled. */
export type OptimizerJob =
  | { id: string; state: "running" | "cancelled"; progress: OptimizerProgress | null; error: null }
  | { id: string; state: "done"; progress: OptimizerProgress | null; error: null; answer: OptimizerAnswer }
  | { id: string; state: "failed"; progress: OptimizerProgress | null; error: string };

/** Start the optimizer on an edited scene; one job at a time a backend (a second start is a 409). */
export function startOptimizer(request: OptimizerRequest): Promise<{ jobId: string }> {
  return post("/solve/optimize", request);
}

export function fetchOptimizerJob(jobId: string): Promise<OptimizerJob> {
  return solveFetch<OptimizerJob>(`/solve/optimize/${encodeURIComponent(jobId)}`);
}

export function cancelOptimizerJob(jobId: string): Promise<OptimizerJob> {
  return post(`/solve/optimize/${encodeURIComponent(jobId)}/cancel`, {});
}

/** Cancel a job as the page goes away (a reload, a closed tab): a beacon, the one request a leaving page still sends. */
export function beaconCancelOptimizerJob(jobId: string): void {
  navigator.sendBeacon(`${AEROVIZ_BACKEND_URL}/solve/optimize/${encodeURIComponent(jobId)}/cancel`);
}

/** What an aircraft takes in a mode (design §2; the backend's `engine._edited_window`): its start and runway — the
 *  controlled aircraft (single, multiOne) or every aircraft not taken over (multiAll); its entry time — an aircraft
 *  that joins and is not the controlled one (multiOne: it flies its record; multiAll: it is commanded). The anchor's
 *  entry and a taken-over aircraft's never move. The panel, the strip, the globe and the request all read this. */
export function takesHere(aircraft: SolveAircraft, mode: SolveMode, controlled: string | null): { start: boolean; entry: boolean } {
  const start = mode === "multiAll" ? aircraft.editable : aircraft.key === controlled;
  const entry = aircraft.role === "joins" && (mode === "multiAll" || (mode === "multiOne" && aircraft.key !== controlled));
  return { start, entry };
}

/** The entry shifts an aircraft may take: inside the scene in multiAll; within the trained range unless editing
 *  freely; whole Δ. */
export function entryBoundsS(aircraft: SolveAircraft, scene: SolveScene, mode: SolveMode, free: boolean): [number, number] {
  const [low, high] = mode === "multiAll" ? shiftBoundsS(aircraft, scene) : [-scene.spanS, scene.spanS];
  const bound = free ? Number.POSITIVE_INFINITY : scene.trainedRange.entryShiftS;
  const step = scene.intervalS;
  return [Math.ceil(Math.max(low, -bound) / step) * step, Math.floor(Math.min(high, bound) / step) * step];
}

/** The edits a mode sends (design §2): only aircraft it flies, only what they take (`takesHere`), an entry shift held
 *  inside its bounds (a shift kept from another mode is moved to the nearest it may take), no empty edit. A shift past
 *  the trained range goes as a free edit at the aircraft's own start, exactly (the backend reads its move as none). */
export function editsForMode(mode: SolveMode, scene: SolveScene, controlled: string,
  edits: Record<string, SolveEdit>): Record<string, SolveEdit> {
  const out: Record<string, SolveEdit> = {};
  for (const aircraft of scene.aircraft) {
    const edit = edits[aircraft.key];
    if (!edit) continue;
    const takes = takesHere(aircraft, mode, controlled);
    let shift = 0;
    if (takes.entry) {
      const [low, high] = entryBoundsS(aircraft, scene, mode, true);
      shift = Math.max(low, Math.min(high, edit.entryShiftS));
    }
    const own: SolveEdit = takes.start ? { ...edit, entryShiftS: shift } : { ...NO_TRAINED_EDIT, entryShiftS: shift };
    if (isNoEdit(own)) continue;
    if (own.kind === "trained" && Math.abs(own.entryShiftS) > scene.trainedRange.entryShiftS) {
      const unmoved = own.turnDeg === 0 && own.heightM === 0 && own.speedScale === 1;
      const at = unmoved ? aircraft.start : editedStart(aircraft.start, own, scene.reference);
      out[aircraft.key] = { kind: "free", latDeg: at.latDeg, lonDeg: at.lonDeg, headingDeg: at.headingDeg,
        heightMslM: at.heightMslM, speedMps: at.speedMps, entryShiftS: own.entryShiftS, runway: own.runway };
    } else {
      out[aircraft.key] = own;
    }
  }
  return out;
}

/** A plain name for an outcome (the judge's and `lost_separation`); an unknown one is shown as it is. */
export function solveOutcomeLabel(outcome: string): string {
  const names: Record<string, string> = {
    landed: "Landed",
    landing_failed: "Landing failed",
    crossed_other_runway: "Crossed another runway",
    ground_contact: "Ground contact",
    timeout: "Did not land in time",
    dynamics_failure: "Flight model failed",
    lost_separation: "Lost separation",
  };
  return names[outcome] ?? outcome;
}

export function utcClock(utcS: number): string {
  return new Date(utcS * 1000).toISOString().slice(11, 19);
}

export function utcDay(utcS: number): string {
  return new Date(utcS * 1000).toISOString().slice(0, 10);
}
