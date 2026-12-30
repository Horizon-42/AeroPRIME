import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/** The Solve session's rules (design `docs/apps/frontend/38-solve-view.md` §4): the line opened and polled, the answer dropped by
 *  any change, a stale answer ignored, a line closed by the backend opened again with the scene kept, the free switch
 *  converting the edits. The backend client answers from a script. */

const { api } = vi.hoisted(() => ({
  api: {
    fetchSolveLines: vi.fn(),
    openSolveLine: vi.fn(),
    fetchSolveScenes: vi.fn(),
    fetchSolveScene: vi.fn(),
    runSolve: vi.fn(),
    startOptimizer: vi.fn(),
    fetchOptimizerJob: vi.fn(),
    cancelOptimizerJob: vi.fn(),
    beaconCancelOptimizerJob: vi.fn(),
  },
}));
vi.mock("../../data/solve", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../data/solve")>()),
  ...api,
}));

import { DEFAULT_OPTIMIZER_SETTINGS, SolveRequestError, type SolveScene } from "../../data/solve";
import { OPTIMIZER_POLL_MS, SOLVE_LINE_POLL_MS, useSolveSession } from "../useSolveSession";

const line = (state: string) => [{ id: "L", label: "Line", state, error: null, airports: state === "ready" ? ["KRDU"] : [] }];
const start = { latDeg: 36.03, lonDeg: -78.61, heightMslM: 1220, headingDeg: 197, speedMps: 107, pathAngleDeg: 0 };
const scene = {
  airport: "KRDU", anchor: "A", spanS: 600, intervalS: 4, row0Utc: 0, t0Utc: 16, step0Utc: 0, observationS: 16,
  candidates: [], recorded: [],
  trainedRange: { turnDeg: 15, heightM: 300, speedScale: 0.1, entryShiftS: 120 },
  reference: { latDeg: 35.88, lonDeg: -78.79, metresPerDegLat: 111_319.49, metresPerDegLon: 90_197.73 },
  aircraft: [{ key: "A", callsign: "A", type: "A320", category: null, runway: "23R", role: "anchor", entryOffsetS: 0,
    start, observed: { latDeg: [], lonDeg: [], heightMslM: [] }, editable: true }],
} as unknown as SolveScene;
const answer = (seed: number) => ({ solver: "twoTier", seed, aircraft: [], recorded: [] });
const seedOf = (value: unknown) => (value as { seed: number } | null)?.seed;

const settle = () => act(async () => { await vi.advanceTimersByTimeAsync(0); });

beforeEach(() => {
  vi.useFakeTimers();
  for (const mock of Object.values(api)) mock.mockReset();
  api.fetchSolveScenes.mockResolvedValue([{ anchor: "A" }]);
  api.fetchSolveScene.mockResolvedValue(scene);
  api.openSolveLine.mockResolvedValue({ id: "L", state: "opening" });
  api.cancelOptimizerJob.mockResolvedValue({ id: "job-1", state: "cancelled", progress: null, error: null });
});
afterEach(() => vi.useRealTimers());

async function readyWithScene(solver: "twoTier" | "optimizer" = "twoTier") {
  api.fetchSolveLines.mockResolvedValue(line("ready"));
  const hook = renderHook(({ mode, solver: s }) => useSolveSession("KRDU", true, mode, s, true),
    { initialProps: { mode: "multiAll" as "multiAll" | "single", solver } });
  await settle();
  act(() => hook.result.current.pickScene("A"));
  await settle();
  return hook;
}

describe("the Solve session", () => {
  it("sends the page's wind switch with a two-tier run, and drops the answer when it is switched", async () => {
    api.fetchSolveLines.mockResolvedValue(line("ready"));
    const hook = renderHook(({ windOn }) => useSolveSession("KRDU", true, "multiAll", "twoTier", windOn),
      { initialProps: { windOn: false } });
    await settle();
    act(() => hook.result.current.pickScene("A"));
    await settle();
    api.runSolve.mockResolvedValue(answer(0));
    act(() => hook.result.current.solve());
    await settle();
    expect(api.runSolve.mock.calls[0][0]).toMatchObject({ seed: 0, windOn: false });
    expect(hook.result.current.answer).not.toBeNull();
    hook.rerender({ windOn: true });
    expect(hook.result.current.answer).toBeNull();
  });

  it("keeps a running optimizer job when the wind is switched: the optimizer flies no wind", async () => {
    api.fetchSolveLines.mockResolvedValue(line("ready"));
    const hook = renderHook(({ windOn }) => useSolveSession("KRDU", true, "multiAll", "optimizer", windOn),
      { initialProps: { windOn: true } });
    await settle();
    act(() => hook.result.current.pickScene("A"));
    await settle();
    api.startOptimizer.mockResolvedValue({ jobId: "job-1" });
    api.fetchOptimizerJob.mockResolvedValue({ id: "job-1", state: "running", progress: null, error: null });
    act(() => hook.result.current.solve());
    await settle();
    expect(api.startOptimizer).toHaveBeenCalledTimes(1);
    hook.rerender({ windOn: false });
    await settle();
    expect(api.cancelOptimizerJob).not.toHaveBeenCalled();
  });

  it("opens a closed line once, then asks again until it is ready", async () => {
    api.fetchSolveLines.mockResolvedValueOnce(line("closed")).mockResolvedValueOnce(line("opening"))
      .mockResolvedValue(line("ready"));
    const { result } = renderHook(() => useSolveSession("KRDU", true, "multiAll", "twoTier", true));
    await settle();
    expect(api.openSolveLine).toHaveBeenCalledWith("L");
    await act(async () => { await vi.advanceTimersByTimeAsync(SOLVE_LINE_POLL_MS * 2); });
    expect(result.current.line?.state).toBe("ready");
    expect(api.openSolveLine).toHaveBeenCalledTimes(1);
    expect(api.fetchSolveScenes).toHaveBeenCalledWith("L", "KRDU", 600);
  });

  it("drops the answer on a change of model, draw or edit, and ignores an answer overtaken by a later solve", async () => {
    const { result } = await readyWithScene();
    let first: (value: unknown) => void = () => undefined;
    api.runSolve.mockReturnValueOnce(new Promise((resolve) => { first = resolve; }))
      .mockResolvedValueOnce(answer(2));
    act(() => result.current.solve());
    act(() => result.current.setSeed(2));
    act(() => result.current.solve());
    await settle();
    expect(seedOf(result.current.answer)).toBe(2);
    await act(async () => { first(answer(1)); await vi.advanceTimersByTimeAsync(0); });
    expect(seedOf(result.current.answer)).toBe(2);                 // the first, stale, is not applied
    act(() => result.current.setModel("base"));
    expect(result.current.answer).toBeNull();
    api.runSolve.mockResolvedValue(answer(3));
    act(() => result.current.solve());
    await settle();
    act(() => result.current.setEdit("A", { kind: "trained", turnDeg: 5, heightM: 0, speedScale: 1, entryShiftS: 0, runway: null }));
    expect(result.current.answer).toBeNull();
  });

  it("sets the mode's own model on a change of mode", async () => {
    const hook = await readyWithScene();
    expect(hook.result.current.model).toBe("multiControl");
    hook.rerender({ mode: "single", solver: "twoTier" });
    expect(hook.result.current.model).toBe("base");
  });

  it("opens a line the backend closed again when a request finds it closed, and keeps the scene", async () => {
    const { result } = await readyWithScene();
    api.runSolve.mockRejectedValue(new SolveRequestError("model line L is closed", 503, "closed"));
    api.fetchSolveLines.mockResolvedValueOnce(line("closed")).mockResolvedValue(line("ready"));
    act(() => result.current.solve());
    await settle();
    expect(api.openSolveLine).toHaveBeenCalledWith("L");
    await act(async () => { await vi.advanceTimersByTimeAsync(SOLVE_LINE_POLL_MS); });
    expect(result.current.line?.state).toBe("ready");
    expect(result.current.anchor).toBe("A");
    expect(result.current.scene.status).toBe("ready");
  });

  it("asks again for a scene picked while the backend had closed the line, once the line is open", async () => {
    api.fetchSolveLines.mockResolvedValue(line("ready"));
    const { result } = renderHook(() => useSolveSession("KRDU", true, "multiAll", "twoTier", true));
    await settle();
    api.fetchSolveScene.mockRejectedValueOnce(new SolveRequestError("model line L is closed", 503, "closed"));
    api.fetchSolveLines.mockResolvedValueOnce(line("closed")).mockResolvedValue(line("ready"));
    act(() => result.current.pickScene("A"));
    await settle();
    expect(result.current.scene.status).toBe("error");
    expect(api.openSolveLine).toHaveBeenCalledWith("L");
    await act(async () => { await vi.advanceTimersByTimeAsync(SOLVE_LINE_POLL_MS); });
    await settle();
    expect(result.current.scene.status).toBe("ready");
    expect(result.current.anchor).toBe("A");
  });

  it("runs the optimizer as a job, asked until it ends, with the scene's request less the model and the draw", async () => {
    const { result } = await readyWithScene("optimizer");
    const done = { solver: "optimizer", aircraft: [], recorded: [], notFlown: [] };
    api.startOptimizer.mockResolvedValue({ jobId: "job-1" });
    api.fetchOptimizerJob
      .mockResolvedValueOnce({ id: "job-1", state: "running", progress: { phase: "schedule", done: 0, total: 2 }, error: null })
      .mockResolvedValueOnce({ id: "job-1", state: "done", progress: null, error: null, answer: done });
    act(() => result.current.solve());
    await settle();
    expect(api.startOptimizer).toHaveBeenCalledWith({ line: "L", mode: "multiAll", anchor: "A", spanS: 600,
      controlled: null, edits: {}, settings: DEFAULT_OPTIMIZER_SETTINGS });
    expect(result.current.running).toBe(true);
    expect(result.current.progress?.phase).toBe("schedule");
    await act(async () => { await vi.advanceTimersByTimeAsync(OPTIMIZER_POLL_MS); });
    expect(result.current.running).toBe(false);
    expect(result.current.answer).toEqual(done);
    expect(api.cancelOptimizerJob).not.toHaveBeenCalled();
  });

  it("sends the optimizer's settings as set, and a change of them drops the answer", async () => {
    const { result } = await readyWithScene("optimizer");
    const done = { solver: "optimizer", aircraft: [], recorded: [], notFlown: [] };
    api.startOptimizer.mockResolvedValue({ jobId: "job-1" });
    api.fetchOptimizerJob.mockResolvedValue({ id: "job-1", state: "done", progress: null, error: null, answer: done });
    act(() => result.current.solve());
    await settle();
    expect(result.current.answer).toEqual(done);
    const settings = { fitting: "rk4" as const, nSegPerPhase: 5, stateSubsteps: 4, maxIterations: 800 };
    act(() => result.current.setOptimizerSettings(settings));
    expect(result.current.answer).toBeNull();                            // solved under the old settings
    act(() => result.current.solve());
    await settle();
    expect(api.startOptimizer).toHaveBeenLastCalledWith(expect.objectContaining({ settings }));
  });

  it("cancels a running optimizer job on a change of solver, and says why a job failed", async () => {
    const hook = await readyWithScene("optimizer");
    api.startOptimizer.mockResolvedValue({ jobId: "job-1" });
    api.fetchOptimizerJob.mockResolvedValue({ id: "job-1", state: "running", progress: null, error: null });
    act(() => hook.result.current.solve());
    await settle();
    hook.rerender({ mode: "multiAll", solver: "twoTier" });
    expect(api.cancelOptimizerJob).toHaveBeenCalledWith("job-1");
    expect(hook.result.current.running).toBe(false);
    const asked = api.fetchOptimizerJob.mock.calls.length;
    await act(async () => { await vi.advanceTimersByTimeAsync(OPTIMIZER_POLL_MS * 3); });
    expect(api.fetchOptimizerJob.mock.calls.length).toBe(asked);          // no more asks of the cancelled job

    hook.rerender({ mode: "multiAll", solver: "optimizer" });
    api.startOptimizer.mockResolvedValue({ jobId: "job-2" });
    api.fetchOptimizerJob.mockResolvedValue({ id: "job-2", state: "failed", progress: null, error: "ValueError: no path" });
    act(() => hook.result.current.solve());
    await settle();
    expect(hook.result.current.solveError).toBe("ValueError: no path");
    api.startOptimizer.mockRejectedValue(new SolveRequestError("the optimizer is busy with job job-2", 409, null));
    act(() => hook.result.current.solve());
    await settle();
    expect(hook.result.current.solveError).toBe("the optimizer is busy with job job-2");
  });

  it("cancels a running optimizer job by a beacon when the page goes away", async () => {
    await readyWithScene("optimizer").then(async ({ result }) => {
      api.startOptimizer.mockResolvedValue({ jobId: "job-7" });
      api.fetchOptimizerJob.mockResolvedValue({ id: "job-7", state: "running", progress: null, error: null });
      act(() => result.current.solve());
      await settle();
      window.dispatchEvent(new Event("pagehide"));
      expect(api.beaconCancelOptimizerJob).toHaveBeenCalledWith("job-7");
    });
  });

  it("converts the edits at the switch: free keeps the start, trained takes the nearest", async () => {
    const { result } = await readyWithScene();
    act(() => result.current.setEdit("A", { kind: "trained", turnDeg: 10, heightM: 100, speedScale: 1, entryShiftS: 0, runway: null }));
    act(() => result.current.setFree(true));
    const free = result.current.edits.A;
    expect(free.kind).toBe("free");
    act(() => result.current.setFree(false));
    const back = result.current.edits.A;
    expect(back.kind).toBe("trained");
    expect(back.kind === "trained" && back.turnDeg).toBeCloseTo(10, 6);
  });
});
