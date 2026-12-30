import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * The Solve dock's layout (the user, 2026-11-03): a picked scene reads as one line; the aircraft are listed read-only;
 * the ONE place to edit them is the editor, opened by "Edit initial state…" only; a solve collapses it to its header
 * (the edits kept, one click to expand), its ✕ closes it; the globe's handles follow it (``editing``); the bottom bar
 * plays only an answer (``solvePlayable``).
 */

const { app, layer, session } = vi.hoisted(() => ({
  app: { activeAirportCode: "KRDU", setSolvePlayable: vi.fn() },
  layer: { last: null as null | { editing: boolean; showLabels: boolean } },
  session: { current: null as unknown },
}));

vi.mock("../../context/AppContext", () => ({ useApp: () => app }));
vi.mock("../../hooks/useSolveSceneLayer", () => ({
  useSolveSceneLayer: (params: { editing: boolean; showLabels: boolean }) => { layer.last = params; },
}));
vi.mock("../../hooks/useSolveSession", () => ({
  useSolveSession: () => session.current,
  controllable: (aircraft: { role: string }) => aircraft.role !== "takenOver",
}));

import { DEFAULT_OPTIMIZER_SETTINGS, NO_TRAINED_EDIT, type SolveScene } from "../../data/solve";
import SolvePanel from "../SolvePanel";

const start = { latDeg: 36.03, lonDeg: -78.61, heightMslM: 1220, headingDeg: 197, speedMps: 107, pathAngleDeg: -1 };
const aircraft = (key: string, role: string, entryOffsetS: number) => ({
  key, callsign: key, type: "A320", category: null, runway: "23R", role, entryOffsetS, start,
  observed: { latDeg: [], lonDeg: [], heightMslM: [] }, editable: true,
});
const scene = {
  airport: "KRDU", anchor: "DAL1", spanS: 600, intervalS: 4, row0Utc: 1_752_840_000, t0Utc: 1_752_840_016,
  step0Utc: 1_752_840_000, observationS: 16, candidates: [{ ident: "23R", haeMinusMslM: -33 }], recorded: [],
  trainedRange: { turnDeg: 15, heightM: 300, speedScale: 0.1, entryShiftS: 120 },
  reference: { latDeg: 35.88, lonDeg: -78.79, metresPerDegLat: 111_319.49, metresPerDegLon: 90_197.73 },
  aircraft: [aircraft("DAL1", "anchor", 0), aircraft("SKW2", "joins", 40)],
} as unknown as SolveScene;

function sessionDouble(answer: unknown = null) {
  return {
    lines: { status: "ready", value: [] }, line: { id: "l", label: "L", state: "ready", error: null, airports: ["KRDU"] },
    spanS: 600, setSpanS: vi.fn(),
    scenes: { status: "ready", value: [{ anchor: "DAL1", callsign: "DAL1", type: "A320", row0Utc: scene.row0Utc,
      aircraft: 2, takenOver: 0, runways: ["23R"] }] },
    anchor: "DAL1", pickScene: vi.fn(), scene: { status: "ready", value: scene },
    model: "multiControl", setModel: vi.fn(), controlled: "DAL1", setControlled: vi.fn(), shown: scene.aircraft,
    edits: {}, editOf: () => NO_TRAINED_EDIT, setEdit: vi.fn(), resetEdits: vi.fn(), free: false, setFree: vi.fn(),
    selected: "DAL1", select: vi.fn(), seed: 0, setSeed: vi.fn(), solve: vi.fn(), cancel: vi.fn(),
    optimizerSettings: DEFAULT_OPTIMIZER_SETTINGS, setOptimizerSettings: vi.fn(),
    progress: null, runningSinceMs: null, reopen: vi.fn(), running: false, answer, solveError: null,
  };
}

const editor = () => screen.queryByRole("region", { name: "Initial state" });

describe("SolvePanel", () => {
  beforeEach(() => {
    session.current = sessionDouble();
    app.setSolvePlayable.mockClear();
    layer.last = null;
  });

  it("shows the picked scene as one line, the aircraft read-only, and no editor until its button", () => {
    render(<SolvePanel mode="multiAll" solver="twoTier" />);
    expect(screen.getByRole("button", { name: "Change scene" })).toBeTruthy();
    expect(screen.queryByRole("listbox", { name: "Scenes" })).toBeNull();
    expect(screen.queryByRole("slider")).toBeNull();
    expect(editor()).toBeNull();
    expect(layer.last?.editing).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Edit initial state…" }));
    expect(editor()).not.toBeNull();
    expect(within(editor()!).getAllByRole("slider")).toHaveLength(3);
    expect(within(editor()!).getByRole("combobox")).toBeTruthy();                    // the runway
    expect(within(editor()!).getByRole("group", { name: "Entry times" })).toBeTruthy();
    expect(layer.last?.editing).toBe(true);
  });

  it("collapses the editor on Solve, keeps it one click away, and closes it on ✕", () => {
    const current = session.current as ReturnType<typeof sessionDouble>;
    render(<SolvePanel mode="multiAll" solver="twoTier" />);
    fireEvent.click(screen.getByRole("button", { name: "Edit initial state…" }));
    fireEvent.click(screen.getByRole("button", { name: "Solve" }));
    expect(current.solve).toHaveBeenCalledTimes(1);
    expect(editor()).not.toBeNull();
    expect(within(editor()!).queryByRole("slider")).toBeNull();
    expect(layer.last?.editing).toBe(false);
    fireEvent.click(within(editor()!).getByRole("button", { name: /Expand/ }));
    expect(within(editor()!).getAllByRole("slider")).toHaveLength(3);
    fireEvent.click(within(editor()!).getByRole("button", { name: "Close" }));
    expect(editor()).toBeNull();
  });

  it("opens without the globe's labels, turned on and off by the Labels switch", () => {
    render(<SolvePanel mode="multiAll" solver="twoTier" />);
    expect(layer.last?.showLabels).toBe(false);
    fireEvent.click(screen.getByRole("checkbox", { name: "Labels" }));
    expect(layer.last?.showLabels).toBe(true);
    fireEvent.click(screen.getByRole("checkbox", { name: "Labels" }));
    expect(layer.last?.showLabels).toBe(false);
  });

  it("says who computes and for how long, for the model as for the optimizer", () => {
    session.current = { ...sessionDouble(), running: true, runningSinceMs: Date.now() - 1500 };
    const { unmount } = render(<SolvePanel mode="multiAll" solver="twoTier" />);
    expect(screen.getByRole("status").textContent).toMatch(/^All Commanded: computing · 1\.[5-9] s$/);
    unmount();
    session.current = { ...sessionDouble(), running: true, runningSinceMs: Date.now() - 1500,
      progress: { phase: "optimizing", done: 1, total: 3 } };
    render(<SolvePanel mode="multiAll" solver="optimizer" />);
    expect(screen.getByRole("status").textContent).toMatch(/^Optimizer: optimizing · 1 of 3 aircraft done · 1\.[5-9] s$/);
  });

  it("offers the optimizer's collocation method on one line and its mesh and IPOPT cap folded under one chip", () => {
    const current = session.current as ReturnType<typeof sessionDouble>;
    render(<SolvePanel mode="multiAll" solver="optimizer" />);
    const method = screen.getByRole("combobox", { name: /Collocation/ }) as HTMLSelectElement;
    expect([...method.options].map((o) => o.value)).toEqual(["hs", "trapezoidal", "rk4"]);
    expect(method.value).toBe("hs");
    expect(screen.queryByText("Segments / leg")).toBeNull();                         // folded
    fireEvent.change(method, { target: { value: "trapezoidal" } });
    expect(current.setOptimizerSettings).toHaveBeenLastCalledWith({ ...DEFAULT_OPTIMIZER_SETTINGS, fitting: "trapezoidal" });
    fireEvent.click(screen.getByRole("button", { name: /Mesh/ }));
    expect(screen.getByText("Segments / leg")).toBeTruthy();
    expect(screen.getByText("Max iterations")).toBeTruthy();
    fireEvent.change(screen.getByRole("combobox", { name: /Substeps/ }), { target: { value: "6" } });
    expect(current.setOptimizerSettings).toHaveBeenLastCalledWith({ ...DEFAULT_OPTIMIZER_SETTINGS, stateSubsteps: 6 });
  });

  it("asks the two-tier model for no optimizer settings", () => {
    render(<SolvePanel mode="multiAll" solver="twoTier" />);
    expect(screen.queryByRole("combobox", { name: /Collocation/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /Mesh/ })).toBeNull();
  });

  it("tells the bottom bar there is something to play only when an answer is on screen, and nothing once it goes", () => {
    const { rerender, unmount } = render(<SolvePanel mode="multiAll" solver="twoTier" />);
    expect(app.setSolvePlayable).toHaveBeenLastCalledWith(false);
    session.current = sessionDouble({ solver: "twoTier", model: "multiControl", aircraft: [], recorded: [], computeS: 1.2 });
    rerender(<SolvePanel mode="multiAll" solver="twoTier" />);
    expect(app.setSolvePlayable).toHaveBeenLastCalledWith(true);
    unmount();
    expect(app.setSolvePlayable).toHaveBeenLastCalledWith(false);
  });

  it("opens the scene list on Change scene, closes it on a pick", () => {
    const current = session.current as ReturnType<typeof sessionDouble>;
    render(<SolvePanel mode="multiAll" solver="twoTier" />);
    fireEvent.click(screen.getByRole("button", { name: "Change scene" }));
    fireEvent.click(within(screen.getByRole("listbox", { name: "Scenes" })).getByRole("option"));
    expect(current.pickScene).toHaveBeenCalledWith("DAL1");
    expect(screen.queryByRole("listbox", { name: "Scenes" })).toBeNull();
  });

  it("closes the editor with the scene it was opened on", () => {
    const { rerender } = render(<SolvePanel mode="multiAll" solver="twoTier" />);
    fireEvent.click(screen.getByRole("button", { name: "Edit initial state…" }));
    expect(editor()).not.toBeNull();
    session.current = { ...sessionDouble(), anchor: "SKW2" };
    rerender(<SolvePanel mode="multiAll" solver="twoTier" />);
    expect(editor()).toBeNull();
  });

  it("shows the start a mode flies: an edit kept for another controlled aircraft is not shown", () => {
    const turned = { kind: "trained", turnDeg: 10, heightM: 0, speedScale: 1, entryShiftS: 0, runway: null };
    session.current = { ...sessionDouble(), controlled: "SKW2", edits: { DAL1: turned },
      editOf: (key: string) => key === "DAL1" ? turned : NO_TRAINED_EDIT };
    render(<SolvePanel mode="multiOne" solver="twoTier" />);
    fireEvent.click(screen.getByRole("button", { name: "Edit initial state…" }));
    const state = within(editor()!).getByLabelText("Start state");
    expect(within(state).getByText("197°")).toBeTruthy();
    expect(within(state).getByText("within the trained range")).toBeTruthy();
  });
});
