import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * The Solve task's header (Mode × Solver) through the dock: one Solve panel for both solvers (a stand-in here), which
 * keeps its scene across a switch; the PilotPanel hidden in Solve, keeping what was set up in Fly.
 */

const { app, mounts } = vi.hoisted(() => ({
  app: {
    mode: "optimize" as string,
    activeAirportCode: "KRDU",
  },
  mounts: { pilot: 0, solve: 0 },
}));

vi.mock("../../context/AppContext", () => ({ useApp: () => app }));
vi.mock("../ControlPanel", () => ({ default: () => <div>CONTROL_PANEL</div> }));
vi.mock("../FlightTable", () => ({ default: () => <div>FLIGHTS</div> }));
vi.mock("../EvaluationSummary", () => ({ default: () => <div>EVAL_SUMMARY</div> }));
vi.mock("../TrainingPanel", () => ({ default: () => <div>TRAINING_PANEL</div> }));
// A stand-in with a state of its own, as the real panel has (the aircraft set up in Fly).
vi.mock("../PilotPanel", async () => {
  const { useEffect, useState } = await import("react");
  return {
    default: ({ hidden = false }: { hidden?: boolean }) => {
      const [setup, setSetup] = useState(0);
      useEffect(() => { mounts.pilot += 1; }, []);
      return (
        <div hidden={hidden} data-testid="pilot-panel">
          PILOT:{hidden ? "hidden" : "shown"}
          <button type="button" onClick={() => setSetup((n) => n + 1)}>set up</button>
          <output>setup {setup}</output>
        </div>
      );
    },
  };
});
// The Solve panel's stand-in: its mode and solver, and a state of its own (the scene picked).
vi.mock("../SolvePanel", async () => {
  const { useEffect, useState } = await import("react");
  return {
    default: ({ mode, solver }: { mode: string; solver: string }) => {
      const [picked, setPicked] = useState(0);
      useEffect(() => { mounts.solve += 1; }, []);
      return (
        <div data-testid="solve-panel">
          SOLVE:{mode}:{solver}
          <button type="button" onClick={() => setPicked((n) => n + 1)}>pick a scene</button>
          <output>picked {picked}</output>
        </div>
      );
    },
  };
});

import WorkbenchLeftDock from "../WorkbenchLeftDock";

const dock = () => <WorkbenchLeftDock flightIds={[]} flightSummaries={{}} />;
const checked = (group: string) => screen.getByRole("radiogroup", { name: group })
  .querySelector("[aria-checked='true']")?.textContent;
const show = (mode: string) => { app.mode = mode; };

beforeEach(() => {
  mounts.pilot = 0;
  mounts.solve = 0;
  app.mode = "optimize";
  app.activeAirportCode = "KRDU";
});

describe("the Solve task's header", () => {
  it("offers three modes and two solvers; all in traffic with the two-tier model by default", () => {
    render(dock());
    const names = (group: string) => Array.from(screen.getByRole("radiogroup", { name: group })
      .querySelectorAll("[role='radio']")).map((node) => node.textContent);
    expect(names("Mode")).toEqual(["Single", "One in traffic", "All in traffic"]);
    expect(names("Solver")).toEqual(["Two-tier model", "Optimizer"]);
    expect(checked("Mode")).toBe("All in traffic");
    expect(checked("Solver")).toBe("Two-tier model");
    expect(screen.getByText("SOLVE:multiAll:twoTier", { exact: false })).toBeTruthy();
    expect(screen.getByTestId("pilot-panel").hidden).toBe(true);
  });

  it("gives one Solve panel the mode and the solver, and keeps its scene across both switches", () => {
    render(dock());
    fireEvent.click(screen.getByRole("button", { name: "pick a scene" }));
    fireEvent.click(screen.getByRole("radio", { name: "Single" }));
    expect(screen.getByText("SOLVE:single:twoTier", { exact: false })).toBeTruthy();
    fireEvent.click(screen.getByRole("radio", { name: "Optimizer" }));
    expect(screen.getByText("SOLVE:single:optimizer", { exact: false })).toBeTruthy();
    fireEvent.click(screen.getByRole("radio", { name: "One in traffic" }));
    expect(screen.getByText("SOLVE:multiOne:optimizer", { exact: false })).toBeTruthy();
    expect(screen.getByText("picked 1")).toBeTruthy();
    expect(screen.getByTestId("pilot-panel").hidden).toBe(true);
    expect(mounts.solve).toBe(1);
  });

  it("opens another airport's Solve panel afresh", () => {
    const { rerender } = render(dock());
    fireEvent.click(screen.getByRole("button", { name: "pick a scene" }));
    app.activeAirportCode = "KSJC";
    rerender(dock());
    expect(screen.getByText("picked 0")).toBeTruthy();
    expect(mounts.solve).toBe(2);
  });

  it("never loses what was set up in the PilotPanel: Fly → Solve → Fly, on one instance", () => {
    show("fly");
    const { rerender } = render(dock());
    fireEvent.click(screen.getByRole("button", { name: "set up" }));
    fireEvent.click(screen.getByRole("button", { name: "set up" }));
    expect(screen.getByText("setup 2")).toBeTruthy();
    show("optimize");
    rerender(dock());
    fireEvent.click(screen.getByRole("radio", { name: "Optimizer" }));
    expect(screen.getByTestId("pilot-panel").hidden).toBe(true);
    show("fly");
    rerender(dock());
    expect(screen.getByTestId("pilot-panel").hidden).toBe(false);
    expect(screen.getByText("PILOT:shown", { exact: false })).toBeTruthy();
    expect(screen.getByText("setup 2")).toBeTruthy();
    expect(mounts.pilot).toBe(1);
  });

  it("is Solve's alone: Fly has no header and no Solve panel, Evaluate neither", () => {
    show("fly");
    const { rerender } = render(dock());
    expect(screen.getByText("PILOT:shown", { exact: false })).toBeTruthy();
    expect(screen.queryByRole("radiogroup", { name: "Mode" })).toBeNull();
    expect(screen.queryByTestId("solve-panel")).toBeNull();
    show("evaluation");
    rerender(dock());
    expect(screen.queryByRole("radiogroup", { name: "Mode" })).toBeNull();
    expect(screen.getByText("CONTROL_PANEL")).toBeTruthy();
  });
});
