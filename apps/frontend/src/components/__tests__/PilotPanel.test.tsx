import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { PilotCommand, PilotResetState } from "../../pilot/pilotClient";
import PilotPanel from "../PilotPanel";
import type { LiveClock } from "../../utils/liveClock";
import { B763_CONFIG, FLY_CATALOG } from "../../pilot/__tests__/aircraftCatalog.fixture";


const mocks = vi.hoisted(() => ({
  airport: { code: "KRDU", lon: -78.7873, lat: 35.878659, height: 15000 },
  fetchFlyCatalog: vi.fn(),
  resetPilotSimulation: vi.fn(),
  stepPilotSimulation: vi.fn(),
  fetchRunwayThresholdTargets: vi.fn(),
  fetchRnavInitialFixCandidates: vi.fn(),
  usePilotAircraft: vi.fn(),
  usePilotInitialPlacement: vi.fn(),
  useDynamicsComparisonPlayback: vi.fn(),
  runDynamicsComparison: vi.fn(),
  setSelectedRunway: vi.fn(),
  setProceduresOpen: vi.fn(),
  setApproachViewOpen: vi.fn(),
  toggleLayer: vi.fn(),
  layers: { procedures: false } as Record<string, boolean>,
  setPilotTransport: vi.fn(),
}));

vi.mock("../../context/AppContext", () => ({
  useApp: () => ({
    activeAirportCode: "KRDU",
    airport: mocks.airport,
    viewer: null,
    selectedRunway: null,
    setSelectedRunway: mocks.setSelectedRunway,
    proceduresOpen: false,
    setProceduresOpen: mocks.setProceduresOpen,
    isApproachViewOpen: false,
    setApproachViewOpen: mocks.setApproachViewOpen,
    layers: mocks.layers,
    toggleLayer: mocks.toggleLayer,
    setPilotTransport: mocks.setPilotTransport,
  }),
}));

vi.mock("../../hooks/usePilotAircraft", () => ({
  usePilotAircraft: mocks.usePilotAircraft,
}));

vi.mock("../../hooks/usePilotInitialPlacement", () => ({
  usePilotInitialPlacement: mocks.usePilotInitialPlacement,
}));

vi.mock("../../hooks/useDynamicsComparisonPlayback", () => ({
  useDynamicsComparisonPlayback: mocks.useDynamicsComparisonPlayback,
}));

vi.mock("../../pilot/dynamicsComparisonClient", () => ({
  runDynamicsComparison: mocks.runDynamicsComparison,
  // Fly asks how many comparisons are kept when it opens
  fetchDynamicsComparisonHistoryCount: async () => 0,
}));

vi.mock("../../pilot/pilotClient", () => ({
  AEROVIZ_BACKEND_URL: "http://127.0.0.1:8765",
  fetchFlyCatalog: mocks.fetchFlyCatalog,
  resetPilotSimulation: mocks.resetPilotSimulation,
  stepPilotSimulation: mocks.stepPilotSimulation,
}));

vi.mock("../../data/runwayThresholdTargets", () => ({
  fetchRunwayThresholdTargets: mocks.fetchRunwayThresholdTargets,
}));

vi.mock("../../data/rnavInitialFixCandidates", () => ({
  fetchRnavInitialFixCandidates: mocks.fetchRnavInitialFixCandidates,
}));

const lastCall = (mock: { mock: { calls: unknown[][] } }) => mock.mock.calls[mock.mock.calls.length - 1];

describe("PilotPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.fetchFlyCatalog.mockResolvedValue(FLY_CATALOG);
    mocks.fetchRunwayThresholdTargets.mockResolvedValue([
      {
        id: "RW05L",
        runwayIdent: "RW05L",
        runwayPairIdent: "05L/23R",
        lon: -78.802,
        lat: 35.874,
        altM: 111.86,
        psiDeg: 45,
      },
    ]);
    mocks.fetchRnavInitialFixCandidates.mockResolvedValue([
      {
        key: "KRDU-R05LY-RW05L|branch:R|fix:SCHOO|fix:WEPAS|914.4",
        runwayIdent: "RW05L",
        procedureUid: "KRDU-R05LY-RW05L",
        procedureIdent: "R05LY",
        chartName: "RNAV(GPS) Y RWY 05L",
        branchId: "branch:R",
        branchIdent: "R",
        fixId: "fix:SCHOO",
        fixIdent: "SCHOO",
        nextFixId: "fix:WEPAS",
        nextFixIdent: "WEPAS",
        lon: -78.92647222,
        lat: 35.77341389,
        altM: 914.4,
        headingDeg: 39.1,
      },
    ]);
    // the backend answers with the actuators where the command is (enough for the panel)
    const answer = (state: PilotResetState, command: PilotCommand, elapsedS: number) => Promise.resolve({
      ok: true,
      elapsedS,
      state,
      command,
      actuators: command,
      thrustN: command.thrustFraction * 222600,
      thrustCeilingFraction: 0.6,
      aero: { liftCoefficient: 0.4, dragCoefficient: 0.04, actualLoadFactor: command.loadFactor },
    });
    mocks.resetPilotSimulation.mockImplementation((state: PilotResetState, command: PilotCommand) =>
      answer({ ...state, lon: -78.7873, lat: 35.878659, altM: 1000 }, command, 0));
    mocks.stepPilotSimulation.mockImplementation((command: PilotCommand, dtS: number) =>
      answer({
        lon: -78.79, lat: 35.87, altM: 900, speedMps: 115, headingDeg: 5, flightPathDeg: -1, massKg: 69309,
        aircraftType: "B38M",
      }, command, dtS));
  });

  const card = () => within(screen.getByLabelText("Aircraft"));

  it("opens on the catalog's default type with every number it is flown by, and resets with the three commands", async () => {
    render(<PilotPanel />);

    expect(await screen.findByText("B38M")).toBeTruthy();
    expect(screen.queryByText("http://127.0.0.1:8765")).toBeNull();
    const type = card().getByRole("combobox", { name: "Type" }) as HTMLSelectElement;
    expect(type.value).toBe("B38M");
    // the ten types grouped by size (two in the fixture), large first as the backend lists them
    expect(Array.from(type.querySelectorAll("optgroup")).map((group) => group.label))
      .toEqual(["Large (wide body)", "Medium (narrow body)"]);
    const parameters = within(screen.getByLabelText("Aircraft parameters"));
    expect(parameters.getByText("69,309 kg")).toBeTruthy();
    expect(parameters.getByText("124.6 m²")).toBeTruthy();
    expect(parameters.getByText("222.6 kN")).toBeTruthy();
    expect(parameters.getByText("75 m/s")).toBeTruthy();
    expect(parameters.getByText("± 45°")).toBeTruthy();
    expect(parameters.getByText("1.5 / 2 / 0.8 s")).toBeTruthy();

    // the thrust is set in percent of the installed maximum and sent as a fraction
    const thrust = screen.getByLabelText("Thrust (%)") as HTMLInputElement;
    expect(thrust.value).toBe("30");
    fireEvent.change(thrust, { target: { value: "45" } });
    fireEvent.blur(thrust);
    const loadFactor = screen.getByLabelText("Load factor (g)") as HTMLInputElement;
    fireEvent.change(loadFactor, { target: { value: "5" } });                 // above the band: set at its top
    fireEvent.blur(loadFactor);
    fireEvent.click(within(screen.getByLabelText("Live flight")).getByRole("button", { name: "Reset" }));

    await waitFor(() => {
      expect(mocks.resetPilotSimulation).toHaveBeenCalledWith(
        expect.objectContaining({ aircraftType: "B38M", massKg: 69309 }),
        { thrustFraction: 0.45, bankDeg: 45, loadFactor: 2 },
      );
    });
  });

  it("a type from the card becomes the start's type and mass", async () => {
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();

    fireEvent.change(card().getByRole("combobox", { name: "Type" }), { target: { value: "B763" } });

    const summary = within(screen.getByLabelText("Initial aircraft state summary"));
    expect(summary.getByText("B763")).toBeTruthy();
    expect(summary.getByText(`${B763_CONFIG.massKg.toLocaleString("en-US")} kg`)).toBeTruthy();
    expect(within(screen.getByLabelText("Aircraft parameters")).getByText("462.2 kN")).toBeTruthy();
  });

  it("says why when the aircraft catalog does not load, and offers no run until it does", async () => {
    mocks.fetchFlyCatalog.mockRejectedValue(new Error("the backend at http://backend.test did not answer"));
    const view = render(<PilotPanel />);

    const why = /The aircraft catalog did not load: the backend at http:\/\/backend\.test did not answer/;
    expect((await screen.findByRole("alert")).textContent).toMatch(why);
    // the RNAV candidates loading clear the panel's one-shot error, never why there is no aircraft
    await waitFor(() => expect(mocks.fetchRnavInitialFixCandidates).toHaveBeenCalled());
    await act(async () => undefined);
    const shown = () => screen.queryAllByRole("alert").some((alert) => why.test(alert.textContent ?? ""));
    expect(shown()).toBe(true);
    view.rerender(<PilotPanel hidden />);
    view.rerender(<PilotPanel />);
    expect(shown()).toBe(true);
    // no aircraft: neither run of Fly can start
    expect((screen.getByRole("button", { name: "Start" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Compute" }) as HTMLButtonElement).disabled).toBe(true);

    // the backend is up now: Retry asks again, and the aircraft is there
    mocks.fetchFlyCatalog.mockResolvedValue(FLY_CATALOG);
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(shown()).toBe(false));
    expect(mocks.fetchFlyCatalog).toHaveBeenCalledTimes(2);
    expect(await screen.findByText("B38M")).toBeTruthy();
  });

  it("keeps the picked RNAV fix when the start moves off it and across a trip to another task, reading the fixes once", async () => {
    const fix = "KRDU-R05LY-RW05L|branch:R|fix:SCHOO|fix:WEPAS|914.4";
    const view = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    await waitFor(() => expect(mocks.fetchRnavInitialFixCandidates).toHaveBeenCalledTimes(1));
    fireEvent.click(within(screen.getByLabelText("Initial aircraft state summary")).getByRole("button", { name: "Edit" }));
    const editor = await screen.findByLabelText("Initial aircraft setup");
    const picked = () => (within(screen.getByLabelText("Initial aircraft setup")).getByLabelText("RNAV IF") as HTMLSelectElement).value;
    fireEvent.change(within(editor).getByLabelText("RNAV IF"), { target: { value: fix } });
    expect(picked()).toBe(fix);

    // the start moves off the fix: a click on the globe, then a field edit
    const placement = lastCall(mocks.usePilotInitialPlacement)[0] as { onPositionChange: (p: { lon: number; lat: number }) => void };
    act(() => placement.onPositionChange({ lon: -79.0, lat: 35.7 }));
    const alt = within(screen.getByLabelText("Initial aircraft setup")).getByLabelText("Altitude (m)") as HTMLInputElement;
    fireEvent.change(alt, { target: { value: "1200" } });
    fireEvent.blur(alt);
    expect(picked()).toBe(fix);

    view.rerender(<PilotPanel hidden />);
    view.rerender(<PilotPanel />);
    fireEvent.click(within(screen.getByLabelText("Initial aircraft state summary")).getByRole("button", { name: "Edit" }));
    await screen.findByLabelText("Initial aircraft setup");
    expect(picked()).toBe(fix);
    expect(mocks.fetchRnavInitialFixCandidates).toHaveBeenCalledTimes(1);
  });

  it("keeps the initial aircraft editor open after placing the aircraft", async () => {
    render(<PilotPanel />);

    expect(await screen.findByText("B38M")).toBeTruthy();
    const initialSummary = screen.getByLabelText("Initial aircraft state summary");
    fireEvent.click(within(initialSummary).getByRole("button", { name: "Edit" }));

    const initialEditor = await screen.findByLabelText("Initial aircraft setup");
    fireEvent.click(within(initialEditor).getByRole("button", { name: "Place Aircraft" }));

    await waitFor(() => {
      expect(mocks.usePilotInitialPlacement).toHaveBeenLastCalledWith(
        expect.objectContaining({
          enabled: true,
          previewVisible: true,
          onFinish: expect.any(Function),
        }),
      );
    });

    const calls = mocks.usePilotInitialPlacement.mock.calls;
    const placementOptions = calls[calls.length - 1]?.[0];
    if (!placementOptions) {
      throw new Error("usePilotInitialPlacement was not called");
    }

    act(() => {
      placementOptions.onFinish();
    });

    await waitFor(() => {
      expect(screen.getByLabelText("Initial aircraft setup")).toBeTruthy();
    });
    expect(
      within(screen.getByLabelText("Initial aircraft setup")).getByRole("button", {
        name: "Place Aircraft",
      }),
    ).toBeTruthy();
  });

  it("keeps the initial placement preview visible while replacing an existing snapshot", async () => {
    render(<PilotPanel />);

    expect(await screen.findByText("B38M")).toBeTruthy();
    fireEvent.click(within(screen.getByLabelText("Live flight")).getByRole("button", { name: "Reset" }));

    await waitFor(() => {
      expect(mocks.resetPilotSimulation).toHaveBeenCalled();
    });

    const initialSummary = screen.getByLabelText("Initial aircraft state summary");
    fireEvent.click(within(initialSummary).getByRole("button", { name: "Edit" }));
    const initialEditor = await screen.findByLabelText("Initial aircraft setup");
    fireEvent.click(within(initialEditor).getByRole("button", { name: "Place Aircraft" }));

    await waitFor(() => {
      expect(mocks.usePilotInitialPlacement).toHaveBeenLastCalledWith(
        expect.objectContaining({
          enabled: true,
          previewVisible: true,
        }),
      );
    });
  });

  const COMPARISON_RESULT = {
    ok: true,
    durationS: 240,
    requestedDurationS: 240,
    dtS: 0.1,
    aircraftType: "B38M",
    command: { thrustFraction: 0.3, bankDeg: 45, loadFactor: 1.414214 },
    historyCount: 1,
    systems: [
      { key: "A", label: "A · fixed tangent ENU", colorRgba: [244, 114, 22, 240], isReference: false },
      { key: "B", label: "B · re-anchored ENU", colorRgba: [226, 232, 240, 245], isReference: true },
    ],
    playback: { epochIso: "2026-01-01T00:00:00Z", multiplier: 10, czml: [{ id: "document" }], samples: [] },
    chart: {
      distanceKm: [0, 1],
      timeS: [0, 8],
      series: { A: { horiz: [0, 5], alt: [0, -1], head: [0, 0.01], speed: [0, 0.1], fpa: [0, 0.02] } },
      final: { A: { horiz: 5, alt: -1, head: 0.01, speed: 0.1, fpa: 0.02 } },
    },
  };
  const liveFlight = () => within(screen.getByLabelText("Live flight"));
  const comparison = () => within(screen.getByLabelText("Dynamics comparison"));
  const button = (scope: ReturnType<typeof within>, name: string) =>
    scope.getByRole("button", { name }) as HTMLButtonElement;

  it("flies the panel's own commands, held fixed, in the dynamics comparison", async () => {
    mocks.runDynamicsComparison.mockResolvedValue(COMPARISON_RESULT);
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();

    fireEvent.click(button(comparison(), "Compute"));

    await waitFor(() => expect(mocks.runDynamicsComparison).toHaveBeenCalledTimes(1));
    expect(mocks.runDynamicsComparison).toHaveBeenCalledWith(expect.objectContaining({
      command: { thrustFraction: 0.3, bankDeg: 45, loadFactor: 1.414214 },
      durationS: 240,
      dtS: 0.1,
    }));
    await waitFor(() => expect(button(comparison(), "Play").disabled).toBe(false));
    expect(comparison().queryByText(/held at the engines' ceiling/)).toBeNull();

    // a computed comparison flew the commands as they were: editing one drops it
    const bank = screen.getByLabelText("Bank (°)") as HTMLInputElement;
    fireEvent.change(bank, { target: { value: "10" } });
    fireEvent.blur(bank);
    expect(button(comparison(), "Play").disabled).toBe(true);
    expect(button(comparison(), "Show charts").disabled).toBe(true);
  });

  it("says so when the comparison held a lower thrust than set (the engines' ceiling at the start)", async () => {
    mocks.runDynamicsComparison.mockResolvedValue({
      ...COMPARISON_RESULT, command: { ...COMPARISON_RESULT.command, thrustFraction: 0.25 } });
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();

    fireEvent.click(button(comparison(), "Compute"));

    expect((await comparison().findByText(/held at the engines' ceiling/)).textContent).toMatch(/25 % \(set 30 %\)/);
  });

  it("hands the screen between Fly's two runs: a comparison ends the live flight, Start flies afresh", async () => {
    mocks.runDynamicsComparison.mockResolvedValue(COMPARISON_RESULT);
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();

    fireEvent.click(button(liveFlight(), "Reset"));
    await waitFor(() => expect(lastCall(mocks.usePilotAircraft)[0]).toMatchObject({ enabled: true }));
    expect(lastCall(mocks.setPilotTransport)[0]).not.toBeNull();   // the bottom bar drives the live sim

    fireEvent.click(button(comparison(), "Compute"));
    await waitFor(() => expect(button(comparison(), "Play").disabled).toBe(false));
    expect(lastCall(mocks.usePilotAircraft)[0]).toMatchObject({ enabled: false });
    expect(button(liveFlight(), "Start")).toBeTruthy();            // the live session ended: Start, not Resume
    expect(lastCall(mocks.setPilotTransport)[0]).toBeNull();       // a clock playback: the bar drives the clock
    expect(lastCall(mocks.useDynamicsComparisonPlayback)[0]).toMatchObject({ enabled: true });

    mocks.resetPilotSimulation.mockClear();
    fireEvent.click(button(liveFlight(), "Start"));
    await waitFor(() => expect(mocks.resetPilotSimulation).toHaveBeenCalledTimes(1));
    expect(lastCall(mocks.useDynamicsComparisonPlayback)[0]).toMatchObject({ enabled: false });
    await waitFor(() => expect(lastCall(mocks.setPilotTransport)[0]).not.toBeNull());
  });

  const status = () => document.querySelector(".pilot-status")?.textContent;

  it("hidden: draws no placement and no start preview, and an active placement is cancelled, its backup restored", async () => {
    const view = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    fireEvent.click(within(screen.getByLabelText("Initial aircraft state summary")).getByRole("button", { name: "Edit" }));
    const editor = await screen.findByLabelText("Initial aircraft setup");
    fireEvent.click(within(editor).getByRole("button", { name: "Place Aircraft" }));
    await waitFor(() => expect(lastCall(mocks.usePilotInitialPlacement)[0]).toMatchObject({ enabled: true, previewVisible: true }));
    const placement = lastCall(mocks.usePilotInitialPlacement)[0] as { onPositionChange: (p: { lon: number; lat: number }) => void };
    act(() => placement.onPositionChange({ lon: -79.5, lat: 35.5 }));            // a click on the globe moved the start

    view.rerender(<PilotPanel hidden />);
    await waitFor(() => expect(lastCall(mocks.usePilotInitialPlacement)[0]).toMatchObject({
      enabled: false, previewVisible: false }));
    view.rerender(<PilotPanel />);                               // shown again: not placing, the start as before
    expect(lastCall(mocks.usePilotInitialPlacement)[0]).toMatchObject({ enabled: false });
    const summary = within(screen.getByLabelText("Initial aircraft state summary"));
    expect(summary.queryByText(/79\.5/)).toBeNull();                              // the placed longitude was backed out
  });

  it("hidden: the placement preview of an open editor is not drawn either", async () => {
    const view = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    fireEvent.click(within(screen.getByLabelText("Initial aircraft state summary")).getByRole("button", { name: "Edit" }));
    await waitFor(() => expect(lastCall(mocks.usePilotInitialPlacement)[0]).toMatchObject({ previewVisible: true }));
    view.rerender(<PilotPanel hidden />);
    await waitFor(() => expect(lastCall(mocks.usePilotInitialPlacement)[0]).toMatchObject({ previewVisible: false }));
  });

  it("hidden: releases the clock from the comparison and the live readout, and gives them back with what was computed", async () => {
    mocks.runDynamicsComparison.mockResolvedValue(COMPARISON_RESULT);
    document.body.innerHTML = '<div class="cesium-overlay-container"></div>';
    const view = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    fireEvent.click(button(comparison(), "Compute"));
    await waitFor(() => expect(button(comparison(), "Play").disabled).toBe(false));
    fireEvent.click(button(comparison(), "Play"));
    expect(lastCall(mocks.useDynamicsComparisonPlayback)[0]).toMatchObject({ enabled: true });

    view.rerender(<PilotPanel hidden />);
    await waitFor(() => expect(lastCall(mocks.useDynamicsComparisonPlayback)[0]).toMatchObject({ enabled: false }));
    expect(screen.queryByRole("complementary", { name: "Realtime aircraft state" })).toBeNull();

    view.rerender(<PilotPanel />);
    await waitFor(() => expect(lastCall(mocks.useDynamicsComparisonPlayback)[0]).toMatchObject({
      enabled: true, czml: expect.any(Array) }));                         // the computed comparison is still there
    expect(button(comparison(), "Play").disabled).toBe(false);
    expect(status()).toBe("Paused");                                       // loaded, paused: playing was released
  });

  it("asks for what the lead misses, in whole steps, and holds the drawn instant on a pause (real time, AV60)", async () => {
    let nowMs = 1000;
    const now = vi.spyOn(performance, "now").mockImplementation(() => nowMs);
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    try {
      let flownS = 0;                            // the backend's flight time runs on with every step
      mocks.stepPilotSimulation.mockImplementation((command: PilotCommand, dtS: number) => {
        flownS += dtS;
        return Promise.resolve({
          ok: true, elapsedS: flownS, command, actuators: command, thrustN: 0, thrustCeilingFraction: 0.6,
          state: { lon: -78.79, lat: 35.87, altM: 900, speedMps: 115, headingDeg: 5, flightPathDeg: -1, massKg: 69309,
            aircraftType: "B38M" },
          aero: { liftCoefficient: 0.4, dragCoefficient: 0.04, actualLoadFactor: command.loadFactor },
        });
      });
      render(<PilotPanel />);
      expect(await screen.findByText("B38M")).toBeTruthy();
      fireEvent.click(button(liveFlight(), "Reset"));
      await waitFor(() => expect(status()).toBe("Paused"));
      const clock = (lastCall(mocks.usePilotAircraft)[0] as { clock: LiveClock }).clock;
      clock.drawnS(nowMs, 0, 0);                 // a frame drawn at the start
      const polls = async (count: number) => {
        for (let i = 0; i < count; i += 1) await act(async () => { vi.advanceTimersByTime(40); });
      };

      const asked = () => mocks.stepPilotSimulation.mock.calls.map((call) => call[1] as number);
      fireEvent.click(button(liveFlight(), "Start"));
      await polls(10);                            // the wall time stands still: the lead's 0.6 s at once, then nothing
      expect(asked()).toEqual([expect.closeTo(0.6, 9)]);
      nowMs += 200;
      clock.drawnS(nowMs, 0, 0.6);                // a frame 0.2 s later: 0.2 s more
      await polls(10);
      expect(asked()).toHaveLength(2);
      expect(asked()[1]).toBeCloseTo(0.2);
      nowMs += 500;                               // an answer late (the page busy): the 0.5 s missing, asked at once
      await polls(1);
      expect(asked()[2]).toBeCloseTo(0.6);

      fireEvent.click(button(liveFlight(), "Pause"));
      await polls(1);
      const heldS = clock.drawnS(nowMs, 0, 1.4);
      nowMs += 1000;                              // a pause holds the drawn instant
      expect(clock.drawnS(nowMs, 0, 1.4)).toBe(heldS);
    } finally {
      vi.useRealTimers();
      now.mockRestore();
    }
  });

  const readout = () => screen.queryByRole("complementary", { name: "Realtime aircraft state" });

  it("starts a flight at its start, resumes one stopped on its way, and keeps the live readout while paused", async () => {
    document.body.innerHTML = '<div class="cesium-overlay-container"></div>';
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    expect(readout()).toBeNull();                                          // nothing flown: no readout
    fireEvent.click(button(liveFlight(), "Reset"));
    await waitFor(() => expect(status()).toBe("Paused"));
    expect(button(liveFlight(), "Start")).toBeTruthy();                    // at its start: Start, not Resume
    await waitFor(() => expect(readout()).not.toBeNull());                 // the start's state read out
    fireEvent.click(button(liveFlight(), "Start"));
    await waitFor(() => expect(mocks.stepPilotSimulation).toHaveBeenCalled());
    fireEvent.click(button(liveFlight(), "Pause"));
    await waitFor(() => expect(button(liveFlight(), "Resume")).toBeTruthy());
    expect(readout()).not.toBeNull();                                      // paused: the readout stays
    fireEvent.click(button(liveFlight(), "Reset"));
    await waitFor(() => expect(button(liveFlight(), "Start")).toBeTruthy());
    expect(mocks.resetPilotSimulation).toHaveBeenCalledTimes(1 + 1);
  });

  it("keeps a paused live flight across a trip to another task", async () => {
    document.body.innerHTML = '<div class="cesium-overlay-container"></div>';
    const view = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    fireEvent.click(button(liveFlight(), "Reset"));
    fireEvent.click(await waitFor(() => button(liveFlight(), "Start")));
    await waitFor(() => expect(mocks.stepPilotSimulation).toHaveBeenCalled());
    fireEvent.click(button(liveFlight(), "Pause"));
    await waitFor(() => expect(button(liveFlight(), "Resume")).toBeTruthy());

    view.rerender(<PilotPanel hidden />);
    expect(lastCall(mocks.usePilotAircraft)[0]).toMatchObject({ enabled: false });
    expect(readout()).toBeNull();
    view.rerender(<PilotPanel />);
    expect(button(liveFlight(), "Resume")).toBeTruthy();
    expect(status()).toBe("Paused");
    expect(readout()).not.toBeNull();
    expect(lastCall(mocks.usePilotAircraft)[0]).toMatchObject({ enabled: true,
      trail: expect.arrayContaining([expect.objectContaining({ altM: 1000 })]) });
  });

  it("freezes the controls while Compute runs, and drops the comparison on a command change", async () => {
    let answer: (result: typeof COMPARISON_RESULT) => void = () => undefined;
    mocks.runDynamicsComparison.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    fireEvent.click(button(comparison(), "Compute"));

    // the reply answers the controls on screen: none can change before it comes
    await waitFor(() => expect((screen.getByLabelText("Bank (°)") as HTMLInputElement).disabled).toBe(true));
    expect((within(screen.getByLabelText("Pilot controls")).getByTitle("Bank left") as HTMLButtonElement).disabled).toBe(true);

    await act(async () => answer(COMPARISON_RESULT));
    await waitFor(() => expect(button(comparison(), "Play").disabled).toBe(false));
    expect((screen.getByLabelText("Bank (°)") as HTMLInputElement).disabled).toBe(false);

    fireEvent.click(within(screen.getByLabelText("Pilot controls")).getByTitle("Increase load factor"));
    expect(button(comparison(), "Play").disabled).toBe(true);
  });
});
