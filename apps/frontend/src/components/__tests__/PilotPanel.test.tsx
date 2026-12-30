import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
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
  setPilotTransport: vi.fn(),
  fetchWindDays: vi.fn(),
  viewer: { current: null as unknown },
  // The page's wind switch (`AppContext.windOn`): a value with its listeners, so a change renders the panel again.
  windSwitch: (() => {
    const listeners = new Set<() => void>();
    const store = {
      on: false,
      subscribe(listener: () => void) {
        listeners.add(listener);
        return () => { listeners.delete(listener); };
      },
      set(on: boolean) {
        store.on = on;
        for (const listener of listeners) listener();
      },
    };
    return store;
  })(),
}));

vi.mock("../../wind/windData", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../wind/windData")>()),
  fetchWindDays: mocks.fetchWindDays,
}));

vi.mock("../../context/AppContext", async () => {
  const { useSyncExternalStore } = await import("react");
  return { useApp: () => ({
    activeAirportCode: "KRDU",
    airport: mocks.airport,
    viewer: mocks.viewer.current,
    selectedRunway: null,
    setSelectedRunway: mocks.setSelectedRunway,
    proceduresOpen: false,
    setProceduresOpen: mocks.setProceduresOpen,
    isApproachViewOpen: false,
    setApproachViewOpen: mocks.setApproachViewOpen,
    setPilotTransport: mocks.setPilotTransport,
    windOn: useSyncExternalStore(mocks.windSwitch.subscribe, () => mocks.windSwitch.on),
    setWindOn: mocks.windSwitch.set,
  }) };
});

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
    mocks.fetchWindDays.mockResolvedValue([1_779_062_400, 1_779_148_800]);   // 18 and 19 May 2026
    mocks.viewer.current = null;
    mocks.windSwitch.on = false;   // still air, unless a test turns the page's wind switch on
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
        { kind: "none" },
      );
    });
  });

  it("flies in the wind the Wind card sets: none while the switch is off, a set wind, or the recorded wind of a day and time", async () => {
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const wind = within(screen.getByLabelText("Wind"));
    const reset = () => fireEvent.click(within(screen.getByLabelText("Live flight")).getByRole("button", { name: "Reset" }));

    fireEvent.click(wind.getByRole("button", { name: "Set" }));
    const speed = wind.getByLabelText("Speed (m/s)") as HTMLInputElement;
    fireEvent.change(speed, { target: { value: "15" } });
    fireEvent.blur(speed);
    reset();
    await waitFor(() => expect(lastCall(mocks.resetPilotSimulation)[2])
      .toEqual({ kind: "uniform", fromDeg: 270, speedMps: 15 }));

    await waitFor(() => expect((wind.getByRole("button", { name: "Recorded" }) as HTMLButtonElement).disabled)
      .toBe(false));
    fireEvent.click(wind.getByRole("button", { name: "Recorded" }));
    expect((wind.getByLabelText("Day") as HTMLSelectElement).value).toBe("1779062400");
    fireEvent.change(wind.getByLabelText("Day"), { target: { value: "1779148800" } });
    fireEvent.change(wind.getByLabelText("Start (UTC)"), { target: { value: "14:30" } });
    reset();
    await waitFor(() => expect(lastCall(mocks.resetPilotSimulation)[2])
      .toEqual({ kind: "field", airport: "KRDU", startUtcS: 1_779_148_800 + 14.5 * 3600 }));

    expect(wind.queryByRole("checkbox")).toBeNull();   // the wind is drawn by the page's one wind switch
  });

  it("a wind picked during a flight waits for Reset: Resume flies on in the flight's own wind, and the 3D layer shows it", async () => {
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const live = within(screen.getByLabelText("Live flight"));
    fireEvent.click(live.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(mocks.resetPilotSimulation).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(mocks.stepPilotSimulation).toHaveBeenCalled());
    fireEvent.click(live.getByRole("button", { name: "Pause" }));
    const wind = within(screen.getByLabelText("Wind"));
    fireEvent.click(wind.getByRole("button", { name: "Set" }));
    expect(wind.getByText("The flight keeps its wind until Reset.")).toBeTruthy();
    const shown = (await import("../../wind/windStores")).useFlyShownWind;
    const { result } = await import("@testing-library/react").then(({ renderHook }) => renderHook(() => shown()));
    expect(result.current).toEqual({ kind: "none" });
    mocks.stepPilotSimulation.mockClear();
    fireEvent.click(live.getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(mocks.stepPilotSimulation).toHaveBeenCalled());
    expect(mocks.resetPilotSimulation).toHaveBeenCalledTimes(1);
  });

  it("is one variable with the page's wind switch: No wind is the switch off, Set or Recorded the switch on", async () => {
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const wind = within(screen.getByLabelText("Wind"));
    const pressed = (name: string) => wind.getByRole("button", { name }).getAttribute("aria-pressed");
    expect(pressed("No wind")).toBe("true");

    fireEvent.click(wind.getByRole("button", { name: "Set" }));
    expect(mocks.windSwitch.on).toBe(true);
    fireEvent.click(wind.getByRole("button", { name: "No wind" }));
    expect(mocks.windSwitch.on).toBe(false);
    expect(pressed("No wind")).toBe("true");

    act(() => mocks.windSwitch.set(true));         // the switch turned on: the wind chosen last, its values kept
    expect(pressed("Set")).toBe("true");
    expect((wind.getByLabelText("Speed (m/s)") as HTMLInputElement).value).toBe("10");
    act(() => mocks.windSwitch.set(false));
    expect(pressed("No wind")).toBe("true");
    fireEvent.click(within(screen.getByLabelText("Live flight")).getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(lastCall(mocks.resetPilotSimulation)[2]).toEqual({ kind: "none" }));
  });

  it("with the switch on and no wind chosen yet, flies the recorded wind at noon UTC of the first day", async () => {
    mocks.windSwitch.on = true;
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const wind = within(screen.getByLabelText("Wind"));
    await waitFor(() => expect(wind.getByRole("button", { name: "Recorded" }).getAttribute("aria-pressed")).toBe("true"));
    expect((wind.getByLabelText("Day") as HTMLSelectElement).value).toBe("1779062400");
    fireEvent.click(within(screen.getByLabelText("Live flight")).getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(lastCall(mocks.resetPilotSimulation)[2])
      .toEqual({ kind: "field", airport: "KRDU", startUtcS: 1_779_062_400 + 12 * 3600 }));
  });

  it("the switch turned off during a flight waits for Reset, as the card's No wind does", async () => {
    mocks.windSwitch.on = true;
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const wind = within(screen.getByLabelText("Wind"));
    fireEvent.click(wind.getByRole("button", { name: "Set" }));
    const live = within(screen.getByLabelText("Live flight"));
    fireEvent.click(live.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(mocks.stepPilotSimulation).toHaveBeenCalled());
    expect(lastCall(mocks.resetPilotSimulation)[2]).toEqual({ kind: "uniform", fromDeg: 270, speedMps: 10 });
    fireEvent.click(live.getByRole("button", { name: "Pause" }));
    act(() => mocks.windSwitch.set(false));
    expect(wind.getByText("The flight keeps its wind until Reset.")).toBeTruthy();
    fireEvent.click(live.getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(lastCall(mocks.resetPilotSimulation)[2]).toEqual({ kind: "none" }));
  });

  it("after Reset the wind is an input as after End: the card or the switch changes what is drawn and what Start flies", async () => {
    document.body.innerHTML = '<div class="cesium-overlay-container"></div>';
    const { useFlyShownWind } = await import("../../wind/windStores");
    const shown = renderHook(() => useFlyShownWind()).result;
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const live = within(screen.getByLabelText("Live flight"));
    const wind = within(screen.getByLabelText("Wind"));
    const set = { kind: "uniform", fromDeg: 270, speedMps: 10 };
    const asEnded = () => {
      expect(wind.queryByText("The flight keeps its wind until Reset.")).toBeNull();
      expect(document.querySelector(".pilot-status")?.textContent).toBe("Standby");
      expect(lastCall(mocks.usePilotAircraft)[0]).toMatchObject({ enabled: false });
      expect((live.getByRole("button", { name: "End" }) as HTMLButtonElement).disabled).toBe(true);
    };

    fireEvent.click(live.getByRole("button", { name: "Reset" }));      // in still air
    await waitFor(() => expect(lastCall(mocks.usePilotAircraft)[0]).toMatchObject({ enabled: true }));
    fireEvent.click(wind.getByRole("button", { name: "Set" }));        // the card
    expect(shown.current).toMatchObject({ kind: "uniform", wind: { fromDeg: 270, speedMps: 10 } });
    asEnded();
    expect(lastCall(mocks.usePilotInitialPlacement)[0]).toMatchObject({ previewVisible: true });
    fireEvent.click(live.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(mocks.stepPilotSimulation).toHaveBeenCalled());
    expect(lastCall(mocks.resetPilotSimulation)[2]).toEqual(set);

    fireEvent.click(live.getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(document.querySelector(".pilot-status")?.textContent).toBe("Paused"));
    act(() => mocks.windSwitch.set(false));                             // the page's switch
    expect(shown.current).toEqual({ kind: "none" });
    asEnded();
    act(() => mocks.windSwitch.set(true));                              // back to the wind of the Reset: its flight stands
    expect(document.querySelector(".pilot-status")?.textContent).toBe("Paused");
    act(() => mocks.windSwitch.set(false));
    fireEvent.click(live.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(lastCall(mocks.resetPilotSimulation)[2]).toEqual({ kind: "none" }));
  });

  it("lists the last three flights above the comparison, each drawn unless unchecked; a reset that never flew is none", async () => {
    const entities = { add: vi.fn((entity: { id: string }) => entity), remove: vi.fn() };
    mocks.viewer.current = { isDestroyed: () => false, entities, scene: { requestRender: vi.fn() } };
    const view = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const live = within(screen.getByLabelText("Live flight"));
    const history = () => within(screen.getByLabelText("Flight history"));
    const listed = () => history().queryAllByRole("checkbox").map((box) => box.closest("label")?.textContent?.slice(0, 2));
    const drawn = () => {
      const ids = new Set<string>();
      const calls = [
        ...entities.add.mock.calls.map(([e], i) => ({ at: entities.add.mock.invocationCallOrder[i], id: e.id, add: true })),
        ...entities.remove.mock.calls.map(([e], i) => ({ at: entities.remove.mock.invocationCallOrder[i], id: e.id, add: false })),
      ].sort((a, b) => a.at - b.at);
      for (const call of calls) { if (call.add) ids.add(call.id); else ids.delete(call.id); }
      return [...ids].sort();
    };
    const fly = async () => {
      mocks.stepPilotSimulation.mockClear();
      fireEvent.click(live.getByRole("button", { name: "Start" }));
      await waitFor(() => expect(mocks.stepPilotSimulation).toHaveBeenCalled());
      await act(async () => undefined);
    };
    expect(listed()).toEqual([]);

    await fly();
    expect(listed()).toEqual([]);                                       // on screen: not the history's yet
    fireEvent.click(live.getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(listed()).toEqual(["#1"]));
    fireEvent.click(live.getByRole("button", { name: "Reset" }));       // never flew
    await waitFor(() => expect(mocks.resetPilotSimulation).toHaveBeenCalledTimes(3));
    await act(async () => undefined);
    expect(listed()).toEqual(["#1"]);
    for (let i = 0; i < 3; i += 1) {
      await fly();
      fireEvent.click(live.getByRole("button", { name: "End" }));
    }
    expect(listed()).toEqual(["#4", "#3", "#2"]);
    expect(drawn()).toEqual(["pilot-history-2", "pilot-history-3", "pilot-history-4"]);

    fireEvent.click(history().getByRole("checkbox", { name: /#3/ }));
    expect(drawn()).toEqual(["pilot-history-2", "pilot-history-4"]);
    view.rerender(<PilotPanel hidden />);                               // another task: none drawn, the list kept
    expect(drawn()).toEqual([]);
    view.rerender(<PilotPanel />);
    expect(drawn()).toEqual(["pilot-history-2", "pilot-history-4"]);
    expect(screen.getByLabelText("Flight history").compareDocumentPosition(screen.getByLabelText("Dynamics comparison"))
      & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("with the recorded wind chosen starts nothing while its days are not known; Retry asks again, Set flies at once", async () => {
    mocks.windSwitch.on = true;
    let days!: (value: number[]) => void;
    mocks.fetchWindDays.mockReturnValueOnce(new Promise((resolve) => { days = resolve; }));
    const first = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const wind = () => within(screen.getByLabelText("Wind"));
    const button = (name: string) => within(screen.getByLabelText("Live flight")).getByRole("button", { name }) as HTMLButtonElement;
    expect([button("Start").disabled, button("Reset").disabled]).toEqual([true, true]);
    expect(wind().getByText("The recorded days are loading.")).toBeTruthy();
    await act(async () => days([1_779_062_400]));
    expect([button("Start").disabled, button("Reset").disabled]).toEqual([false, false]);
    first.unmount();

    mocks.fetchWindDays.mockRejectedValueOnce(new Error("no answer"));
    render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    expect((await wind().findByRole("alert")).textContent).toContain("Recorded wind not available: no answer");
    expect(button("Start").disabled).toBe(true);
    fireEvent.click(wind().getByRole("button", { name: "Set" }));
    expect(button("Start").disabled).toBe(false);
    fireEvent.click(wind().getByRole("button", { name: "Recorded" }));
    expect(button("Start").disabled).toBe(true);
    fireEvent.click(wind().getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(button("Start").disabled).toBe(false));
    expect((wind().getByLabelText("Day") as HTMLSelectElement).value).toBe("1779062400");
  });

  it("a Start still asked for when the task is left does not fly on out of sight", async () => {
    const view = render(<PilotPanel />);
    expect(await screen.findByText("B38M")).toBeTruthy();
    const answer = mocks.resetPilotSimulation.getMockImplementation()!;
    let reset!: () => void;
    mocks.resetPilotSimulation.mockImplementationOnce((...args: unknown[]) =>
      new Promise((resolve) => { reset = () => resolve(answer(...args)); }));
    fireEvent.click(within(screen.getByLabelText("Live flight")).getByRole("button", { name: "Start" }));
    view.rerender(<PilotPanel hidden />);
    await act(async () => reset());
    await act(async () => { await new Promise((done) => setTimeout(done, 200)); });
    const steps = mocks.stepPilotSimulation.mock.calls.length;
    expect(steps).toBeLessThanOrEqual(1);
    view.rerender(<PilotPanel />);
    expect(document.querySelector(".pilot-status")?.textContent).toBe("Paused");
  });

  it("offers no recorded wind at an airport without it, and the switch on then flies the set wind", async () => {
    mocks.fetchWindDays.mockResolvedValue([]);
    render(<PilotPanel />);
    const wind = within(await screen.findByLabelText("Wind"));
    expect(await wind.findByText("No recorded wind for KRDU.")).toBeTruthy();
    expect((wind.getByRole("button", { name: "Recorded" }) as HTMLButtonElement).disabled).toBe(true);
    act(() => mocks.windSwitch.set(true));
    expect(wind.getByRole("button", { name: "Set" }).getAttribute("aria-pressed")).toBe("true");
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
