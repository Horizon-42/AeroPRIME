import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { TRAFFIC_POINT_PX } from "../../scene/aircraftPoint";
import { TRAJECTORY_PATH_WIDTH, TRAJECTORY_THICK_PATH_WIDTH } from "../../utils/trajectoryRenderModel";

const CZML_URL = "/data/airports/KRDU/trajectories.czml";
const fetchMock = vi.fn();

function jsonResponse(body: unknown) {
  return {
    ok: true,
    headers: { get: () => "application/json" },
    text: async () => JSON.stringify(body),
  };
}

function observedResponse(
  czml: unknown[],
  verdicts: unknown = null,
  evaluation: unknown = null,
) {
  // The ground-truth layer shows the complete recorded track; only the comparison overlay's
  // reference asks for the arrival window.
  return {
    schemaVersion: "observed-trajectories-v2",
    trackWindow: "full",
    czml,
    verdicts,
    evaluation,
  };
}

const {
  loadCzml,
  mockViewer,
  setTrajectoriesVisible,
  getTrajectoriesVisible,
  selectFlight,
  getSelected,
  setThick,
  getThick,
  setSelectedFlightId,
  setTrajectoryDataSource,
  makeTime,
  ConstantProperty,
  ColorMaterialProperty,
  drawTracks,
  pathed,
} = vi.hoisted(() => {
  const makeTime = (seconds: number): any => ({
    seconds,
    clone: () => makeTime(seconds),
  });

  const loadCzml = vi.fn();
  const setSelectedFlightId = vi.fn();
  const setTrajectoryDataSource = vi.fn();
  let trajectoriesVisible = true;
  let selected: string | null = null;
  let thick = false;

  class ConstantProperty {
    constructor(private readonly value: unknown) {}

    getValue() {
      return this.value;
    }
  }

  class ColorMaterialProperty {
    color: ConstantProperty;

    constructor(color: unknown) {
      this.color = new ConstantProperty(color);
    }
  }

  // the tracks are drawn by `scene/drawnTracks` (its own test, on Cesium); here: what the hook gives it
  const drawTracks = vi.fn((..._args: unknown[]) => ({ destroy: vi.fn(), setLineWidth: vi.fn() }));
  // an observed entity as the CZML loads it: its path in the colour the CZML wrote
  const pathed = (id: string, extra: { show?: boolean; label?: object } = {}):
    { id: string; show?: boolean; path: object; model?: unknown; label?: { show?: ConstantProperty } } =>
    ({ id, path: { material: new ColorMaterialProperty({ toCssColorString: () => "rgb(1, 2, 3)" }) }, ...extra });

  const mockViewer = {
    clock: {
      startTime: makeTime(0),
      stopTime: makeTime(10),
      currentTime: makeTime(0),
      clockRange: undefined as unknown,
      multiplier: 1,
      shouldAnimate: false,
    },
    dataSources: {
      add: vi.fn(),
      remove: vi.fn(),
    },
    timeline: {
      zoomTo: vi.fn(),
    },
    trackedEntity: undefined as unknown,
  };

  return {
    loadCzml,
    mockViewer,
    setTrajectoriesVisible: (value: boolean) => {
      trajectoriesVisible = value;
    },
    getTrajectoriesVisible: () => trajectoriesVisible,
    selectFlight: (id: string | null) => { selected = id; },
    getSelected: () => selected,
    setThick: (value: boolean) => { thick = value; },
    getThick: () => thick,
    setSelectedFlightId,
    setTrajectoryDataSource,
    makeTime,
    ConstantProperty,
    ColorMaterialProperty,
    drawTracks,
    pathed,
  };
});

vi.mock("../../scene/drawnTracks", () => ({
  drawTracks,
  pathCss: (entity: { path: { material: { color: { getValue(): { toCssColorString(): string } } } } }) =>
    entity.path.material.color.getValue().toCssColorString(),
}));
vi.mock("../../data/czmlTrack", () => ({
  czmlPacketsById: (packets: Array<{ id: string }>) => new Map(packets.map((packet) => [packet.id, packet])),
  czmlTrackIn: (byId: Map<string, unknown>, id: string) => ({ epoch: "epoch", track: byId.get(id) }),
}));

vi.mock("cesium", () => ({
  ClockRange: {
    LOOP_STOP: "LOOP_STOP",
    CLAMPED: "CLAMPED",
  },
  Color: {
    fromCssColorString: (value: string) => value,
  },
  ConstantProperty,
  ColorMaterialProperty,
  ModelGraphics: class ModelGraphics {
    constructor(public options: { uri: string }) {}
  },
  JulianDate: {
    now: () => makeTime(0),
    lessThan: (left: { seconds: number }, right: { seconds: number }) =>
      left.seconds < right.seconds,
  },
  CzmlDataSource: class CzmlDataSource {
    entities = { values: [] };
    clock: unknown = null;
    show = true;

    constructor(public name: string) {}

    async load(czml: unknown) {
      const loaded = await loadCzml(czml);
      Object.assign(this, loaded);
      return this;
    }
  },
}));

vi.mock("../../context/AppContext", () => ({
  useApp: () => ({
    viewer: mockViewer,
    layers: { trajectories: getTrajectoriesVisible() },
    autoReplay: true,
    selectedFlightId: getSelected(),
    setSelectedFlightId,
    setTrajectoryDataSource,
    thickTrajectories: getThick(),
  }),
}));

import { useObservedTrajectoryLayer } from "../useObservedTrajectoryLayer";

function resetViewer() {
  mockViewer.clock.startTime = makeTime(0);
  mockViewer.clock.stopTime = makeTime(10);
  mockViewer.clock.currentTime = makeTime(0);
  mockViewer.clock.clockRange = undefined;
  mockViewer.clock.multiplier = 1;
  mockViewer.clock.shouldAnimate = false;
  mockViewer.trackedEntity = undefined;
  mockViewer.dataSources.add.mockClear();
  mockViewer.dataSources.remove.mockClear();
  mockViewer.timeline.zoomTo.mockClear();
  setSelectedFlightId.mockClear();
  setTrajectoryDataSource.mockClear();
  drawTracks.mockClear();
  setTrajectoriesVisible(true);
  selectFlight(null);
  setThick(false);
}

describe("useObservedTrajectoryLayer", () => {
  let warnSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    resetViewer();
    fetchMock.mockReset();
    fetchMock.mockResolvedValue(jsonResponse(observedResponse([{ id: "document" }])));
    vi.stubGlobal("fetch", fetchMock);
    loadCzml.mockReset();
    warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
  });

  afterEach(() => {
    warnSpy.mockRestore();
    vi.unstubAllGlobals();
  });

  it("warns and skips Cesium clock work when the CZML has no trajectory entities", async () => {
    loadCzml.mockResolvedValue({
      entities: { values: [{ id: "document" }] },
      clock: { startTime: makeTime(5), stopTime: makeTime(5) },
    });

    const { result } = renderHook(() => useObservedTrajectoryLayer(CZML_URL));

    await waitFor(() => expect(result.current.isLoaded).toBe(true));

    expect(fetchMock).toHaveBeenCalledWith(CZML_URL);
    expect(loadCzml).toHaveBeenCalledWith([{ id: "document" }]);
    expect(result.current.flightIds).toEqual([]);
    expect(result.current.warning).toContain("No trajectory entities");
    expect(mockViewer.dataSources.add).not.toHaveBeenCalled();
    expect(mockViewer.timeline.zoomTo).not.toHaveBeenCalled();
    expect(setTrajectoryDataSource).toHaveBeenCalledWith(null);
    expect(warnSpy).toHaveBeenCalled();
  });

  it("loads entities but warns instead of zooming the timeline for a zero-duration clock", async () => {
    loadCzml.mockResolvedValue({
      entities: { values: [pathed("flight-1")] },
      clock: { startTime: makeTime(8), stopTime: makeTime(8) },
    });

    const { result } = renderHook(() => useObservedTrajectoryLayer(CZML_URL));

    await waitFor(() => expect(result.current.isLoaded).toBe(true));

    expect(fetchMock).toHaveBeenCalledWith(CZML_URL);
    expect(loadCzml).toHaveBeenCalledWith([{ id: "document" }]);
    expect(result.current.flightIds).toEqual(["flight-1"]);
    expect(result.current.warning).toContain("has no duration");
    expect(mockViewer.dataSources.add).toHaveBeenCalledTimes(1);
    expect(setTrajectoryDataSource).toHaveBeenLastCalledWith(expect.objectContaining({
      entities: { values: [expect.objectContaining({ id: "flight-1" })] },
    }));
    expect(mockViewer.timeline.zoomTo).not.toHaveBeenCalled();
  });

  it("syncs the Cesium clock and timeline for a valid CZML interval", async () => {
    loadCzml.mockResolvedValue({
      entities: { values: [pathed("flight-1"), pathed("flight-2")] },
      clock: { startTime: makeTime(10), stopTime: makeTime(70) },
    });

    const { result } = renderHook(() => useObservedTrajectoryLayer(CZML_URL));

    await waitFor(() => expect(result.current.isLoaded).toBe(true));

    expect(fetchMock).toHaveBeenCalledWith(CZML_URL);
    expect(loadCzml).toHaveBeenCalledWith([{ id: "document" }]);
    expect(result.current.flightIds).toEqual(["flight-1", "flight-2"]);
    expect(result.current.warning).toBeNull();
    expect(mockViewer.clock.startTime.seconds).toBe(10);
    expect(mockViewer.clock.stopTime.seconds).toBe(70);
    expect(mockViewer.clock.shouldAnimate).toBe(true);
    expect(setTrajectoryDataSource).toHaveBeenLastCalledWith(expect.objectContaining({
      entities: { values: [expect.objectContaining({ id: "flight-1" }), expect.objectContaining({ id: "flight-2" })] },
    }));
    expect(mockViewer.timeline.zoomTo).toHaveBeenCalledWith(
      mockViewer.clock.startTime,
      mockViewer.clock.stopTime,
    );
  });

  it("loads the source but keeps it hidden when visible=false (no reload needed to toggle)", async () => {
    loadCzml.mockResolvedValue({
      entities: { values: [pathed("flight-1")] },
      clock: { startTime: makeTime(10), stopTime: makeTime(70) },
    });

    const { result } = renderHook(() => useObservedTrajectoryLayer(CZML_URL, false));
    await waitFor(() => expect(result.current.isLoaded).toBe(true));

    // The file is still loaded (parsed + added) ...
    expect(mockViewer.dataSources.add).toHaveBeenCalledTimes(1);
    // ... but the layer is hidden, so flipping `visible` later only toggles show.
    expect(mockViewer.dataSources.add.mock.calls[0][0].show).toBe(false);
  });

  it("shows the loaded source when visible=true", async () => {
    loadCzml.mockResolvedValue({
      entities: { values: [pathed("flight-1")] },
      clock: { startTime: makeTime(10), stopTime: makeTime(70) },
    });

    const { result } = renderHook(() => useObservedTrajectoryLayer(CZML_URL, true));
    await waitFor(() => expect(result.current.isLoaded).toBe(true));

    expect(mockViewer.dataSources.add.mock.calls[0][0].show).toBe(true);
  });

  it("replaces the bounded response when the backend runway URL changes", async () => {
    const runway05Url = `${CZML_URL}?runway=05L`;
    const runway23Url = `${CZML_URL}?runway=23R`;
    fetchMock
      .mockResolvedValueOnce(jsonResponse(observedResponse([
        { id: "document" },
        { id: "flight-05L" },
      ])))
      .mockResolvedValueOnce(jsonResponse(observedResponse([
        { id: "document" },
        { id: "flight-23R" },
      ])));
    loadCzml
      .mockResolvedValueOnce({
        entities: { values: [pathed("flight-05L", { show: true })] },
        clock: { startTime: makeTime(10), stopTime: makeTime(70) },
      })
      .mockResolvedValueOnce({
        entities: { values: [pathed("flight-23R", { show: true })] },
        clock: { startTime: makeTime(10), stopTime: makeTime(70) },
      });

    const { result, rerender } = renderHook(
      ({ url }) => useObservedTrajectoryLayer(url, true),
      { initialProps: { url: runway05Url } },
    );
    await waitFor(() => expect(result.current.flightIds).toEqual(["flight-05L"]));

    rerender({ url: runway23Url });
    await waitFor(() => expect(result.current.flightIds).toEqual(["flight-23R"]));
    expect(fetchMock).toHaveBeenNthCalledWith(1, runway05Url);
    expect(fetchMock).toHaveBeenNthCalledWith(2, runway23Url);
    expect(loadCzml).toHaveBeenCalledTimes(2);
  });

  it("draws its lines thick by the switch without loading again, and a layer loaded while it is on thick at once", async () => {
    const url2 = `${CZML_URL}?runway=23R`;
    fetchMock.mockResolvedValue(jsonResponse(observedResponse([{ id: "document" }, { id: "F1" }])));
    loadCzml.mockImplementation(async () => ({
      entities: { values: [pathed("F1", { show: true })] },
      clock: { startTime: makeTime(10), stopTime: makeTime(70) },
    }));
    const { result, rerender } = renderHook(({ url }) => useObservedTrajectoryLayer(url), { initialProps: { url: CZML_URL } });
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    expect(drawTracks.mock.calls[0][3]).toBeNull();
    setThick(true);
    rerender({ url: CZML_URL });
    const drawing = drawTracks.mock.results[0].value as { setLineWidth: ReturnType<typeof vi.fn> };
    expect(drawing.setLineWidth.mock.calls).toEqual([[TRAJECTORY_THICK_PATH_WIDTH]]);
    expect([fetchMock.mock.calls.length, drawTracks.mock.calls.length]).toEqual([1, 1]);
    rerender({ url: url2 });
    await waitFor(() => expect(drawTracks).toHaveBeenCalledTimes(2));
    expect(drawTracks.mock.calls[1][3]).toBe(TRAJECTORY_THICK_PATH_WIDTH);
  });

  it("renders every backend-selected verdict track and exposes compact metadata", async () => {
    const entities = [pathed("flight-fail", { show: false })];
    fetchMock.mockResolvedValue(jsonResponse(observedResponse(
      [{ id: "document" }, { id: "flight-fail" }],
      {
        counts: { pass: 4, fail: 1, undecided: 2 },
        byFlightId: { "flight-fail": "fail" },
        matched: 6,
        total: 7,
      },
      {
        total: 7,
        verdict_counts: { pass: 4, fail: 1, indeterminate: 2 },
        observed: { event_estimated_rate: 0.8 },
        lateral_m: { mean: 12.5 },
        vertical_m: { mean_abs: 4.5 },
      },
    )));
    loadCzml.mockResolvedValue({
      entities: { values: entities },
      clock: { startTime: makeTime(10), stopTime: makeTime(70) },
    });

    const { result } = renderHook(() => useObservedTrajectoryLayer(CZML_URL));
    await waitFor(() => expect(result.current.isLoaded).toBe(true));

    expect(result.current.flightIds).toEqual(["flight-fail"]);
    expect(result.current.observedVerdicts.counts).toEqual({ pass: 4, fail: 1, undecided: 2 });
    expect(result.current.observedEvaluation?.observed?.event_estimated_rate).toBe(0.8);
    expect(entities[0].show).toBe(true);
    // its point and line in its verdict's colour, its whole track drawn; no aircraft model unless selected
    expect(drawTracks).toHaveBeenCalledTimes(1);
    expect(drawTracks.mock.calls[0][2]).toEqual([expect.objectContaining({
      entity: entities[0], epoch: "epoch", track: { id: "flight-fail" },
      point: { css: "rgb(230, 70, 70)", px: TRAFFIC_POINT_PX }, line: { css: "rgb(230, 70, 70)", widthPx: TRAJECTORY_PATH_WIDTH },
    })]);
    expect((entities[0] as { model?: unknown }).model).toBeUndefined();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(loadCzml).toHaveBeenCalledTimes(1);
  });

  it("draws each flight in the CZML's own path colour when the response carries no verdicts", async () => {
    const entities = [pathed("flight-a")];
    fetchMock.mockResolvedValue(jsonResponse(observedResponse([{ id: "document" }, { id: "flight-a" }])));
    loadCzml.mockResolvedValue({ entities: { values: entities }, clock: { startTime: makeTime(10), stopTime: makeTime(70) } });

    const { result } = renderHook(() => useObservedTrajectoryLayer(CZML_URL));
    await waitFor(() => expect(result.current.isLoaded).toBe(true));

    expect(drawTracks.mock.calls[0][2]).toEqual([expect.objectContaining({
      point: { css: "rgb(1, 2, 3)", px: TRAFFIC_POINT_PX }, line: { css: "rgb(1, 2, 3)", widthPx: TRAJECTORY_PATH_WIDTH },
    })]);
  });

  it("gives the selected flight alone an aircraft model and its label, and takes them back when another is selected", async () => {
    const entities = [pathed("flight-a", { label: {} }), pathed("flight-b", { label: {} })];
    fetchMock.mockResolvedValue(jsonResponse(observedResponse([{ id: "document" }, { id: "flight-a" }, { id: "flight-b" }])));
    loadCzml.mockResolvedValue({ entities: { values: entities }, clock: { startTime: makeTime(10), stopTime: makeTime(70) } });
    selectFlight("flight-a");

    const { result, rerender } = renderHook(() => useObservedTrajectoryLayer(CZML_URL));
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    const modelled = () => entities.map((entity) => entity.model !== undefined);
    const labelled = () => entities.map((entity) => entity.label!.show!.getValue());
    await waitFor(() => expect(modelled()).toEqual([true, false]));
    expect(labelled()).toEqual([true, false]);

    selectFlight("flight-b");
    rerender();
    await waitFor(() => expect(modelled()).toEqual([false, true]));
    expect(labelled()).toEqual([false, true]);
  });
});
