import { act, renderHook, waitFor } from "@testing-library/react";
import * as Cesium from "cesium";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { COMPARISON_INDEX_SCHEMA_VERSION } from "../../data/airportData";
import { MAX_FLIGHT_KEYS_PER_REQUEST } from "../../data/observedTracks";
import { forgetComparisonIndexes } from "../../data/comparisonFetch";
import { clearEntryCache } from "../../utils/sceneTime";
import { DEFAULT_MODEL_BUDGET } from "../../utils/trajectoryRenderModel";

/**
 * The comparison layer with a traffic window's recorded aircraft: the REAL Cesium data sources, a viewer double,
 * and the backend / publication files answered by `router.serve`.
 */

const { appState, router } = vi.hoisted(() => ({
  appState: {
    viewer: null as unknown,
    layers: { trajectories: true },
    mode: "evaluation",
    trajectoryComparison: true,
    trajectoryComparisonCategory: "traffic_m1_runway" as string | null,
    trajectoryComparisonKinds: {
      reference: true, optimizer: false, simulator: true, predicted: true, lookback: true,
    },
    activeAirportCode: "KRDU",
    selectedRunway: null as string | null,
    selectedFlightId: null as string | null,
    trajectorySampleCount: 0,                      // 0: every group of the index is shown
    setSelectedFlightId: () => undefined,
    setTrajectoryDataSource: () => undefined,
    setSceneTime: vi.fn(),
  },
  router: {
    serve: (async (_url: string) => undefined) as (url: string) => Promise<unknown>,
    /** The packets route's requests: each file's name and the ids asked for. */
    packets: [] as Array<{ file: string; ids: string[] }>,
  },
}));

vi.mock("../../context/AppContext", () => ({ useApp: () => appState }));
vi.mock("../../utils/fetchJson", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../utils/fetchJson")>()),
  fetchJson: (url: string) => router.serve(url),
  // the packets route reads as its file's name, filtered to the ids asked for (`fetchComparisonPackets`)
  fetchJsonWith: async (_url: string, init: RequestInit) => {
    const { file, ids } = JSON.parse(init.body as string) as { file: string; ids: string[] };
    router.packets.push({ file, ids });
    const [document, ...packets] = await router.serve(file) as Array<{ id: string }>;
    return [document, ...packets.filter((packet) => ids.includes(packet.id))];
  },
}));

import { useComparisonTrajectoryLayer } from "../useComparisonTrajectoryLayer";

const EPOCH = "2026-04-01T08:00:00Z";
const epochPlus = (seconds: number) =>
  Cesium.JulianDate.addSeconds(Cesium.JulianDate.fromIso8601(EPOCH), seconds, new Cesium.JulianDate());

const A = "AAL100_05L_a00001_20260501T000300Z";      // two commanded flights, one per runway
const B = "BAW200_05R_b00002_20260501T020300Z";
const ENTRY_UTC: Record<string, string> = {          // the roster's entry of each (their landing is 3 minutes later)
  [A]: "2026-05-01T00:00:00.000Z",
  [B]: "2026-05-01T02:00:00.000Z",
};
const landingDayOf = (key: string) => key.replace(/^.*_(\d{4})(\d{2})(\d{2})T\d{6}Z$/, "$1-$2-$3");

function group(key: string, runway: string, recorded: string[], startOffsetsS: number[]) {
  return {
    group: key, flightId: key.split("_")[0], runway, airport: "KRDU", czml: `comparison_KRDU_${runway}_g.czml`,
    status: "solved", finalTimeS: 300, initialState: null, entities: [`ref-${key}`, `sim-${key}`],
    traffic: { outcome: "separated", recorded: recorded.map((k) => `ref-${k}`), startOffsetsS },
  };
}

function indexOf(groups: unknown[], scene?: unknown) {
  return {
    schemaVersion: COMPARISON_INDEX_SCHEMA_VERSION, generation: "g", epoch: EPOCH, startHidden: true,
    referenceSource: "canonicalObserved", evaluationReport: "r.json", groups,
    ...(scene ? { scene } : {}),
  };
}

/** An arrival-window flight: t = 0 at its own entry, `durationS` long, with an aircraft model. */
function flightPacket(id: string, durationS: number) {
  return {
    id, name: id.split("_")[0],
    model: { gltf: "/models/aircraft.glb" },
    position: {
      epoch: EPOCH, interpolationAlgorithm: "LINEAR",
      cartographicDegrees: [0, -78.0, 35.0, 1000, durationS, -77.0, 35.0, 900],
    },
    path: { show: true, leadTime: 0, trailTime: 300, width: 2, material: { solidColor: { color: { rgba: [235, 235, 235, 200] } } } },
  };
}

const EPOCH_ISO = "2026-04-01T08:00:00Z";             // the index's display epoch (indexOf)
const NEIGHBOUR_DURATION_S = 300;
const REFERENCE_DURATION_S = 200;

/** Answers the index, the comparison CZMLs and the backend's arrival window; records each backend request's keys. */
function serve(
  groups: unknown[],
  requests: string[][],
  { withClock = true, scene, resultClockS, backendClockS = REFERENCE_DURATION_S, durations = {}, unserved = [],
    entries = ENTRY_UTC }:
    {
      withClock?: boolean; scene?: unknown; resultClockS?: number; backendClockS?: number;
      /** Durations by flight key (default: REFERENCE_DURATION_S for A and B), a result's by `sim-<key>` (default: its reference's). */
      durations?: Record<string, number>;
      /** Keys the backend answers without a packet (and whose result path the CZML lacks). */
      unserved?: string[];
      /** The roster's entry time of each flight key (`/traffic/arrivals`); a key absent is not in the roster. */
      entries?: Record<string, string>;
    } = {},
) {
  router.serve = async (url: string) => {
    if (url.includes("/traffic/arrivals?")) {
      const day = new URL(url, "http://backend").searchParams.get("date");
      return {
        airport: "KRDU", date: day,
        arrivals: Object.entries(entries).filter(([key]) => landingDayOf(key) === day).map(([flightKey, entryUtc]) => ({
          flightKey, callsign: flightKey.split("_")[0], runway: "05L", type: null, entryUtc, landingUtc: entryUtc })),
      };
    }
    if (url.endsWith("/comparison_index.json")) return indexOf(groups, scene);
    if (url.endsWith(".czml")) {
      const here = (groups as Array<{ group: string; czml: string }>)
        .filter((g) => url.endsWith(g.czml) && !unserved.includes(g.group));
      return [{
        id: "document", name: "result", version: "1.0",
        ...(resultClockS === undefined ? {} : { clock: {
          interval: `${EPOCH}/${epochPlus(resultClockS).toString()}`, currentTime: EPOCH,
          multiplier: 60, range: "LOOP_STOP", step: "SYSTEM_CLOCK_MULTIPLIER",
        } }),
      }, ...here.map((g) => flightPacket(`sim-${g.group}`,
        durations[`sim-${g.group}`] ?? durations[g.group] ?? REFERENCE_DURATION_S))];
    }
    const keys = new URL(url, "http://backend").searchParams.getAll("flight_key");
    requests.push(keys);
    return {
      schemaVersion: "observed-trajectories-v2", trackWindow: "arrival", verdicts: null, evaluation: null,
      czml: [
        {
          id: "document", name: "observed", version: "1.0",
          ...(withClock ? {
            clock: {
              interval: `${EPOCH}/${epochPlus(backendClockS).toString()}`, currentTime: EPOCH,
              multiplier: 60, range: "LOOP_STOP", step: "SYSTEM_CLOCK_MULTIPLIER",
            },
          } : {}),
        },
        ...keys.filter((key) => !unserved.includes(key)).map((key) =>
          flightPacket(key, durations[key] ?? (key === A || key === B ? REFERENCE_DURATION_S : NEIGHBOUR_DURATION_S))),
      ],
    };
  };
}

function viewerDouble() {
  const sources: Cesium.DataSource[] = [];
  // the layer's drawn tracks (`scene/drawnTracks.ts`): its point and line collections
  const added: unknown[] = [];
  const primitives = { added, add: (p: unknown) => { added.push(p); return p; },
    remove: (p: unknown) => added.splice(added.indexOf(p), 1).length > 0 };
  return {
    sources,
    dataSources: {
      add: vi.fn((source: Cesium.DataSource) => { sources.push(source); return Promise.resolve(source); }),
      remove: vi.fn((source: Cesium.DataSource) => { sources.splice(sources.indexOf(source), 1); return true; }),
    },
    clock: {} as Record<string, unknown>,
    camera: { heading: 0, flyToBoundingSphere: vi.fn() },
    timeline: { zoomTo: vi.fn() },
    scene: { canvas: document.createElement("canvas"), preUpdate: new Cesium.Event(), primitives },
    primitives,
    isDestroyed: () => false,
    trackedEntity: undefined,
  };
}

type Viewer = ReturnType<typeof viewerDouble>;
/** The neighbours' data source (a CZML data source takes its name from its document packet, so find it by its entities). */
const trafficSource = (viewer: Viewer) =>
  viewer.sources.find((source) => source.entities.values.some((entity) => entity.id.startsWith("traffic-"))) as
    Cesium.CzmlDataSource | undefined;
const trafficIds = (viewer: Viewer) =>
  trafficSource(viewer)!.entities.values.filter((e) => e.id !== "document").map((e) => e.id);
/** ``entity``'s point among the layer's drawn points (`scene/drawnTracks.ts`: a point carries its entity as its id). */
const pointOf = (viewer: Viewer, entity: Cesium.Entity): Cesium.PointPrimitive | undefined => {
  for (const collection of viewer.primitives.added) {
    if (!(collection instanceof Cesium.PointPrimitiveCollection)) continue;
    for (let i = 0; i < collection.length; i += 1) if (collection.get(i).id === entity) return collection.get(i);
  }
  return undefined;
};
/** Every source on the viewer is drawn once (its points and its 1 px lines, one frame loop), and nothing else is. */
const expectOneDrawingPerSource = (viewer: Viewer) => {
  expect(viewer.primitives.added).toHaveLength(2 * viewer.sources.length);
  expect(viewer.scene.preUpdate.numberOfListeners).toBe(viewer.sources.length);
};
const sampleKeys = (prefix: string, n: number) => Array.from({ length: n }, (_, i) => `${prefix}${i}_05L_c00000_20260501T0000${i % 60}Z`);

let viewer: Viewer;
let requests: string[][];

beforeEach(() => {
  viewer = viewerDouble();
  requests = [];
  appState.viewer = viewer;
  appState.selectedRunway = null;
  appState.selectedFlightId = null;
  appState.mode = "evaluation";
  appState.trajectoryComparison = true;
  appState.trajectorySampleCount = 0;
  appState.setSceneTime.mockClear();
  clearEntryCache();
  forgetComparisonIndexes();
  router.packets = [];
  appState.trajectoryComparisonCategory = "traffic_m1_runway";
  appState.layers = { trajectories: true };
  appState.trajectoryComparisonKinds = { ...appState.trajectoryComparisonKinds, reference: true };
});

afterEach(() => vi.restoreAllMocks());

describe("useComparisonTrajectoryLayer's result files", () => {
  it("asks each file for the packets of the drawn groups only", async () => {
    appState.trajectorySampleCount = 1;
    appState.selectedRunway = "05L";
    const C = "CAL300_05L_c00003_20260501T040300Z";
    serve([group(A, "05L", [], []), group(B, "05R", [], []), group(C, "05L", [], [])], []);

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    // one group of 05L drawn (A or C): its file is asked for that group's entities, the other files not at all
    expect(router.packets).toHaveLength(1);
    const [{ file, ids }] = router.packets;
    expect(file).toBe("comparison_KRDU_05L_g.czml");
    expect([[`ref-${A}`, `sim-${A}`], [`ref-${C}`, `sim-${C}`]]).toContainEqual(ids);
  });
});

describe("useComparisonTrajectoryLayer with a traffic window", () => {
  it("shows ONE window: the first group's neighbours, and asks for no other window's", async () => {
    const [a1, a2] = sampleKeys("A", 2);
    const [b1] = sampleKeys("B", 1);
    serve([group(A, "05L", [a1, a2], [-10, 20]), group(B, "05R", [b1], [5])], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    expect(trafficIds(viewer).sort()).toEqual([`traffic-${A}/${a1}`, `traffic-${A}/${a2}`].sort());
    expect(requests.flat()).not.toContain(b1);                    // B's neighbours are not even requested
  });

  it("hides the other windows' controlled aircraft and records, and keeps every window in the list", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5])], requests, { resultClockS: 200 });

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());

    expect(result.current.flightIds.sort()).toEqual([A, B]);             // both windows are in the Flights table
    expect([referenceEntity(viewer, A).show, referenceEntity(viewer, B).show]).toEqual([true, false]);   // A's record
    const sim = (key: string) => viewer.sources.flatMap((src) => src.entities.values).find((e) => e.id === `sim-${key}`)!;
    expect([sim(A).show, sim(B).show]).toEqual([true, false]);           // A's optimized path is drawn, B's is not
  });

  it("swaps the shown window when another flight is selected, and then no neighbour of the first is shown", async () => {
    const [a1, a2] = sampleKeys("A", 2);
    const [b1] = sampleKeys("B", 1);
    serve([group(A, "05L", [a1, a2], [-10, 20]), group(B, "05R", [b1], [5])], requests);

    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    const first = trafficSource(viewer)!;

    appState.selectedFlightId = B;                                      // a click on B's row of the Flights table
    rerender();
    await waitFor(() => expect(trafficIds(viewer)).toEqual([`traffic-${B}/${b1}`]));
    expect(viewer.dataSources.remove).toHaveBeenCalledWith(first, true);
    expect(viewer.sources.flatMap((src) => src.entities.values).some((e) => e.id.startsWith(`traffic-${A}/`))).toBe(false);
    expect([referenceEntity(viewer, A).show, referenceEntity(viewer, B).show]).toEqual([false, true]);
    const sim = (key: string) => viewer.sources.flatMap((src) => src.entities.values).find((e) => e.id === `sim-${key}`)!;
    expect([sim(A).show, sim(B).show]).toEqual([false, true]);
    expect(trafficSource(viewer)!.show).toBe(true);
    expectOneDrawingPerSource(viewer);                                  // the first window's neighbours undrawn with them

    appState.selectedFlightId = A;                                      // and back: A's neighbours again, not refetched
    rerender();
    await waitFor(() => expect(trafficIds(viewer).sort()).toEqual([`traffic-${A}/${a1}`, `traffic-${A}/${a2}`].sort()));
    expect([referenceEntity(viewer, A).show, referenceEntity(viewer, B).show]).toEqual([true, false]);
    expect(requests.flat().filter((key) => key === a1)).toHaveLength(1);
  });

  it("draws the first window when the selected flight is none of the groups", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    appState.selectedFlightId = "SOMEONE_ELSE_05L_x00000_20260101T000000Z";
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5])], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    expect(trafficIds(viewer)).toEqual([`traffic-${A}/${a1}`]);
  });

  it("puts the clock on the shown window's own span, and on the other's when it is selected", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5])], requests, { durations: { [A]: 200, [B]: 350 } });
    const stop = () => Cesium.JulianDate.secondsDifference(viewer.clock.stopTime as Cesium.JulianDate, epochPlus(0));

    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    expect(stop()).toBe(200);
    appState.selectedFlightId = B;
    rerender();
    await waitFor(() => expect(stop()).toBe(350));
    expect(Cesium.JulianDate.secondsDifference(viewer.clock.startTime as Cesium.JulianDate, epochPlus(0))).toBe(0);
  });

  it("drops a window's neighbours while the next window's are fetched", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5])], requests);
    const answer = router.serve;
    let release: () => void = () => undefined;
    const held = new Promise<void>((resolve) => { release = resolve; });
    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());

    router.serve = async (url: string) => {
      if (url.includes("/trajectories?") && new URL(url, "http://backend").searchParams.getAll("flight_key").includes(b1)) {
        await held;
      }
      return answer(url);
    };
    appState.selectedFlightId = B;
    rerender();
    await waitFor(() => expect(trafficSource(viewer)).toBeUndefined());     // A's are gone before B's have arrived
    release();
    await waitFor(() => expect(trafficIds(viewer)).toEqual([`traffic-${B}/${b1}`]));
  });

  it("keeps the window drawn when the selection is cleared (Reset view); only a group key changes it", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5])], requests);

    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    appState.selectedFlightId = B;
    rerender();
    await waitFor(() => expect(trafficIds(viewer)).toEqual([`traffic-${B}/${b1}`]));
    const removed = viewer.dataSources.remove.mock.calls.length;

    appState.selectedFlightId = null;                                   // Reset view
    rerender();
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 50)); });
    expect(trafficIds(viewer)).toEqual([`traffic-${B}/${b1}`]);        // still B's window, not the first group's
    expect([referenceEntity(viewer, A).show, referenceEntity(viewer, B).show]).toEqual([false, true]);
    expect(viewer.dataSources.remove.mock.calls).toHaveLength(removed);

    appState.selectedFlightId = "SOMEONE_ELSE_05L_x00000_20260101T000000Z";   // a flight that is none of the groups
    rerender();
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 30)); });
    expect(trafficIds(viewer)).toEqual([`traffic-${B}/${b1}`]);
  });

  it("clears the layer's error when the next window starts to be drawn", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    // the backend serves no track for B: its window has no span to cut its neighbours to
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5])], requests, { unserved: [B] });

    const { result, rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    appState.selectedFlightId = B;
    rerender();
    await waitFor(() => expect(result.current.error ?? "").toMatch(/no clock to cut/));

    appState.selectedFlightId = A;                                      // the good window again
    rerender();
    await waitFor(() => expect(result.current.error).toBeNull());
    await waitFor(() => expect(trafficIds(viewer)).toEqual([`traffic-${A}/${a1}`]));
  });

  it("publishes the real time of the shown window's start — its commanded flight's roster entry — and follows a swap", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5])], requests);

    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(appState.setSceneTime).toHaveBeenCalledWith({ startUtc: ENTRY_UTC[A], epoch: EPOCH_ISO }));

    appState.selectedFlightId = B;
    rerender();
    await waitFor(() => expect(appState.setSceneTime).toHaveBeenLastCalledWith({ startUtc: ENTRY_UTC[B], epoch: EPOCH_ISO }));
    // unknown while it is looked up: the readout never shows the last window's time for this one
    const calls = appState.setSceneTime.mock.calls.map(([time]) => time);
    expect(calls.lastIndexOf(null)).toBeGreaterThan(calls.findIndex((time) => time?.startUtc === ENTRY_UTC[A]));
  });

  it("says why the real time is unknown when the roster does not have the flight — a warning, not an error — and still draws the window", async () => {
    const [a1] = sampleKeys("A", 1);
    serve([group(A, "05L", [a1], [10])], requests, { entries: {} });

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.warning ?? "").toMatch(/Scene time unavailable: .* is not in the KRDU arrivals roster/));
    expect(result.current.error).toBeNull();                              // the red banner is for what failed to draw
    expect(trafficIds(viewer)).toEqual([`traffic-${A}/${a1}`]);
    expect(appState.setSceneTime).not.toHaveBeenCalledWith(expect.objectContaining({ startUtc: expect.any(String) }));
  });

  it("warns, never errors, when a swapped-to window's real time is unknown; the warning goes with the window and the files' warning stays", async () => {
    const [a1] = sampleKeys("A", 1);
    const [b1] = sampleKeys("B", 1);
    // A's entry is in the roster, B's is not; the result file of a third group cannot be read
    const C = "CAL300_05L_c00003_20260501T040300Z";
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [b1], [5]),
           { ...group(C, "05L", [], []), czml: "comparison_KRDU_05L_missing.czml" }],
      requests, { entries: { [A]: ENTRY_UTC[A] } });
    const answer = router.serve;
    router.serve = async (url: string) => {
      if (url.endsWith("comparison_KRDU_05L_missing.czml")) throw new Error("HTTP 500");
      return answer(url);
    };
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const filesWarning = "1 comparison trajectory file(s) could not be loaded.";

    const { result, rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(appState.setSceneTime).toHaveBeenCalledWith({ startUtc: ENTRY_UTC[A], epoch: EPOCH_ISO }));
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    expect(result.current.warning).toBe(filesWarning);

    appState.selectedFlightId = B;                                           // B is not in the roster
    rerender();
    await waitFor(() => expect(result.current.warning ?? "").toMatch(/Scene time unavailable: .* is not in the KRDU arrivals roster/));
    expect(result.current.warning).toContain(filesWarning);
    expect(result.current.error).toBeNull();                                 // a warning: the red banner is for failures
    expect(trafficIds(viewer)).toEqual([`traffic-${B}/${b1}`]);              // and B's window is drawn

    appState.selectedFlightId = A;                                           // back to a window with a known time
    rerender();
    await waitFor(() => expect(result.current.warning).toBe(filesWarning));
    expect(result.current.error).toBeNull();
  });

  it("does not move the camera for a published category", async () => {
    const [a1] = sampleKeys("A", 1);
    serve([group(A, "05L", [a1], [10])], requests);
    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    expect(viewer.camera.flyToBoundingSphere).not.toHaveBeenCalled();
  });

  const spanOf = (id: string): [number, number] => {
    const availability = trafficSource(viewer)!.entities.getById(id)!.availability!;
    return [Cesium.JulianDate.secondsDifference(availability.start, epochPlus(0)),
            Cesium.JulianDate.secondsDifference(availability.stop, epochPlus(0))];
  };

  const drawnAtS = (id: string, seconds: number) =>
    trafficSource(viewer)!.entities.getById(id)!.position!.getValue(epochPlus(seconds));

  it("puts each recorded aircraft at its offset on the group's clock", async () => {
    const [a1, a2] = sampleKeys("A", 2);
    serve([group(A, "05L", [a1, a2], [20, 60])], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    // entering 20 s and 60 s after the commanded aircraft, inside the clock (0..200 s): drawn from there
    expect(drawnAtS(`traffic-${A}/${a1}`, 19)).toBeUndefined();
    expect(drawnAtS(`traffic-${A}/${a1}`, 20)).toBeDefined();
    expect(drawnAtS(`traffic-${A}/${a2}`, 59)).toBeUndefined();
    expect(drawnAtS(`traffic-${A}/${a2}`, 60)).toBeDefined();
  });

  it("leaves the clock to the groups' own span and clips the neighbours to it, on purpose", async () => {
    const [a1, a2, a3] = sampleKeys("A", 3);
    // The reference spans 0..200 s; the neighbours (300 s long) enter 100 s before it, 50 s into it, 600 s after it.
    serve([group(A, "05L", [a1, a2, a3], [-100, 50, 600])], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(viewer.clock.stopTime).toBeDefined());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());

    // the clock is the reference's: neighbours that came before or go on after it do not move it
    expect(Cesium.JulianDate.secondsDifference(viewer.clock.startTime as Cesium.JulianDate, epochPlus(0))).toBe(0);
    expect(Cesium.JulianDate.secondsDifference(viewer.clock.stopTime as Cesium.JulianDate, epochPlus(0))).toBe(REFERENCE_DURATION_S);
    // on the group's own clock a neighbour is drawn as the group's tracks: its line over the clock (cut to it: airborne at
    // the clock start, mid-flight from there), its aircraft from its entry
    expect(spanOf(`traffic-${A}/${a1}`)).toEqual([0, REFERENCE_DURATION_S]);
    expect(spanOf(`traffic-${A}/${a2}`)).toEqual([0, REFERENCE_DURATION_S]);
    expect(drawnAtS(`traffic-${A}/${a1}`, 0)).toBeDefined();
    expect(drawnAtS(`traffic-${A}/${a2}`, 49)).toBeUndefined();
    // entering after the clock stop: not shown at all — not even loaded
    expect(trafficSource(viewer)!.entities.getById(`traffic-${A}/${a3}`)).toBeUndefined();
  });

  it("parks a neighbour and a result that end before the clock stops at their last point, as the reference", async () => {
    const [a1] = sampleKeys("A", 1);
    // the reference 0..200 s; the neighbour enters at 50 s and lands at 150 s; the result lands at 120 s
    serve([group(A, "05L", [a1], [50])], requests, { durations: { [a1]: 100, [`sim-${A}`]: 120 } });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    const neighbour = trafficSource(viewer)!.entities.getById(`traffic-${A}/${a1}`)!;
    expect(neighbour.isAvailable(epochPlus(180))).toBe(true);
    expect(Cesium.Cartesian3.equalsEpsilon(drawnAtS(neighbour.id, 180), drawnAtS(neighbour.id, 150), 0, 1e-6)).toBe(true);
    const result = viewer.sources.flatMap((src) => src.entities.values).find((e) => e.id === `sim-${A}`)!;
    expect(result.availability).toBeUndefined();
    const resultAt = (seconds: number) => result.position!.getValue(epochPlus(seconds))!;
    expect(Cesium.Cartesian3.equalsEpsilon(resultAt(180), resultAt(120), 0, 1e-6)).toBe(true);
  });

  it("loads only the neighbours that have something left inside the clock, each a point", async () => {
    // 10 enter inside the reference's span, 40 only after its stop
    const inside = sampleKeys("I", 10);
    const outside = sampleKeys("O", 40);
    serve([group(A, "05L", [...inside, ...outside], [...inside.map(() => 10), ...outside.map(() => 600)])], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    expect(trafficIds(viewer).sort()).toEqual(inside.map((key) => `traffic-${A}/${key}`).sort());
    expect(trafficSource(viewer)!.entities.values.every((e) => e.model === undefined && pointOf(viewer, e) !== undefined)).toBe(true);
  });

  it("draws no traffic source at all when every neighbour is outside the clock", async () => {
    const [a1] = sampleKeys("A", 1);
    serve([group(A, "05L", [a1], [600])], requests);

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    expect(result.current.error).toBeNull();
    expect(trafficSource(viewer)).toBeUndefined();
  });

  it("refuses to draw a window's recorded aircraft when the window has no clock to cut them to", async () => {
    const [a1] = sampleKeys("A", 1);
    // the backend serves no track for the window's own flight: nothing gives the window a span
    serve([group(A, "05L", [a1], [10])], requests, { unserved: [A] });

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.error ?? "").toMatch(/no clock to cut the recorded aircraft's availability to/));
    expect(trafficSource(viewer)).toBeUndefined();
  });

  it("draws every neighbour as a point and none as an aircraft model, however many there are", async () => {
    const neighbours = sampleKeys("N", DEFAULT_MODEL_BUDGET + 10);
    serve([group(A, "05L", neighbours, neighbours.map(() => 0))], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    const drawn = trafficSource(viewer)!.entities.values.filter((e) => e.id !== "document");
    expect(drawn).toHaveLength(DEFAULT_MODEL_BUDGET + 10);
    expect(drawn.every((e) => e.model === undefined && pointOf(viewer, e) !== undefined)).toBe(true);
  });

  it("asks the backend for the recorded aircraft in requests of at most the backend's limit", async () => {
    const neighbours = sampleKeys("N", 2 * MAX_FLIGHT_KEYS_PER_REQUEST + 500);
    serve([group(A, "05L", neighbours, neighbours.map(() => 0))], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    expect(requests.map((keys) => keys.length)).toEqual([1, MAX_FLIGHT_KEYS_PER_REQUEST, MAX_FLIGHT_KEYS_PER_REQUEST, 500]);
    expect(requests[0]).toEqual([A]);                                  // the group's own reference
    expect(requests.slice(1).flat()).toEqual(neighbours);              // every neighbour once, in order
    expect(trafficIds(viewer)).toHaveLength(neighbours.length);
  });

  it("loads nothing when the layer is torn down while the neighbours are still being fetched", async () => {
    const [a1] = sampleKeys("A", 1);
    serve([group(A, "05L", [a1], [0])], requests);
    const answer = router.serve;
    let release: () => void = () => undefined;
    const held = new Promise<void>((resolve) => { release = resolve; });
    let neighboursAsked = false;
    router.serve = async (url: string) => {
      const keys = url.includes("/trajectories?") ? new URL(url, "http://backend").searchParams.getAll("flight_key") : [];
      if (keys.includes(a1)) {                                        // the neighbours' request, held open
        neighboursAsked = true;
        await held;
      }
      return answer(url);
    };
    const load = vi.spyOn(Cesium.CzmlDataSource.prototype, "load");

    const { unmount } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(neighboursAsked).toBe(true));
    unmount();
    await act(async () => { release(); await new Promise((resolve) => setTimeout(resolve, 20)); });

    const loaded = load.mock.calls.flatMap(([czml]) => (czml as Array<{ id: string }>).map((packet) => packet.id));
    expect(loaded.some((id) => id.startsWith("traffic-"))).toBe(false);   // never even parsed
    expect(trafficSource(viewer)).toBeUndefined();
  });

  it("removes the neighbours' data source with the others when the layer is torn down", async () => {
    const [a1] = sampleKeys("A", 1);
    serve([group(A, "05L", [a1], [0])], requests);

    const { unmount } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    const added = [...viewer.sources];
    expect(added).toContain(trafficSource(viewer));
    unmount();

    for (const source of added) expect(viewer.dataSources.remove).toHaveBeenCalledWith(source, true);
    expect(viewer.sources).toHaveLength(0);
    expectOneDrawingPerSource(viewer);                                  // every drawing removed: no primitive, no loop
  });

  it("shows the neighbours with the Reference switch and the trajectories layer", async () => {
    const [a1] = sampleKeys("A", 1);
    serve([group(A, "05L", [a1], [0])], requests);

    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)?.show).toBe(true));

    appState.trajectoryComparisonKinds = { ...appState.trajectoryComparisonKinds, reference: false };
    rerender();
    await waitFor(() => expect(trafficSource(viewer)!.show).toBe(false));

    appState.trajectoryComparisonKinds = { ...appState.trajectoryComparisonKinds, reference: true };
    rerender();
    await waitFor(() => expect(trafficSource(viewer)!.show).toBe(true));

    appState.layers = { trajectories: false };
    rerender();
    await waitFor(() => expect(trafficSource(viewer)!.show).toBe(false));
    appState.layers = { trajectories: true };
  });

  it("asks for, and draws, no neighbours for a category without traffic", async () => {
    const plain = { ...group(A, "05L", [], []), traffic: undefined };
    serve([plain], requests);

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(viewer.sources.length).toBeGreaterThan(0));
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
    expect(requests).toEqual([[A]]);
    expect(trafficSource(viewer)).toBeUndefined();
  });
  it("reloads a traffic window's category when the sample count changes (only a scene ignores it)", async () => {
    const [a1] = sampleKeys("A", 1);
    serve([group(A, "05L", [a1], [10]), group(B, "05R", [a1], [20])], requests);

    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    const first = trafficSource(viewer)!;
    appState.trajectorySampleCount = 1;
    rerender();
    await waitFor(() => expect(viewer.dataSources.remove).toHaveBeenCalledWith(first, true));
  });
});

// ── An M2 run as one scene ───────────────────────────────────────────────────

/** A scene group: no `traffic` of its own; its place on the scene clock. */
function sceneGroup(key: string, runway: string, startOffsetS: number) {
  const { traffic: _traffic, ...plain } = group(key, runway, [], []);
  return { ...plain, scene: { startOffsetS, outcome: "separated", delayS: 0 } };
}

function sceneOf(background: string[], startOffsetsS: number[]) {
  return {
    startUtc: "2026-05-21T17:47:18.959Z",
    background: { recorded: background.map((key) => `ref-${key}`), startOffsetsS },
  };
}

const referenceSource = (viewer: Viewer) =>
  viewer.sources.find((source) => source.entities.values.some((entity) => entity.id === A));
const referenceEntity = (viewer: Viewer, key: string) => referenceSource(viewer)!.entities.getById(key)!;
const spanSeconds = (entity: Cesium.Entity): [number, number] => [
  Cesium.JulianDate.secondsDifference(entity.availability!.start, epochPlus(0)),
  Cesium.JulianDate.secondsDifference(entity.availability!.stop, epochPlus(0)),
];

describe("useComparisonTrajectoryLayer with an M2 scene", () => {
  it("shows every group, whatever the sample count and the runway selector", async () => {
    appState.trajectorySampleCount = 1;
    appState.selectedRunway = "05L";
    serve([sceneGroup(A, "05L", 0), sceneGroup(B, "05R", 500)], requests, { scene: sceneOf([], []) });

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    expect(requests).toEqual([[A, B]]);
    expect(result.current.flightIds.sort()).toEqual([A, B]);
  });

  it("publishes the scene's real start for the readout, and none of a window's lookups", async () => {
    serve([sceneGroup(A, "05L", 0), sceneGroup(B, "05R", 500)], requests, { scene: sceneOf([], []) });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(appState.setSceneTime).toHaveBeenCalledWith({
      startUtc: "2026-05-21T17:47:18.959Z", epoch: EPOCH_ISO }));
  });

  it("draws each group's reference on the scene clock, at its offset, and only while it flies", async () => {
    serve([sceneGroup(A, "05L", 0), sceneGroup(B, "05R", 500)], requests, { scene: sceneOf([], []) });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(referenceSource(viewer)).toBeDefined());
    // the backend serves both at their own entry (0 .. 200 s); B enters 500 s into the scene
    expect(spanSeconds(referenceEntity(viewer, A))).toEqual([0, REFERENCE_DURATION_S]);
    expect(spanSeconds(referenceEntity(viewer, B))).toEqual([500, 500 + REFERENCE_DURATION_S]);
    const lonAt = (key: string, seconds: number) => Cesium.Math.toDegrees(Cesium.Cartographic.fromCartesian(
      referenceEntity(viewer, key).position!.getValue(epochPlus(seconds))!).longitude);
    expect(lonAt(B, 500)).toBeCloseTo(-78.0, 6);                       // B's first sample, 500 s in
    expect(lonAt(B, 600)).toBeCloseTo(-77.5, 4);                       // half way along its 200 s track at 600 s
  });

  it("shows a scene's result only while it flies, as its reference", async () => {
    serve([sceneGroup(A, "05L", 0)], requests, { scene: sceneOf([], []) });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(viewer.sources.flatMap((src) => src.entities.values).some((e) => e.id === `sim-${A}`))
      .toBe(true));
    const result = viewer.sources.flatMap((src) => src.entities.values).find((e) => e.id === `sim-${A}`)!;
    expect(spanSeconds(result)).toEqual([0, REFERENCE_DURATION_S]);
  });

  it("loads the background once for the whole scene, not once per group", async () => {
    const [bg1, bg2] = sampleKeys("G", 2);
    serve([sceneGroup(A, "05L", 0), sceneGroup(B, "05R", 500)], requests,
      { scene: sceneOf([bg1, bg2], [10, 20]) });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    expect(trafficIds(viewer).sort()).toEqual([`traffic-scene/${bg1}`, `traffic-scene/${bg2}`].sort());
    expect(requests).toEqual([[A, B], [bg1, bg2]]);                    // one request for the background
  });

  it("puts the background on the scene clock and clips it to the clock like a traffic window's neighbours", async () => {
    const [before, inside, after] = sampleKeys("G", 3);
    // The groups span 0..700 s on the scene clock (B's shifted reference ends last). The background (300 s long)
    // enters 100 s before it, 650 s into it, 900 s after its start.
    serve([sceneGroup(A, "05L", 0), sceneGroup(B, "05R", 500)], requests,
      { scene: sceneOf([before, inside, after], [-100, 650, 900]), resultClockS: 650, backendClockS: 900 });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    const end = 500 + REFERENCE_DURATION_S;
    expect(spanSeconds(trafficSource(viewer)!.entities.getById(`traffic-scene/${before}`)!)).toEqual([0, REFERENCE_DURATION_S]);
    expect(spanSeconds(trafficSource(viewer)!.entities.getById(`traffic-scene/${inside}`)!)).toEqual([650, end]);
    expect(trafficSource(viewer)!.entities.getById(`traffic-scene/${after}`)).toBeUndefined();     // after the stop: not loaded
  });

  it("takes the viewer clock from the groups' spans on the scene clock, shifted references included", async () => {
    const [bg] = sampleKeys("G", 1);
    // The result files' clock stops at 650 s, the backend's own document clock at 900 s; the shifted reference of B
    // ends at 700 s. The scene clock is 0 .. 700: the longest group span, not the backend's unshifted document.
    serve([sceneGroup(A, "05L", 0), sceneGroup(B, "05R", 500)], requests,
      { scene: sceneOf([bg], [900]), resultClockS: 650, backendClockS: 900 });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(viewer.clock.stopTime).toBeDefined());
    expect(Cesium.JulianDate.secondsDifference(viewer.clock.startTime as Cesium.JulianDate, epochPlus(0))).toBe(0);
    expect(Cesium.JulianDate.secondsDifference(viewer.clock.stopTime as Cesium.JulianDate, epochPlus(0))).toBe(700);
  });

  it("draws the whole background as points and none as an aircraft model", async () => {
    const background = sampleKeys("G", DEFAULT_MODEL_BUDGET + 10);
    serve([sceneGroup(A, "05L", 0)], requests, { scene: sceneOf(background, background.map(() => 10)) });

    renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    const drawn = trafficSource(viewer)!.entities.values;
    expect(drawn).toHaveLength(DEFAULT_MODEL_BUDGET + 10);
    expect(drawn.every((e) => e.model === undefined && pointOf(viewer, e) !== undefined)).toBe(true);
  });

  it("shows the background and the references with the Reference switch", async () => {
    const [bg] = sampleKeys("G", 1);
    serve([sceneGroup(A, "05L", 0)], requests, { scene: sceneOf([bg], [10]) });

    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)?.show).toBe(true));
    expect(referenceSource(viewer)!.show).toBe(true);

    appState.trajectoryComparisonKinds = { ...appState.trajectoryComparisonKinds, reference: false };
    rerender();
    await waitFor(() => expect(trafficSource(viewer)!.show).toBe(false));
    expect(referenceSource(viewer)!.show).toBe(false);
  });

  it("draws no background source for a scene without one", async () => {
    serve([sceneGroup(A, "05L", 0)], requests, { scene: sceneOf([], []) });

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    expect(result.current.error).toBeNull();
    expect(trafficSource(viewer)).toBeUndefined();
    expect(requests).toEqual([[A]]);
  });

  it("does not reload when the runway selector or the sample count changes: they change nothing in a scene", async () => {
    const [bg] = sampleKeys("G", 1);
    serve([sceneGroup(A, "05L", 0), sceneGroup(B, "05R", 500)], requests, { scene: sceneOf([bg], [10]), resultClockS: 650 });
    const answer = router.serve;
    let fetches = 0;
    router.serve = (url: string) => { fetches += 1; return answer(url); };

    const { rerender, result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(trafficSource(viewer)).toBeDefined());
    await waitFor(() => expect(viewer.clock.stopTime).toBeDefined());
    const [asked, clockStop, removed] = [fetches, viewer.clock.stopTime, viewer.dataSources.remove.mock.calls.length];

    appState.selectedRunway = "05R";
    rerender();
    appState.trajectorySampleCount = 1;
    rerender();
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 50)); });

    expect(fetches).toBe(asked);                                       // nothing refetched
    expect(viewer.dataSources.remove.mock.calls).toHaveLength(removed);  // nothing torn down
    expect(viewer.clock.stopTime).toBe(clockStop);                     // the clock not reset
    expect(result.current.flightIds.sort()).toEqual([A, B]);           // every group still there
  });

  it("still reloads a scene when its category is left for another", async () => {
    serve([sceneGroup(A, "05L", 0)], requests, { scene: sceneOf([], []) });
    const { rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(referenceSource(viewer)).toBeDefined());
    const first = referenceSource(viewer);

    appState.trajectoryComparisonCategory = "other_category";
    rerender();
    await waitFor(() => expect(viewer.dataSources.remove).toHaveBeenCalledWith(first, true));
    appState.trajectoryComparisonCategory = "traffic_m1_runway";
  });
});

// ── Only Evaluate draws a category ────────────────────────────────────────────

describe("useComparisonTrajectoryLayer outside Evaluate", () => {
  it("does not draw a published category in the Solve task", async () => {
    appState.mode = "optimize";
    appState.trajectoryComparison = true;                  // Evaluate's switch is still on; the task is Solve
    appState.trajectoryComparisonCategory = "traffic_m1_runway";
    serve([group(A, "05L", [], [])], requests);
    renderHook(() => useComparisonTrajectoryLayer());
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 30)); });
    expect(viewer.sources).toHaveLength(0);
  });
});
