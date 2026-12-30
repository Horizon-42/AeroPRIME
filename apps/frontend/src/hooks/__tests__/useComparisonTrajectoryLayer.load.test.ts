import { renderHook, waitFor } from "@testing-library/react";
import * as Cesium from "cesium";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { COMPARISON_INDEX_SCHEMA_VERSION } from "../../data/airportData";
import { forgetComparisonIndexes } from "../../data/comparisonFetch";

/**
 * The comparison layer's loads: the REAL Cesium data sources, a viewer double, and the backend / publication files
 * answered by `router.serve` — which packets it asks for, and what reloads a category.
 */

const { appState, router } = vi.hoisted(() => ({
  appState: {
    viewer: null as unknown,
    layers: { trajectories: true },
    mode: "evaluation",
    trajectoryComparison: true,
    trajectoryComparisonCategory: "prediction_runway" as string | null,
    trajectoryComparisonKinds: {
      reference: true, optimizer: false, simulator: true, predicted: true, lookback: true,
    },
    activeAirportCode: "KRDU",
    selectedRunway: null as string | null,
    trajectorySampleCount: 0,                      // 0: every group of the index is shown
    setSelectedFlightId: () => undefined,
    setTrajectoryDataSource: () => undefined,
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
const A = "AAL100_05L_a00001_20260501T000300Z";
const B = "BAW200_05R_b00002_20260501T020300Z";
const C = "CAL300_05L_c00003_20260501T040300Z";

function group(key: string, runway: string) {
  return {
    group: key, flightId: key.split("_")[0], runway, airport: "KRDU", czml: `comparison_KRDU_${runway}_g.czml`,
    status: "solved", finalTimeS: 300, initialState: null, entities: [`ref-${key}`, `sim-${key}`],
  };
}

function flightPacket(id: string) {
  return {
    id, name: id.split("_")[0],
    position: { epoch: EPOCH, interpolationAlgorithm: "LINEAR", cartographicDegrees: [0, -78.0, 35.0, 1000, 200, -77.0, 35.0, 900] },
    path: { show: true, width: 2, material: { solidColor: { color: { rgba: [235, 235, 235, 200] } } } },
  };
}

/** Answers the index, the comparison CZMLs and the backend's arrival window. */
function serve(groups: ReturnType<typeof group>[]) {
  router.serve = async (url: string) => {
    if (url.endsWith("/comparison_index.json")) {
      return { schemaVersion: COMPARISON_INDEX_SCHEMA_VERSION, generation: "g", epoch: EPOCH, startHidden: true,
               referenceSource: "canonicalObserved", evaluationReport: "r.json", groups };
    }
    if (url.endsWith(".czml")) {
      return [{ id: "document", name: "result", version: "1.0" },
              ...groups.filter((g) => url.endsWith(g.czml)).map((g) => flightPacket(`sim-${g.group}`))];
    }
    const keys = new URL(url, "http://backend").searchParams.getAll("flight_key");
    return { schemaVersion: "observed-trajectories-v2", trackWindow: "arrival", verdicts: null, evaluation: null,
             czml: [{ id: "document", name: "observed", version: "1.0" }, ...keys.map(flightPacket)] };
  };
}

function viewerDouble() {
  const sources: Cesium.DataSource[] = [];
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

let viewer: ReturnType<typeof viewerDouble>;

beforeEach(() => {
  viewer = viewerDouble();
  appState.viewer = viewer;
  appState.selectedRunway = null;
  appState.trajectorySampleCount = 0;
  forgetComparisonIndexes();
  router.packets = [];
});

describe("useComparisonTrajectoryLayer's loads", () => {
  it("asks each file for the packets of the drawn groups only", async () => {
    appState.trajectorySampleCount = 1;
    appState.selectedRunway = "05L";
    serve([group(A, "05L"), group(B, "05R"), group(C, "05L")]);

    const { result } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    // one group of 05L drawn (A or C): its file is asked for that group's entities, the other files not at all
    expect(router.packets).toHaveLength(1);
    const [{ file, ids }] = router.packets;
    expect(file).toBe("comparison_KRDU_05L_g.czml");
    expect([[`ref-${A}`, `sim-${A}`], [`ref-${C}`, `sim-${C}`]]).toContainEqual(ids);
  });

  it.each([
    ["the sample count", () => { appState.trajectorySampleCount = 1; }],
    ["the runway", () => { appState.selectedRunway = "05R"; }],
  ])("reloads the category when %s changes", async (_what, change) => {
    serve([group(A, "05L"), group(B, "05R")]);

    const { result, rerender } = renderHook(() => useComparisonTrajectoryLayer());
    await waitFor(() => expect(result.current.isLoaded).toBe(true));
    const first = [...viewer.sources];
    change();
    rerender();
    await waitFor(() => expect(viewer.dataSources.remove).toHaveBeenCalledWith(first[0], true));
  });
});
