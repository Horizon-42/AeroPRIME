import { act, renderHook } from "@testing-library/react";
import * as Cesium from "cesium";
import { describe, expect, it, vi } from "vitest";

/**
 * The Solve editing layer on the globe: a drag is a quick run of edits, each a redraw. The layer keeps ONE data source
 * and moves each aircraft's entity in place, so a drag never leaves a second aircraft model behind. The viewer's data
 * source collection is Cesium's own (its `add` puts a source in only on a later microtask).
 */

const { app } = vi.hoisted(() => ({ app: { viewer: null as unknown, autoReplay: true } }));
vi.mock("../../context/AppContext", () => ({ useApp: () => app }));
vi.mock("../../utils/frameTrajectoryCamera", () => ({ frameTrajectoryCamera: vi.fn() }));

import type { SolveAnswer, SolveEdit, SolveFlown, SolveScene, SolveTrack } from "../../data/solve";
import { useSolveSceneLayer, type SolveSceneLayerParams } from "../useSolveSceneLayer";
import { frameTrajectoryCamera } from "../../utils/frameTrajectoryCamera";
import { poseOrientation } from "../../utils/aircraftOrientation";
import { TRAFFIC_POINT_PX } from "../../scene/aircraftPoint";

const start = { latDeg: 36.03, lonDeg: -78.61, heightMslM: 1220, headingDeg: 197, speedMps: 107, pathAngleDeg: 0 };
const scene = {
  airport: "KRDU", anchor: "A", spanS: 600, intervalS: 4, row0Utc: 0, t0Utc: 16, step0Utc: 0, observationS: 16,
  candidates: [{ ident: "23R", haeMinusMslM: -33 }], recorded: [],
  trainedRange: { turnDeg: 15, heightM: 300, speedScale: 0.1, entryShiftS: 120 },
  reference: { latDeg: 35.88, lonDeg: -78.79, metresPerDegLat: 111_319.49, metresPerDegLon: 90_197.73 },
  aircraft: [{ key: "A", callsign: "A", type: "A320", category: null, runway: "23R", role: "anchor", entryOffsetS: 0,
    start, observed: { latDeg: [], lonDeg: [], heightMslM: [] }, editable: true }],
} as unknown as SolveScene;

function viewerDouble() {
  return {
    dataSources: new Cesium.DataSourceCollection(),
    isDestroyed: () => false,
    scene: { canvas: document.createElement("canvas"), screenSpaceCameraController: { enableInputs: true }, pick: vi.fn() },
    clock: new Cesium.Clock(),
  };
}

const turned = (turnDeg: number): Record<string, SolveEdit> =>
  ({ A: { kind: "trained", turnDeg, heightM: 0, speedScale: 1, entryShiftS: 0, runway: null } });

function params(edits: Record<string, SolveEdit>): SolveSceneLayerParams {
  return { enabled: true, scene, shown: scene.aircraft, showTraffic: false, mode: "single", controlled: "A", edits,
    free: false, selected: "A", editing: true, showLabels: true, answer: null, onSelect: vi.fn(), onEdit: vi.fn() };
}

const modelEntities = (viewer: ReturnType<typeof viewerDouble>) => {
  const found: Cesium.Entity[] = [];
  for (let i = 0; i < viewer.dataSources.length; i += 1) {
    for (const entity of viewer.dataSources.get(i).entities.values) if (entity.model !== undefined) found.push(entity);
  }
  return found;
};

describe("useSolveSceneLayer while a start is dragged", () => {
  it("keeps one data source and one aircraft model through edits faster than Cesium adds a source", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p), { initialProps: params(turned(0)) });
    // a drag: three redraws in one task, before the collection's add has run
    rerender(params(turned(4)));
    rerender(params(turned(8)));
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(viewer.dataSources.length).toBe(1);
    expect(modelEntities(viewer)).toHaveLength(1);
  });

  it("draws an aircraft the mode does not command as a point, the same entity a model again when the mode commands it", async () => {
    const two = { ...scene, aircraft: [scene.aircraft[0], { ...scene.aircraft[0], key: "B", callsign: "B", role: "joins" }] } as SolveScene;
    const viewer = viewerDouble();
    app.viewer = viewer;
    const at = (mode: SolveSceneLayerParams["mode"]) =>
      ({ ...params(turned(0)), scene: two, shown: two.aircraft, mode } as SolveSceneLayerParams);
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p), { initialProps: at("multiOne") });
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    const entity = (key: string) => viewer.dataSources.get(0).entities.getById(`solve-aircraft:${key}`)!;
    const b = entity("B");
    expect([b.model, b.point?.pixelSize?.getValue(Cesium.JulianDate.now())]).toEqual([undefined, TRAFFIC_POINT_PX]);
    expect(entity("A").model).toBeDefined();
    rerender(at("multiAll"));
    expect(entity("B")).toBe(b);
    expect([b.model !== undefined, b.point]).toEqual([true, undefined]);
  });

  it("moves the aircraft's own entity: the same entity, at the new start", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p), { initialProps: params(turned(0)) });
    await act(async () => { await Promise.resolve(); });
    const [before] = modelEntities(viewer);
    const handle = () => viewer.dataSources.get(0).entities.getById("solve-handle:A")!;
    const handleBefore = handle();
    const at = (entity: Cesium.Entity) => entity.position!.getValue(Cesium.JulianDate.now())!;
    const first = Cesium.Cartesian3.clone(at(before));
    const handleFirst = Cesium.Cartesian3.clone(at(handleBefore));
    rerender(params(turned(10)));
    await act(async () => { await Promise.resolve(); });
    const [after] = modelEntities(viewer);
    expect(after).toBe(before);
    expect(Cesium.Cartesian3.distance(first, at(after))).toBeGreaterThan(1000);
    // the drag handle under it too: the same entity, moved (a handle removed and added again in one batch is never
    // reported to Cesium's visualisers, which would keep drawing the old one)
    expect(handle()).toBe(handleBefore);
    expect(Cesium.Cartesian3.distance(handleFirst, at(handle()))).toBeGreaterThan(1000);
  });

  it("removes what is no longer drawn: the handle when the aircraft is no longer selected", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p), { initialProps: params(turned(0)) });
    await act(async () => { await Promise.resolve(); });
    const entities = () => viewer.dataSources.get(0).entities;
    expect(entities().getById("solve-handle:A")).toBeDefined();
    const drawn = entities().values.length;
    rerender({ ...params(turned(0)), selected: null });
    expect(entities().getById("solve-handle:A")).toBeUndefined();
    expect(entities().values.length).toBeLessThan(drawn);
    expect(modelEntities(viewer)).toHaveLength(1);
  });

  it("draws the editing labels only while the labels switch is on", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    // the same edits object: only the switch changes
    const same = params(turned(0));
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p), { initialProps: same });
    await act(async () => { await Promise.resolve(); });
    const label = () => viewer.dataSources.get(0).entities.getById("solve-aircraft:A")!.label!;
    expect(label().show!.getValue(Cesium.JulianDate.now())).toBe(true);
    rerender({ ...same, showLabels: false });
    expect(label().show!.getValue(Cesium.JulianDate.now())).toBe(false);
  });

  it("draws no drag handle while the editor is closed, and the handle again when it opens", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p),
      { initialProps: { ...params(turned(0)), editing: false } });
    await act(async () => { await Promise.resolve(); });
    const entities = () => viewer.dataSources.get(0).entities;
    expect(entities().getById("solve-handle:A")).toBeUndefined();
    expect(modelEntities(viewer)).toHaveLength(1);
    rerender(params(turned(0)));
    expect(entities().getById("solve-handle:A")).toBeDefined();
  });

  it("frames a scene once, again when the editor opens, never during a drag or when it closes", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    const frame = vi.mocked(frameTrajectoryCamera);
    frame.mockClear();
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p),
      { initialProps: { ...params(turned(0)), editing: false } });
    await act(async () => { await Promise.resolve(); });
    expect(frame).toHaveBeenCalledTimes(1);
    rerender(params(turned(0)));
    expect(frame).toHaveBeenCalledTimes(2);
    rerender(params(turned(4)));
    rerender(params(turned(8)));
    rerender({ ...params(turned(8)), editing: false });
    expect(frame).toHaveBeenCalledTimes(2);
    rerender(params(turned(8)));
    expect(frame).toHaveBeenCalledTimes(3);
    expect(frame.mock.calls[2][2]).toHaveProperty("insets");
  });

  it("frames the scene when an edit drops an answer under an editor opened over it", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    const frame = vi.mocked(frameTrajectoryCamera);
    const answer = { aircraft: [{ key: "A", callsign: "A", outcome: "lost", landing: null, loss: null, startUtc: 1000,
      times: [1000, 1010], latDeg: [36, 35.9], lonDeg: [-78.7, -78.8], heightMslM: [900, 500],
      attitude: { headingDeg: [215, 215], pathAngleDeg: [-3, -3], bankRightDeg: null, attackDeg: null } }],
      recorded: [] } as unknown as SolveAnswer;
    // edited with the editor open; Solve collapses it and the answer comes
    const { rerender } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p), { initialProps: params(turned(0)) });
    await act(async () => { await Promise.resolve(); });
    rerender({ ...params(turned(0)), editing: false, answer });
    frame.mockClear();
    rerender({ ...params(turned(0)), answer });             // the editor expanded over the answer
    expect(frame).not.toHaveBeenCalled();
    rerender(params(turned(4)));                            // an edit: the answer dropped
    expect(frame).toHaveBeenCalledTimes(1);
    rerender(params(turned(8)));                            // a later edit frames nothing
    expect(frame).toHaveBeenCalledTimes(1);
  });

  it("removes its source when the layer goes, even before Cesium has added it", async () => {
    const viewer = viewerDouble();
    app.viewer = viewer;
    const { unmount } = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p), { initialProps: params(turned(0)) });
    unmount();
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(viewer.dataSources.length).toBe(0);
  });
});

describe("useSolveSceneLayer with an answer on the clock", () => {
  const flown = (key: string, landing: SolveFlown["landing"]): SolveFlown => ({
    key, callsign: key, outcome: landing ? "landed" : "lost", goArounds: 0, givenRows: 0, startUtc: 1000, saidRunway: null,
    landing, loss: null, trained: true, free: false, times: [1000, 1010, 1020],
    latDeg: [36.0, 35.95, 35.9], lonDeg: [-78.7, -78.75, -78.79], heightMslM: [900, 500, 120],
    attitude: { headingDeg: [215, 225, 230], pathAngleDeg: [-3, -3, -2.5], bankRightDeg: [0, 20, 10], attackDeg: [5, 6, 5] },
  });
  const answer = (aircraft: SolveFlown[], recorded: SolveTrack[] = []) => ({
    solver: "twoTier", model: "multiControl", line: "l", seed: 0, airport: "KRDU", mode: "multiAll", anchor: "A",
    spanS: 600, t0Utc: 1000, step0Utc: 1000, computeS: 1, aircraft, recorded,
  }) as unknown as SolveAnswer;
  const at = (utc: number) => Cesium.JulianDate.fromDate(new Date(utc * 1000));
  const resultEntities = (viewer: ReturnType<typeof viewerDouble>) => {
    for (let i = 0; i < viewer.dataSources.length; i += 1) {
      const source = viewer.dataSources.get(i);
      if (source.name !== "solve-edit") return source.entities;
    }
    throw new Error("no result source");
  };

  async function draw(aircraft: SolveFlown[], autoReplay = true, recorded: SolveTrack[] = []) {
    const viewer = viewerDouble();
    app.viewer = viewer;
    app.autoReplay = autoReplay;
    const shown = answer(aircraft, recorded);
    const hook = renderHook((p: SolveSceneLayerParams) => useSolveSceneLayer(p),
      { initialProps: { ...params(turned(0)), answer: shown } as SolveSceneLayerParams });
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    const setLabels = (showLabels: boolean) => hook.rerender({ ...params(turned(0)), answer: shown, showLabels });
    return Object.assign(viewer, { setLabels });
  }

  it("hides every label text by the switch and shows it again, on the same entities and clock", async () => {
    const lost = { ...flown("B", null), loss: { utc: 1010, other: "A" } };
    const viewer = await draw([flown("A", { runway: "23R", utc: 1015 }), lost]);
    const entities = [...resultEntities(viewer).values];
    const labelled = () => entities.filter((e) => e.label !== undefined);
    const shownAt = (utc: number) => labelled().map((e) => e.label!.show!.getValue(at(utc)));
    expect(labelled()).toHaveLength(4);                     // two aircraft, the landing, the loss
    expect(shownAt(1018)).toEqual([false, true, true, true]);
    viewer.clock.currentTime = at(1012);
    viewer.setLabels(false);
    expect(shownAt(1018)).toEqual([false, false, false, false]);
    viewer.setLabels(true);
    [...resultEntities(viewer).values].forEach((entity, i) => expect(entity).toBe(entities[i]));
    expect(Cesium.JulianDate.equals(viewer.clock.currentTime, at(1012))).toBe(true);
    expect(shownAt(1018)).toEqual([false, true, true, true]);
  });

  it("stacks the labels of near landings one under the other, in the order they landed; a far one stands alone", async () => {
    // B lands first; C on a threshold 2 km off (a parallel runway); D 20 km away
    const away = (key: string, dLat: number, landing: SolveFlown["landing"]) => {
      const f = flown(key, landing);
      return { ...f, latDeg: f.latDeg.map((v) => v + dLat) };
    };
    const early = { ...flown("B", { runway: "23R", utc: 1010 }), times: [990, 1000, 1010] };
    const viewer = await draw([flown("A", { runway: "23R", utc: 1020 }), early,
      away("C", 0.018, { runway: "23L", utc: 1020 }), away("D", 0.18, { runway: "5L", utc: 1020 })]);
    const offsets = resultEntities(viewer).values
      .filter((e) => e.point !== undefined && e.label !== undefined)
      .map((e) => [String(e.label!.text!.getValue(at(1000))), e.label!.pixelOffset!.getValue(at(1000)).y]);
    expect(offsets).toEqual([["A · 23R", 34], ["B · 23R", 18], ["C · 23L", 50], ["D · 5L", 18]]);
  });

  it("hands a landed aircraft's name to its landing label at the landing, even at the clock's end", async () => {
    // A lands at 1015 and is parked there to its last row (1020, the clock's end); B does not land
    const viewer = await draw([flown("A", { runway: "23R", utc: 1015 }), flown("B", null)]);
    const label = (key: string) => resultEntities(viewer).getById(`solve-aircraft:${key}`)!.label!;
    const landingLabel = resultEntities(viewer).values.find((e) => e.point !== undefined && e.label !== undefined)!.label!;
    expect([label("A").show!.getValue(at(1014)), landingLabel.show!.getValue(at(1014))]).toEqual([true, false]);
    expect([label("A").show!.getValue(at(1015)), landingLabel.show!.getValue(at(1015))]).toEqual([false, true]);
    expect(label("A").show!.getValue(at(1020))).toBe(false);
    expect(label("B").show!.getValue(at(1020))).toBe(true);
  });

  it("flies each aircraft in the answer's attitude, its bank too, between two points as between their values", async () => {
    const viewer = await draw([flown("A", { runway: "23R", utc: 1015 })]);
    const entity = resultEntities(viewer).getById("solve-aircraft:A")!;
    const orientation = (utc: number) => entity.orientation!.getValue(at(utc)) as Cesium.Quaternion;
    const expected = (utc: number, headingDeg: number, pathAngleDeg: number, bankRightDeg: number) =>
      poseOrientation(entity.position!.getValue(at(utc))!, { headingDeg, pathAngleDeg, bankRightDeg });
    expect(Cesium.Quaternion.equalsEpsilon(orientation(1010), expected(1010, 225, -3, 20), 1e-9)).toBe(true);
    expect(Cesium.Quaternion.equalsEpsilon(orientation(1015), expected(1015, 227.5, -2.75, 15), 1e-9)).toBe(true);
  });

  it("moves a recorded aircraft as a point, never a model, on the straight line between its rows", async () => {
    const recorded = { key: "R", callsign: "R", category: null, runway: "23R", times: [995, 1005, 1015],
      latDeg: [36.1, 36.0, 35.9], lonDeg: [-78.6, -78.7, -78.8], heightMslM: [1000, 800, 600] };
    const viewer = await draw([flown("A", null)], true, [recorded]);
    const entity = resultEntities(viewer).getById("solve-traffic:R")!;
    expect(entity.model).toBeUndefined();
    expect(entity.point!.pixelSize!.getValue(at(1000))).toBe(TRAFFIC_POINT_PX);
    const halfway = Cesium.Cartographic.fromCartesian(entity.position!.getValue(at(1000))!);
    expect(Cesium.Math.toDegrees(halfway.latitude)).toBeCloseTo(36.05, 6);
    expect(halfway.height).toBeCloseTo(900 - 33, 3);                 // MSL + the scene's HAE − MSL
    expect(entity.position!.getValue(at(994))).toBeUndefined();       // nothing before its first row
    const parked = Cesium.Cartographic.fromCartesian(entity.position!.getValue(at(1020))!);
    expect(Cesium.Math.toDegrees(parked.latitude)).toBeCloseTo(35.9, 6);  // parked at its last
    expect([entity.label!.show!.getValue(at(1014)), entity.label!.show!.getValue(at(1015))]).toEqual([true, false]);
  });

  it("refuses an answer whose attitude has another count of values than its points", async () => {
    const short = flown("A", null);
    short.attitude = { ...short.attitude, bankRightDeg: [0, 20] };
    await expect(draw([short])).rejects.toThrow("A: 2 bankRightDeg values for 3 points");
  });

  it("loops the playback when the bar's auto-replay is on, and stops at the end when it is off", async () => {
    expect((await draw([flown("A", null)], true)).clock.clockRange).toBe(Cesium.ClockRange.LOOP_STOP);
    expect((await draw([flown("A", null)], false)).clock.clockRange).toBe(Cesium.ClockRange.CLAMPED);
  });
});
