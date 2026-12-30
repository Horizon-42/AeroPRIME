import { describe, expect, it } from "vitest";
import * as Cesium from "cesium";
import { drawTracks, lineParts } from "../drawnTracks";
import type { AircraftTrack } from "../../data/aircraftPose";
import { TRAFFIC_POINT_PX } from "../aircraftPoint";
import { aircraftOrientation } from "../../utils/aircraftOrientation";

const EPOCH = Cesium.JulianDate.fromIso8601("2026-05-08T09:00:00Z");
const at = (s: number) => Cesium.JulianDate.addSeconds(EPOCH, s, new Cesium.JulianDate());

// north along a meridian, 10 s apart, climbing
const track: AircraftTrack = {
  tS: [100, 110, 120], lon: [-78.8, -78.8, -78.8], lat: [35.9, 35.91, 35.92], altitudeHaeM: [900, 1000, 1100],
  attitude: { headingDeg: [0, 0, 0], pathAngleDeg: [5, 5, 5], bankRightDeg: null },
};

function setup(availability?: Cesium.TimeIntervalCollection) {
  const added: unknown[] = [];
  const preUpdate = new Cesium.Event();
  const viewer = {
    scene: { primitives: { add: (p: unknown) => { added.push(p); return p; },
      remove: (p: unknown) => added.splice(added.indexOf(p), 1) }, preUpdate },
    isDestroyed: () => false,
    trackedEntity: undefined as Cesium.Entity | undefined,
  } as unknown as Cesium.Viewer;
  const source = { show: true } as Cesium.DataSource;
  const entity = new Cesium.Entity({ id: "F1", availability });
  const drawing = drawTracks(viewer, source, [{ entity, epoch: EPOCH, track, point: { css: "#ff0000", px: TRAFFIC_POINT_PX },
    line: { css: "#00ff00", widthPx: 2 } }]);
  const [points, lines] = added as [Cesium.PointPrimitiveCollection, Cesium.PolylineCollection];
  const frame = (s: number) => preUpdate.raiseEvent(viewer.scene, at(s));
  return { viewer, source, entity, drawing, points, lines, point: points.get(0), line: lines.get(0), frame, added, preUpdate };
}

const latOf = (p: Cesium.Cartesian3) => Cesium.Math.toDegrees(Cesium.Cartographic.fromCartesian(p).latitude);

describe("tracks drawn through the one pose", () => {

  it("moves each point in one loop a frame: nothing before its first point, linear between, parked at its last", () => {
    const { point, frame } = setup();
    frame(99);
    expect(point.show).toBe(false);
    frame(105);
    expect(point.show).toBe(true);
    expect(latOf(point.position)).toBeCloseTo(35.905, 6);
    frame(500);
    expect(latOf(point.position)).toBeCloseTo(35.92, 9);
    expect([point.pixelSize, point.color.equals(Cesium.Color.RED)]).toEqual([TRAFFIC_POINT_PX, true]);
  });

  it("draws the whole track once as a line, both carrying the entity for a pick", () => {
    const { entity, point, line } = setup();
    expect(line.positions).toHaveLength(3);
    expect(latOf(line.positions[2])).toBeCloseTo(35.92, 9);
    expect([point.id, line.id]).toEqual([entity, entity]);
    expect(entity.path).toBeUndefined();
  });

  it("gives the entity the same position and the pose's orientation, for the camera, a label or a model", () => {
    const { entity, point, frame } = setup();
    frame(115);
    expect(Cesium.Cartesian3.equalsEpsilon(entity.position!.getValue(at(115))!, point.position, 0, 1e-6)).toBe(true);
    expect(entity.position!.getValue(at(99))).toBeUndefined();
    // heading north, the path angle as the pitch, wings level (the track's attitude, `aircraftOrientation`)
    const expected = aircraftOrientation(entity.position!.getValue(at(115))!, 0, 5, 0);
    expect(Cesium.Quaternion.equalsEpsilon(entity.orientation!.getValue(at(115)) as Cesium.Quaternion, expected, 1e-9))
      .toBe(true);
  });

  it("hides the point under a shown model, and the point and line of a hidden entity or source", () => {
    const { entity, source, point, line, points, lines, frame } = setup();
    entity.model = new Cesium.ModelGraphics({ uri: "/models/aircraft.glb" });
    frame(105);
    expect(point.show).toBe(false);
    entity.model = undefined;
    entity.show = false;
    frame(105);
    expect([point.show, line.show]).toEqual([false, false]);
    entity.show = true;
    source.show = false;
    frame(105);
    expect([points.show, lines.show]).toEqual([false, false]);
  });

  it("cuts the line to the entity's availability, and draws it only while the entity is available", () => {
    const span = new Cesium.TimeIntervalCollection([new Cesium.TimeInterval({ start: at(105), stop: at(115) })]);
    const { line, frame } = setup(span);
    expect(line.positions.map(latOf).map((lat) => lat.toFixed(4))).toEqual(["35.9050", "35.9100", "35.9150"]);
    frame(110);
    expect(line.show).toBe(true);
    frame(116);
    expect(line.show).toBe(false);
  });

  it("gives the entity the camera follows an invisible point of its own, for Cesium's bounding sphere, and only it", () => {
    const { viewer, entity, frame, drawing } = setup();
    frame(105);
    expect(entity.point).toBeUndefined();
    viewer.trackedEntity = entity;
    frame(106);
    expect((entity.point!.color!.getValue(at(106)) as Cesium.Color).alpha).toBe(0);
    viewer.trackedEntity = new Cesium.Entity({ id: "another layer's" });
    frame(107);
    expect(entity.point).toBeUndefined();
    viewer.trackedEntity = entity;
    frame(108);
    drawing.destroy();
    expect(entity.point).toBeUndefined();
  });

  it("draws a 1 px line as a GL line, all of a layer's in one primitive, in the line's colour, carrying the entity", () => {
    const added: unknown[] = [];
    const viewer = { scene: { primitives: { add: (p: unknown) => { added.push(p); return p; } },
      preUpdate: new Cesium.Event() } } as unknown as Cesium.Viewer;
    const entities = [new Cesium.Entity({ id: "F1" }), new Cesium.Entity({ id: "F2" })];
    drawTracks(viewer, { show: true } as Cesium.DataSource, entities.map((entity) => ({
      entity, epoch: EPOCH, track, point: null, line: { css: "#00ff00", widthPx: 1 } })));
    expect(added).toHaveLength(2);                              // the points and ONE primitive: no polyline collection
    const lines = added[1] as Cesium.Primitive;
    const instances = lines.geometryInstances as Cesium.GeometryInstance[];
    expect(instances.map((instance) => instance.id)).toEqual(entities);
    expect(instances[0].geometry).toBeInstanceOf(Cesium.SimplePolylineGeometry);
    expect(Array.from((instances[0].attributes as { color: { value: Uint8Array } }).color.value)).toEqual([0, 255, 0, 255]);
  });

  it("shows a 1 px line by its entity's showing and availability once its primitive is built, by the source, and removes it", () => {
    const added: unknown[] = [];
    const preUpdate = new Cesium.Event();
    const viewer = { scene: { primitives: { add: (p: unknown) => { added.push(p); return p; },
      remove: (p: unknown) => added.splice(added.indexOf(p), 1).length > 0 }, preUpdate },
      isDestroyed: () => false } as unknown as Cesium.Viewer;
    const source = { show: true } as Cesium.DataSource;
    const span = new Cesium.TimeIntervalCollection([new Cesium.TimeInterval({ start: at(100), stop: at(115) })]);
    const entity = new Cesium.Entity({ id: "F1", availability: span });
    const drawing = drawTracks(viewer, source, [{ entity, epoch: EPOCH, track, point: null,
      line: { css: "rgba(0, 255, 0, 0.33)", widthPx: 1 } }]);
    const lines = added[1] as Cesium.Primitive;
    expect((lines.appearance as Cesium.PerInstanceColorAppearance).translucent).toBe(true);   // an input window's alpha
    const attributes = { show: Uint8Array.of(1) };
    lines.getGeometryInstanceAttributes = (id: unknown) => { expect(id).toBe(entity); return attributes; };
    const frame = (s: number) => preUpdate.raiseEvent(viewer.scene, at(s));

    entity.show = false;
    frame(105);
    expect(attributes.show[0]).toBe(1);                          // not built yet: its attributes cannot be read
    Object.defineProperty(lines, "ready", { value: true });
    frame(105);
    expect(attributes.show[0]).toBe(0);                          // built: hidden with its entity
    entity.show = true;
    frame(105);
    expect(attributes.show[0]).toBe(1);
    frame(500);
    expect(attributes.show[0]).toBe(0);                          // past its availability
    source.show = false;
    frame(105);
    expect(lines.show).toBe(false);
    drawing.destroy();
    expect([added.length, preUpdate.numberOfListeners]).toEqual([0, 0]);
  });

  it("removes its primitives and its loop", () => {
    const { drawing, added, preUpdate } = setup();
    drawing.destroy();
    expect([added.length, preUpdate.numberOfListeners]).toEqual([0, 0]);
  });

  it("draws every line again at one width, or each at its own, keeping its points; a removed layer stays removed", () => {
    // "Thick tracks" (the user, 2026-11-16): a wider line is a collection's polyline, 1 px the GL line primitive
    const { drawing, added, points, entity, frame, preUpdate } = setup();      // its own width: 2 px
    drawing.setLineWidth(1);
    expect(added).toHaveLength(2);
    expect(added[0]).toBe(points);
    expect(added[1]).toBeInstanceOf(Cesium.Primitive);
    drawing.setLineWidth(3);
    const wide = added[1] as Cesium.PolylineCollection;
    expect([added.length, wide.length, wide.get(0).width, wide.get(0).id]).toEqual([2, 1, 3, entity]);
    frame(105);                                                                  // the new line follows its entity
    entity.show = false;
    frame(105);
    expect(wide.get(0).show).toBe(false);
    drawing.setLineWidth(null);
    expect((added[1] as Cesium.PolylineCollection).get(0).width).toBe(2);
    drawing.destroy();
    drawing.setLineWidth(3);
    expect([added.length, preUpdate.numberOfListeners]).toEqual([0, 0]);
  });

  it("draws its lines at the width it is given when made", () => {
    const added: unknown[] = [];
    const viewer = { scene: { primitives: { add: (p: unknown) => { added.push(p); return p; } },
      preUpdate: new Cesium.Event() } } as unknown as Cesium.Viewer;
    drawTracks(viewer, { show: true } as Cesium.DataSource, [{ entity: new Cesium.Entity({ id: "F1" }), epoch: EPOCH,
      track, point: null, line: { css: "#00ff00", widthPx: 1 } }], 3);
    expect((added[1] as Cesium.PolylineCollection).get(0).width).toBe(3);
  });
});

describe("a line that changes its colour once (a loss of separation, the user 2026-11-15)", () => {
  it("draws two lines meeting at the time of the change, the second picked as the entity's part, shown together", () => {
    const added: unknown[] = [];
    const preUpdate = new Cesium.Event();
    const viewer = {
      scene: { primitives: { add: (p: unknown) => { added.push(p); return p; }, remove: () => undefined }, preUpdate },
      isDestroyed: () => false, trackedEntity: undefined,
    } as unknown as Cesium.Viewer;
    const source = { show: true } as Cesium.DataSource;
    const entity = new Cesium.Entity({ id: "F1" });
    drawTracks(viewer, source, [{ entity, epoch: EPOCH, track, point: null,
      line: { css: "#00ff00", widthPx: 2, after: { fromS: 115, css: "#ff0000" } } }]);
    const lines = added.find((p) => p instanceof Cesium.PolylineCollection) as Cesium.PolylineCollection;
    expect(lines.length).toBe(2);
    const [before, after] = [lines.get(0), lines.get(1)];
    expect(before.positions.map(latOf).map((v) => +v.toFixed(6))).toEqual([35.9, 35.91, 35.915]);
    expect(after.positions.map(latOf).map((v) => +v.toFixed(6))).toEqual([35.915, 35.92]);
    expect([before.id, after.id]).toEqual([entity, { entity, part: "after" }]);
    expect((after.material.uniforms.color as Cesium.Color).equals(Cesium.Color.RED)).toBe(true);
    entity.show = false;
    preUpdate.raiseEvent(viewer.scene, at(110));
    expect([before.show, after.show]).toEqual([false, false]);
  });

  it("is one line in the second colour when the change is at or before its start, one in the first after its end", () => {
    const parts = (fromS: number) => lineParts(new Cesium.Entity({ id: "F1" }), EPOCH, track.tS,
      { x: Float64Array.from([0, 1, 2]), y: Float64Array.from([0, 0, 0]), z: Float64Array.from([0, 0, 0]) },
      { css: "green", widthPx: 1, after: { fromS, css: "red" } }).map((part) => part.css);
    expect([parts(90), parts(100), parts(120), parts(130), parts(110)]).toEqual(
      [["red"], ["red"], ["green"], ["green"], ["green", "red"]]);
  });
});
