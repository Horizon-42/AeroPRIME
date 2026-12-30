import { describe, expect, it } from "vitest";
import * as Cesium from "cesium";
import {
  FOLLOW_PITCH_MAX_DEG,
  FOLLOW_PITCH_MIN_DEG,
  FOLLOW_RANGE_M,
  FOLLOW_TIME_CONSTANT_S,
  followEntity,
  followOffsetEnu,
  gapDecay,
} from "../smoothFollow";

type Listener = (scene: unknown, time: Cesium.JulianDate) => void;
interface Anchor {
  id: string;
  position: Cesium.PositionProperty;
  viewFrom: Cesium.Property;
}

/** A viewer stub with Cesium's rules that matter here: the collection removes by id, and removing the tracked entity
 *  clears the tracking. Each start of tracking records the anchor's position and offset at that moment. */
function stubViewer(camera: { heightM: number; headingDeg: number; pitchDeg: number }) {
  const listeners = new Set<Listener>();
  const anchors: Anchor[] = [];
  const starts: { position: Cesium.Cartesian3 | undefined; offset: Cesium.Cartesian3 | undefined }[] = [];
  const clock = { currentTime: Cesium.JulianDate.fromIso8601("2026-07-06T11:00:00Z") };
  let tracked: unknown;
  const viewer = {
    get trackedEntity() { return tracked; },
    set trackedEntity(value: unknown) {
      tracked = value;
      if (value === undefined) return;
      const anchor = value as Anchor;
      starts.push({
        position: anchor.position.getValue(clock.currentTime),
        offset: anchor.viewFrom.getValue(clock.currentTime, new Cesium.Cartesian3()),
      });
    },
    clock,
    entities: {
      add: (options: Anchor) => { const entity = { ...options }; anchors.push(entity); return entity; },
      contains: (entity: unknown) => anchors.includes(entity as Anchor),
      remove: (entity: Anchor) => {
        const at = anchors.findIndex((each) => each.id === entity.id);
        if (at < 0) return false;
        if (tracked === anchors[at]) tracked = undefined;
        anchors.splice(at, 1);
        return true;
      },
    },
    scene: { preUpdate: {
      addEventListener: (listener: Listener) => listeners.add(listener),
      removeEventListener: (listener: Listener) => listeners.delete(listener),
    } },
    camera: {
      heading: Cesium.Math.toRadians(camera.headingDeg),
      pitch: Cesium.Math.toRadians(camera.pitchDeg),
      positionWC: Cesium.Cartesian3.fromDegrees(-78.8, 35.8, camera.heightM),
    },
    isDestroyed: () => false,
  };
  const frame = () => { for (const listener of [...listeners]) listener(viewer.scene, clock.currentTime); };
  return { viewer: viewer as unknown as Cesium.Viewer, anchors, listeners, starts, frame };
}

/** A flight entity whose position is ``at()`` (undefined: not in the air). */
function flight(at: () => Cesium.Cartesian3 | undefined): Cesium.Entity {
  return { position: { getValue: () => at() } } as unknown as Cesium.Entity;
}

const AT_A = Cesium.Cartesian3.fromDegrees(-78.7, 35.9, 1000);
const AT_B = Cesium.Cartesian3.fromDegrees(-78.9, 35.7, 1500);

describe("the follow's start", () => {
  it("never starts tracking while the flight has no position; starts on it once it has one", () => {
    let position: Cesium.Cartesian3 | undefined;
    const { viewer, starts, frame } = stubViewer({ heightM: 30_000, headingDeg: 0, pitchDeg: -42 });
    followEntity(viewer, flight(() => position));
    frame();
    frame();
    expect(viewer.trackedEntity).toBeUndefined();
    position = AT_A;
    frame();
    expect(viewer.trackedEntity).toBeDefined();
    expect(starts).toHaveLength(1);
    expect(starts[0].position).toEqual(AT_A);
  });

  it("starts at once on a flight in the air, the camera the comfortable range away, from near or from space", () => {
    for (const heightM of [2_000, 30_000, 20_000_000]) {
      const { viewer, starts } = stubViewer({ heightM, headingDeg: 120, pitchDeg: -90 });
      followEntity(viewer, flight(() => AT_A));
      expect(starts).toHaveLength(1);
      expect(starts[0].position).toEqual(AT_A);
      const offset = starts[0].offset as Cesium.Cartesian3;
      expect(Cesium.Cartesian3.magnitude(offset)).toBeCloseTo(FOLLOW_RANGE_M, 6);
      expect(offset.z).toBeGreaterThan(0);                  // above the aircraft, looking down
    }
  });
});

describe("followOffsetEnu", () => {
  it("puts the camera behind its heading and holds the pitch to the follow's span", () => {
    const north = followOffsetEnu(0, Cesium.Math.toRadians(-30));
    expect(north.x).toBeCloseTo(0, 6);
    expect(north.y).toBeLessThan(0);                        // looking north: the camera is south of the aircraft
    expect(north.z).toBeCloseTo(FOLLOW_RANGE_M * Math.sin(Cesium.Math.toRadians(30)), 6);
    const straightDown = followOffsetEnu(0, Cesium.Math.toRadians(-90));
    expect(Math.asin(straightDown.z / FOLLOW_RANGE_M)).toBeCloseTo(Cesium.Math.toRadians(-FOLLOW_PITCH_MIN_DEG), 6);
    const level = followOffsetEnu(Math.PI / 2, 0);
    expect(level.x).toBeLessThan(0);                        // looking east: the camera is west of the aircraft
    expect(Math.asin(level.z / FOLLOW_RANGE_M)).toBeCloseTo(Cesium.Math.toRadians(-FOLLOW_PITCH_MAX_DEG), 6);
  });
});

describe("gapDecay", () => {
  it("shrinks a gap by e each time constant, and never grows it", () => {
    expect(gapDecay(0)).toBe(1);
    expect(gapDecay(FOLLOW_TIME_CONSTANT_S)).toBeCloseTo(Math.exp(-1));
    expect(gapDecay(-1)).toBe(1);
  });
});

describe("a follow's lifecycle", () => {
  it("a second follow after the first is stopped follows the second flight: one anchor, one listener", () => {
    const { viewer, anchors, listeners, starts, frame } = stubViewer({ heightM: 30_000, headingDeg: 0, pitchDeg: -42 });
    const stop = followEntity(viewer, flight(() => AT_A));
    frame();
    stop();
    expect(viewer.trackedEntity).toBeUndefined();
    followEntity(viewer, flight(() => AT_B));
    frame();
    frame();
    expect(anchors).toHaveLength(1);
    expect(listeners.size).toBe(1);
    expect(viewer.trackedEntity).toBe(anchors[0]);
    expect(starts.map((start) => start.position)).toEqual([AT_A, AT_B]);
  });

  it("stopped before the flight is in the air, never takes the camera", () => {
    let position: Cesium.Cartesian3 | undefined;
    const { viewer, anchors, listeners, starts, frame } = stubViewer({ heightM: 30_000, headingDeg: 0, pitchDeg: -42 });
    const stop = followEntity(viewer, flight(() => position));
    frame();
    stop();
    position = AT_A;
    frame();
    expect(starts).toEqual([]);
    expect(anchors).toHaveLength(0);
    expect(listeners.size).toBe(0);
  });

  it("ends, anchor and listener, when anything else is tracked", () => {
    const { viewer, anchors, listeners, frame } = stubViewer({ heightM: 30_000, headingDeg: 0, pitchDeg: -42 });
    followEntity(viewer, flight(() => AT_A));
    frame();
    viewer.trackedEntity = undefined;
    frame();
    expect(anchors).toHaveLength(0);
    expect(listeners.size).toBe(0);
  });
});
