/**
 * The free area of the globe: the panels' covered edges (`globeCover`) and a framing that fits and centres what it
 * frames in the area they leave (`frameTrajectoryCamera` ``insets``).
 */
import * as Cesium from "cesium";
import { describe, expect, it, vi } from "vitest";
import { frameTrajectoryCamera } from "../frameTrajectoryCamera";
import { coveredInsets } from "../globeCover";

const rect = (left: number, top: number, width: number, height: number) =>
  ({ left, top, width, height, right: left + width, bottom: top + height, x: left, y: top, toJSON: () => ({}) }) as DOMRect;

function panel(edge: string, at: DOMRect): HTMLElement {
  const element = document.createElement("div");
  element.setAttribute("data-covers-globe", edge);
  element.getBoundingClientRect = () => at;
  return element;
}

describe("coveredInsets", () => {
  it("takes, for each edge, the deepest panel marked for it; a panel with no size covers nothing", () => {
    const root = document.createElement("div");
    const canvas = document.createElement("canvas");
    canvas.getBoundingClientRect = () => rect(0, 0, 1600, 900);
    root.append(
      panel("top", rect(0, 0, 1600, 40)),
      panel("left", rect(16, 48, 260, 800)),
      panel("right", rect(1400, 48, 184, 300)),
      panel("bottom", rect(500, 820, 600, 40)),
      panel("bottom", rect(400, 500, 780, 300)),
      panel("right", rect(0, 0, 0, 0)),
    );
    expect(coveredInsets(canvas, root)).toEqual({ left: 276, right: 200, top: 40, bottom: 400 });
  });

  it("refuses an edge it does not know", () => {
    const root = document.createElement("div");
    root.append(panel("middle", rect(0, 0, 10, 10)));
    expect(() => coveredInsets(document.createElement("canvas"), root)).toThrow("not middle");
  });
});

describe("frameTrajectoryCamera into the free area", () => {
  const width = 1600;
  const height = 900;
  const fovy = Cesium.Math.toRadians(50);

  function framed(insets: { left: number; right: number; top: number; bottom: number }) {
    const flyToBoundingSphere = vi.fn();
    const viewer = {
      camera: {
        heading: Cesium.Math.toRadians(30), flyToBoundingSphere,
        // Cesium's fov is the wider angle: here the horizontal one
        frustum: new Cesium.PerspectiveFrustum({ fov: 2 * Math.atan(Math.tan(fovy / 2) * width / height), aspectRatio: width / height }),
      },
      scene: { canvas: { clientWidth: width, clientHeight: height } },
    } as unknown as Cesium.Viewer;
    const samples = [{ lon: -78.8, lat: 35.85, altM: 100 }, { lon: -78.6, lat: 36.0, altM: 1500 }];
    frameTrajectoryCamera(viewer, samples, { insets });
    const [sphere, options] = flyToBoundingSphere.mock.calls[0] as [Cesium.BoundingSphere, { offset: Cesium.HeadingPitchRange }];
    const target = Cesium.BoundingSphere.fromPoints(samples.map((s) => Cesium.Cartesian3.fromDegrees(s.lon, s.lat, s.altM)));
    // where the camera flown to sees the target's centre, in units of the half-width and half-height
    const { heading, pitch, range } = options.offset;
    const enu = Cesium.Transforms.eastNorthUpToFixedFrame(sphere.center);
    const vector = (e: number, n: number, u: number) => Cesium.Matrix4.multiplyByPointAsVector(enu, new Cesium.Cartesian3(e, n, u), new Cesium.Cartesian3());
    const direction = vector(Math.sin(heading) * Math.cos(pitch), Math.cos(heading) * Math.cos(pitch), Math.sin(pitch));
    // Cesium's camera: right = direction × the local up
    const right = Cesium.Cartesian3.normalize(Cesium.Cartesian3.cross(direction, vector(0, 0, 1), new Cesium.Cartesian3()), new Cesium.Cartesian3());
    const up = Cesium.Cartesian3.cross(right, direction, new Cesium.Cartesian3());
    const camera = Cesium.Cartesian3.subtract(sphere.center, Cesium.Cartesian3.multiplyByScalar(direction, range, new Cesium.Cartesian3()), new Cesium.Cartesian3());
    const seen = Cesium.Cartesian3.subtract(target.center, camera, new Cesium.Cartesian3());
    const depth = Cesium.Cartesian3.dot(seen, direction);
    const tanY = Math.tan(fovy / 2);
    return {
      x: Cesium.Cartesian3.dot(seen, right) / depth / (tanY * width / height),
      y: Cesium.Cartesian3.dot(seen, up) / depth / tanY,
      // the target's radius as seen, in half-heights
      radius: target.radius / depth / tanY,
    };
  }

  it("centres the framed track in the free area and fits it in its smaller side", () => {
    const whole = framed({ left: 0, right: 0, top: 0, bottom: 0 });
    expect(whole.x).toBeCloseTo(0, 3);
    expect(whole.y).toBeCloseTo(0, 3);
    // the left 400 px and the bottom 450 px covered: the free area's centre is 0.25 right and 0.5 up
    const free = framed({ left: 400, right: 0, top: 0, bottom: 450 });
    expect(free.x).toBeCloseTo(0.25, 2);
    expect(free.y).toBeCloseTo(0.5, 2);
    // fitted to the smaller side: the whole height (1 half-height), then half of it (0.5)
    expect(whole.radius).toBeLessThanOrEqual(1);
    expect(whole.radius).toBeGreaterThan(0.8);
    expect(free.radius).toBeLessThanOrEqual(0.5);
    expect(free.radius).toBeGreaterThan(0.45);
  });
});
