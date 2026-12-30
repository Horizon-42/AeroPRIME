/**
 * frameTrajectoryCamera.ts
 * ------------------------
 * One-time camera fly-to that frames an entire computed/compared trajectory in
 * view when its playback loads.
 *
 * Why: the viewer renders continuously (no requestRenderMode), so a freshly
 * loaded trajectory IS rendered — but the camera is left where `flyToAirport`
 * put it: locked ~1 km over the airport (a very tight view). Fly's
 * trajectories can start far from that view (a comparison begins ~30 km from the
 * target; an optimize run can start at a distant initial fix), so the aircraft
 * and its growing trail sit OFF-SCREEN until the user toggles "Follow camera".
 * Framing the whole path on load removes that manual step — compute → see it —
 * while leaving the camera free to orbit afterward (unlike continuous follow).
 */

import * as Cesium from "cesium";
import type { TrajectorySample } from "../pilot/trajectorySample";
import type { ScreenInsets } from "./globeCover";

/** Default oblique pitch (below horizontal) for the framed view. */
const FRAME_PITCH_DEG = -30;
/** Fly-to duration (seconds); snappy but not jarring. */
const FRAME_DURATION_S = 1.2;

/**
 * Fly the camera once so the entire trajectory (all `samples`) fits in view.
 *
 * Keeps the current heading (no disorienting spin) and looks down at a fixed
 * oblique pitch; range 0 lets Cesium compute a distance that fits the whole
 * bounding sphere for the current field of view.
 *
 * No-op when there is nothing to frame (empty samples / degenerate extent).
 * `margin` (≥ 1) widens the fitted sphere.
 * `insets` (CSS pixels the page's panels cover at each edge: `coveredInsets`) fits the sphere into the free area
 * between them and centres it there; a free area smaller than a quarter of the canvas a side is not used (the whole
 * canvas is, as without insets).
 */
export function frameTrajectoryCamera(
  viewer: Cesium.Viewer,
  samples: ReadonlyArray<Pick<TrajectorySample, "lon" | "lat" | "altM">>,
  options: { duration?: number; margin?: number; insets?: ScreenInsets } = {},
): void {
  if (samples.length === 0) return;

  const points = samples.map((s) =>
    Cesium.Cartesian3.fromDegrees(s.lon, s.lat, s.altM),
  );
  const sphere = Cesium.BoundingSphere.fromPoints(points);
  if (!(sphere.radius > 0)) return; // single point / NaN — nothing to fit
  sphere.radius *= options.margin ?? 1;

  const heading = viewer.camera.heading;
  const pitch = Cesium.Math.toRadians(FRAME_PITCH_DEG);
  const aimed = options.insets ? aimInFreeArea(viewer, sphere, heading, pitch, options.insets) : null;
  viewer.camera.flyToBoundingSphere(aimed?.sphere ?? sphere, {
    duration: options.duration ?? FRAME_DURATION_S,
    // range 0 ⇒ Cesium computes a range that fits the sphere in the whole canvas
    offset: new Cesium.HeadingPitchRange(heading, pitch, aimed?.rangeM ?? 0),
  });
}

/**
 * The sphere to fly to, and the range, that show ``sphere`` inside the free area: the range fits its radius into the
 * free area's smaller half-angle, and the point aimed at is moved so that the sphere's centre is seen at the free
 * area's centre (a point at depth r seen at x·r·tan(half-angle) right of the axis is at x of the half-width).
 */
function aimInFreeArea(viewer: Cesium.Viewer, sphere: Cesium.BoundingSphere, heading: number, pitch: number,
  insets: ScreenInsets): { sphere: Cesium.BoundingSphere; rangeM: number } | null {
  // the globe's 3D view: a perspective frustum with its field of view set
  const { fovy } = viewer.camera.frustum as Cesium.PerspectiveFrustum;
  if (fovy === undefined) throw new Error("framing into the free area needs the camera's perspective field of view");
  const width = viewer.scene.canvas.clientWidth;
  const height = viewer.scene.canvas.clientHeight;
  const freeWidth = width - insets.left - insets.right;
  const freeHeight = height - insets.top - insets.bottom;
  if (freeWidth < width / 4 || freeHeight < height / 4) return null;
  const tanY = Math.tan(fovy / 2);
  const tanX = tanY * (width / height);
  const fit = Math.min(tanX * (freeWidth / width), tanY * (freeHeight / height));
  const rangeM = sphere.radius / Math.sin(Math.atan(fit));
  // the free area's centre in normalised screen units, right and up of the screen centre
  const x = ((insets.left + freeWidth / 2) - width / 2) / (width / 2);
  const y = (height / 2 - (insets.top + freeHeight / 2)) / (height / 2);
  // the camera's right and up at the sphere's centre, for this heading and pitch (east-north-up)
  const enu = Cesium.Transforms.eastNorthUpToFixedFrame(sphere.center);
  const right = Cesium.Matrix4.multiplyByPointAsVector(enu,
    new Cesium.Cartesian3(Math.cos(heading), -Math.sin(heading), 0), new Cesium.Cartesian3());
  const up = Cesium.Matrix4.multiplyByPointAsVector(enu,
    new Cesium.Cartesian3(-Math.sin(heading) * Math.sin(pitch), -Math.cos(heading) * Math.sin(pitch), Math.cos(pitch)),
    new Cesium.Cartesian3());
  const shift = Cesium.Cartesian3.add(
    Cesium.Cartesian3.multiplyByScalar(right, x * rangeM * tanX, new Cesium.Cartesian3()),
    Cesium.Cartesian3.multiplyByScalar(up, y * rangeM * tanY, new Cesium.Cartesian3()),
    new Cesium.Cartesian3());
  const center = Cesium.Cartesian3.subtract(sphere.center, shift, new Cesium.Cartesian3());
  return { sphere: new Cesium.BoundingSphere(center, sphere.radius), rangeM };
}
