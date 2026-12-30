/**
 * aircraftPoint.ts
 * ----------------
 * A point that stands for an aircraft, and THE look of an aircraft no one controls in the scene drawn: one that flies its
 * record (the recorded traffic). Such an aircraft is a POINT in every view, never the 3D model (the user, 2026-11-03):
 * Learning's other aircraft of a window, Solve's recorded traffic, a published comparison's recorded neighbours. The model
 * is kept for the aircraft a model, the optimizer or a pilot flies. The point stays visible through terrain.
 */

import * as Cesium from "cesium";

/** A recorded aircraft's point on screen (px). */
export const TRAFFIC_POINT_PX = 9;

/** The outline drawn around a point (px). */
export const POINT_OUTLINE_PX = 2;

/** A point of ``size`` px in ``css``, with a dark outline, visible through terrain. */
export function pointGraphics(css: string, size: number): Cesium.PointGraphics.ConstructorOptions {
  return {
    pixelSize: size, color: Cesium.Color.fromCssColorString(css), outlineColor: Cesium.Color.BLACK.withAlpha(0.6),
    outlineWidth: POINT_OUTLINE_PX, disableDepthTestDistance: Number.POSITIVE_INFINITY,
  };
}

/** A recorded aircraft's point, in ``css``. */
export function trafficPoint(css: string): Cesium.PointGraphics.ConstructorOptions {
  return pointGraphics(css, TRAFFIC_POINT_PX);
}
