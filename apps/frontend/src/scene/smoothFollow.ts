/**
 * smoothFollow.ts
 * ---------------
 * "Select this flight" in the Evaluate list: the camera follows the flight (the user, 2026-11-22: not too close, no
 * large camera jumps). The camera follows by Cesium's own tracking (`viewer.trackedEntity`, as Fly does), so the user
 * orbits and zooms about the aircraft as before. Cesium tracks an ANCHOR, not the flight's entity:
 *
 * - tracking starts only when the anchor has a position: the flight's at the clock's time (a flight not yet in the air
 *   is followed from its first point on). Cesium's tracking waits for a position and then fixes the camera's offset
 *   once (`EntityView.update`, the first update of an entity);
 * - the start offset is `viewFrom`, a `ConstantProperty`: `FOLLOW_RANGE_M` from the aircraft, on the camera's heading,
 *   at its pitch held to `FOLLOW_PITCH_MIN_DEG`…`FOLLOW_PITCH_MAX_DEG` (`followOffsetEnu`, east-north-up at the
 *   aircraft, the anchor's `trackingReferenceFrame`). The camera looks at the aircraft from the first tracked frame,
 *   whatever its distance before;
 * - each frame the anchor is the flight's position plus a gap, which is zero but for a position step of more than
 *   `FOLLOW_JUMP_M` in one frame (a scrub, a loop restart): the step goes into the gap, which shrinks to zero with the
 *   time constant `FOLLOW_TIME_CONSTANT_S` (wall time), so the camera glides there instead of jumping.
 *
 * The follow ends when its caller stops it (`FlightTable`), or anything else sets `viewer.trackedEntity`; its listener and
 * its anchor are then removed.
 *
 * Cesium facts this depends on (Cesium 1.140, read 2026-11-22): `EntityView.update` reads `viewFrom` with
 * ``getValue(time, this._offset3D)`` and uses `_offset3D`, not the value returned, so a `CallbackProperty` that does
 * not write into ``result`` leaves the offset zero; with a zero offset the first tracked frame keeps the camera's world
 * coordinates as an offset in the entity's frame (`updateTransform`, ``saveCamera``): the camera ends up thousands of
 * kilometres away, looking the wrong way.
 */

import * as Cesium from "cesium";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";

/** The range from the camera to the followed aircraft, m: the aircraft and some km around it are visible. */
export const FOLLOW_RANGE_M = 3000;
/** The camera's pitch at the start of a follow is held in this span, deg (down is negative). */
export const FOLLOW_PITCH_MIN_DEG = -60;
export const FOLLOW_PITCH_MAX_DEG = -20;
/** The time constant of a glide after a jump of the clock, s. */
export const FOLLOW_TIME_CONSTANT_S = 0.6;
/** A position step larger than this in one frame is a jump of the clock (scrub, loop), not flight, m. */
export const FOLLOW_JUMP_M = 1500;

const ANCHOR_ID = "evaluation-follow-anchor";

/** The part of a gap that remains after ``dtS`` of wall time. */
export function gapDecay(dtS: number): number {
  return Math.exp(-Math.max(dtS, 0) / FOLLOW_TIME_CONSTANT_S);
}

/**
 * The camera's offset from the aircraft at the start of a follow, east-north-up (m): `FOLLOW_RANGE_M` away, looking
 * along ``headingRad`` (compass) and down at ``pitchRad`` held to the follow's pitch span.
 */
export function followOffsetEnu(headingRad: number, pitchRad: number): Cesium.Cartesian3 {
  const pitch = Cesium.Math.clamp(pitchRad,
    Cesium.Math.toRadians(FOLLOW_PITCH_MIN_DEG), Cesium.Math.toRadians(FOLLOW_PITCH_MAX_DEG));
  const horizontal = FOLLOW_RANGE_M * Math.cos(pitch);
  // the camera is behind the look direction and above the aircraft
  return new Cesium.Cartesian3(
    -horizontal * Math.sin(headingRad), -horizontal * Math.cos(headingRad), -FOLLOW_RANGE_M * Math.sin(pitch));
}

/** Follow ``target`` (an entity whose position moves with the clock) until the returned function is called: one follow at a
 *  time (its anchor has one id). */
export function followEntity(viewer: Cesium.Viewer, target: Cesium.Entity): () => void {
  const viewFrom = followOffsetEnu(viewer.camera.heading, viewer.camera.pitch);
  // null until the flight has a position at the clock's time; tracking starts with the first one
  let anchor: Cesium.Cartesian3 | null = null;
  let tracking = false;
  const gap = new Cesium.Cartesian3();
  const last = new Cesium.Cartesian3();
  const now = new Cesium.Cartesian3();
  let lastWallMs = 0;

  const entity = viewer.entities.add({
    id: ANCHOR_ID,
    // Cesium updates a tracked entity's view only while it has a bounding sphere: a point no one sees
    point: { pixelSize: 1, color: Cesium.Color.TRANSPARENT },
    // a property's value is written into Cesium's ``result`` (see the facts above)
    position: new Cesium.CallbackPositionProperty(
      (_time, result) => (anchor === null ? undefined : Cesium.Cartesian3.clone(anchor, result)), false),
    viewFrom: new Cesium.ConstantProperty(viewFrom),
    trackingReferenceFrame: Cesium.TrackingReferenceFrame.ENU,
  });

  /** Puts the anchor on the flight at ``time``; false when the flight has no position then. */
  const place = (time: Cesium.JulianDate): boolean => {
    const position = target.position?.getValue(time, now);
    if (position === undefined) return false;
    const wallMs = performance.now();
    if (anchor === null) {
      Cesium.Cartesian3.clone(position, last);
      anchor = Cesium.Cartesian3.clone(position);
      lastWallMs = wallMs;
      return true;
    }
    if (Cesium.Cartesian3.distance(position, last) > FOLLOW_JUMP_M) {
      Cesium.Cartesian3.add(gap, Cesium.Cartesian3.subtract(last, position, new Cesium.Cartesian3()), gap);
    }
    Cesium.Cartesian3.clone(position, last);
    Cesium.Cartesian3.multiplyByScalar(gap, gapDecay((wallMs - lastWallMs) / 1000), gap);
    lastWallMs = wallMs;
    anchor = Cesium.Cartesian3.add(position, gap, anchor);
    return true;
  };

  const stop = () => {
    // a viewer destroyed since (the page left and came back) took its scene, the listener and the anchor with it
    if (!isCesiumViewerUsable(viewer)) return;
    viewer.scene.preUpdate.removeEventListener(update);
    viewer.entities.remove(entity);      // Cesium ends the tracking of a removed entity
  };

  const start = () => {
    tracking = true;
    viewer.trackedEntity = entity;
  };

  const update = (_scene: Cesium.Scene, time: Cesium.JulianDate) => {
    if (tracking && viewer.trackedEntity !== entity) {
      stop();
      return;
    }
    if (place(time) && !tracking) start();
  };

  viewer.scene.preUpdate.addEventListener(update);
  if (place(viewer.clock.currentTime)) start();
  return stop;
}
