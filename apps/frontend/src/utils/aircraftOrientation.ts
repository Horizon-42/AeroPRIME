/**
 * aircraftOrientation.ts
 * ----------------------
 * How the aircraft model is turned to its attitude — the ONE convention every mode that draws it shares (Fly's pilot and
 * placement preview, Optimize's playback, Training). The glTF (`AIRCRAFT_MODEL_URI`) points its nose along +x, so at
 * Cesium heading 0 it faces east: a compass heading turns it by (heading − 90°); pitch up and a right bank are positive.
 */

import * as Cesium from "cesium";
import type { AircraftPose } from "../data/aircraftPose";
import { wrapDegrees360 } from "./procedureGeoMath";

export const AIRCRAFT_MODEL_URI = "/models/aircraft.glb";

/** A simulator heading ψ (math-ENU degrees: 0 east, counter-clockwise) as a compass heading. */
export function compassFromPsiDeg(psiDeg: number): number {
  return 90 - psiDeg;
}

/** A compass heading as the simulator's ψ (the inverse of `compassFromPsiDeg`): what a heading a user enters is sent as. */
export function psiFromCompassDeg(compassDeg: number): number {
  return 90 - compassDeg;
}

/** A simulator heading ψ as a user reads and enters it: the compass heading, 0–360° (display audit DA10). */
export function shownHeadingDeg(psiDeg: number): number {
  return wrapDegrees360(compassFromPsiDeg(psiDeg));
}

/** The model's orientation at ``position``: ``compassDeg`` heading, ``pitchDeg`` nose up, ``bankRightDeg`` right wing down. */
export function aircraftOrientation(
  position: Cesium.Cartesian3, compassDeg: number, pitchDeg: number, bankRightDeg: number,
): Cesium.Quaternion {
  return Cesium.Transforms.headingPitchRollQuaternion(position, new Cesium.HeadingPitchRoll(
    Cesium.Math.toRadians(compassDeg - 90), Cesium.Math.toRadians(pitchDeg), Cesium.Math.toRadians(bankRightDeg)));
}

/** The model's orientation at ``position`` in ``pose`` (`data/aircraftPose.ts`): its heading, its PATH ANGLE as the pitch
 *  (the angle of attack is a reading, never drawn: the user, 2026-09-30) and its right bank — wings level for a source
 *  with no bank (its label says so). */
export function poseOrientation(
  position: Cesium.Cartesian3, pose: Pick<AircraftPose, "headingDeg" | "pathAngleDeg" | "bankRightDeg">,
): Cesium.Quaternion {
  return aircraftOrientation(position, pose.headingDeg, pose.pathAngleDeg, pose.bankRightDeg ?? 0);
}
