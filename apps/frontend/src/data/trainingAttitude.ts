/**
 * trainingAttitude.ts
 * -------------------
 * The attitude an aircraft is DRAWN in by the Training scene (Training module design, doc 36 §4.12): its heading, path
 * angle and right bank at each point of a track, and a reading of its angle of attack — every one computed in Python
 * (`experiments/training_attitude.py`) and exported beside the track's points; nothing here computes an attitude, it is
 * read and interpolated between points, as every drawn aircraft is (`aircraftPose.ts`).
 *
 * A flight the dynamics has no airframe for (C31) has its heading and path angle and NO bank or attack (both null):
 * it is drawn wings level and says so. The angle of attack is a reading through a clean-wing lift curve — high on a
 * flapped final — so it is written in the label, never into the drawn pitch (the user, 2026-09-30).
 */

import {
  drawnAt,
  poseOf,
  type AircraftAttitude,
  type AircraftPose,
  type AircraftTrack,
} from "./aircraftPose";
import type { Reader } from "./trainingReader";
import { lerpAt, type Bracket } from "../utils/trackSampling";

/** A track's attitude, one value per point of the track it sits beside (`training_attitude.ATTITUDE_FIELDS`: the reader
 *  refuses a field missing by name): the drawn attitude (`AircraftAttitude`, its bank null with no airframe) and the
 *  angle of attack's reading. */
export interface TrainingAttitude extends AircraftAttitude {
  /** A reading (the module docstring); null with the bank. */
  attackDeg: number[] | null;
}

/** A track an aircraft is drawn on (`AircraftTrack`), with Training's attitude. */
export interface TrainingAttitudeTrack extends AircraftTrack {
  attitude: TrainingAttitude;
}

/** Where an aircraft is and how it sits, at one instant, with the attack's reading. */
export interface TrainingAircraftPose extends AircraftPose {
  attackDeg: number | null;
}

/** A track's `attitude` block, ``n`` values a field; the bank and the attack are both there or both null. */
export function readAttitude(reader: Reader, n: number): TrainingAttitude {
  const bankRightDeg = reader.nullableNumbers("bankRightDeg", n);
  const attackDeg = reader.nullableNumbers("attackDeg", n);
  if ((bankRightDeg === null) !== (attackDeg === null)) reader.fail("has a bank without an attack reading, or one without the other");
  return { headingDeg: reader.numbers("headingDeg", n), pathAngleDeg: reader.numbers("pathAngleDeg", n), bankRightDeg, attackDeg };
}

/** ``track``'s pose at ``at`` (`aircraftPose.poseOf`), with the attack's reading. */
export function trainingPoseOf(track: TrainingAttitudeTrack, at: Bracket): TrainingAircraftPose {
  const { attackDeg } = track.attitude;
  return { ...poseOf(track, at), attackDeg: attackDeg === null ? null : lerpAt(attackDeg, at) };
}

/** ``track``'s pose at ``atS`` (its own clock): null before its first point, parked at its last after it
 *  (`aircraftPose.poseAt`). */
export function trainingPoseAt(track: TrainingAttitudeTrack, atS: number): TrainingAircraftPose | null {
  const at = drawnAt(track.tS, atS);
  return at === null ? null : trainingPoseOf(track, at);
}

/** The pose in words, for an aircraft's label: "hdg 230° · bank 12° R · path −3.0° · α 15° (reading)". */
export function poseText(pose: TrainingAircraftPose): string {
  const bank = pose.bankRightDeg === null ? "bank — (no airframe)"
    : `bank ${Math.abs(pose.bankRightDeg).toFixed(0)}°${Math.abs(pose.bankRightDeg) < 0.5 ? "" : pose.bankRightDeg > 0 ? " R" : " L"}`;
  const attack = pose.attackDeg === null ? "" : ` · α ${pose.attackDeg.toFixed(0)}° (reading)`;
  return `hdg ${Math.round(pose.headingDeg) % 360}° · ${bank} · path ${pose.pathAngleDeg.toFixed(1)}°${attack}`;
}
