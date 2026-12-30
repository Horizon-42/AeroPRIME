/**
 * aircraftPose.ts
 * ---------------
 * What drawing an aircraft on a track needs, and its pose at an instant — ONE form for every view that flies an aircraft
 * along a track (Training, Solve, Fly's optimized playback). A track is its points' times (any one clock), positions and
 * attitude; each source converts to this form ONCE where it is read:
 *
 *   • position: longitude, latitude (degrees) and the ELLIPSOIDAL height (m, what Cesium draws: an MSL source adds its
 *     HAE − MSL there);
 *   • heading: compass degrees (0 north, clockwise; a math-ENU ψ is converted there);
 *   • path angle: degrees, climbing positive — drawn as the pitch (the angle of attack is never drawn: the user,
 *     2026-09-30);
 *   • bank: RIGHT wing down positive (the dynamics' bank turns LEFT when positive: its sign is turned there), or null — a
 *     source with no bank (drawn wings level; its label says so).
 *
 * The pose between two points is linear, the heading the shorter way round, and an aircraft is drawn from its first
 * point on and stays at its last (`utils/trackSampling.ts`). Nothing here computes an attitude: it is read and
 * interpolated.
 */

import {
  bracketAt,
  drawnBracket,
  lerpAngleAt,
  lerpAt,
  type Bracket,
} from "../utils/trackSampling";

/** A track's attitude, one value per point. */
export interface AircraftAttitude {
  /** Compass degrees. */
  headingDeg: number[];
  /** The flight path's angle to the horizontal, climbing positive. */
  pathAngleDeg: number[];
  /** Right wing down positive; null: the source has no bank. */
  bankRightDeg: number[] | null;
}

/** A track an aircraft is drawn on. */
export interface AircraftTrack {
  /** Ascending, one clock. */
  tS: number[];
  lon: number[];
  lat: number[];
  altitudeHaeM: number[];
  attitude: AircraftAttitude;
}

/** Where an aircraft is and how it sits, at one instant. */
export interface AircraftPose {
  lon: number;
  lat: number;
  heightHaeM: number;
  headingDeg: number;
  pathAngleDeg: number;
  bankRightDeg: number | null;
}

/** The attitude ``attitude`` holds at ``at``. */
export function attitudeOf(attitude: AircraftAttitude, at: Bracket): Pick<AircraftPose, "headingDeg" | "pathAngleDeg" | "bankRightDeg"> {
  return {
    headingDeg: lerpAngleAt(attitude.headingDeg, at),
    pathAngleDeg: lerpAt(attitude.pathAngleDeg, at),
    bankRightDeg: attitude.bankRightDeg === null ? null : lerpAt(attitude.bankRightDeg, at),
  };
}

/** ``track``'s pose at ``at``. */
export function poseOf(track: AircraftTrack, at: Bracket): AircraftPose {
  return { lon: lerpAt(track.lon, at), lat: lerpAt(track.lat, at), heightHaeM: lerpAt(track.altitudeHaeM, at),
    ...attitudeOf(track.attitude, at) };
}

/** Where ``tS`` has an aircraft drawn at ``t``: null before its first point; at its last after it. */
export function drawnAt(tS: number[], t: number): Bracket | null {
  return drawnBracket(bracketAt(tS, t), tS.length);
}

/** ``track``'s pose at ``t`` (its clock): null before its first point; parked at its last after it. */
export function poseAt(track: AircraftTrack, t: number): AircraftPose | null {
  const at = drawnAt(track.tS, t);
  return at === null ? null : poseOf(track, at);
}
