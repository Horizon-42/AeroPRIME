/**
 * czmlTrack.ts
 * ------------
 * A CZML entity packet's track in the viewer's one form (`data/aircraftPose.ts`), converted once where it is read: the
 * ``position`` property's ``epoch`` and ``cartographicDegrees`` samples ``[t, lon, lat, height, …]`` (seconds from the
 * epoch, degrees, the ELLIPSOIDAL height every CZML of the viewer is written in). A CZML carries no attitude, so it is
 * read from the positions here, once: the heading is the compass bearing to the next point (the last point keeps the
 * one before), the path angle the climb over the ground distance to it, no bank (null: drawn wings level). A point
 * that does not move over the ground to the next keeps the previous point's attitude (the first: north, level).
 */

import * as Cesium from "cesium";
import type { AircraftTrack } from "./aircraftPose";
import { bearingRad, haversineDistanceM, toDegrees, wrapDegrees360 } from "../utils/procedureGeoMath";

/** A CZML packet's track: its samples' clock origin and the track on it. */
export interface CzmlTrack {
  epoch: Cesium.JulianDate;
  track: AircraftTrack;
}

export interface PositionPacket {
  id?: unknown;
  position?: { epoch?: unknown; cartographicDegrees?: unknown };
}

/** ``packet``'s track; refused by name unless its position is an epoch and whole, time-ascending samples. */
export function czmlTrackOf(packet: PositionPacket): CzmlTrack {
  const name = typeof packet.id === "string" ? packet.id : "a packet";
  const position = packet.position;
  if (position === undefined || typeof position.epoch !== "string" || !Array.isArray(position.cartographicDegrees)) {
    throw new Error(`${name}: its position is not an epoch and cartographicDegrees samples`);
  }
  const flat = position.cartographicDegrees as unknown[];
  if (flat.length === 0 || flat.length % 4 !== 0 || !flat.every((v) => typeof v === "number" && Number.isFinite(v))) {
    throw new Error(`${name}: cartographicDegrees is not whole [t, lon, lat, height] samples`);
  }
  const values = flat as number[];
  const tS: number[] = [];
  const lon: number[] = [];
  const lat: number[] = [];
  const altitudeHaeM: number[] = [];
  for (let i = 0; i < values.length; i += 4) {
    if (tS.length > 0 && !(values[i] > tS[tS.length - 1])) throw new Error(`${name}: its sample times do not ascend`);
    tS.push(values[i]);
    lon.push(values[i + 1]);
    lat.push(values[i + 2]);
    altitudeHaeM.push(values[i + 3]);
  }
  const headingDeg: number[] = [];
  const pathAngleDeg: number[] = [];
  for (let i = 0; i < tS.length; i += 1) {
    const from = Math.min(i, tS.length - 2);
    if (from < 0) {                                  // one point: no direction
      headingDeg.push(0);
      pathAngleDeg.push(0);
      continue;
    }
    const a = { lonDeg: lon[from], latDeg: lat[from], altM: altitudeHaeM[from] };
    const b = { lonDeg: lon[from + 1], latDeg: lat[from + 1], altM: altitudeHaeM[from + 1] };
    const groundM = haversineDistanceM(a, b);
    if (groundM === 0) {                             // no direction over the ground: the one before, or level north
      headingDeg.push(i > 0 ? headingDeg[i - 1] : 0);
      pathAngleDeg.push(i > 0 ? pathAngleDeg[i - 1] : 0);
      continue;
    }
    headingDeg.push(wrapDegrees360(toDegrees(bearingRad(a, b))));
    pathAngleDeg.push(toDegrees(Math.atan2(b.altM - a.altM, groundM)));
  }
  return {
    epoch: Cesium.JulianDate.fromIso8601(position.epoch),
    track: { tS, lon, lat, altitudeHaeM, attitude: { headingDeg, pathAngleDeg, bankRightDeg: null } },
  };
}

/** The packets of a CZML by their ids (the document packet too). */
export function czmlPacketsById(packets: unknown[]): Map<string, PositionPacket> {
  const byId = new Map<string, PositionPacket>();
  for (const packet of packets) {
    const id = (packet as PositionPacket).id;
    if (typeof id === "string") byId.set(id, packet as PositionPacket);
  }
  return byId;
}

/** The track of the packet ``id`` of ``byId``; refused by name when the CZML has no such packet. */
export function czmlTrackIn(byId: ReadonlyMap<string, PositionPacket>, id: string): CzmlTrack {
  const packet = byId.get(id);
  if (packet === undefined) throw new Error(`${id}: its CZML has no packet of that id`);
  return czmlTrackOf(packet);
}
