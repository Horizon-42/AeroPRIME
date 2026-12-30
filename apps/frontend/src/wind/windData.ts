/**
 * The wind the viewer draws (`apps/aeroviz_backend/wind_fields.py`): an airport's recorded wind field read by the
 * backend, as a profile at one time — the wind at each height, or null where the field knows none. The page reads the
 * field in no other way and interpolates nothing; a Fly flight's set wind is the same at every height.
 */

import { AEROVIZ_BACKEND_URL } from "../pilot/pilotClient";
import { isRecord, readNumber } from "../pilot/responseValidators";

/** One wind: east/north, m/s, the vector the air moves TO; and the direction it blows FROM (compass, deg) and speed. */
export interface Wind {
  eastMps: number;
  northMps: number;
  fromDeg: number;
  speedMps: number;
}

export interface WindLayer {
  /** Height above mean sea level, m. */
  heightM: number;
  wind: Wind | null;
}

/** The wind at the drawn heights (`DRAWN_HEIGHTS_M`), lowest first. */
export interface WindProfile {
  layers: WindLayer[];
}

/** The heights the 3D view draws, m MSL: the terminal area from the circuit to the arrival levels; each one a node
 * height of the field's 100 m grid. */
export const DRAWN_HEIGHTS_M: readonly number[] = [300, 900, 1500, 2400, 3600];

/** A recorded profile is asked for once a minute of the shown time: the field's grid is 5 minutes. */
export const WIND_TIME_BUCKET_S = 60;

export function windTimeBucket(utcS: number): number {
  return Math.floor(utcS / WIND_TIME_BUCKET_S) * WIND_TIME_BUCKET_S;
}

/**
 * ``(east, north)`` of a wind from ``fromDeg`` at ``speedMps``. MIRROR of `wind.field.wind_vector` (a TS page cannot
 * import it; `windData.test.ts` pins the directions).
 */
export function windOf(fromDeg: number, speedMps: number): Wind {
  const rad = (fromDeg * Math.PI) / 180;
  return { eastMps: -speedMps * Math.sin(rad), northMps: -speedMps * Math.cos(rad), fromDeg, speedMps };
}

/** One wind at every drawn height (a Fly flight's set wind). */
export function uniformProfile(wind: Wind): WindProfile {
  return { layers: DRAWN_HEIGHTS_M.map((heightM) => ({ heightM, wind })) };
}

function readWind(value: unknown): Wind | null {
  if (value === null) return null;
  if (!isRecord(value)) throw new Error("AeroViz backend wind profile has an invalid wind");
  return {
    eastMps: readNumber(value, "eastMps"),
    northMps: readNumber(value, "northMps"),
    fromDeg: readNumber(value, "fromDeg"),
    speedMps: readNumber(value, "speedMps"),
  };
}

/** The drawn heights of a `GET /wind/profile` answer; an answer without one of them is refused. */
export function parseWindProfile(value: unknown): WindProfile {
  if (!isRecord(value) || value.ok !== true || !Array.isArray(value.layers)) {
    throw new Error("AeroViz backend returned an invalid wind profile");
  }
  const byHeight = new Map<number, Wind | null>();
  for (const layer of value.layers) {
    if (!isRecord(layer)) throw new Error("AeroViz backend wind profile has an invalid layer");
    byHeight.set(readNumber(layer, "heightM"), readWind(layer.wind));
  }
  return {
    layers: DRAWN_HEIGHTS_M.map((heightM) => {
      const wind = byHeight.get(heightM);
      if (wind === undefined) throw new Error(`AeroViz backend wind profile has no height ${heightM} m`);
      return { heightM, wind };
    }),
  };
}

/** Why an airport has no profile: the backend's 404 (no recorded wind there). */
export class NoRecordedWind extends Error {}

async function getJson(path: string): Promise<unknown> {
  const response = await fetch(`${AEROVIZ_BACKEND_URL}${path}`);
  const data = await response.json() as unknown;
  if (response.status === 404) throw new NoRecordedWind(String(isRecord(data) ? data.error : path));
  if (!response.ok) {
    throw new Error(isRecord(data) && typeof data.error === "string" ? data.error : `AeroViz backend returned ${response.status}`);
  }
  return data;
}

const PROFILES_KEPT = 240;
const profiles = new Map<string, Promise<WindProfile>>();

/** The recorded profile of ``airport`` at the minute ``utcS`` falls in; the last `PROFILES_KEPT` asked are kept. */
export function fetchWindProfile(airport: string, utcS: number): Promise<WindProfile> {
  const bucket = windTimeBucket(utcS);
  const key = `${airport}|${bucket}`;
  const kept = profiles.get(key);
  if (kept) return kept;
  const asked = getJson(`/wind/profile?airport=${encodeURIComponent(airport)}&utcS=${bucket}`).then(parseWindProfile);
  asked.catch(() => profiles.delete(key));
  profiles.set(key, asked);
  if (profiles.size > PROFILES_KEPT) profiles.delete(profiles.keys().next().value as string);
  return asked;
}

/** The UTC start (s) of every day ``airport``'s field knows a wind on. */
export async function fetchWindDays(airport: string): Promise<number[]> {
  const data = await getJson(`/wind/days?airport=${encodeURIComponent(airport)}`);
  if (!isRecord(data) || !Array.isArray(data.days) || !data.days.every((d) => typeof d === "number")) {
    throw new Error("AeroViz backend returned invalid wind days");
  }
  return data.days as number[];
}
