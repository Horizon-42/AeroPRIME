/**
 * trafficArrivals.ts
 * ------------------
 * The arrivals that land on a UTC day at an airport, from its arrivals roster alone (`apps/aeroviz_backend/traffic_arrivals.py`):
 *
 *   GET /traffic/arrivals?airport=&date=     {airport, date, arrivals: [{flightKey, callsign, runway, type, entryUtc,
 *                                             landingUtc}]}
 *
 * The scene time readout of a published M1/M2 category asks it for a flight's entry (`utils/sceneTime.ts`).
 */

import { fetchJson } from "../utils/fetchJson";
import { AEROVIZ_BACKEND_URL } from "../pilot/pilotClient";

export interface TrafficArrival {
  flightKey: string;
  /** Null for a flight the roster has no callsign of. */
  callsign: string | null;
  runway: string;
  /** The ICAO type, or null when the identity resolver cannot type the aircraft. */
  type: string | null;
  entryUtc: string;
  landingUtc: string;
}

export interface TrafficArrivals {
  airport: string;
  date: string;
  arrivals: TrafficArrival[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isTrafficArrivals(value: unknown): value is TrafficArrivals {
  return (
    isRecord(value) &&
    typeof value.airport === "string" &&
    typeof value.date === "string" &&
    Array.isArray(value.arrivals) &&
    value.arrivals.every(
      (a) =>
        isRecord(a) &&
        typeof a.flightKey === "string" &&
        (a.callsign === null || typeof a.callsign === "string") &&
        typeof a.runway === "string" &&
        (a.type === null || typeof a.type === "string") &&
        typeof a.entryUtc === "string" &&
        typeof a.landingUtc === "string",
    )
  );
}

/** The arrivals of `airport` that land on the UTC `date` (`YYYY-MM-DD`), by landing time. */
export async function fetchTrafficArrivals(airport: string, date: string): Promise<TrafficArrivals> {
  const url = `${AEROVIZ_BACKEND_URL}/traffic/arrivals?airport=${encodeURIComponent(airport)}&date=${encodeURIComponent(date)}`;
  const data = await fetchJson<unknown>(url);
  if (!isTrafficArrivals(data)) throw new Error(`${url} is not a traffic arrivals list`);
  return data;
}
