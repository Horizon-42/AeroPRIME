/**
 * windSource.ts
 * -------------
 * The wind the scene draws (`components/WindScene`), by task. Every time given is a minute's
 * (`windTimeBucket`), so the source changes once a minute:
 *
 * - Fly: the wind the flight is in (`windStores.useFlyShownWind`): none, the set wind at every height, or the airport's
 *   recorded wind at the flight's time;
 * - Evaluate: the airport's recorded wind at the selected flight's time, following the clock. The Evaluate clock is not
 *   UTC (every track starts at one fixed epoch, its first reception); a recorded track ends at its landing, so the flight's
 *   UTC at the clock is its key's landing time − its duration + the clock's time since the start;
 * - Learning: the recorded wind at the flight on screen at the selected time (its entry time + the flight time);
 * - Solve: the recorded wind at the scene's takeover time; with an answer on the clock (real UTC), at the clock's time.
 */

import type { WorkbenchMode } from "../context/AppContext";
import type { ObservedFlightSummary } from "../utils/observedFlightSummary";
import { callsignOfKey, landingUtcSOfKey } from "../utils/flightKey";
import { windTimeBucket, type Wind } from "./windData";
import type { FlyShownWind, SolveSceneTime } from "./windStores";
import { utcCaption } from "./windText";

/** A wind to draw, under its caption; or none, and the note why. */
export type WindSource =
  | { kind: "none"; caption: string; note: string }
  | { kind: "uniform"; wind: Wind; caption: string }
  | { kind: "field"; airport: string; utcS: number; caption: string };

/** The UTC time of the selected recorded flight at ``clockS`` (s since the clock's start), or null. */
export function flightUtcS(
  flightId: string | null,
  flights: Record<string, ObservedFlightSummary>,
  clockS: number,
): number | null {
  if (flightId === null) return null;
  const landing = landingUtcSOfKey(flightId);
  const flight = flights[flightId];
  return landing === null || flight === undefined ? null : landing - flight.durationS + clockS;
}

/** The UTC time of a Learning flight at flight time ``flightS``: its entry time (ISO) + the flight time. */
export function trainingUtcS(entryTimeUtc: string, flightS: number): number {
  return Date.parse(entryTimeUtc) / 1000 + flightS;
}

export interface WindSceneInputs {
  mode: WorkbenchMode;
  airport: string | null;
  fly: FlyShownWind | null;
  selectedFlightId: string | null;
  flights: Record<string, ObservedFlightSummary>;
  /** The clock's minute: since its start (Evaluate), UTC (a Solve answer); null when it is not read. */
  clockMinute: number | null;
  training: { airport: string; callsign: string; utcS: number } | null;
  solveScene: SolveSceneTime | null;
  solvePlayable: boolean;
}

const field = (airport: string, utcS: number, of?: string): WindSource =>
  ({ kind: "field", airport, utcS, caption: of === undefined ? utcCaption(utcS) : `${of} · ${utcCaption(utcS)}` });
const nothing = (note: string, caption = ""): WindSource => ({ kind: "none", caption, note });

/** The source of the task on screen; null while its time is not known yet. */
export function windSourceOf(inputs: WindSceneInputs): WindSource | null {
  const { mode, airport, fly, selectedFlightId, clockMinute, training, solveScene } = inputs;
  switch (mode) {
    case "fly":
      if (fly === null) return null;
      if (fly.kind === "none") return nothing("The flight is set to fly without wind.", "No wind");
      return fly.kind === "field" ? field(fly.airport, fly.utcS) : { ...fly, caption: "Set wind, every height" };
    case "evaluation": {
      const utcS = clockMinute === null ? null : flightUtcS(selectedFlightId, inputs.flights, clockMinute);
      return airport === null || utcS === null || selectedFlightId === null
        ? nothing("Select a recorded flight to see the wind at its time.")
        : field(airport, utcS, callsignOfKey(selectedFlightId));
    }
    case "training":
      return training === null ? nothing("Select a flight to see the wind at its time.")
        : field(training.airport, training.utcS, training.callsign);
    case "optimize": {
      if (solveScene === null) return nothing("Pick a scene to see the wind at its time.");
      const utcS = inputs.solvePlayable ? clockMinute : windTimeBucket(solveScene.t0Utc);
      return utcS === null ? null : field(solveScene.airport, utcS);
    }
  }
}
