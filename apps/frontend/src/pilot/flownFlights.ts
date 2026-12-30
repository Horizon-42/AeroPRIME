/**
 * flownFlights.ts
 * ---------------
 * Fly's live flights of this page, newest first: the flight of the last reset and the ones before it. The flight on
 * screen is the newest one while its session stands; every other flight that moved is the history (the last
 * `HISTORY_LENGTH` of them). Nothing is moved when a flight ends: the history is read from the list.
 */

import type { PilotAircraftPose } from "../hooks/usePilotAircraft";
import type { PilotAircraftType, PilotSnapshot, PilotWindSetting } from "./pilotClient";

/** The flights the history keeps (the user, 2026-11-22: the last three). */
export const HISTORY_LENGTH = 3;

/** One colour a kept flight: none of the live trail's or the dynamics comparison's. */
const HISTORY_COLORS = ["#4ade80", "#a78bfa", "#fda4af"];

/** One live flight, from its reset on. */
export interface FlownFlight {
  /** 1 for the first flight at the airport; a reset that never moved takes no number. */
  number: number;
  aircraftType: PilotAircraftType;
  /** The wind its reset flew in. */
  wind: PilotWindSetting;
  /** The pose of every answer, ascending in time; the first is the reset's. */
  poses: PilotAircraftPose[];
  /** The newest answer. */
  last: PilotSnapshot;
}

const moved = (flight: FlownFlight) => flight.poses.length > 1;

function poseOf(snapshot: PilotSnapshot): PilotAircraftPose {
  const { elapsedS, state, actuators } = snapshot;
  return {
    elapsedS, lon: state.lon, lat: state.lat, altM: state.altM, headingDeg: state.headingDeg, flightPathDeg: state.flightPathDeg,
    bankDeg: actuators.bankDeg,
  };
}

/** ``flights`` with a flight reset now on top (``answer``: the reset's), and the history it leaves. */
export function withNewFlight(
  flights: FlownFlight[], aircraftType: PilotAircraftType, wind: PilotWindSetting, answer: PilotSnapshot,
): FlownFlight[] {
  const kept = flights.filter(moved).slice(0, HISTORY_LENGTH);
  return [{ number: (kept[0]?.number ?? 0) + 1, aircraftType, wind, poses: [poseOf(answer)], last: answer }, ...kept];
}

/** ``flights`` with ``answer`` at the end of flight ``number``. */
export function withAnswer(flights: FlownFlight[], number: number, answer: PilotSnapshot): FlownFlight[] {
  return flights.map((flight) =>
    flight.number === number ? { ...flight, poses: [...flight.poses, poseOf(answer)], last: answer } : flight);
}

/** The last flights that ended, newest first; ``isLive``: the newest one is on screen. */
export function flightHistory(flights: FlownFlight[], isLive: boolean): FlownFlight[] {
  return (isLive ? flights.slice(1) : flights).filter(moved).slice(0, HISTORY_LENGTH);
}

/** A flight keeps its colour while it is listed: consecutive numbers take different ones. */
export function historyColor(flight: FlownFlight): string {
  return HISTORY_COLORS[flight.number % HISTORY_COLORS.length];
}
