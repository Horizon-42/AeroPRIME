/**
 * useLiveFlight.ts
 * ----------------
 * Fly's live flight: the page's flights (`flownFlights.ts`, the newest first), whether the newest one's session with the
 * backend stands, and the steps that fly it on. Everything else about it is read from these two — its state is the newest
 * flight's last answer, its phase the session and that answer:
 *
 * - `none`        no session (never started, or ended);
 * - `atStart`     reset, not flown yet;
 * - `leftAtStart` the same, but the wind set now is another than it was reset in: the wind is an input of the flight, like
 *                 the start's state, so it is no live flight any more — as after End, its start marked — unless that wind
 *                 is set again. A flight on its way keeps its wind (`awaitsReset`);
 * - `flying`, `paused` on its way.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { PilotAircraftPose } from "../hooks/usePilotAircraft";
import { LiveClock } from "../utils/liveClock";
import {
  resetPilotSimulation,
  stepPilotSimulation,
  type PilotCommand,
  type PilotResetState,
  type PilotSnapshot,
  type PilotWindSetting,
} from "./pilotClient";
import { flightHistory, withAnswer, withNewFlight, type FlownFlight } from "./flownFlights";

/** How often the page looks whether a step is due (`LiveClock.stepS`, ms). */
const STEP_POLL_MS = 40;

export type LivePhase = "none" | "atStart" | "leftAtStart" | "flying" | "paused";

/** The inputs of the flight: the commands and the integrator's step its steps are flown with, the wind set now (null while
 *  it is not known); ``onStep``: a step was answered, or why it was not (the flight is then held). */
export interface LiveFlightInputs {
  controls: PilotCommand;
  integratorDtS: number;
  wind: PilotWindSetting | null;
  onStep: (error: unknown) => void;
}

export interface LiveFlight {
  phase: LivePhase;
  /** The live flight is on screen: reset, flying or paused. */
  isLive: boolean;
  isOnTheWay: boolean;
  /** The flight is on its way in another wind than the one set now. */
  awaitsReset: boolean;
  /** The live flight's newest answer and its poses; null when there is none (`isLive` false). */
  snapshot: PilotSnapshot | null;
  poses: PilotAircraftPose[];
  /** The wind the live flight is in. */
  wind: PilotWindSetting | null;
  /** The last flights that ended, newest first. */
  history: FlownFlight[];
  clock: LiveClock;
  /** Resets the backend to ``state``: a new flight, held at its start. */
  begin: (state: PilotResetState, controls: PilotCommand, wind: PilotWindSetting) => Promise<void>;
  fly: () => void;
  hold: () => void;
  end: () => void;
  /** Forgets every flight. */
  clear: () => void;
}

const NO_POSES: PilotAircraftPose[] = [];

export function useLiveFlight({ controls, integratorDtS, wind, onStep }: LiveFlightInputs): LiveFlight {
  const [flights, setFlights] = useState<FlownFlight[]>([]);
  const [session, setSession] = useState<"none" | "held" | "flying">("none");
  const hold = useCallback(() => setSession((current) => (current === "flying" ? "held" : current)), []);
  // the instant the live flight is drawn at
  const [clock] = useState(() => new LiveClock());

  const newest: FlownFlight | null = session === "none" ? null : flights[0];
  const isOnTheWay = newest !== null && (session === "flying" || newest.last.elapsedS > 0);
  const windDiffers = newest !== null && wind !== null && JSON.stringify(newest.wind) !== JSON.stringify(wind);
  const phase: LivePhase = newest === null ? "none"
    : isOnTheWay ? (session === "flying" ? "flying" : "paused")
    : windDiffers ? "leftAtStart" : "atStart";
  const live = phase === "leftAtStart" ? null : newest;
  const isLive = live !== null;
  const history = useMemo(() => flightHistory(flights, isLive), [flights, isLive]);

  // a pause holds the drawn instant where it is (the answers ahead of it stay, drawn on the resume)
  const isFlying = session === "flying";
  useEffect(() => {
    if (isFlying) clock.release(performance.now());
    else clock.hold(performance.now());
  }, [isFlying, clock]);

  // what the step loop reads: the newest answer (set with the answer, before the render) and the panel's inputs
  const lastRef = useRef<PilotSnapshot | null>(null);
  lastRef.current = newest?.last ?? null;
  const inputsRef = useRef({ controls, integratorDtS, onStep });
  inputsRef.current = { controls, integratorDtS, onStep };
  const stepInFlightRef = useRef(false);
  const flightNumber = newest?.number ?? null;
  useEffect(() => {
    if (flightNumber === null || !isFlying) return undefined;

    let cancelled = false;
    // a step is asked whenever the newest answer is too little ahead of the drawn instant (`utils/liveClock.ts`): the
    // flight is flown at real time, one request at a time
    const tick = () => {
      const last = lastRef.current;
      if (stepInFlightRef.current || last === null) return;
      const sentMs = performance.now();
      const dtS = clock.stepS(sentMs, last.elapsedS);
      if (dtS === null) return;
      stepInFlightRef.current = true;

      void stepPilotSimulation(inputsRef.current.controls, dtS, inputsRef.current.integratorDtS)
        .then((answer) => {
          if (cancelled) return;
          clock.answered((performance.now() - sentMs) / 1000);
          lastRef.current = answer;
          setFlights((current) => withAnswer(current, flightNumber, answer));
          inputsRef.current.onStep(null);
        })
        .catch((error: unknown) => {
          if (cancelled) return;
          hold();
          inputsRef.current.onStep(error);
        })
        .finally(() => {
          stepInFlightRef.current = false;
        });
    };

    tick();
    const interval = window.setInterval(tick, STEP_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [flightNumber, isFlying, clock, hold]);

  const begin = useCallback(async (state: PilotResetState, command: PilotCommand, flownWind: PilotWindSetting) => {
    const answer = await resetPilotSimulation(state, command, flownWind);
    setFlights((current) => withNewFlight(current, state.aircraftType, flownWind, answer));
    clock.restart();
    setSession("held");
  }, [clock]);
  const fly = useCallback(() => setSession("flying"), []);
  const end = useCallback(() => setSession("none"), []);
  const clear = useCallback(() => {
    setSession("none");
    setFlights([]);
  }, []);

  return {
    phase, isLive, isOnTheWay, awaitsReset: windDiffers && isOnTheWay, snapshot: live?.last ?? null, poses: live?.poses ?? NO_POSES,
    wind: live?.wind ?? null, history, clock, begin, fly, hold, end, clear,
  };
}
