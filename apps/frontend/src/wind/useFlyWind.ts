/**
 * useFlyWind.ts
 * -------------
 * Fly's wind: the wind the next flight starts in, as the Wind card sets it and the panel flies it.
 *
 * "No wind" is the page's wind switch off (`AppContext.windOn`, frontend AV77); on, it is the wind the pilot chose last (a
 * recorded wind until one is chosen). A recorded wind starts at noon UTC of the airport's first recorded day until a time
 * is picked. At an airport with no recorded wind "Recorded" flies the card's set wind (the card's note says so); while its
 * days are not known — asked for, or the request failed — it is no wind at all yet (``setting`` null): nothing starts.
 */

import { useEffect, useMemo, useState } from "react";
import { useApp } from "../context/AppContext";
import type { PilotWindSetting } from "../pilot/pilotClient";
import { fetchWindDays, NoRecordedWind, windOf, windTimeBucket } from "./windData";
import { publishFlyWind } from "./windStores";

export type PilotWindKind = PilotWindSetting["kind"];
export interface UniformWind { fromDeg: number; speedMps: number }

/** The days with a recorded wind at the airport (none: no recorded wind there). */
export type WindDays = { status: "loading" } | { status: "ready"; days: number[] } | { status: "failed"; problem: string };

/** A recorded flight starts at noon UTC of the day chosen until a time is set. */
export const DEFAULT_START_OF_DAY_S = 12 * 3600;
/** The wind a "Set" wind opens with: a westerly of 10 m/s. */
const DEFAULT_UNIFORM_WIND: UniformWind = { fromDeg: 270, speedMps: 10 };

const LOADING: WindDays = { status: "loading" };

/** ``airport``'s days, asked for again with each ``attempt``; loading while no airport is open yet (""). */
function useWindDays(airport: string, attempt: number): WindDays {
  const asked = `${airport}|${attempt}`;
  const [answer, setAnswer] = useState<{ asked: string; days: WindDays } | null>(null);
  useEffect(() => {
    if (airport === "") return undefined;
    let cancelled = false;
    const answered = (days: WindDays) => {
      if (!cancelled) setAnswer({ asked, days });
    };
    fetchWindDays(airport).then(
      (days) => answered({ status: "ready", days }),
      (error: unknown) => answered(error instanceof NoRecordedWind
        ? { status: "ready", days: [] }
        : { status: "failed", problem: error instanceof Error ? error.message : String(error) }),
    );
    return () => {
      cancelled = true;
    };
  }, [airport, asked]);
  return answer?.asked === asked ? answer.days : LOADING;
}

export interface FlyWind {
  /** The wind the next flight starts in; null while it is not known. */
  setting: PilotWindSetting | null;
  /** The wind the card shows as chosen. */
  kind: PilotWindKind;
  uniform: UniformWind;
  /** The start of the recorded wind; null while no day is known. */
  startUtcS: number | null;
  days: WindDays;
  choose: (kind: PilotWindKind) => void;
  setUniform: (uniform: UniformWind) => void;
  setStart: (startUtcS: number) => void;
  retryDays: () => void;
}

export function useFlyWind(airport: string): FlyWind {
  const { windOn, setWindOn } = useApp();
  const [chosen, setChosen] = useState<Exclude<PilotWindKind, "none">>("field");
  const [uniform, setUniform] = useState(DEFAULT_UNIFORM_WIND);
  const [attempt, setAttempt] = useState(0);
  const days = useWindDays(airport, attempt);
  // the start the pilot picked among these days; those of another airport (or asked for again) open on their first day
  const [picked, setPicked] = useState<{ days: WindDays; startUtcS: number } | null>(null);
  const firstStart = days.status === "ready" && days.days.length > 0 ? days.days[0] + DEFAULT_START_OF_DAY_S : null;
  const startUtcS = picked?.days === days ? picked.startUtcS : firstStart;
  const noField = days.status === "ready" && days.days.length === 0;

  const setting: PilotWindSetting | null = useMemo(() => {
    if (!windOn) return { kind: "none" };
    if (chosen === "uniform" || noField) return { kind: "uniform", ...uniform };
    return startUtcS === null ? null : { kind: "field", airport, startUtcS };
  }, [windOn, chosen, noField, uniform, airport, startUtcS]);

  return {
    setting,
    kind: setting?.kind ?? chosen,
    uniform,
    startUtcS,
    days,
    choose: (kind) => {
      setWindOn(kind !== "none");
      if (kind !== "none") setChosen(kind);
    },
    setUniform,
    setStart: (start) => setPicked({ days, startUtcS: start }),
    retryDays: () => setAttempt((current) => current + 1),
  };
}

/** Publishes the wind Fly is in for the wind layer (`windStores.useFlyShownWind`): a recorded one at ``utcS``, or at its
 *  start (null), a minute at a time. */
export function usePublishFlyWind(wind: PilotWindSetting | null, utcS: number | null): void {
  useEffect(() => {
    if (wind === null || wind.kind === "none") publishFlyWind(wind);
    else if (wind.kind === "uniform") publishFlyWind({ kind: "uniform", wind: windOf(wind.fromDeg, wind.speedMps) });
    else publishFlyWind({ kind: "field", airport: wind.airport, utcS: windTimeBucket(utcS ?? wind.startUtcS) });
  }, [wind, utcS]);
}
