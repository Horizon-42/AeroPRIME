/**
 * The wind layer's stores, each a store of its own, not a context: what they hold moves with a flight's time and only
 * the wind scene and its panel read it (frontend AV29).
 *
 * - Fly's wind (`publishFlyWind`): the Fly panel's wind setting and the flight's time; null while it is not known;
 * - Solve's scene time (`publishSolveSceneTime`): the airport and the takeover time of the scene the Solve panel shows;
 * - the wind shown (`publishWindShown`): what the wind scene draws, for the wind panel in the right column.
 */

import { useSyncExternalStore } from "react";
import type { Wind, WindProfile } from "./windData";

/** One value with its listeners; ``publish`` notifies only on a change of the value's JSON. */
function valueStore<T>(initial: T) {
  let value = initial;
  const listeners = new Set<() => void>();
  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => { listeners.delete(listener); };
  };
  return {
    publish(next: T): void {
      if (JSON.stringify(next) === JSON.stringify(value)) return;
      value = next;
      for (const listener of listeners) listener();
    },
    use(): T {
      return useSyncExternalStore(subscribe, () => value);
    },
  };
}

/** What the Fly view's flight is in: no wind; one wind everywhere; the airport's recorded wind at ``utcS``. */
export type FlyShownWind =
  | { kind: "none" }
  | { kind: "uniform"; wind: Wind }
  | { kind: "field"; airport: string; utcS: number };

const flyWind = valueStore<FlyShownWind | null>(null);
export const publishFlyWind = flyWind.publish;
export const useFlyShownWind = flyWind.use;

/** The scene the Solve panel shows: its airport and the time the model or the optimizer takes over (UTC s). */
export interface SolveSceneTime {
  airport: string;
  t0Utc: number;
}

const solveScene = valueStore<SolveSceneTime | null>(null);
export const publishSolveSceneTime = solveScene.publish;
export const useSolveSceneTime = solveScene.use;

/** What the wind panel says beside the drawn profile. */
export interface WindShown {
  profile: WindProfile | null;
  /** The time or the kind of wind shown ("18 May 2026, 14:05 UTC", "Set wind", "No wind"). */
  caption: string;
  /** Why nothing is drawn, when nothing is. */
  note: string | null;
  /** The profile is the airport's recorded wind field (not a set wind): the panel names its source. */
  recorded: boolean;
}

const windShown = valueStore<WindShown | null>(null);
export const publishWindShown = windShown.publish;
export const useWindShown = windShown.use;
