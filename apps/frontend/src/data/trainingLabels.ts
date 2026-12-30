/**
 * trainingLabels.ts
 * -----------------
 * The three label switches of every Training stage's Draw box (the user, 2026-10-12; runways 2026-11-08): the AIRCRAFT
 * LABELS (what is written beside an aircraft: the attitude under the observed and the flown aircraft at the selected time,
 * the key of a traffic aircraft, the callsign of another commanded aircraft, the live executor's clock), the FAILURE LABELS
 * (what is written at an outcome: a loss of separation, where a flown path ended, the DA check) and the RUNWAY LABELS
 * (what is written at a runway and its procedure: each threshold's runway designator, the DA and FAF points). A switch
 * shows or hides the text only; the symbols, the points and the aircraft stay. A store of its own, read with `useTrainingLabels` by the scene's leaves and the panel.
 */

import { useSyncExternalStore } from "react";

export interface TrainingLabels {
  aircraft: boolean;
  failures: boolean;
  runways: boolean;
}

/** All off until switched on (the user, 2026-11-22). */
let labels: TrainingLabels = { aircraft: false, failures: false, runways: false };
const listeners = new Set<() => void>();

export function setTrainingLabels(name: keyof TrainingLabels, shown: boolean): void {
  labels = { ...labels, [name]: shown };
  listeners.forEach((listener) => listener());
}

export function useTrainingLabels(): TrainingLabels {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => labels,
  );
}
