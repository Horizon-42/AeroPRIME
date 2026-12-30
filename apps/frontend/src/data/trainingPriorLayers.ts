/**
 * trainingPriorLayers.ts
 * ----------------------
 * What the prior's sets draw in 3D beyond stage A's layers, and the row the panel's inspector shows: the switch of the
 * procedure's limits, a store of its own (stage A's `trainingLayers` is a closed set of
 * switches and is not changed for stage B). Read with `useTrainingPriorLayers`; the scene's leaf and the panel share it.
 */

import { useMemo, useSyncExternalStore } from "react";
import { comparedLayer, setCompareLayer, trainingCompareState, useTrainingCompare } from "./trainingCompare";

export interface TrainingPriorLayers {
  /** The procedure's limits: the region outline, the floor, the DA point and the entry point at the FAF. */
  procedure: boolean;
}

let layers: TrainingPriorLayers = { procedure: true };
const listeners = new Set<() => void>();

/** A switch set while the trajectory comparison is on sets the mode's choice (`trainingCompare`), never the user's own. */
export function setTrainingPriorLayer(name: keyof TrainingPriorLayers, shown: boolean): void {
  if (name === "procedure" && trainingCompareState().on) {
    setCompareLayer("procedure", shown);
    return;
  }
  layers = { ...layers, [name]: shown };
  listeners.forEach((listener) => listener());
}

/** The switches as drawn: during the trajectory comparison the procedure's the mode's choice. */
export function useTrainingPriorLayers(): TrainingPriorLayers {
  const own = useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => layers,
  );
  const compare = useTrainingCompare();
  return useMemo(() => (compare.on
    ? { procedure: comparedLayer(compare, "procedure", own.procedure) } : own), [own, compare]);
}
