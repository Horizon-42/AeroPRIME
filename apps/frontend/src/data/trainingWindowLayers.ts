/**
 * trainingWindowLayers.ts
 * -----------------------
 * What the window sets of stages C and D draw in 3D beyond stage A's layers: the switches of the other aircraft (one switch
 * for their tracks and where each is at the cursor, the user 2026-10-12), the loss of separation
 * and (D) the tracks of its other commanded aircraft — a store of their own (stage A's and stage B's switches are not changed for stage C). Read with
 * `useTrainingWindowLayers`; the scene's leaf and the panel share it. Beside it, the commanded aircraft last clicked in the
 * scene (`pickTrainingWindowAircraft`), which the session selects (frontend §5.2).
 */

import { useMemo, useSyncExternalStore } from "react";
import { comparedLayer, setCompareLayer, trainingCompareState, useTrainingCompare } from "./trainingCompare";

export interface TrainingWindowLayers {
  /** The other aircraft: each one's track over the window, thin, and where its record has it at the cursor's time. */
  traffic: boolean;
  /** The loss of separation that ended the round on screen: the two aircraft at that time, joined. */
  loss: boolean;
  /** Stage D: the flown tracks of the window's other commanded aircraft in the round (never their points). */
  otherCommanded: boolean;
  /** The procedure's limits of every candidate runway: the region outline, the floor, the DA and FAF points. */
  procedure: boolean;
}

let layers: TrainingWindowLayers = {
  traffic: true, loss: true, otherCommanded: true, procedure: true,
};
const listeners = new Set<() => void>();

/** A switch the trajectory comparison hides, set while it is on, sets the mode's choice (`trainingCompare`). */
export function setTrainingWindowLayer(name: keyof TrainingWindowLayers, shown: boolean): void {
  if ((name === "procedure" || name === "loss") && trainingCompareState().on) {
    setCompareLayer(name, shown);
    return;
  }
  layers = { ...layers, [name]: shown };
  listeners.forEach((listener) => listener());
}

/** The switches as drawn: during the trajectory comparison the procedure's and the loss's the mode's choice. */
export function useTrainingWindowLayers(): TrainingWindowLayers {
  const own = useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => layers,
  );
  const compare = useTrainingCompare();
  return useMemo(() => (compare.on ? {
    ...own, procedure: comparedLayer(compare, "procedure", own.procedure), loss: comparedLayer(compare, "loss", own.loss),
  } : own), [own, compare]);
}

/** A commanded aircraft clicked in the scene: its dataset id, and a count so that the same aircraft clicked again is a new
 *  pick. */
export interface TrainingWindowPick {
  datasetId: string;
  count: number;
}

let pick: TrainingWindowPick | null = null;
const pickListeners = new Set<() => void>();

export function pickTrainingWindowAircraft(datasetId: string): void {
  pick = { datasetId, count: (pick?.count ?? 0) + 1 };
  pickListeners.forEach((listener) => listener());
}

export function useTrainingWindowPick(): TrainingWindowPick | null {
  return useSyncExternalStore(
    (listener) => {
      pickListeners.add(listener);
      return () => pickListeners.delete(listener);
    },
    () => pick,
  );
}
