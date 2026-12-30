/**
 * trainingCompare.ts
 * ------------------
 * Learning's TRAJECTORY COMPARISON (the user, 2026-11-15): where the item on screen has more than one flown sentence — the
 * closed loop at each Δ (Labelled sets), the closed loop and each sample (Base Model), each round of the commanded aircraft
 * (Single Command, All Commanded) — the sentence bar's "Compare" switch, right of its tabs, draws every one of them in 3D
 * in its own colour (`trainingSentenceKind.flownOutputs`: the tab's), the one the bar shows thicker. While it is on, the
 * instructions' envelopes and the procedure's limits are hidden by default; their switches still turn them on, and
 * leaving the mode gives back the user's own choices (this store keeps the mode's choices apart: the switches' stores
 * read through `comparedLayer`). The sentence bar still shows the selected sentence only.
 */

import { useSyncExternalStore } from "react";

/** The switches the mode hides when it starts: what is not a trajectory. */
export const COMPARE_HIDDEN_LAYERS = ["headingBands", "vertical", "candidates", "procedure", "loss"] as const;
export type CompareHiddenLayer = typeof COMPARE_HIDDEN_LAYERS[number];

export interface TrainingCompareState {
  on: boolean;
  /** The mode's own choice of each switch it hides (all off when the mode starts). */
  layers: Record<CompareHiddenLayer, boolean>;
}

const OFF: Record<CompareHiddenLayer, boolean> = { headingBands: false, vertical: false, candidates: false, procedure: false, loss: false };
let state: TrainingCompareState = { on: false, layers: OFF };
const listeners = new Set<() => void>();

function publish(next: TrainingCompareState): void {
  state = next;
  listeners.forEach((listener) => listener());
}

/** Start or leave the mode; each start hides the envelopes again. */
export function setTrainingCompare(on: boolean): void {
  publish({ on, layers: OFF });
}

export function setCompareLayer(name: CompareHiddenLayer, shown: boolean): void {
  publish({ ...state, layers: { ...state.layers, [name]: shown } });
}

export function trainingCompareState(): TrainingCompareState {
  return state;
}

export function useTrainingCompare(): TrainingCompareState {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => state,
  );
}

/** A switch as drawn: the mode's choice while it is on, else the user's ``own``. */
export function comparedLayer(compare: TrainingCompareState, name: CompareHiddenLayer, own: boolean): boolean {
  return compare.on ? compare.layers[name] : own;
}
