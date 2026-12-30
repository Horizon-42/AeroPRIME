/**
 * comparisonSource.ts
 * -------------------
 * Where the comparison layer reads its files from: a PUBLISHED CATEGORY (a directory of `public/data`), drawn in the
 * Evaluate task. Its files: `comparison_index.json`, the CZML files the index names (their drawn packets read through
 * the backend: `data/comparisonFetch.ts`), the evaluation report.
 */

import type { ComparisonIndex } from "../data/airportData";
import type { WorkbenchMode } from "../context/AppContext";

export interface ComparisonSource {
  airportCode: string;
  categoryDir: string;
}

/** One string per source: a change of it reloads the layer; it also names the layer's Cesium data sources. */
export function comparisonSourceKey(source: ComparisonSource): string {
  return source.categoryDir;
}

export interface ComparisonSourceInputs {
  mode: WorkbenchMode;
  trajectoryComparison: boolean;
  trajectoryComparisonCategory: string | null;
  activeAirportCode: string;
}

/** The source the layer draws, or null when it draws nothing: the selected category, in Evaluate, while the comparison
 * is on. */
export function comparisonSourceOf(inputs: ComparisonSourceInputs): ComparisonSource | null {
  const { mode, activeAirportCode } = inputs;
  if (!activeAirportCode) return null;
  if (mode === "evaluation" && inputs.trajectoryComparison && inputs.trajectoryComparisonCategory) {
    return { airportCode: activeAirportCode, categoryDir: inputs.trajectoryComparisonCategory };
  }
  return null;
}

/** M1 windows, drawn ONE at a time: an index of traffic windows (a `traffic` group), not a scene. */
export function isWindowIndex(index: ComparisonIndex): boolean {
  return index.scene === undefined && index.groups.some((group) => group.traffic !== undefined);
}

/**
 * The window a selection asks for: the selected flight's group, or null when the selection is none or none of the groups.
 * Only a group key changes the window drawn — a cleared selection (Reset view) leaves it as it is; the first group is the
 * window drawn until a selection asks for another.
 */
export function requestedWindow(groupKeys: readonly string[], selectedFlightId: string | null): string | null {
  return selectedFlightId !== null && groupKeys.includes(selectedFlightId) ? selectedFlightId : null;
}
