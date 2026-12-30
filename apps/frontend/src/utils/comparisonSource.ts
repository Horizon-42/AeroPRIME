/**
 * comparisonSource.ts
 * -------------------
 * Where the comparison layer reads its files from: a PUBLISHED CATEGORY (a directory of `public/data`), drawn in the
 * Evaluate task. Its files: `comparison_index.json`, the CZML files the index names (their drawn packets read through
 * the backend: `data/comparisonFetch.ts`), the evaluation report.
 */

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
