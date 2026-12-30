/**
 * comparisonFetch.ts
 * ------------------
 * What the comparison overlay downloads, at the size it draws (2026-11-04: KRDU's `runway` category took about 63 s on
 * the user's network — 155 MB of result CZML for a sample of 200 groups, and its 5.9 MB index downloaded four times).
 *
 *   • `fetchComparisonIndex`: a category's `comparison_index.json`, fetched and parsed ONCE for every reader of it (the
 *     layer, the legend, the flight list's data, the summary) — the same promise, the same object; read-only. The last
 *     `INDEXES_KEPT` are kept for the page's life: a category published again while the page is open is read after a reload.
 *   • `fetchComparisonPackets`: of one result CZML, the document packet and the packets of the entity ids asked for, from
 *     the backend (`POST /comparison/packets`, `apps/aeroviz_backend/comparison_packets.py`) — never the whole static file.
 */

import { AEROVIZ_BACKEND_URL } from "../pilot/pilotClient";
import { fetchJson, fetchJsonWith } from "../utils/fetchJson";
import type { ComparisonSource } from "../utils/comparisonSource";
import { airportComparisonIndexUrl } from "./airportData";

/** The backend's route; a MIRROR pinned by `apps/aeroviz_backend/tests/test_comparison_packets.py`. */
export const COMPARISON_PACKETS_PATH = "/comparison/packets";

/** Indexes kept parsed: a page shows one category at a time; a few more let it go back without a download. */
const INDEXES_KEPT = 4;
const indexes = new Map<string, Promise<unknown>>();

export function fetchComparisonIndex(airportCode: string, categoryDir: string): Promise<unknown> {
  const url = airportComparisonIndexUrl(airportCode, categoryDir);
  const kept = indexes.get(url);
  if (kept !== undefined) {
    indexes.delete(url);                          // the most recent last
    indexes.set(url, kept);
    return kept;
  }
  const fetched = fetchJson<unknown>(url);
  indexes.set(url, fetched);
  fetched.catch(() => {
    if (indexes.get(url) === fetched) indexes.delete(url);   // a failure is asked again next time
  });
  while (indexes.size > INDEXES_KEPT) indexes.delete(indexes.keys().next().value!);
  return fetched;
}

/** Forget the indexes read (tests). */
export function forgetComparisonIndexes(): void {
  indexes.clear();
}

export function fetchComparisonPackets(
  source: ComparisonSource,
  file: string,
  ids: readonly string[],
  signal: AbortSignal,
): Promise<unknown[]> {
  return fetchJsonWith<unknown[]>(`${AEROVIZ_BACKEND_URL.replace(/\/+$/, "")}${COMPARISON_PACKETS_PATH}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ airport: source.airportCode, category: source.categoryDir, file, ids }),
    signal,
  });
}
