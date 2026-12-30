/**
 * sampleTrajectories.ts
 * ---------------------
 * Pure helpers for "show only a random subset of trajectories" — used by both the
 * normal trajectory layer (sample flight entities) and the prediction-comparison layer
 * (sample flight groups from the comparison index, then load only the CZML files those
 * groups live in). Kept side-effect-free so the selection logic is unit-testable.
 */

import type { ComparisonGroup, ComparisonIndex } from "../data/airportData";

export type Rng = () => number;

/**
 * A seeded generator: mulberry32 started from a 32-bit FNV-1a hash of `material`. The same material gives the same
 * numbers on every visit and every machine (2026-11-04, the user: a comparison draws the same groups for the same
 * settings, as Evaluation's backend sample does with its seed 0).
 */
export function stableRng(material: string): Rng {
  let state = 0x811c9dc5;
  for (let i = 0; i < material.length; i += 1) {
    state ^= material.charCodeAt(i);
    state = Math.imul(state, 0x01000193);
  }
  state >>>= 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Pick up to `count` items uniformly at random (a partial Fisher–Yates shuffle).
 * `count <= 0` or `count >= items.length` returns a copy of all items (order preserved),
 * i.e. "no sampling — show everything". Under the same seeded `rng` a smaller count picks the first items of a larger
 * one (each step's pick does not depend on `count`).
 */
export function sampleSubset<T>(items: T[], count: number, rng: Rng = Math.random): T[] {
  if (!(count > 0) || count >= items.length) return [...items]; // 0 / NaN / >= length ⇒ all
  const pool = [...items];
  const picked: T[] = [];
  for (let i = 0; i < count; i += 1) {
    const j = i + Math.floor(rng() * (pool.length - i));
    const swap = pool[i];
    pool[i] = pool[j];
    pool[j] = swap;
    picked.push(pool[i]);
  }
  return picked;
}

export interface ComparisonSelection {
  /** The sampled groups. */
  groups: ComparisonGroup[];
  /** Distinct CZML files that must be loaded to render the sampled groups. */
  files: string[];
  /** Entity ids to reveal (everything else stays hidden). */
  shownEntityIds: Set<string>;
}

/** The comparison's sample generator: one per airport, category and runway (`null`: every runway). */
export function comparisonSampleRng(airportCode: string, categoryDir: string, runway: string | null): Rng {
  return stableRng(`${airportCode}|${categoryDir}|${runway ?? "*"}`);
}

/**
 * Filter the comparison index to the eligible (non-empty) groups for the selected runway
 * (`null` = every runway), sample `count` of them with `rng` (`comparisonSampleRng`: the same groups for the same
 * settings), and collect the CZML files + entity ids needed to render them.
 *
 * Failed-optimization groups (`status: "failed"`) are kept in the pool: they carry only a
 * dark-red `ref-` track (no opt/sim), and are sampled alongside the solved groups so the
 * failures show up in proportion to the sample count (gated by the Reference toggle).
 */
export function selectComparisonGroups(
  index: ComparisonIndex,
  selectedRunway: string | null,
  count: number,
  rng: Rng,
): ComparisonSelection {
  // A scene (an M2 run) is ONE picture of every group on one clock: no sample, and no runway filter either —
  // a group left out would leave the others' separation unexplained.
  const eligible = index.groups.filter(
    (group) =>
      group.entities.length > 0 &&
      (index.scene !== undefined || selectedRunway === null || group.runway === selectedRunway),
  );
  const groups = index.scene !== undefined ? eligible : sampleSubset(eligible, count, rng);
  const files = [...new Set(groups.map((group) => group.czml))];
  const shownEntityIds = new Set<string>();
  for (const group of groups) {
    for (const entityId of group.entities) shownEntityIds.add(entityId);
  }
  return { groups, files, shownEntityIds };
}
