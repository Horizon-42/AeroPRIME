/**
 * trainingDeviation.ts
 * --------------------
 * How far the flown path is from the observed track, point by point, in three display steps (the user, 2026-11-09: the
 * corrections show on the path by colour). A correction is what the closed-loop reading adds to bring the flown path back
 * to the observed track; in stage A it adds most of the instructions (KRDU, Δ 2 s: 83 %, and 99 % of the flown rows have
 * one in force), so the path is coloured by what the corrections answer — the exported lateral distance from the observed
 * track (`TrainingClosedLoop.lateralM`, one per Δ row) — not by whether one is in force.
 *
 * Only the closed-loop reading's path is coloured so: a model's own sentence (a sample of the base model, a round) has no
 * corrections, and its path is its kind's colour throughout, as its aircraft is (the user, 2026-11-14).
 *
 * The steps are a picture, not a check: no judge reads them. Their edges are round numbers near the 90th and 99th
 * percentiles of the distance on KRDU's stage A set (closed_loop_v19, Δ 2 s, 40 flights: 26 m and 62 m).
 */

import type { TrainingClosedLoop, TrainingFlight } from "./trainingSample";
import { flownSentenceKind } from "./trainingSentenceKind";

/** The edges of the steps (m): within the first, close to the observed track; beyond the second, far from it. */
export const TRAINING_DEVIATION_EDGES_M = [25, 60] as const;

/** 0 close to the observed track, 1 between the edges, 2 beyond the second. */
export type TrainingDeviationStep = 0 | 1 | 2;

/** The step of each point of ``flight``'s flown path ``closed``: the lateral distance of the Δ row the point is in (row i
 *  holds from ``startS + i Δ`` to the next row; a point past the last row takes the last row's), null where the observed
 *  path has ended. A segment of the drawn line takes its first point's step, so the last point's colours nothing.
 *  Null for a model's sentence: its path is not coloured by distance (module docstring). */
export function flownDeviationSteps(flight: TrainingFlight, closed: TrainingClosedLoop): Array<TrainingDeviationStep | null> | null {
  if (flownSentenceKind(flight) !== "closedLoop") return null;
  const last = closed.lateralM.length - 1;
  return closed.flown.tS.map((tS) => {
    const row = Math.min(Math.max(Math.floor((tS - closed.startS) / closed.rowIntervalS + 1e-9), 0), last);
    const lateral = closed.lateralM[row];
    if (lateral === null) return null;
    const distance = Math.abs(lateral);
    return distance <= TRAINING_DEVIATION_EDGES_M[0] ? 0 : distance <= TRAINING_DEVIATION_EDGES_M[1] ? 1 : 2;
  });
}
