/**
 * trackSampling.ts
 * ----------------
 * Where an instant falls on a track's ascending time axis, and a value there — the ONE lookup every drawn track, readout
 * and chart cursor of the viewer uses (an aircraft's pose `data/aircraftPose.ts`, Training's rows and live executor,
 * Fly's playback readouts and comparison deltas, Solve's tracks).
 *
 * `bracketAt` places the instant: before the first point, after the last, or between two points (the earlier one's index
 * and the fraction of the way to the next). What an instant outside the track reads is the caller's rule, named here once:
 *
 *   • `clampedBracket` — a READOUT (a row, a chart value, a state read out): the nearest end;
 *   • `drawnBracket`   — an aircraft DRAWN on its track: nothing before its first point; after its last it stays there
 *                        (it is parked where it ended; the user, 2026-11-03).
 *
 * Every value between two points is linear (`lerpAt`), a heading the shorter way round (`lerpAngleAt`) — a control held
 * over a step is drawn linear between its points too (the user, 2026-11-03).
 */

import { wrapDegrees360 } from "./procedureGeoMath";

/** An instant between two points of a track: the earlier point's index and the fraction of the way to the next (0 at a
 *  point; the last point: its own index, fraction 0). */
export interface Bracket {
  index: number;
  fraction: number;
}

export type Placement = Bracket | "before" | "after";

/** Where ``t`` falls on the ascending times ``timeAt(0 … count − 1)`` (``count`` ≥ 1): the times are read by index, so a
 *  track kept as rows of objects needs no copy of its times. */
export function bracketBy(count: number, timeAt: (index: number) => number, t: number): Placement {
  if (count < 1) throw new Error("a track to place an instant on has one point at least");
  const last = count - 1;
  if (t < timeAt(0)) return "before";
  if (t > timeAt(last)) return "after";
  if (t === timeAt(last)) return { index: last, fraction: 0 };
  // timeAt(low) ≤ t < timeAt(high) holds throughout, so the last interval's length is never 0
  let low = 0;
  let high = last;
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (timeAt(mid) <= t) low = mid;
    else high = mid;
  }
  return { index: low, fraction: (t - timeAt(low)) / (timeAt(high) - timeAt(low)) };
}

/** Where ``t`` falls on the ascending ``times`` (one point at least). */
export function bracketAt(times: ArrayLike<number>, t: number): Placement {
  return bracketBy(times.length, (index) => times[index], t);
}

/** A readout's rule: an instant outside the track reads its nearest end. */
export function clampedBracket(placement: Placement, count: number): Bracket {
  if (placement === "before") return { index: 0, fraction: 0 };
  if (placement === "after") return { index: count - 1, fraction: 0 };
  return placement;
}

/** A drawn aircraft's rule: nothing before its first point (null); after its last, parked there. */
export function drawnBracket(placement: Placement, count: number): Bracket | null {
  if (placement === "before") return null;
  if (placement === "after") return { index: count - 1, fraction: 0 };
  return placement;
}

/** ``a`` to ``b``, the fraction ``f`` of the way. */
export function mix(a: number, b: number, f: number): number {
  return a + f * (b - a);
}

/** Heading ``a`` to heading ``b`` (degrees) the shorter way round, the fraction ``f`` of the way, in [0, 360). */
export function mixAngleDeg(a: number, b: number, f: number): number {
  const turn = ((b - a + 540) % 360) - 180;
  return wrapDegrees360(a + f * turn);
}

/** ``values`` at ``at``, linear between its two points. */
export function lerpAt(values: ArrayLike<number>, at: Bracket): number {
  return at.fraction === 0 ? values[at.index] : mix(values[at.index], values[at.index + 1], at.fraction);
}

/** Headings ``valuesDeg`` at ``at``, the shorter way round between its two points, in [0, 360). */
export function lerpAngleAt(valuesDeg: ArrayLike<number>, at: Bracket): number {
  return at.fraction === 0 ? wrapDegrees360(valuesDeg[at.index])
    : mixAngleDeg(valuesDeg[at.index], valuesDeg[at.index + 1], at.fraction);
}

/** A track's places and heights: plan metres and height. */
export interface PlanLine {
  eM: number[];
  nM: number[];
  altitudeMslM: number[];
}

/** The largest distance of ``track``'s points from ``line`` on the ground, and their largest height
 *  difference from it there — in place, not in time: a track that flies the same path later is on it. The line runs on by
 *  one more last step: its rows may be coarser than the track's, whose end then lies past it. */
export function farthestFromLine(track: PlanLine, line: PlanLine): { horizontalM: number; verticalM: number } {
  const runOn = (values: number[]) => [...values, 2 * values[values.length - 1] - values[Math.max(values.length - 2, 0)]];
  const [e, n, h] = [runOn(line.eM), runOn(line.nM), runOn(line.altitudeMslM)];
  let horizontalM = 0;
  let verticalM = 0;
  track.eM.forEach((pointE, k) => {
    let nearest = Infinity;
    let height = 0;
    for (let i = 0; i + 1 < e.length; i += 1) {
      const [de, dn] = [e[i + 1] - e[i], n[i + 1] - n[i]];
      const [fromE, fromN] = [pointE - e[i], track.nM[k] - n[i]];
      const length2 = de * de + dn * dn;
      const along = length2 === 0 ? 0 : Math.min(Math.max((fromE * de + fromN * dn) / length2, 0), 1);
      const distance = Math.hypot(fromE - along * de, fromN - along * dn);
      if (distance < nearest) {
        nearest = distance;
        height = mix(h[i], h[i + 1], along);
      }
    }
    horizontalM = Math.max(horizontalM, nearest);
    verticalM = Math.max(verticalM, Math.abs(track.altitudeMslM[k] - height));
  });
  return { horizontalM, verticalM };
}
