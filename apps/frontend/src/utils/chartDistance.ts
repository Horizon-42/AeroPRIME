/**
 * chartDistance.ts
 * ----------------
 * Distances on the procedure charts (the Procedures page's plan view and vertical profile, the approach view), in
 * nautical miles or metres: ONE tick rule and ONE number format for all of them (the user, 2026-11-08).
 *
 * - Ticks step in the 1–2–5 sequence of the chosen unit (… 0.5, 1, 2, 5, 10 …), so every label is a round number, and
 *   only ticks inside the domain are drawn.
 * - A distance is NM to one decimal or whole metres (`formatDistance`); an offset from a reference point carries its
 *   sign (`formatSignedDistance`: the Procedures page's axes from the origin and the MAPt, the approach view's cross
 *   track). A value that rounds to zero reads "0.0 NM" / "0 m", never with a sign.
 */

import { METERS_PER_NM } from "./procedureGeoMath";

export type DistanceUnit = "nm" | "m";

const METRES_PER_UNIT: Record<DistanceUnit, number> = { nm: METERS_PER_NM, m: 1 };

export function distanceUnitLabel(unit: DistanceUnit): string {
  return unit === "nm" ? "NM" : "m";
}

/** The smallest step of the 1–2–5 sequence that covers ``span`` (> 0) in ``tickCount`` steps. */
function niceStep(span: number, tickCount: number): number {
  const rough = span / Math.max(tickCount, 1);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const residual = rough / magnitude;
  const nice = residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 5 ? 5 : 10;
  return nice * magnitude;
}

/** The tick step in metres for a span of ``spanM`` metres: a 1–2–5 step of ``unit``. */
export function distanceTickStepM(spanM: number, tickCount: number, unit: DistanceUnit): number {
  const metresPerUnit = METRES_PER_UNIT[unit];
  return niceStep(Math.max(spanM, metresPerUnit) / metresPerUnit, tickCount) * metresPerUnit;
}

/** Every multiple of ``step`` inside ``[min, max]`` (to the millimetre). */
export function ticksByStep(domain: { min: number; max: number }, step: number): number[] {
  const first = Math.ceil(domain.min / step);
  const last = Math.floor(domain.max / step);
  const ticks: number[] = [];
  for (let k = first; k <= last; k += 1) ticks.push(Math.round(k * step * 1000) / 1000);
  return ticks;
}

/** A distance as NM to one decimal or whole metres; a value that rounds to zero is "0.0 NM" / "0 m". */
export function formatDistance(valueM: number, unit: DistanceUnit): string {
  const shown = shownValue(valueM, unit);
  return unit === "nm" ? `${shown.toFixed(1)} NM` : `${shown.toLocaleString()} m`;
}

/** {@link formatDistance} with a "+" before a positive value; zero carries no sign. */
export function formatSignedDistance(valueM: number, unit: DistanceUnit): string {
  return `${shownValue(valueM, unit) > 0 ? "+" : ""}${formatDistance(valueM, unit)}`;
}

/** The number a label shows: NM to one decimal or whole metres, a zero always +0 (never "-0"). */
function shownValue(valueM: number, unit: DistanceUnit): number {
  const shown = unit === "nm" ? Math.round((valueM / METERS_PER_NM) * 10) / 10 : Math.round(valueM);
  return shown === 0 ? 0 : shown;
}
