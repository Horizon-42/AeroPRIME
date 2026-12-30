/**
 * chartSymbols.ts
 * ---------------
 * The chart symbols of the points of a procedure, drawn the way an instrument approach chart draws them, so that a fix
 * never looks like an aircraft (an aircraft no one controls is a round point, `aircraftPoint.ts`; a commanded one is the
 * 3D model):
 *
 *  • `faf` — the final approach fix: the Maltese cross of the FAA and ICAO approach charts.
 *  • `waypoint` — the decision altitude point (the missed approach point of an LPV approach): the four-pointed star of an
 *    RNAV waypoint.
 *  • `threshold` — a runway threshold: a bar across the runway, turned to its course.
 *
 * ONE shape for each symbol, in a 24 × 24 box centred on (12, 12): the 3D scene draws it as a billboard
 * (`chartSymbolImage`), a legend draws the same path (`CHART_SYMBOL_PATH`).
 */

export type ChartSymbol = "faf" | "waypoint" | "threshold";

/** Each symbol's SVG path in a 24 × 24 box; the threshold bar lies across the box (its course points up). */
export const CHART_SYMBOL_PATH: Record<ChartSymbol, string> = {
  faf: "M12 12 L8 1 L12 4 L16 1 Z M12 12 L23 8 L20 12 L23 16 Z M12 12 L16 23 L12 20 L8 23 Z M12 12 L1 16 L4 12 L1 8 Z",
  waypoint: "M12 1 L14.5 9.5 L23 12 L14.5 14.5 L12 23 L9.5 14.5 L1 12 L9.5 9.5 Z",
  threshold: "M2 9 H22 V15 H2 Z",
};

/** A symbol filled with ``css`` and outlined in black, as an SVG data URI for a billboard. */
export function chartSymbolImage(symbol: ChartSymbol, css: string): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">` +
    `<path d="${CHART_SYMBOL_PATH[symbol]}" fill="${css}" stroke="#000" stroke-opacity="0.75" stroke-width="1.4" ` +
    `stroke-linejoin="round"/></svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}
