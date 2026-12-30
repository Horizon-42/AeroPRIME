/**
 * flightKey.ts
 * ------------
 * A flight's callsign from its key, for a label (display audit DA6: a flight is named by its callsign, never its key).
 * A key is the harvest's `flight_key`, ``<callsign>_<runway>_<icao24>_<landing time>`` (root CLAUDE.md: the callsign
 * alone is no identity); a traffic window prefixes it with the airport, ``KSTL:<flight_key>``.
 */

export function callsignOfKey(key: string): string {
  return key.slice(key.indexOf(":") + 1).split("_")[0];
}

const LANDING_TIME = /_(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/;

/** The landing time (UTC s) a flight key ends in, or null for a key without one (not a recorded flight's). */
export function landingUtcSOfKey(key: string): number | null {
  const m = LANDING_TIME.exec(key);
  if (!m) return null;
  const [, y, mo, d, h, mi, s] = m.map(Number);
  return Date.UTC(y, mo - 1, d, h, mi, s) / 1000;
}
