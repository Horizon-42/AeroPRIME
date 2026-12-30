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
