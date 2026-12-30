/** The wind's times and directions, as every view of it writes them. */

const DAY: Intl.DateTimeFormatOptions = { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" };

/** "18 May 2026". */
export function dayLabel(utcS: number): string {
  return new Date(utcS * 1000).toLocaleDateString("en-GB", DAY);
}

/** "HH:MM" of a time of day, s. */
export function clockText(secondsOfDay: number): string {
  const minutes = Math.floor(secondsOfDay / 60);
  return `${String(Math.floor(minutes / 60)).padStart(2, "0")}:${String(minutes % 60).padStart(2, "0")}`;
}

/** "18 May 2026, 14:05 UTC". */
export function utcCaption(utcS: number): string {
  return `${dayLabel(utcS)}, ${clockText(utcS % 86_400)} UTC`;
}

/** "270°". */
export function formatFromDeg(fromDeg: number): string {
  return `${String(Math.round(fromDeg) % 360).padStart(3, "0")}°`;
}
