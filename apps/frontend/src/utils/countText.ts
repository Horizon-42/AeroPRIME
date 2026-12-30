/** A count and its noun, the noun plural unless the count is one: "1 runway", "3 runways", "2 losses". */
export function countText(count: number, singular: string, plural = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : plural}`;
}
