/**
 * shownValue.ts
 * -------------
 * What of a published row a reader can read — the one test of the screen (the user, 2026-11-14/15: "用户能看懂吗？";
 * the display audit, AV65). Not read, so never shown:
 * - a place on disk (`isStoredPath`) — a checkpoint, a readout's directory, a file: one word with a slash and a letter,
 *   as `outputs/learning/POOLED/post/…/r48` or `step5_pool_table/rolled_truth.npz`; a ratio (`8/4`) or a pair of
 *   numbers written with spaces (`35 / 69`) is not one;
 * - a fingerprint (`isFingerprint`) — a hash prefix that identifies a file, as `4ffd4e91f5a3`: one word of eight or more
 *   hexadecimal digits with a letter and a digit among them (a plain number is not one);
 * - a code name (`isCodeName`) — an identifier of the code or an internal id, as `random_train_anchor_l1_share` or
 *   `closed_loop_v24_20261113`: lower-case words joined by underscores — as a row's name or its value;
 * - a lone letter (a stage's, as `A`).
 * A value the code wrote as a truth value reads in words, and a label carrying a fingerprint reads without it
 * (`readableValue`: `True` yes, `False` no, `custom-6d529a43` custom).
 */
export function isStoredPath(value: string): boolean {
  return /^\S*\/\S*$/.test(value) && /[A-Za-z]/.test(value);
}

export function isFingerprint(value: string): boolean {
  return /^[0-9a-f]{8,}$/i.test(value) && /[a-f]/i.test(value) && /\d/.test(value);
}

export function isCodeName(text: string): boolean {
  return /^[a-z][a-z0-9]*(_[a-z0-9]+)+$/.test(text);
}

export function isShownValue(value: string): boolean {
  return !isStoredPath(value) && !isFingerprint(value) && !isCodeName(value) && !/^[A-Z]$/.test(value);
}

/** A row is shown when both its name and its value read. */
export function isShownRow(row: { name: string; value: string }): boolean {
  return !isCodeName(row.name) && isShownValue(row.value);
}

const TRUTH_WORDS: Record<string, string> = { True: "yes", False: "no" };

export function readableValue(value: string): string {
  const [label, suffix] = [value.slice(0, value.lastIndexOf("-")), value.slice(value.lastIndexOf("-") + 1)];
  if (label && isFingerprint(suffix)) return label;
  return TRUTH_WORDS[value] ?? value;
}
