/**
 * trainingSetNames.ts
 * -------------------
 * What the Learning view calls a set and the runs it was made from (the user, 2026-11-14: a set's name on screen is
 * read from its data; its ID only in the bar's notes and the details page — display audit Q1, frontend AV65).
 *
 * A set's name is the one its exporter gave it (`--name`, the user 2026-11-14: the set says what it is; the exporter
 * refuses a name already in its index). A set written before names is named from its data, as follows.
 *
 * A run is named by its directory under its lane's root, the date of each part left out (`runName`). A set is named by
 * what tells the sets of its kind apart: a labelled set by its instruction language and days, a base model's by the
 * model and days, a window set by its rounds, how its windows were chosen and days. Two sets of a kind with the same
 * name are told apart by the run they were made from (`setNames`).
 */

import type { Reader } from "./trainingReader";
import type { TrainingPriorSetEntry } from "./trainingPriorSample";
import type { TrainingSetEntry } from "./trainingSample";
import type { MaskSetting, ProcedureMask, TrainingWindowSetEntry } from "./trainingWindowSample";

/** A directory by its name. */
export function directoryName(path: string): string {
  return path.split("/").pop()!;
}

/** A run by its last ``parts`` directories, without the date (`_YYYYMMDD`) each was named with. */
export function runName(path: string, parts = 1): string {
  return path.split("/").slice(-parts).map((part) => part.replace(/_\d{8}$/, "")).join("/");
}

/** A run of the base model's lane by every directory under ``prior/``, each without its date: a base model (the run,
 *  its fold or configuration, its seed or airport, e.g. ``prior_b21/C_full_s1337/KSTL``) or a readout of one. */
export function priorRunName(path: string): string {
  return runName(path, path.split("/prior/").pop()!.split("/").length);
}

/** A set's name and what tells it apart from a set of its kind with the same name. */
export interface SetName {
  name: string;
  apart: string;
}

const days = (split: string): string => `${split} days`;

export function labelledSetName(entry: TrainingSetEntry): SetName {
  return { name: `Instructions ${runName(entry.source.instructions)} · ${days(Object.keys(entry.cohort.splits).join(" + "))}`,
    apart: `executor ${runName(entry.source.executor)}` };
}

export function priorSetName(entry: TrainingPriorSetEntry): SetName {
  return { name: `${priorRunName(entry.model.prior)} · ${days(entry.cohort.split)}`,
    apart: `readout ${priorRunName(entry.source.readout)}` };
}

/** Which procedure masks each setting of the procedure group of a set before the contracts kept: the final's, every
 *  leg's, none. */
const PROCEDURE_MASK_NAME: Record<ProcedureMask, string> = {
  final: "final-approach masks",
  full: "full-procedure masks",
  off: "no procedure masks",
};

/** The masks in words: a contract by its name; groups by the procedure's, then each group that is off. */
function masksName(masks: MaskSetting): string {
  if (typeof masks === "string") return `${masks} masks`;
  const off = ([["general", masks.general], ["go-around", masks.goAround], ["separation", masks.separation]] as const)
    .filter(([, on]) => !on).map(([name]) => `no ${name} masks`);
  return [PROCEDURE_MASK_NAME[masks.procedure], ...off].join(" · ");
}

function sameMasks(a: MaskSetting, b: MaskSetting): boolean {
  if (typeof a === "string" || typeof b === "string") return a === b;
  return a.procedure === b.procedure && a.general === b.general && a.goAround === b.goAround
    && a.separation === b.separation;
}

export function windowSetName(entry: TrainingWindowSetEntry): SetName {
  const rounds = entry.model.rounds.filter((round) => round !== "start");
  const said = rounds.length === 0 ? "Start" : `${rounds.length === 1 ? "Round" : "Rounds"} ${rounds.join(", ")}`;
  // the models spoke under other masks than they trained under: the set says so (two exports of one round differ there)
  const masks = entry.model.masks;
  const spoken = masks !== undefined && !sameMasks(masks.spoken, masks.trained) ? ` · ${masksName(masks.spoken)}` : "";
  return { name: `${said} · ${entry.cohort.form} windows · ${days(entry.cohort.split)}${spoken}`,
    apart: runName(entry.model.campaign) };
}

/** An index entry's ``name``: a new field only the view draws, absent in a set written before it (root CLAUDE.md) —
 *  undefined then; else a non-empty string. */
export function readSetName(entry: Reader): string | undefined {
  return entry.raw("name") === undefined ? undefined : entry.string("name");
}

/** Each set's name by its ID: the name its exporter gave it, else ``nameOf``'s; and what tells it apart where another
 *  set of the list has that name. */
export function setNames<T extends { id: string; name: string | undefined }>(entries: readonly T[],
  nameOf: (entry: T) => SetName): Map<string, string> {
  const named = entries.map((entry) => ({ id: entry.id, ...(entry.name === undefined ? nameOf(entry)
    : { name: entry.name, apart: "" }) }));
  const count = new Map<string, number>();
  for (const { name } of named) count.set(name, (count.get(name) ?? 0) + 1);
  return new Map(named.map(({ id, name, apart }) => [id, count.get(name)! > 1 && apart !== "" ? `${name} · ${apart}` : name]));
}

/** An index's sets, the newest first, which is the one opened first (the user, 2026-10-24 for the base models' sets,
 *  2026-11-22 for every kind): an index lists its sets in the order they were written. */
export function newestFirst<T>(sets: readonly T[]): T[] {
  return [...sets].reverse();
}
