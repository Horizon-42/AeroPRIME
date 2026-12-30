/**
 * trainingSettings.ts
 * -------------------
 * The models of an airport side by side (the user, 2026-11-14), as the sentence bar's notes compare them: a column per
 * model — each base model, each post-training campaign (stage C's and stage D's), the campaign a published one starts
 * from — and a row per size, training hyperparameter or loss weight.
 *
 * Where each value comes from (the export writes them, frontend AV64): a base model's from its run's record
 * (`prior.checkpoint.trained_settings`: ``model``, ``training``, ``parameters``) — a prior set's ``model.settings``,
 * a window set's ``model.base.settings``; a campaign's from its settings as it reads them and its loss
 * (`window_training_export.campaign_training`: ``settings``, ``loss``) — a window set's ``model`` and its
 * ``model.startCampaign``. A row reads only one of the two kinds or both (a learning rate is each one's own setting);
 * a value a model does not have is "—" (not a setting of its training). A set written before these blocks has none of
 * them (a new field only the view draws, root CLAUDE.md): its models' cells read as not recorded.
 */

import type { TrainingPriorIndex } from "./trainingPriorSample";
import { directoryName, priorRunName, runName } from "./trainingSetNames";
import type { Reader } from "./trainingReader";
import type { TrainingWindowIndex, TrainingWindowStart } from "./trainingWindowSample";

/** A compared value as recorded: a number, a name, a switch, or null. */
export type TrainingSettingValue = number | string | boolean | null;

/** A model's compared values by row key; a row the model's record does not hold is absent. */
export type TrainingModelValues = Partial<Record<string, TrainingSettingValue>>;

/** One compared row: its key, short name and meaning, and where a base model's and a campaign's value is read (a path
 *  in the block, `trainingSettings`'s module docstring; none: the row is not a setting of that kind of model). */
interface SettingRow {
  key: string;
  label: string;
  meaning: string;
  base?: readonly string[];
  campaign?: readonly string[];
  /** A recorded name as the table writes it (a method's key as its name). */
  names?: Readonly<Record<string, string>>;
}

/** The compared rows, in three groups. MIRROR of keys of `prior.checkpoint.trained_settings` (``model``, ``training``,
 *  ``parameters``), of `campaign.round_settings.Settings` (stage C), `campaign.multi_settings.MultiSettings` (stage D)
 *  and of the loss block of `window_training_export.campaign_training`, pinned by `test_frontend_mirrors.py`. */
const SETTING_GROUPS: ReadonlyArray<{ title: string; rows: readonly SettingRow[] }> = [
  {
    title: "Model",
    rows: [
      { key: "parameters", label: "Parameters", meaning: "The base model's count of parameters.", base: ["parameters"] },
      { key: "layers", label: "Layers", meaning: "The base model's transformer layers.", base: ["model", "layers"] },
      { key: "d_model", label: "Width", meaning: "The base model's width (the size of a token's vector).", base: ["model", "d_model"] },
      { key: "heads", label: "Heads", meaning: "The base model's attention heads per layer.", base: ["model", "heads"] },
      { key: "feedforward", label: "Feed-forward", meaning: "The width of the base model's feed-forward layers.", base: ["model", "feedforward"] },
      { key: "dropout", label: "Dropout", meaning: "The base model's dropout in training.", base: ["model", "dropout"] },
      { key: "traffic_hidden", label: "Traffic width", meaning: "The width of the module that reads the other aircraft (none: it starts from another campaign's).", campaign: ["settings", "traffic_hidden"] },
    ],
  },
  {
    title: "Training",
    rows: [
      { key: "method", label: "Method", meaning: "How a round trains. GRPO: each window is flown several times and its runs are compared with each other.", campaign: ["settings", "method"], names: { grpo: "GRPO" } },
      { key: "rounds", label: "Rounds", meaning: "The rounds the campaign was set to train.", campaign: ["settings", "rounds"] },
      { key: "max_epochs", label: "Max epochs", meaning: "The most passes over the training sentences.", base: ["training", "max_epochs"] },
      { key: "patience", label: "Patience", meaning: "The epochs without a better select loss before training stops.", base: ["training", "patience"] },
      { key: "tokens_per_batch", label: "Tokens / batch", meaning: "The tokens of one optimizer step.", base: ["training", "tokens_per_batch"] },
      { key: "continuations", label: "Runs / window", meaning: "The times each window is flown from its start in a round.", campaign: ["settings", "continuations"] },
      { key: "update_groups", label: "Groups / update", meaning: "The groups of runs in one optimizer step.", campaign: ["settings", "update_groups"] },
      { key: "epochs", label: "Passes", meaning: "The passes over a round's runs.", campaign: ["settings", "epochs"] },
      { key: "learning_rate", label: "LR model", meaning: "The learning rate of the instruction model.", base: ["training", "learning_rate"], campaign: ["settings", "prior_lr"] },
      { key: "traffic_lr", label: "LR traffic", meaning: "The learning rate of the module that reads the other aircraft.", campaign: ["settings", "traffic_lr"] },
      { key: "schedule", label: "Schedule", meaning: "How the learning rate moves over training.", base: ["training", "schedule"] },
      { key: "warmup_steps", label: "Warm-up", meaning: "The optimizer steps over which the learning rate rises to its value.", base: ["training", "warmup_steps"] },
      { key: "weight_decay", label: "Weight decay", meaning: "The optimizer's weight decay.", base: ["training", "weight_decay"], campaign: ["settings", "weight_decay"] },
      { key: "clip_norm", label: "Grad clip", meaning: "The largest gradient norm of a step (none: not clipped).", base: ["training", "clip_norm"], campaign: ["settings", "clip_norm"] },
      { key: "speak_temperature", label: "Temperature", meaning: "The temperature the runs are spoken at.", campaign: ["settings", "speak_temperature"] },
      { key: "failed_extra_draws", label: "Extra runs", meaning: "Runs added to a window whose commanded aircraft failed in all its runs.", campaign: ["settings", "failed_extra_draws"] },
      { key: "replay_windows", label: "Replayed", meaning: "The most windows of the round before, not landed there, flown again.", campaign: ["settings", "replay_windows"] },
      { key: "seed", label: "Seed", meaning: "The random seed of the training.", base: ["training", "seed"], campaign: ["settings", "seed"] },
    ],
  },
  {
    title: "Loss",
    rows: [
      { key: "clip", label: "Clip ε", meaning: "The clip of a word's probability ratio in the policy loss.", campaign: ["loss", "clip"] },
      { key: "dual_clip", label: "Dual clip", meaning: "The largest probability ratio of an instruction with a negative advantage (none: not clipped).", campaign: ["settings", "dual_clip"] },
      { key: "kl_weight", label: "KL", meaning: "The weight of the pull of the model to the base model.", campaign: ["loss", "kl_weight"] },
      { key: "data_weight", label: "Data", meaning: "The weight of the labelled sentences' term (0: not used).", campaign: ["settings", "data_weight"] },
      { key: "group_weight", label: "Group weight", meaning: "How each group of runs is weighted in a pass.", campaign: ["settings", "group_weight"] },
      { key: "reversal_weight", label: "Reversal", meaning: "Penalty on heading and climb reversals, in a group whose rewards are all equal.", campaign: ["settings", "reversal_weight"] },
      { key: "waste_weight", label: "Spacing waste", meaning: "Penalty on spacing above the minimum, in a group whose rewards are all equal.", campaign: ["settings", "waste_weight"] },
      { key: "waste_margin", label: "Waste margin", meaning: "The spacing above the minimum that costs nothing, a share of the minimum.", campaign: ["settings", "waste_margin"] },
      { key: "waste_reference", label: "Waste reference", meaning: "What the spacing is measured against.", campaign: ["settings", "waste_reference"] },
      { key: "waste_cap", label: "Waste cap", meaning: "The largest gap charged, a share of the minimum (none: no cap).", campaign: ["settings", "waste_cap"] },
      { key: "late_weight", label: "Late loss", meaning: "Credit for a later loss of separation, in a group whose rewards are all 0.", campaign: ["settings", "late_weight"] },
      { key: "shortfall_weight", label: "Margin shortfall", meaning: "Penalty on a separation margin below 1 + k, in a group whose rewards are all equal.", campaign: ["settings", "shortfall_weight"] },
      { key: "shortfall_margin", label: "Shortfall k", meaning: "The margin k of the shortfall, a share of the separation minimum.", campaign: ["settings", "shortfall_margin"] },
    ],
  },
];

/** The value at ``path`` under ``reader``; absent where a step of the path is not there. */
function valueAt(reader: Reader, path: readonly string[]): TrainingSettingValue | undefined {
  let at: Reader = reader;
  for (const step of path.slice(0, -1)) {
    if (at.raw(step) === undefined) return undefined;
    at = at.child(step);
  }
  const key = path[path.length - 1];
  const value = at.raw(key);
  if (value === undefined) return undefined;
  if (value !== null && !["number", "string", "boolean"].includes(typeof value)) {
    at.fail(`${key} is ${JSON.stringify(value)}, not a number, a name, a switch or null`);
  }
  return value as TrainingSettingValue;
}

/** A model's compared values from its block (a base model's ``settings``, or a campaign's block holding ``settings``
 *  and ``loss``): each row of its kind that the block holds. */
export function parseModelValues(block: Reader, kind: "base" | "campaign"): TrainingModelValues {
  const values: TrainingModelValues = {};
  for (const group of SETTING_GROUPS) {
    for (const row of group.rows) {
      const path = row[kind];
      if (path === undefined) continue;
      const value = valueAt(block, path);
      if (value !== undefined) values[row.key] = value;
    }
  }
  return values;
}

/** A value as the table writes it (4 significant digits; null as "none"); with ``powers``, a fraction in powers of
 *  ten — a row with a value below 10⁻³ writes all its fractions so, to be read against each other. */
export function settingText(value: TrainingSettingValue, powers = false): string {
  if (value === null) return "none";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "string" || Number.isInteger(value)) return String(value);
  const rounded = Number(value.toPrecision(4));
  return powers && Math.abs(value) < 1 ? rounded.toExponential().replace("e-", "e−") : String(rounded);
}

/** Whether a row's values are written in powers of ten (`settingText`). */
function inPowers(values: ReadonlyArray<TrainingSettingValue | undefined>): boolean {
  return values.some((value) => typeof value === "number" && value !== 0 && Math.abs(value) < 1e-3);
}

/** A model of the table. ``kind``: B (a base model), C or D (a campaign of that stage); ``name`` its directory's name,
 *  ``rounds`` its second header line; ``recorded`` false for a model of a set written before the blocks. */
export interface TrainingModelColumn {
  id: string;
  kind: "B" | "C" | "D";
  name: string;
  rounds: string;
  detail: string;
  values: TrainingModelValues;
  recorded: boolean;
}

/** A row of the table: each column's value as text — null: "—" (not a setting of that model's training, or not
 *  recorded) — and whether the shown values differ. */
export interface TrainingSettingRow {
  key: string;
  label: string;
  meaning: string;
  cells: Array<string | null>;
  differs: boolean;
}

/** The table's groups over ``columns``, and the rows no column holds (left out). */
export function trainingSettingRows(columns: readonly TrainingModelColumn[]): {
  groups: Array<{ title: string; rows: TrainingSettingRow[] }>;
  unrecorded: string[];
} {
  const unrecorded: string[] = [];
  const groups = SETTING_GROUPS.map((group) => ({
    title: group.title,
    rows: group.rows.flatMap(({ key, label, meaning, names }) => {
      const values = columns.map((column) => column.values[key]);
      const powers = inPowers(values);
      const cells = values.map((value) => (value === undefined ? null
        : typeof value === "string" && names?.[value] !== undefined ? names[value] : settingText(value, powers)));
      const shown = cells.filter((cell): cell is string => cell !== null);
      if (shown.length === 0) {
        unrecorded.push(label);
        return [];
      }
      return [{ key, label, meaning, cells, differs: new Set(shown).size > 1 }];
    }),
  }));
  return { groups, unrecorded };
}

/** A base model as a window set names it (``model.base``): where it is, its checkpoint's sha256, its values. */
export interface TrainingBaseModel {
  prior: string;
  checkpointSha256: string;
  values: TrainingModelValues;
}

/** The campaign a window set's campaign starts from (``model.startCampaign``): its directory, stage and values. */
export interface TrainingStartCampaign {
  campaign: string;
  stage: "C" | "D";
  values: TrainingModelValues;
}

export function parseBaseModel(block: Reader): TrainingBaseModel {
  return { prior: block.string("prior"), checkpointSha256: block.string("checkpointSha256"),
    values: parseModelValues(block.child("settings"), "base") };
}

export function parseStartCampaign(block: Reader): TrainingStartCampaign {
  return { campaign: block.string("campaign"), stage: block.oneOf("stage", ["C", "D"] as const),
    values: parseModelValues(block, "campaign") };
}

/** The models of the airport's sets, as columns: its base models (the prior sets' and the window sets' bases, one per
 *  checkpoint), its stage C and stage D campaigns (one per campaign directory), and each campaign a published one starts
 *  from that is not published itself — in that order, each in its index's. ``kindName`` names a model's kind. */
export function trainingModelColumns(
  indexes: { B: TrainingPriorIndex | null; C: TrainingWindowIndex | null; D: TrainingWindowIndex | null },
  kindName: Record<"B" | "C" | "D", string>,
  startText: (start: TrainingWindowStart | null) => string,
): TrainingModelColumn[] {
  const bases = new Map<string, TrainingModelColumn & { sets: string[] }>();
  const addBase = (prior: string, sha: string, values: TrainingModelValues | undefined, set: string) => {
    const column = bases.get(sha) ?? { id: `base:${sha}`, kind: "B" as const, name: priorRunName(prior), rounds: priorRunName(prior),
      detail: "", values: {}, recorded: false, sets: [] };
    if (values !== undefined && !column.recorded) Object.assign(column, { values, recorded: true });
    column.sets.push(set);
    bases.set(sha, column);
  };
  for (const entry of indexes.B?.sets ?? []) addBase(entry.model.prior, entry.model.checkpointSha256, entry.model.values, entry.id);
  const campaigns = new Map<string, TrainingModelColumn & { published: number[]; sets: string[]; startsFrom: string }>();
  const starts: Array<{ entryCampaign: string; round: number; block: TrainingStartCampaign }> = [];
  for (const stage of ["C", "D"] as const) {
    for (const entry of indexes[stage]?.sets ?? []) {
      const { model } = entry;
      if (model.base !== undefined) addBase(model.base.prior, model.base.checkpointSha256, model.base.values, entry.id);
      const id = directoryName(model.campaign);
      const column = campaigns.get(id) ?? { id, kind: stage, name: runName(model.campaign), rounds: "", detail: "", values: model.values,
        recorded: model.base !== undefined, published: [], sets: [], startsFrom: startText(model.start) };
      for (const round of model.rounds) if (round !== "start" && !column.published.includes(round)) column.published.push(round);
      column.sets.push(entry.id);
      campaigns.set(id, column);
      if (model.startCampaign && model.start !== null) {
        starts.push({ entryCampaign: runName(model.campaign), round: model.start.round, block: model.startCampaign });
      }
    }
  }
  const startOnly = new Map<string, TrainingModelColumn>();
  for (const { entryCampaign, round, block } of starts) {
    const id = directoryName(block.campaign);
    if (campaigns.has(id) || startOnly.has(id)) continue;
    const name = runName(block.campaign);
    startOnly.set(id, { id, kind: block.stage, name, rounds: `r${round} as a start`, values: block.values, recorded: true,
      detail: `${name} (${kindName[block.stage]}): not published here; its round ${round} is the start of ${entryCampaign}.` });
  }
  const baseColumns = [...bases.values()].map(({ sets, ...column }) => ({ ...column,
    detail: `${column.name} (${kindName.B}): the base model of the sets ${sets.join(", ")}.` }));
  const campaignColumns = [...campaigns.values()].map(({ published, sets, startsFrom, ...column }) => {
    const rounds = [...published].sort((a, b) => a - b);
    return { ...column, rounds: rounds.length === 0 ? "start only" : `r${rounds.join(", r")}`,
      detail: `${column.name} (${kindName[column.kind]}): starts from ${startsFrom}; published rounds ` +
        `${rounds.length === 0 ? "none" : rounds.join(", ")}; sets ${sets.join(", ")}.` };
  });
  return [...baseColumns, ...["C", "D"].flatMap((stage) => [...campaignColumns, ...startOnly.values()]
    .filter((column) => column.kind === stage))];
}
