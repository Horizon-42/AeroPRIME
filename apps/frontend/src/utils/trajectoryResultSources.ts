import type {
  ComparisonCategory,
  ComparisonResultSource,
  DatasetSplit,
  ExperimentHorizonMode,
  ExperimentParameterRow,
  ExperimentPredictionOutput,
} from "../data/airportData";
import { campaignOrder, shownCampaign, shownRun, shownSource } from "../data/experimentCampaigns";
import { isShownRow, readableValue } from "./shownValue";

/**
 * UI-level partition of the comparison categories. A category a campaign published (it carries an `experiment` block)
 * is listed where `data/experimentCampaigns` puts its campaign or run (the user, 2026-11-15: Experiments holds only
 * Learning's sets; test tracks of the base model and the baselines are Prediction, the optimizer's Optimization).
 * Otherwise the manifest's `resultSource` decides; optimizer publishes (`fitted_adsb` / `runway` / …) never stamp it,
 * and the `ts_` key prefix is the marker of data-driven categories published before the field existed.
 */
export type ComparisonCategoryKind = ComparisonResultSource | "optimization";

export type TrajectoryResultSource = "groundTruth" | ComparisonCategoryKind;

/** A category a campaign published: it carries the campaign's names and parameter rows, wherever it is listed. */
export function isExperimentCategory(
  category: ComparisonCategory,
): category is ComparisonCategory & { experiment: NonNullable<ComparisonCategory["experiment"]> } {
  return category.resultSource === "experiment" && category.experiment !== undefined;
}

export function categoryResultSource(
  category: ComparisonCategory,
): ComparisonCategoryKind {
  if (isExperimentCategory(category)) return shownSource(category.experiment);
  if (category.resultSource === "prediction") return "prediction";
  return "optimization";
}

export function categoriesForResultSource(
  categories: ComparisonCategory[],
  source: ComparisonCategoryKind,
): ComparisonCategory[] {
  return categories.filter((category) => categoryResultSource(category) === source);
}

/**
 * The category to show when the one in view is not among ``drawable`` (an airport changed): the same directory, else
 * the same experiment (its split in view first), else the first of the same campaign, else the first of the same result
 * source, else the first drawable one. The reader keeps what they were looking at where the new airport has it (the
 * user, 2026-11-16: a change of airport must not reset Experiments to Prediction). ``drawable`` is not empty.
 */
export function categoryKeptAcrossAirports(
  drawable: ComparisonCategory[],
  previous: ComparisonCategory | null,
): ComparisonCategory {
  if (previous === null) return drawable[0];
  const sameSource = categoriesForResultSource(drawable, categoryResultSource(previous));
  const experiment = previous.experiment;
  return (
    drawable.find((category) => category.dir === previous.dir) ??
    (experiment ? categoryForExperimentSplit(sameSource, experiment.id, previous.datasetSplit) : null) ??
    (experiment ? sameSource.find((category) => category.experiment?.group === experiment.group) : undefined) ??
    sameSource[0] ??
    drawable[0]
  );
}

export function activeTrajectoryResultSource(
  comparisonEnabled: boolean,
  category: ComparisonCategory | null,
): TrajectoryResultSource {
  if (!comparisonEnabled) return "groundTruth";
  return category ? categoryResultSource(category) : "prediction";
}

/**
 * Metric a split's results can be RANKED by — batch mean or p95 of ADE/FDE, read off
 * each category's `accuracy` block (stamped into categories.json at publish time).
 * `null` keeps the manifest's own (name) order.
 */
export type ResultAccuracySortKey = "adeMean" | "adeP95" | "fdeMean" | "fdeP95";

export const RESULT_ACCURACY_SORT_LABELS: Record<ResultAccuracySortKey, string> = {
  adeMean: "ADE mean",
  adeP95: "ADE p95",
  fdeMean: "FDE mean",
  fdeP95: "FDE p95",
};

export function categoryAccuracyValue(
  category: ComparisonCategory | null | undefined,
  sortBy: ResultAccuracySortKey,
): number | null {
  const metric = sortBy.startsWith("ade")
    ? category?.accuracy?.adeM
    : category?.accuracy?.fdeM;
  const value = sortBy.endsWith("Mean") ? metric?.mean : metric?.p95;
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * Rank categories best-first (smallest error) by the chosen metric; categories without
 * a value keep their relative order at the end. Callers pass ONE split's categories —
 * cross-split error comparisons are meaningless, and the pickers group by split.
 */
export function sortCategoriesByAccuracy(
  categories: ComparisonCategory[],
  sortBy: ResultAccuracySortKey | null,
): ComparisonCategory[] {
  if (!sortBy) return categories;
  return [...categories].sort((left, right) => {
    const a = categoryAccuracyValue(left, sortBy);
    const b = categoryAccuracyValue(right, sortBy);
    if (a == null && b == null) return 0;
    if (a == null) return 1;
    if (b == null) return -1;
    return a - b;
  });
}

export interface ExperimentOption {
  id: string;
  group: string;
  /** The campaign's name on screen (`data/experimentCampaigns`). */
  groupTitle: string;
  /** Ready-to-render display label — see {@link experimentOptionLabel}. */
  label: string;
  /** The run's name on screen: the campaign list's name for it, else the stamped one; unstamped publishes fall back to
   *  the full label. */
  runName: string;
  /** Which records these are (anytime bin, predict-time hook …); null for the plain run. */
  variantLabel: string | null;
  parameters: ExperimentParameterRow[];
  model?: string | null;
  predictionOutput?: ExperimentPredictionOutput | null;
  horizonMode?: ExperimentHorizonMode | null;
  seed?: number | null;
  /** The ranking metric's value for the preferred split; null without a sort/value. */
  metricValue?: number | null;
}

/**
 * The picker label for one experiment: the publisher's canonical self-describing `label`
 * (run_naming grammar: output · backbone · dynamics · loss · meta), verbatim.
 */
export function experimentOptionLabel(
  experiment: NonNullable<ComparisonCategory["experiment"]>,
): string {
  return experiment.label;
}

/**
 * Deduplicated experiment models, grouped by campaign. With `sortBy`, each option
 * carries the metric of its `preferredSplit` category and experiments are ranked
 * best-first WITHIN their campaign group (the picker renders one optgroup per
 * campaign); metric-less experiments keep label order at the group's end. An
 * experiment with no category of that split carries no metric: another split's
 * number (a held-out-days run's, an in-sample one) is never ranked against it.
 */
export function experimentOptions(
  categories: ComparisonCategory[],
  sortBy: ResultAccuracySortKey | null = null,
  preferredSplit: DatasetSplit = "val",
): ExperimentOption[] {
  const byId = new Map<string, ExperimentOption>();
  for (const category of categories) {
    const experiment = category.experiment;
    if (!isExperimentCategory(category) || !experiment || byId.has(experiment.id)) continue;
    const ofSplit = categories.find(
      (candidate) =>
        isExperimentCategory(candidate) &&
        candidate.experiment?.id === experiment.id &&
        candidate.datasetSplit === preferredSplit,
    );
    // An experiment's categories (one per split) each carry their own rows: the split in view speaks for it
    byId.set(experiment.id, {
      ...experimentOptionOf(ofSplit ?? category),
      metricValue: sortBy ? categoryAccuracyValue(ofSplit, sortBy) : null,
    });
  }
  return [...byId.values()].sort((left, right) => {
    const byGroup = campaignOrder(left.group) - campaignOrder(right.group);
    if (byGroup !== 0) return byGroup;
    if (sortBy) {
      const a = left.metricValue ?? null;
      const b = right.metricValue ?? null;
      if (a != null || b != null) {
        if (a == null) return 1;
        if (b == null) return -1;
        if (a !== b) return a - b;
      }
    }
    // By what the browser shows — the run's name, then its variant — numerically, so a
    // campaign's "@ 6km" bin precedes its "@ 12km" one.
    return RUN_ORDER.compare(left.runName, right.runName) ||
      RUN_ORDER.compare(left.variantLabel ?? "", right.variantLabel ?? "") ||
      RUN_ORDER.compare(left.label, right.label);
  });
}

const RUN_ORDER = new Intl.Collator(undefined, { numeric: true });

/**
 * One experiment category as an option: the names and parameter rows ITS publication stamped. A run's categories
 * (one per dataset split) carry each their own rows — the split, its flights and numbers — so what describes a shown
 * category is read from that category, never from another split's.
 */
export function experimentOptionOf(category: ComparisonCategory): ExperimentOption {
  const experiment = category.experiment;
  if (!experiment) throw new Error(`category ${category.key} is not an experiment`);
  const label = experimentOptionLabel(experiment);
  const campaign = shownCampaign(experiment.group);
  const stampedRun = experiment.runName ?? label;
  const run = shownRun(experiment);
  const runName = run?.name ?? stampedRun;
  // a variant that only repeats the run's name (a baseline's "itransformer"), or the run's one shown variant, says
  // nothing more
  const variant = experiment.variantLabel === run?.onlyVariant ? null : experiment.variantLabel ?? null;
  return {
    id: experiment.id,
    group: experiment.group,
    groupTitle: campaign.title,
    label,
    runName,
    variantLabel: variant !== null && variant.toLowerCase() === runName.toLowerCase() ? null : variant,
    parameters: experiment.parameters ?? [],
    model: experiment.model,
    predictionOutput: experiment.predictionOutput,
    horizonMode: experiment.horizonMode,
    seed: experiment.seed,
  };
}

/** An experiment category's dataset split as the panel names it. */
export function experimentSplitName(split: DatasetSplit | undefined): string {
  return split === "train" ? "Training (in-sample)" :
    split === "val" ? "Validation (model selection)" :
      split === "select" ? "Select days (model choice)" :
        "Held-out test";
}

/** What an experiment category shows, in names a reader reads: its split, campaign, run and variant. */
export function experimentHeading(category: ComparisonCategory): string {
  const option = experimentOptionOf(category);
  const variant = option.variantLabel ? ` · ${option.variantLabel}` : "";
  return `${experimentSplitName(category.datasetSplit)} — ${option.groupTitle} · ${option.runName}${variant}`;
}

/** A category's name in the Prediction and Optimization pickers: a campaign's category by its run (and variant), every
 *  other one by its published label. */
export function shownCategoryLabel(category: ComparisonCategory): string {
  if (!isExperimentCategory(category)) return category.label;
  const option = experimentOptionOf(category);
  return option.variantLabel ? `${option.runName} · ${option.variantLabel}` : option.runName;
}

/** One heading of the experiment browser: a campaign (its id, and its name on screen) and its runs, in option order. */
export interface ExperimentGroup {
  id: string;
  title: string;
  experiments: ExperimentOption[];
}

export function experimentGroups(experiments: ExperimentOption[]): ExperimentGroup[] {
  const groups = new Map<string, ExperimentGroup>();
  for (const experiment of experiments) {
    let group = groups.get(experiment.group);
    if (!group) {
      group = { id: experiment.group, title: experiment.groupTitle, experiments: [] };
      groups.set(experiment.group, group);
    }
    group.experiments.push(experiment);
  }
  return [...groups.values()];
}

/**
 * Case-insensitive match of every whitespace-separated term against what the browser shows
 * for a run: its names, its campaign and its parameter rows.
 */
export function experimentMatches(experiment: ExperimentOption, query: string): boolean {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (terms.length === 0) return true;
  const haystack = [
    experiment.runName,
    experiment.variantLabel,
    experiment.groupTitle,
    // what the reader sees: the rows shown (`isShownRow`), never a hidden code name, path or id
    ...experiment.parameters.filter(isShownRow).flatMap((row) => [row.name, readableValue(row.value)]),
  ].filter(Boolean).join("\n").toLowerCase();
  return terms.every((term) => haystack.includes(term));
}

export function categoryForExperimentSplit(
  categories: ComparisonCategory[],
  experimentId: string,
  preferredSplit: DatasetSplit = "val",
): ComparisonCategory | null {
  const matches = categories.filter((category) => category.experiment?.id === experimentId);
  return (
    matches.find((category) => category.datasetSplit === preferredSplit) ??
    matches.find((category) => category.datasetSplit === "val") ??
    matches.find((category) => category.datasetSplit === "train") ??
    matches[0] ??
    null
  );
}
