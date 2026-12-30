/**
 * experimentCampaigns.ts
 * ----------------------
 * The published campaigns Evaluate shows, each by the name a reader sees (the user, 2026-11-15: "原则是 用户能看懂吗？",
 * and: only the current experiments). A campaign not listed here is not shown anywhere.
 * A run is named by the publisher's `runName` unless `runs` names it here (where the stamped one is a code name).
 * Each campaign — or one run of it — is listed under one result source (the user, 2026-11-15): Experiments holds only
 * Learning's sets; the base model's and the baselines' test tracks are Prediction, the optimizer's test tracks
 * Optimization. The browser lists the campaigns in this order (`campaignOrder`).
 */

import type { ComparisonCategory } from "./airportData";

/** The result source a campaign's runs are listed under in Evaluate. */
export type ShownSource = "experiment" | "prediction" | "optimization";

export interface ShownRun {
  name: string;
  /** Overrides the campaign's source for this run. */
  source?: ShownSource;
  /** The run's one shown variant (its `variantLabel`), named by the run alone; its other variants are not shown. */
  onlyVariant?: string;
}

export interface ShownCampaign {
  title: string;
  source: ShownSource;
  runs?: Record<string, ShownRun>;
}

export const SHOWN_CAMPAIGNS: Readonly<Record<string, ShownCampaign>> = {
  learning_sets_evaluate_20261114: { title: "Learning's sets", source: "experiment" },
  // the thesis's qualitative cases of the latest post-training round, a set each kind or each window (R101)
  qualitative_cases_d308_r9_20261115: { title: "Qualitative cases", source: "experiment" },
  b22_base_test_evaluate_20261114: {
    title: "Base model on the test days",
    source: "prediction",
    // one draw a flight, of 1000 flights inside the base model's selection (the user, 2026-11-15); its one variant
    // "sample 0" is not named, as a baseline's one track; named as short as the baselines beside it (the picker is narrow)
    runs: { b22_base: { name: "Base model", onlyVariant: "sample 0" } },
  },
  rollout_test_evaluate_20261114: {
    title: "Baselines and the optimizer on the test days",
    source: "prediction",
    runs: {
      itransformer_rel: { name: "iTransformer" },
      maiformer_rel: { name: "MAIFormer" },
      patchtst_rel: { name: "PatchTST" },
      rollout: { name: "Optimizer", source: "optimization" },
    },
  },
};

/** An experiment category is shown only when its campaign is listed (and, for a run with one shown variant, when it is
 *  that variant); every other category is. */
export function isShownCategory(category: ComparisonCategory): boolean {
  const experiment = category.experiment;
  if (experiment === undefined) return true;
  if (!(experiment.group in SHOWN_CAMPAIGNS)) return false;
  const onlyVariant = shownRun(experiment)?.onlyVariant;
  return onlyVariant === undefined || experiment.variantLabel === onlyVariant;
}

const ORDER = Object.keys(SHOWN_CAMPAIGNS);

export function campaignOrder(group: string): number {
  return ORDER.indexOf(group);
}

export function shownCampaign(group: string): ShownCampaign {
  const campaign = SHOWN_CAMPAIGNS[group];
  if (!campaign) throw new Error(`experiment campaign ${group} is not shown (data/experimentCampaigns)`);
  return campaign;
}

type Experiment = NonNullable<ComparisonCategory["experiment"]>;

/** What the list says of a category's run, if it names it. */
export function shownRun(experiment: Experiment): ShownRun | undefined {
  return shownCampaign(experiment.group).runs?.[experiment.runName ?? ""];
}

/** The result source a campaign's category is listed under: its run's, else its campaign's. */
export function shownSource(experiment: Experiment): ShownSource {
  return shownRun(experiment)?.source ?? shownCampaign(experiment.group).source;
}
