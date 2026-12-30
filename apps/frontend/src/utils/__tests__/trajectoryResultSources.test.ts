import { describe, expect, it } from "vitest";
import type { ComparisonCategory } from "../../data/airportData";
import {
  activeTrajectoryResultSource,
  categoriesForResultSource,
  categoryAccuracyValue,
  categoryForExperimentSplit,
  categoryKeptAcrossAirports,
  categoryResultSource,
  experimentGroups,
  experimentHeading,
  experimentMatches,
  experimentOptionOf,
  experimentOptions,
  shownCategoryLabel,
  sortCategoriesByAccuracy,
} from "../trajectoryResultSources";
import { isShownCategory } from "../../data/experimentCampaigns";

const prediction: ComparisonCategory = {
  key: "ts_model_val",
  label: "Prediction",
  dir: "ts_model_val",
  groups: 5,
  constrained: false,
  datasetSplit: "val",
  resultSource: "prediction",
};

/** An optimizer publish: no `resultSource` (the field postdates them), non-`ts_` key. */
const optimization: ComparisonCategory = {
  key: "runway_cons",
  label: "Runway target (constrained)",
  dir: "runway_cons",
  groups: 7,
  constrained: true,
};

function experiment(split: "train" | "val"): ComparisonCategory {
  return {
    key: `experiment_abc_${split}`,
    label: `Experiment ${split}`,
    dir: `experiment_abc_${split}`,
    groups: 5,
    constrained: false,
    datasetSplit: split,
    resultSource: "experiment",
    experiment: {
      id: "campaign/stage/run_seed1337",
      group: "learning_sets_evaluate_20261114",
      checkpoint: "campaign/stage/run_seed1337/checkpoint.pt",
      label: "run_seed1337 · control · normalized time · seed 1337",
      model: "itransformer",
      predictionOutput: "control",
      horizonMode: "normalized",
      seed: 1337,
    },
  };
}

describe("trajectory result sources", () => {
  it("splits categories into Optimization, Prediction and Experiments", () => {
    const categories = [optimization, prediction, experiment("train"), experiment("val")];
    expect(categoriesForResultSource(categories, "optimization")).toEqual([optimization]);
    expect(categoriesForResultSource(categories, "prediction")).toEqual([prediction]);
    expect(categoriesForResultSource(categories, "experiment")).toHaveLength(2);
    expect(activeTrajectoryResultSource(false, experiment("val"))).toBe("groundTruth");
    expect(activeTrajectoryResultSource(true, optimization)).toBe("optimization");
    expect(activeTrajectoryResultSource(true, prediction)).toBe("prediction");
    expect(activeTrajectoryResultSource(true, experiment("val"))).toBe("experiment");
  });

  it("classifies a category as Prediction by its resultSource only, never by its key", () => {
    expect(categoryResultSource(prediction)).toBe("prediction");
    const { resultSource: _dropped, ...unstamped } = prediction;
    expect(categoryResultSource(unstamped)).toBe("optimization");
  });

  it("describes an experiment by the rows of the split in view, never another split's", () => {
    const rows = (split: string) => [{ section: "Flights", name: "split", value: split }];
    const withRows = (split: "train" | "val"): ComparisonCategory => {
      const category = experiment(split);
      return { ...category, experiment: { ...category.experiment!, parameters: rows(split) } };
    };
    const categories = [withRows("train"), withRows("val")];
    expect(experimentOptionOf(categories[0]).parameters).toEqual(rows("train"));
    expect(experimentOptionOf(categories[1]).parameters).toEqual(rows("val"));
    // the browser's one option per run: the preferred split's rows, the first category's when it has none
    expect(experimentOptions(categories, null, "val")[0].parameters).toEqual(rows("val"));
    expect(experimentOptions(categories, null, "train")[0].parameters).toEqual(rows("train"));
    expect(experimentOptions(categories, null, "test")[0].parameters).toEqual(rows("train"));
    expect(() => experimentOptionOf(prediction)).toThrow("not an experiment");
  });

  it("deduplicates experiment models and selects the requested split", () => {
    const categories = [experiment("train"), experiment("val")];
    expect(experimentOptions(categories)).toEqual([{
      id: "campaign/stage/run_seed1337",
      group: "learning_sets_evaluate_20261114",
      groupTitle: "Learning's sets",
      // Unstamped publish: the flat label names the run.
      label: "run_seed1337 · control · normalized time · seed 1337",
      runName: "run_seed1337 · control · normalized time · seed 1337",
      variantLabel: null,
      parameters: [],
      model: "itransformer",
      predictionOutput: "control",
      horizonMode: "normalized",
      seed: 1337,
      metricValue: null,
    }]);
    expect(categoryForExperimentSplit(categories, "campaign/stage/run_seed1337", "train")?.datasetSplit)
      .toBe("train");
  });

  it("ranks one split's categories best-first by the chosen metric, unknowns last", () => {
    const worse = { ...prediction, key: "b_val", dir: "b_val",
      accuracy: { adeM: { mean: 1400, p95: 4100 }, fdeM: { mean: 1700, p95: 5900 } } };
    const better = { ...prediction, key: "a_val", dir: "a_val",
      accuracy: { adeM: { mean: 480, p95: 1500 }, fdeM: { mean: 1750, p95: 5000 } } };
    const unranked = { ...prediction, key: "c_val", dir: "c_val" };

    expect(sortCategoriesByAccuracy([worse, better, unranked], null))
      .toEqual([worse, better, unranked]); // no metric → manifest order untouched
    expect(sortCategoriesByAccuracy([worse, better, unranked], "adeMean")
      .map((category) => category.key)).toEqual(["a_val", "b_val", "c_val"]);
    // FDE flips the ranking — the two metrics are independent axes.
    expect(sortCategoriesByAccuracy([worse, better, unranked], "fdeMean")
      .map((category) => category.key)).toEqual(["b_val", "a_val", "c_val"]);
    expect(categoryAccuracyValue(better, "adeP95")).toBe(1500);
    expect(categoryAccuracyValue(unranked, "adeMean")).toBeNull();
  });

  it("ranks experiments within a campaign by the preferred split's metric", () => {
    const strong = experiment("val");
    strong.experiment = { ...strong.experiment!, id: "campaign/strong" };
    strong.key = "experiment_strong_val";
    strong.dir = "experiment_strong_val";
    strong.accuracy = { adeM: { mean: 480, p95: 1500 } };
    const weak = experiment("val");
    weak.experiment = { ...weak.experiment!, id: "campaign/aaa_weak" };
    weak.key = "experiment_weak_val";
    weak.dir = "experiment_weak_val";
    weak.accuracy = { adeM: { mean: 1400, p95: 4100 } };

    // Default: label order (aaa_weak first). Sorted: the strong model leads.
    expect(experimentOptions([weak, strong]).map((option) => option.id))
      .toEqual(["campaign/aaa_weak", "campaign/strong"]);
    const ranked = experimentOptions([weak, strong], "adeMean", "val");
    expect(ranked.map((option) => option.id))
      .toEqual(["campaign/strong", "campaign/aaa_weak"]);
    expect(ranked[0]?.metricValue).toBe(480);
  });

  it("ranks by the split in view only, and still finds a run published on another split only", () => {
    const val = experiment("val");
    val.accuracy = { adeM: { mean: 900, p95: 2000 } };
    const selectOnly: ComparisonCategory = {
      ...experiment("val"),
      key: "experiment_r3_select",
      dir: "experiment_r3_select",
      datasetSplit: "select",
      accuracy: { adeM: { mean: 100, p95: 300 } },
      experiment: { ...experiment("val").experiment!, id: "campaign/stage/run_seed1337@r3-schedule",
                    label: "run_seed1337@r3-schedule · control · normalized time · seed 1337" },
    };
    const metrics = (split: "val" | "select") =>
      experimentOptions([val, selectOnly], "adeMean", split)
        .map((option) => [option.id, option.metricValue]);

    // The select-only run's 100 m is another split's number: it never outranks a val metric.
    expect(metrics("val")).toEqual([
      ["campaign/stage/run_seed1337", 900],
      ["campaign/stage/run_seed1337@r3-schedule", null],
    ]);
    expect(metrics("select")).toEqual([
      ["campaign/stage/run_seed1337@r3-schedule", 100],
      ["campaign/stage/run_seed1337", null],
    ]);
    // Selecting it from the val view still opens its only publication.
    expect(categoryForExperimentSplit([val, selectOnly], "campaign/stage/run_seed1337@r3-schedule", "val")
      ?.datasetSplit).toBe("select");

    // The same holds for an in-sample (train-only) run and for a category that names no split.
    const trainOnly: ComparisonCategory = {
      ...experiment("train"),
      accuracy: { adeM: { mean: 50, p95: 90 } },
      experiment: { ...experiment("train").experiment!, id: "campaign/train_only", label: "train_only" },
    };
    const { datasetSplit: _dropped, ...noSplitBase } = experiment("val");
    const noSplit: ComparisonCategory = {
      ...noSplitBase,
      key: "experiment_nosplit",
      dir: "experiment_nosplit",
      accuracy: { adeM: { mean: 10, p95: 20 } },
      experiment: { ...experiment("val").experiment!, id: "campaign/no_split", label: "no_split" },
    };
    expect(experimentOptions([val, trainOnly, noSplit], "adeMean", "val")
      .map((option) => [option.id, option.metricValue])).toEqual([
      ["campaign/stage/run_seed1337", 900],
      ["campaign/no_split", null],
      ["campaign/train_only", null],
    ]);
  });

});

describe("experiment browser structure", () => {
  function stamped(
    id: string, group: string, run: string,
    extra: Partial<NonNullable<ComparisonCategory["experiment"]>> = {},
  ) {
    const category = experiment("val");
    category.key = `experiment_${run}_val`;
    category.dir = category.key;
    category.experiment = {
      ...category.experiment!,
      id,
      group,
      runName: run,
      variantLabel: null,
      parameters: [
        { section: "Model", name: "Output", value: "control", field: "prediction_output" },
        { section: "Architecture", name: "model width", value: "512" },
        { section: "Architecture", name: "d_ff", value: "1024" },          // a code name: not shown, not searched
      ],
      ...extra,
    };
    return category;
  }

  it("carries the stamped name and rows, and heads each group with its campaign id", () => {
    const options = experimentOptions([
      stamped("a/one", "learning_sets_evaluate_20261114", "one"),
      stamped("a/two", "learning_sets_evaluate_20261114", "two", { variantLabel: "@ 12km remaining (244 of 300 flights)" }),
      stamped("b/three", "rollout_test_evaluate_20261114", "three"),
    ]);
    expect(options[0]).toMatchObject({ runName: "one", group: "learning_sets_evaluate_20261114", groupTitle: "Learning's sets" });
    expect(options[1].variantLabel).toBe("@ 12km remaining (244 of 300 flights)");

    const groups = experimentGroups(options);
    expect(groups.map((group) => [group.id, group.title, group.experiments.length])).toEqual([
      ["learning_sets_evaluate_20261114", "Learning's sets", 2], ["rollout_test_evaluate_20261114", "Baselines and the optimizer on the test days", 1],
    ]);
  });

  it("orders a campaign's runs by the name and variant shown, bins numerically", () => {
    const bin = (label: string) => stamped(`a/grid@${label}`, "learning_sets_evaluate_20261114", "grid", {
      variantLabel: `@ ${label} remaining`,
      // the flat label would order these the other way round
      label: `z · ${label === "6km" ? "b" : "a"}`,
    });
    const options = experimentOptions([bin("12km"), stamped("a/alpha", "learning_sets_evaluate_20261114", "alpha"), bin("6km")]);
    expect(options.map((option) => [option.runName, option.variantLabel])).toEqual([
      ["alpha", null],
      ["grid", "@ 6km remaining"],
      ["grid", "@ 12km remaining"],
    ]);
  });

  it("filters on every term across names, campaign and the parameter rows shown", () => {
    const [one, three] = experimentOptions([stamped("a/one", "learning_sets_evaluate_20261114", "one"), stamped("b/three", "rollout_test_evaluate_20261114", "three")]);
    expect(experimentMatches(one, "")).toBe(true);
    expect(experimentMatches(one, "ONE")).toBe(true);
    expect(experimentMatches(one, "width 512")).toBe(true);
    expect(experimentMatches(one, "three")).toBe(false);
    expect(experimentMatches(three, "three width")).toBe(true);
    expect(experimentMatches(three, "three d_ff")).toBe(false);
    expect(experimentMatches(one, "1024")).toBe(false);            // the hidden row's value
    expect(experimentMatches(three, "baselines")).toBe(true);      // the campaign's name, never its id
    expect(experimentMatches(three, "rollout_test")).toBe(false);
  });

  it("names a run and its campaign from the campaign list; a variant that repeats the run's name is dropped", () => {
    const run = (runName: string, variantLabel: string) => stamped(`rollout/${runName}`, "rollout_test_evaluate_20261114", runName, { variantLabel });
    const [baseline, optimizer] = experimentOptions([run("rollout", "optimizer"), run("itransformer_rel", "itransformer")]);
    expect([baseline.runName, baseline.variantLabel]).toEqual(["iTransformer", null]);
    expect([optimizer.runName, optimizer.variantLabel]).toEqual(["Optimizer", null]);
    const test = { ...run("patchtst_rel", "patchtst"), datasetSplit: "test" as const };
    expect(experimentHeading(test)).toBe("Held-out test — Baselines and the optimizer on the test days · PatchTST");
  });

  it("shows an experiment only of a listed campaign, every other category always", () => {
    expect(isShownCategory(stamped("a/one", "learning_sets_evaluate_20261114", "one"))).toBe(true);
    expect(isShownCategory(stamped("a/one", "a0_random_20260907", "one"))).toBe(false);
    expect(isShownCategory(optimization)).toBe(true);
    // the browser's campaigns in the list's order, never by id
    const order = experimentGroups(experimentOptions([stamped("r/one", "rollout_test_evaluate_20261114", "one"),
      stamped("b/one", "b22_base_test_evaluate_20261114", "one"), stamped("l/one", "learning_sets_evaluate_20261114", "one")]));
    expect(order.map((group) => group.title)).toEqual(
      ["Learning's sets", "Base model on the test days", "Baselines and the optimizer on the test days"]);
    expect(() => experimentOptions([stamped("a/one", "a0_random_20260907", "one")])).toThrow("not shown");
  });

  it("lists a campaign's runs where the campaign list puts them: Experiments only Learning's sets", () => {
    const learning = stamped("l/one", "learning_sets_evaluate_20261114", "one");
    const base = stamped("g/base", "b22_base_test_evaluate_20261114", "b22_base", { variantLabel: "sample 0" });
    const baseline = stamped("r/itr", "rollout_test_evaluate_20261114", "itransformer_rel", { variantLabel: "itransformer" });
    const optimizer = stamped("r/opt", "rollout_test_evaluate_20261114", "rollout", { variantLabel: "optimizer" });
    const categories = [learning, base, baseline, optimizer, prediction, optimization];
    expect(categoriesForResultSource(categories, "experiment")).toEqual([learning]);
    expect(categoriesForResultSource(categories, "prediction")).toEqual([base, baseline, prediction]);
    expect(categoriesForResultSource(categories, "optimization")).toEqual([optimizer, optimization]);
    // the Prediction and Optimization pickers name a campaign's category by its run, any other by its label
    // the base model's first draw only, named by the run alone (the user, 2026-11-15)
    expect(shownCategoryLabel(base)).toBe("Base model");
    expect(isShownCategory(base)).toBe(true);
    expect(isShownCategory(stamped("g/base1", "b22_base_test_evaluate_20261114", "b22_base",
      { variantLabel: "sample 1" }))).toBe(false);
    expect(shownCategoryLabel(baseline)).toBe("iTransformer");
    expect(shownCategoryLabel(optimizer)).toBe("Optimizer");
    expect(shownCategoryLabel(optimization)).toBe("Runway target (constrained)");
  });
});

describe("the category kept across an airport change", () => {
  /** A Learning's-sets category of run ``id`` at the airport ``airport`` (its directory differs by airport). */
  function setCategory(airport: string, id: string, split: "train" | "val" = "val"): ComparisonCategory {
    const base = experiment(split);
    return { ...base, key: `${airport}_${id}_${split}`, dir: `${airport}_${id}_${split}`,
             experiment: { ...base.experiment!, id } };
  }

  it("keeps the experiment, its split, then its campaign, then its result source", () => {
    const kept = setCategory("KRDU", "sets/case_1", "train");
    const other = setCategory("KMSY", "sets/case_7");
    const sameRun = [setCategory("KMSY", "sets/case_1", "val"), setCategory("KMSY", "sets/case_1", "train")];
    // Prediction comes first in the file, as the base model's test category does at every airport
    expect(categoryKeptAcrossAirports([prediction, other, ...sameRun], kept)).toBe(sameRun[1]);
    expect(categoryKeptAcrossAirports([prediction, optimization, other], kept)).toBe(other);
    const otherCampaign = { ...other, experiment: { ...other.experiment!, group: "qualitative_cases_d308_r9_20261115" } };
    const learningSet = setCategory("KMSY", "sets/case_9");
    expect(categoryKeptAcrossAirports([prediction, otherCampaign, learningSet], kept)).toBe(learningSet);
  });

  it("keeps the same directory and the result source of a category without an experiment", () => {
    expect(categoryKeptAcrossAirports([prediction, optimization], optimization)).toBe(optimization);
    const otherOptimization = { ...optimization, key: "fitted", dir: "fitted" };
    expect(categoryKeptAcrossAirports([prediction, otherOptimization], optimization)).toBe(otherOptimization);
  });

  it("opens the first category when nothing was shown or the new airport has none of its kind", () => {
    expect(categoryKeptAcrossAirports([optimization, prediction], null)).toBe(optimization);
    expect(categoryKeptAcrossAirports([optimization], prediction)).toBe(optimization);
  });
});
