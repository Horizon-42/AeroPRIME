import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { COMPARISON_INDEX_SCHEMA_VERSION, type ComparisonCategory, type ComparisonIndex } from "../../data/airportData";
import {
  EVALUATION_REPORT_SCHEMA_VERSION,
  type EvaluationReport,
} from "../../data/evaluationReport";
import type { ObservedEvaluationSummary } from "../../data/observedTracks";

const { appState, categoryState, fetchJsonMock } = vi.hoisted(() => ({
  appState: {
    activeAirportCode: "KRDU" as string | null,
    trajectoryComparison: false,
    trajectoryComparisonCategory: "observed" as string | null,
  },
  categoryState: {
    categories: [] as ComparisonCategory[],
  },
  fetchJsonMock: vi.fn(),
}));

vi.mock("../../context/AppContext", () => ({ useApp: () => appState }));
vi.mock("../../hooks/useComparisonCategories", () => ({
  useComparisonCategories: () => ({ categories: categoryState.categories, status: "ready" }),
}));
vi.mock("../../utils/fetchJson", () => ({
  fetchJson: fetchJsonMock,
  isMissingJsonAsset: (error: unknown) => String(error).includes("missing"),
}));

import { forgetComparisonIndexes } from "../../data/comparisonFetch";
import EvaluationSummary from "../EvaluationSummary";

const OBSERVED: ComparisonCategory = {
  key: "observed",
  label: "Observed ADS-B",
  dir: "observed",
  groups: 0,
  constrained: false,
};
const FITTED: ComparisonCategory = {
  key: "fitted_adsb",
  label: "Fitted ADS-B crossing",
  dir: "fitted_adsb",
  groups: 10,
  constrained: false,
};
const RUNWAY_CONSTRAINED: ComparisonCategory = {
  key: "runway_cons",
  label: "Runway target (constrained)",
  dir: "runway_cons",
  groups: 10,
  constrained: true,
};
const PREDICTED: ComparisonCategory = {
  key: "prediction_itr_full_val",
  label: "Predicted (iTransformer, full, validation split)",
  dir: "prediction_itr_full_val",
  groups: 10,
  constrained: false,
  datasetSplit: "val",
  resultSource: "prediction",
};
const EXPERIMENT: ComparisonCategory = {
  key: "experiment_run_val",
  label: "Validation — Experiment run",
  dir: "experiment_run_val",
  groups: 10,
  constrained: false,
  datasetSplit: "val",
  resultSource: "experiment",
  experiment: {
    id: "campaign/stage/run",
    group: "learning_sets_evaluate_20261114",
    checkpoint: "campaign/stage/run/checkpoint.pt",
    label: "run · control · seed 1337",
    model: "itransformer",
    predictionOutput: "control",
    seed: 1337,
  },
};

const METHODOLOGY = {
  terminal_vertical: {
    reference: "LTP elevation MSL + published FAS TCH",
    trajectory_altitude_datum: "msl",
    target_context_tolerance_m: 0.01,
    common_rnav_terminal_acceptance: {
      standard_id: "icao_doc_9613_rnp_apch_fas_22m",
      lower_m: -22,
      upper_m: 22,
      source: {
        document: "ICAO Doc 9613",
        location: "Volume II, Part C, Chapter 5, Section A, §5.3.4.4.7",
        use: "common RNAV terminal vertical bound",
      },
      claim_boundary:
        "terminal final-approach geometry; not touchdown or landing certification",
    },
  },
};

const REPORT: EvaluationReport = {
  schema_version: EVALUATION_REPORT_SCHEMA_VERSION,
  methodology: METHODOLOGY, assessment_contexts: [], subject: "optimized",
  total: 10,
  measured: 8,
  solved: 8,
  solve_rate: 0.8,
  successful: 6,
  failed: 2,
  indeterminate: 2,
  verdict_counts: { pass: 6, fail: 2, indeterminate: 2 },
  success_rate: 0.6,
  lateral_m: { mean: 12.4, p95: 30, max: 40 },
  vertical_m: { mean_signed: 1.2, mean_abs: 4.6, p95_abs: 7, max_abs: 9 },
  speed_result_counts: { pass: 6, fail: 2, indeterminate: 2 },
  crossing_speed_ms: { mean: 70.2, p95: 74.8, max: 75.9 },
  final_time_s: { mean: 305, min: 250, max: 360 },
  reference: null,
  trajectories: [],
};

const OBSERVED_REPORT: EvaluationReport = {
  ...REPORT,
  subject: "observed",
  measured: 8,
  solved: 10,
  solve_rate: 1,
  observed: {
    denominator: "arrival_candidates_excluding_not_landing",
    event_denominator: 10,
    event_estimated: 8,
    event_unavailable: 2,
    event_estimated_rate: 0.8,
    excluded_not_landing: 3,
  },
};

const OBSERVED_SUMMARY: ObservedEvaluationSummary = {
  total: OBSERVED_REPORT.total,
  verdict_counts: OBSERVED_REPORT.verdict_counts,
  observed: OBSERVED_REPORT.observed ?? null,
  lateral_m: OBSERVED_REPORT.lateral_m,
  vertical_m: OBSERVED_REPORT.vertical_m,
};

const INDEX: ComparisonIndex = {
  schemaVersion: COMPARISON_INDEX_SCHEMA_VERSION,
  generation: "batch123",
  epoch: "2026-04-01T08:00:00+00:00",
  startHidden: true,
  referenceSource: "canonicalObserved",
  groups: [],
  optimization: {
    total: 10,
    solved: 8,
    failed: 2,
    solveRate: 0.8,
    successful: 6,
    successRate: 0.6,
    avgStateErrorM: 12.4,
    avgTimeS: 305,
  },
  evaluationReport: "evaluation_report_batch123.json",
};

function metric(label: string): HTMLElement {
  return screen.getByText(label).closest(".evaluation-summary-row") as HTMLElement;
}

describe("EvaluationSummary", () => {
  beforeEach(() => {
    forgetComparisonIndexes();
    appState.activeAirportCode = "KRDU";
    appState.trajectoryComparison = false;
    appState.trajectoryComparisonCategory = OBSERVED.dir;
    categoryState.categories = [OBSERVED, FITTED, RUNWAY_CONSTRAINED, PREDICTED, EXPERIMENT];
    fetchJsonMock.mockReset();
  });

  // a test read's group: its status is its verdict on the observed flight's runway, or a pass on another runway
  const testGroup = (name: string, status: ComparisonIndex["groups"][number]["status"]) => ({
    group: `${name}_17L`, flightId: name, runway: "17L", airport: "KSMF", status, finalTimeS: 200,
    initialState: null, entities: [`pred-${name}_17L`], czml: "c.czml",
    ...(status === "otherRunway" ? { landedRunway: "17R", observedRunwayVerdict: "fail" as const } : {}),
  });

  /** The general terms the card's info button lists, in order. */
  function glossaryTerms(): string[] {
    fireEvent.click(screen.getByRole("button", { name: "What the measures mean" }));
    const list = document.querySelector("dl.training-notes-list") as HTMLElement;
    return [...list.querySelectorAll("dt")].map((term) => term.textContent ?? "");
  }

  it("shows the recorded flights' landing check: the rates in the head, the threshold folded below", async () => {
    render(<EvaluationSummary observedEvaluation={OBSERVED_SUMMARY} />);

    expect(screen.getByRole("region", { name: "Evaluation" })).toBeTruthy();
    expect(within(metric("Pass rate (3 checks)")).getByText("60.0% · 6/10")).toBeTruthy();
    // 6 pass / (6 pass + 2 fail) and 2 indeterminate / 10: the pass rate's two companions
    expect(within(metric("Pass rate (decided)")).getByText("75.0% · 6/8")).toBeTruthy();
    expect(within(metric("Indeterminate")).getByText("20.0% · 2/10")).toBeTruthy();
    const threshold = screen.getByText("At the threshold").closest("details") as HTMLDetailsElement;
    expect(threshold.open).toBe(false);
    expect(within(threshold).getByText("80.0%")).toBeTruthy();
    expect(within(metric("Lateral deviation (mean)")).getByText("12 m")).toBeTruthy();
    expect(within(metric("Vertical deviation (mean)")).getByText("5 m")).toBeTruthy();
    expect(fetchJsonMock).not.toHaveBeenCalled();
  });

  it("has no notes block and repeats neither the source nor the result's name", async () => {
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = EXPERIMENT.dir;
    fetchJsonMock.mockResolvedValue({ ...INDEX, prediction: { flights: 10 } } satisfies ComparisonIndex);
    render(<EvaluationSummary />);

    await screen.findByText("10");
    expect(screen.queryByText(/notes/i)).toBeNull();
    expect(screen.queryByText(/Learning's sets/)).toBeNull();
    expect(screen.queryByText(/Experiment Evaluation/)).toBeNull();
  });

  it("explains only the measures it shows, in general terms, behind its info button", async () => {
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = PREDICTED.dir;
    fetchJsonMock.mockResolvedValue({
      ...INDEX,
      prediction: { flights: 10, adeM: { mean: 1755.6, p95: 4656.2 }, fdeM: { mean: 2082.4, p95: 6002.1 } },
      evaluation: { total: 10, measured: 8, successful: 6, successRate: 0.6 },
    } satisfies ComparisonIndex);
    render(<EvaluationSummary />);
    await screen.findByText("1756 / 4656 m");

    expect(screen.queryByText(/Average displacement error/)).toBeNull();        // closed until asked
    expect(glossaryTerms()).toEqual(["Trajectories", "Pass rate (observed runway)", "Landing check", "ADE", "FDE", "p95",
      "Threshold crossing found"]);
    expect(screen.getByText(/Average displacement error/)).toBeTruthy();
    expect(screen.queryByText("Solve rate")).toBeNull();
  });

  it("returns to the ground truth when comparison is off", async () => {
    appState.trajectoryComparison = false;
    appState.trajectoryComparisonCategory = FITTED.dir;
    render(<EvaluationSummary observedEvaluation={OBSERVED_SUMMARY} />);

    expect(await screen.findByText("Pass rate (3 checks)")).toBeTruthy();
    expect(fetchJsonMock).not.toHaveBeenCalled();
  });

  it("shows an optimizer batch's solve rate and its pass rate among the solved", async () => {
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = FITTED.dir;
    fetchJsonMock.mockResolvedValue(INDEX);
    render(<EvaluationSummary />);

    expect(await within(await screen.findByText("Solve rate").then((label) =>
      label.closest(".evaluation-summary-row") as HTMLElement)).findByText("80.0%")).toBeTruthy();
    expect(within(metric("Pass rate (fitted target)")).getByText("75.0%")).toBeTruthy();
    expect(within(metric("Lateral error to the target (mean)")).getByText("12 m")).toBeTruthy();
    expect(within(metric("Flight time (mean)")).getByText("5:05")).toBeTruthy();
  });

  it("shows a model's tracks: the headline rows, and four folded groups", async () => {
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = EXPERIMENT.dir;
    fetchJsonMock.mockResolvedValue({
      ...INDEX,
      datasetSplit: "val",
      prediction: {
        flights: 10,
        finalTimeS: { mae: 58.1, p95Abs: 120.2, meanSigned: -4.3 },
        adeM: { median: 1200, mean: 1755.6, p95: 4656.2, max: 9012 },
        fdeM: { median: 1500, mean: 2082.4, p95: 6002.1, max: 10024 },
        arrivalEndpointErrorM: { median: 900, mean: 1200, p95: 3500, max: 7000 },
        crossTrackP95M: { mean: 700, p95: 1800 },
        altitudeP95M: { mean: 90, p95: 210 },
        rawKinematics: { predicted: { positionVelocityRmseMps: { p95: 3.2 }, jerkP95Mps3: { p95: 0.8 } } },
      },
      evaluation: {
        total: 10, measured: 8, solved: 10, successful: 6, successRate: 0.6, indeterminate: 2,
        lateralM: { mean: 12.4, p95: 30 }, verticalM: { mean_abs: 4.6, p95_abs: 7 }, finalTimeS: { mean: 305 },
      },
    } satisfies ComparisonIndex);
    render(<EvaluationSummary />);

    expect(await within(await screen.findByText("Trajectories").then((label) =>
      label.closest(".evaluation-summary-row") as HTMLElement)).findByText("10")).toBeTruthy();
    expect(within(metric("Pass rate (observed runway)")).getByText("60.0% · 6/10")).toBeTruthy();
    expect(within(metric("ADE mean / p95")).getByText("1756 / 4656 m")).toBeTruthy();
    expect(within(metric("FDE mean / p95")).getByText("2082 / 6002 m")).toBeTruthy();
    expect(within(metric("Arrival-time error (mean)")).getByText("58.1 s")).toBeTruthy();
    const groups = [...document.querySelectorAll("details.evaluation-summary-section")] as HTMLDetailsElement[];
    expect(groups.map((group) => group.querySelector("summary")?.textContent))
      .toEqual(["Accuracy", "At the threshold", "Timing", "Kinematics (p95)"]);
    expect(groups.every((group) => !group.open)).toBe(true);
    expect(within(metric("ADE median / max")).getByText("1200 / 9012 m")).toBeTruthy();
    expect(within(metric("Threshold crossing found")).getByText("80.0% · 8/10")).toBeTruthy();
    expect(within(metric("Indeterminate")).getByText("2")).toBeTruthy();
    expect(within(metric("Lateral deviation mean / p95")).getByText("12 / 30 m")).toBeTruthy();
    expect(within(metric("Jerk")).getByText("0.8 m/s³")).toBeTruthy();
    // the pass rate holds the verdicts: no counts of them beside it
    expect(screen.queryByText(/Successful terminal verdicts|Failed terminal verdicts/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Details" })).toBeNull();
  });

  it("counts a pass on another runway in the threshold group when no landing rate is shown", async () => {
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = EXPERIMENT.dir;
    fetchJsonMock.mockResolvedValue({
      ...INDEX,
      groups: [testGroup("A", "otherRunway"), testGroup("B", "otherRunway"), testGroup("C", "solved")],
      evaluation: { solved: 3, successful: 1, successRate: 1 / 3 },
    } satisfies ComparisonIndex);
    render(<EvaluationSummary />);

    expect(await within(await screen.findByText("Passed on another runway").then((label) =>
      label.closest(".evaluation-summary-row") as HTMLElement)).findByText("2")).toBeTruthy();
  });

  it("judges the optimizer's test tracks over the selection's flights, with its solve rate", async () => {
    const optimizerTest: ComparisonCategory = {
      ...EXPERIMENT,
      key: "experiment_rollout_test",
      dir: "experiment_rollout_test",
      datasetSplit: "test",
      experiment: { id: "rollout/rollout", group: "rollout_test_evaluate_20261114", checkpoint: "recipe.json",
                    label: "rollout", runName: "rollout", flights: 4 },
    };
    categoryState.categories = [optimizerTest];
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = optimizerTest.dir;
    fetchJsonMock.mockResolvedValue({
      ...INDEX,
      groups: [testGroup("A", "solved"), testGroup("B", "solved"), testGroup("C", "offTarget")],
      prediction: { flights: 3, adeM: { mean: 6455, p95: 11215 }, fdeM: { mean: 590, p95: 3893 } },
    } satisfies ComparisonIndex);
    render(<EvaluationSummary />);

    expect(await within(await screen.findByText("Solve rate").then((label) =>
      label.closest(".evaluation-summary-row") as HTMLElement)).findByText("75.0% · 3/4")).toBeTruthy();
    expect(within(metric("Flights")).getByText("4")).toBeTruthy();
    expect(within(metric("Landing rate (any runway)")).getByText("50.0% · 2/4")).toBeTruthy();
    // its tracks are the solve rate's count: no row of their own
    expect(screen.queryByText("Trajectories")).toBeNull();
    expect(glossaryTerms()).toContain("Solve rate");
  });

  it("counts a landing on another runway in the landing rate, as the thesis does; no solve rate for a model", async () => {
    const baseTest: ComparisonCategory = {
      ...EXPERIMENT,
      key: "experiment_generation_test",
      dir: "experiment_generation_test",
      datasetSplit: "test",
      experiment: { id: "generation/base/sample_0", group: "b22_base_test_evaluate_20261114", checkpoint: "prior",
                    label: "b22_base", runName: "b22_base", variantLabel: "sample 0", flights: 3 },
    };
    categoryState.categories = [baseTest];
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = baseTest.dir;
    fetchJsonMock.mockResolvedValue({
      ...INDEX,
      groups: [testGroup("A", "solved"), testGroup("B", "otherRunway"), testGroup("C", "offTarget")],
    } satisfies ComparisonIndex);
    render(<EvaluationSummary />);

    expect(await within(await screen.findByText("Landing rate (any runway)").then((label) =>
      label.closest(".evaluation-summary-row") as HTMLElement)).findByText("66.7% · 2/3")).toBeTruthy();
    expect(within(metric("Pass rate (observed runway)")).getByText("33.3% · 1/3")).toBeTruthy();
    expect(screen.queryByText("Solve rate")).toBeNull();
    expect(screen.queryByText("Passed on another runway")).toBeNull();          // the landing rate holds it
  });

  it("opens observed Details from its fixed report with a subject-aware title", async () => {
    fetchJsonMock.mockResolvedValue(OBSERVED_REPORT);
    render(<EvaluationSummary observedEvaluation={OBSERVED_SUMMARY} />);

    fireEvent.click(await screen.findByRole("button", { name: "Details" }));
    expect(
      await screen.findByRole("dialog", {
        name: "Ground Truth Evaluation Report",
      }),
    ).toBeTruthy();
    expect(fetchJsonMock).toHaveBeenCalledTimes(1);
  });

  it("follows the immutable report named by a modelled category index", async () => {
    appState.trajectoryComparison = true;
    appState.trajectoryComparisonCategory = FITTED.dir;
    fetchJsonMock.mockImplementation((url: string) =>
      url.endsWith("comparison_index.json") ? Promise.resolve(INDEX) : Promise.resolve(REPORT),
    );
    render(<EvaluationSummary />);

    fireEvent.click(await screen.findByRole("button", { name: "Details" }));
    expect(fetchJsonMock).toHaveBeenCalledWith(
      expect.stringContaining("fitted_adsb/evaluation_report_batch123.json"),
    );
    expect(
      await screen.findByRole("dialog", { name: "Optimization Evaluation Report" }),
    ).toBeTruthy();
  });
});
