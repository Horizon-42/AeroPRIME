/**
 * EvaluationSummary.tsx
 * ---------------------
 * The Evaluate card of the result in view (the user, 2026-11-15: layered, short, nothing said twice, no notes block):
 * a few headline rows, the rest folded in groups below them, and an info button that explains the measures in
 * general terms — never one result or experiment. The picker above names the result, so the card does not repeat it.
 *   • observed       — the landing check of the recorded flights;
 *   • optimization   — solver outcome and error to the target (an optimizer batch);
 *   • data-driven    — a model's or a campaign's tracks: outcome, ADE / FDE against the observed flight.
 *
 * Observed summary metrics arrive with the bounded trajectory response; its large fixed report is fetched only when
 * Details opens. Modelled categories first read their immutable comparison index; Details then follows the exact
 * report filename committed by that index.
 */

import { useEffect, useMemo, useState } from "react";
import { useApp } from "../context/AppContext";
import {
  OBSERVED_CATEGORY_KEY,
  OBSERVED_EVALUATION_REPORT_FILE,
  airportEvaluationReportUrl,
  isComparisonIndex,
  type ComparisonCategory,
  type EvaluationBatchStats,
  type OptimizationStats,
  type PredictionAccuracyStats,
} from "../data/airportData";
import { isEvaluationReport, type EvaluationReport } from "../data/evaluationReport";
import type { ObservedEvaluationSummary } from "../data/observedTracks";
import { useComparisonCategories } from "../hooks/useComparisonCategories";
import {
  categoryResultSource,
  type ComparisonCategoryKind,
  experimentHeading,
  isExperimentCategory,
} from "../utils/trajectoryResultSources";
import { fetchComparisonIndex } from "../data/comparisonFetch";
import { fetchJson, isMissingJsonAsset } from "../utils/fetchJson";
import { formatDuration, formatPercent } from "../utils/flightListFormat";
import EvaluationReportWindow from "./EvaluationReportWindow";
import NotesToggle, { NotesList } from "./training/NotesToggle";

type EvaluationKind = "observed" | "optimization" | "dataDriven";

interface LoadedSummary {
  key: string;
  reportFile: string;
  stats: OptimizationStats | null;
  prediction: PredictionAccuracyStats | null;
  evaluation: EvaluationBatchStats | null;
  report: EvaluationReport | null;
  /** Groups that passed on another runway than the observed flight's (status `otherRunway`, AV40). */
  otherRunway: number;
  /** Groups that passed on the observed flight's runway (status `solved`), and every group (a recorded track). */
  passed: number;
  tracks: number;
}

interface SummaryRow {
  label: string;
  value: string;
  pending: boolean;
}

interface PresentationSection {
  title: string;
  rows: SummaryRow[];
}

/** What the card shows: the headline rows, the folded groups below them, and the Details window's title. The picker
 *  above already names the result, so the card repeats neither its source nor its name. */
interface Presentation {
  reportTitle: string;
  reportContext: string;
  rows: SummaryRow[];
  sections: PresentationSection[];
}

function formatMetres(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return `${Math.round(value)} m`;
}

function row(label: string, value: string, available: boolean): SummaryRow {
  return { label, value, pending: !available };
}

function formatMetrePair(
  first: number | null | undefined,
  second: number | null | undefined,
): string {
  const firstValue = first == null || !Number.isFinite(first) ? "—" : Math.round(first);
  const secondValue = second == null || !Number.isFinite(second) ? "—" : Math.round(second);
  return `${firstValue} / ${secondValue} m`;
}

function formatRateCount(
  count: number | null | undefined,
  total: number | null | undefined,
): string {
  if (
    count == null ||
    total == null ||
    !Number.isFinite(count) ||
    !Number.isFinite(total) ||
    total <= 0
  ) {
    return "—";
  }
  return `${formatPercent(count / total)} · ${Math.round(count).toLocaleString()}/${Math.round(total).toLocaleString()}`;
}

function formatCount(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? "—" : Math.round(value).toLocaleString();
}

function formatScalar(value: number | null | undefined, unit: string, digits = 1): string {
  return value == null || !Number.isFinite(value) ? "—" : `${value.toFixed(digits)} ${unit}`;
}

/** A row only where the value was published. */
function optionalRow(label: string, value: number | null | undefined, formatted: string): SummaryRow[] {
  return value == null ? [] : [row(label, formatted, true)];
}

function SummaryRows({ rows }: { rows: SummaryRow[] }) {
  return (
    <dl>
      {rows.map((summaryRow) => (
        <div key={summaryRow.label} className="evaluation-summary-row">
          <dt>{summaryRow.label}</dt>
          <dd
            className={summaryRow.pending ? "evaluation-summary-pending" : undefined}
            title={summaryRow.pending ? "Evaluation data is not available" : undefined}
          >
            {summaryRow.value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/**
 * What the measures mean, in general terms: the card's info button lists the entries whose rows the card shows. Never
 * about one experiment or result (the user, 2026-11-15).
 */
const GLOSSARY: { term: string; text: string; labels: string[] }[] = [
  {
    term: "Flights",
    text: "The flights evaluated: those whose observed flight landed and whose recorded track has no fault.",
    labels: ["Flights"],
  },
  {
    term: "Trajectories",
    text: "The trajectories shown and evaluated.",
    labels: ["Trajectories"],
  },
  {
    term: "Solve rate",
    text: "The share of flights for which the optimizer found a trajectory. A flight without one counts as not landed.",
    labels: ["Solve rate"],
  },
  {
    term: "Landing rate (any runway)",
    text: "The share of flights whose trajectory passes the landing check at the threshold of the runway it crossed, " +
      "whichever runway that is.",
    labels: ["Landing rate (any runway)"],
  },
  {
    term: "Pass rate (observed runway)",
    text: "The share that passes the landing check at the threshold of the runway the observed flight landed on.",
    labels: ["Pass rate (observed runway)"],
  },
  {
    term: "Target pass rate and error",
    text: "For an optimizer batch: the share of the solved runs that pass the landing check at the optimizer's " +
      "target (the runway threshold, or the crossing fitted to the observed flight), and the mean distance from it.",
    labels: ["Pass rate (solved)", "Pass rate (fitted target)", "Lateral error to the target (mean)"],
  },
  {
    term: "Landing check",
    text: "At the runway threshold the crossing is checked three times: within half the runway width of the " +
      "centreline, within 22 m of the published glide path, and inside the landing-speed window of the aircraft " +
      "type. Pass: all three pass. Fail: one fails. Indeterminate: none fails but one cannot be judged (no " +
      "published bound or speed for the runway or type, or the crossing cannot be located).",
    labels: ["Pass rate (observed runway)", "Pass rate (3 checks)", "Pass rate (decided)", "Indeterminate",
      "Landing rate (any runway)", "Pass rate (solved)", "Pass rate (fitted target)"],
  },
  {
    term: "ADE",
    text: "Average displacement error: the mean 3D distance between the trajectory and the observed flight at the " +
      "same times.",
    labels: ["ADE mean / p95"],
  },
  {
    term: "FDE",
    text: "Final displacement error: the 3D distance between them at the observed flight's arrival time.",
    labels: ["FDE mean / p95"],
  },
  {
    term: "p95",
    text: "The 95th percentile over the trajectories: 95 % of them are at or below it.",
    labels: ["ADE mean / p95", "FDE mean / p95"],
  },
  {
    term: "Arrival-time error",
    text: "The absolute difference between the arrival times of the trajectory and of the observed flight.",
    labels: ["Arrival-time error (mean)"],
  },
  {
    term: "Threshold crossing found",
    text: "The share of trajectories whose crossing of the runway threshold could be located.",
    labels: ["Threshold crossing found"],
  },
  {
    term: "Lateral / vertical deviation",
    text: "At the threshold: the distance from the runway centreline, and from the height of the published glide " +
      "path.",
    labels: ["Lateral deviation mean / p95", "Vertical deviation mean / p95", "Lateral deviation (mean)",
      "Vertical deviation (mean)"],
  },
];

function glossaryFor(labels: Set<string>) {
  return GLOSSARY.filter((entry) => entry.labels.some((label) => labels.has(label)));
}

function evaluationKind(category: ComparisonCategory): EvaluationKind {
  if (category.key === OBSERVED_CATEGORY_KEY) return "observed";
  // a campaign's flown tracks are judged as tracks wherever Evaluate lists them (the optimizer's test tracks too)
  if (isExperimentCategory(category)) return "dataDriven";
  return categoryResultSource(category) === "optimization" ? "optimization" : "dataDriven";
}

const TRACKS_EVALUATION_TITLE: Record<ComparisonCategoryKind, string> = {
  experiment: "Experiment Evaluation",
  prediction: "Data-Driven Model Evaluation",
  optimization: "Optimization Evaluation",
};

function isFittedAdsbTarget(category: ComparisonCategory): boolean {
  return category.key === "fitted_adsb";
}

function passRateAmongSolved(stats: OptimizationStats | null): number | null {
  const successful = stats?.successful;
  const solved = stats?.solved;
  if (
    successful == null ||
    solved == null ||
    !Number.isFinite(successful) ||
    !Number.isFinite(solved) ||
    solved <= 0
  ) {
    return null;
  }
  return successful / solved;
}

function observedPresentation(report: ObservedEvaluationSummary | null): Presentation {
  const eventRate = report?.observed?.event_estimated_rate;
  const counts = report?.verdict_counts;
  const total = report?.total;
  // A row whose speed could not be judged composes to indeterminate: it counts against the pass rate and is never a
  // failed flight — hence the decided rate and the indeterminate share beside it.
  return {
    reportTitle: "Ground Truth Evaluation Report",
    reportContext: "Observed ADS-B trajectories",
    rows: [
      row("Pass rate (3 checks)", formatRateCount(counts?.pass, total), counts != null),
      row("Pass rate (decided)", formatRateCount(counts?.pass, counts ? counts.pass + counts.fail : null),
        counts != null),
      row("Indeterminate", formatRateCount(counts?.indeterminate, total), counts != null),
    ],
    sections: [{
      title: "At the threshold",
      rows: [
        row("Threshold crossing found", formatPercent(eventRate ?? null), eventRate != null),
        row("Lateral deviation (mean)", formatMetres(report?.lateral_m?.mean), report?.lateral_m?.mean != null),
        row("Vertical deviation (mean)", formatMetres(report?.vertical_m?.mean_abs),
          report?.vertical_m?.mean_abs != null),
      ],
    }],
  };
}

function optimizationPresentation(
  category: ComparisonCategory,
  stats: OptimizationStats | null,
): Presentation {
  const fitted = isFittedAdsbTarget(category);
  const solveRate = stats?.solveRate;
  const targetPassRate = passRateAmongSolved(stats);
  return {
    reportTitle: "Optimization Evaluation Report",
    reportContext: category.label,
    rows: [
      row("Solve rate", formatPercent(solveRate ?? null), solveRate != null),
      row(fitted ? "Pass rate (fitted target)" : "Pass rate (solved)", formatPercent(targetPassRate),
        targetPassRate != null),
      row("Lateral error to the target (mean)", formatMetres(stats?.avgStateErrorM), stats?.avgStateErrorM != null),
      row("Flight time (mean)", formatDuration(stats?.avgTimeS ?? null), stats?.avgTimeS != null),
    ],
    sections: [],
  };
}

function predictionPresentation(
  category: ComparisonCategory,
  prediction: PredictionAccuracyStats | null,
  evaluation: EvaluationBatchStats | null,
  loaded: LoadedSummary | null,
): Presentation {
  // A records publication counts the flights of the selection (its `flights`): the landing rate over them is the
  // thesis's (a landing on any runway; a flight with no track does not land); the optimizer's solve rate too. Its
  // tracks are then the solve rate's count, never a row of their own.
  const selected = category.experiment?.flights;
  const counted = selected != null && loaded !== null;
  const outcomeRows = selected == null
    ? [
      row("Trajectories", formatCount(prediction?.flights), prediction?.flights != null),
      row("Pass rate (observed runway)", formatRateCount(evaluation?.successful, evaluation?.total),
        evaluation?.successful != null && evaluation?.total != null),
    ]
    : [
      row("Flights", formatCount(selected), true),
      ...(categoryResultSource(category) === "optimization"
        ? [row("Solve rate", formatRateCount(loaded?.tracks, selected), counted)]
        : []),
      row("Landing rate (any runway)",
        formatRateCount(loaded === null ? null : loaded.passed + loaded.otherRunway, selected), counted),
      row("Pass rate (observed runway)", formatRateCount(loaded?.passed, selected), counted),
    ];
  const raw = prediction?.rawKinematics?.predicted;
  const lateral = evaluation?.lateralM;
  const vertical = evaluation?.verticalM;
  const otherRunway = loaded?.otherRunway ?? 0;
  const sections = [
    {
      title: "Accuracy",
      rows: [
        ...optionalRow("ADE median / max", prediction?.adeM?.median,
          formatMetrePair(prediction?.adeM?.median, prediction?.adeM?.max)),
        ...optionalRow("FDE median / max", prediction?.fdeM?.median,
          formatMetrePair(prediction?.fdeM?.median, prediction?.fdeM?.max)),
        ...optionalRow("Arrival endpoint error mean / p95", prediction?.arrivalEndpointErrorM?.mean,
          formatMetrePair(prediction?.arrivalEndpointErrorM?.mean, prediction?.arrivalEndpointErrorM?.p95)),
        ...optionalRow("Cross-track p95 (mean per flight)", prediction?.crossTrackP95M?.mean,
          formatMetres(prediction?.crossTrackP95M?.mean)),
        ...optionalRow("Altitude p95 (mean per flight)", prediction?.altitudeP95M?.mean,
          formatMetres(prediction?.altitudeP95M?.mean)),
      ],
    },
    {
      title: "At the threshold",
      rows: [
        row("Threshold crossing found", formatRateCount(evaluation?.measured, evaluation?.total),
          evaluation?.measured != null && evaluation?.total != null && evaluation.total > 0),
        // with the landing rate shown, a pass on another runway is in it; without, it is counted here
        ...(selected == null && otherRunway > 0
          ? [row("Passed on another runway", formatCount(otherRunway), true)]
          : []),
        ...(evaluation?.indeterminate ? [row("Indeterminate", formatCount(evaluation.indeterminate), true)] : []),
        ...optionalRow("Lateral deviation mean / p95", lateral?.mean, formatMetrePair(lateral?.mean, lateral?.p95)),
        ...optionalRow("Vertical deviation mean / p95", vertical?.mean_abs,
          formatMetrePair(vertical?.mean_abs, vertical?.p95_abs)),
      ],
    },
    {
      title: "Timing",
      rows: [
        ...optionalRow("Arrival-time error p95", prediction?.finalTimeS?.p95Abs,
          formatScalar(prediction?.finalTimeS?.p95Abs, "s")),
        ...optionalRow("Arrival-time bias", prediction?.finalTimeS?.meanSigned,
          formatScalar(prediction?.finalTimeS?.meanSigned, "s")),
        ...optionalRow("Flight time (mean)", evaluation?.finalTimeS?.mean,
          formatScalar(evaluation?.finalTimeS?.mean, "s")),
      ],
    },
    {
      title: "Kinematics (p95)",
      rows: [
        ...optionalRow("Position–velocity consistency", raw?.positionVelocityRmseMps?.p95,
          formatScalar(raw?.positionVelocityRmseMps?.p95, "m/s")),
        ...optionalRow("Heading consistency", raw?.headingConsistencyP95Deg?.p95,
          formatScalar(raw?.headingConsistencyP95Deg?.p95, "deg")),
        ...optionalRow("Turn rate", raw?.turnRateP95DegS?.p95, formatScalar(raw?.turnRateP95DegS?.p95, "deg/s")),
        ...optionalRow("Acceleration", raw?.accelerationP95Mps2?.p95,
          formatScalar(raw?.accelerationP95Mps2?.p95, "m/s²")),
        ...optionalRow("Jerk", raw?.jerkP95Mps3?.p95, formatScalar(raw?.jerkP95Mps3?.p95, "m/s³")),
      ],
    },
  ].filter((section) => section.rows.length > 0);

  return {
    reportTitle: `${TRACKS_EVALUATION_TITLE[categoryResultSource(category)]} Report`,
    // an experiment's stamped label carries paths and fingerprints: its names instead (AV3)
    reportContext: isExperimentCategory(category) ? experimentHeading(category) : category.label,
    rows: [
      ...outcomeRows,
      row("ADE mean / p95", formatMetrePair(prediction?.adeM?.mean, prediction?.adeM?.p95),
        prediction?.adeM?.mean != null && prediction?.adeM?.p95 != null),
      row("FDE mean / p95", formatMetrePair(prediction?.fdeM?.mean, prediction?.fdeM?.p95),
        prediction?.fdeM?.mean != null && prediction?.fdeM?.p95 != null),
      ...optionalRow("Arrival-time error (mean)", prediction?.finalTimeS?.mae,
        formatScalar(prediction?.finalTimeS?.mae, "s")),
    ],
    sections,
  };
}

export default function EvaluationSummary({
  observedEvaluation = null,
}: {
  observedEvaluation?: ObservedEvaluationSummary | null;
}) {
  const {
    activeAirportCode,
    trajectoryComparison,
    trajectoryComparisonCategory,
  } = useApp();
  const { categories } = useComparisonCategories(activeAirportCode);
  const category = trajectoryComparison
    ? categories.find((candidate) => candidate.dir === trajectoryComparisonCategory) ?? null
    : categories.find((candidate) => candidate.key === OBSERVED_CATEGORY_KEY) ?? null;
  const sourceKey =
    activeAirportCode && category
      ? `${activeAirportCode}/${category.dir}/${category.key}`
      : null;

  const [loaded, setLoaded] = useState<LoadedSummary | null>(null);
  const [cachedReport, setCachedReport] =
    useState<{ key: string; report: EvaluationReport } | null>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setOpen(false);
    setError(null);
    setLoading(false);
    setLoaded(null);
    if (!activeAirportCode || !category || !sourceKey) return;

    let cancelled = false;
    const kind = evaluationKind(category);
    if (kind === "observed") {
      setLoaded({
        key: sourceKey,
        reportFile: OBSERVED_EVALUATION_REPORT_FILE,
        stats: null,
        prediction: null,
        evaluation: null,
        report: null,
        otherRunway: 0,
        passed: 0,
        tracks: 0,
      });
    } else {
      setLoading(true);
      fetchComparisonIndex(activeAirportCode, category.dir)
        .then((data) => {
          if (!isComparisonIndex(data)) {
            throw new Error(
              `comparison index for ${activeAirportCode}/${category.dir} does not use ` +
                "comparison-v2-generation",
            );
          }
          if (cancelled) return;
          setLoaded({
            key: sourceKey,
            reportFile: data.evaluationReport,
            stats: data.optimization ?? null,
            prediction: data.prediction ?? null,
            evaluation: data.evaluation ?? null,
            report: null,
            otherRunway: data.groups.filter((group) => group.status === "otherRunway").length,
            passed: data.groups.filter((group) => group.status === "solved").length,
            tracks: data.groups.length,
          });
        })
        .catch((fetchError) => {
          if (cancelled) return;
          setError(
            isMissingJsonAsset(fetchError)
              ? "No evaluation data is published for this category."
              : String(fetchError instanceof Error ? fetchError.message : fetchError),
          );
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }

    return () => {
      cancelled = true;
    };
  }, [activeAirportCode, category, sourceKey]);

  const presentation = useMemo<Presentation>(() => {
    if (!category) return { reportTitle: "Evaluation Report", reportContext: "", rows: [], sections: [] };
    const kind = evaluationKind(category);
    if (kind === "observed") {
      return observedPresentation(observedEvaluation);
    }
    if (kind === "dataDriven") {
      return predictionPresentation(
        category,
        loaded?.key === sourceKey ? loaded.prediction : null,
        loaded?.key === sourceKey ? loaded.evaluation : null,
        loaded?.key === sourceKey ? loaded : null,
      );
    }
    return optimizationPresentation(
      category,
      loaded?.key === sourceKey ? loaded.stats : null,
    );
  }, [category, loaded, observedEvaluation, sourceKey]);

  const currentLoaded = loaded?.key === sourceKey ? loaded : null;
  const reportKey =
    sourceKey && currentLoaded
      ? `${sourceKey}/${currentLoaded.reportFile}`
      : null;
  const report =
    currentLoaded?.report ??
    (cachedReport && cachedReport.key === reportKey ? cachedReport.report : null);
  const detailsAvailable = category?.resultSource !== "experiment";
  const glossary = glossaryFor(new Set(
    [...presentation.rows, ...presentation.sections.flatMap((section) => section.rows)].map((r) => r.label)));

  function openDetails() {
    if (
      !activeAirportCode ||
      !category ||
      !loaded ||
      loaded.key !== sourceKey ||
      !reportKey
    ) {
      return;
    }
    setError(null);
    if (report) {
      setOpen(true);
      return;
    }
    setLoading(true);
    fetchJson<unknown>(
      airportEvaluationReportUrl(
        activeAirportCode,
        category.dir,
        loaded.reportFile,
      ),
    )
      .then((data) => {
        if (!isEvaluationReport(data)) {
          throw new Error("evaluation report is malformed");
        }
        setCachedReport({ key: reportKey, report: data });
        setOpen(true);
      })
      .catch((fetchError) => {
        setError(
          isMissingJsonAsset(fetchError)
            ? "No evaluation report is published for this category."
            : String(fetchError instanceof Error ? fetchError.message : fetchError),
        );
      })
      .finally(() => setLoading(false));
  }

  return (
    <section className="evaluation-summary" aria-label="Evaluation">
      <div className="evaluation-summary-head">
        <h4>Evaluation</h4>
        {detailsAvailable ? (
          <button
            type="button"
            className="evaluation-summary-details"
            onClick={openDetails}
            disabled={!loaded || loaded.key !== sourceKey || loading}
            title="Open the full evaluation report (per-flight results and charts)"
          >
            {loading ? "Loading…" : "Details"}
          </button>
        ) : null}
        {/* the Learning view's ⓘ, at the head's right end as there (one per block, its notes a list below) */}
        {glossary.length > 0 ? (
          <NotesToggle label="What the measures mean">
            <NotesList items={glossary.map((entry) => ({ key: entry.term, name: entry.term, text: entry.text }))} />
          </NotesToggle>
        ) : null}
      </div>
      <SummaryRows rows={presentation.rows} />
      {presentation.sections.map((section) => (
        <details key={section.title} className="evaluation-summary-section">
          <summary>{section.title}</summary>
          <SummaryRows rows={section.rows} />
        </details>
      ))}
      {error ? <p className="evaluation-summary-error">{error}</p> : null}
      {open && report ? (
        <EvaluationReportWindow
          report={report}
          title={presentation.reportTitle}
          subtitle={`${activeAirportCode ?? ""} · ${presentation.reportContext} · ${report.total} trajectories`}
          onClose={() => setOpen(false)}
        />
      ) : null}
    </section>
  );
}
