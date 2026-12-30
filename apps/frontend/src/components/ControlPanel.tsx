/**
 * ControlPanel.tsx
 * ----------------
 * Evaluation-mode trajectory controls: the Trajectories layer toggle and its options
 * (category-aware comparison legend + sample count). Playback transport lives
 * in the bottom bar and airport/runway selection in the top bar; this panel only
 * owns the trajectory-view options.
 *
 * All interactions go through AppContext — this component never touches Cesium.
 */

import { useApp } from "../context/AppContext";
import {
  NO_OBSERVED_VERDICTS,
  type ObservedVerdictFilter,
  type ObservedVerdicts,
} from "../data/observedTracks";
import { OBSERVED_VERDICT_COLORS, OBSERVED_VERDICT_KEYS } from "../utils/observedVerdictColors";
import { useComparisonCategories } from "../hooks/useComparisonCategories";
import { useComparisonLegend } from "../hooks/useComparisonLegend";
import { isDrawableComparisonCategory, type ComparisonCategory } from "../data/airportData";
import { useForcedProcedureDisplay } from "../hooks/useForcedProcedureDisplay";
import ApproachViewToggle from "./ApproachViewToggle";
import ComparisonLegendList from "./ComparisonLegendList";
import ExperimentPicker from "./ExperimentPicker";
import { useEffect, useRef, useState } from "react";
import {
  activeTrajectoryResultSource,
  categoriesForResultSource,
  categoryAccuracyValue,
  categoryForExperimentSplit,
  categoryKeptAcrossAirports,
  experimentOptions,
  experimentSplitName,
  RESULT_ACCURACY_SORT_LABELS,
  shownCategoryLabel,
  sortCategoriesByAccuracy,
  type ResultAccuracySortKey,
  type TrajectoryResultSource,
} from "../utils/trajectoryResultSources";

interface ControlPanelProps {
  /**
   * Gate-verdict tally for the complete runway-eligible observed roster. Optional and
   * defaulted: it drives a legend only, so the panel remains independently testable.
   */
  observedVerdicts?: ObservedVerdicts;
}

export default function ControlPanel({
  observedVerdicts = NO_OBSERVED_VERDICTS,
}: ControlPanelProps) {
  const {
    layers,
    toggleLayer,
    activeAirportCode,
    selectedRunway,
    trajectoryComparison,
    setTrajectoryComparison,
    trajectoryComparisonCategory,
    setTrajectoryComparisonCategory,
    trajectorySampleCount,
    setTrajectorySampleCount,
    thickTrajectories,
    setThickTrajectories,
    observedVerdictFilter,
    setObservedVerdictFilter,
  } = useApp();
  // The sample count plans the trajectory loads (the observed tracks and the comparison's references), so it is a draft
  // while typed and committed when the field is left or Enter is pressed — typing "200" must not plan loads for 2 and 20
  // on the way. Nothing else writes the count, so the draft needs no syncing back. A cleared field is 0 (all tracks);
  // what the browser cannot read as a number ("-", "1e", a typo — its value is then "") or a negative count is refused,
  // the count kept: 0 would load every track. Escape drops the draft.
  const [sampleCountDraft, setSampleCountDraft] = useState<string>(() => String(trajectorySampleCount));
  const commitSampleCount = (field: HTMLInputElement) => {
    const parsed = Number.parseInt(sampleCountDraft, 10);
    if (field.validity.badInput || parsed < 0) {
      setSampleCountDraft(String(trajectorySampleCount));
      return;
    }
    const count = Number.isFinite(parsed) ? parsed : 0;
    setSampleCountDraft(String(count));
    setTrajectorySampleCount(count);
  };
  const sampleCountPending = sampleCountDraft !== String(trajectorySampleCount);
  const { categories: comparisonCategories } = useComparisonCategories(activeAirportCode);
  const drawableComparisonCategories = comparisonCategories.filter(
    isDrawableComparisonCategory,
  );
  const optimizationCategories = categoriesForResultSource(
    drawableComparisonCategories,
    "optimization",
  );
  const predictionCategories = categoriesForResultSource(
    drawableComparisonCategories,
    "prediction",
  );
  const experimentCategories = categoriesForResultSource(
    drawableComparisonCategories,
    "experiment",
  );
  const optimizationTestCategories = optimizationCategories.filter((category) => category.datasetSplit === "test");
  const optimizationOtherCategories = optimizationCategories.filter((category) => category.datasetSplit !== "test");
  const optimizationOption = (category: ComparisonCategory) => (
    <option key={category.key} value={category.dir}>
      {shownCategoryLabel(category)} ({category.groups})
    </option>
  );
  const heldOutTestCategories = predictionCategories.filter(
    (category) => category.datasetSplit === "test",
  );
  const trainingCategories = predictionCategories.filter(
    (category) => category.datasetSplit === "train",
  );
  const otherComparisonCategories = predictionCategories.filter(
    (category) => category.datasetSplit !== "train" && category.datasetSplit !== "test",
  );
  const activeComparisonCategory =
    drawableComparisonCategories.find((c) => c.dir === trajectoryComparisonCategory) ?? null;
  // The category last in view, kept over an airport change: the next airport opens the same kind of result
  // (`categoryKeptAcrossAirports`).
  const lastShownCategory = useRef<ComparisonCategory | null>(null);
  useEffect(() => {
    if (activeComparisonCategory !== null) lastShownCategory.current = activeComparisonCategory;
  }, [activeComparisonCategory]);
  const resultSource = activeTrajectoryResultSource(
    trajectoryComparison,
    activeComparisonCategory,
  );
  // Ranking metric for the result pickers (session-local presentation state). Categories
  // are ranked within their split group; experiments by the split currently in view.
  const [resultSortBy, setResultSortBy] = useState<ResultAccuracySortKey | "default">(
    "default",
  );
  const resultSortKey = resultSortBy === "default" ? null : resultSortBy;
  const activeSplit = activeComparisonCategory?.datasetSplit ?? "val";
  const metricText = (value: number | null | undefined): string | null =>
    resultSortKey && value != null
      ? `${RESULT_ACCURACY_SORT_LABELS[resultSortKey]} ${Math.round(value).toLocaleString()} m`
      : null;
  const metricSuffix = (value: number | null | undefined): string => {
    const text = metricText(value);
    return text ? ` — ${text}` : "";
  };
  const experiments = experimentOptions(experimentCategories, resultSortKey, activeSplit);
  const activeExperimentId = activeComparisonCategory?.experiment?.id ?? "";
  const activeExperimentCategories = experimentCategories.filter(
    (category) => category.experiment?.id === activeExperimentId,
  );
  const comparisonLegend = useComparisonLegend(
    activeAirportCode,
    activeComparisonCategory?.dir ?? null,
    selectedRunway,
    layers.trajectories && trajectoryComparison,
  );

  // A report-only category (notably Observed ADS-B) has no comparison index/CZML and
  // therefore cannot own this selector. Default to the first drawable category and
  // keep the selection valid as airports change.
  useEffect(() => {
    const drawable = comparisonCategories.filter(isDrawableComparisonCategory);
    if (drawable.length === 0) {
      if (trajectoryComparisonCategory !== null) setTrajectoryComparisonCategory(null);
      return;
    }
    const stillValid = drawable.some((c) => c.dir === trajectoryComparisonCategory);
    if (stillValid) return;
    setTrajectoryComparisonCategory(categoryKeptAcrossAirports(drawable, lastShownCategory.current).dir);
  }, [comparisonCategories, trajectoryComparisonCategory, setTrajectoryComparisonCategory]);

  // ── Constraint-scoped procedure display (drive & restore) ────────────────────
  // When the comparison overlay is showing a CONSTRAINED category (the manifest's
  // explicit `constrained` field — its solves enforce the runway's RNAV procedure) and a
  // global landing runway is selected, drive the procedure display on for that runway —
  // the same affordance Optimize gives, so you see the corridors / glidepath the shown
  // solves flew. `forceRunway: null`: the runway IS the user-owned global selectedRunway,
  // so the hook only opens the panel + layer and never touches the runway (it must not
  // fight the top-bar selector nor revert it on exit).
  useForcedProcedureDisplay({
    active:
      layers.trajectories &&
      trajectoryComparison &&
      activeComparisonCategory?.constrained === true &&
      selectedRunway !== null,
    forceRunway: null,
  });

  function selectResultSource(source: TrajectoryResultSource): void {
    if (source === "groundTruth") {
      setTrajectoryComparison(false);
      return;
    }
    const candidates =
      source === "experiment"
        ? experimentCategories
        : source === "optimization"
          ? optimizationCategories
          : predictionCategories;
    const currentStillMatches = candidates.some(
      (category) => category.dir === trajectoryComparisonCategory,
    );
    if (!currentStillMatches) {
      setTrajectoryComparisonCategory(candidates[0]?.dir ?? null);
    }
    setTrajectoryComparison(true);
  }

  return (
    <div className="control-panel">
      <div className="control-panel-approach-view">
        <div className="control-panel-approach-view-row">
          <span>Approach view</span>
          <ApproachViewToggle runwayIdent={selectedRunway} />
        </div>
        {selectedRunway === null ? (
          <p className="control-panel-approach-view-hint">
            No landing runway selected — pick one in the top bar to view its approach view.
          </p>
        ) : null}
      </div>
      <section className="control-panel-trajectory-layer">
        <label>
          <input
            type="checkbox"
            checked={layers.trajectories}
            onChange={() => toggleLayer("trajectories")}
          />
          Trajectories
        </label>

        {layers.trajectories ? (
          <div className="control-panel-trajectory-options" aria-label="Trajectory options">
            <label className="control-panel-airport-selector">
              <span>Result source</span>
              <select
                className="control-panel-airport-selector-input"
                value={resultSource}
                onChange={(event) =>
                  selectResultSource(event.target.value as TrajectoryResultSource)}
              >
                <option value="groundTruth">Ground Truth</option>
                <option value="optimization" disabled={optimizationCategories.length === 0}>
                  Optimization
                </option>
                <option value="prediction" disabled={predictionCategories.length === 0}>
                  Prediction
                </option>
                <option value="experiment" disabled={experimentCategories.length === 0}>
                  Experiments
                </option>
              </select>
            </label>
            {resultSource === "prediction" || resultSource === "experiment" ? (
              <label className="control-panel-airport-selector">
                <span>Sort results</span>
                <select
                  className="control-panel-airport-selector-input"
                  value={resultSortBy}
                  onChange={(event) =>
                    setResultSortBy(event.target.value as ResultAccuracySortKey | "default")}
                >
                  <option value="default">Default (name)</option>
                  {(Object.keys(RESULT_ACCURACY_SORT_LABELS) as ResultAccuracySortKey[]).map(
                    (key) => (
                      <option key={key} value={key}>
                        {RESULT_ACCURACY_SORT_LABELS[key]} (best first)
                      </option>
                    ),
                  )}
                </select>
              </label>
            ) : null}
            {resultSource === "groundTruth" && observedVerdicts.counts ? (
              /* the colour key and its filter; the numbers are the Evaluation card's */
              <div className="control-panel-verdict-legend" aria-label="Approach verdict legend">
                <label className="control-panel-verdict-filter">
                  <span>Landing check</span>
                  <select
                    className="control-panel-airport-selector-input"
                    value={observedVerdictFilter}
                    onChange={(event) =>
                      setObservedVerdictFilter(event.target.value as ObservedVerdictFilter)}
                  >
                    <option value="all">All verdicts</option>
                    <option value="pass">Pass only</option>
                    <option value="fail">Fail only</option>
                    <option value="undecided">Indeterminate only</option>
                  </select>
                </label>
                <div className="control-panel-verdict-keys">
                  {(["pass", "fail", "undecided"] as const).map((verdict) => (
                    <span key={verdict} className="control-panel-verdict-key">
                      <span
                        className="control-panel-verdict-swatch"
                        style={{ background: OBSERVED_VERDICT_COLORS[verdict] }}
                        aria-hidden="true"
                      />
                      {OBSERVED_VERDICT_KEYS[verdict]}
                    </span>
                  ))}
                </div>
                {observedVerdicts.matched < observedVerdicts.total ? (
                  <div className="control-panel-verdict-note">
                    {observedVerdicts.total - observedVerdicts.matched} of {observedVerdicts.total} tracks have no
                    published verdict (drawn as indeterminate).
                  </div>
                ) : null}
              </div>
            ) : null}
            {resultSource === "optimization" ? (
              /* Non-empty by construction: this source is only active while an
                 optimization category is the selected comparison category. */
              <>
                <label className="control-panel-airport-selector">
                  <span>Optimization result</span>
                  <select
                    className="control-panel-airport-selector-input"
                    value={trajectoryComparisonCategory ?? ""}
                    onChange={(event) => setTrajectoryComparisonCategory(event.target.value || null)}
                  >
                    {/* the test tracks in their group, as in the Prediction picker (the user, 2026-11-15) */}
                    {optimizationTestCategories.length > 0 ? (
                      <optgroup label="Test dataset">
                        {optimizationTestCategories.map(optimizationOption)}
                      </optgroup>
                    ) : null}
                    {optimizationTestCategories.length > 0 && optimizationOtherCategories.length > 0 ? (
                      <optgroup label="Other optimization results">
                        {optimizationOtherCategories.map(optimizationOption)}
                      </optgroup>
                    ) : optimizationOtherCategories.map(optimizationOption)}
                  </select>
                </label>
              </>
            ) : null}
            {resultSource === "prediction" ? (
              predictionCategories.length > 0 ? (
                <>
                  <label className="control-panel-airport-selector">
                    <span>Prediction result</span>
                    <select
                      className="control-panel-airport-selector-input"
                      value={trajectoryComparisonCategory ?? ""}
                      onChange={(event) => setTrajectoryComparisonCategory(event.target.value || null)}
                    >
                      {/* Ranked within each split group — cross-split error comparisons
                          are meaningless, so the sort never mixes the groups. */}
                      {heldOutTestCategories.length > 0 ? (
                        <optgroup label="Test dataset">
                          {sortCategoriesByAccuracy(heldOutTestCategories, resultSortKey)
                            .map((category) => (
                              <option key={category.key} value={category.dir}>
                                {shownCategoryLabel(category)} ({category.groups})
                                {resultSortKey
                                  ? metricSuffix(categoryAccuracyValue(category, resultSortKey))
                                  : ""}
                              </option>
                            ))}
                        </optgroup>
                      ) : null}
                      {trainingCategories.length > 0 ? (
                        <optgroup label="Training results (in-sample)">
                          {sortCategoriesByAccuracy(trainingCategories, resultSortKey)
                            .map((category) => (
                              <option key={category.key} value={category.dir}>
                                {shownCategoryLabel(category)} ({category.groups})
                                {resultSortKey
                                  ? metricSuffix(categoryAccuracyValue(category, resultSortKey))
                                  : ""}
                              </option>
                            ))}
                        </optgroup>
                      ) : null}
                      {otherComparisonCategories.length > 0 ? (
                        <optgroup label="Other evaluation results">
                          {sortCategoriesByAccuracy(otherComparisonCategories, resultSortKey)
                            .map((category) => (
                              <option key={category.key} value={category.dir}>
                                {shownCategoryLabel(category)} ({category.groups})
                                {resultSortKey
                                  ? metricSuffix(categoryAccuracyValue(category, resultSortKey))
                                  : ""}
                              </option>
                            ))}
                        </optgroup>
                      ) : null}
                    </select>
                  </label>
                </>
              ) : (
                <p className="control-panel-comparison-empty">
                  No comparison data found for this airport.
                </p>
              )
            ) : null}
            {resultSource === "experiment" ? (
              experimentCategories.length > 0 ? (
                <div className="control-panel-experiment-selectors">
                  <ExperimentPicker
                    experiments={experiments}
                    activeId={activeExperimentId}
                    metricText={metricText}
                    onSelect={(id) => {
                      const next = categoryForExperimentSplit(
                        experimentCategories,
                        id,
                        activeComparisonCategory?.datasetSplit ?? "val",
                      );
                      setTrajectoryComparisonCategory(next?.dir ?? null);
                    }}
                  />
                  <label className="control-panel-airport-selector">
                    <span>Dataset split</span>
                    <select
                      className="control-panel-airport-selector-input"
                      value={activeComparisonCategory?.dir ?? ""}
                      onChange={(event) =>
                        setTrajectoryComparisonCategory(event.target.value || null)}
                    >
                      {activeExperimentCategories.map((category) => (
                        <option key={category.key} value={category.dir}>
                          {experimentSplitName(category.datasetSplit)} ({category.groups})
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              ) : (
                <p className="control-panel-comparison-empty">
                  No experiment trajectories have been published for this airport.
                </p>
              )
            ) : null}
            <label className="control-panel-airport-selector">
              <span>Sample count (0 = all)</span>
              <input
                type="number"
                min={0}
                step={1}
                className="control-panel-airport-selector-input"
                value={sampleCountDraft}
                onChange={(event) => setSampleCountDraft(event.target.value)}
                onBlur={(event) => commitSampleCount(event.currentTarget)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") commitSampleCount(event.currentTarget);
                  if (event.key === "Escape") setSampleCountDraft(String(trajectorySampleCount));
                }}
              />
            </label>
            {sampleCountPending ? (
              <p className="control-panel-pending-hint">Enter to apply · Esc to keep {trajectorySampleCount}</p>
            ) : null}
            <label>
              <input
                type="checkbox"
                checked={thickTrajectories}
                onChange={(event) => setThickTrajectories(event.target.checked)}
              />
              Thick tracks
            </label>
            {trajectoryComparison && activeComparisonCategory ? (
              <ComparisonLegendList legend={comparisonLegend} />
            ) : null}
          </div>
        ) : null}
      </section>
    </div>
  );
}
