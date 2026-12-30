/**
 * ComparisonLegendList.tsx
 * ------------------------
 * The comparison legend: one switch per path kind the category draws and the outcome colours that override a kind's
 * colour. Used by the Evaluate task's trajectory options.
 */

import { useApp } from "../context/AppContext";
import { comparisonKindLabel, type ComparisonLegendModel } from "../utils/comparisonLegend";
import {
  COMPARISON_KIND_ALPHA,
  COMPARISON_STATUS_STYLES,
  comparisonKindSwatch,
} from "../utils/trajectoryRenderModel";

export default function ComparisonLegendList({ legend }: { legend: ComparisonLegendModel }) {
  const { trajectoryComparisonKinds, setTrajectoryComparisonKind } = useApp();
  const statuses = legend.statuses;
  return (
    <div className="control-panel-comparison-kinds" aria-label="Comparison trajectory legend">
      {legend.kinds.map((kind) => (
        <span key={kind} className="comparison-legend-kind">
          <label>
            <input
              type="checkbox"
              checked={trajectoryComparisonKinds[kind]}
              onChange={(event) => setTrajectoryComparisonKind(kind, event.target.checked)}
            />
            {/* Opacity, not just hue: "Predicted" and "Predictor input" draw the same
                outcome colours and are told apart by their alpha alone, so the swatch
                has to carry that alpha too. Same source the paths are drawn with. */}
            <i style={{
              background: comparisonKindSwatch(kind, legend.lossScene),
              opacity: COMPARISON_KIND_ALPHA[kind],
            }} />
            {comparisonKindLabel(kind)}
          </label>
        </span>
      ))}
      {statuses.length > 0 ? (
        <div className="control-panel-comparison-statuses" aria-label="Outcome colour overrides">
          <span className="control-panel-comparison-status-title">Outcome colours</span>
          {statuses.map((status) => {
            const style = COMPARISON_STATUS_STYLES[status];
            return (
              <span key={status} className="control-panel-comparison-status-row">
                <i style={{ background: style.color, opacity: style.alpha }} />
                {style.label}
              </span>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}
