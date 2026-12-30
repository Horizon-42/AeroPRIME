/**
 * ExperimentDetails.tsx
 * ---------------------
 * What one published experiment run IS: its campaign, its names and every parameter as a named row
 * under its section (`run_naming.run_parameter_rows`). The intent registry's text is not shown: it is
 * written in Chinese, and the frontend shows no Chinese (the user, 2026-11-09; AV63). The experiment browser's detail
 * pane; the Evaluate panel shows no copy of it (the user, 2026-11-15: nothing said twice). Only what a reader can read
 * is shown (`utils/shownValue`: no checkpoint, no row named in code or valued a path, a fingerprint, an id or a lone
 * letter; a truth value in words — the user, 2026-11-14/15: "用户能看懂吗？").
 */

import type { ExperimentParameterRow } from "../data/airportData";
import { isShownRow, readableValue } from "../utils/shownValue";
import type { ExperimentOption } from "../utils/trajectoryResultSources";

/** Rows grouped by section, sections in the order the publisher emitted them. */
function parameterSections(rows: ExperimentParameterRow[]): [string, ExperimentParameterRow[]][] {
  const sections = new Map<string, ExperimentParameterRow[]>();
  for (const row of rows) {
    sections.set(row.section, [...(sections.get(row.section) ?? []), row]);
  }
  return [...sections.entries()];
}

function ParameterSection({ title, rows }: { title: string; rows: ExperimentParameterRow[] }) {
  return (
    <section className="experiment-details-section" aria-label={title}>
      <h5>{title}</h5>
      <dl>
        {rows.map((row) => (
          <div key={row.name} className="experiment-details-row">
            <dt>{row.name}</dt>
            <dd>{readableValue(row.value)}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

export default function ExperimentDetails({ experiment }: { experiment: ExperimentOption }) {
  const sections = parameterSections(experiment.parameters.filter(isShownRow));

  return (
    <div className="experiment-details">
      <header className="experiment-details-header">
        <span className="experiment-details-group">{experiment.groupTitle}</span>
        <h4>{experiment.runName}</h4>
        {experiment.variantLabel ? (
          <p className="experiment-details-variant">{experiment.variantLabel}</p>
        ) : null}
      </header>

      {sections.length === 0 ? (
        // Published before the structured rows existed: the flat run name is all there is.
        <p className="experiment-details-legacy">{experiment.label}</p>
      ) : (
        <div className="experiment-details-parameters">
          {sections.map(([title, rows]) => <ParameterSection key={title} title={title} rows={rows} />)}
        </div>
      )}
    </div>
  );
}
