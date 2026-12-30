/**
 * ModelSettings.tsx
 * -----------------
 * The models in the sentence bar's notes (the user, 2026-11-14), for a round of a post-training set: one line naming the
 * start (the tabs say only "Start") and the campaign of the rounds, and a switch that opens the post-trained models of
 * the airport side by side (`trainingSettings`): a column per model (each base model, each campaign, a campaign a
 * published one starts from), the set's own marked, a row per size, training hyperparameter or loss weight, the rows
 * whose models differ marked. A click on a setting or a model says what it is
 * on the line under the table. The comparison floats above the bar (it does not make the bar taller), as wide as its
 * table; only the table scrolls (its head, the model headers, the row names and the line under it stay in sight); × or
 * the switch closes it. The three indexes (B, C, D) are read only while it is open.
 */

import { useState } from "react";
import useTrainingPriorIndex from "../../hooks/useTrainingPriorIndex";
import useTrainingWindowIndex from "../../hooks/useTrainingWindowIndex";
import { trainingModelColumns, trainingSettingRows } from "../../data/trainingSettings";
import { directoryName, runName } from "../../data/trainingSetNames";
import { TRAINING_SET_KIND_NAME } from "../../data/trainingText";
import { startName, type TrainingWindowModel, type TrainingWindowStart } from "../../data/trainingWindowSample";

function startText(start: TrainingWindowStart | null): string {
  return start === null ? "the base model" : startName(start);
}

export default function ModelSettings({ airport, model }: { airport: string; model: TrainingWindowModel }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="training-models">
      <span>
        Start: {model.start === null ? startText(null) : <code>{startText(model.start)}</code>} · rounds of <code>{runName(model.campaign)}</code> ·{" "}
        <button type="button" className="training-details-link-inline" aria-expanded={open} onClick={() => setOpen((was) => !was)}>
          {open ? "Hide the models' settings" : "Compare the models' settings ›"}
        </button>
      </span>
      {open ? <ModelComparison airport={airport} current={model.campaign} onClose={() => setOpen(false)} /> : null}
    </div>
  );
}

/** An index when it is read, else null (its problem is said under the table). */
function readyIndex<T>(state: { status: "loading" } | { status: "absent" } | { status: "invalid"; problem: string } | { status: "ready"; index: T }) {
  return state.status === "ready" ? state.index : null;
}

function ModelComparison({ airport, current, onClose }: { airport: string; current: string; onClose: () => void }) {
  const b = useTrainingPriorIndex(airport);
  const c = useTrainingWindowIndex(airport, "C");
  const d = useTrainingWindowIndex(airport, "D");
  const [said, setSaid] = useState<{ key: string; text: string } | null>(null);
  const head = (
    <header className="training-models-head">
      <span>The models' settings</span>
      <button type="button" aria-label="Close the models' settings" onClick={onClose}>×</button>
    </header>
  );
  if (b.status === "loading" || c.status === "loading" || d.status === "loading") {
    return <div className="training-models-compare" role="region" aria-label="The models' settings">{head}<p className="training-models-line">Loading the models…</p></div>;
  }
  const problems = [b, c, d].flatMap((state) => (state.status === "invalid" ? [state.problem] : []));
  const columns = trainingModelColumns({ B: readyIndex(b), C: readyIndex(c), D: readyIndex(d) }, TRAINING_SET_KIND_NAME, startText);
  const { groups, unrecorded } = trainingSettingRows(columns);
  const notRecorded = columns.filter((column) => !column.recorded).map((column) => column.name);
  const say = (key: string, text: string) => setSaid((was) => (was?.key === key ? null : { key, text }));
  const mark = (index: number) => (columns[index].id === directoryName(current) ? "current" : undefined);

  return (
    <div className="training-models-compare" role="region" aria-label="The models' settings">
      {head}
      <div className="training-models-scroll">
        <table>
          <thead>
            <tr>
              <td />
              {columns.map((column, index) => (
                <th key={column.id} scope="col" className={mark(index)}>
                  <button type="button" aria-pressed={said?.key === column.id} onClick={() => say(column.id, column.detail)}>
                    <span className="training-models-kind">{TRAINING_SET_KIND_NAME[column.kind]}</span>
                    <span>{column.rounds}</span>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          {groups.map((group) => (
            <tbody key={group.title}>
              <tr className="training-models-group"><th scope="rowgroup" colSpan={columns.length + 1}>{group.title}</th></tr>
              {group.rows.map((row) => (
                <tr key={row.key} className={row.differs ? "differs" : undefined}>
                  <th scope="row">
                    <button type="button" aria-pressed={said?.key === row.key} onClick={() => say(row.key, `${row.label}: ${row.meaning}`)}>
                      {row.label}
                    </button>
                  </th>
                  {row.cells.map((cell, index) => (
                    <td key={columns[index].id} className={mark(index)}
                      title={cell !== null ? undefined : columns[index].recorded ? "not a setting of this model's training" : "not recorded in this model's sets"}>
                      {cell ?? "—"}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          ))}
        </table>
      </div>
      <p className="training-models-line" aria-live="polite">
        {said?.text ?? "Click a setting or a model for what it is. A brighter row: the models differ; —: not a setting of that model's training."}
      </p>
      {unrecorded.length + notRecorded.length + problems.length === 0 ? null : (
        <p className="training-models-line">
          {unrecorded.length === 0 ? "" : `Held by no model here: ${unrecorded.join(", ")}. `}
          {notRecorded.length === 0 ? "" : `Not recorded in their sets (exported before the settings were): ${notRecorded.join(", ")}. `}
          {problems.map((problem) => `An index cannot be read: ${problem} `).join("")}
        </p>
      )}
    </div>
  );
}
