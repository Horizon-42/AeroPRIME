/**
 * SolveTaskHeader.tsx
 * -------------------
 * The Solve task's two choices (design `docs/apps/frontend/38-solve-view.md` §4, the user 2026-11-02): the MODE — one
 * aircraft alone, one aircraft controlled in its recorded traffic, every aircraft controlled — and the SOLVER — the
 * optimizer, or the two-tier model (its model is chosen in its panel: Base Model, Single Command, All Commanded).
 * Both solvers fly the same scene with the same edits (`SolvePanel`).
 */

import { SOLVE_MODES, SOLVE_MODE_LABELS, type SolveMode, type SolveSolver } from "../data/solve";

export const SOLVE_SOLVER_LABELS: Record<SolveSolver, { short: string; title: string }> = {
  twoTier: { short: "Two-tier model", title: "A learned model issues ATC instructions; an autopilot flies them" },
  optimizer: { short: "Optimizer", title: "A trajectory optimizer (direct collocation) solves the flight" },
};

function Segmented<T extends string>({ label, value, options, onChange }: {
  label: string;
  value: T;
  options: ReadonlyArray<{ value: T; short: string; title: string }>;
  onChange: (value: T) => void;
}) {
  return (
    <div className="solve-segmented" role="radiogroup" aria-label={label}>
      <span className="solve-segmented-label">{label}</span>
      <div className="solve-segmented-buttons">
        {options.map((option) => (
          <button key={option.value} type="button" role="radio" aria-checked={option.value === value}
            className={option.value === value ? "active" : ""} title={option.title}
            onClick={() => onChange(option.value)}>
            {option.short}
          </button>
        ))}
      </div>
    </div>
  );
}

export default function SolveTaskHeader({ mode, onMode, solver, onSolver }: {
  mode: SolveMode;
  onMode: (mode: SolveMode) => void;
  solver: SolveSolver;
  onSolver: (solver: SolveSolver) => void;
}) {
  return (
    <div className="solve-task-header">
      <Segmented label="Mode" value={mode} onChange={onMode}
        options={SOLVE_MODES.map((m) => ({ value: m, ...SOLVE_MODE_LABELS[m] }))} />
      <Segmented label="Solver" value={solver} onChange={onSolver}
        options={(["twoTier", "optimizer"] as const).map((s) => ({ value: s, ...SOLVE_SOLVER_LABELS[s] }))} />
    </div>
  );
}
