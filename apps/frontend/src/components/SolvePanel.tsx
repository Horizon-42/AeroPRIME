/**
 * SolvePanel.tsx
 * --------------
 * The Solve task's dock (design `docs/apps/frontend/38-solve-view.md` §4; laid out by the user, 2026-11-03): four steps in
 * the order they are done, each showing only what that step needs.
 *
 *   1. Scene — once one is picked, one summary line and "Change scene", which opens the list (length, an aircraft-count
 *      filter, Random, 80 cards a page); a pick closes it.
 *   2. Aircraft — a READ-ONLY list (colour, callsign, type, when it enters, what is set about it); a click selects the
 *      aircraft on the globe. "Edit initial state…" opens the one place where anything is edited (`SolveEditor`).
 *   3. Solve — the two-tier model's model and draw (none for the optimizer), Solve; the optimizer's progress and Cancel.
 *      A solve collapses the editor to its header (the set-up stays one click away).
 *   4. Result — after a solve: landed of all, losses, the time; a card an aircraft.
 *
 * Both solvers fly the same scene with the same edits. The bottom bar plays only an answer (`solvePlayable`).
 * The page names no training stage: the models are named as the Learning view names them, Base Model, Single Command
 * and All Commanded (`SOLVE_MODEL_LABELS`; the user, 2026-11-02 and 2026-11-14).
 */

import { useEffect, useMemo, useState } from "react";
import { useApp } from "../context/AppContext";
import {
  OPTIMIZER_FITTINGS,
  OPTIMIZER_FITTING_LABELS,
  SOLVE_MODELS,
  SOLVE_MODEL_LABELS,
  SOLVE_SPANS_S,
  editInTrainedRange,
  editsForMode,
  isNoEdit,
  solveColorOf,
  solveOutcomeLabel,
  utcClock,
  utcDay,
  NO_TRAINED_EDIT,
  type OptimizerFitting,
  type SolveMode,
  type SolveModel,
  type SolveScene,
  type SolveSolver,
  type SolveSpanS,
} from "../data/solve";
import { useSolveSession, type SolveSession } from "../hooks/useSolveSession";
import { useSolveSceneLayer } from "../hooks/useSolveSceneLayer";
import { EnglishNumberInput } from "./PilotInitialStateOverlay";
import SolveEditor, { type SolveEditorState } from "./SolveEditor";
import { publishSolveSceneTime } from "../wind/windStores";

/** The scene cards shown at a time. */
const SCENES_SHOWN = 80;

/** Mounted in the Solve task only (`WorkbenchLeftDock`). */
export default function SolvePanel({ mode, solver }: { mode: SolveMode; solver: SolveSolver }) {
  const { activeAirportCode, setSolvePlayable, windOn } = useApp();
  const session = useSolveSession(activeAirportCode, true, mode, solver, windOn);
  const sceneValue = session.scene.status === "ready" ? session.scene.value : null;
  const [editor, setEditor] = useState<SolveEditorState>("closed");
  const [showLabels, setShowLabels] = useState(false);   // off until switched on (the user, 2026-11-22)

  // the bottom bar plays only an answer
  const playable = session.answer !== null;
  useEffect(() => { setSolvePlayable(playable); }, [playable, setSolvePlayable]);
  useEffect(() => () => setSolvePlayable(false), [setSolvePlayable]);
  // the wind layer shows the recorded wind at the scene's takeover time (`WindScene`)
  useEffect(() => {
    publishSolveSceneTime(sceneValue === null ? null : { airport: sceneValue.airport, t0Utc: sceneValue.t0Utc });
  }, [sceneValue]);
  useEffect(() => () => publishSolveSceneTime(null), []);
  // another scene: the editor closes with the old one
  useEffect(() => { setEditor("closed"); }, [session.anchor]);

  useSolveSceneLayer({
    enabled: true,
    scene: sceneValue,
    shown: session.shown,
    showTraffic: mode !== "single",
    mode,
    controlled: session.controlled,
    edits: session.edits,
    free: session.free,
    selected: session.selected,
    editing: editor === "open",
    showLabels,
    answer: session.answer,
    onSelect: session.select,
    onEdit: session.setEdit,
  });

  const solve = () => {
    if (editor === "open") setEditor("collapsed");
    session.solve();
  };

  return (
    <div className="pilot-panel solve-panel">
      <LineStatus session={session} />
      <SceneStep session={session} scene={sceneValue} />
      {session.scene.status === "loading" ? <p className="solve-note">Loading the scene…</p> : null}
      {session.scene.status === "error" ? <p className="pilot-error" role="alert">{session.scene.error}</p> : null}
      {sceneValue ? (
        <>
          <AircraftStep session={session} scene={sceneValue} mode={mode} editor={editor}
            onEdit={() => setEditor("open")} showLabels={showLabels} onShowLabels={setShowLabels} />
          <SolveStep session={session} scene={sceneValue} solver={solver} onSolve={solve} />
          <Result session={session} scene={sceneValue} />
          {editor !== "closed" ? (
            <SolveEditor session={session} scene={sceneValue} mode={mode} solver={solver} state={editor} onState={setEditor} />
          ) : null}
        </>
      ) : null}
    </div>
  );
}

function LineStatus({ session }: { session: SolveSession }) {
  const { lines, line } = session;
  if (lines.status === "error") {
    return <p className="pilot-error" role="alert">The backend does not answer: {lines.error}</p>;
  }
  if (line === null) return <p className="solve-note">Asking for the models…</p>;
  if (line.state === "failed") {
    return (
      <div className="solve-row">
        <p className="pilot-error" role="alert">The models could not open: {line.error}</p>
        <button type="button" className="solve-chip-button" onClick={session.reopen}>Try again</button>
      </div>
    );
  }
  if (line.state !== "ready") {
    return (
      <p className="solve-note solve-opening" role="status">
        Loading the models…
      </p>
    );
  }
  return null;
}

function StepHead({ n, title, children }: { n: number; title: string; children?: React.ReactNode }) {
  return (
    <div className="solve-section-head">
      <h4><span className="solve-step">{n}</span>{title}</h4>
      {children}
    </div>
  );
}

function SceneStep({ session, scene }: { session: SolveSession; scene: SolveScene | null }) {
  const [least, setLeast] = useState(1);
  const [first, setFirst] = useState(0);
  // the list is open while no scene is picked, and on "Change scene" until a pick or Done
  const [browsing, setBrowsing] = useState(false);
  const scenes = session.scenes.status === "ready" ? session.scenes.value : [];
  const kept = useMemo(() => scenes.filter((s) => s.aircraft >= least), [scenes, least]);
  const picked = scenes.find((s) => s.anchor === session.anchor) ?? null;
  const pick = (anchor: string) => {
    session.pickScene(anchor);
    setBrowsing(false);
  };
  const pickRandom = () => {
    if (kept.length === 0) return;
    const index = Math.floor(Math.random() * kept.length);
    setFirst(Math.floor(index / SCENES_SHOWN) * SCENES_SHOWN);
    pick(kept[index].anchor);
  };
  if (session.scenes.status === "idle") return null;
  const listOpen = browsing || session.anchor === null;
  return (
    <section className="solve-section" aria-label="Scene">
      <StepHead n={1} title="Scene">
        {listOpen && session.anchor !== null ? (
          <button type="button" className="solve-chip-button" onClick={() => setBrowsing(false)}>Done</button>
        ) : null}
      </StepHead>
      {!listOpen && picked ? (
        <div className="solve-summary-row">
          <span className="solve-summary-text" title={picked.anchor}>
            <span><strong>{picked.callsign}</strong> · {picked.aircraft} aircraft{scene ? ` · ${scene.spanS / 60} min` : ""}</span>
            <span className="solve-muted">{utcDay(picked.row0Utc)} {utcClock(picked.row0Utc)} UTC</span>
          </span>
          <button type="button" className="solve-chip-button" onClick={() => setBrowsing(true)}>Change scene</button>
        </div>
      ) : null}
      {listOpen ? (
        <>
          <div className="solve-row">
            <label className="solve-field">
              <span>Length</span>
              <select className="pilot-select-input" value={session.spanS}
                onChange={(event) => session.setSpanS(Number(event.target.value) as SolveSpanS)}>
                {SOLVE_SPANS_S.map((span) => <option key={span} value={span}>{span / 60} min</option>)}
              </select>
            </label>
            <label className="solve-field">
              <span>Aircraft</span>
              <select className="pilot-select-input" value={least}
                onChange={(event) => { setLeast(Number(event.target.value)); setFirst(0); }}>
                {[1, 2, 3, 4, 6].map((n) => <option key={n} value={n}>{n === 1 ? "any" : `${n} or more`}</option>)}
              </select>
            </label>
            <button type="button" className="solve-chip-button" onClick={pickRandom} disabled={kept.length === 0}
              title="A random scene of those listed">Random</button>
          </div>
          {session.scenes.status === "loading" ? <p className="solve-note">Loading the scenes…</p> : null}
          {session.scenes.status === "error" ? <p className="pilot-error" role="alert">{session.scenes.error}</p> : null}
          {session.scenes.status === "ready" ? (
            <>
              <ul className="solve-cards" role="listbox" aria-label="Scenes">
                {kept.slice(first, first + SCENES_SHOWN).map((s) => (
                  <li key={s.anchor} role="option" aria-selected={s.anchor === session.anchor}
                    className={`solve-card${s.anchor === session.anchor ? " selected" : ""}`}
                    onClick={() => pick(s.anchor)} title={s.anchor}>
                    <span className="solve-card-line">{s.callsign} · {s.type} · {s.runways.join(", ")}</span>
                    <span className="solve-card-detail">
                      {utcDay(s.row0Utc)} {utcClock(s.row0Utc)} · {s.aircraft} aircraft
                      {s.takenOver ? ` (${s.takenOver} in the air)` : ""}
                    </span>
                  </li>
                ))}
              </ul>
              <div className="solve-pager">
                <span>{kept.length === 0 ? "No scene" : `${first + 1}–${Math.min(first + SCENES_SHOWN, kept.length)} of ${kept.length}`}</span>
                <button type="button" disabled={first === 0} onClick={() => setFirst(Math.max(0, first - SCENES_SHOWN))}>‹</button>
                <button type="button" disabled={first + SCENES_SHOWN >= kept.length} onClick={() => setFirst(first + SCENES_SHOWN)}>›</button>
              </div>
            </>
          ) : null}
        </>
      ) : null}
    </section>
  );
}

function AircraftStep({ session, scene, mode, editor, onEdit, showLabels, onShowLabels }: {
  session: SolveSession; scene: SolveScene; mode: SolveMode; editor: SolveEditorState; onEdit: () => void;
  showLabels: boolean; onShowLabels: (shown: boolean) => void;
}) {
  // what the mode sends (an edit it does not fly is not shown as one)
  const sent = session.controlled === null ? {} : editsForMode(mode, scene, session.controlled, session.edits);
  const header = mode === "multiAll" ? "Aircraft — all controlled" : mode === "multiOne"
    ? "Aircraft — one controlled" : "Aircraft — flies alone";
  return (
    <section className="solve-section" aria-label="Aircraft">
      <StepHead n={2} title={header}>
        <label className="solve-switch solve-switch-small" title="Callsigns, landings and losses on the globe">
          <input type="checkbox" checked={showLabels} onChange={(event) => onShowLabels(event.target.checked)} />
          <span>Labels</span>
        </label>
      </StepHead>
      <ul className="solve-aircraft" role="listbox" aria-label="Aircraft of the scene">
        {scene.aircraft.map((aircraft) => {
          const edit = sent[aircraft.key] ?? NO_TRAINED_EDIT;
          const isControlled = aircraft.key === session.controlled;
          const shownHere = mode !== "single" || isControlled;
          const outside = !editInTrainedRange(aircraft.start, edit, scene.reference, scene.trainedRange);
          return (
            <li key={aircraft.key} role="option" aria-selected={aircraft.key === session.selected}
              className={`solve-aircraft-row${aircraft.key === session.selected ? " selected" : ""}${shownHere ? "" : " dimmed"}`}
              onClick={() => session.select(aircraft.key)}>
              <span className="solve-swatch" style={{ background: solveColorOf(scene, aircraft.key) }} />
              <span className="solve-aircraft-name">{aircraft.callsign}</span>
              <span className="solve-aircraft-type">{aircraft.type}</span>
              {mode !== "multiAll" && isControlled ? <span className="solve-tag solve-tag-controlled">controlled</span> : null}
              {aircraft.role === "takenOver" ? <span className="solve-tag" title="In the air when the scene starts">in air</span> : null}
              {edit.runway !== null ? <span className="solve-tag" title="Runway pinned">{edit.runway}</span> : null}
              {!isNoEdit(edit) ? <span className={`solve-tag${outside ? " solve-tag-outside" : ""}`}>{outside ? "untrained" : "edited"}</span> : null}
              <span className="solve-aircraft-role">
                {aircraft.role === "anchor" ? "0 s" : `${aircraft.entryOffsetS + edit.entryShiftS > 0 ? "+" : ""}${Math.round(aircraft.entryOffsetS + edit.entryShiftS)} s`}
              </span>
            </li>
          );
        })}
      </ul>
      {mode !== "single" && scene.recorded.length > 0 ? (
        <p className="solve-hint">{scene.recorded.length} more aircraft fly their records (pink).</p>
      ) : null}
      <button type="button" className="solve-wide-button" onClick={onEdit} disabled={editor === "open"}>
        {editor === "open" ? "Editing the initial state…" : "Edit initial state…"}
      </button>
    </section>
  );
}

function SolveStep({ session, scene, solver, onSolve }: {
  session: SolveSession; scene: SolveScene; solver: SolveSolver; onSolve: () => void;
}) {
  const twoTier = solver === "twoTier";
  return (
    <section className="solve-section" aria-label="Solve">
      <StepHead n={3} title="Solve" />
      {twoTier ? <div className="solve-row">
        <label className="solve-field solve-field-grow">
          <span>Model</span>
          <select className="pilot-select-input" value={session.model}
            onChange={(event) => session.setModel(event.target.value as SolveModel)}>
            {SOLVE_MODELS.map((m) => <option key={m} value={m}>{SOLVE_MODEL_LABELS[m]}</option>)}
          </select>
        </label>
        <label className="solve-field solve-field-seed" title="The model draws its instructions at random: another sample, another flight">
          <span>Sample</span>
          <EnglishNumberInput value={session.seed} min={0} max={9999} step="1" disabled={false}
            onCommit={(value) => session.setSeed(Math.round(value))} />
        </label>
      </div> : <OptimizerSettingsFields session={session} />}
      <div className="solve-row">
        <button type="button" className="solve-go" onClick={onSolve}
          disabled={session.running || session.line?.state !== "ready" || session.controlled === null}>
          {session.running ? "Solving…" : "Solve"}
        </button>
        {session.running && !twoTier ? (
          <button type="button" className="solve-chip-button" onClick={session.cancel}>Cancel</button>
        ) : null}
      </div>
      {session.running ? <RunningStatus session={session} solver={solver} /> : null}
      {session.solveError ? <p className="pilot-error" role="alert">{session.solveError}</p> : null}
      <p className="solve-hint">
        The {twoTier ? "model" : "optimizer"} takes over at {utcClock(scene.t0Utc)} UTC, after {scene.observationS} s of
        observed flight.{twoTier ? "" : " It flies each aircraft to its runway threshold (no go-around); a scene of several aircraft takes minutes."}
      </p>
    </section>
  );
}

/** The state nodes a control segment the page offers: the optimizer's own choice (null; at most 16), or 1 to 16. */
const SUBSTEP_CHOICES = Array.from({ length: 16 }, (_, i) => i + 1);

/** The optimizer's settings: the collocation method on one line; the mesh and IPOPT's cap folded under one chip, whose
 *  title says what they are set to. */
function OptimizerSettingsFields({ session }: { session: SolveSession }) {
  const [open, setOpen] = useState(false);
  const settings = session.optimizerSettings;
  const set = (change: Partial<typeof settings>) => session.setOptimizerSettings({ ...settings, ...change });
  const substeps = settings.stateSubsteps === null ? "auto" : String(settings.stateSubsteps);
  return (
    <>
      <div className="solve-row">
        <label className="solve-field solve-field-grow" title={OPTIMIZER_FITTING_LABELS[settings.fitting].title}>
          <span>Collocation</span>
          <select className="pilot-select-input" value={settings.fitting}
            onChange={(event) => set({ fitting: event.target.value as OptimizerFitting })}>
            {OPTIMIZER_FITTINGS.map((f) => (
              <option key={f} value={f} title={OPTIMIZER_FITTING_LABELS[f].title}>{OPTIMIZER_FITTING_LABELS[f].short}</option>
            ))}
          </select>
        </label>
        <button type="button" className="solve-chip-button" aria-expanded={open} onClick={() => setOpen(!open)}
          title={`Mesh and solver: ${settings.nSegPerPhase} segments a leg, ${substeps} substeps, at most ${settings.maxIterations} IPOPT iterations`}>
          Mesh {open ? "▾" : "▸"}
        </button>
      </div>
      {open ? (
        <div className="solve-row">
          <label className="solve-field" title="Control segments in each procedure leg">
            <span>Segments / leg</span>
            <EnglishNumberInput value={settings.nSegPerPhase} min={1} max={20} step="1" disabled={false}
              onCommit={(value) => set({ nSegPerPhase: Math.max(1, Math.round(value)) })} />
          </label>
          <label className="solve-field" title="State nodes in each control segment; auto: about one every 3 s, at most 16. Fewer than auto lets the replay drift from the plan">
            <span>Substeps</span>
            <select className="pilot-select-input" value={substeps}
              onChange={(event) => set({ stateSubsteps: event.target.value === "auto" ? null : Number(event.target.value) })}>
              <option value="auto">auto</option>
              {SUBSTEP_CHOICES.map((n) => <option key={n} value={String(n)}>{n}</option>)}
            </select>
          </label>
          <label className="solve-field" title="IPOPT's iteration cap for each solve">
            <span>Max iterations</span>
            <EnglishNumberInput value={settings.maxIterations} min={1} max={100000} step="100" disabled={false}
              onCommit={(value) => set({ maxIterations: Math.max(1, Math.round(value)) })} />
          </label>
        </div>
      ) : null}
    </>
  );
}

/** Who is computing, what (the optimizer's job phase and count), and for how long, to a tenth of a second. */
function RunningStatus({ session, solver }: { session: SolveSession; solver: SolveSolver }) {
  const [nowMs, setNowMs] = useState(Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNowMs(Date.now()), 100);
    return () => window.clearInterval(timer);
  }, []);
  const { progress, runningSinceMs } = session;
  const seconds = runningSinceMs === null ? 0 : Math.max(0, (nowMs - runningSinceMs) / 1000);
  const counted = progress?.total ? ` · ${progress.done} of ${progress.total} aircraft done` : "";
  const what = solver === "twoTier"
    ? `${SOLVE_MODEL_LABELS[session.model]}: computing`
    : `Optimizer: ${progress ? progress.phase : "starting"}${counted}`;
  return <p className="solve-note" role="status">{what} · {seconds.toFixed(1)} s</p>;
}

function Result({ session, scene }: { session: SolveSession; scene: SolveScene }) {
  const answer = session.answer;
  if (answer === null) return null;
  const landed = answer.aircraft.filter((a) => a.outcome === "landed").length;
  const losses = answer.aircraft.filter((a) => a.loss !== null).length;
  const callsignOf = (key: string | null) => key === null ? "another aircraft"
    : answer.aircraft.find((a) => a.key === key)?.callsign ?? answer.recorded.find((t) => t.key === key)?.callsign ?? key;
  return (
    <section className="solve-section solve-result" aria-label="Result">
      <StepHead n={4} title="Result" />
      <p className="solve-summary" role="status">
        <strong>{answer.solver === "twoTier" ? SOLVE_MODEL_LABELS[answer.model] : "Optimizer"}</strong> — {landed} of{" "}
        {answer.aircraft.length} landed
        {losses ? `, ${losses} lost separation` : ""} · computed in {answer.computeS.toFixed(1)} s.
        Press play on the bar below.
      </p>
      <ul className="solve-cards">
        {answer.aircraft.map((a) => {
          const failed = a.outcome !== "landed";
          const flownS = a.times[a.times.length - 1] - a.startUtc;
          return (
            <li key={a.key} className={`solve-card${a.key === session.selected ? " selected" : ""}`}
              onClick={() => session.select(a.key)} title={`${a.outcome}${a.goArounds ? ` · ${a.goArounds} go-around(s)` : ""}`}>
              <span className="solve-card-line">
                <span className="solve-swatch" style={{ background: solveColorOf(scene, a.key) }} />
                {a.callsign} · <span className={failed ? "solve-failed" : "solve-landed"}>{solveOutcomeLabel(a.outcome)}</span>
                {a.landing ? ` ${a.landing.runway} at ${utcClock(a.landing.utc)}` : ""}
              </span>
              <span className="solve-card-detail">
                Flew {Math.round(flownS)} s from {utcClock(a.startUtc)}.{" "}
                {a.loss ? `Lost separation with ${callsignOf(a.loss.other)} at ${utcClock(a.loss.utc)}. ` : ""}
                {a.givenRows ? "Flew its record to the scene's start. " : ""}
                {a.goArounds ? `${a.goArounds} go-around${a.goArounds > 1 ? "s" : ""}. ` : ""}
                {a.trained || answer.solver === "optimizer" ? "" : "Started outside the trained range."}
              </span>
            </li>
          );
        })}
        {answer.solver === "optimizer" ? answer.notFlown.map((n) => (
          <li key={n.key} className="solve-card" title={n.reason}>
            <span className="solve-card-line">
              <span className="solve-swatch" style={{ background: solveColorOf(scene, n.key) }} />
              {n.callsign} · <span className="solve-failed">Not flown</span>
            </span>
            <span className="solve-card-detail">Flew its record: {n.reason}</span>
          </li>
        )) : null}
      </ul>
    </section>
  );
}
