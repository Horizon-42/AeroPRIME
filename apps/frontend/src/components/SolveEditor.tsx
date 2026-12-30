/**
 * SolveEditor.tsx
 * ---------------
 * The Solve task's ONE place to set up the aircraft (design `docs/apps/frontend/38-solve-view.md` §4, the user 2026-11-03):
 * opened by the dock's "Edit initial state…", bottom centre above the bar (a portal: AV7). Nothing is edited anywhere
 * else — the dock lists the aircraft read-only, and the globe shows its drag handles only while this panel is open
 * (`useSolveSceneLayer` ``editing``).
 *
 *   • a tab an aircraft (the one edited is the one selected on the globe and in the dock);
 *   • its start as it will fly — position, height, heading, speed, path angle, its role and whether it is in the
 *     trained range — beside its edit: "Control this aircraft" (single, one in traffic), "Free editing", the trained
 *     range's Turn / Height / Speed or the free fields, its runway, a reset;
 *   • when each aircraft enters (multi modes): a lane an aircraft over the scene's time, the anchor fixed at 0, a
 *     joiner's handle dragged in steps of Δ, an aircraft in the air at the start as a bar to 0.
 *
 * Three states, kept by the dock: open; COLLAPSED to its header (a solve collapses it: the set-up stays one click away);
 * closed (its ✕). Any edit drops an answer on screen (the session), and the panel says so first.
 */

import { useRef } from "react";
import { createPortal } from "react-dom";
import {
  NO_TRAINED_EDIT,
  editInTrainedRange,
  editedStart,
  editsForMode,
  entryBoundsS,
  freeEditOf,
  isNoEdit,
  snapShiftS,
  solveColorOf,
  takesHere,
  type SolveAircraft,
  type SolveEdit,
  type SolveMode,
  type SolveScene,
  type SolveSolver,
} from "../data/solve";
import { controllable, type SolveSession } from "../hooks/useSolveSession";
import { EnglishNumberInput } from "./PilotInitialStateOverlay";

export type SolveEditorState = "open" | "collapsed" | "closed";

const ROLE_TEXT = {
  anchor: "the first aircraft: enters at 0 s",
  joins: "enters later",
  takenOver: "in the air at the start",
} as const;

export default function SolveEditor({ session, scene, mode, solver, state, onState }: {
  session: SolveSession; scene: SolveScene; mode: SolveMode; solver: SolveSolver;
  state: Exclude<SolveEditorState, "closed">; onState: (state: SolveEditorState) => void;
}) {
  const edited = Object.values(session.edits).some((edit) => !isNoEdit(edit));
  const aircraft = scene.aircraft.find((a) => a.key === session.selected) ?? null;
  return createPortal(
    <section className={`solve-editor${state === "collapsed" ? " collapsed" : ""}`} aria-label="Initial state"
      data-covers-globe="bottom">
      <header className="solve-editor-head">
        <h4>Initial state</h4>
        {state === "open" && session.answer !== null ? (
          <span className="solve-editor-warn">An edit drops the result on screen.</span>
        ) : null}
        <span className="solve-editor-actions">
          {state === "open" ? (
            <button type="button" onClick={session.resetEdits} disabled={!edited}>Reset all</button>
          ) : null}
          <button type="button" onClick={() => onState(state === "open" ? "collapsed" : "open")}
            aria-expanded={state === "open"} title={state === "open" ? "Collapse (keeps every edit)" : "Expand"}>
            {state === "open" ? "▾ Collapse" : "▸ Expand"}
          </button>
          <button type="button" onClick={() => onState("closed")} aria-label="Close" title="Close (keeps every edit)">✕</button>
        </span>
      </header>
      {state === "open" ? (
        <>
          <AircraftTabs session={session} scene={scene} mode={mode} />
          {aircraft ? (
            <div className="solve-editor-body">
              <StartState session={session} scene={scene} mode={mode} aircraft={aircraft} />
              <EditFields session={session} scene={scene} mode={mode} solver={solver} aircraft={aircraft} />
            </div>
          ) : <p className="solve-hint">Choose an aircraft above, or click one on the globe.</p>}
          {mode !== "single" ? <EntryLanes session={session} scene={scene} mode={mode} /> : null}
        </>
      ) : null}
    </section>,
    document.body,
  );
}

function AircraftTabs({ session, scene, mode }: { session: SolveSession; scene: SolveScene; mode: SolveMode }) {
  const sent = session.controlled === null ? {} : editsForMode(mode, scene, session.controlled, session.edits);
  return (
    <div className="solve-editor-tabs" role="tablist" aria-label="Aircraft">
      {scene.aircraft.map((a) => {
        const edit = sent[a.key] ?? NO_TRAINED_EDIT;
        const outside = !editInTrainedRange(a.start, edit, scene.reference, scene.trainedRange);
        const flies = mode !== "single" || a.key === session.controlled;
        return (
          <button key={a.key} type="button" role="tab" aria-selected={a.key === session.selected}
            className={`solve-editor-tab${a.key === session.selected ? " selected" : ""}${flies ? "" : " dimmed"}`}
            onClick={() => session.select(a.key)} title={ROLE_TEXT[a.role]}>
            <span className="solve-swatch" style={{ background: solveColorOf(scene, a.key) }} />
            {a.callsign}
            {!isNoEdit(edit) ? <span className={`solve-dot${outside ? " outside" : ""}`} title={outside ? "edited, outside the trained range" : "edited"} /> : null}
          </button>
        );
      })}
    </div>
  );
}

/** The selected aircraft's start as it will fly (its edit applied). */
function StartState({ session, scene, mode, aircraft }: {
  session: SolveSession; scene: SolveScene; mode: SolveMode; aircraft: SolveAircraft;
}) {
  // what the mode sends is what is shown (an edit kept for another mode is not flown here)
  const sent = session.controlled === null ? {} : editsForMode(mode, scene, session.controlled, session.edits);
  const edit = sent[aircraft.key] ?? NO_TRAINED_EDIT;
  const start = editedStart(aircraft.start, edit, scene.reference);
  const outside = !editInTrainedRange(aircraft.start, edit, scene.reference, scene.trainedRange);
  const entry = aircraft.entryOffsetS + edit.entryShiftS;
  const controlled = mode === "multiAll" ? aircraft.role !== "takenOver" : aircraft.key === session.controlled;
  const rows: Array<[string, string]> = [
    ["Type", `${aircraft.type} · landed ${aircraft.runway} on its record`],
    ["Role", `${ROLE_TEXT[aircraft.role]}${controlled ? " · controlled"
      : mode === "multiAll" ? " · flies its record to the start, then controlled"
      : mode === "single" ? " · not flown in this mode" : " · flies its record"}`],
    ["Enters", aircraft.role === "anchor" ? "0 s" : `${entry > 0 ? "+" : ""}${Math.round(entry)} s`],
    ["Position", `${start.latDeg.toFixed(4)}°, ${start.lonDeg.toFixed(4)}°`],
    ["Height", `${start.heightMslM.toFixed(0)} m MSL`],
    ["Heading", `${start.headingDeg.toFixed(0)}°`],
    ["Speed", `${start.speedMps.toFixed(0)} m/s ground`],
    ["Path angle", `${start.pathAngleDeg.toFixed(1)}°`],
  ];
  return (
    <div className="solve-editor-state" aria-label="Start state">
      <div className="solve-editor-col-head">
        <span className="solve-swatch" style={{ background: solveColorOf(scene, aircraft.key) }} />
        {aircraft.callsign}
        <span className={`solve-tag${outside ? " solve-tag-outside" : ""}`}>{outside ? "outside the trained range" : "within the trained range"}</span>
      </div>
      <dl>
        {rows.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
      </dl>
    </div>
  );
}

function EditFields({ session, scene, mode, solver, aircraft }: {
  session: SolveSession; scene: SolveScene; mode: SolveMode; solver: SolveSolver; aircraft: SolveAircraft;
}) {
  const edit = session.editOf(aircraft.key);
  const can = takesHere(aircraft, mode, session.controlled);
  const range = scene.trainedRange;
  const set = (next: Partial<SolveEdit>) => session.setEdit(aircraft.key, { ...edit, ...next } as SolveEdit);
  return (
    <div className="solve-editor-edit" aria-label="Edit">
      {mode !== "multiAll" && aircraft.key !== session.controlled && controllable(aircraft) ? (
        <button type="button" className="solve-wide-button" onClick={() => session.setControlled(aircraft.key)}>
          Control this aircraft
        </button>
      ) : null}
      {aircraft.role === "takenOver" ? (
        <p className="solve-note">
          {mode === "multiAll"
            ? "In the air when the scene starts: it flies its record to the start, then the model controls it. Its start is not edited."
            : "In the air when the scene starts: it flies its record."}
        </p>
      ) : null}
      {mode === "multiOne" && aircraft.key !== session.controlled && aircraft.role !== "takenOver" ? (
        <p className="solve-note">Flies its record; only when it enters moves (below).</p>
      ) : null}
      {can.start ? (
        <>
          <label className="solve-switch" title="Outside the trained range the model meets starts it never learned from">
            <input type="checkbox" checked={session.free} onChange={(event) => session.setFree(event.target.checked)} />
            <span>Free editing</span>
          </label>
          {!session.free && edit.kind === "trained" ? (
            <div className="solve-sliders">
              <Slider label="Turn" unit="°" value={edit.turnDeg} min={-range.turnDeg} max={range.turnDeg} step={0.5}
                onChange={(turnDeg) => set({ turnDeg })} />
              <Slider label="Height" unit="m" value={edit.heightM} min={-range.heightM} max={range.heightM} step={10}
                onChange={(heightM) => set({ heightM })} />
              <Slider label="Speed" unit="×" value={edit.speedScale} min={1 - range.speedScale} max={1 + range.speedScale}
                step={0.01} onChange={(speedScale) => set({ speedScale })} />
            </div>
          ) : (
            <FreeFields edit={freeEditOf(aircraft.start, edit, scene.reference)}
              onChange={(next) => session.setEdit(aircraft.key, next)} />
          )}
          <p className="solve-hint">
            {session.free
              ? "On the globe: drag the yellow dot to move the start, the arrow tip to turn it."
              : `On the globe: drag the yellow dot along the arc — a turn about the airport of up to ±${range.turnDeg}°.`}
          </p>
          <label className="solve-field solve-field-wide">
            <span>Runway</span>
            <select className="pilot-select-input" value={edit.runway ?? ""}
              onChange={(event) => set({ runway: event.target.value === "" ? null : event.target.value })}>
              <option value="">{solver === "twoTier" ? "The model chooses" : `Its recorded runway (${aircraft.runway})`}</option>
              {scene.candidates.map((c) => <option key={c.ident} value={c.ident}>{c.ident}</option>)}
            </select>
          </label>
        </>
      ) : null}
      {(can.start || can.entry) && !isNoEdit(edit) ? (
        <button type="button" className="solve-chip-button" onClick={() => session.setEdit(aircraft.key, NO_TRAINED_EDIT)}>
          Reset this aircraft
        </button>
      ) : null}
    </div>
  );
}

function Slider({ label, unit, value, min, max, step, onChange }: {
  label: string; unit: string; value: number; min: number; max: number; step: number; onChange: (value: number) => void;
}) {
  return (
    <label className="solve-slider">
      <span className="solve-slider-label">{label}</span>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(event) => onChange(Number(event.target.value))} />
      <span className="solve-slider-value">
        {unit === "×" ? `${value.toFixed(2)}×` : `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value)}${unit === "°" ? "°" : ` ${unit}`}`}
      </span>
    </label>
  );
}

function FreeFields({ edit, onChange }: { edit: Extract<SolveEdit, { kind: "free" }>; onChange: (edit: SolveEdit) => void }) {
  const field = (label: string, key: "latDeg" | "lonDeg" | "headingDeg" | "heightMslM" | "speedMps",
    min: number, max: number, step: string) => (
    <label className="solve-field">
      <span>{label}</span>
      <EnglishNumberInput value={edit[key]} min={min} max={max} step={step} disabled={false}
        onCommit={(value) => onChange({ ...edit, [key]: value })} />
    </label>
  );
  return (
    <div className="solve-free-grid">
      {field("Lat °", "latDeg", -90, 90, "0.001")}
      {field("Lon °", "lonDeg", -180, 180, "0.001")}
      {field("Heading °", "headingDeg", 0, 359.9, "1")}
      {field("Height m MSL", "heightMslM", 0, 12_000, "10")}
      {field("Speed m/s", "speedMps", 40, 300, "1")}
    </div>
  );
}

/** When each aircraft enters: a lane an aircraft over the scene's time (the module docstring). */
function EntryLanes({ session, scene, mode }: { session: SolveSession; scene: SolveScene; mode: SolveMode }) {
  const track = useRef<HTMLDivElement | null>(null);
  // what the mode sends is what is drawn
  const sent = session.controlled === null ? {} : editsForMode(mode, scene, session.controlled, session.edits);
  const entryOf = (key: string, offsetS: number) => offsetS + (sent[key] ?? NO_TRAINED_EDIT).entryShiftS;
  const limitsOf = new Map(scene.aircraft.map((a) => [a.key,
    takesHere(a, mode, session.controlled).entry ? entryBoundsS(a, scene, mode, session.free) : null]));
  // the axis holds every entry the lanes may show, the reachable ones too
  const reach = scene.aircraft.flatMap((a) => {
    const limits = limitsOf.get(a.key);
    return [entryOf(a.key, a.entryOffsetS), ...(limits ? [a.entryOffsetS + limits[0], a.entryOffsetS + limits[1]] : [])];
  });
  const from = Math.min(0, ...reach);
  const to = Math.max(scene.spanS, ...reach);
  const x = (s: number) => ((s - from) / (to - from)) * 100;

  const drag = (key: string, event: React.PointerEvent<HTMLButtonElement>) => {
    const limits = limitsOf.get(key);
    const lane = track.current;
    const aircraft = scene.aircraft.find((a) => a.key === key);
    if (!limits || !lane || !aircraft) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    session.select(key);
    const box = lane.getBoundingClientRect();
    // the edit at pointer-down, and the last shift set: a move to the same Δ sets nothing
    const edit = session.editOf(key);
    let last = edit.entryShiftS;
    const move = (clientX: number) => {
      const seconds = from + ((clientX - box.left) / box.width) * (to - from);
      const shift = Math.max(limits[0], Math.min(limits[1], snapShiftS(seconds - aircraft.entryOffsetS, scene.intervalS)));
      if (shift === last) return;
      last = shift;
      session.setEdit(key, { ...edit, entryShiftS: shift });
    };
    const target = event.currentTarget;
    const onMove = (e: PointerEvent) => move(e.clientX);
    const onEnd = () => {
      target.removeEventListener("pointermove", onMove);
      target.removeEventListener("pointerup", onEnd);
      target.removeEventListener("pointercancel", onEnd);
    };
    target.addEventListener("pointermove", onMove);
    target.addEventListener("pointerup", onEnd);
    target.addEventListener("pointercancel", onEnd);
  };

  // ticks from 0 both ways, a minute apart (five beyond 15 minutes)
  const tickS = to - from > 900 ? 300 : 60;
  const ticks: number[] = [];
  for (let s = 0; s >= from; s -= tickS) ticks.unshift(s);
  for (let s = tickS; s <= to; s += tickS) ticks.push(s);

  return (
    <div className="solve-lanes" role="group" aria-label="Entry times">
      <div className="solve-lanes-head">
        <span>When each aircraft enters</span>
        <span className="solve-muted">drag a handle · steps of {scene.intervalS} s</span>
      </div>
      <div className="solve-lanes-axis">
        {ticks.map((s) => (
          <span key={s} className="solve-lanes-tick" style={{ left: `${x(s)}%` }}>{s === 0 ? "0" : `${s / 60} min`}</span>
        ))}
      </div>
      {scene.aircraft.map((aircraft) => {
        const css = solveColorOf(scene, aircraft.key);
        const edit = sent[aircraft.key] ?? NO_TRAINED_EDIT;
        const entry = entryOf(aircraft.key, aircraft.entryOffsetS);
        const limits = limitsOf.get(aircraft.key);
        const outside = !editInTrainedRange(aircraft.start, edit, scene.reference, scene.trainedRange);
        return (
          <div key={aircraft.key} className={`solve-lanes-row${aircraft.key === session.selected ? " selected" : ""}`}>
            <button type="button" className="solve-lanes-name" onClick={() => session.select(aircraft.key)}
              style={{ color: css }}>{aircraft.callsign}</button>
            <div className="solve-lanes-lane" ref={aircraft === scene.aircraft[0] ? track : undefined}>
              <span className="solve-lanes-window" style={{ left: `${x(0)}%`, width: `${x(scene.spanS) - x(0)}%` }} />
              {aircraft.role === "takenOver" ? (
                <span className="solve-lanes-air" style={{ left: `${x(entry)}%`, width: `${x(0) - x(entry)}%`, background: css }}
                  title="In the air at the scene's start: flies its record to it" />
              ) : null}
              {aircraft.role === "anchor" ? (
                <span className="solve-lanes-anchor" style={{ left: `${x(0)}%`, borderColor: css }}
                  title="The scene's clock: its entry does not move" />
              ) : (
                <button type="button" className={`solve-lanes-handle${limits ? "" : " fixed"}${outside ? " outside" : ""}`}
                  style={{ left: `${x(entry)}%`, background: css }} disabled={!limits}
                  onPointerDown={(event) => drag(aircraft.key, event)}
                  title={limits ? `Enters ${Math.round(entry)} s after the scene's start (drag)` : "Its entry does not move in this mode"} />
              )}
            </div>
            <span className="solve-lanes-value">{entry > 0 ? "+" : ""}{Math.round(entry)} s</span>
          </div>
        );
      })}
    </div>
  );
}
