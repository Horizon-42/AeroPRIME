/**
 * TrainingSentenceBar.tsx
 * -----------------------
 * The sentence as a picture: the five columns as five rows — runway (with go-around), heading (relative to the course of
 * the runway in force), altitude (a level above the airport elevation E, or "no level-off"), angle, speed, in the
 * vocabulary's order — against the flight's own time. Design: `docs/learning/ts_transformer/two_tier/design/vocabulary.md`
 * §12.1 A23; the files: `data/trainingSample.ts`.
 *
 * A BAND IS A WORD IN FORCE, from the row it was said at to the row the next word of its column replaces it. Row 0 says
 * every column, so every row opens with a band; after that a column is "unchanged" until its next word. The tick at a
 * band's left edge is the word being said; the numbers along the top are the rows that say anything.
 *
 * WHICH SENTENCE (`trainingIntervalS`): the tabs at the head of the bar — "Labelled", the labeller's open-loop reading of
 * the observed flight on the 2 s rows, then one per row interval Δ of the set: the CLOSED-LOOP sentence at Δ, the words
 * the closed-loop reading says to the executor from the first predicted step on, Δ apart. The closed-loop bar opens at
 * the first predicted step (the rows before it are shaded: observed only); a word the reading ADDED is a CORRECTION and is
 * marked three ways — an orange, dashed band with an orange tick, never colour alone. The flown path of that sentence is
 * drawn beside the observed track in the charts and in 3D; the bar says how the flown flight ended (a chip: the judge's
 * outcome) and its decision-altitude check (a chip: passed or failed, the values in its tooltip) and marks the end and the
 * DA point on the axis.
 *
 * A MODEL'S WORD CARRIES ITS PROBABILITY (stages B, C and D: `TrainingReading.wordProbability`): its band is shaded as
 * strongly as the probability the model said the word with (`bandFillOpacity`), and the switch "Words | p" in the header
 * makes the bands say their probabilities instead of their words (`bandText`); the number is also in the band's tooltip,
 * the step number's and, for the selected word, a chip. A sentence no model said (the labelled one, the closed-loop
 * reading's) keeps the fixed fills, and the switch is disabled.
 *
 * THE HEADER IS SHORT: the tabs, the callsign (its type, stratum and counts in its tooltip), the runway, the outcome and
 * DA chips, the corrections' count, the live executor's line, the cursor, and the buttons — Fly, Read-back and ⓘ for the
 * notes. Every chip carries its full reading in its tooltip. The judge's verdicts are TALLIED AT EACH ROW'S END
 * (`rowTally`), lined up on the slash, and a word with an envelope carries its verdict as a dot at its band's left.
 *
 * The cursor is in flight time and is moved by clicking a band or by the time scrubber under the rows: what it reports is
 * the artefact's own row, never a rounded pixel. The Play button left of the scrubber plays it (`ScrubberPlay`). It does
 * NOT drive `viewer.clock`: Training loads no CZML, and the clock belongs to Evaluation's playback.
 *
 * ONE COLUMN IS HIGHLIGHTED, NEVER A STEP. Clicking a band selects its word class (`trainingColumn`) and puts the cursor
 * at its row; every view then highlights that column's word in force at the cursor, and only it. Clicking the selected
 * band again clears it.
 *
 * THE EXECUTOR, LIVE (`trainingAutopilot`): in a closed-loop sentence the Fly button PICKS the selected word for the live
 * executor (`trainingPick`, "↻ Fly again" once it has flown), and so does clicking a band (clicking the selected band
 * again clears the pick) — never the cursor. Its line (`TrainingAutopilotStatus`) says how the flight went and the two
 * times. On the flown word's row a small CURSOR says where the executor is (`AutopilotCursor`): at the word's row, pulsing,
 * while the backend flies it; then with the 3D aircraft as it flies the segment out — the same clock,
 * `autopilotPlaybackS`; left at the segment's end, as the aircraft is.
 *
 * THE BAR MEASURES ITSELF: its height is published on the page's root as `--training-bar-height`, so the docks — and
 * Cesium's credits — end above it (`index.css`) instead of under it; the bar itself sits at the bottom edge (Training
 * hides Cesium's clock dial and timeline).
 */

import { useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { useApp, useTrainingCursor } from "../context/AppContext";
import TrainingLegend from "./TrainingLegend";
import useDrawnTrainingLayers from "../hooks/useDrawnTrainingLayers";
import { setTrainingCompare, useTrainingCompare } from "../data/trainingCompare";
import TrainingReadbackWindow from "./TrainingReadbackWindow";
import ModelSettings from "./training/ModelSettings";
import { PlayButton } from "./training/CursorSlider";
import useCursorPlayback, { stopCursorPlayback } from "../hooks/useCursorPlayback";
import { sentenceAxis, type TrainingSliderAxis } from "../data/trainingSlider";
import { TrainingAutopilotStatus } from "./TrainingAutopilotStatus";
import useMeasuredWidth from "../hooks/useMeasuredWidth";
import { chooseTrainingTab, tabForKey, useTrainingTabs } from "../data/trainingTabs";
import { trainingPriorOriginOf } from "../data/trainingPriorSample";
import { lossesOf, otherOf, trainingWindowOriginOf, windowReward } from "../data/trainingWindowSample";
import { flownOutputs, flownSentenceColour, flownSentenceKind } from "../data/trainingSentenceKind";
import { flownDeviationSteps } from "../data/trainingDeviation";
import { SET_SECTION, requestTrainingDetails } from "./training/PanelParts";
import {
  TRAINING_AUTOPILOT_COLOR,
  TRAINING_COLUMN_COLOR,
  TRAINING_CORRECTION_COLOR,
  TRAINING_DECISION_FAIL_COLOR,
  TRAINING_DECISION_PASS_COLOR,
  TRAINING_OUTSIDE_COLOR,
  TRAINING_RAW_COLOR,
  TRAINING_TRAFFIC_COLOR,
  TRAINING_WORD_COLOR,
  trainingOutcomeColour,
} from "../utils/trainingWordColors";
import {
  AUTOPILOT_PLAYBACK_MIN_SPEEDUP,
  autopilotColour,
  autopilotHasLine,
  autopilotOnScreen,
  autopilotPlaybackS,
  nextPick,
  type TrainingAutopilotView,
} from "../data/trainingAutopilot";
import {
  closedCycleTimeS,
  correctionCount,
  wordUnreached,
  formatSeconds,
  readingAxisEndS,
  readingRowAt,
  readingRowTimeS,
  sentenceColumnRuns,
  trainingSelectionKey,
  sentenceWordAt,
  trainingBandLabel,
  trainingEnvelopeIndex,
  trainingReadingOf,
  trainingWordLabel,
  trainingWordProbability,
  TRAINING_COLUMN_INDEX,
  TRAINING_COLUMNS,
  type TrainingColumn,
  type TrainingEnvelopes,
  type TrainingReading,
  type TrainingWordRun,
} from "../data/trainingSample";
import {
  checkMark, decisionText, formatProbability, replayText, TRAINING_COLUMN_LABEL, TRAINING_COLUMN_MEANING,
  TRAINING_OUTCOME_TAG, wordProbabilityText,
} from "../data/trainingText";
import { callsignOfKey } from "../utils/flightKey";
import { countText } from "../utils/countText";

// One SVG unit is one pixel: the bar is as wide as the dock and always VIEW_H tall.
const GUTTER = 96;
/** The right margin: each row's tally of the judge's verdicts. */
const PAD_R = 44;
/** Above the rows: room for the cursor's cap only (the time scrubber is the axis under the rows). */
const HEAD_H = 8;
/** Where a row's tally puts its slash, past the plot's right end (px): the counts of every row line up on it. */
const TALLY_SLASH = 22;
const ROW_H = 20;
/** The time scrubber under the rows: its track, the cursor's knob and the tick labels. */
const AXIS_H = 30;
/** The scrubber's track: its top below the rows and its thickness (px). */
const SCRUB_TRACK_Y = 7;
const SCRUB_TRACK_H = 4;
const SCRUB_KNOB_R = 6;
/** The Play button left of the scrubber, in the gutter: its size (px, the slider's) and its gap to the track. */
const PLAY_W = 20;
const PLAY_H = 18;
const PLAY_GAP = 8;
const VIEW_H = HEAD_H + TRAINING_COLUMNS.length * ROW_H + AXIS_H;
/** Used until the element has been measured, and in jsdom, which has no layout. */
const DEFAULT_PLOT_W = 1074;
const MIN_PLOT_W = 320;
/** A band carries its word only above this many pixels; the tooltip always does. */
const LABEL_MIN_W = 40;
const TICK_LABEL_GAP = 34;
/** The observed-only span says so in words above this many pixels. */
const OBSERVED_LABEL_MIN_W = 52;
/** A word's tick: its width (px). */
const TICK_W = 2;
/** A model's word band: its fill as strong as the probability the word was said with, from the first opacity (probability
 *  0) to the second (probability 1) — never opaque, so that its label and the rows under it stay readable (the user,
 *  2026-10-24). A word no model said keeps the fixed fills of `bandFillOpacity`. */
export const PROBABILITY_FILL_OPACITY = [0.04, 0.45] as const;

/** The fill opacity of a word's band: a model's word by its probability (`PROBABILITY_FILL_OPACITY`; its outline shows
 *  that it is selected), any other word by its state. */
export function bandFillOpacity(probability: number | null, selected: boolean, correction: boolean): number {
  if (probability !== null) {
    const [low, high] = PROBABILITY_FILL_OPACITY;
    return low + (high - low) * probability;
  }
  return selected ? 0.4 : correction ? 0.3 : 0.16;
}

/** What a word's band says: its word, or with `showProbability` the probability the model said it with ("—" for a row
 *  given to the model, which it did not say). */
export function bandText(word: string, probability: number | null, showProbability: boolean): string {
  if (!showProbability) return word;
  return probability === null ? "—" : formatProbability(probability);
}

/** The cursor in the bar: a thin line through the rows with a soft halo and a small cap above them — the one cyan
 *  vertical of the bar. Not a control: the scrubber under the rows moves it. */
function TimeCursor({ x, top, bottom }: { x: number; top: number; bottom: number }) {
  return (
    <g className="training-sentence-cursor-group" pointerEvents="none" aria-hidden="true">
      <line x1={x} x2={x} y1={top} y2={bottom} className="training-sentence-cursor-halo" />
      <line x1={x} x2={x} y1={top} y2={bottom} className="training-sentence-cursor" />
      <polygon points={`${x - 4},${top - 6} ${x + 4},${top - 6} ${x},${top}`} className="training-sentence-cursor-cap" />
    </g>
  );
}

/**
 * THE TIME SCRUBBER, the axis under the rows (the user, 2026-11-08): press or drag anywhere on it (the primary button) to
 * move the cursor; ← / → (and ↓ / ↑) step one row, Home / End go to the ends. Its track fills up to the cursor; the knob is the cursor's foot; the labels
 * are the times instructions are issued at, and the end. It only moves the cursor: selecting an instruction (and flying it)
 * stays a click on its band in the rows above. The bar stops the playback when the user takes it.
 */
function TimeScrubber({ x0, plotW, y, endS, cursorS, stepS, onChange, ticks }: {
  x0: number; plotW: number; y: number; endS: number; cursorS: number; stepS: number;
  onChange: (seconds: number) => void; ticks: Array<{ t: number; last: boolean }>;
}) {
  const clamp = (seconds: number) => Math.min(Math.max(seconds, 0), endS);
  const at = clamp(cursorS);
  const x = x0 + (at / endS) * plotW;
  const timeAt = (event: ReactPointerEvent<SVGGElement>) => {
    const svg = event.currentTarget.ownerSVGElement!;
    return clamp(((event.clientX - svg.getBoundingClientRect().left - x0) / plotW) * endS);
  };
  const keyStep: Record<string, (now: number) => number> = {
    ArrowLeft: (now) => now - stepS, ArrowRight: (now) => now + stepS, ArrowDown: (now) => now - stepS,
    ArrowUp: (now) => now + stepS, Home: () => 0, End: () => endS,
  };
  return (
    <g className="training-sentence-scrubber" role="slider" tabIndex={0} aria-label="Time"
      aria-valuemin={0} aria-valuemax={endS} aria-valuenow={at} aria-valuetext={`t = ${formatSeconds(at)} s`}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        onChange(timeAt(event));
      }}
      onPointerMove={(event) => {
        if (event.currentTarget.hasPointerCapture(event.pointerId)) onChange(timeAt(event));
      }}
      onKeyDown={(event) => {
        const next = keyStep[event.key];
        if (next === undefined) return;
        event.preventDefault();
        onChange(clamp(next(at)));
      }}>
      <title>Time: press or drag to move the cursor (← → one row, Home / End)</title>
      <rect x={x0 - SCRUB_KNOB_R} y={y} width={plotW + 2 * SCRUB_KNOB_R} height={AXIS_H} fill="transparent" />
      <rect x={x0} y={y + SCRUB_TRACK_Y} width={plotW} height={SCRUB_TRACK_H} rx={SCRUB_TRACK_H / 2}
        className="training-sentence-scrub-track" />
      <rect x={x0} y={y + SCRUB_TRACK_Y} width={Math.max(x - x0, 0)} height={SCRUB_TRACK_H} rx={SCRUB_TRACK_H / 2}
        className="training-sentence-scrub-played" />
      {ticks.map(({ t, last }) => (
        <text key={`tick-${t}`} x={x0 + (t / endS) * plotW} y={y + AXIS_H - 4} textAnchor={last ? "end" : "middle"}
          className="training-sentence-tick">
          {last ? `${formatSeconds(t)} s` : formatSeconds(t)}
        </text>
      ))}
      <circle cx={x} cy={y + SCRUB_TRACK_Y + SCRUB_TRACK_H / 2} r={SCRUB_KNOB_R} className="training-sentence-scrub-knob" />
    </g>
  );
}

/** PLAY, left of the scrubber (the user, 2026-11-22): the cursor slider's button for the cursor's one playback
 *  (`useCursorPlayback`), on the bar's axis, at the speed chosen at the slider's right. It stops at the axis's end. */
function ScrubberPlay({ axis, x, y }: { axis: TrainingSliderAxis; x: number; y: number }) {
  const playback = useCursorPlayback(axis);
  return (
    <foreignObject x={x} y={y} width={PLAY_W} height={PLAY_H}>
      <PlayButton playback={playback} />
    </foreignObject>
  );
}

/**
 * Which of these ascending x positions may carry a text label: greedy from the left, keeping one only when it clears the
 * last kept by `minGap`. With `keepLast` the last position is always kept, evicting the previous keeper if they would
 * collide. The label is dropped, never the step: its hit area and tooltip stay.
 */
export function spacedLabels(xs: number[], minGap: number, keepLast = false): boolean[] {
  const keep = xs.map(() => false);
  let lastKept = -Infinity;
  xs.forEach((x, index) => {
    if (x - lastKept < minGap) return;
    keep[index] = true;
    lastKept = x;
  });
  if (keepLast && xs.length) {
    const end = xs.length - 1;
    if (!keep[end]) {
      for (let i = end - 1; i >= 0; i -= 1) {
        if (keep[i]) {
          if (xs[end] - xs[i] < minGap) keep[i] = false;
          break;
        }
      }
      keep[end] = true;
    }
  }
  return keep;
}

/** The tick at a band's left edge: the word being said. */
function WordTick({ x, y, colour }: {
  x: number;
  /** The top of the word's row. */
  y: number;
  colour: string;
}) {
  return <rect x={x} y={y + 2} width={TICK_W} height={ROW_H - 4} fill={colour} className="training-sentence-issue" />;
}

/** A word's envelope verdict: held (true), not held (false — the only one marked, a red dot at its band's left), or none
 *  (null). */
function wordHeld(envelopes: TrainingEnvelopes | null, column: TrainingColumn, index: number | null): boolean | null {
  if (envelopes === null || index === null) return null;
  switch (column) {
    case "heading": return envelopes.heading[index].inside.length === 0 ? null : envelopes.heading[index].inside.every(Boolean);
    case "altitude": return envelopes.altitude[index].contained;
    case "speed": return envelopes.speed[index].contained;
    default: return null;
  }
}

/** A row's tally of the judge's checks, written at its end: the envelopes held of those judged — split at the slash, which
 *  every row lines up on — with its reading, for the tooltip. null for a row with no envelope (runway, angle). */
function rowTally(envelopes: TrainingEnvelopes | null, column: TrainingColumn, flown: boolean):
  { held: string; of: string; ok: boolean; title: string } | null {
  if (envelopes === null) return null;
  const count = (held: number, of: number, what: string) => ({
    held: `${held}`, of: `/${of}`, ok: held === of, title: `${held} of ${of} ${what}${flown ? " (on the flown path)" : ""}`,
  });
  switch (column) {
    case "heading": {
      const judged = envelopes.heading.filter((band) => band.stopRow > band.firstRow);
      return count(judged.filter((band) => band.inside.every(Boolean)).length, judged.length, "heading instructions inside their bands");
    }
    case "altitude":
      return count(envelopes.altitude.filter((tube) => tube.contained).length, envelopes.altitude.length, "altitude tubes held");
    case "speed":
      return count(envelopes.speed.filter((span) => span.contained).length, envelopes.speed.length, "speed instructions held");
    default:
      return null;
  }
}

/** The live executor on the flown word's row, in flight time: at the word's row, pulsing, while the backend flies it; then
 *  where the 3D aircraft is as it flies the segment out (`autopilotPlaybackS`: the same clock); left at the segment's end.
 *  A leaf that moves itself each frame, so the bar never re-renders for it. */
function AutopilotCursor({ view, reading, y, x0, plotW, endS }: {
  view: Extract<TrainingAutopilotView, { status: "flying" | "ready" }>;
  reading: TrainingReading;
  /** The top of the flown word's row. */
  y: number;
  /** The bar's time axis: where it starts, how wide it is (px) and the time it ends at (s). */
  x0: number;
  plotW: number;
  endS: number;
}) {
  const node = useRef<SVGRectElement>(null);
  // placed before paint (never a frame at the axis's origin), and again whenever the axis is laid out anew
  useLayoutEffect(() => {
    const rect = node.current!;
    const put = (seconds: number) => rect.setAttribute("transform", `translate(${x0 + (Math.min(seconds, endS) / endS) * plotW} 0)`);
    if (view.status === "flying") {
      put(readingRowTimeS(reading, view.request.row));
      return undefined;
    }
    const { track } = view.segment;
    const totalS = track.tS[track.tS.length - 1] - track.tS[0];
    let frame = 0;
    const draw = () => {
      const flownS = autopilotPlaybackS(track, view.playedAt, Date.now());
      put(track.tS[0] + flownS);
      if (flownS < totalS) frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [view, reading, x0, plotW, endS]);
  const colour = view.status === "flying" ? TRAINING_AUTOPILOT_COLOR : autopilotColour(view.segment);
  return (
    <rect ref={node} x={-1.5} y={y + 1} width={3} height={ROW_H - 2} rx={1.5} fill={colour}
      className={`training-sentence-autopilot-cursor${view.status === "flying" ? " waiting" : ""}`}>
      <title>{view.status === "flying" ? "the executor flies this instruction on the backend"
        : `the autopilot's aircraft, flying this instruction's segment out in 3D (×${AUTOPILOT_PLAYBACK_MIN_SPEEDUP} or faster)`}</title>
    </rect>
  );
}

/** The bar's own height on the page's root (`--training-bar-height`): the docks end above it, and so do Cesium's credits,
 *  which sit outside the workbench. */
function useBarHeight(): (node: HTMLElement | null) => void {
  const [node, setNode] = useState<HTMLElement | null>(null);
  useLayoutEffect(() => {
    if (node === null) return;
    const page = document.documentElement;
    const publish = () => page.style.setProperty("--training-bar-height", `${node.offsetHeight}px`);
    publish();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(publish);
    observer?.observe(node);
    return () => {
      observer?.disconnect();
      page.style.removeProperty("--training-bar-height");
    };
  }, [node]);
  return setNode;
}

export default function TrainingSentenceBar() {
  const {
    mode, trainingSelection: selection, trainingIntervalS: intervalS,
    trainingColumn: focusColumn, setTrainingColumn: setFocusColumn, trainingAutopilot, trainingPick, setTrainingPick,
  } = useApp();
  const { trainingCursorS: cursorS, setTrainingCursorS: setCursorS } = useTrainingCursor();
  // the switches as drawn (the trajectory comparison hides the envelopes by default): the legend and the read-back follow
  const { layers: trainingLayers } = useDrawnTrainingLayers();
  const compare = useTrainingCompare();
  const [frame, frameW] = useMeasuredWidth(MIN_PLOT_W + GUTTER + PAD_R, DEFAULT_PLOT_W + GUTTER + PAD_R);
  const bar = useBarHeight();
  const [readbackOpen, setReadbackOpen] = useState<boolean>(false);
  const [notesOpen, setNotesOpen] = useState<boolean>(false);
  // the switch "Words | p": the bands say their probabilities (kept across flights and tabs while the bar is mounted)
  const [probabilityChosen, setProbabilityChosen] = useState<boolean>(false);
  // the tabs the session on screen gives (outline §6.2 item 2)
  const tabs = useTrainingTabs();

  // the Training session outlives a task switch (the panel stays mounted): the bar draws only in Training
  if (!selection || mode !== "training") return null;
  const { flight, vocabulary } = selection;
  // THE KIND OF THE SENTENCE ON SCREEN — its chips and notes follow it (outline §6.2 item 2)
  const priorOrigin = trainingPriorOriginOf(flight);
  const windowOrigin = trainingWindowOriginOf(flight);
  // a round's loss of separation that the commanded aircraft on screen answers for (stage C's: the one that ended its
  // window; stage D's: the one it went silent at — it may be in others it does not answer for)
  const windowLoss = windowOrigin === undefined ? null
    : lossesOf(windowOrigin.end, windowOrigin.aircraft.datasetId).find((loss) => loss.answering.includes(windowOrigin.aircraft.datasetId)) ?? null;
  const kind: "labelled" | "closed" | "sample" | "round" = intervalS === null ? "labelled"
    : priorOrigin?.sentence ? "sample" : windowOrigin !== undefined ? "round" : "closed";
  const stepS = vocabulary.stepS;
  const plotW = frameW - GUTTER - PAD_R;
  const reading = trainingReadingOf(flight, stepS, intervalS);
  const { closed } = reading;
  // a sentence without probabilities (the labelled one, the closed-loop reading's, a set exported before them) says words
  const showProbability = probabilityChosen && reading.wordProbability !== null;
  // the axis is the flight's own time from 0 to where the sentence (or the flown track) ends
  const endS = readingAxisEndS(reading);
  const xFor = (seconds: number) => GUTTER + (seconds / endS) * plotW;
  const timeOf = (row: number) => readingRowTimeS(reading, row);
  const cursorRow = readingRowAt(reading, cursorS);
  const corrections = correctionCount(reading.events);
  const replay = closed === null ? null : closed.replay;
  const decision = replay?.crossing?.decision ?? null;

  // The rows that SAY something, numbered; the sentence's first row is its opening and is always complete.
  const issueRows = [...new Set(reading.events.map((event) => event.row))].sort((a, b) => a - b);
  const tickTimes = [...issueRows.map(timeOf), endS];
  const tickShown = spacedLabels(tickTimes.map(xFor), TICK_LABEL_GAP, true);

  // the moments that are not words
  const markers = reading.loop === "open" ? [
    { at: timeOf(reading.open.captureRow), key: "captured", colour: TRAINING_COLUMN_COLOR.heading, dash: "3 3", width: 1,
      title: `the final captured at ${formatSeconds(timeOf(reading.open.captureRow))} s` },
    { at: timeOf(reading.open.unspecifiedRow), key: "unspecified", colour: TRAINING_COLUMN_COLOR.speed, dash: "3 3", width: 1,
      title: `speed left to the pilot from ${formatSeconds(timeOf(reading.open.unspecifiedRow))} s` },
    ...reading.open.goAroundRows.map((row) => ({ at: timeOf(row), key: `go-around-${row}`, colour: TRAINING_COLUMN_COLOR.runway,
      dash: "3 3", width: 1.5, title: `go-around said at ${formatSeconds(timeOf(row))} s` })),
  ] : [
    ...(decision === null ? [] : [{ at: closedCycleTimeS(closed!, decision.cycle), key: "decision", width: 1.5, dash: "2 3",
      colour: decision.passed ? TRAINING_DECISION_PASS_COLOR : TRAINING_DECISION_FAIL_COLOR, title: decisionText(decision) }]),
    { at: closedCycleTimeS(closed!, replay!.endCycle), key: "flown-end", colour: trainingOutcomeColour(replay!.outcome), dash: undefined,
      width: 2, title: `the flown flight ended at ${formatSeconds(closedCycleTimeS(closed!, replay!.endCycle))} s: ${replayText(replay!)}` },
  ];

  // the live executor, when it is of the flight and the Δ on screen
  const autopilot = autopilotOnScreen(trainingAutopilot, selection, intervalS);
  const focusRun: TrainingWordRun | null = focusColumn === null ? null : sentenceWordAt(reading, focusColumn, cursorRow);
  // the probability the model said the selected word with (null: no word selected, or no model said it)
  const focusProbability = focusRun === null ? null : trainingWordProbability(reading, focusRun.event);
  const pickedHere = focusRun !== null && trainingPick !== null && trainingPick.column === focusColumn && trainingPick.row === focusRun.row;
  const flyingHere = pickedHere && autopilot?.status === "flying";
  const flyLabel = flyingHere ? "Flying …" : pickedHere && autopilot !== null ? "↻ Fly again" : "▶ Fly";
  const flightFacts = `${flight.typecode ?? "type unknown"} · ${flight.stratum} · ${flight.kind} · ${flight.group} · ` +
    `${reading.events.length} instructions in ${reading.rows} rows` + (corrections === 0 ? "" : ` (${corrections} added by the closed-loop reading)`);
  const observedW = closed === null ? 0 : xFor(closed.startS) - GUTTER;
  // the steps the 3D flown path is coloured in (its distance from the observed track): the legend lists the drawn ones — a
  // segment takes its first point's step, so the last point's is not drawn
  const deviationSteps = new Set(closed === null ? [] : flownDeviationSteps(flight, closed)?.slice(0, -1) ?? []);

  // each flown tab's colour, by its id, from the one list the 3D paths, the read-back and the comparison colour by
  // (`flownOutputs`: its kind's family, the n-th of a kind its n-th colour); a tab of a flight not yet on screen has none
  const outputs = flownOutputs(selection, intervalS);
  const tabColour = new Map(outputs.map((output) => [output.key, output.colour]));

  return (
    <section className="training-sentence-bar" aria-label="Sentence bar" ref={bar}>
      <TrainingLegend layers={trainingLayers} vocabulary={vocabulary} flight={flight} flown={closed === null ? null : flownSentenceKind(flight)}
        flownColour={closed === null ? null : flownSentenceColour(selection, closed.rowIntervalS)}
        selected={focusRun !== null} deviationSteps={deviationSteps}
        autopilotColour={autopilot?.status === "ready" && autopilotHasLine(autopilot.segment) ? autopilotColour(autopilot.segment) : null} />
      <header className="training-sentence-head">
        <span className="training-source-tabs" role="group" aria-label="Which sentence is read"
          onKeyDown={(event) => {
            if (tabs === null) return;
            const next = tabForKey(tabs.tabs, tabs.chosen, event.key);
            if (next === null) return;
            event.preventDefault();
            chooseTrainingTab(next);
            event.currentTarget.querySelector<HTMLButtonElement>(`[data-tab="${next}"]`)?.focus();
          }}>
          {(tabs?.tabs ?? []).map((tab) => (
            <button key={tab.id} type="button" className="training-source-tab" data-tab={tab.id} aria-pressed={tab.id === tabs?.chosen}
              tabIndex={tab.id === tabs?.chosen ? 0 : -1} title={tab.title} onClick={() => chooseTrainingTab(tab.id)}>
              {tab.kind === null || !tabColour.has(tab.id) ? null : (
                <span className="training-source-tab-swatch" style={{ background: tabColour.get(tab.id) }} aria-hidden="true" />
              )}
              {tab.outcome === null ? null : (
                <span className="training-source-tab-dot" style={{ background: trainingOutcomeColour(tab.outcome) }} aria-hidden="true" />
              )}
              {tab.label}
            </button>
          ))}
        </span>
        {/* the trajectory comparison (AV69): right of the tabs, offered where more than one of them is flown */}
        {outputs.length > 1 || compare.on ? (
          <label className="training-compare-switch" title="draw every flown sentence of this item in 3D in its tab's colour, the one read here thicker; the instructions' envelopes are hidden meanwhile (their Draw switches still show them)">
            <input type="checkbox" role="switch" checked={compare.on} onChange={(event) => setTrainingCompare(event.target.checked)} />
            Compare
          </label>
        ) : null}
        {/* the facts: one line, cut at its end when they do not fit, so that the controls after them never move to a
            second line (the user, 2026-10-24); each fact's full reading is its tooltip */}
        <span className="training-sentence-facts">
          <strong title={flightFacts}>{flight.callsign}</strong>
          {windowOrigin !== undefined && windowOrigin.window.commanded.length > 1 ? (
            <span className="training-chip" title={`commanded aircraft ${windowOrigin.aircraft.place + 1} of the window's ${windowOrigin.window.commanded.length}, in the order they join it (the strip and [ ] choose)`}>
              {windowOrigin.aircraft.place + 1} of {windowOrigin.window.commanded.length}
            </span>
          ) : null}
          <span className="training-chip">runway {flight.runway}</span>
          {replay !== null ? (
            <span className="training-chip" style={{ color: trainingOutcomeColour(replay.outcome), borderColor: "currentColor" }}
              title={`The flown flight: ${replayText(replay)}`}>
              {TRAINING_OUTCOME_TAG[replay.outcome]}
            </span>
          ) : null}
          {decision !== null && (kind === "closed" || kind === "sample") ? (
            <span className="training-chip" title={decisionText(decision)}
              style={{ color: decision.passed ? TRAINING_DECISION_PASS_COLOR : TRAINING_DECISION_FAIL_COLOR, borderColor: "currentColor" }}>
              DA {decision.passed ? "passed" : "failed"}
            </span>
          ) : null}
          {kind === "sample" && priorOrigin?.sentence ? (
            <span className="training-chip" title="the go-arounds the base model said in this sentence">
              {countText(priorOrigin.sentence.goArounds, "go-around")}
            </span>
          ) : null}
          {kind === "round" && windowOrigin !== undefined ? (
            <>
              <span className="training-chip" title="the round's reward r for the commanded aircraft">reward {windowOrigin.sentence.reward.toFixed(2)}</span>
              {windowOrigin.sentence.silentFromRow !== null ? (
                <span className="training-chip" style={{ color: TRAINING_TRAFFIC_COLOR, borderColor: "currentColor" }}
                  title={`it answered for a loss of separation${windowLoss === null ? "" : ` with ${callsignOfKey(otherOf(windowLoss, windowOrigin.aircraft.datasetId))}`}` +
                    ` and is silent from row ${windowOrigin.sentence.silentFromRow}: the model says it "unchanged" alone, and it flies on its instructions in force`}>
                  silent from row {windowOrigin.sentence.silentFromRow}
                </span>
              ) : (
                <span className="training-chip" title={windowLoss === null ? "no loss of separation ended the round"
                  : `a loss of separation with ${callsignOfKey(otherOf(windowLoss, windowOrigin.aircraft.datasetId))}: ${windowLoss.distanceM.toFixed(0)} m of ` +
                    `${windowLoss.requiredM.toFixed(0)} m required`}
                  style={windowLoss === null ? undefined : { color: TRAINING_DECISION_FAIL_COLOR, borderColor: "currentColor" }}>
                  {windowLoss !== null ? `loss of separation · ${callsignOfKey(otherOf(windowLoss, windowOrigin.aircraft.datasetId))}`
                    : lossesOf(windowOrigin.end, windowOrigin.aircraft.datasetId).length > 0 ? "no loss it answers for" : "no loss of separation"}
                </span>
              )}
              {windowOrigin.window.commanded.length > 1 ? (
                <span className="training-chip" title="the window's reward W: the sum of its commanded aircraft's rewards r in the round, of their count">
                  W {windowReward(windowOrigin.window, windowOrigin.window.rounds.indexOf(windowOrigin.end)).toFixed(2)} of {windowOrigin.window.commanded.length}
                </span>
              ) : null}
            </>
          ) : null}
          {kind === "closed" && closed !== null ? (
            <span className="training-chip" style={{ color: corrections === 0 ? undefined : TRAINING_CORRECTION_COLOR }}
              title={`${corrections} of the ${reading.events.length} instructions were added by the closed-loop reading (corrections, drawn dashed and orange)`}>
              {countText(corrections, "correction")}
            </span>
          ) : null}
          {focusRun !== null && focusProbability !== null ? (
            <span className="training-chip training-chip-probability"
              title={`the selected instruction, ${trainingWordLabel(focusRun.event.says)}: the model ${wordProbabilityText(focusProbability)}`}>
              {focusColumn} {trainingBandLabel(focusRun.event.says)} · p {formatProbability(focusProbability)}
            </span>
          ) : null}
          {autopilot ? <TrainingAutopilotStatus view={autopilot} selection={selection}
            named={focusRun === null || autopilot.request.column !== focusColumn || autopilot.request.row !== focusRun.row} /> : null}
        </span>
        <span className="training-sentence-cursor-readout">
          t = {formatSeconds(cursorS)} s · {cursorRow === null ? "before the sentence" : `row ${cursorRow}`}
        </span>
        <span className="training-sentence-label-switch" role="group" aria-label="What the bands say"
          title={reading.wordProbability === null
            ? "This sentence has no instruction probabilities: a model did not say it, or its set was exported before them."
            : "The bands say their instructions, or the probability the model said each instruction with."}>
          {([false, true] as const).map((probability) => (
            <button key={String(probability)} type="button" className="training-sentence-label-option"
              aria-pressed={showProbability === probability} disabled={reading.wordProbability === null}
              onClick={() => setProbabilityChosen(probability)}>
              {probability ? "p" : "Instructions"}
            </button>
          ))}
        </span>
        <button type="button" className="training-autopilot-fly" disabled={closed === null || focusRun === null || flyingHere || wordUnreached(closed, focusRun.row)}
          title={closed === null
            ? "The live executor flies closed-loop sentences: choose a Δ."
            : focusRun === null
              ? "Select an instruction (click its band): the executor then flies that instruction's segment of the closed-loop sentence."
              : `The executor flies the closed-loop sentence again from its first predicted step to the end of this ${focusColumn} instruction's ` +
                "segment, on the backend, and the segment is drawn here and in 3D."}
          onClick={() => setTrainingPick(nextPick(trainingPick, intervalS!, focusColumn!, focusRun!.row))}>
          {flyLabel}
        </button>
        <button type="button" className="training-sentence-readback-button" aria-pressed={readbackOpen}
          title="The sentence against its track, envelope by envelope" onClick={() => setReadbackOpen((open) => !open)}>
          Read-back
        </button>
        <button type="button" className="training-sentence-notes-toggle" aria-expanded={notesOpen}
          aria-label={notesOpen ? "Hide the notes" : "How to read the bar"} onClick={() => setNotesOpen((open) => !open)}>
          ⓘ
        </button>
      </header>

      <div className="training-sentence-frame" ref={frame}>
        <svg className="training-sentence-svg" width={GUTTER + plotW + PAD_R} height={VIEW_H}
          viewBox={`0 0 ${GUTTER + plotW + PAD_R} ${VIEW_H}`} role="group"
          aria-label={reading.loop === "open" ? `The labelled sentence of ${flight.callsign} on runway ${flight.runway}`
            : `The closed-loop sentence of ${flight.callsign} at Δ = ${reading.intervalS} s`}>
          {/* a closed-loop sentence: the rows before the first predicted step, which the observed flight only supplies */}
          {closed !== null ? (
            <g aria-label={`0–${formatSeconds(closed.startS)} s: observed only, the sentence opens at the first predicted step`}
              className="training-sentence-observed">
              <title>0–{formatSeconds(closed.startS)} s: observed only — the closed-loop sentence opens at the first predicted step</title>
              <rect x={GUTTER} y={HEAD_H} width={Math.max(observedW, 0)} height={TRAINING_COLUMNS.length * ROW_H}
                fill={TRAINING_RAW_COLOR} fillOpacity={0.12} />
              {observedW >= OBSERVED_LABEL_MIN_W ? (
                <text x={GUTTER + observedW / 2} y={HEAD_H + (TRAINING_COLUMNS.length * ROW_H) / 2 + 4} textAnchor="middle"
                  className="training-sentence-observed-label">observed</text>
              ) : null}
            </g>
          ) : null}

          {TRAINING_COLUMNS.map((column, position) => {
            const y = HEAD_H + position * ROW_H;
            const colour = TRAINING_COLUMN_COLOR[column];
            const selectedColumn = column === focusColumn;
            const tally = rowTally(reading.envelopes, column, closed !== null);
            return (
              <g key={column} aria-label={`${column} row`}>
                <rect x={GUTTER} y={y} width={plotW} height={ROW_H} className={`training-sentence-row-bg${position % 2 ? " odd" : ""}`} />
                <g>
                  <title>{TRAINING_COLUMN_LABEL[column]}: {TRAINING_COLUMN_MEANING[column]}</title>
                  <text x={GUTTER - 8} y={y + ROW_H / 2 + 4} textAnchor="end" className="training-sentence-row-label"
                    style={selectedColumn ? { fill: TRAINING_WORD_COLOR, fontWeight: 600 } : undefined}>
                    {TRAINING_COLUMN_LABEL[column]}
                  </text>
                </g>
                {sentenceColumnRuns(reading, column).map((run) => {
                  const x = xFor(timeOf(run.row));
                  const width = xFor(timeOf(run.endRow)) - x;
                  const { event } = run;
                  const label = trainingBandLabel(event.says);
                  const envelopeIndex = trainingEnvelopeIndex(reading, stepS, column, run);
                  const held = wordHeld(reading.envelopes, column, envelopeIndex);
                  const kind = reading.loop === "open"
                    ? reading.open.kinds.find((item) => item.row === event.row && item.column === event.column)?.kind : undefined;
                  const probability = trainingWordProbability(reading, event);
                  const title = trainingWordLabel(event.says) +
                    (event.correction ? " — a CORRECTION: added by the closed-loop reading" : "") +
                    (kind === undefined ? "" : ` — labelled as ${kind}`) +
                    `, said at row ${run.row} (${formatSeconds(timeOf(run.row))} s), in force to ${formatSeconds(timeOf(run.endRow))} s` +
                    (probability === null ? "" : `\nthe model: ${wordProbabilityText(probability)}`) +
                    (held === null ? "" : `\nthe judge: ${held ? "held" : "not held"} ${checkMark(held)}`) +
                    (closed !== null && wordUnreached(closed, run.row) ? "\nsaid after the flight's outcome: the executor never hears it" : "") +
                    (closed !== null && column !== "runway" && closed.lateralM[run.row] !== null
                      ? `\nflown path vs observed when said: ${Math.abs(closed.lateralM[run.row]!).toFixed(1)} m lateral` +
                        (closed.verticalM[run.row] === null ? "" : `, ${closed.verticalM[run.row]!.toFixed(1)} m vertical`) : "");
                  const selected = selectedColumn && cursorRow !== null && run.row <= cursorRow && cursorRow < run.endRow;
                  // said after the judge's outcome: no segment to fly, so it cannot be picked
                  const unreached = closed !== null && wordUnreached(closed, run.row);
                  const choose = () => {
                    if (unreached) return;
                    if (selected) {
                      setFocusColumn(null);
                      setTrainingPick(null);
                      return;
                    }
                    setFocusColumn(column);
                    setCursorS(timeOf(run.row));
                    if (intervalS !== null) setTrainingPick(nextPick(trainingPick, intervalS, column, run.row));
                  };
                  const stroke = selected ? TRAINING_WORD_COLOR : event.correction ? TRAINING_CORRECTION_COLOR : colour;
                  return (
                    <g key={`${column}-${run.row}`} role="button" tabIndex={0} aria-label={title} aria-pressed={selected}
                      className={`training-sentence-band${event.correction ? " correction" : ""}`} onClick={choose}
                      aria-disabled={unreached || undefined} style={unreached ? { opacity: 0.3, cursor: "not-allowed" } : undefined}
                      onKeyDown={(keyEvent) => {
                        if (keyEvent.key === "Enter" || keyEvent.key === " ") choose();
                      }}>
                      <title>{title}</title>
                      <rect x={x + 1} y={y + 4} width={Math.max(width - 2, 1)} height={ROW_H - 8} rx={3}
                        fill={event.correction ? TRAINING_CORRECTION_COLOR : colour}
                        fillOpacity={bandFillOpacity(probability, selected, event.correction)} stroke={stroke}
                        strokeOpacity={selected ? 1 : 0.7} strokeWidth={selected ? 2 : 1}
                        strokeDasharray={event.correction ? "3 2" : undefined} className="training-sentence-band-fill" />
                      {/* the word being said */}
                      <WordTick x={x} y={y} colour={event.correction ? TRAINING_CORRECTION_COLOR : colour} />
                      {event.correction ? (
                        <polygon points={`${x + 1},${y + 3} ${x + 7},${y + 3} ${x + 1},${y + 9}`} fill={TRAINING_CORRECTION_COLOR}
                          className="training-sentence-correction-mark" />
                      ) : null}
                      {/* the judge's verdict on this word's envelope: drawn only when it was NOT held (an exception);
                          a held one is in the tooltip and the row's tally */}
                      {held === false ? (
                        <circle cx={x + 11} cy={y + ROW_H / 2} r={3.2} fill={TRAINING_OUTSIDE_COLOR} stroke={TRAINING_OUTSIDE_COLOR}
                          strokeWidth={1.2} className="training-sentence-verdict training-sentence-verdict-outside" />
                      ) : null}
                      {width >= LABEL_MIN_W ? (
                        <text x={x + width / 2} y={y + ROW_H / 2 + 4} textAnchor="middle" className="training-sentence-word"
                          fill={event.correction ? TRAINING_CORRECTION_COLOR : colour}>
                          {bandText(label, probability, showProbability)}
                        </text>
                      ) : null}
                    </g>
                  );
                })}
                {tally !== null ? (
                  <text y={y + ROW_H / 2 + 4} className="training-sentence-tally" aria-label={`${column}: ${tally.title}`}
                    style={tally.ok ? undefined : { fill: TRAINING_OUTSIDE_COLOR }}>
                    <title>{tally.title}</title>
                    <tspan x={GUTTER + plotW + TALLY_SLASH} textAnchor={tally.of ? "end" : "middle"}>{tally.held}</tspan>
                    {tally.of ? <tspan x={GUTTER + plotW + TALLY_SLASH} textAnchor="start">{tally.of}</tspan> : null}
                  </text>
                ) : null}
              </g>
            );
          })}

          {/* the moments that are not words */}
          {markers.map((marker) => (
            <g key={marker.key} aria-label={marker.title}>
              <title>{marker.title}</title>
              <line x1={xFor(marker.at)} x2={xFor(marker.at)} y1={HEAD_H} y2={HEAD_H + TRAINING_COLUMNS.length * ROW_H}
                stroke={marker.colour} strokeDasharray={marker.dash} strokeWidth={marker.width}
                className="training-sentence-marker" />
            </g>
          ))}

          <line x1={GUTTER} x2={GUTTER + plotW} y1={HEAD_H + TRAINING_COLUMNS.length * ROW_H}
            y2={HEAD_H + TRAINING_COLUMNS.length * ROW_H} className="training-sentence-axis" />
          <ScrubberPlay axis={sentenceAxis(trainingSelectionKey(selection)!, reading, stepS)}
            x={GUTTER - SCRUB_KNOB_R - PLAY_GAP - PLAY_W}
            y={HEAD_H + TRAINING_COLUMNS.length * ROW_H + SCRUB_TRACK_Y + SCRUB_TRACK_H / 2 - PLAY_H / 2} />
          <TimeScrubber x0={GUTTER} plotW={plotW} y={HEAD_H + TRAINING_COLUMNS.length * ROW_H} endS={endS} cursorS={cursorS}
            stepS={reading.rowS} onChange={(seconds) => {
              stopCursorPlayback();
              setCursorS(seconds);
            }}
            ticks={tickTimes.flatMap((t, index) => (tickShown[index] ? [{ t, last: index === tickTimes.length - 1 }] : []))} />
          {/* the live executor on its word's row, in flight time (none for a segment with no line: 3D flies nothing) */}
          {autopilot !== null && (autopilot.status === "flying"
            || (autopilot.status === "ready" && autopilotHasLine(autopilot.segment))) ? (
            <AutopilotCursor view={autopilot} reading={reading} x0={GUTTER} plotW={plotW} endS={endS}
              y={HEAD_H + TRAINING_COLUMN_INDEX[autopilot.request.column] * ROW_H} />
          ) : null}
          {/* the cursor, kept on the axis: a thin line through the rows, a cap above them, the scrubber's knob under them */}
          <TimeCursor x={xFor(Math.min(Math.max(cursorS, 0), endS))} top={HEAD_H} bottom={HEAD_H + TRAINING_COLUMNS.length * ROW_H} />
        </svg>
      </div>

      {notesOpen ? (
        <footer className="training-sentence-legend">
          <span className="training-sentence-notes-set">
            Set <code>{selection.setId}</code> ·{" "}
            <button type="button" className="training-details-link-inline" aria-haspopup="dialog"
              onClick={(event) => requestTrainingDetails(SET_SECTION, event.currentTarget)}>
              The set ›
            </button>
          </span>
          <span>{flight.callsign}: {flightFacts}</span>
          <span>
            {kind === "sample" ? `A sentence the base model said by itself at Δ = ${reading.intervalS} s, flown by the executor.`
              : kind === "round" ? `The sentence this round's model said for the aircraft at Δ = ${reading.intervalS} s, flown by the executor among the window's other aircraft.`
              : kind === "closed" ? `The closed-loop reading at Δ = ${reading.intervalS} s, flown by the executor; an orange dashed band is an instruction the reading added to bring the flight back to the observed track.`
              : "The labelled sentence: the labeller's reading of the observed flight (not flown); the dashed lines mark the final captured, the speed left to the pilot and a go-around."}
            {closed === null ? null : ` The solid line at the right: where the flight ended — ${replayText(closed.replay)}.`}
            {kind === "round" && windowOrigin !== undefined && windowOrigin.window.commanded.length > 1
              ? " Reward: each commanded aircraft scores 0.9ⁿ when it lands after n go-arounds and 0 when it causes a loss of separation; the window's W is the sum." : null}
          </span>
          <span>
            A band is an instruction in force until the next one of its row. Click a band to select it (here, in the read-back
            check and in 3D){closed === null ? "" : "; ▶ Fly flies its segment live"}.
            {reading.envelopes === null ? "" : " At a row's end: the judge's checks, red when one is not held; a red dot marks an instruction not held."}
            {reading.wordProbability === null ? "" : " A pale band is an instruction the model was not sure of; the switch Instructions | p shows the probabilities."}
          </span>
          {windowOrigin === undefined ? null : <ModelSettings airport={windowOrigin.sample.airport} model={windowOrigin.sample.model} />}
        </footer>
      ) : null}

      {readbackOpen ? (
        <TrainingReadbackWindow selection={selection} reading={reading} layers={trainingLayers} cursorS={cursorS}
          onCursorChange={setCursorS} column={focusColumn} onColumnChange={setFocusColumn} onClose={() => setReadbackOpen(false)}
          autopilot={autopilot?.status === "ready" ? autopilot.segment : null} />
      ) : null}
    </section>
  );
}
