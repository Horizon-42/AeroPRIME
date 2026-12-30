/**
 * TrainingLegend.tsx
 * ------------------
 * What each colour and symbol in the Learning 3D scene is — one short line per thing DRAWN, in the scene's own symbol, only
 * while it is drawn (its switch on, and the set and flight on screen have it), the full reading in each line's tooltip.
 * The lines are grouped as the scene is: aircraft, trajectories, events, instruction checks, runways and procedure. The
 * names are the thesis's terms (commanded aircraft, surrounding traffic, instruction, glidepath, FAF, DA).
 *
 * It sits above the sentence bar, in the scene's lower right corner, folded until it is opened. The read-back window
 * has its own swatches; the colours are the same (`trainingWordColors.ts`), the symbols the scene's (`chartSymbols.ts`).
 */

import { useState } from "react";
import type { TrainingLayers } from "../context/AppContext";
import type { TrainingFlight, TrainingVocabulary } from "../data/trainingSample";
import type { TrainingDeviationStep } from "../data/trainingDeviation";
import {
  TRAINING_CANDIDATE_COLOR,
  TRAINING_DECISION_FAIL_COLOR,
  TRAINING_DECISION_PASS_COLOR,
  TRAINING_DESIGNATED_COLOR,
  TRAINING_DEVIATION_COLOR,
  TRAINING_ENVELOPE_ALPHA,
  TRAINING_FAILURE_COLOR,
  TRAINING_HEADING_BAND_COLOR,
  TRAINING_SENTENCE_COLOR,
  type TrainingSentenceKind,
  TRAINING_OUTSIDE_COLOR,
  TRAINING_TRACE_COLOR,
  TRAINING_DEVIATION_EDGES_M,
  TRAINING_TRAFFIC_CLASS_COLOR,
  TRAINING_TRAFFIC_COLOR,
  TRAINING_TUBE_COLOR,
  TRAINING_WORD_COLOR,
} from "../utils/trainingWordColors";
import { SwatchIcon, type Swatch } from "./training/chartKit";
import { roundKind, TRAINING_SENTENCE_KIND_TEXT } from "../data/trainingSentenceKind";
import { GROUND_LINE_ALPHA } from "../scene/trainingEntities";
import { PROCEDURE_FLOOR_ALPHA, PROCEDURE_FLOOR_COLOR, PROCEDURE_POINT_COLOR } from "../scene/trainingProcedure";
import { trainingPriorOriginOf } from "../data/trainingPriorSample";
import { useTrainingPriorLayers } from "../data/trainingPriorLayers";
import { lostWith, silentFromS, TRAINING_TRAFFIC_CLASSES, trafficClassOf, trainingWindowOriginOf } from "../data/trainingWindowSample";
import { useTrainingWindowLayers } from "../data/trainingWindowLayers";
import NotesToggle, { NotesList } from "./training/NotesToggle";
import { useTrainingCompare } from "../data/trainingCompare";

type Group = "Aircraft" | "Trajectories" | "Events" | "Instruction checks" | "Runways and procedure";
interface Row { key: string; group: Group; swatch: Swatch; text: string; title: string; shown: boolean }

export default function TrainingLegend({ layers, vocabulary, flight, flown, flownColour: shownColour, selected, deviationSteps, autopilotColour }: {
  layers: TrainingLayers;
  vocabulary: TrainingVocabulary;
  /** The flight on screen: a prior set's and a window set's flight carry their own layers (procedure, traffic, loss). */
  flight: TrainingFlight;
  /** The kind of the flown sentence read (its flown path and DA point are drawn, in its colour), or null: the labelled
   *  sentence, not flown. */
  flown: TrainingSentenceKind | null;
  /** Its colour (its tab's, in its kind's family), or null with ``flown``. */
  flownColour: string | null;
  /** An instruction is selected (a column chosen, and its instruction in force at the selected time): drawn yellow. */
  selected: boolean;
  /** The steps of distance from the observed track the flown path is drawn in (`data/trainingDeviation.ts`). */
  deviationSteps: ReadonlySet<TrainingDeviationStep | null>;
  /** The colour the live executor's segment is drawn in (`autopilotColour`), or null when none is drawn. */
  autopilotColour: string | null;
}) {
  const [open, setOpen] = useState<boolean>(false);
  const priorLayers = useTrainingPriorLayers();
  const windowLayers = useTrainingWindowLayers();
  const prior = trainingPriorOriginOf(flight);
  const win = trainingWindowOriginOf(flight);
  const procedure = (prior !== undefined && priorLayers.procedure) || (win !== undefined && windowLayers.procedure);
  const flownColour = shownColour ?? TRAINING_SENTENCE_COLOR.closedLoop;    // drawn only with a flown sentence
  // the trajectory comparison draws every flown output in its own colour (the panel's list is its key): the selected
  // sentence's own path, end and DA point are not drawn then
  const comparing = useTrainingCompare().on;
  const pathDrawn = flown !== null && !comparing;

  // what a window set draws: the traffic's roles, the losses, the other commanded aircraft, a silence, a moved start
  const place = win === undefined ? -1 : win.window.rounds.indexOf(win.end);
  const classes = new Set((win?.window.traffic ?? []).map(trafficClassOf));
  // the recorded row names the arrivals when the window holds a departure
  const departures = classes.has("departure");
  // a traffic aircraft is red when the aircraft on screen lost separation with it (not with another commanded aircraft)
  const lost = win === undefined ? new Set<string>() : lostWith(win);
  const lostTraffic = win !== undefined && win.window.traffic.some((aircraft) => lost.has(aircraft.key));
  const losses = win !== undefined && windowLayers.loss && win.end.losses.length > 0;
  const others = win === undefined ? [] : win.window.commanded.filter((aircraft) => aircraft !== win.aircraft);
  const othersColour = win === undefined ? TRAINING_TRAFFIC_COLOR
    : TRAINING_SENTENCE_COLOR[roundKind(win.round, win.sample.model.start)];
  const silence = win !== undefined && [win.aircraft, ...(windowLayers.otherCommanded ? others : [])].some((aircraft) =>
    silentFromS(aircraft, aircraft.rounds[place], win.sample.model.rowIntervalS) !== null);

  const rows: Row[] = [
    // ── aircraft ──
    { key: "aircraftObserved", group: "Aircraft", swatch: { kind: "aircraft", colour: TRAINING_TRACE_COLOR }, shown: layers.observed,
      text: "observed aircraft",
      title: "the commanded aircraft where its observed (ADS-B) flight has it at the selected time, as a 3D model in the exported " +
        "attitude: heading, the flight-path angle as its pitch, its bank (wings level for a type without an airframe). " +
        "Its label: heading, bank, flight-path angle and an angle-of-attack reading through a clean-wing lift curve" },
    { key: "aircraftFlown", group: "Aircraft", swatch: { kind: "aircraft", colour: flownColour }, shown: flown !== null,
      text: "flown aircraft (executor)",
      title: `the commanded aircraft where the executor flew it at the selected time — ${TRAINING_SENTENCE_KIND_TEXT[flown ?? "closedLoop"]}; ` +
        "drawn from the first predicted step on (before it only the observed aircraft)" },
    ...TRAINING_TRAFFIC_CLASSES.map((trafficClass): Row => ({
      key: `traffic-${trafficClass}`, group: "Aircraft",
      swatch: { kind: "point", colour: TRAINING_TRAFFIC_CLASS_COLOR[trafficClass], ring: "#000000" },
      shown: windowLayers.traffic && classes.has(trafficClass),
      text: {
        recorded: departures ? "recorded arrival" : "recorded traffic", departure: "recorded departure",
        inserted: "inserted traffic (window A)", moved: "moved traffic (window D)",
      }[trafficClass],
      title: {
        recorded: `${departures ? "an arrival" : "surrounding traffic"} flying its recorded trajectory, not commanded: its position ` +
          "at the selected time and, thin, its trajectory over the window",
        departure: "a departure flying its recorded trajectory from lift-off, not commanded: its position at the selected time " +
          "and, thin, its trajectory over the window",
        inserted: "an aircraft window A inserted into the traffic (not commanded): its position and its trajectory",
        moved: "a recorded aircraft window D moved in time (not commanded): its position and its trajectory",
      }[trafficClass],
    })),
    { key: "trafficLost", group: "Aircraft", swatch: { kind: "point", colour: TRAINING_FAILURE_COLOR, ring: "#000000" },
      shown: windowLayers.traffic && lostTraffic, text: "traffic in a loss of separation",
      title: "a traffic aircraft the commanded aircraft lost separation with: its position and trajectory in red" },
    { key: "otherCommanded", group: "Aircraft", swatch: { kind: "point", colour: othersColour, ring: "#000000" }, shown: others.length > 0,
      text: "other commanded aircraft",
      title: "another aircraft the model commands in this window: its position at the selected time (a click selects it) and, " +
        "with Draw \"Other commanded aircraft\", its flown trajectory, thin" },

    // ── trajectories ──
    { key: "track", group: "Trajectories", swatch: { kind: "line", colour: TRAINING_TRACE_COLOR }, shown: layers.observed,
      text: "observed trajectory", title: "the observed (ADS-B) trajectory in 3D and, dashed on the ground, its ground track" },
    { key: "movedStart", group: "Trajectories", swatch: { kind: "line", colour: TRAINING_TRAFFIC_CLASS_COLOR.moved },
      shown: layers.observed && win !== undefined && win.aircraft.movedStart !== null, text: "moved start (window B)",
      title: "the observed trajectory up to the first predicted step, as window B moved the start (turned, raised or lowered, " +
        "faster or slower); the flown trajectory starts from it" },
    { key: "compared", group: "Trajectories", swatch: { kind: "line", colour: flownColour }, shown: comparing,
      text: "compared trajectories",
      title: "every flown sentence of this item, each in its tab's colour; the one the sentence bar reads is the thicker" },
    { key: "flown", group: "Trajectories", swatch: { kind: "line", colour: flownColour }, shown: pathDrawn,
      text: "flown trajectory (executor)",
      title: `${TRAINING_SENTENCE_KIND_TEXT[flown ?? "closedLoop"]}: the executor flying the instructions from the first predicted ` +
        "step (dashed on the ground: its ground track); the instruction checks judge it" },
    ...([1, 2] as const).map((step): Row => {
      const [near, far] = TRAINING_DEVIATION_EDGES_M;
      return {
        key: `deviation-${step}`, group: "Trajectories", swatch: { kind: "line", colour: TRAINING_DEVIATION_COLOR[step] },
        shown: pathDrawn && deviationSteps.has(step),
        text: step === 1 ? `flown, ${near}–${far} m off the observed` : `flown, over ${far} m off the observed`,
        title: `the flown trajectory where it is ${step === 1 ? `${near} to ${far} m` : `more than ${far} m`} sideways from the ` +
          "observed trajectory: what the closed-loop reading's corrections answer (they bring the flown trajectory back " +
          `to the observed one). Within ${near} m it keeps its own colour. A picture in three steps, not a check`,
      };
    }),
    { key: "silent", group: "Trajectories", swatch: { kind: "line", colour: TRAINING_TRAFFIC_COLOR, dash: "3 2" }, shown: silence,
      text: "no further instructions",
      title: "a commanded aircraft that answered for a loss of separation gets no further instructions: from then on it flies " +
        "on the instructions in force, drawn slate and dashed" },
    ...(autopilotColour === null ? [] : [{ key: "autopilot", group: "Trajectories" as Group, swatch: { kind: "line", colour: autopilotColour } as Swatch,
      shown: true, text: "live executor segment",
      title: "the picked instruction's segment, flown live by the executor (dashed on the ground): blue on the flown trajectory, " +
        `red when any of it is more than ${TRAINING_DEVIATION_EDGES_M[0]} m off it, or it ended otherwise` }]),

    // ── events ──
    { key: "da", group: "Events", swatch: { kind: "symbol", symbol: "waypoint", colour: TRAINING_DECISION_PASS_COLOR }, shown: pathDrawn,
      text: "DA check",
      title: "where the flown trajectory reaches the decision altitude on the way to the threshold: green passed, red " +
        `(${TRAINING_DECISION_FAIL_COLOR}) failed; its distances to the glidepath and the course are in the label and the sentence bar's chip` },
    { key: "loss", group: "Events", swatch: { kind: "line", colour: TRAINING_FAILURE_COLOR, dash: "3 2" }, shown: losses,
      text: "loss of separation",
      title: "the two aircraft at a loss of separation, joined by a dashed red line (thinner and fainter when no commanded " +
        "aircraft answers for it); the distance and the required minimum in the label" },
    { key: "lossEnd", group: "Events", swatch: { kind: "symbol", symbol: "loss", colour: TRAINING_FAILURE_COLOR }, shown: losses,
      text: "aircraft at the loss", title: "where each of the two aircraft was at a loss of separation: a hollow red ring" },
    { key: "selected", group: "Events", swatch: { kind: "line", colour: TRAINING_WORD_COLOR }, shown: selected, text: "selected instruction",
      title: "yellow: the instruction selected in the sentence bar — the stretch it is in force, labelled where it is issued, and its " +
        "check; every other check fades" },

    // ── instruction checks ──
    { key: "heading", group: "Instruction checks", swatch: { kind: "line", colour: TRAINING_HEADING_BAND_COLOR, dash: "3 2", opacity: GROUND_LINE_ALPHA },
      shown: layers.headingBands, text: "heading: judged ground track",
      title: `a heading instruction's judged stretch, on the ground: from ${vocabulary.headingLeadS} s after it is issued, where ` +
        `the track must stay within ±${vocabulary.headingToleranceDeg}° of the target` },
    { key: "fan", group: "Instruction checks", swatch: { kind: "area", colour: TRAINING_HEADING_BAND_COLOR, opacity: TRAINING_ENVELOPE_ALPHA.fan },
      shown: layers.headingBands, text: "heading: band",
      title: `a heading instruction's band in plan: its target track ± ${vocabulary.headingToleranceDeg}° from its first judged ` +
        "point, as long as the stretch it judges — a picture; the verdict is point by point (red outside)" },
    { key: "tube", group: "Instruction checks", swatch: { kind: "area", colour: TRAINING_TUBE_COLOR, opacity: TRAINING_ENVELOPE_ALPHA.tube },
      shown: layers.vertical, text: "altitude: tube",
      title: "an altitude instruction's tube, between its lower and upper limit (a level above the airport elevation E)" },
    { key: "outside", group: "Instruction checks", swatch: { kind: "line", colour: TRAINING_OUTSIDE_COLOR, dash: "3 2" }, shown: true, text: "outside a check",
      title: "red: the judge's check failed — the track outside a heading band (dashed on the ground), an altitude tube not held (its edges)" },

    // ── runways and procedure ──
    { key: "threshold", group: "Runways and procedure", swatch: { kind: "symbol", symbol: "threshold", colour: TRAINING_DESIGNATED_COLOR },
      shown: true, text: "threshold, landing runway",
      title: "the threshold of the runway the flight lands on: a bar across the runway, with its designator (Draw \"Runway labels\")" },
    { key: "candidates", group: "Runways and procedure", swatch: { kind: "symbol", symbol: "threshold", colour: TRAINING_CANDIDATE_COLOR },
      shown: layers.candidates, text: "threshold, candidate runway",
      title: "the threshold of every other runway the runway instruction can select" },
    { key: "region", group: "Runways and procedure", swatch: { kind: "line", colour: TRAINING_DESIGNATED_COLOR, dash: "3 2" }, shown: procedure,
      text: "procedure region",
      title: "the outline of the region the procedure's masks rule (inside the FAF and the LPV cone), on the ground: the runway " +
        "in force at the selected time in its colour and wider, the other candidate runways grey" },
    { key: "floor", group: "Runways and procedure", swatch: { kind: "area", colour: PROCEDURE_FLOOR_COLOR, opacity: PROCEDURE_FLOOR_ALPHA.mine }, shown: procedure,
      text: "OCS floor",
      title: "the lowest height the masks allow on the final, as a surface as wide as the procedure region (fainter for the other " +
        "candidate runways): the W OCS of the LPV minima (FAA Order 8260.58D)" },
    { key: "faf", group: "Runways and procedure", swatch: { kind: "symbol", symbol: "faf", colour: PROCEDURE_POINT_COLOR }, shown: procedure,
      text: "FAF", title: "the final approach fix, where the final approach segment begins (the Maltese cross of the approach charts)" },
    { key: "daPoint", group: "Runways and procedure", swatch: { kind: "symbol", symbol: "waypoint", colour: PROCEDURE_POINT_COLOR }, shown: procedure,
      text: "DA point",
      title: "where the glidepath reaches the decision height: the decision altitude (DA), the missed approach point of an LPV " +
        "approach (the RNAV waypoint star)" },
  ];
  const shown = rows.filter((row) => row.shown);

  return (
    <aside className="training-legend" aria-label="What the 3D scene shows">
      <button type="button" className="training-legend-toggle" aria-expanded={open} onClick={() => setOpen((value) => !value)}>
        {open ? "Legend ▾" : "Legend ▸"}
      </button>
      {open ? (
        <>
          <ul>
            {shown.map((row, index) => (
              <li key={row.key} title={row.title}>
                {index === 0 || shown[index - 1].group !== row.group
                  ? <span className="training-legend-group">{row.group}</span> : null}
                <span className="training-legend-row">
                  <SwatchIcon swatch={row.swatch} />
                  <span>{row.text}</span>
                </span>
              </li>
            ))}
          </ul>
          <NotesToggle label="What each symbol in 3D is">
            <NotesList items={shown.map((row) => ({ key: row.key, name: row.text, text: row.title }))} />
          </NotesToggle>
        </>
      ) : null}
    </aside>
  );
}
