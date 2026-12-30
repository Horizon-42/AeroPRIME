/**
 * TrainingPriorSession.tsx
 * ------------------------
 * The Training panel over a prior set of stage B (`data/trainingPriorSample.ts`), in the layout every stage shares (outline
 * §6.2): the set chooser with its details link, the list of flights, one line per readout and the Draw box. Of the
 * flight on screen the SENTENCE BAR'S TABS choose the sentence — Labelled (the labeller's open-loop reading of the observed
 * flight), Closed loop (stage A's closed-loop sentence at the prior's Δ) and each sentence the prior said in free
 * generation, Sample 0, 1 … (`data/trainingTabs.ts`); the bar, the read-back window and the 3D layers draw it as stage A
 * draws a sentence (`trainingPriorFlightView`). The left panel has no second chooser.
 *
 * Its readouts, one line each: "This sentence" and "Sentences" open the DETAILS PAGE (modal; two sections, frontend §3
 * item 3, D159: the set and the experiment, the models' statistics) on the statistics; "At the
 * cursor" (the probability the prior gave "go-around", whether the procedure permitted one, on final or not, the words the
 * masks blocked) opens nothing — it follows the cursor, so it stays in the panel. Under the readouts, the cursor slider
 * (frontend §6.1) carries, on a sample's tab, the probability of "go-around" along the sentence. The procedure's limits are
 * drawn in 3D (`useTrainingProcedureLayer`; the Draw switch here).
 *
 * A click on a word of the sentence on screen flies its segment live (`useTrainingPriorAutopilot`).
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { useApp, useTrainingCursor } from "../../context/AppContext";
import useTrainingPriorAutopilot from "../../hooks/useTrainingPriorAutopilot";
import useTrainingSet from "../../hooks/useTrainingSet";
import { setTrainingPriorLayer, useTrainingPriorLayers } from "../../data/trainingPriorLayers";
import {
  fetchTrainingPriorSample,
  trainingPriorFlightView,
  trainingPriorSelectionOf,
  TRAINING_PRIOR_BLOCKED_COLUMNS,
  type TrainingPriorFlight,
  type TrainingPriorSample,
  type TrainingPriorSentence,
  type TrainingPriorSetEntry,
  type TrainingPriorWhich,
} from "../../data/trainingPriorSample";
import { readingRowAt, trainingReadingOf, type TrainingFlownEnd } from "../../data/trainingSample";
import { firstStepMark, goAroundLine } from "../../data/trainingSlider";
import { checkMark, TRAINING_OUTCOME_TAG } from "../../data/trainingText";
import { publishTrainingTabs, useTrainingTabs, type TrainingTab } from "../../data/trainingTabs";
import { useTrainingSetResults } from "../../data/trainingSetResults";
import CursorSlider from "./CursorSlider";
import ProblemBox from "./ProblemBox";
import TrainingDetails, { type TrainingDetailsSection } from "./TrainingDetails";
import { DrawBox, SET_SECTION, LabelSwitches, LayerSwitches, ReadoutLine, STATISTICS_SECTION, type DetailsPage } from "./PanelParts";
import StatisticsSection from "./StatisticsSection";
import { stageBStatistics } from "../../data/trainingStatistics";
import { detailsContext, ExperimentSection, ItemList, SetChooser } from "./SetParts";
import { priorRunName, priorSetName, setNames } from "../../data/trainingSetNames";
import { countText } from "../../utils/countText";

/** The tabs of a flight: its labelled sentence, its closed-loop sentence and each sample the prior said. */
const LABELLED = "labelled";
const CLOSED_LOOP = "closed-loop";
const sampleTab = (sample: number) => `sample-${sample}`;


/** The seconds from the first predicted step to a flown sentence's end (the executor's cycles). */
function endS(flight: TrainingPriorFlight, intervalS: number, endCycle: number): number {
  return endCycle * flight.head.closedLoop[String(intervalS)].cycleS;
}

/** A flown sentence's ending as the tabs, lines and tables say it: the outcome, its time, the DA check, the go-arounds. */
function ending(outcome: TrainingFlownEnd, seconds: number, decision: { passed: boolean } | null, goArounds: number | null): string {
  return `${TRAINING_OUTCOME_TAG[outcome]} at ${seconds.toFixed(0)} s` +
    (decision === null ? "" : ` · DA ${checkMark(decision.passed)}`) + (goArounds === null ? "" : ` · ${countText(goArounds, "go-around")}`);
}

/** The flight's tabs (outline §6.2 item 2). */
function flightTabs(sample: TrainingPriorSample, flight: TrainingPriorFlight): TrainingTab[] {
  const intervalS = sample.model.rowIntervalS;
  const closed = flight.head.closedLoop[String(sample.model.rowIntervalS)];
  return [
    { id: LABELLED, label: "Labelled", outcome: null, kind: null,
      title: "The labeller's reading of the observed flight (open loop): its instructions on the 2 s rows; not flown" },
    { id: CLOSED_LOOP, label: "Closed loop", outcome: closed.replay.outcome, kind: "closedLoop",
      title: `The closed-loop sentence of the flight at Δ = ${intervalS} s, flown by the executor — ` +
        ending(closed.replay.outcome, endS(flight, sample.model.rowIntervalS, closed.replay.endCycle), closed.replay.crossing?.decision ?? null, null) },
    ...flight.sentences.map((sentence) => ({
      // the tab says the sample's number alone; its tooltip says what it is (the user, 2026-10-06)
      id: sampleTab(sentence.sample), label: `${sentence.sample}`, outcome: sentence.outcome, kind: "base" as const,
      title: `A sentence the base model said (sample ${sentence.sample}, temperature ${sample.model.temperature}), flown by the executor — ` +
        ending(sentence.outcome, endS(flight, sample.model.rowIntervalS, sentence.endCycle), sentence.crossing?.decision ?? null, sentence.goArounds),
    })),
  ];
}

/** The sentence a tab stands for. */
function whichOf(tab: string): TrainingPriorWhich {
  return tab === LABELLED || tab === CLOSED_LOOP ? "closedLoop" : Number(tab.slice("sample-".length));
}

/** The set's sentences that landed, by sample (the set's one line in the panel). */
function samplesSummary(sample: TrainingPriorSample): string {
  return [...new Set(sample.flights.flatMap((item) => item.sentences.map((s) => s.sample)))].sort((a, b) => a - b).map((s) => {
    const all = sample.flights.flatMap((item) => item.sentences.filter((x) => x.sample === s));
    return `sample ${s} ${all.filter((x) => x.outcome === "landed").length}/${all.length}`;
  }).join(" · ");
}

/** "At the selected time": the readout's one line (the probability along the sentence is on the cursor slider's track). A leaf: it
 *  reads the Training cursor. */
function AtTheCursor({ sample, flight, sentence }: {
  sample: TrainingPriorSample; flight: TrainingPriorFlight; sentence: TrainingPriorSentence | null;
}) {
  const { trainingCursorS } = useTrainingCursor();
  if (sentence === null) return <ReadoutLine name="At the selected time" summary="a sample's records: choose a sample's tab (0, 1 …)" />;
  const view = trainingPriorFlightView(sample, flight, sentence.sample);
  const reading = trainingReadingOf(view, sample.vocabulary.stepS, sample.model.rowIntervalS);
  const row = Math.max(readingRowAt(reading, trainingCursorS) ?? 0, 0);
  const probability = sentence.goAroundProbability;
  // a column a set of an earlier schema does not record is left out
  const blocked = TRAINING_PRIOR_BLOCKED_COLUMNS.flatMap((column) => {
    const rows = sentence.blocked[column];
    return rows === undefined ? [] : [`${column} ${rows[row].length}`];
  }).join(", ");
  const summary = `row ${row}: go-around ${(probability[row] * 100).toFixed(1)} %, ${sentence.goAroundPermitted[row] ? "permitted" : "not permitted"}, ` +
    `${sentence.onFinal[row] ? "on final" : "not on final"} · blocked ${blocked}`;
  return <ReadoutLine name="At the selected time" summary={summary} />;
}

export default function TrainingPriorSession({ airport, sets, details }: {
  airport: string; sets: TrainingPriorSetEntry[]; details: DetailsPage;
}) {
  const { setTrainingSelection, setTrainingIntervalS } = useApp();
  const layers = useTrainingPriorLayers();
  useTrainingPriorAutopilot();
  // the newest set first, and opened first: the index lists the sets in the order they were written (the user,
  // 2026-10-24: a set with the words' probabilities opens, not an older one without them)
  const listed = useMemo(() => [...sets].reverse(), [sets]);
  const [setId, setSetId] = useState<string | null>(listed[0]?.id ?? null);
  const [flightKey, setFlightKey] = useState<string | null>(null);
  const entry = sets.find((item) => item.id === setId) ?? null;
  const state = useTrainingSet(entry === null ? null : `${airport}/${entry.id}/${entry.file}`,
    () => fetchTrainingPriorSample(airport, entry!.file, entry!.id));

  const sample = state.status === "ready" ? state.sample : null;
  // the flight on screen: the one chosen if this set has it, else the set's first
  const flight = sample === null ? null : sample.flights.find((item) => item.head.flightKey === flightKey) ?? sample.flights[0] ?? null;

  // ── the tabs: the session gives them, the bar chooses (outline §6.2 item 2) ──
  const scope = sample === null || flight === null ? null : `B/${airport}/${sample.setId}/${flight.head.flightKey}`;
  const tabList = useMemo(() => (sample === null || flight === null ? [] : flightTabs(sample, flight)), [sample, flight]);
  const shared = useTrainingTabs();
  const last = useRef<string>(sampleTab(0));
  // the bar's choice in this scope; on a new flight or set, the last tab chosen where it has one, else its first sample
  const firstSample = tabList.find((tab) => tab.id.startsWith("sample-"))?.id ?? CLOSED_LOOP;
  const chosen = shared !== null && shared.scope === scope && tabList.some((tab) => tab.id === shared.chosen) ? shared.chosen
    : tabList.some((tab) => tab.id === last.current) ? last.current : firstSample;
  // only a choice made among the tabs of an item on screen is remembered (not the fallback while a set loads)
  useEffect(() => {
    if (scope !== null) last.current = chosen;
  }, [scope, chosen]);
  useEffect(() => {
    if (scope !== null) publishTrainingTabs({ scope, tabs: tabList, chosen });
  }, [scope, tabList, chosen]);
  useEffect(() => () => publishTrainingTabs(null), []);

  // the sentence on screen, read at the prior's Δ (Labelled: the open-loop reading)
  const which = whichOf(chosen);
  useEffect(() => {
    if (sample !== null) setTrainingIntervalS(chosen === LABELLED ? null : sample.model.rowIntervalS);
  }, [sample, chosen, setTrainingIntervalS]);
  useEffect(() => {
    if (sample === null || flight === null) {
      setTrainingSelection(null);
      return;
    }
    setTrainingSelection(trainingPriorSelectionOf(sample, trainingPriorFlightView(sample, flight, which)));
  }, [sample, flight, which, setTrainingSelection]);
  useEffect(() => () => setTrainingSelection(null), [setTrainingSelection]);

  const said = flight === null || which === "closedLoop" ? null : flight.sentences.find((item) => item.sample === which) ?? null;
  // the slider's marks (frontend §6.1): the first predicted step (the prior's Δ) on every tab; on a sample's tab, the
  // probability of "go-around" at each of its rows
  const marks = useMemo(() => {
    if (sample === null || flight === null) return [];
    const first = firstStepMark(flight.head.closedLoop[String(sample.model.rowIntervalS)].startS);
    if (said === null) return [first];
    const reading = trainingReadingOf(trainingPriorFlightView(sample, flight, said.sample), sample.vocabulary.stepS, sample.model.rowIntervalS);
    return [first, goAroundLine(reading, said.goAroundProbability)];
  }, [sample, flight, said]);


  // ── the details page: the set and the models' statistics (frontend §3 item 3, D159) ──
  const results = useTrainingSetResults("B", airport, setId);
  const b = results.status === "ready" ? results.results : null;
  const absent = state.status === "invalid" ? `the set cannot be read: ${state.problem}` : "the set is loading";
  const sections: TrainingDetailsSection[] = [
    // the first section always has a body: the set's provenance comes from its index entry, not its sample
    entry === null ? { id: SET_SECTION, title: "The set", body: <p className="training-details-lede">The index lists no set.</p> } : {
      id: SET_SECTION, title: "The set",
      body: <ExperimentSection setId={entry.id} provenance={`the free-generation readout ${priorRunName(entry.source.readout)}`} windows={null} /> },
    sample === null ? { id: STATISTICS_SECTION, title: "The models' statistics", body: null, absent }
      : { id: STATISTICS_SECTION, title: "The models' statistics",
        body: <StatisticsSection table={stageBStatistics(sample, b)} results={results} /> },
  ];

  const names = setNames(listed, priorSetName);
  const choices = listed.map((item) => ({ id: item.id, name: names.get(item.id)!, count: `${item.flights} flights · ${item.sentences} sentences`,
    smoke: item.source.smoke }));
  return (
    <>
      {details.shown !== null ? (
        <TrainingDetails context={detailsContext(airport, choices, setId)}
          sections={sections} sectionId={details.shown.section} onSection={details.show} onClose={details.close}
          opener={details.shown.opener} />
      ) : null}
      <SetChooser sets={choices} setId={setId} onChange={(id) => setSetId(id)} landed={sample === null ? null : samplesSummary(sample)}
        onOpenDetails={details.open(STATISTICS_SECTION)} />
      {state.status === "loading" ? <p className="training-note" role="status">Loading the set …</p> : null}
      {state.status === "invalid" ? <ProblemBox title={`Set ${setId} cannot be read.`} detail={state.problem} /> : null}

      {sample === null ? null : (
        <>
          <ItemList heading="Flights" active={flight?.head.flightKey ?? null} onSelect={setFlightKey}
            items={sample.flights.map((item) => ({
              key: item.head.flightKey, callsign: item.head.callsign, runway: item.head.runway, stratum: item.head.stratum,
              landed: item.sentences.filter((s) => s.outcome === "landed").length, of: item.sentences.length, title: item.head.flightKey,
              outcomes: item.sentences.map((s) => `sample ${s.sample}: ${TRAINING_OUTCOME_TAG[s.outcome]}`).join("; "),
            }))} />
          {flight === null ? null : (
            <ul className="training-details-links" aria-label="Readouts">
              <ReadoutLine name="This sentence" summary={
                chosen === LABELLED ? "the labelled sentence (not flown)"
                  : said === null ? `closed loop: ${ending(flight.head.closedLoop[String(sample.model.rowIntervalS)].replay.outcome,
                    endS(flight, sample.model.rowIntervalS, flight.head.closedLoop[String(sample.model.rowIntervalS)].replay.endCycle),
                    flight.head.closedLoop[String(sample.model.rowIntervalS)].replay.crossing?.decision ?? null, null)}`
                    : `sample ${said.sample}: ${ending(said.outcome, endS(flight, sample.model.rowIntervalS, said.endCycle), said.crossing?.decision ?? null, said.goArounds)}`} />
              <AtTheCursor sample={sample} flight={flight} sentence={said} />
            </ul>
          )}
          <CursorSlider marks={marks} />
          <DrawBox>
            <LayerSwitches />
            <label title="each candidate runway's procedure limits: the outline of the region its masks rule (inside the FAF and the LPV cone), the floor the masks allow there, the DA point (✦) and the FAF (✠); the runway in force at the selected time in its colour">
              <input type="checkbox" checked={layers.procedure} onChange={(event) => setTrainingPriorLayer("procedure", event.target.checked)} />
              Procedure limits
            </label>
            <LabelSwitches />
          </DrawBox>
        </>
      )}
    </>
  );
}
