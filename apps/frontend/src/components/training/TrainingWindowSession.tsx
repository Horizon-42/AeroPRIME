/**
 * TrainingWindowSession.tsx
 * -------------------------
 * The Training panel over a window set of stage C (`data/trainingWindowSample.ts`), in the layout every stage shares
 * (outline §6.2): the set chooser with its details link, the list of windows, one line per readout, the cursor slider
 * (frontend §6.1: its marks the first predicted step and the round's loss of separation; stage D's spans the window's scene,
 * not one aircraft's sentence: the user, 2026-10-12) and the Draw box.
 * A window holds a list of commanded aircraft (frontend §5.7, the window format of stages C and D); stage C's windows
 * hold one, and this view shows it (stage D's aircraft strip chooses among several, F3). Of the window on screen the
 * SENTENCE BAR'S TABS choose the sentence — Labelled (the labeller's open-loop reading of the recorded flight of the
 * commanded aircraft) and each round's sentence for it, Start (what the campaign starts from: the base, or another
 * campaign's round, D162), r0, r1 …
 * (`data/trainingTabs.ts`); the bar, the read-back window and the 3D layers draw it as stage A draws a sentence (a round's
 * sentence is published as a closed-loop sentence at the set's Δ, `trainingWindowFlightView`). The left panel has no
 * second chooser.
 *
 * Its readouts, one line each: "This round" and "Rounds" open the DETAILS PAGE (two sections, frontend §3 item 3, D159:
 * the set and the experiment, the models' statistics) on the statistics; "The window" (its kind and its other aircraft by
 * role) opens nothing. A window set holds no records of the speaker: no row inspector (post-training D125). The other aircraft and the
 * loss are drawn in 3D (`useTrainingWindowLayer`; the Draw switches here).
 *
 * A click on a word of the sentence on screen flies its segment live (`useTrainingAutopilot`).
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { useApp, useTrainingCursor } from "../../context/AppContext";
import useTrainingSet from "../../hooks/useTrainingSet";
import { setTrainingWindowLayer, useTrainingWindowLayers, useTrainingWindowPick } from "../../data/trainingWindowLayers";
import {
  countedOutcome,
  fetchTrainingWindowSample,
  lossesOf,
  mostTrafficAtOnce,
  roundLabel,
  onAircraftClock,
  otherOf,
  silentFromS,
  TRAINING_WINDOW_START,
  TRAINING_TRAFFIC_CLASSES,
  trafficClassOf,
  trainingWindowFlightView,
  trainingWindowSelectionOf,
  type TrainingWindow,
  type TrainingWindowAircraft,
  type TrainingWindowCohort,
  type TrainingWindowRound,
  type TrainingWindowRoundEnd,
  type TrainingWindowSample,
  type TrainingWindowSentence,
  type TrainingWindowSetEntry,
  type TrainingWindowStage,
  type TrainingWindowStart,
  windowReward,
  windowSceneEndS,
} from "../../data/trainingWindowSample";
import { readingAxisEndS, trainingReadingOf } from "../../data/trainingSample";
import { TRAINING_OUTCOME_TAG } from "../../data/trainingText";
import {
  firstStepMark,
  lossMark,
  sceneAxis,
  sceneLossMark,
  sentenceAxis,
  silenceMark,
  type TrainingSliderAxis,
} from "../../data/trainingSlider";
import { publishTrainingTabs, useTrainingTabs, type TrainingTab } from "../../data/trainingTabs";
import { useTrainingSetResults } from "../../data/trainingSetResults";
import { windowStatistics } from "../../data/trainingStatistics";
import { roundKind } from "../../data/trainingSentenceKind";
import CursorSlider from "./CursorSlider";
import ProblemBox from "./ProblemBox";
import TrainingDetails, { type TrainingDetailsSection } from "./TrainingDetails";
import { DrawBox, SET_SECTION, LabelSwitches, LayerSwitches, ReadoutLine, STATISTICS_SECTION, type DetailsPage } from "./PanelParts";
import StatisticsSection from "./StatisticsSection";
import AircraftStrip from "./AircraftStrip";
import { detailsContext, ExperimentSection, ItemList, SetChooser } from "./SetParts";
import { newestFirst, runName, setNames, windowSetName } from "../../data/trainingSetNames";
import { callsignOfKey } from "../../utils/flightKey";
import { countText } from "../../utils/countText";

const LABELLED = "labelled";
const roundTab = (round: TrainingWindowRound) => (round === "start" ? "start" : `round-${round}`);

/** What a window's kind is, in words. */
export const TRAINING_WINDOW_KIND_TEXT: Record<TrainingWindow["kind"], string> = {
  real: "real: the recorded traffic as it was",
  A: "A: one recorded flight of another time inserted",
  D: "D: the aircraft ahead moved in time",
  B: "B: the commanded aircraft's start moved",
  compressed: "compressed: every other aircraft moved toward the commanded aircraft",
};

/** The cursor of a window. When a window comes on screen, at its row 0 (D129), so the other aircraft show from the start
 *  (the cursor resets to the flight's row 0, which is before the window's, with each flight on screen). On a change of the
 *  round or of the selected aircraft (stage D), at the window's instant it was at (frontend §6.1: kept on the window's
 *  clock, each aircraft's flight clock ``clockS`` from it), or at the nearer end of the slider's axis (``fromS`` …
 *  ``toS``, on the cursor's clock) when that does not reach it — also between Labelled and the round whose flight it is
 *  read on (one derived flight, so the provider keeps the cursor: it is only clamped). Between those changes the cursor is
 *  the user's. A LEAF: it reads the Training cursor, which moves on every chart hover. ``windowKey``: the window's identity
 *  (its set and place); ``flightKey``: the derived flight of the window, aircraft and round — the cursor is set only once
 *  that flight is the one on screen (the session publishes it after this leaf's effect has run), never on the flight
 *  before; ``labelled``: the labelled sentence is on screen; ``clockS``: the aircraft's flight time at the window's row 0. */
export function WindowCursor({ windowKey, flightKey, labelled, clockS, fromS, toS }: {
  windowKey: string; flightKey: string; labelled: boolean; clockS: number; fromS: number; toS: number;
}) {
  const { trainingSelection } = useApp();
  const { trainingCursorS, setTrainingCursorS } = useTrainingCursor();
  const onScreen = trainingSelection?.flight.flightKey === flightKey;
  /** The sentence last on screen and its cursor's last instant on the WINDOW's clock. */
  const kept = useRef<{ windowKey: string; flightKey: string; labelled: boolean; windowS: number } | null>(null);
  useEffect(() => {
    if (!onScreen) return;
    const clamp = (atS: number) => Math.min(Math.max(atS, fromS), toS);
    const last = kept.current;
    if (last !== null && last.flightKey === flightKey) {
      if (last.labelled !== labelled) {
        // the same flight read as another sentence: the provider kept the cursor; clamp it to this sentence's axis
        last.labelled = labelled;
        const atS = clamp(trainingCursorS);
        last.windowS = atS - clockS;
        if (atS !== trainingCursorS) setTrainingCursorS(atS);
        return;
      }
      last.windowS = trainingCursorS - clockS;
      return;
    }
    // another flight on screen: the setter is its own (a new flight, a new setter), set once
    const atS = clamp(last !== null && last.windowKey === windowKey ? last.windowS + clockS : clockS);
    kept.current = { windowKey, flightKey, labelled, windowS: atS - clockS };
    setTrainingCursorS(atS);
  }, [onScreen, windowKey, flightKey, labelled, clockS, fromS, toS, trainingCursorS, setTrainingCursorS]);
  return null;
}

/** A round's ending for a commanded aircraft as the tabs, lines and tables say it: the outcome, its time, the reward, the
 *  losses of separation it is in. */
function ending(aircraft: TrainingWindowAircraft, sentence: TrainingWindowSentence, end: TrainingWindowRoundEnd): string {
  const seconds = sentence.flown.tS[sentence.flown.tS.length - 1] - aircraft.firstStepS;
  const losses = lossesOf(end, aircraft.datasetId);
  return `${TRAINING_OUTCOME_TAG[sentence.outcome]} at ${seconds.toFixed(0)} s · reward ${sentence.reward.toFixed(2)} · ` +
    (losses.length === 0 ? "no loss of separation"
      : `loss of separation with ${losses.map((loss) => callsignOfKey(otherOf(loss, aircraft.datasetId))).join(", ")}`);
}

/** A round's tab label (outline §6.2 item 2): short, r1, r2 … (the user, 2026-10-06), and Start for the start
 *  (the user, 2026-11-14: its model by name, `startName`, is in the sentence bar's notes). */
export function roundTabLabel(round: TrainingWindowRound): string {
  return round === TRAINING_WINDOW_START ? "Start" : `r${round}`;
}

/** The tabs of a commanded aircraft of a window of a set whose campaign starts from ``start``. */
function windowTabs(window: TrainingWindow, aircraft: TrainingWindowAircraft, start: TrainingWindowStart | null): TrainingTab[] {
  return [
    { id: LABELLED, label: "Labelled", outcome: null, kind: null,
      title: "The labeller's open-loop reading of the recorded flight of the commanded aircraft; not flown" +
        (window.kind === "B" ? ". This window starts from a moved start (window B): the reading is of the flight as recorded" : "") },
    ...aircraft.rounds.map((sentence, place) => ({
      id: roundTab(sentence.round), label: roundTabLabel(sentence.round), outcome: sentence.outcome,
      kind: roundKind(sentence.round, start),
      title: `The sentence ${roundLabel(sentence.round)}'s model said for the commanded aircraft, flown by the executor among the ` +
        `window's other aircraft — ${ending(aircraft, sentence, window.rounds[place])} · ${countText(sentence.goArounds, "go-around")}`,
    })),
  ];
}

/** What a set's windows are, as the details page's first section says it (frontend §5.7): a draw, or a window list's
 *  windows and the sentence of what chose them. */
export function cohortText(cohort: TrainingWindowCohort): string {
  if (cohort.form === "case") {
    const n = cohort.numbers;
    const numbers = n.from === "train"
      ? `run ${n.draw} of window ${n.place} of round ${n.round}'s training draw`
      : `draw ${n.draw} of the selection readout's window ${n.place}`;
    return `Case ${cohort.case}: ${cohort.title}. ${cohort.why} Flown again with the numbers of ${numbers} ` +
      `(case library ${cohort.library}).`;
  }
  if (cohort.form === "listed") {
    return `Listed windows: ${cohort.windows} of the ${cohort.listCount} of the window list ${cohort.list} — ${cohort.chose}. ` +
      `Each flew with the numbers of seed ${cohort.seed} and its place in the list, the same in every campaign.` +
      (cohort.notFound.length === 0 ? "" : ` ${cohort.notFound.length} of the list's windows here are none of this campaign's select windows: ` +
        `${cohort.notFound.map((item) => item.flight).join(", ")}.`);
  }
  return `Drawn windows: ${cohort.windows} of the ${cohort.split} days (${cohort.perAirport} real windows of each airport, seed ${cohort.seed}, ` +
    `kinds ${cohort.kinds.join(", ")}) — ${cohort.drawnFrom}.`;
}

/** A window as the list shows it (outline §6.2, frontend §5.1): its anchor's callsign ("+k" for its k other commanded
 *  aircraft), recorded runway and kind; its commanded aircraft landed of all in its last round, each round's in the
 *  tooltip — landed as the readouts count it (`countedOutcome`). */
function windowItem(item: TrainingWindow) {
  const [anchor] = item.commanded;
  const landedIn = (place: number) => item.commanded.filter((aircraft) => countedOutcome(item, place, aircraft) === "landed").length;
  const several = item.commanded.length > 1;
  const last = item.rounds.length - 1;
  return {
    key: String(item.index), callsign: several ? `${anchor.head.callsign} +${item.commanded.length - 1}` : anchor.head.callsign,
    runway: `recorded ${anchor.head.runway}`,
    runwayTitle: "the runway the flight landed on in the record (a round's sentence may say another)",
    stratum: item.c === null ? item.kind : `${item.kind} · c ${item.c}`,
    landed: several ? landedIn(last) : item.rounds.filter((_, place) => countedOutcome(item, place, anchor) === "landed").length,
    of: several ? item.commanded.length : anchor.rounds.length,
    more: `${item.traffic.length} other`, title: anchor.head.flightKey,
    outcomes: several
      ? item.rounds.map((end, place) => `${roundLabel(end.round)}: ${landedIn(place)}/${item.commanded.length} landed`).join("; ")
      : item.rounds.map((end, place) => `${roundLabel(end.round)}: ${TRAINING_OUTCOME_TAG[countedOutcome(item, place, anchor)]}`).join("; "),
  };
}

/** Stage D's "this round" (frontend §5.1): W and the count of commanded aircraft, landed (as the readouts count it,
 *  `countedOutcome`), go-arounds, silent aircraft, and the round's losses of separation, between commanded aircraft and
 *  with recorded ones. */
function roundReadout(window: TrainingWindow, place: number): string {
  const said = window.commanded.map((aircraft) => aircraft.rounds[place]);
  const ids = new Set(window.commanded.map((aircraft) => aircraft.datasetId));
  const losses = window.rounds[place].losses;
  const between = losses.filter((loss) => loss.aircraft.every((key) => ids.has(key))).length;
  const landed = window.commanded.filter((aircraft) => countedOutcome(window, place, aircraft) === "landed").length;
  return `W ${windowReward(window, place).toFixed(2)} of ${said.length} · ${landed} landed · ` +
    `${said.reduce((sum, s) => sum + s.goArounds, 0)} go-arounds · ${said.filter((s) => s.silentFromRow !== null).length} silent · ` +
    `${countText(between, "loss", "losses")} of separation between commanded aircraft, ${losses.length - between} with recorded`;
}

/** Stage D's "this aircraft" (frontend §5.1): its callsign, its outcome and reward r in the round, the row it is silent
 *  from, its join time in the window (``sentence`` null: the labelled sentence on screen). */
function aircraftReadout(aircraft: TrainingWindowAircraft, sentence: TrainingWindowSentence | null): string {
  const said = sentence === null ? "the labelled sentence"
    : `${TRAINING_OUTCOME_TAG[sentence.outcome]} · r ${sentence.reward.toFixed(2)}` +
      (sentence.silentFromRow === null ? "" : ` · silent from row ${sentence.silentFromRow}`);
  return `${aircraft.head.callsign} · ${said} · joins at ${aircraft.joinS.toFixed(0)} s`;
}

/** The commanded aircraft that landed in each round over the set's windows, as the readouts count it (`countedOutcome`):
 *  the set's one line in the panel. */
function roundsSummary(sample: TrainingWindowSample): string {
  return sample.model.rounds.map((round, place) => {
    const said = sample.windows.flatMap((window) => window.commanded.map((aircraft) => countedOutcome(window, place, aircraft)));
    return `${roundTabLabel(round)} ${said.filter((outcome) => outcome === "landed").length}/${said.length}`;
  }).join(" · ");
}

export default function TrainingWindowSession({ airport, stage, sets, details }: {
  airport: string; stage: TrainingWindowStage; sets: TrainingWindowSetEntry[]; details: DetailsPage;
}) {
  const { mode, setTrainingSelection, setTrainingIntervalS } = useApp();
  const layers = useTrainingWindowLayers();
  const listed = useMemo(() => newestFirst(sets), [sets]);
  const [setId, setSetId] = useState<string | null>(listed[0]?.id ?? null);
  /** The window on screen: its set and its place there (a choice made in another set never selects in this one). */
  const [placed, setPlaced] = useState<{ setId: string; index: number } | null>(null);
  const entry = sets.find((item) => item.id === setId) ?? null;
  const state = useTrainingSet(entry === null ? null : `${airport}/${entry.id}/${entry.file}`,
    () => fetchTrainingWindowSample(airport, entry!.file, entry!.id, stage));

  const sample = state.status === "ready" ? state.sample : null;
  const place = sample === null ? null : placed !== null && placed.setId === sample.setId ? placed.index : 0;
  const window = sample === null || place === null ? null : sample.windows[place] ?? null;
  const windowKey = sample === null || window === null ? null : `${sample.setId}/${window.index}`;
  // the commanded aircraft on screen (stage C's windows command one; stage D's strip, keys and scene choose among several,
  // frontend §5.2): the one chosen in this window, else its first
  const [picked, setPicked] = useState<{ windowKey: string; member: number } | null>(null);
  const member = window !== null && picked !== null && picked.windowKey === windowKey && picked.member < window.commanded.length
    ? picked.member : 0;
  const aircraft = window === null ? null : window.commanded[member];
  const select = (next: number) => {
    if (windowKey !== null) setPicked({ windowKey, member: next });
  };
  const count = window?.commanded.length ?? 0;
  useEffect(() => {
    // the panel stays mounted, hidden, in the other tasks (AV28): the keys are Training's only there
    if (count < 2 || mode !== "training") return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "[" && event.key !== "]") return;
      const target = event.target as HTMLElement | null;
      if (target !== null && (target.isContentEditable || ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName))) return;
      event.preventDefault();
      setPicked((last) => {
        const now = last !== null && last.windowKey === windowKey ? last.member : 0;
        return { windowKey: windowKey!, member: event.key === "]" ? Math.min(now + 1, count - 1) : Math.max(now - 1, 0) };
      });
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [count, windowKey, mode]);
  // a commanded aircraft clicked in the scene (`useTrainingWindowLayer`) is selected
  const scenePick = useTrainingWindowPick();
  const lastPick = useRef<number | null>(scenePick?.count ?? null);
  useEffect(() => {
    if (scenePick === null || scenePick.count === lastPick.current) return;
    lastPick.current = scenePick.count;
    const found = window?.commanded.findIndex((item) => item.datasetId === scenePick.datasetId) ?? -1;
    if (found >= 0 && windowKey !== null) setPicked({ windowKey, member: found });
  }, [scenePick, window, windowKey]);

  // ── the tabs: the session gives them, the bar chooses (outline §6.2 item 2) ──
  const scope = sample === null || window === null ? null : `${stage}/${airport}/${sample.setId}/window-${window.index}`;
  const tabList = useMemo(() => (sample === null || window === null || aircraft === null ? []
    : windowTabs(window, aircraft, sample.model.start)), [sample, window, aircraft]);
  const shared = useTrainingTabs();
  const last = useRef<string | null>(null);
  // a window opens on the last tab chosen where it has one, else on its last round
  const lastRound = tabList.length > 0 ? tabList[tabList.length - 1].id : LABELLED;
  const chosen = shared !== null && shared.scope === scope && tabList.some((tab) => tab.id === shared.chosen) ? shared.chosen
    : last.current !== null && tabList.some((tab) => tab.id === last.current) ? last.current : lastRound;
  // only a choice made among the tabs of an item on screen is remembered (not the fallback while a set loads)
  useEffect(() => {
    if (scope !== null) last.current = chosen;
  }, [scope, chosen]);
  useEffect(() => {
    if (scope !== null) publishTrainingTabs({ scope, tabs: tabList, chosen });
  }, [scope, tabList, chosen]);
  useEffect(() => () => publishTrainingTabs(null), []);

  // the round on screen (Labelled reads the open-loop sentence of the round last flown on screen: the same head)
  const shown: TrainingWindowRound | null = window === null ? null
    : chosen === LABELLED ? window.rounds[window.rounds.length - 1].round
      : window.rounds.find((item) => roundTab(item.round) === chosen)!.round;
  const shownPlace = window === null || shown === null ? -1 : window.rounds.findIndex((item) => item.round === shown);
  useEffect(() => {
    if (sample !== null) setTrainingIntervalS(chosen === LABELLED ? null : sample.model.rowIntervalS);
  }, [sample, chosen, setTrainingIntervalS]);
  useEffect(() => {
    if (sample === null || window === null || aircraft === null || shown === null) {
      setTrainingSelection(null);
      return;
    }
    setTrainingSelection(trainingWindowSelectionOf(sample, trainingWindowFlightView(sample, window, aircraft, shown)));
  }, [sample, window, aircraft, shown, setTrainingSelection]);
  useEffect(() => () => setTrainingSelection(null), [setTrainingSelection]);

  const sentence = aircraft === null || shownPlace < 0 ? null : aircraft.rounds[shownPlace];
  const end = window === null || shownPlace < 0 ? null : window.rounds[shownPlace];
  // the round's sentence on screen as the views read it
  const view = sample === null || window === null || aircraft === null || shown === null ? null
    : trainingWindowFlightView(sample, window, aircraft, shown);
  const reading = useMemo(() => (sample === null || view === null ? null
    : trainingReadingOf(view, sample.vocabulary.stepS, chosen === LABELLED ? null : sample.model.rowIntervalS)), [sample, view, chosen]);
  // the slider's axis (frontend §6.1): stage C's the sentence's, on the aircraft's flight clock; stage D's the window
  // scene's, on the window's clock (the user, 2026-10-12: several aircraft are commanded), its round's whatever the tab
  const axis = useMemo((): TrainingSliderAxis | null => {
    if (sample === null || window === null || aircraft === null || view === null || reading === null || shownPlace < 0) return null;
    const stepS = sample.vocabulary.stepS;
    return sample.stage === "D"
      ? sceneAxis(`${sample.setId}/${window.index}`, windowSceneEndS(window, shownPlace), stepS, aircraft.clockS)
      : sentenceAxis(view.flightKey, reading, stepS);
  }, [sample, window, aircraft, view, reading, shownPlace]);
  const silentS = sample === null || aircraft === null || sentence === null || chosen === LABELLED ? null
    : silentFromS(aircraft, sentence, sample.model.rowIntervalS);
  // its marks, on its clock: the first predicted step on every tab; on a round's tab, stage C's losses of separation the
  // aircraft is in, stage D's every loss of the round and the aircraft's silence
  const marks = useMemo(() => {
    if (sample === null || aircraft === null || end === null || reading === null || axis === null) return [];
    const onAxis = (flightS: number) => flightS - axis.offsetS;
    const losses = chosen === LABELLED ? [] : sample.stage === "D"
      ? end.losses.map((loss) => sceneLossMark(loss.timeS, loss.aircraft))
      : lossesOf(end, aircraft.datasetId).map((loss) => lossMark(onAircraftClock(aircraft, loss.timeS), otherOf(loss, aircraft.datasetId)));
    return [firstStepMark(onAxis(aircraft.firstStepS)), ...losses,
      ...(silentS === null ? [] : [silenceMark(onAxis(silentS), onAxis(readingAxisEndS(reading)))])];
  }, [sample, aircraft, end, reading, axis, chosen, silentS]);

  // ── the details page: the set and the models' statistics (frontend §3 item 3, D159) ──
  const results = useTrainingSetResults(stage, airport, setId);
  const c = results.status === "ready" ? results.results : null;
  const absent = state.status === "invalid" ? `the set cannot be read: ${state.problem}` : "the set is loading";
  // the window's other aircraft by class, the recorded ones named arrivals beside departures
  const traffic = { recorded: 0, departure: 0, inserted: 0, moved: 0 };
  for (const aircraft of window?.traffic ?? []) traffic[trafficClassOf(aircraft)] += 1;
  const trafficText = {
    recorded: traffic.departure > 0 ? countText(traffic.recorded, "recorded arrival") : `${traffic.recorded} recorded`,
    departure: countText(traffic.departure, "recorded departure"), inserted: `${traffic.inserted} inserted`, moved: `${traffic.moved} moved`,
  };
  const sections: TrainingDetailsSection[] = [
    // the first section always has a body: the set's provenance comes from its index entry, not its sample
    entry === null ? { id: SET_SECTION, title: "The set", body: <p className="training-details-lede">The index lists no set.</p> } : {
      id: SET_SECTION, title: "The set",
      body: <ExperimentSection setId={entry.id} provenance={`the campaign ${runName(entry.model.campaign)}`} windows={cohortText(entry.cohort)} /> },
    sample === null ? { id: STATISTICS_SECTION, title: "The models' statistics", body: null, absent }
      : { id: STATISTICS_SECTION, title: "The models' statistics",
        body: <StatisticsSection table={windowStatistics(sample, c)} results={results} /> },
  ];

  const names = setNames(listed, windowSetName);
  const choices = listed.map((item) => ({ id: item.id, name: names.get(item.id)!, count: `${item.windows} windows`,
    smoke: item.source.smoke || item.source.campaignSmoke }));
  return (
    <>
      {details.shown !== null ? (
        <TrainingDetails context={detailsContext(airport, choices, setId)}
          sections={sections} sectionId={details.shown.section} onSection={details.show} onClose={details.close}
          opener={details.shown.opener} />
      ) : null}
      <SetChooser sets={choices} setId={setId} onChange={(id) => setSetId(id)} landed={sample === null ? null : roundsSummary(sample)}
        onOpenDetails={details.open(STATISTICS_SECTION)} />
      {state.status === "loading" ? <p className="training-note" role="status">Loading the set …</p> : null}
      {state.status === "invalid" ? <ProblemBox title={`Set ${setId} cannot be read.`} detail={state.problem} /> : null}

      {sample === null ? null : (
        <>
          <ItemList heading="Windows" active={window === null ? null : String(window.index)}
            onSelect={(key) => setPlaced({ setId: sample.setId, index: Number(key) })}
            items={sample.windows.map((item) => windowItem(item))} />
          {window === null || aircraft === null || sentence === null || end === null ? null : (
            <ul className="training-details-links" aria-label="Readouts">
              {/* the window, then the round on screen (and stage D's aircraft): the item, then its sentence */}
              <ReadoutLine name="The window" summary={sample.stage === "D"
                ? `${TRAINING_WINDOW_KIND_TEXT[window.kind]}${window.c === null ? "" : ` · c ${window.c}`} · ` +
                  `${window.commanded.length} commanded · at most ${mostTrafficAtOnce(window)} recorded at once`
                : `${TRAINING_WINDOW_KIND_TEXT[window.kind]} · ` + (window.traffic.length === 0 ? "no other aircraft"
                  : TRAINING_TRAFFIC_CLASSES.filter((item) => traffic[item] > 0).map((item) => trafficText[item]).join(", "))} />
              <ReadoutLine name="This round" summary={chosen === LABELLED ? `the labelled sentence${sample.stage === "D" ? "s" : ""} (not flown)`
                : sample.stage === "D" ? roundReadout(window, shownPlace) : `${roundLabel(sentence.round)}: ${ending(aircraft, sentence, end)}`} />
              {sample.stage === "D"
                ? <ReadoutLine name="This aircraft" summary={aircraftReadout(aircraft, chosen === LABELLED ? null : sentence)} /> : null}
            </ul>
          )}
          {window === null ? null : (
            <AircraftStrip aircraft={window.commanded} place={chosen === LABELLED ? null : shownPlace} selected={member} onSelect={select} />
          )}
          <CursorSlider marks={marks} axis={axis} />
          {window === null || aircraft === null || view === null || axis === null ? null : (
            <WindowCursor windowKey={windowKey!} flightKey={view.flightKey} labelled={chosen === LABELLED}
              clockS={aircraft.clockS} fromS={axis.offsetS} toS={axis.offsetS + axis.endS} />
          )}
          <DrawBox>
            <LayerSwitches />
            {window !== null && window.commanded.length > 1 ? (
              <label title="the flown trajectories of the window's other commanded aircraft in the round (their positions stay; a click on one selects it)">
                <input type="checkbox" checked={layers.otherCommanded} onChange={(event) => setTrainingWindowLayer("otherCommanded", event.target.checked)} />
                Other commanded aircraft
              </label>
            ) : null}
            <label title="the surrounding traffic, not commanded: each aircraft's trajectory over the window in its role's colour, and its position at the selected time">
              <input type="checkbox" checked={layers.traffic} onChange={(event) => setTrainingWindowLayer("traffic", event.target.checked)} />
              Surrounding traffic
            </label>
            <label title="each loss of separation of the round: the two aircraft at that time, joined by a red line">
              <input type="checkbox" checked={layers.loss} onChange={(event) => setTrainingWindowLayer("loss", event.target.checked)} />
              Loss of separation
            </label>
            <label title="each candidate runway's procedure limits: the outline of the region its masks rule (inside the FAF and the LPV cone), the floor the masks allow there, the DA point (✦) and the FAF (✠); the runway in force at the selected time in its colour">
              <input type="checkbox" checked={layers.procedure} onChange={(event) => setTrainingWindowLayer("procedure", event.target.checked)} />
              Procedure limits
            </label>
            <LabelSwitches />
          </DrawBox>
        </>
      )}
    </>
  );
}
