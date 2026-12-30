/**
 * TrainingPanel.tsx
 * -----------------
 * The Training task's left-dock panel: which exported set, which flight, which envelopes are drawn — for the stage-A
 * vocabulary (`TRAINING_READING_RULE`, five columns). Design: `docs/learning/ts_transformer/two_tier/design/vocabulary.md`
 * §12.1 A23.
 *
 * It owns the index and the set's fetch, and opens the set (`TrainingFlightSession`) — the session publishes the flight on
 * screen through `trainingSelection`, which the sentence bar, the read-back window and the 3D layer draw. The dock keeps
 * it mounted from its first visit on, only ``hidden`` in the other tasks (`WorkbenchLeftDock`): its session — set, flight,
 * Δ, live answer — outlives a task switch.
 *
 * It reads `training/index_v5.json` and nothing else: never the instruction-v3 view's `training/index.json`. The states
 * all name what failed:
 *   ① no index                      → the path, the command, the dev-server restart (AV5)
 *   ② an index of another schema    → the schema found and the one this view reads
 *   ③ a set that fails to parse     → THAT set alone, with the field (a sample of another schema: its name and the expected)
 *   ④ an entry that is not a set entry → named on its own; the others still load (AV6)
 *
 * ONE LAYOUT FOR EVERY SET KIND (outline §6.2), IN LAYERS, NOTHING SAID TWICE (the user, 2026-11-15), TOP TO BOTTOM: the
 * header and its ⓘ — what the panel's words mean, in general (`LearningGlossary`), nothing of one set; the set — its kind,
 * the set, its whole name and one line, what landed, the one way to the DETAILS PAGE (`TrainingDetails`: the set, the
 * models' statistics; frontend §3 item 3, D159; also opened by the sentence bar's notes; the dock never unfolds it); the
 * list of flights or windows and, under it, the item on screen — the window, the sentence, the selected time — and the
 * slider; the Draw switches. No intent text (AV63).
 * The panel owns the page's state (`useDetailsPage`) and gives it to every stage's session, which supplies its sections.
 * The sentence on screen is chosen by the sentence bar's tabs, which the session gives (`data/trainingTabs.ts`).
 *
 * And THE EXECUTOR, LIVE (`useTrainingAutopilot`, run here): a word picked in the sentence bar — its Fly button, or a band
 * clicked — is flown by the backend now, never read from the file; the bar says the answer (`TrainingAutopilotStatus`).
 */

import { useEffect, useMemo, useState } from "react";
import { useApp } from "../context/AppContext";
import useTrainingAutopilot from "../hooks/useTrainingAutopilot";
import useTrainingPriorIndex from "../hooks/useTrainingPriorIndex";
import useTrainingWindowIndex, { type TrainingWindowIndexState } from "../hooks/useTrainingWindowIndex";
import TrainingPriorSession from "./training/TrainingPriorSession";
import TrainingWindowSession from "./training/TrainingWindowSession";
import ProblemBox from "./training/ProblemBox";
import TrainingFlightSession, { flownSummary } from "./training/TrainingFlightSession";
import LearningGlossary, { type LearningSetKind } from "./training/LearningGlossary";
import { STATISTICS_SECTION, useDetailsPage } from "./training/PanelParts";
import { SetChooser, type SetChoice } from "./training/SetParts";
import { labelledSetName, newestFirst, setNames } from "../data/trainingSetNames";
import useTrainingSet from "../hooks/useTrainingSet";
import { isMissingJsonAsset } from "../utils/fetchJson";
import {
  fetchTrainingIndex,
  fetchTrainingSample,
  TRAINING_SPLITS,
  type TrainingIndex,
  type TrainingSample,
  type TrainingSetEntry,
} from "../data/trainingSample";
import { TRAINING_SET_KIND_NAME } from "../data/trainingText";
import type { TrainingWindowStage } from "../data/trainingWindowSample";

/** The sets the panel shows: stage A's, B's, C's windows or D's. */
type Viewing = "stageA" | "prior" | "window" | "multi";
/** Each viewing's set kind, as the chooser names it. */
const VIEWING_KIND: Record<Viewing, keyof typeof TRAINING_SET_KIND_NAME> = { stageA: "A", prior: "B", window: "C", multi: "D" };

type IndexState =
  | { status: "loading" }
  | { status: "absent" }
  | { status: "invalid"; problem: string }
  | { status: "ready"; index: TrainingIndex };

function EmptyState({ airport }: { airport: string }) {
  return (
    <div className="training-empty" role="status">
      <p className="training-empty-title">No Learning sets are published for {airport}.</p>
    </div>
  );
}

export default function TrainingPanel({ hidden }: { hidden: boolean }) {
  const { activeAirportCode } = useApp();
  const airport = activeAirportCode || "—";

  const [indexState, setIndexState] = useState<IndexState>({ status: "loading" });
  const [setId, setSetId] = useState<string | null>(null);
  /** Whose sets the panel shows: stage A's (`index_v5.json`), stage B's prior sets (`index_prior_v3.json`), stage C's
   *  window sets (`index_post_v5.json`) or stage D's (`index_multi_v3.json`, frontend §5.1) — B, C and D offered only
   *  where the airport has the file. */
  const [viewing, setViewing] = useState<Viewing>("stageA");
  const priorIndex = useTrainingPriorIndex(activeAirportCode || null);
  const windowIndexes: Record<TrainingWindowStage, TrainingWindowIndexState> = {
    C: useTrainingWindowIndex(activeAirportCode || null, "C"),
    D: useTrainingWindowIndex(activeAirportCode || null, "D"),
  };
  // a switch is offered where the airport has such sets (or an index to complain about); an airport without the one chosen
  // at the last airport shows stage A
  const offered = (index: TrainingWindowIndexState | typeof priorIndex) =>
    (index.status === "ready" && index.index.sets.length > 0) || index.status === "invalid";
  const priorOffered = offered(priorIndex);
  const windowOffered = { C: offered(windowIndexes.C), D: offered(windowIndexes.D) };
  const showing: Viewing = (viewing === "prior" && priorOffered) || (viewing === "window" && windowOffered.C)
    || (viewing === "multi" && windowOffered.D) ? viewing : "stageA";
  /** The kinds the chooser offers, as the ⓘ names them. */
  const offeredKinds: LearningSetKind[] = ["A", ...(priorOffered ? ["B" as const] : []), ...(windowOffered.C ? ["C" as const] : []),
    ...(windowOffered.D ? ["D" as const] : [])];
  /** The window stage on screen (C or D), or null. */
  const windowStage: TrainingWindowStage | null = showing === "window" ? "C" : showing === "multi" ? "D" : null;
  const windowIndex = windowStage === null ? null : windowIndexes[windowStage];
  // the details page's state, given to every stage's session (a panel hidden in another task keeps no page open)
  const details = useDetailsPage(hidden);
  useTrainingAutopilot();

  // ── the index ─────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!activeAirportCode) return;
    let live = true;
    setIndexState({ status: "loading" });
    setSetId(null);
    fetchTrainingIndex(activeAirportCode)
      .then((parsed) => {
        if (!live) return;
        if (!parsed.ok) {
          setIndexState({ status: "invalid", problem: parsed.problem });
          return;
        }
        setIndexState({ status: "ready", index: parsed.value });
        setSetId(newestFirst(parsed.value.sets)[0]?.id ?? null);
      })
      .catch((error: unknown) => {
        if (!live) return;
        // "Not exported yet" and "exported but broken" are different answers; `isMissingJsonAsset` also catches vite's
        // SPA fallback HTML, which is what a 404 under `public/data` looks like.
        if (isMissingJsonAsset(error)) setIndexState({ status: "absent" });
        else setIndexState({ status: "invalid", problem: error instanceof Error ? error.message : String(error) });
      });
    return () => {
      live = false;
    };
  }, [activeAirportCode]);

  const entry: TrainingSetEntry | null = useMemo(() => {
    if (indexState.status !== "ready") return null;
    return indexState.index.sets.find((item) => item.id === setId) ?? null;
  }, [indexState, setId]);

  const choices: SetChoice[] = useMemo(() => {
    if (indexState.status !== "ready") return [];
    const listed = newestFirst(indexState.index.sets);
    const names = setNames(listed, labelledSetName);
    return listed.map((item) => ({ id: item.id, name: names.get(item.id)!, count: `${item.flights} flights`, smoke: false }));
  }, [indexState]);

  // ── the chosen set (the one loader of every stage, outline §6.2 item 5) ─────
  const setState = useTrainingSet<TrainingSample>(activeAirportCode && entry ? `${activeAirportCode}/${entry.id}/${entry.file}` : null,
    () => fetchTrainingSample(activeAirportCode, entry!.file, entry!.id, TRAINING_SPLITS));      // stage A's sets (D109)

  const sample = setState.status === "ready" ? setState.sample : null;
  // whether a window or prior session is on screen
  const windowShown = windowIndex !== null && windowIndex.status === "ready" && !!activeAirportCode && windowIndex.index.airport === activeAirportCode;
  const priorShown = showing === "prior" && priorIndex.status === "ready" && !!activeAirportCode;
  // what the page says of the sets, by their kind's name (never a file path: display audit)
  const kindName = TRAINING_SET_KIND_NAME[VIEWING_KIND[showing]];
  const unreadable = `The ${kindName} sets of ${airport} cannot be read.`;

  return (
    <section className="training-panel" aria-label="Learning" hidden={hidden}>
      <header className="training-panel-header">
        {/* the module's name (its tab's); the code and data keep "training" */}
        <h2>Learning</h2>
        {/* what the panel's words mean, in general; the set itself is on the details page (its "Landed" line) */}
        <LearningGlossary offered={offeredKinds} shown={VIEWING_KIND[showing]} />
      </header>

      {priorOffered || windowOffered.C || windowOffered.D ? (
        <label className="training-field">
          <span>Kind</span>
          <select value={showing} onChange={(event) => setViewing(event.target.value as Viewing)}>
            <option value="stageA">{TRAINING_SET_KIND_NAME.A}</option>
            {priorOffered ? <option value="prior">{TRAINING_SET_KIND_NAME.B}</option> : null}
            {windowOffered.C ? <option value="window">{TRAINING_SET_KIND_NAME.C}</option> : null}
            {windowOffered.D ? <option value="multi">{TRAINING_SET_KIND_NAME.D}</option> : null}
          </select>
        </label>
      ) : null}
      {windowStage !== null && windowIndex !== null && windowIndex.status === "invalid" ? (
        <ProblemBox title={unreadable} detail={windowIndex.problem} />
      ) : null}
      {windowShown && windowStage !== null ? (
        <>
          {windowIndex.index.rejected.map((item) => (
            <ProblemBox key={item.id} title={`Entry ${item.id} was rejected.`} detail={item.problem} />
          ))}
          {/* keyed by the airport: another airport's index never opens with this one's set, window or round */}
          <TrainingWindowSession key={`${windowStage}:${activeAirportCode}:${windowIndex.index.airport}`} airport={activeAirportCode}
            stage={windowStage} sets={windowIndex.index.sets} details={details} />
        </>
      ) : null}
      {showing === "prior" && priorIndex.status === "invalid" ? (
        <ProblemBox title={unreadable} detail={priorIndex.problem} />
      ) : null}
      {priorShown ? (
        <>
          {priorIndex.index.rejected.map((item) => (
            <ProblemBox key={item.id} title={`Entry ${item.id} was rejected.`} detail={item.problem} />
          ))}
          <TrainingPriorSession key={activeAirportCode} airport={activeAirportCode} sets={priorIndex.index.sets} details={details} />
        </>
      ) : null}

      {showing !== "stageA" ? null : <>
      {indexState.status === "loading" ? <p className="training-note" role="status">Reading the sets …</p> : null}
      {indexState.status === "absent" ? <EmptyState airport={airport} /> : null}
      {indexState.status === "invalid" ? (
        <ProblemBox title={unreadable} detail={indexState.problem} />
      ) : null}

      {indexState.status === "ready" ? (
        <>
          {indexState.index.sets.length > 0 ? (
            <SetChooser sets={choices}
              setId={setId} onChange={setSetId} landed={sample === null ? null : flownSummary(sample)}
              onOpenDetails={details.open(STATISTICS_SECTION)} />
          ) : null}

          {/* ④ an entry that is not a set entry names itself and its field; the others load */}
          {indexState.index.rejected.map((item) => (
            <ProblemBox key={item.id} title={`Entry ${item.id} was rejected.`} detail={item.problem} />
          ))}
          {indexState.index.sets.length === 0 && indexState.index.rejected.length === 0
            ? <p className="training-note">The index lists no set.</p> : null}
          {setState.status === "loading" ? <p className="training-note" role="status">Loading the set …</p> : null}
          {/* ③ a set that fails; the others are untouched */}
          {setState.status === "invalid" ? <ProblemBox title={`Set ${setId} cannot be read.`} detail={setState.problem} /> : null}

          {activeAirportCode && entry !== null ? (
            <TrainingFlightSession airport={activeAirportCode} sample={sample} entry={entry} choices={choices} details={details} />
          ) : null}
        </>
      ) : null}
      </>}
    </section>
  );
}
