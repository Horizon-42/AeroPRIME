/**
 * trainingSentenceKind.ts
 * -----------------------
 * Which kind of sentence a flown flight on screen is (frontend §3 item 11, D159), from what the flight was derived from:
 * a sample of stage B's prior is the base's; a round of a window is the base's at the start of a campaign that starts
 * from the base and a post-trained model's otherwise (after a round, or at a start from another campaign's round, D162); anything else is the labelled sentence flown by the executor (the closed loop). Each
 * flown sentence of an item has its own colour in its kind's family (`flownOutputs`, `sentenceColours`).
 */

import { TRAINING_SENTENCE_FAMILY, type TrainingSentenceKind } from "../utils/trainingWordColors";
import { trainingPriorOriginOf } from "./trainingPriorSample";
import type { TrainingFlight, TrainingFlownEnd, TrainingSelection, TrainingTrack } from "./trainingSample";
import { TRAINING_OUTCOME_TAG } from "./trainingText";
import {
  roundLabel, TRAINING_WINDOW_START, trainingWindowOriginOf, type TrainingWindowRound, type TrainingWindowStart,
} from "./trainingWindowSample";

/** The kind of the sentences a round of a campaign says: the start is the base's when the campaign starts from the
 *  base, a post-trained model's when it starts from another campaign's round (D162; stage D's from stage C's, D164); a
 *  round after it is a post-trained model's, of stage C and stage D alike (§3 item 11; the user, 2026-11-14). */
export function roundKind(round: TrainingWindowRound, start: TrainingWindowStart | null): "base" | "postTrained" {
  return round === TRAINING_WINDOW_START && start === null ? "base" : "postTrained";
}

/** What each kind is, in a few words (the legends' names). */
export const TRAINING_SENTENCE_KIND_TEXT: Record<TrainingSentenceKind, string> = {
  observed: "the observed track",
  closedLoop: "the closed loop (the labelled sentence flown by the executor)",
  base: "the base's sentence, flown by the executor",
  postTrained: "a post-trained round's sentence, flown by the executor",
};

/** The name of the sentence on screen, as the read-back window's title says it: the labelled sentence, the closed loop at
 *  its Δ, a sample of the prior, a round of a campaign. */
export function sentenceName(flight: TrainingFlight, intervalS: number | null): string {
  if (intervalS === null) return "labelled sentence";
  const prior = trainingPriorOriginOf(flight);
  if (prior?.sentence) return `sample ${prior.sentence.sample} · Δ ${intervalS} s`;
  const window = trainingWindowOriginOf(flight);
  if (window !== undefined) return `${roundLabel(window.round)} · Δ ${intervalS} s`;
  return `closed loop · Δ ${intervalS} s`;
}

/** The kind of the flown sentence of ``flight`` (its closed-loop reading at the Δ on screen). */
export function flownSentenceKind(flight: TrainingFlight): TrainingSentenceKind {
  if (trainingPriorOriginOf(flight)?.sentence) return "base";
  const window = trainingWindowOriginOf(flight);
  if (window !== undefined) return roundKind(window.round, window.sample.model.start);
  return "closedLoop";
}

/** The colours of sentences in their order (the bar's tabs): the n-th of a kind its family's n-th colour
 *  (`TRAINING_SENTENCE_FAMILY`); a sentence not flown (null: the labelled one; the observed track) has none. */
export function sentenceColours(kinds: ReadonlyArray<TrainingSentenceKind | null>): Array<string | null> {
  const seen = { closedLoop: 0, base: 0, postTrained: 0 };
  return kinds.map((kind) => {
    if (kind === null || kind === "observed") return null;
    const family = TRAINING_SENTENCE_FAMILY[kind];
    return family[seen[kind]++ % family.length];
  });
}

/** One flown sentence of the item on screen. */
export interface FlownOutput {
  key: string;
  /** As the sentence bar's tab names it: "Δ 2 s", "Closed loop", "0" (a sample), "Start", "r3". */
  label: string;
  /** Long, for a tooltip: "round 3: landed". */
  title: string;
  track: TrainingTrack;
  outcome: TrainingFlownEnd;
  kind: Exclude<TrainingSentenceKind, "observed">;
  colour: string;
  /** The one the sentence bar shows (none on the Labelled tab). */
  selected: boolean;
}

/** Every flown sentence of the selected item, in the sentence bar's tab order (after Labelled), each in its colour —
 *  the one list the tabs, the 3D paths, the read-back and the comparison colour by. ``intervalS``: the reading on screen
 *  (null: the labelled sentence, so none is selected). */
export function flownOutputs(selection: TrainingSelection, intervalS: number | null): FlownOutput[] {
  const { flight } = selection;
  const labelled = intervalS === null;
  type Output = Omit<FlownOutput, "colour">;
  let outputs: Output[];
  const prior = trainingPriorOriginOf(flight);
  const window = trainingWindowOriginOf(flight);
  if (prior !== undefined) {
    const closed = prior.flight.head.closedLoop[String(prior.sample.model.rowIntervalS)];
    outputs = [
      { key: "closed-loop", label: "Closed loop", title: `Closed loop: ${TRAINING_OUTCOME_TAG[closed.replay.outcome]}`, track: closed.flown,
        outcome: closed.replay.outcome, kind: "closedLoop", selected: !labelled && prior.which === "closedLoop" },
      ...prior.flight.sentences.map((sentence): Output => ({
        key: `sample-${sentence.sample}`, label: `${sentence.sample}`, title: `Sample ${sentence.sample}: ${TRAINING_OUTCOME_TAG[sentence.outcome]}`,
        track: sentence.flown, outcome: sentence.outcome, kind: "base", selected: !labelled && prior.which === sentence.sample,
      })),
    ];
  } else if (window !== undefined) {
    outputs = window.aircraft.rounds.map((sentence): Output => ({
      key: sentence.round === TRAINING_WINDOW_START ? "start" : `round-${sentence.round}`,
      label: sentence.round === TRAINING_WINDOW_START ? "Start" : `r${sentence.round}`,
      title: `${roundLabel(sentence.round)}: ${TRAINING_OUTCOME_TAG[sentence.outcome]}`, track: sentence.flown, outcome: sentence.outcome,
      kind: roundKind(sentence.round, window.sample.model.start), selected: !labelled && window.round === sentence.round,
    }));
  } else {
    outputs = selection.vocabulary.rowIntervalsS.map((interval): Output => {
      const closed = flight.closedLoop[String(interval)];
      return { key: `interval-${interval}`, label: `Δ ${interval} s`, title: `Closed loop at Δ ${interval} s: ${TRAINING_OUTCOME_TAG[closed.replay.outcome]}`,
        track: closed.flown, outcome: closed.replay.outcome, kind: "closedLoop", selected: intervalS === interval };
    });
  }
  const colours = sentenceColours(outputs.map((output) => output.kind));
  return outputs.map((output, index) => ({ ...output, colour: colours[index]! }));
}

/** The colour of the flown sentence on screen (``intervalS``: its reading's Δ — a flown sentence is on screen). */
export function flownSentenceColour(selection: TrainingSelection, intervalS: number): string {
  const shown = flownOutputs(selection, intervalS).find((output) => output.selected);
  if (shown === undefined) throw new Error(`no flown sentence of ${selection.flight.flightKey} is on screen at Δ ${intervalS} s`);
  return shown.colour;
}
