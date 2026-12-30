/**
 * LearningGlossary.tsx
 * --------------------
 * The Learning panel header's ⓘ: what the panel's words mean, in general — the set kinds offered, and the terms of the kind
 * on screen (its sentences, its list's count, its outcomes). Nothing of one set or one experiment: the set itself is on
 * the details page (the user, 2026-11-15: an info button explains only general information).
 */

import { TRAINING_SET_KIND_NAME, TRAINING_OUTCOME_TEXT } from "../../data/trainingText";
import NotesToggle, { NotesList } from "./NotesToggle";

export type LearningSetKind = keyof typeof TRAINING_SET_KIND_NAME;

const KIND_TEXT: Record<LearningSetKind, string> = {
  A: "observed flights, each read as instructions by the labeller and flown back by the executor",
  B: "the sentences the base model said by itself for observed flights, each flown by the executor",
  C: "windows of recorded traffic in which the model commands one aircraft, round by round of its training",
  D: "windows of recorded traffic in which the model commands every arrival",
};

const ALL: readonly LearningSetKind[] = ["A", "B", "C", "D"];

/** A term: its name, what it means, the set kinds that use it. */
const TERMS: Array<{ name: string; text: string; kinds: readonly LearningSetKind[] }> = [
  { name: "Labelled sentence", kinds: ALL, text: "the labeller's reading of the recorded flight as instructions; not flown" },
  { name: "Closed loop", kinds: ["A", "B"],
    text: "the labelled reading flown by the executor; where the flight drifts from the observed track, the reading adds instructions to bring it back" },
  { name: "Δ", kinds: ["A", "B"], text: "the row interval: a model or a closed-loop reading says its instructions on rows Δ seconds apart" },
  { name: "Sample 0, 1 …", kinds: ["B"], text: "a sentence the base model said by itself for the flight, flown by the executor" },
  { name: "Round", kinds: ["C", "D"], text: "one step of the model's training; Start is the model the training starts from" },
  { name: "Window", kinds: ["C", "D"],
    text: "recorded arrival traffic over a stretch of time, as it was or altered: an aircraft inserted or moved in time, or the traffic compressed" },
  { name: "n/m landed", kinds: ["A"], text: "in the list: of the flight's closed-loop sentences, one per Δ, those that landed" },
  { name: "n/m landed", kinds: ["B"], text: "in the list: of the flight's samples, those that landed" },
  { name: "n/m landed", kinds: ["C"], text: "in the list: of the commanded aircraft's rounds, those that landed" },
  { name: "n/m landed", kinds: ["D"], text: "in the list: the commanded aircraft that landed in the last round (a window of one: its rounds that landed)" },
  { name: "Landed", kinds: ALL, text: TRAINING_OUTCOME_TEXT.landed.replace(/^landed: /, "") },
  { name: "DA check", kinds: ["A", "B"],
    text: "at the decision altitude: within the approach cone of the centreline and near enough to the glidepath" },
  { name: "Go-around", kinds: ["B", "C", "D"], text: "the instruction to abandon the approach and try again" },
  { name: "Go-around probability", kinds: ["B"],
    text: "the probability the base model gave a go-around at the selected time; permitted: the procedure allows one there" },
  { name: "Blocked", kinds: ["B"], text: "the instructions the procedure's limits ruled out at the selected time, counted by column" },
  { name: "Loss of separation", kinds: ["C", "D"], text: "two aircraft closer than the IFR separation minimum" },
  { name: "Reward", kinds: ["C", "D"],
    text: "each commanded aircraft scores 0.9ⁿ when it lands after n go-arounds and 0 when it causes a loss of separation; a window's W is the sum" },
  { name: "Silent", kinds: ["D"], text: "an aircraft the model no longer speaks to after a loss it answered for; it flies on" },
];

/** The ⓘ: the kinds ``offered`` by the chooser, then the terms of the kind ``shown``. */
export default function LearningGlossary({ offered, shown }: { offered: readonly LearningSetKind[]; shown: LearningSetKind }) {
  const items = [
    ...offered.map((kind) => ({ key: `kind-${kind}`, name: TRAINING_SET_KIND_NAME[kind], text: KIND_TEXT[kind] })),
    ...TERMS.filter((term) => term.kinds.includes(shown)).map((term) => ({ key: term.name, name: term.name, text: term.text })),
  ];
  return (
    <NotesToggle label="What the Learning view shows">
      <NotesList items={items} />
    </NotesToggle>
  );
}
