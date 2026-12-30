/**
 * trainingText.ts
 * ---------------
 * The Training views' words for what the files hold — one spelling of each, shared by the panel, the sentence bar (and
 * its live-executor line), the read-back window and the 3D labels, so the export and the live executor never word one
 * judge's outcome two ways.
 */

import { TRAINING_AUTOPILOT_SEGMENT_END, type TrainingAutopilotSegment, type TrainingAutopilotView } from "./trainingAutopilot";
import type { AutopilotFailure } from "./trainingAutopilotRequest";
import type {
  TrainingColumn, TrainingCrossing, TrainingDecision, TrainingFlownEnd, TrainingLandingEvaluation, TrainingLandingGate,
  TrainingReplay,
} from "./trainingSample";
import type { TrainingTrafficClass } from "./trainingWindowSample";

/** The four kinds of sets as the views name them (the user, 2026-11-14): stage A's labelled read-back, stage B's base
 *  model, stage C's windows with one commanded aircraft, stage D's with every arrival commanded. */
export const TRAINING_SET_KIND_NAME = { A: "Labelled", B: "Base Model", C: "Single Command", D: "All Commanded" } as const;

/** The five columns as the views name them. */
export const TRAINING_COLUMN_LABEL: Record<TrainingColumn, string> = {
  runway: "Runway", heading: "Heading", altitude: "Altitude", angle: "Angle", speed: "Speed",
};

/** What each column's words say, for the legend and the notes. */
export const TRAINING_COLUMN_MEANING: Record<TrainingColumn, string> = {
  runway: "the runway the flight is cleared to land on, or go-around",
  heading: "the track to fly, relative to the course of the runway in force (+ to the right)",
  altitude: "a level above the airport elevation E to hold, or \"no level-off\"",
  angle: "the descent angle to fly (level, a descent class, or a climb)",
  speed: "the ground speed to fly, or left to the pilot",
};

/** How the executor's flight ended (the judge's outcomes, `simulation/landing_judge.py`), in words. */
export const TRAINING_OUTCOME_TEXT: Record<TrainingFlownEnd, string> = {
  landed: "landed: crossed the threshold lined up, and the evaluation passed the crossing (lateral, vertical and speed)",
  landing_failed: "crossed the threshold lined up, but the evaluation failed the crossing (lateral, vertical or speed)",
  crossed_other_runway: "crossed another runway's threshold, lined up to land on it",
  ground_contact: "reached the threshold's elevation before the threshold",
  timeout: "did not get there within its time limit",
  dynamics_failure: "left the dynamics (a non-finite state, no airspeed or a stall)",
  lost_separation: "lost separation from another aircraft of its window: its flight ended there",
};

/** A class of a window's traffic, in words. */
export const TRAINING_TRAFFIC_CLASS_TEXT: Record<TrainingTrafficClass, string> = {
  recorded: "recorded", departure: "recorded departure", inserted: "inserted", moved: "moved",
};

/** A loss of separation's kind (the rule that was broken), in words. MIRROR of `traffic_scene.separation`'s kinds. */
export const TRAINING_LOSS_KIND_TEXT = {
  in_trail: "in trail",
  diagonal: "diagonal",
  radar_or_vertical: "radar or vertical",
  at_threshold: "at the threshold",
} as const;
export type TrainingLossKind = keyof typeof TRAINING_LOSS_KIND_TEXT;

/** The windows with a loss of separation, by the pair that lost it, in words. MIRROR of the pairs of
 *  `ts_transformer.multi.census` (a readout's ``loss_windows``). */
export const TRAINING_LOSS_PAIR_TEXT = {
  commanded_commanded: "between commanded aircraft",
  commanded_answers: "with a recorded aircraft, the commanded one responsible",
  records_kept: "with a recorded aircraft responsible, its record keeping separation",
  recorded_only: "with a recorded aircraft responsible, its record losing it too",
} as const;
export type TrainingLossPair = keyof typeof TRAINING_LOSS_PAIR_TEXT;

/** The title of the Learning view's details page (the module's name, its tab's). */
export const TRAINING_DETAILS_TITLE = "Learning details";

/** The same, as a short tag: the flight list, the bar's chip. */
export const TRAINING_OUTCOME_TAG: Record<TrainingFlownEnd, string> = {
  landed: "landed",
  landing_failed: "landing failed",
  crossed_other_runway: "other runway",
  ground_contact: "ground contact",
  timeout: "timed out",
  dynamics_failure: "dynamics failure",
  lost_separation: "lost separation",
};

export function checkMark(ok: boolean): string {
  return ok ? "✓" : "✗";
}

/** Where the threshold was passed: "1.5 m right of the centreline, 20.8 m above the threshold". */
export function crossingText(crossing: TrainingCrossing): string {
  return `${Math.abs(crossing.crossM).toFixed(1)} m ${crossing.crossM >= 0 ? "right" : "left"} of the centreline, ` +
    `${crossing.heightM.toFixed(1)} m above the threshold`;
}

/** The decision-altitude check in one line: its verdict, and each of the two values it is made of with its mark. */
export function decisionText(decision: TrainingDecision): string {
  return `DA check ${decision.passed ? "passed" : "failed"} · ` +
    `${Math.abs(decision.rightM).toFixed(1)} m ${decision.rightM >= 0 ? "right" : "left"} of the centreline ` +
    `(cone half width ${decision.coneHalfWidthM.toFixed(1)} m) ${checkMark(decision.lateralOk)} · ` +
    `${Math.abs(decision.aboveGlidepathM).toFixed(1)} m ${decision.aboveGlidepathM >= 0 ? "above" : "below"} the glidepath ` +
    `${checkMark(decision.verticalOk)}`;
}

/** The evaluation's landing verdict in one line: pass or fail, and each of its three gates — the value, its bounds and
 *  its mark. */
export function landingText(evaluation: TrainingLandingEvaluation): string {
  const ok = (gate: TrainingLandingGate) => checkMark(!evaluation.violations.includes(gate));
  const [low, high] = evaluation.verticalBoundsM;
  const [slow, fast] = evaluation.speedBoundsMps;
  return `evaluation ${evaluation.passed ? "passed" : "failed"} · ` +
    `${Math.abs(evaluation.lateralM).toFixed(1)} m off the centreline (at most ${evaluation.lateralBoundM.toFixed(1)} m) ` +
    `${ok("lateral")} · ${evaluation.verticalM.toFixed(1)} m from LTP + TCH (${low.toFixed(0)} to +${high.toFixed(0)} m) ` +
    `${ok("vertical")} · ${evaluation.speedMps.toFixed(1)} m/s (${slow.toFixed(1)}–${fast.toFixed(1)} m/s) ${ok("speed")}`;
}

/** A flown flight's end as one line: its outcome, the crossing, the DA check and the evaluation's landing verdict. */
export function replayText(replay: TrainingReplay): string {
  const crossing = replay.crossing;
  return [
    TRAINING_OUTCOME_TEXT[replay.outcome],
    crossing === null ? "no threshold crossing" : crossingText(crossing),
    crossing === null ? null : crossing.decision === null ? "no DA check (none was made)" : decisionText(crossing.decision),
    crossing === null || crossing.evaluation === null ? null : landingText(crossing.evaluation),
  ].filter((part) => part !== null).join(" · ");
}

/** A word's probability as the views read it: three decimals, a power of ten under 0.001 (a word the model drew with a
 *  small probability never reads 0). */
export function formatProbability(probability: number): string {
  return probability >= 0.001 ? probability.toFixed(3) : probability.toExponential(1);
}

/** A model's word in one phrase: the probability it was said with. */
export function wordProbabilityText(probability: number): string {
  return `said with probability ${formatProbability(probability)}`;
}

/** A sha as the views show it: its first 12 characters. */
export function shortSha(sha: string): string {
  return sha.slice(0, 12);
}

/** An elapsed time as the times read: milliseconds under a second, then seconds (two decimals under ten, one above) —
 *  the unit chosen after rounding, so 0.9996 s reads "1.00 s", never "1000 ms". */
export function formatElapsed(seconds: number): string {
  const ms = Math.round(seconds * 1000);
  if (ms < 1000) return `${ms} ms`;
  return Math.round(seconds * 100) < 1000 ? `${seconds.toFixed(2)} s` : `${seconds.toFixed(1)} s`;
}

/** How the live segment ended, in words. */
export function segmentEndText(segment: TrainingAutopilotSegment): string {
  const { end } = segment.segment;
  if (end === TRAINING_AUTOPILOT_SEGMENT_END) {
    return `reached the point where the next ${segment.segment.column} instruction is said`;
  }
  const crossing = segment.crossing;
  return `${TRAINING_OUTCOME_TEXT[end]}${crossing === null ? "" : ` — ${crossingText(crossing)}`}`;
}

/** Why a word was not flown, one short phrase for the bar: the backend's own words for a request it refuses; never a path,
 *  an address or an exception, which stay in the tooltip (`autopilotFailureDetail`). */
export function autopilotFailureText(failure: AutopilotFailure): string {
  if (failure.kind === "noAnswer") return "the backend did not answer";
  if (failure.kind === "unreadable") return "the answer cannot be read";
  if (failure.status === 500) {
    return failure.error.startsWith("FileNotFoundError") ? "the data this set was flown with is deleted" : "the backend failed";
  }
  return /\S\/\S+\/\S/.test(failure.error) ? "the backend refused this set" : failure.error;
}

/** The same in full, for the tooltip. */
export function autopilotFailureDetail(failure: AutopilotFailure): string {
  if (failure.kind === "refused") return `the backend refused (${failure.status}): ${failure.error}`;
  if (failure.kind === "unreadable") return failure.problem;
  return `the backend at ${failure.backendUrl} did not answer (is it running? ./start_app.sh): ${failure.error}`;
}

/** How far the live segment is from the stored flight at the same times, as the view says it: the check against the
 *  export, or — an air set flown with the wind off — another flight, its distance only. */
export function autopilotStoredText(segment: TrainingAutopilotSegment): string {
  const { horizontalM, verticalM } = segment.stored;
  return segment.wind.comparedWithExport
    ? `${horizontalM.toFixed(3)} m from the exported flight`
    : `wind off from the instruction on: ${horizontalM.toFixed(0)} m horizontally and ${verticalM.toFixed(0)} m vertically from where ` +
      "the stored flight, which flew on in the wind, was at the same time";
}

/** Where the live segment is against the drawn flown path, in place: "412 m off the stored path". */
export function autopilotPathText({ path }: TrainingAutopilotSegment): string {
  switch (path.kind) {
    case "on": return "on the stored path";
    case "aside": return `${path.metres.toFixed(0)} m off the stored path`;
    case "height": return `${path.metres.toFixed(0)} m off the stored path in height`;
    case "ends": return "ends otherwise than the stored flight";
  }
}

/** The live answer, one short phrase for the bar. */
export function autopilotStatusText(view: Extract<TrainingAutopilotView, { status: "ready" }>): string {
  const { segment } = view;
  const { end } = segment.segment;
  return end === TRAINING_AUTOPILOT_SEGMENT_END ? "flown to the next instruction" : TRAINING_OUTCOME_TAG[end];
}
