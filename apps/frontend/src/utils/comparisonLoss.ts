/**
 * comparisonLoss.ts
 * -----------------
 * The Evaluate view's colours of a loss of separation (the user, 2026-11-15). A category of a Learning set's flights
 * carries on every group the first loss of separation its aircraft answered for (`ComparisonGroup.lostSeparationS`, s on
 * the group's clock, or null), and a qualitative case set's also the first loss on its observed flight
 * (`referenceLostSeparationS`, the user 2026-11-16); one group with a number in either makes the category a LOSS SCENE,
 * drawn so:
 *
 *   • the observed tracks (the references) grey, not white — red from the loss on their record;
 *   • a commanded aircraft that answered for a loss: its verdict colour up to the loss, red from it (verdict first: a
 *     failed one is red throughout);
 *   • every other commanded aircraft: a pass light green, a fail red (another runway's pass keeps its sky blue).
 *
 * Any other category is drawn as before. An index written before a field has none: no loss (the user, 2026-11-15 and
 * 2026-11-16, each for its field alone).
 */

import type { ComparisonGroup } from "../data/airportData";
import { OBSERVED_VERDICT_COLORS } from "./observedVerdictColors";

/** The observed tracks of a loss scene. */
export const LOSS_SCENE_REFERENCE_COLOR = "rgb(125, 125, 125)";
/** A commanded aircraft's track from its loss of separation on. */
export const LOSS_AFTER_COLOR = OBSERVED_VERDICT_COLORS.fail;
/** A commanded aircraft of a loss scene that answered for no loss and passed. */
export const LOSS_SCENE_OTHER_PASS_COLOR = "rgb(165, 230, 165)";

/** Each group's loss of separation (s on its clock), of the groups that answered for one. */
export function lossTimesByGroup(groups: readonly ComparisonGroup[]): Map<string, number> {
  const times = new Map<string, number>();
  for (const group of groups) {
    if (typeof group.lostSeparationS === "number") times.set(group.group, group.lostSeparationS);
  }
  return times;
}

/** Each group's loss of separation on its observed flight (s on its clock), of the groups whose record lost one. */
export function referenceLossTimesByGroup(groups: readonly ComparisonGroup[]): Map<string, number> {
  const times = new Map<string, number>();
  for (const group of groups) {
    if (typeof group.referenceLostSeparationS === "number") times.set(group.group, group.referenceLostSeparationS);
  }
  return times;
}

/** Whether ``groups`` (a whole index's) are a loss scene: one answered for a loss, or one's record lost one. */
export function isLossScene(groups: readonly ComparisonGroup[]): boolean {
  return lossTimesByGroup(groups).size > 0 || referenceLossTimesByGroup(groups).size > 0;
}
