/**
 * trainingAutopilotRoutes.ts
 * --------------------------
 * Where a pick of the flight on screen is flown: a derived flight of a prior set (stage B) and of a window set (stages C
 * and D) each have their own endpoint, request body and answer check; every other flight is a labelled set's (stage A).
 */

import {
  parseTrainingAutopilot,
  TRAINING_AUTOPILOT_PATH,
  type TrainingAutopilotRequest,
  type TrainingAutopilotSegment,
} from "./trainingAutopilot";
import { parseTrainingPriorAutopilot, trainingPriorRequestBody, TRAINING_PRIOR_AUTOPILOT_PATH } from "./trainingPriorAutopilot";
import { parseTrainingWindowAutopilot, trainingWindowRequestBody, TRAINING_WINDOW_AUTOPILOT_PATH } from "./trainingWindowAutopilot";
import { trainingPriorOriginOf } from "./trainingPriorSample";
import { trainingWindowOriginOf } from "./trainingWindowSample";
import type { Parsed } from "./trainingReader";
import type { TrainingSelection } from "./trainingSample";

export interface TrainingAutopilotRoute {
  path: string;
  /** The page's client id there (`postAutopilot`): a request supersedes the page's older one on the same route only. */
  client: string;
  body: (request: TrainingAutopilotRequest, selection: TrainingSelection) => object;
  parse: (raw: unknown, request: TrainingAutopilotRequest, selection: TrainingSelection) => Parsed<TrainingAutopilotSegment>;
}

const LABELLED: TrainingAutopilotRoute = {
  path: TRAINING_AUTOPILOT_PATH, client: "", body: (request) => request, parse: parseTrainingAutopilot,
};
const PRIOR: TrainingAutopilotRoute = {
  path: TRAINING_PRIOR_AUTOPILOT_PATH, client: "-prior", body: trainingPriorRequestBody, parse: parseTrainingPriorAutopilot,
};
const WINDOW: TrainingAutopilotRoute = {
  path: TRAINING_WINDOW_AUTOPILOT_PATH, client: "-window", body: trainingWindowRequestBody, parse: parseTrainingWindowAutopilot,
};

export function autopilotRouteOf({ flight }: TrainingSelection): TrainingAutopilotRoute {
  if (trainingWindowOriginOf(flight) !== undefined) return WINDOW;
  return trainingPriorOriginOf(flight) !== undefined ? PRIOR : LABELLED;
}
