/**
 * trainingWindowAutopilot.ts
 * --------------------------
 * THE EXECUTOR, LIVE, on a window of a Training set: the word the user CLICKED in the sentence on screen — one commanded
 * aircraft's, one round's — flown by the backend now (`POST /autopilot/window-segment`,
 * `apps/aeroviz_backend/autopilot_segment/window.py`), from the aircraft's first predicted step — window B's from its moved
 * start — with the round's own words; the other aircraft fly their states of the round and do not react (frontend §5.5);
 * an aircraft whose flight ended at a loss of separation is flown to its loss at the latest. The answer is stage A's
 * segment answer plus the window, the aircraft and the round it flew; it is read by stage A's reader
 * (`trainingAutopilot.ts`) after the checks here.
 *
 * The flight on screen is a DERIVED flight (`trainingWindowFlightView`): its key names its window, aircraft and round, so
 * the pick, the cursor and the live answer belong to them. The request carries the window's place in the set, the
 * aircraft's dataset id and the round.
 */

import {
  parseTrainingAutopilot,
  type TrainingAutopilotRequest,
  type TrainingAutopilotSegment,
  TRAINING_AUTOPILOT_SCHEMA,
} from "./trainingAutopilot";
import { attempt, Reader, type Parsed } from "./trainingReader";
import { trainingWindowOriginOf } from "./trainingWindowSample";
import type { TrainingSelection } from "./trainingSample";

/** MIRROR of `apps/aeroviz_backend/autopilot_segment/window.py` `SCHEMA`: the backend's answer; anything else is refused by
 *  name. A name changes with the payload's shape, on both sides, in one change (v2: the request names the aircraft; v3:
 *  and the stage whose index lists the set; v4: the outcomes `landed` / `landing_failed` and the crossing's `evaluation` (the evaluation's landing verdict, the user 2026-10-12) beside its DA check). */
export const TRAINING_WINDOW_AUTOPILOT_SCHEMA = "aeroviz-autopilot-window-segment-v4";
export const TRAINING_WINDOW_AUTOPILOT_PATH = "/autopilot/window-segment";

/** The body of the request for the flown flight's pick: the set's stage and window, the aircraft and the round, not
 *  the derived flight. */
export function trainingWindowRequestBody(request: TrainingAutopilotRequest, selection: TrainingSelection): Record<string, unknown> {
  const origin = trainingWindowOriginOf(selection.flight);
  if (origin === undefined) throw new Error(`${selection.flight.flightKey} is not a window of a window set`);
  return { stage: origin.sample.stage, airport: request.airport, setId: request.setId, window: origin.window.index, aircraft: origin.aircraft.datasetId,
    round: origin.round, column: request.column, row: request.row, windOn: request.windOn };
}

/** The backend's answer against the request and the window on screen: refused by name unless it is the schema, the
 *  window, the aircraft and the round asked for, then read as stage A's answer. */
export function parseTrainingWindowAutopilot(
  raw: unknown, request: TrainingAutopilotRequest, selection: TrainingSelection,
): Parsed<TrainingAutopilotSegment> {
  const checked = attempt(() => {
    const answer = Reader.of(raw, "autopilot answer");
    answer.oneOf("schema", [TRAINING_WINDOW_AUTOPILOT_SCHEMA]);
    const origin = trainingWindowOriginOf(selection.flight);
    if (origin === undefined) return answer.fail(`${selection.flight.flightKey} is not a window of a window set`);
    if (answer.raw("window") !== origin.window.index) answer.fail(`window is ${JSON.stringify(answer.raw("window"))}, but ${origin.window.index} was asked for`);
    if (answer.raw("round") !== origin.round) answer.fail(`round is ${JSON.stringify(answer.raw("round"))}, but ${JSON.stringify(origin.round)} was asked for`);
    if (answer.string("aircraft") !== origin.aircraft.datasetId) answer.fail(`aircraft is ${answer.raw("aircraft")}, but ${origin.aircraft.datasetId} was asked for`);
    if (answer.string("datasetId") !== origin.aircraft.datasetId) answer.fail(`datasetId is ${answer.raw("datasetId")}, but the aircraft's is ${origin.aircraft.datasetId}`);
    // stage A's reader reads the segment under its own name and the derived flight's key (what the views hold)
    return { ...(raw as Record<string, unknown>), schema: TRAINING_AUTOPILOT_SCHEMA, flightKey: request.flightKey };
  });
  return checked.ok ? parseTrainingAutopilot(checked.value, request, selection) : checked;
}
