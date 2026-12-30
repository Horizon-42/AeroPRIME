/** A pick is flown on the endpoint of its flight's set, under the page's client id there (`trainingAutopilotRoutes.ts`). */
import { describe, expect, it } from "vitest";
import { autopilotRouteOf } from "../trainingAutopilotRoutes";
import { TRAINING_AUTOPILOT_PATH } from "../trainingAutopilot";
import { TRAINING_PRIOR_AUTOPILOT_PATH } from "../trainingPriorAutopilot";
import { TRAINING_WINDOW_AUTOPILOT_PATH } from "../trainingWindowAutopilot";
import { stageASelection } from "./stageA";
import { stageBSample, stageBSelection } from "./stageB";
import { stageCSample, stageCSelection } from "./stageC";

describe("autopilotRouteOf", () => {
  it("is the labelled set's, the prior set's or the window set's", () => {
    const route = (selection: Parameters<typeof autopilotRouteOf>[0]) => {
      const { path, client } = autopilotRouteOf(selection);
      return [path, client];
    };
    expect(route(stageASelection())).toEqual([TRAINING_AUTOPILOT_PATH, ""]);
    expect(route(stageBSelection(stageBSample()))).toEqual([TRAINING_PRIOR_AUTOPILOT_PATH, "-prior"]);
    expect(route(stageCSelection(stageCSample(), 0))).toEqual([TRAINING_WINDOW_AUTOPILOT_PATH, "-window"]);
  });
});
