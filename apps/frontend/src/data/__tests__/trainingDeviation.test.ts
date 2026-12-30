/**
 * The flown path's distance from the observed track in three display steps (`data/trainingDeviation.ts`): each point takes
 * the lateral distance of the Δ row it is in; past the observed path's end it has none.
 */
import { describe, expect, it } from "vitest";
import { flownDeviationSteps } from "../trainingDeviation";
import { TRAINING_DEVIATION_EDGES_M } from "../../utils/trainingWordColors";
import type { TrainingClosedLoop, TrainingFlight } from "../trainingSample";
import { trainingWindowFlightView } from "../trainingWindowSample";
import { stageCSample } from "./stageC";

/** A flight with no prior or window origin: its flown path is the closed-loop reading's. */
const closedLoopFlight = {} as TrainingFlight;

const closed = (lateralM: Array<number | null>, tS: number[]) =>
  ({ startS: 10, rowIntervalS: 4, lateralM, flown: { tS } }) as unknown as TrainingClosedLoop;

describe("the flown path's distance steps", () => {
  it("takes each point's Δ row, its side not its sign, the edges inclusive, null past the observed path", () => {
    const [near, far] = TRAINING_DEVIATION_EDGES_M;
    // Δ rows from 10 s every 4 s: 10–14 s row 0, 14–18 s row 1, 18–22 s row 2, 22 s on row 3
    const steps = flownDeviationSteps(closedLoopFlight, closed([near, -(near + 1), far + 0.5, null], [10, 12, 14, 16, 18, 20, 22, 30]));
    expect(steps).toEqual([0, 0, 1, 1, 2, 2, null, null]);
    expect(flownDeviationSteps(closedLoopFlight, closed([far, -far], [10, 14]))).toEqual([1, 1]);
  });

  it("colours only the closed-loop reading's path: a model's sentence has no steps (its kind's colour, as its aircraft)", () => {
    const c = stageCSample();
    const round = trainingWindowFlightView(c, c.windows[0], c.windows[0].commanded[0], "start");
    expect(flownDeviationSteps(round, closed([0, 100], [10, 14]))).toBeNull();
  });
});
