/**
 * An air-referenced set (`vocabulary.wordsFrame` "air", the user 2026-11-21) and the page's wind switch. The air set is
 * the stage-A fixture as an air set's export writes it — its words say a heading and an indicated airspeed, every track
 * carries its rows in the air — and its live answer the fixture's with the wind block and its rows in the air.
 */
import { describe, expect, it } from "vitest";
import {
  parseTrainingSample, saidSpeedMps, trainingBandLabel, trainingSelectionOf, trainingWordLabel, TRAINING_SPLITS,
  type TrainingSample,
} from "../trainingSample";
import { parseTrainingAutopilot } from "../trainingAutopilot";
import { autopilotStoredText } from "../trainingText";
import { windText } from "../../components/training/readbackModel";
import { requestOf, stageAAnswers, stageASampleFile } from "./stageA";

/** A track's rows in the air: the heading 5° right of the track, the airspeed 10 m/s above the ground speed, a wind of
 *  3 m/s east and 4 m/s north. */
function air(track: Record<string, any>) {
  return {
    headingDeg: track.trackDeg.map((value: number) => (value + 5) % 360),
    iasMps: track.groundSpeedMps.map((value: number) => value + 10),
    windEastMps: track.trackDeg.map(() => 3), windNorthMps: track.trackDeg.map(() => 4),
  };
}

function saysInTheAir(events: Array<Record<string, any>>) {
  for (const event of events) {
    const { says } = event;
    if ("trackDeg" in says) {
      says.headingDeg = says.trackDeg;
      delete says.trackDeg;
    }
    if ("speedMps" in says) {
      says.iasMps = says.speedMps;
      delete says.speedMps;
    }
  }
}

function airSampleFile(): Record<string, any> {
  const file = stageASampleFile();
  file.vocabulary.wordsFrame = "air";
  for (const flight of file.flights) {
    flight.observed.air = air(flight.observed);
    saysInTheAir(flight.openLoop.events);
    for (const closed of Object.values(flight.closedLoop) as Array<Record<string, any>>) {
      saysInTheAir(closed.events);
      closed.replay.track.air = air(closed.replay.track);
    }
  }
  return file;
}

function parsed(file: Record<string, any>): TrainingSample {
  const result = parseTrainingSample(file, TRAINING_SPLITS);
  if (!result.ok) throw new Error(result.problem);
  return result.value;
}

describe("an air-referenced set", () => {
  it("reads its words and its charts in the air, and a ground set as before", () => {
    const sample = parsed(airSampleFile());
    expect(sample.vocabulary.wordsFrame).toBe("air");
    const { observed, openLoop } = sample.flights[0];
    expect(observed.wordHeadingPlotDeg[0] - observed.trackPlotDeg[0]).toBeCloseTo(5, 6);
    expect(observed.wordSpeedMps[0]).toBeCloseTo(observed.groundSpeedMps[0] + 10, 6);
    expect(observed.wind).toEqual({ eastMps: expect.any(Array), northMps: expect.any(Array) });
    const heading = openLoop.events.find((event) => event.says.column === "heading")!.says;
    expect(trainingWordLabel(heading)).toMatch(/\(heading \d{3}°\)$/);
    const speed = openLoop.events.find((event) => event.says.column === "speed")!.says;
    if (speed.column !== "speed" || saidSpeedMps(speed) === null) throw new Error("the fixture's first speed word says a speed");
    expect(trainingWordLabel(speed)).toMatch(/m\/s indicated airspeed$/);
    expect(trainingBandLabel(speed)).toMatch(/^\d+ m\/s$/);

    const ground = parsed(stageASampleFile());
    expect(ground.vocabulary.wordsFrame).toBe("ground");
    expect(ground.flights[0].observed.wordHeadingPlotDeg).toBe(ground.flights[0].observed.trackPlotDeg);
    expect(ground.flights[0].observed.wind).toBeNull();
  });

  it("refuses an air set whose track has no rows in the air, by name", () => {
    const file = airSampleFile();
    delete file.flights[0].observed.air;
    const result = parseTrainingSample(file, TRAINING_SPLITS);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.problem).toContain("air");
  });

  it("says the wind where it blows from", () => {
    expect(windText(0, -12)).toBe("wind from 000° at 12 m/s");
    expect(windText(-10, 0)).toBe("wind from 090° at 10 m/s");
  });
});

describe("the wind switch on a live answer", () => {
  const sample = parsed(airSampleFile());
  const selection = trainingSelectionOf(sample, sample.flights[0]);
  const answerOf = (on: boolean, compared: boolean) => {
    const raw = stageAAnswers()[0];
    raw.wind = { on, comparedWithExport: compared };
    raw.track.air = air(raw.track);
    return raw;
  };

  it("reads an air answer's rows in the air and says how far it is from the export", () => {
    const raw = answerOf(true, true);
    const result = parseTrainingAutopilot(raw, { ...requestOf(raw), windOn: true }, selection);
    if (!result.ok) throw new Error(result.problem);
    expect(result.value.track.wordSpeedMps[0]).toBeCloseTo(raw.track.groundSpeedMps[0] + 10, 6);
    expect(autopilotStoredText(result.value)).toMatch(/m from the exported flight$/);
  });

  it("with the wind off says the flight may differ from the stored one, instead of refusing", () => {
    const raw = answerOf(false, false);
    raw.stored = { ...raw.stored, horizontalM: 412.4, verticalM: 30.2 };
    const result = parseTrainingAutopilot(raw, { ...requestOf(raw), windOn: false }, selection);
    if (!result.ok) throw new Error(result.problem);
    expect(autopilotStoredText(result.value)).toBe(
      "wind off from the instruction on: 412 m horizontally and 30 m vertically from where the stored flight, " +
      "which flew on in the wind, was at the same time");
  });

  it("refuses an answer flown under the other switch, or not compared with the export when it should be", () => {
    const raw = answerOf(true, true);
    const other = parseTrainingAutopilot(raw, { ...requestOf(raw), windOn: false }, selection);
    expect(other.ok).toBe(false);
    if (!other.ok) expect(other.problem).toContain("wind switch was off");
    const uncompared = answerOf(true, false);
    const refused = parseTrainingAutopilot(uncompared, { ...requestOf(uncompared), windOn: true }, selection);
    expect(refused.ok).toBe(false);
  });
});
