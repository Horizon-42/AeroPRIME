import { afterEach, describe, expect, it } from "vitest";
import { act, renderHook } from "@testing-library/react";
import { setTrainingCompare } from "../trainingCompare";
import { flownOutputs, flownSentenceColour, sentenceColours } from "../trainingSentenceKind";
import { setTrainingPriorLayer, useTrainingPriorLayers } from "../trainingPriorLayers";
import { setTrainingWindowLayer, useTrainingWindowLayers } from "../trainingWindowLayers";
import { TRAINING_SENTENCE_COLOR, TRAINING_SENTENCE_FAMILY } from "../../utils/trainingWordColors";
import { stageASelection } from "./stageA";
import { stageBSample, stageBSelection } from "./stageB";
import { stageCSample, stageCSelection } from "./stageC";

describe("each flown sentence's colour, and the trajectory comparison", () => {
  afterEach(() => setTrainingCompare(false));

  it("colours a kind's n-th sentence with its family's n-th colour, the first the kind's own; the labelled none", () => {
    expect(sentenceColours([null, "closedLoop", "base", "base", "closedLoop", "base"])).toEqual([
      null, TRAINING_SENTENCE_COLOR.closedLoop, TRAINING_SENTENCE_COLOR.base, TRAINING_SENTENCE_FAMILY.base[1],
      TRAINING_SENTENCE_FAMILY.closedLoop[1], TRAINING_SENTENCE_FAMILY.base[2]]);
    for (const family of Object.values(TRAINING_SENTENCE_FAMILY)) expect(new Set(family).size).toBe(family.length);
  });

  it("lists a Labelled flight's closed loop at each Δ in the tabs' colours, the reading on screen selected", () => {
    const selection = stageASelection();
    const outputs = flownOutputs(selection, 4);
    expect(outputs.map((item) => item.label)).toEqual(selection.vocabulary.rowIntervalsS.map((interval) => `Δ ${interval} s`));
    expect(outputs.map((item) => item.colour)).toEqual(TRAINING_SENTENCE_FAMILY.closedLoop.slice(0, outputs.length));
    expect(outputs.filter((item) => item.selected).map((item) => item.key)).toEqual(["interval-4"]);
    expect(flownSentenceColour(selection, 4)).toBe(TRAINING_SENTENCE_FAMILY.closedLoop[1]);
    expect(flownOutputs(selection, null).some((item) => item.selected)).toBe(false);
  });

  it("lists a Base Model flight's closed loop and samples, and a commanded aircraft's rounds, keyed as the bar's tabs", () => {
    const sample = stageBSample();
    const prior = flownOutputs(stageBSelection(sample, 0), sample.model.rowIntervalS);
    expect(prior.map((item) => item.key)).toEqual(["closed-loop", ...sample.flights[0].sentences.map((s) => `sample-${s.sample}`)]);
    expect(prior.map((item) => item.label)).toEqual(["Closed loop", ...sample.flights[0].sentences.map((s) => `${s.sample}`)]);
    expect(prior[1].colour).toBe(TRAINING_SENTENCE_COLOR.base);                     // sample 0: the base family's first
    expect(prior.filter((item) => item.selected).map((item) => item.key)).toEqual(["sample-0"]);
    const windows = stageCSample();
    const rounds = flownOutputs(stageCSelection(windows, 0), windows.model.rowIntervalS);
    expect(rounds.map((item) => item.key)).toEqual(windows.windows[0].commanded[0].rounds.map((s) => (s.round === "start" ? "start" : `round-${s.round}`)));
    expect(rounds.find((item) => item.selected)?.label).toBe("Start");
  });

  it("hides the procedure and the loss while on; the user's switches come back after", () => {
    const prior = renderHook(() => useTrainingPriorLayers());
    const win = renderHook(() => useTrainingWindowLayers());
    expect(prior.result.current).toEqual({ procedure: true });
    act(() => setTrainingCompare(true));
    expect(prior.result.current).toEqual({ procedure: false });
    expect(win.result.current).toMatchObject({ procedure: false, loss: false, traffic: true });
    act(() => setTrainingWindowLayer("loss", true));                                // the mode's choice
    expect(win.result.current.loss).toBe(true);
    act(() => setTrainingPriorLayer("procedure", true));
    expect(prior.result.current.procedure).toBe(true);
    act(() => setTrainingCompare(false));
    expect(prior.result.current).toEqual({ procedure: true });
    expect(win.result.current).toMatchObject({ procedure: true, loss: true });
  });
});
