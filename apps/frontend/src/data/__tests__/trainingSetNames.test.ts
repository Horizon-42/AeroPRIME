/**
 * What the Learning view calls a set (`data/trainingSetNames.ts`, display audit Q1): read from the set's data, no ID,
 * no path, no date; two sets of a kind with one name told apart by the run they were made from.
 */
import { describe, expect, it } from "vitest";
import { priorRunName, priorSetName, runName, setNames, windowSetName } from "../trainingSetNames";
import { parseTrainingPriorIndex } from "../trainingPriorSample";
import { parseTrainingWindowIndex } from "../trainingWindowSample";
import { callsignOfKey } from "../../utils/flightKey";
import { stageBIndex } from "./stageB";
import { stageDIndex } from "./stageD";

function parsed<T>(result: { ok: true; value: T } | { ok: false; problem: string }): T {
  if (!result.ok) throw new Error(result.problem);
  return result.value;
}

describe("set names", () => {
  it("names a run by its directories without their dates", () => {
    expect(runName("4dTrajectory/outputs/POOLED/post/post_grpo_spread_r24_20261018")).toBe("post_grpo_spread_r24");
    expect(runName("outputs/learning/POOLED/prior/prior_b22_base_sets_20261113/val_free_generation", 2))
      .toBe("prior_b22_base_sets/val_free_generation");
    expect(priorRunName("outputs/learning/POOLED/prior/prior_holdout_b2_20261101/A/s1337")).toBe("prior_holdout_b2/A/s1337");
    expect(priorRunName("4dTrajectory/outputs/POOLED/prior/prior_b21_fold_C_select_20261024/KSTL/free_generation"))
      .toBe("prior_b21_fold_C_select/KSTL/free_generation");
  });

  it("a window set by its rounds, how its windows were chosen and its days", () => {
    const [entry] = parsed(parseTrainingWindowIndex(stageDIndex())).sets;
    expect(windowSetName({ ...entry, model: { ...entry.model, rounds: ["start", 15, 24] } }).name)
      .toBe(`Rounds 15, 24 · drawn windows · ${entry.cohort.split} days`);
    expect(windowSetName({ ...entry, model: { ...entry.model, rounds: ["start"] } }).name).toMatch(/^Start · drawn windows · /);
  });

  it("a window set spoken under other mask groups than its campaign's says which; the same groups say nothing", () => {
    const [entry] = parsed(parseTrainingWindowIndex(stageDIndex())).sets;
    const named = (masks: typeof entry.model.masks) =>
      windowSetName({ ...entry, model: { ...entry.model, rounds: [1], masks } }).name;
    const plain = `Round 1 · drawn windows · ${entry.cohort.split} days`;
    const all = { procedure: "final", general: true, goAround: true, separation: true } as const;
    expect(named({ spoken: all, trained: all })).toBe(plain);
    expect(named(undefined)).toBe(plain);
    expect(named({ spoken: { ...all, procedure: "full" }, trained: all })).toBe(`${plain} · full-procedure masks`);
    expect(named({ spoken: { ...all, separation: false }, trained: all }))
      .toBe(`${plain} · final-approach masks · no separation masks`);
  });

  it("a set of the mask contracts names the contract it spoke under when it is not its campaign's", () => {
    const [entry] = parsed(parseTrainingWindowIndex(stageDIndex())).sets;
    expect(entry.model.masks).toEqual({ spoken: entry.model.procedureMasks, trained: entry.model.procedureMasks });
    const plain = `Round 1 · drawn windows · ${entry.cohort.split} days`;
    const named = (spoken: string) =>
      windowSetName({ ...entry, model: { ...entry.model, rounds: [1], masks: { spoken, trained: "approach-v7" } } }).name;
    expect(named("approach-v7")).toBe(plain);
    expect(named("approach-v6")).toBe(`${plain} · approach-v6 masks`);
  });

  it("reads the mask groups a set before the contracts was spoken under, and the campaign's beside them", () => {
    const index = stageDIndex() as { sets: Array<{ model: Record<string, unknown> }> };
    const model = index.sets[0].model;
    delete (model.settings as Record<string, unknown>).mask_contract;
    const record = { procedure: "full", general: true, go_around: false, separation: true };
    model.masks = record;
    (model.settings as Record<string, unknown>).masks = { ...record, procedure: "final" };
    expect(parsed(parseTrainingWindowIndex(index)).sets[0].model.masks).toEqual({
      spoken: { procedure: "full", general: true, goAround: false, separation: true },
      trained: { procedure: "final", general: true, goAround: false, separation: true } });
    model.masks = { ...record, procedure: "every-leg" };
    expect(parseTrainingWindowIndex(index).ok ? parsed(parseTrainingWindowIndex(index)).sets.length : 0).toBe(0);
  });

  it("a set shows the name its exporter gave it; a set written before names is named from its data", () => {
    const raw = stageBIndex();
    const sets = parsed(parseTrainingPriorIndex(raw)).sets;
    expect(sets[0].name).toBe("Fixture set");
    expect(setNames(sets, priorSetName).get(sets[0].id)).toBe("Fixture set");
    delete (raw.sets[0] as { name?: string }).name;
    const before = parsed(parseTrainingPriorIndex(raw)).sets;
    expect(before[0].name).toBeUndefined();
    expect(setNames(before, priorSetName).get(before[0].id)).toBe(priorSetName(before[0]).name);
    (raw.sets[0] as { name?: string }).name = "";
    const refused = parsed(parseTrainingPriorIndex(raw));                              // an empty name is refused
    expect(refused.sets.map((set) => set.id)).not.toContain(sets[0].id);
    expect(refused.rejected.find((item) => item.id === sets[0].id)?.problem).toMatch(/name/);
  });

  it("two sets with one name are told apart by the run they were made from; a unique name stays as it is", () => {
    const raw = stageBIndex();
    for (const entry of raw.sets) delete (entry as { name?: string }).name;          // sets written before names
    const twin = { ...structuredClone(raw.sets[0]), id: "twin" };
    twin.source.readout = "x/prior/other_readout_20261024";
    raw.sets.push(twin);
    const sets = parsed(parseTrainingPriorIndex(raw)).sets;
    const names = setNames(sets, priorSetName);
    const own = priorSetName(sets[0]).name;
    expect(names.get(sets[0].id)).toBe(`${own} · readout ${priorRunName(sets[0].source.readout)}`);
    expect(names.get("twin")).toBe(`${own} · readout other_readout`);
    expect(setNames(sets.slice(0, 1), priorSetName).get(sets[0].id)).toBe(own);
  });
});

describe("a flight's callsign from its key", () => {
  it("reads the callsign of a harvest key, with or without the airport", () => {
    expect(callsignOfKey("KSTL:N1878C_30R_a15e20_20260706T234603Z")).toBe("N1878C");
    expect(callsignOfKey("UAL2000_30R_a1239d_20260901T200723Z")).toBe("UAL2000");
  });
});
