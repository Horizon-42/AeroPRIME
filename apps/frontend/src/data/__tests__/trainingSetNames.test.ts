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

  it("a window set spoken under other procedure rules than its campaign's says which; the same rules say nothing", () => {
    const [entry] = parsed(parseTrainingWindowIndex(stageDIndex())).sets;
    const named = (procedureRules: typeof entry.model.procedureRules) =>
      windowSetName({ ...entry, model: { ...entry.model, rounds: [1], procedureRules } }).name;
    const plain = `Round 1 · drawn windows · ${entry.cohort.split} days`;
    expect(named({ spoken: "final", trained: "final" })).toBe(plain);
    expect(named(undefined)).toBe(plain);
    expect(named({ spoken: "full", trained: "final" })).toBe(`${plain} · full-procedure masks`);
  });

  it("reads the rules a set was spoken under only by name, and the campaign's beside them", () => {
    const index = stageDIndex() as { sets: Array<{ model: Record<string, unknown> }> };
    const model = index.sets[0].model;
    expect(parsed(parseTrainingWindowIndex(index)).sets[0].model.procedureRules)
      .toEqual(model.procedureRules === undefined ? undefined
        : { spoken: model.procedureRules, trained: (model.settings as Record<string, unknown>).procedure_rules });
    model.procedureRules = "every-leg";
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
