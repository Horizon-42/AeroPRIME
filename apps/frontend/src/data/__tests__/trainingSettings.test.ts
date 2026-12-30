/**
 * The models side by side (`data/trainingSettings.ts`), on the export's fixtures: each model's values read from its
 * block, a column per base model (by checkpoint), per campaign (by directory) and per unpublished start campaign, a
 * row per value some column holds, the rows whose models differ marked, a set written before the blocks not recorded.
 */
import { describe, expect, it } from "vitest";
import { Reader } from "../trainingReader";
import { parseTrainingPriorIndex, type TrainingPriorIndex } from "../trainingPriorSample";
import { parseModelValues, settingText, trainingModelColumns, trainingSettingRows } from "../trainingSettings";
import { parseTrainingWindowIndex, type TrainingWindowIndex } from "../trainingWindowSample";
import { stageBIndex } from "./stageB";
import { stageCIndex } from "./stageC";
import { stageDIndex } from "./stageD";

const KIND = { B: "Base Model", C: "Single Command", D: "All Commanded" };
const startText = () => "the base model";

function parsed<T>(result: { ok: true; value: T } | { ok: false; problem: string }): T {
  if (!result.ok) throw new Error(result.problem);
  return result.value;
}
const prior = (raw = stageBIndex()): TrainingPriorIndex => parsed(parseTrainingPriorIndex(raw));
const windows = (raw: Record<string, any>): TrainingWindowIndex => parsed(parseTrainingWindowIndex(raw));

describe("the models' values", () => {
  it("reads a base model's size and training, a campaign's settings and loss, as the export writes them", () => {
    expect(prior().sets[0].model.values).toEqual({ parameters: 100, layers: 1, d_model: 8, learning_rate: 0.001, seed: 1 });
    const c = windows(stageCIndex()).sets[0].model;
    expect(c.values).toMatchObject({ clip: 0.2, kl_weight: 0.04, method: expect.any(String) });
    expect(c.base).toMatchObject({ checkpointSha256: "0".repeat(64), values: { parameters: 100 } });
    expect(c.startCampaign).toBeNull();
    expect(windows(stageDIndex()).sets[0].model.values).toMatchObject({ kl_weight: 0.001 });
  });

  it("a set written before the blocks has none: its models are not recorded", () => {
    const raw = stageCIndex();
    for (const key of ["loss", "base", "startCampaign"]) delete raw.sets[0].model[key];
    const old = windows(raw).sets[0].model;
    expect([old.base, old.startCampaign, old.values.kl_weight]).toEqual([undefined, undefined, undefined]);
    const [column] = trainingModelColumns({ B: null, C: windows(raw), D: null }, KIND, startText);
    expect(column.recorded).toBe(false);
  });

  it("refuses a compared value that is not a number, a name, a switch or null", () => {
    expect(() => parseModelValues(Reader.of({ settings: { seed: [1] } }, "model"), "campaign")).toThrow(/seed/);
  });
});

describe("the models as columns", () => {
  it("base models by checkpoint, then stage C's and stage D's campaigns by directory, each named and detailed", () => {
    const columns = trainingModelColumns({ B: prior(), C: windows(stageCIndex()), D: windows(stageDIndex()) }, KIND, startText);
    expect(columns.map((column) => [column.kind, column.name])).toEqual([
      ["B", "fixture/prior"], ["B", "fixture/p"], ["C", "campaign"], ["D", "multi_campaign"]]);
    expect(columns.every((column) => column.recorded)).toBe(true);
    expect(columns[2].detail).toMatch(/^campaign \(Single Command\): starts from the base model; published rounds/);
  });

  it("a campaign a published one starts from, not published itself, is a column of its stage", () => {
    const raw = stageDIndex();
    raw.sets[0].model.settings.start = { campaign: "x/multi_start", round: 9, checkpoint_sha256: "1".repeat(64) };
    raw.sets[0].model.startCampaign = { campaign: "x/multi_start", stage: "D", settings: { seed: 5 }, loss: { clip: 0.2, kl_weight: 0.01 } };
    const columns = trainingModelColumns({ B: null, C: null, D: windows(raw) }, KIND, startText);
    expect(columns.map((column) => [column.name, column.rounds])).toEqual([
      ["fixture/p", "fixture/p"], ["multi_campaign", "start only"], ["multi_start", "r9 as a start"]]);
    expect(columns[2].values).toEqual({ seed: 5, clip: 0.2, kl_weight: 0.01 });
  });

  it("a row per value some column holds; a model without it is null; the rows whose shown values differ are marked", () => {
    const columns = trainingModelColumns({ B: prior(), C: windows(stageCIndex()), D: windows(stageDIndex()) }, KIND, startText);
    const { groups, unrecorded } = trainingSettingRows(columns);
    const rows = new Map(groups.flatMap((group) => group.rows).map((row) => [row.key, row]));
    expect(rows.get("learning_rate")!.cells).toEqual(["1e−3", "1e−3", "1e−4", null]);   // the stage D fixture has no prior_lr
    expect(rows.get("kl_weight")).toMatchObject({ cells: [null, null, "0.04", "0.001"], differs: true });
    expect(rows.get("layers")).toMatchObject({ cells: ["1", "1", null, null], differs: false });
    expect(rows.has("feedforward")).toBe(false);
    expect(unrecorded).toContain("Feed-forward");
  });

  it("writes values plainly; a row with a value below 10⁻³ writes all its fractions in powers of ten", () => {
    expect([settingText(0.019), settingText(0.0038781), settingText(36), settingText("grpo"), settingText(true),
      settingText(null)]).toEqual(["0.019", "0.003878", "36", "grpo", "yes", "none"]);
    expect([settingText(0.0038781, true), settingText(3e-5, true), settingText(2, true)]).toEqual(["3.878e−3", "3e−5", "2"]);
    const column = (id: string, learning_rate: number) => ({ id, kind: "B" as const, name: id, rounds: "", detail: "",
      values: { learning_rate }, recorded: true });
    const rows = trainingSettingRows([column("a", 0.0038781), column("b", 3e-5)]).groups.flatMap((group) => group.rows);
    expect(rows.find((row) => row.key === "learning_rate")!.cells).toEqual(["3.878e−3", "3e−5"]);
    expect(trainingSettingRows([column("a", 0.0038781)]).groups.flatMap((group) => group.rows)[0].cells).toEqual(["0.003878"]);
  });
});
