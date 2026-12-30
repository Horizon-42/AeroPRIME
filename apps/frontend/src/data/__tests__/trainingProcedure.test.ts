/**
 * The airport's procedure file (`campaign.training_procedure` writes it beside the sets; the user, 2026-11-14): read for
 * the sets of every stage, refused unless it is the set's airport's and candidates'; a set written before it (prior
 * sample v6, window sample v8: a procedure block of its own, the glidepath lower edge) still opens, its block unread.
 */
import { describe, expect, it } from "vitest";
import {
  parseTrainingProcedure,
  trainingProcedurePath,
  TRAINING_PROCEDURE_SCHEMA,
} from "../trainingProcedure";
import { parseTrainingPriorSample, TRAINING_PRIOR_EARLIER_SAMPLE_SCHEMAS } from "../trainingPriorSample";
import { parseTrainingWindowSample, TRAINING_WINDOW_EARLIER_SAMPLE_SCHEMAS } from "../trainingWindowSample";
import { stageBProcedureFile, stageBSample, stageBSampleFile } from "./stageB";
import { stageCProcedureFile, stageCSample, stageCSampleFile } from "./stageC";
import { stageCListedProcedureFile } from "./stageCListed";
import { stageDProcedureFile, stageDSample } from "./stageD";

/** The block a set of the earlier format held (the glidepath lower edge), as an exporter of then wrote it. */
function earlierBlock(file: Record<string, any>): Array<Record<string, any>> {
  return file.procedure.map((item: Record<string, any>) => {
    const { ocsFloor, ...rest } = item;
    return { ...rest, glidepathBelowM: 60.0, glidepathLowerEdge: { ...ocsFloor, heightMslM: ocsFloor.heightMslM.map((h: number) => h + 999) } };
  });
}

describe("the airport's procedure file", () => {
  it("is the one file the exports of stages B, C and D write for the airport", () => {
    expect(trainingProcedurePath("KXXX").endsWith("/KXXX/training/procedure_v1.json")).toBe(true);
    expect(stageCProcedureFile()).toEqual(stageBProcedureFile());
    expect(stageCListedProcedureFile()).toEqual(stageBProcedureFile());
    expect(stageDProcedureFile()).toEqual(stageBProcedureFile());
  });

  it("gives every candidate's W OCS floor, its origin and angle, in HAE with the runway's offset", () => {
    const file = stageBProcedureFile();
    const sample = stageBSample();
    const procedure = parseTrainingProcedure(file, sample.airport, sample.candidates);
    expect(procedure.map((limit) => limit.ident)).toEqual(file.candidates);
    procedure.forEach((limit, index) => {
      const raw = file.procedure[index].ocsFloor;
      const hae = sample.candidates[index].haeMinusMslM;
      expect(limit.ocsFloor.originBeforeThresholdM).toBe(raw.originBeforeThresholdM);
      expect(limit.ocsFloor.angleDeg).toBe(raw.angleDeg);
      expect(limit.ocsFloor.beforeThresholdM).toEqual(raw.beforeThresholdM);
      expect(limit.ocsFloor.heightMslM).toEqual(raw.heightMslM);
      limit.ocsFloor.heightHaeM.forEach((height, k) => expect(height).toBeCloseTo(raw.heightMslM[k] + hae, 9));
      // flat at the threshold up to the origin, rising after it
      const flat = raw.beforeThresholdM.map((d: number, k: number) => [d, raw.heightMslM[k]]).filter(([d]: number[]) => d <= raw.originBeforeThresholdM);
      expect(new Set(flat.map(([, h]: number[]) => h)).size).toBe(1);
    });
    expect(stageCSample().procedure).toEqual(procedure);
    expect(stageDSample().procedure).toEqual(procedure);
  });

  it("is refused by name unless it is this schema's, the set's airport's and the set's candidates in order", () => {
    const sample = stageBSample();
    const refused = (change: (file: Record<string, any>) => void, says: string) => {
      const file = stageBProcedureFile();
      change(file);
      expect(() => parseTrainingProcedure(file, sample.airport, sample.candidates)).toThrow(says);
      const parsed = parseTrainingPriorSample(stageBSampleFile(), file);                  // the set with it: refused whole
      expect(!parsed.ok && parsed.problem).toContain(says);
    };
    refused((file) => { file.schema = "aeroviz-training-procedure-v0"; }, `not one of ${TRAINING_PROCEDURE_SCHEMA}`);
    refused((file) => { file.airport = "KYYY"; }, "it is KYYY's, not KXXX's");
    expect(stageBProcedureFile().candidates).toEqual(["09"]);                 // the fixture airport: one candidate
    refused((file) => { file.candidates = ["27"]; }, "its candidates are 27, the set's 09");
    refused((file) => { file.candidates = ["09", "27"]; }, "its candidates are 09, 27, the set's 09");
    refused((file) => { file.procedure[0].ident = "27"; }, "ident 27 is not candidate 0's (09)");
    refused((file) => { file.procedure = []; }, "procedure lists 0 runways, the set has 1 candidates");
    refused((file) => { delete file.procedure[0].ocsFloor; }, "ocsFloor");
    refused((file) => { file.procedure[0].region.eM[0] += 1; }, "the outline is not closed");
    refused((file) => { file.procedure[0].region.eM.pop(); }, "region.nM has");
    refused((file) => { file.procedure[0].ocsFloor.heightMslM.pop(); }, "ocsFloor.heightMslM has");
    refused((file) => {                                                       // floor points short of the outline's
      const floor = file.procedure[0].ocsFloor;
      Object.values(floor).filter(Array.isArray).forEach((list) => list.splice(-2));
    }, "do not pair with an outline");
  });

  it("is what a set written before it is drawn with; its own block is not read (the user, 2026-11-14)", () => {
    const procedure = stageBSample().procedure;
    const prior: Record<string, any> = { ...stageBSampleFile(), schema: TRAINING_PRIOR_EARLIER_SAMPLE_SCHEMAS[0] };
    for (const sentence of prior.flights[0].prior) delete sentence.blocked.heading;   // v6: two blocked columns
    prior.procedure = earlierBlock(stageBProcedureFile());
    const read = parseTrainingPriorSample(prior, stageBProcedureFile());
    expect(read.ok && read.value.procedure).toEqual(procedure);
    const window: Record<string, any> = { ...stageCSampleFile(), schema: TRAINING_WINDOW_EARLIER_SAMPLE_SCHEMAS[0] };
    window.procedure = earlierBlock(stageCProcedureFile());
    const windowRead = parseTrainingWindowSample(window, stageCProcedureFile(), "C");
    expect(windowRead.ok && windowRead.value.procedure).toEqual(procedure);
  });
});
