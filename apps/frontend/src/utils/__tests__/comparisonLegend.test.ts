import { describe, expect, it } from "vitest";
import { COMPARISON_INDEX_SCHEMA_VERSION, type ComparisonGroup, type ComparisonIndex } from "../../data/airportData";
import {
  buildComparisonLegend,
  comparisonKindLabel,
} from "../comparisonLegend";

function group(
  groupId: string,
  runway: string,
  status: ComparisonGroup["status"],
  entities: string[],
): ComparisonGroup {
  return {
    group: groupId,
    flightId: groupId,
    runway,
    airport: "KRDU",
    status,
    finalTimeS: status === "failed" ? null : 120,
    initialState: null,
    entities,
    czml: `${runway}.czml`,
  };
}

function index(groups: ComparisonGroup[]): ComparisonIndex {
  return {
    schemaVersion: COMPARISON_INDEX_SCHEMA_VERSION,
    generation: "test",
    epoch: "2026-07-01T00:00:00Z",
    startHidden: true,
    referenceSource: "canonicalObserved",
    groups,
    evaluationReport: "evaluation_report.test.json",
  };
}

describe("buildComparisonLegend", () => {
  it("names a pass on another runway apart from the same-runway pass", () => {
    const result = buildComparisonLegend(index([
      group("pass", "05L", "solved", ["ref-pass", "look-pass", "pred-pass"]),
      group("other", "05L", "otherRunway", ["ref-other", "look-other", "pred-other"]),
    ]), null);
    expect(result.statuses).toEqual(["predictionPass", "predictionOtherRunway"]);
  });

  it("describes only the displayed optimizer-category paths and all verdict colours", () => {
    const result = buildComparisonLegend(index([
      group("solved", "05L", "solved", ["ref-solved", "opt-solved", "sim-solved"]),
      group("miss", "05L", "offTarget", ["ref-miss", "opt-miss", "sim-miss"]),
      group("failed", "05L", "failed", ["ref-failed"]),
    ]), null);

    expect(result.kinds).toEqual(["reference", "simulator"]);
    expect(result.statuses).toEqual(["offTargetResult"]);
    expect(result.kinds).not.toContain("optimizer");
  });

  it("uses ground-truth-style prediction outcome colours without recolouring references", () => {
    const result = buildComparisonLegend(index([
      group("pass", "05L", "solved", [
        "ref-pass",
        "look-pass",
        "pred-pass",
      ]),
      group("forecast", "05L", "offTarget", [
        "ref-forecast",
        "look-forecast",
        "pred-forecast",
      ]),
      group("unknown", "05L", "indeterminate", [
        "ref-unknown",
        "look-unknown",
        "pred-unknown",
      ]),
    ]), null);

    expect(result.kinds).toEqual(["reference", "predicted", "lookback"]);
    expect(result.statuses).toEqual([
      "predictionPass",
      "predictionFail",
      "predictionIndeterminate",
    ]);
  });

  it("limits the legend to the selected runway", () => {
    const result = buildComparisonLegend(index([
      group("optimized", "05L", "solved", ["ref-optimized", "opt-optimized", "sim-optimized"]),
      group("forecast", "23R", "solved", ["ref-forecast", "look-forecast", "pred-forecast"]),
    ]), "23R");

    expect(result.kinds).toEqual(["reference", "predicted", "lookback"]);
    expect(result.statuses).toEqual(["predictionPass"]);
  });
});

describe("comparisonKindLabel", () => {
  it("names each path kind", () => {
    expect(comparisonKindLabel("reference")).toBe("Reference");
    expect(comparisonKindLabel("simulator")).toBe("Optimize results");
    expect(comparisonKindLabel("predicted")).toBe("Predicted");
    expect(comparisonKindLabel("lookback")).toBe("Predictor input");
  });
});

describe("a loss scene's legend (utils/comparisonLoss.ts)", () => {
  it("names the light green of the others' passes and the red after a loss, the reference grey", () => {
    const groups = [
      { ...group("X_05L", "05L", "solved", ["pred-X_05L"]), lostSeparationS: 300 },
      { ...group("Y_05L", "05L", "solved", ["pred-Y_05L"]), lostSeparationS: null },
    ];
    const legend = buildComparisonLegend(index(groups), null);
    expect(legend.lossScene).toBe(true);
    expect(legend.statuses).toEqual(["predictionPass", "lossScenePassOfAnother", "lossAfter"]);
    // an index written before the field, or with no loss: drawn as before
    expect(buildComparisonLegend(index([group("Y_05L", "05L", "solved", ["pred-Y_05L"])]), null))
      .toMatchObject({ lossScene: false, statuses: ["predictionPass"] });
  });

  it("makes a loss on a record alone a loss scene and names the observed track's red", () => {
    const groups = [
      { ...group("X_05L", "05L", "solved", ["ref-X_05L", "pred-X_05L"]), lostSeparationS: null,
        referenceLostSeparationS: 120 },
      { ...group("Y_05L", "05L", "solved", ["ref-Y_05L", "pred-Y_05L"]), lostSeparationS: null,
        referenceLostSeparationS: null },
    ];
    expect(buildComparisonLegend(index(groups), null))
      .toMatchObject({ lossScene: true, statuses: ["lossScenePassOfAnother", "referenceLossAfter"] });
  });
});
