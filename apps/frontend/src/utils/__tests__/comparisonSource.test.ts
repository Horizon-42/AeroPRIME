import { describe, expect, it } from "vitest";
import { COMPARISON_INDEX_SCHEMA_VERSION, type ComparisonGroup, type ComparisonIndex } from "../../data/airportData";
import {
  comparisonSourceOf,
  isWindowIndex,
  requestedWindow,
  type ComparisonSourceInputs,
} from "../comparisonSource";

const inputs = (over: Partial<ComparisonSourceInputs> = {}): ComparisonSourceInputs => ({
  mode: "evaluation",
  trajectoryComparison: true,
  trajectoryComparisonCategory: "traffic_m1_runway",
  activeAirportCode: "KRDU",
  ...over,
});

describe("comparisonSourceOf", () => {
  it("is the selected published category in the Evaluate task, while the comparison is on", () => {
    expect(comparisonSourceOf(inputs())).toEqual({ airportCode: "KRDU", categoryDir: "traffic_m1_runway" });
    expect(comparisonSourceOf(inputs({ trajectoryComparison: false }))).toBeNull();
    expect(comparisonSourceOf(inputs({ trajectoryComparisonCategory: null }))).toBeNull();
  });

  it("is nothing in another task, or without an airport", () => {
    for (const mode of ["optimize", "fly", "training"] as const) expect(comparisonSourceOf(inputs({ mode }))).toBeNull();
    expect(comparisonSourceOf(inputs({ activeAirportCode: "" }))).toBeNull();
  });
});

function group(key: string, extra: Partial<ComparisonGroup> = {}): ComparisonGroup {
  return {
    group: key, flightId: key, runway: "05L", airport: "KRDU", status: "solved", finalTimeS: 1, initialState: null,
    entities: [`ref-${key}`], czml: "a.czml", ...extra,
  };
}
const indexOf = (groups: ComparisonGroup[], over: Partial<ComparisonIndex> = {}): ComparisonIndex => ({
  schemaVersion: COMPARISON_INDEX_SCHEMA_VERSION, generation: "g", epoch: "e", startHidden: true,
  referenceSource: "canonicalObserved", evaluationReport: "r.json", groups, ...over,
});
const traffic = { outcome: "separated", recorded: ["ref-x"], startOffsetsS: [1] };

describe("isWindowIndex", () => {
  it("is an index of M1 windows: a traffic group, no scene", () => {
    expect(isWindowIndex(indexOf([group("A", { traffic })]))).toBe(true);
    expect(isWindowIndex(indexOf([group("A")]))).toBe(false);                                // a plain category
    const sceneIndex = indexOf([group("A", { scene: { startOffsetS: 0, outcome: "separated", delayS: 0 } })],
      { scene: { startUtc: "2026-05-21T17:47:18.959Z", background: { recorded: [], startOffsetsS: [] } } });
    expect(isWindowIndex(sceneIndex)).toBe(false);                                           // an M2 scene is drawn whole
  });
});

describe("requestedWindow", () => {
  it("is the selected flight's group, and nothing for a selection that is none (Reset view) or no group's", () => {
    expect(requestedWindow(["A", "B", "C"], "B")).toBe("B");
    expect(requestedWindow(["A", "B", "C"], null)).toBeNull();
    expect(requestedWindow(["A", "B", "C"], "Z")).toBeNull();
    expect(requestedWindow([], "A")).toBeNull();
  });
});
