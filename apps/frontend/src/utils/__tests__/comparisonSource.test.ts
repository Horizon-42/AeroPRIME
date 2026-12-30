import { describe, expect, it } from "vitest";
import {
  comparisonSourceOf,
  type ComparisonSourceInputs,
} from "../comparisonSource";

const inputs = (over: Partial<ComparisonSourceInputs> = {}): ComparisonSourceInputs => ({
  mode: "evaluation",
  trajectoryComparison: true,
  trajectoryComparisonCategory: "prediction_runway",
  activeAirportCode: "KRDU",
  ...over,
});

describe("comparisonSourceOf", () => {
  it("is the selected published category in the Evaluate task, while the comparison is on", () => {
    expect(comparisonSourceOf(inputs())).toEqual({ airportCode: "KRDU", categoryDir: "prediction_runway" });
    expect(comparisonSourceOf(inputs({ trajectoryComparison: false }))).toBeNull();
    expect(comparisonSourceOf(inputs({ trajectoryComparisonCategory: null }))).toBeNull();
  });

  it("is nothing in another task, or without an airport", () => {
    for (const mode of ["optimize", "fly", "training"] as const) expect(comparisonSourceOf(inputs({ mode }))).toBeNull();
    expect(comparisonSourceOf(inputs({ activeAirportCode: "" }))).toBeNull();
  });
});
