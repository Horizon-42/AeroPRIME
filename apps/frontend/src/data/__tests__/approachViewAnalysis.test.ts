import { describe, expect, it } from "vitest";
import {
  splitTrackByContainment,
  type ApproachViewSample,
} from "../approachViewAnalysis";
import type {
  HorizontalPlateContainment,
  HorizontalPlateSegmentAssessment,
} from "../../utils/procedureSegmentAssessment";

describe("splitTrackByContainment", () => {
  const sample = (containment: HorizontalPlateContainment, xM: number): ApproachViewSample => ({
    xM,
    yM: 0,
    zM: 0,
    timeIso: `t${xM}`,
    segmentAssessment: { containment } as HorizontalPlateSegmentAssessment,
  });

  it("returns one run when the whole track is one tier", () => {
    const runs = splitTrackByContainment([sample("PRIMARY", 3), sample("PRIMARY", 2)]);
    expect(runs).toHaveLength(1);
    expect(runs[0].containment).toBe("PRIMARY");
    expect(runs[0].points).toHaveLength(2);
  });

  it("keeps SECONDARY as its own tier, distinct from OUTSIDE", () => {
    // The whole point: a still-contained SECONDARY stretch must NOT collapse into OUTSIDE
    // (the panel draws SECONDARY solid/contained, only OUTSIDE dashed).
    const runs = splitTrackByContainment([
      sample("SECONDARY", 3),
      sample("SECONDARY", 2),
      sample("OUTSIDE", 1),
    ]);
    expect(runs.map((r) => r.containment)).toEqual(["SECONDARY", "OUTSIDE"]);
  });

  it("splits at tier crossings and bridges the boundary point so the line has no gap", () => {
    const trail = [
      sample("OUTSIDE", 5),
      sample("OUTSIDE", 4),
      sample("PRIMARY", 3),
      sample("PRIMARY", 2),
      sample("OUTSIDE", 1),
    ];
    const runs = splitTrackByContainment(trail);
    expect(runs.map((r) => r.containment)).toEqual(["OUTSIDE", "PRIMARY", "OUTSIDE"]);
    // Each later run starts with the previous run's last point (shared boundary → gapless).
    expect(runs[1].points[0]).toBe(trail[1]); // bridge into the PRIMARY run
    expect(runs[2].points[0]).toBe(trail[3]); // bridge back out
    expect(runs[1].points).toHaveLength(3); // bridge + the two PRIMARY points
  });

  it("returns nothing for an empty track", () => {
    expect(splitTrackByContainment([])).toEqual([]);
  });
});
