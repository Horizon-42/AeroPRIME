import { describe, expect, it } from "vitest";
import {
  distanceTickStepM,
  formatDistance,
  formatSignedDistance,
  ticksByStep,
} from "../chartDistance";
import { METERS_PER_NM } from "../procedureGeoMath";

describe("chartDistance", () => {
  it("steps ticks in the 1-2-5 sequence of the unit", () => {
    expect(distanceTickStepM(10, 10, "m")).toBe(1);
    expect(distanceTickStepM(15, 10, "m")).toBe(2);
    expect(distanceTickStepM(30, 10, "m")).toBe(5);
    expect(distanceTickStepM(70, 10, "m")).toBe(10);
    expect(distanceTickStepM(4 * METERS_PER_NM, 8, "nm")).toBeCloseTo(0.5 * METERS_PER_NM);
    expect(distanceTickStepM(0, 8, "m")).toBe(0.2);                    // a span under one unit counts as one
    expect(distanceTickStepM(12 * METERS_PER_NM, 8, "nm")).toBeCloseTo(2 * METERS_PER_NM);
    expect(distanceTickStepM(3000, 7, "m")).toBe(500);
  });

  it("draws only the ticks inside the domain", () => {
    expect(ticksByStep({ min: -1.2, max: 3.9 }, 1)).toEqual([-1, 0, 1, 2, 3]);
    expect(ticksByStep({ min: 0, max: 2 }, 1)).toEqual([0, 1, 2]);
  });

  it("writes zero without a sign and every other distance with its sign", () => {
    expect(formatSignedDistance(0.02 * METERS_PER_NM, "nm")).toBe("0.0 NM");
    expect(formatSignedDistance(-0.02 * METERS_PER_NM, "nm")).toBe("0.0 NM");
    expect(formatSignedDistance(1.26 * METERS_PER_NM, "nm")).toBe("+1.3 NM");
    expect(formatSignedDistance(-2 * METERS_PER_NM, "nm")).toBe("-2.0 NM");
    expect(formatSignedDistance(0.3, "m")).toBe("0 m");
    expect(formatSignedDistance(1500, "m")).toBe(`+${(1500).toLocaleString()} m`);
    expect(formatDistance(-1500, "m")).toBe(`${(-1500).toLocaleString()} m`);
    expect(formatDistance(-0.5, "m")).toBe("0 m");
    expect(formatSignedDistance(0.05 * METERS_PER_NM, "nm")).toBe("+0.1 NM");
  });
});
