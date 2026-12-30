/**
 * The one lookup of an instant on a track (`trackSampling.ts`) and the one pose of a drawn aircraft (`aircraftPose.ts`):
 * where an instant falls, the readout's and the drawn aircraft's rule outside the track, linear values, a heading the
 * shorter way round.
 */
import { describe, expect, it } from "vitest";
import { poseAt } from "../../data/aircraftPose";
import {
  bracketAt,
  bracketBy,
  clampedBracket,
  drawnBracket,
  farthestFromLine,
  lerpAngleAt,
  lerpAt,
} from "../trackSampling";

describe("bracketAt", () => {
  const times = [0, 2, 4, 10];

  it("places an instant between the two points around it, at a point with fraction 0", () => {
    expect(bracketAt(times, 3)).toEqual({ index: 1, fraction: 0.5 });
    expect(bracketAt(times, 7)).toEqual({ index: 2, fraction: 0.5 });
    expect(bracketAt(times, 0)).toEqual({ index: 0, fraction: 0 });
    expect(bracketAt(times, 4)).toEqual({ index: 2, fraction: 0 });
    expect(bracketAt(times, 10)).toEqual({ index: 3, fraction: 0 });
  });

  it("says when an instant is outside the track, and the caller's rule reads it", () => {
    expect(bracketAt(times, -1)).toBe("before");
    expect(bracketAt(times, 11)).toBe("after");
    expect(clampedBracket("before", times.length)).toEqual({ index: 0, fraction: 0 });
    expect(clampedBracket("after", times.length)).toEqual({ index: 3, fraction: 0 });
    expect(drawnBracket("before", times.length)).toBeNull();
    expect(drawnBracket("after", times.length)).toEqual({ index: 3, fraction: 0 });
  });

  it("finds the same interval by a linear walk over a long irregular track", () => {
    const long = Array.from({ length: 997 }, (_, i) => i * 1.5 + Math.sin(i) * 0.4);
    for (const t of [0.3, 17.2, 600.01, long[500], long[995] + 0.1]) {
      const at = bracketAt(long, t);
      let walk = 0;
      while (walk + 1 < long.length && long[walk + 1] <= t) walk += 1;
      expect(at).toEqual({ index: walk, fraction: walk === long.length - 1 ? 0 : (t - long[walk]) / (long[walk + 1] - long[walk]) });
    }
  });

  it("reads a track kept as rows by index, and refuses a track with no point", () => {
    const rows = [{ t: 1 }, { t: 3 }];
    expect(bracketBy(rows.length, (i) => rows[i].t, 2.5)).toEqual({ index: 0, fraction: 0.75 });
    expect(() => bracketAt([], 1)).toThrow("one point at least");
  });
});

describe("values at an instant", () => {
  it("are linear between two points, a heading the shorter way round in [0, 360)", () => {
    expect(lerpAt([10, 20, 40], { index: 1, fraction: 0.25 })).toBe(25);
    expect(lerpAt([10, 20, 40], { index: 2, fraction: 0 })).toBe(40);
    expect(lerpAngleAt([350, 10], { index: 0, fraction: 0.5 })).toBeCloseTo(0, 9);
    expect(lerpAngleAt([10, 350], { index: 0, fraction: 0.75 })).toBeCloseTo(355, 9);
    expect(lerpAngleAt([-90], { index: 0, fraction: 0 })).toBe(270);
  });
});

describe("a drawn aircraft's pose", () => {
  const track = {
    tS: [100, 102], lon: [-78, -77.98], lat: [35, 35.02], altitudeHaeM: [1000, 980],
    attitude: { headingDeg: [350, 10], pathAngleDeg: [-3, -2], bankRightDeg: [-10, 20] },
  };

  it("is linear between points (its bank too), nothing before the track, parked at its end after it", () => {
    const half = poseAt(track, 101)!;
    expect(half.headingDeg).toBeCloseTo(0, 9);
    [half.lon, half.lat, half.heightHaeM, half.pathAngleDeg, half.bankRightDeg!].forEach((value, i) =>
      expect(value).toBeCloseTo([-77.99, 35.01, 990, -2.5, 5][i], 9));
    expect(poseAt(track, 99.9)).toBeNull();
    expect(poseAt(track, 500)).toEqual(poseAt(track, 102));
  });

  it("has no bank when its source has none", () => {
    expect(poseAt({ ...track, attitude: { ...track.attitude, bankRightDeg: null } }, 101)!.bankRightDeg).toBeNull();
  });
});

describe("farthestFromLine", () => {
  const line = { eM: [0, 100, 200], nM: [0, 0, 0], altitudeMslM: [300, 290, 280] };

  it("measures in place, not in time, and lets the track's end lie one step past the line", () => {
    expect(farthestFromLine({ eM: [30, 170, 270], nM: [0, 0, 0], altitudeMslM: [297, 283, 273] }, line).horizontalM).toBeCloseTo(0, 9);
    const off = farthestFromLine({ eM: [50], nM: [40], altitudeMslM: [305] }, line);
    expect(off.horizontalM).toBeCloseTo(40, 9);
    expect(off.verticalM).toBeCloseTo(10, 9);
    expect(farthestFromLine({ eM: [400], nM: [0], altitudeMslM: [270] }, line).horizontalM).toBeCloseTo(100, 9);
  });

  it("is the distance to the point for a line of one point", () => {
    expect(farthestFromLine({ eM: [3], nM: [4], altitudeMslM: [12] }, { eM: [0], nM: [0], altitudeMslM: [10] }))
      .toEqual({ horizontalM: 5, verticalM: 2 });
  });
});
