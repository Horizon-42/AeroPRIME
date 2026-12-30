import { describe, expect, it } from "vitest";
import * as Cesium from "cesium";
import { czmlPacketsById, czmlTrackIn, czmlTrackOf } from "../czmlTrack";

const packet = (cartographicDegrees: unknown[], epoch: unknown = "2026-05-08T09:00:00Z") =>
  ({ id: "F1", position: { epoch, cartographicDegrees } });

describe("a CZML packet's track", () => {
  it("reads the samples on the packet's epoch, the ellipsoidal height as written", () => {
    const { epoch, track } = czmlTrackOf(packet([0, -78.8, 35.9, 900, 10, -78.8, 35.91, 950, 20, -78.79, 35.91, 950]));
    expect(Cesium.JulianDate.toIso8601(epoch, 0)).toBe("2026-05-08T09:00:00Z");
    expect(track.tS).toEqual([0, 10, 20]);
    expect(track.lat).toEqual([35.9, 35.91, 35.91]);
    expect(track.altitudeHaeM).toEqual([900, 950, 950]);
  });

  it("reads the attitude from the positions: the bearing and climb to the next point, no bank", () => {
    const { track } = czmlTrackOf(packet([0, -78.8, 35.9, 900, 10, -78.8, 35.91, 950, 20, -78.79, 35.91, 950,
      30, -78.79, 35.91, 950]));
    const [north, east] = track.attitude.headingDeg;
    expect(north).toBeCloseTo(0, 6);
    expect(east).toBeCloseTo(90, 1);
    // north 1112 m, 50 m up
    expect(track.attitude.pathAngleDeg[0]).toBeCloseTo(Math.atan2(50, 1111.95) * 180 / Math.PI, 2);
    expect(track.attitude.pathAngleDeg[1]).toBeCloseTo(0, 6);
    // the last point does not move: it keeps the one before; the last point keeps its segment's
    expect(track.attitude.headingDeg[2]).toBe(track.attitude.headingDeg[1]);
    expect(track.attitude.headingDeg[3]).toBe(track.attitude.headingDeg[2]);
    expect(track.attitude.bankRightDeg).toBeNull();
  });

  it("draws a first point that only climbs to the next level and north, never straight up", () => {
    const { track } = czmlTrackOf(packet([0, -78.8, 35.9, 900, 10, -78.8, 35.9, 950, 20, -78.8, 35.91, 950]));
    expect([track.attitude.headingDeg[0], track.attitude.pathAngleDeg[0]]).toEqual([0, 0]);
  });

  it("refuses a packet without an epoch, with broken samples or with times that do not ascend", () => {
    expect(() => czmlTrackOf({ id: "F1" })).toThrow("F1: its position is not an epoch");
    expect(() => czmlTrackOf(packet([0, 1, 2], "2026-05-08T09:00:00Z"))).toThrow("whole [t, lon, lat, height]");
    expect(() => czmlTrackOf(packet([0, -78.8, 35.9, 900], 5))).toThrow("not an epoch");
    expect(() => czmlTrackOf(packet([0, -78.8, 35.9, 900, 0, -78.8, 35.9, 900]))).toThrow("do not ascend");
  });

  it("finds a packet's track by its id, and refuses an id the CZML lacks by name", () => {
    const byId = czmlPacketsById([{ id: "document" }, packet([0, -78.8, 35.9, 900])]);
    expect(czmlTrackIn(byId, "F1").track.tS).toEqual([0]);
    expect(() => czmlTrackIn(byId, "F2")).toThrow("F2: its CZML has no packet of that id");
  });
});
