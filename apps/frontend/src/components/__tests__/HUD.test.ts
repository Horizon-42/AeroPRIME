/**
 * The HUD's "Local" line: the local terrain's phase from its state, the tile counts from their own context — while the
 * focused tiles warm ("Preload n/m"), and while the rest do after activation ("Active n/m").
 */
import { describe, expect, it } from "vitest";
import * as Cesium from "cesium";

import { cameraReadout, localTerrainLabel } from "../HUD";

const tiles = (loadedTiles: number, totalTiles: number) => ({ loadedTiles, totalTiles });

describe("localTerrainLabel", () => {
  it("counts the tiles while they warm, and only then", () => {
    expect(localTerrainLabel("preloading", tiles(6, 41))).toBe("Preload 6/41");
    expect(localTerrainLabel("preloading", tiles(0, 0))).toBe("Preloading");
    expect(localTerrainLabel("active", tiles(12, 1428))).toBe("Active 12/1428");
    expect(localTerrainLabel("active", tiles(41, 41))).toBe("Active");
    expect(localTerrainLabel("active", tiles(0, 0))).toBe("Active");
  });

  it("names the other phases whatever the counts say", () => {
    expect(localTerrainLabel("loading", tiles(3, 9))).toBe("Loading");
    expect(localTerrainLabel("missing", tiles(0, 0))).toBe("Missing");
    expect(localTerrainLabel("error", tiles(3, 9))).toBe("Error");
    expect(localTerrainLabel("disabled", tiles(0, 0))).toBe("Off");
  });
});

describe("cameraReadout", () => {
  it("reads the place on the Earth while the camera is in a followed aircraft's local frame", () => {
    const scene = {
      canvas: { clientWidth: 400, clientHeight: 300 }, drawingBufferWidth: 400, drawingBufferHeight: 300,
      mapProjection: new Cesium.GeographicProjection(), mode: Cesium.SceneMode.SCENE3D,
      ellipsoid: Cesium.Ellipsoid.WGS84,
    };
    const camera = new Cesium.Camera(scene as unknown as Cesium.Scene);
    // A followed entity puts the camera in the entity's east-north-up frame (what `viewer.trackedEntity` does).
    const aircraft = Cesium.Cartesian3.fromDegrees(-78.79, 35.88, 600);
    camera.lookAtTransform(Cesium.Transforms.eastNorthUpToFixedFrame(aircraft),
      new Cesium.HeadingPitchRange(Cesium.Math.toRadians(30), Cesium.Math.toRadians(-30), 1000));
    const read = cameraReadout(camera);
    // 1000 m from the aircraft, 30° above it: 500 m higher, 866 m back along the heading
    expect(read.altitude).toBeCloseTo(600 + 500, -1);
    expect(read.lat).toBeCloseTo(35.88 - 866 * Math.cos(Math.PI / 6) / 111_000, 3);
    expect(read.lon).toBeCloseTo(-78.79 - 866 * Math.sin(Math.PI / 6) / (111_000 * Math.cos(35.88 * Math.PI / 180)), 3);
    // against the camera's own east-north-up, 866 m from the aircraft's: its north turns 0.003°, its up 0.008°
    expect(read.heading).toBeCloseTo(30, 1);
    expect(read.pitch).toBeCloseTo(-30, 1);
  });
});
