import { describe, expect, it } from "vitest";
import type { ProcedureSegment } from "../../data/procedurePackage";
import type { PolylineGeometry3D } from "../procedureSegmentGeometry";
import { toCartesian, type GeoPoint } from "../procedureGeoMath";
import {
  buildFinalApproachSurfaceStatus,
  buildLnavFinalOea,
  buildLnavVnavOcs,
  buildWOcsSurface,
} from "../procedureSurfaceGeometry";
import type { AirportWOcs } from "../../data/trainingProcedure";

const finalGeoPositions: GeoPoint[] = [
  { lonDeg: -78.84, latDeg: 35.84, altM: 670.56 },
  { lonDeg: -78.8, latDeg: 35.87, altM: 243.84 },
];

const finalCenterline: PolylineGeometry3D = {
  geoPositions: finalGeoPositions,
  worldPositions: finalGeoPositions.map(toCartesian),
  geodesicLengthNm: 2.65,
  isArc: false,
};

const finalSegment: ProcedureSegment = {
  segmentId: "segment:final",
  branchId: "branch:R",
  segmentType: "FINAL_LNAV",
  navSpec: "RNP_APCH",
  startFixId: "fix:FAF",
  endFixId: "fix:RW",
  legIds: ["leg:R:030"],
  xttNm: 0.3,
  attNm: 0.3,
  secondaryEnabled: true,
  widthChangeMode: "LINEAR_TAPER",
  transitionRule: null,
  verticalRule: { kind: "LEVEL_ROC" },
  constructionFlags: {},
  sourceRefs: [],
  legacy: {
    rawSegmentType: "final",
    sequenceRange: [30, 30],
  },
};

function sampleAtStation(
  samples: Array<{ stationNm: number; halfWidthNm: number }>,
  stationNm: number,
): number {
  const sample = samples.reduce((nearest, candidate) =>
    Math.abs(candidate.stationNm - stationNm) < Math.abs(nearest.stationNm - stationNm)
      ? candidate
      : nearest,
  );
  return sample.halfWidthNm;
}

function exactSampleAtStation(
  samples: Array<{ stationNm: number; halfWidthNm: number }>,
  stationNm: number,
): number | null {
  return samples.find((sample) => Math.abs(sample.stationNm - stationNm) < 1e-9)?.halfWidthNm ?? null;
}

describe("procedure surface geometry", () => {
  it("builds the minimal LNAV final OEA anchors and taper for G-11", () => {
    const result = buildLnavFinalOea(finalSegment, finalCenterline, {
      samplingStepNm: 0.1,
    });

    expect(result.diagnostics).toEqual([]);
    expect(result.geometry).not.toBeNull();
    if (!result.geometry) return;

    expect(result.geometry.surfaceType).toBe("LNAV_FINAL_OEA");
    expect(result.geometry.taper.startStationNm).toBeCloseTo(-0.3, 8);
    expect(result.geometry.taper.endStationNm).toBeCloseTo(1, 8);
    expect(result.geometry.centerline.geodesicLengthNm).toBeCloseTo(
      finalCenterline.geodesicLengthNm + 0.6,
      8,
    );

    const primarySamples = result.geometry.primary.halfWidthNmSamples;
    const secondarySamples = result.geometry.secondaryOuter.halfWidthNmSamples;
    expect(primarySamples[0].stationNm).toBeCloseTo(-0.3, 8);
    expect(primarySamples[primarySamples.length - 1].stationNm).toBeCloseTo(
      finalCenterline.geodesicLengthNm + 0.3,
      8,
    );
    expect(primarySamples[0].halfWidthNm).toBeCloseTo(0.6 + (1.4 * 1.3) / 3, 8);
    expect(sampleAtStation(primarySamples, 0)).toBeCloseTo(0.6 + 1.4 / 3, 8);
    expect(sampleAtStation(primarySamples, 1)).toBeCloseTo(0.6, 8);
    expect(primarySamples[primarySamples.length - 1].halfWidthNm).toBeCloseTo(0.6, 8);
    expect(secondarySamples[0].halfWidthNm).toBeCloseTo(
      0.6 + (1.4 * 1.3) / 3 + 0.3 + (0.7 * 1.3) / 3,
      8,
    );
    expect(sampleAtStation(secondarySamples, 1)).toBeCloseTo(0.9, 8);
  });

  it("samples the LNAV final OEA taper end exactly", () => {
    const result = buildLnavFinalOea(finalSegment, finalCenterline, {
      samplingStepNm: 0.25,
    });

    expect(result.geometry).not.toBeNull();
    if (!result.geometry) return;

    const primarySamples = result.geometry.primary.halfWidthNmSamples;
    const secondarySamples = result.geometry.secondaryOuter.halfWidthNmSamples;

    expect(exactSampleAtStation(primarySamples, -0.3)).toBeCloseTo(
      0.6 + (1.4 * 1.3) / 3,
      8,
    );
    expect(exactSampleAtStation(primarySamples, 0)).toBeCloseTo(0.6 + 1.4 / 3, 8);
    expect(exactSampleAtStation(primarySamples, 1)).toBeCloseTo(0.6, 8);
    expect(exactSampleAtStation(secondarySamples, 1)).toBeCloseTo(0.9, 8);
    expect(exactSampleAtStation(primarySamples, finalCenterline.geodesicLengthNm)).toBeCloseTo(
      0.6,
      8,
    );
  });

  it("returns diagnostics instead of fake OEA geometry for incomplete centerlines", () => {
    const result = buildLnavFinalOea(finalSegment, {
      geoPositions: [],
      worldPositions: [],
      geodesicLengthNm: 0,
      isArc: false,
    });

    expect(result.geometry).toBeNull();
    expect(result.diagnostics).toHaveLength(1);
    expect(result.diagnostics[0].code).toBe("SOURCE_INCOMPLETE");
  });

  it("reports missing mode-specific final surfaces when modes are collapsed to LNAV", () => {
    const oea = buildLnavFinalOea(finalSegment, finalCenterline).geometry;
    const result = buildFinalApproachSurfaceStatus(
      {
        ...finalSegment,
        constructionFlags: { collapsedApproachModes: ["LPV", "LNAV/VNAV", "LNAV"] },
        verticalRule: { kind: "LPV_GLS_SURFACES" },
      },
      oea,
    );

    expect(result.status).toMatchObject({
      requestedModes: ["LPV", "LNAV/VNAV", "LNAV"],
      constructedSurfaceTypes: ["LNAV_FINAL_OEA"],
      missingSurfaceTypes: ["LPV_W", "LPV_X", "LPV_Y", "LNAV_VNAV_OCS"],
      constructionStatus: "COLLAPSED_TO_LNAV_BASELINE",
    });
    expect(result.diagnostics).toEqual([
      expect.objectContaining({
        code: "FINAL_VERTICAL_SURFACE_UNIMPLEMENTED",
        severity: "WARN",
      }),
    ]);
  });

  it("builds LNAV/VNAV OCS from explicit GPA and TCH source data", () => {
    const lnavVnavSegment: ProcedureSegment = {
      ...finalSegment,
      segmentType: "FINAL_LNAV_VNAV",
      verticalRule: { kind: "BARO_GLIDEPATH", gpaDeg: 3, tchFt: 50 },
    };
    const oea = buildLnavFinalOea(lnavVnavSegment, finalCenterline, {
      samplingStepNm: 0.25,
    }).geometry;
    const ocsResult = buildLnavVnavOcs(lnavVnavSegment, finalCenterline, oea, {
      samplingStepNm: 0.25,
    });

    expect(ocsResult.diagnostics).toEqual([]);
    expect(ocsResult.geometry).toMatchObject({
      surfaceType: "LNAV_VNAV_OCS",
      constructionStatus: "GPA_TCH_SLOPE_ESTIMATE",
      verticalProfile: {
        gpaDeg: 3,
        tchFt: 50,
      },
    });
    expect(ocsResult.geometry?.primary.leftGeoBoundary.length).toBeGreaterThan(2);
    const samples = ocsResult.geometry?.verticalProfile.samples ?? [];
    expect(samples[0].altitudeFtMsl).toBeGreaterThan(
      samples[samples.length - 1].altitudeFtMsl,
    );

    const statusResult = buildFinalApproachSurfaceStatus(
      lnavVnavSegment,
      oea,
      ocsResult.geometry,
    );
    expect(statusResult.status).toMatchObject({
      constructedSurfaceTypes: ["LNAV_FINAL_OEA", "LNAV_VNAV_OCS"],
      missingSurfaceTypes: [],
      constructionStatus: "MODE_SPECIFIC_SURFACES_CONSTRUCTED",
    });
  });

  it("diagnoses LNAV/VNAV OCS when GPA or TCH is missing", () => {
    const lnavVnavSegment: ProcedureSegment = {
      ...finalSegment,
      segmentType: "FINAL_LNAV_VNAV",
      verticalRule: { kind: "BARO_GLIDEPATH" },
    };
    const oea = buildLnavFinalOea(lnavVnavSegment, finalCenterline).geometry;
    const result = buildLnavVnavOcs(lnavVnavSegment, finalCenterline, oea);

    expect(result.geometry).toBeNull();
    expect(result.diagnostics).toEqual([
      expect.objectContaining({
        code: "SOURCE_INCOMPLETE",
        severity: "WARN",
      }),
    ]);
  });

  it("keeps RNP AR final templates distinct instead of treating them as LNAV baseline", () => {
    const result = buildFinalApproachSurfaceStatus(
      {
        ...finalSegment,
        segmentType: "FINAL_RNP_AR",
        verticalRule: { kind: "RNP_AR_VERTICAL" },
      },
      null,
    );

    expect(result.status).toMatchObject({
      requestedModes: ["RNP/AR"],
      constructedSurfaceTypes: [],
      missingSurfaceTypes: ["RNP_AR_FINAL_TEMPLATE"],
      constructionStatus: "UNSUPPORTED_FINAL_VERTICAL_SURFACES",
    });
    expect(result.diagnostics).toEqual([
      expect.objectContaining({
        code: "FINAL_VERTICAL_SURFACE_UNIMPLEMENTED",
      }),
    ]);
  });

  it("builds the LPV W OCS from the airport's procedure file, in the exporter's layout", () => {
    const lpvSegment: ProcedureSegment = {
      ...finalSegment,
      segmentType: "FINAL_LPV",
      verticalRule: { kind: "LPV_GLS_SURFACES", gpaDeg: 3, tchFt: 50 },
      constructionFlags: { collapsedApproachModes: ["LPV", "LNAV"] },
    };
    const result = buildWOcsSurface(lpvSegment, "05L", W_OCS);
    expect(result.diagnostics).toEqual([]);
    const [surface] = result.geometries;
    expect(surface.surfaceType).toBe("LPV_W");
    // the floor is the centerline, from the FAF to the threshold, the origin of its rise among its points
    expect(surface.centerline.geoPositions.map((point) => point.altM)).toEqual([...W_OCS.ocsFloor.heightMslM].reverse());
    // each side is the outline's, at the floor's height where the two meet (the origin is not an outline point)
    expect(surface.ribbon.rightGeoBoundary.map((point) => [point.latDeg, point.altM])).toEqual([
      [35.003, 113], [35.002, 112], [35.001, 111], [35.0, 110]]);
    expect(surface.ribbon.leftGeoBoundary.map((point) => [point.latDeg, point.altM])).toEqual([
      [35.003, 113], [35.002, 112], [35.001, 111], [35.0, 110]]);
    // flown southbound (the FAF north of the threshold): right of the course is west
    expect(surface.ribbon.rightGeoBoundary.every((point) => point.lonDeg === -79.001)).toBe(true);
    expect(surface.ribbon.leftGeoBoundary.every((point) => point.lonDeg === -78.999)).toBe(true);
    expect(surface.ribbon.halfWidthNmSamples.map((sample) => sample.stationNm * 1852)).toEqual([0, 100, 200, 300]);

    const statusResult = buildFinalApproachSurfaceStatus(
      lpvSegment, buildLnavFinalOea(lpvSegment, finalCenterline).geometry, null, result.geometries);
    expect(statusResult.status).toMatchObject({
      constructedSurfaceTypes: ["LNAV_FINAL_OEA", "LPV_W"],
      missingSurfaceTypes: ["LPV_X", "LPV_Y"],             // the masks use the W surface only; X and Y are not drawn
    });
  });

  it("keeps every floor point when the origin of the rise is one of the outline's distances", () => {
    const lpvSegment: ProcedureSegment = { ...finalSegment, segmentType: "FINAL_LPV", constructionFlags: {} };
    const onOutline = { ...W_OCS, ocsFloor: { ...W_OCS.ocsFloor, originBeforeThresholdM: 100,
      beforeThresholdM: [0, 100, 200, 300], lat: [35.0, 35.001, 35.002, 35.003], lon: [-79, -79, -79, -79],
      heightMslM: [110, 110, 112, 114] } };
    const result = buildWOcsSurface(lpvSegment, "05L", onOutline);
    expect(result.diagnostics).toEqual([]);
    const [surface] = result.geometries;
    expect(surface.centerline.geoPositions.map((point) => point.altM)).toEqual([114, 112, 110, 110]);
    expect(surface.ribbon.rightGeoBoundary.map((point) => point.altM)).toEqual([114, 112, 110, 110]);
  });

  it("builds no W OCS for a runway the file does not hold, nor from a block in another layout, and says why", () => {
    const lpvSegment: ProcedureSegment = { ...finalSegment, segmentType: "FINAL_LPV", constructionFlags: {} };
    const absent = buildWOcsSurface(lpvSegment, "23R", undefined);
    expect(absent.geometries).toEqual([]);
    expect(absent.diagnostics).toEqual([expect.objectContaining({ severity: "INFO", code: "SOURCE_INCOMPLETE" })]);

    const short = { ...W_OCS, ocsFloor: { ...W_OCS.ocsFloor, beforeThresholdM: [0, 61, 100],
      lat: [35, 35, 35.001], lon: [-79, -79, -79], heightMslM: [110, 110, 111] } };
    const broken = buildWOcsSurface(lpvSegment, "05L", short);
    expect(broken.geometries).toEqual([]);
    expect(broken.diagnostics).toEqual([expect.objectContaining({ severity: "ERROR" })]);

    expect(buildWOcsSurface({ ...lpvSegment, segmentType: "FINAL_LNAV" }, "05L", W_OCS)).toEqual(
      { geometries: [], diagnostics: [] });                // not an LPV final: nothing asked
  });
});

/** A runway's block as `training_procedure.procedure_block` writes it: four distances 0..300 m before the threshold, the
 *  outline's right side out to the FAF and its left side back, the floor at the same distances plus its origin (61 m). */
const W_OCS: AirportWOcs = {
  ident: "05L",
  fafBeforeThresholdM: 300,
  region: {
    eM: [-1, -1, -1, -1, 1, 1, 1, 1, -1], nM: [0, 100, 200, 300, 300, 200, 100, 0, 0],
    lat: [35.0, 35.001, 35.002, 35.003, 35.003, 35.002, 35.001, 35.0, 35.0],
    lon: [-79.001, -79.001, -79.001, -79.001, -78.999, -78.999, -78.999, -78.999, -79.001],
  },
  ocsFloor: {
    originBeforeThresholdM: 61, angleDeg: 1.68,
    beforeThresholdM: [0, 61, 100, 200, 300],
    lat: [35.0, 35.00061, 35.001, 35.002, 35.003], lon: [-79, -79, -79, -79, -79],
    heightMslM: [110, 110, 111, 112, 113],
  },
};
