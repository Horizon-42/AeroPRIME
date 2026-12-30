/**
 * The 3D scene's coordinates and the word each envelope belongs to (`scene/trainingEntities.ts`), on the stage-A fixture:
 * what is drawn is the exporter's, only put in Cesium's flat arrays.
 */
import { describe, expect, it, vi } from "vitest";
import * as Cesium from "cesium";
import {
  airLine,
  airLineRuns,
  fixMarker,
  localNorth,
  GROUND_LINE_ALPHA,
  GROUND_LINE_WIDTH,
  groundFill,
  groundLine,
  groundRows,
  lonLatHeights,
  planDegrees,
  showLabels,
  TRAINING_ENTITY,
  trainingBandFan,
  trainingBandGround,
  trainingBandOutsideGround,
  trainingEnvelopeEntities,
  trainingEnvelopeSwitches,
  trainingFocusEntity,
  trainingFocusStretch,
  trainingTubeWall,
} from "../trainingEntities";
import { sentenceColumnRuns, trainingReadingOf } from "../../data/trainingSample";
import { chartSymbolImage, LOSS_HOLE } from "../chartSymbols";
import { drawProcedureLimits, floorStrips, PROCEDURE_FLOOR_ALPHA, PROCEDURE_POINT_COLOR } from "../trainingProcedure";
import { stageASample } from "../../data/__tests__/stageA";
import { stageBSample } from "../../data/__tests__/stageB";
import { stageCSample, stageCSampleFromRound } from "../../data/__tests__/stageC";
import { stageDSample, stageDSelection } from "../../data/__tests__/stageD";
import { drawLosses } from "../../hooks/useTrainingWindowLayer";
import { trainingPriorFlightView, trainingPriorSelectionOf } from "../../data/trainingPriorSample";
import { trainingWindowFlightView, trainingWindowOriginOf } from "../../data/trainingWindowSample";
import { bearingRad, haversineDistanceM, toDegrees } from "../../utils/procedureGeoMath";
import { flownSentenceColour, flownSentenceKind, roundKind } from "../../data/trainingSentenceKind";
import {
  TRAINING_DECISION_PASS_COLOR,
  TRAINING_FAILURE_COLOR,
  TRAINING_SENTENCE_COLOR,
  trainingOutcomeColour,
} from "../../utils/trainingWordColors";

const sample = stageASample();
const [flight] = sample.flights;
const stepS = sample.vocabulary.stepS;

/** A Cesium property's value. */
const value = <T,>(property: unknown) => (property as Cesium.Property).getValue(Cesium.JulianDate.now()) as T;

describe("the coordinates", () => {
  it("lays longitude, latitude and ellipsoid height out as Cesium's flat arrays", () => {
    const track = { lon: [1, 2], lat: [3, 4], altitudeHaeM: [5, 6] };
    expect(lonLatHeights(track)).toEqual([1, 3, 5, 2, 4, 6]);
    expect(planDegrees(track)).toEqual([1, 3, 2, 4]);
    expect(groundRows([1, 2, 3], [4, 5, 6], 1, 2)).toEqual([2, 5, 3, 6]);
    expect(groundRows([1, 2, 3], [4, 5, 6], 1, 1)).toEqual([]);
  });

  it("draws a band's judged rows on the ground and its rows outside as segments of them", () => {
    const reading = trainingReadingOf(flight, stepS, 2);
    const band = reading.envelopes!.heading[0];
    expect(trainingBandGround(reading.judged, band)).toHaveLength((band.stopRow - band.firstRow + 1) * 2);
    const outside = trainingBandOutsideGround(reading.judged, { ...band, inside: band.inside.map((_, i) => i !== 1) });
    expect(outside).toHaveLength(1);
    expect(outside[0]).toHaveLength(4);
    expect(trainingBandGround(reading.judged, { ...band, stopRow: band.firstRow })).toEqual([]);
  });

  it("draws a heading band as a fan: from the first judged row, the target ± the tolerance, as long as the farthest judged row", () => {
    // a straight track due east (090°), one row every 0.001° of longitude
    const track = { lon: Array.from({ length: 10 }, (_, row) => 0.001 * row), lat: Array(10).fill(0) } as never;
    const band = { row: 0, firstRow: 2, stopRow: 8, targetDeg: 90, toleranceDeg: 4.5, inside: Array(10).fill(true) };
    const fan = trainingBandFan(track, band);
    const point = (i: number) => ({ lonDeg: fan[2 * i], latDeg: fan[2 * i + 1], altM: 0 });
    const points = fan.length / 2;
    expect(point(0)).toEqual({ lonDeg: 0.002, latDeg: 0, altM: 0 });                   // the apex: the first judged row
    expect(point(points - 1)).toEqual(point(0));                                       // closed
    const arc = Array.from({ length: points - 2 }, (_, i) => point(i + 1));
    expect(arc).toHaveLength(10);                                                      // 9° in 1° steps
    const bearings = arc.map((p) => (toDegrees(bearingRad(point(0), p)) + 360) % 360);
    expect(bearings[0]).toBeCloseTo(85.5, 6);
    expect(bearings[bearings.length - 1]).toBeCloseTo(94.5, 6);
    const farthest = haversineDistanceM(point(0), { lonDeg: 0.008, latDeg: 0, altM: 0 });
    for (const p of arc) expect(haversineDistanceM(point(0), p)).toBeCloseTo(farthest, 3);
    expect(trainingBandFan(track, { ...band, stopRow: band.firstRow })).toEqual([]);  // no row of its own: nothing
  });

  it("a fan is a fill on the ground in its colour", () => {
    const fill = groundFill("id", "name", [0, 0, 1, 0, 0, 1, 0, 0], "#38bdf8", 0.2);
    expect(fill.polygon!.classificationType).toBe(Cesium.ClassificationType.BOTH);
    expect((fill.polygon!.material as Cesium.Color).alpha).toBeCloseTo(0.2, 6);
  });

  it("puts a tube on the judged track's ground position, at the exported edges plus the flight's HAE − MSL", () => {
    const reading = trainingReadingOf(flight, stepS, null);
    const tube = reading.envelopes!.altitude[0];
    const wall = trainingTubeWall(reading.judged, tube, flight.haeMinusMslM);
    expect(wall.minimumHeights).toHaveLength(tube.endRow - tube.firstRow);
    expect(wall.minimumHeights[0]).toBeCloseTo(tube.lowMslM[0] + flight.haeMinusMslM, 6);
    expect(wall.positions.slice(0, 2)).toEqual([reading.judged.lon[tube.firstRow], reading.judged.lat[tube.firstRow]]);
  });
});

describe("the selected word", () => {
  it("owns its heading band or its tube, and nothing for a column without an envelope", () => {
    const reading = trainingReadingOf(flight, stepS, 4);
    const heading = sentenceColumnRuns(reading, "heading").flatMap((run) => {
      const id = trainingFocusEntity(reading, stepS, "heading", run);
      return id === null ? [] : [id];
    });
    expect(heading).toEqual(reading.envelopes!.heading.map((_, index) => TRAINING_ENTITY.heading(index)));
    const altitude = sentenceColumnRuns(reading, "altitude").map((run) => trainingFocusEntity(reading, stepS, "altitude", run));
    expect(altitude.filter((id) => id !== null)).toEqual(reading.envelopes!.altitude.map((_, index) => TRAINING_ENTITY.tube(index)));
    expect(trainingFocusEntity(reading, stepS, "angle", sentenceColumnRuns(reading, "angle")[0])).toBeNull();
    // a heading word owns its judged rows and its fan, an altitude word its tube
    expect(trainingEnvelopeEntities(reading)).toHaveLength(2 * reading.envelopes!.heading.length + reading.envelopes!.altitude.length);
    expect(trainingEnvelopeEntities(reading)).toContain(TRAINING_ENTITY.fan(TRAINING_ENTITY.heading(0)));
  });

  it("an envelope of the labelled sentence needs the observed track's switch too; a closed-loop one only its own", () => {
    const labelled = trainingReadingOf(flight, stepS, null);
    const closed = trainingReadingOf(flight, stepS, 2);
    expect(trainingEnvelopeSwitches(labelled, "headingBands")).toEqual(["headingBands", "observed"]);
    expect(trainingEnvelopeSwitches(labelled, "vertical")).toEqual(["vertical", "observed"]);
    expect(trainingEnvelopeSwitches(closed, "headingBands")).toEqual(["headingBands"]);
    expect(trainingEnvelopeSwitches(closed, "vertical")).toEqual(["vertical"]);
  });

  it("gives the stretch of the judged track a word is in force", () => {
    const reading = trainingReadingOf(flight, stepS, 2);
    const stretch = trainingFocusStretch(reading.judged, reading.originS + 10, reading.originS + 20);
    expect(stretch).toHaveLength(6 * 3);
    expect(trainingFocusStretch(reading.judged, reading.originS + 10, reading.originS + 10)).toEqual([]);
    expect(trainingFocusStretch(reading.judged, 1e6, 2e6)).toEqual([]);
  });
});

describe("the envelopes of every stage's flown sentences (D135)", () => {
  it("a sentence of stage B and a round of stage C get their heading bands and tubes in 3D, on their own flown track", () => {
    const b = stageBSample();
    const c = stageCSample();
    const readings = [
      trainingReadingOf(trainingPriorFlightView(b, b.flights[0], 0), b.vocabulary.stepS, b.model.rowIntervalS),
      trainingReadingOf(trainingWindowFlightView(c, c.windows[0], c.windows[0].commanded[0], c.windows[0].rounds[c.windows[0].rounds.length - 1].round),
        c.vocabulary.stepS, c.model.rowIntervalS),
    ];
    for (const reading of readings) {
      expect(reading.loop).toBe("closed");
      expect(reading.envelopes!.heading.length).toBeGreaterThan(0);
      expect(trainingEnvelopeEntities(reading)).toHaveLength(2 * reading.envelopes!.heading.length + reading.envelopes!.altitude.length);
      const band = reading.envelopes!.heading.find((one) => one.stopRow > one.firstRow)!;
      expect(trainingBandGround(reading.judged, band).length).toBeGreaterThan(0);              // its judged rows on the ground
      expect(trainingBandFan(reading.judged, band).length).toBeGreaterThan(0);                 // and its fan
    }
  });
});

describe("a line on the ground never reads as a track in the air (frontend §3 item 6, D159)", () => {
  it("is dashed, at most 3 px wide and at 0.6 opacity; a line in the air stays solid and opaque", () => {
    const time = Cesium.JulianDate.now();
    for (const [line, width] of [[groundLine("g", "ground", [0, 0, 1, 1], "#7dd3fc"), GROUND_LINE_WIDTH],
      [groundLine("t", "trace", [0, 0, 1, 1], "#e2e8f0", true), 2]] as const) {
      const material = line.polyline!.material as Cesium.PolylineDashMaterialProperty;
      expect(material).toBeInstanceOf(Cesium.PolylineDashMaterialProperty);
      expect((material.color!.getValue(time) as Cesium.Color).alpha).toBeCloseTo(GROUND_LINE_ALPHA);
      expect(line.polyline!.width).toBe(width);
      expect(width).toBeLessThanOrEqual(3);
      expect(line.polyline!.clampToGround).toBe(true);
    }
    expect(GROUND_LINE_ALPHA).toBe(0.6);
    const air = airLine("a", "air", [], "#14b8a6", 3);
    expect((air.polyline!.material as Cesium.Color).alpha).toBe(1);
  });
});

describe("each kind of sentence has its colour (frontend §3 item 11, D159)", () => {
  it("the closed loop teal, the base's sample and a campaign's start from the base magenta, a post-trained round (or a start from one) yellow-green", () => {
    const b = stageBSample();
    const c = stageCSample();
    expect(flownSentenceKind(flight)).toBe("closedLoop");
    expect(flownSentenceKind(trainingPriorFlightView(b, b.flights[0], 0))).toBe("base");
    expect(flownSentenceKind(trainingPriorFlightView(b, b.flights[0], "closedLoop"))).toBe("closedLoop");
    expect(flownSentenceKind(trainingWindowFlightView(c, c.windows[0], c.windows[0].commanded[0], "start"))).toBe("base");
    expect(roundKind(3, null)).toBe("postTrained");
    // a campaign that starts from another campaign's round (D162): its start is a post-trained model
    const d = stageCSampleFromRound();
    expect(roundKind("start", d.model.start)).toBe("postTrained");
    expect(flownSentenceKind(trainingWindowFlightView(d, d.windows[0], d.windows[0].commanded[0], "start"))).toBe("postTrained");
    expect(TRAINING_SENTENCE_COLOR).toEqual({
      observed: "#e2e8f0", closedLoop: "#14b8a6", base: "#d946ef", postTrained: "#a3e635" });
    // sample 0 is the base family's first colour, sample 1 its second (each sentence its own colour in its kind's family)
    expect(flownSentenceColour(trainingPriorSelectionOf(b, trainingPriorFlightView(b, b.flights[0], 0)), b.model.rowIntervalS)).toBe("#d946ef");
    expect(flownSentenceColour(trainingPriorSelectionOf(b, trainingPriorFlightView(b, b.flights[0], 1)), b.model.rowIntervalS)).toBe("#f9a8d4");
  });

  it("a landed outcome is the pass green, any other the failure red: teal means only the closed loop (D160 (12))", () => {
    expect(trainingOutcomeColour("landed")).toBe(TRAINING_DECISION_PASS_COLOR);
    expect(trainingOutcomeColour("landed")).not.toBe(TRAINING_SENTENCE_COLOR.closedLoop);
    for (const outcome of ["timeout", "ground_contact", "lost_separation"] as const) {
      expect(trainingOutcomeColour(outcome)).toBe(TRAINING_FAILURE_COLOR);
    }
  });
});

describe("a label switch", () => {
  it("shows or hides the labels of the entities drawn, and passes over an id not drawn or with no label", () => {
    const entities = new Cesium.EntityCollection();
    const viewer = { entities, scene: { requestRender: vi.fn() } } as unknown as Cesium.Viewer;
    entities.add({ id: "with-label", position: Cesium.Cartesian3.fromDegrees(0, 0), label: { text: "AAL1" } });
    entities.add({ id: "no-label", position: Cesium.Cartesian3.fromDegrees(0, 0), point: { pixelSize: 4 } });
    const shown = () => entities.getById("with-label")!.label!.show!.getValue(Cesium.JulianDate.now());
    showLabels(viewer, ["with-label", "no-label", "absent"], false);
    expect(shown()).toBe(false);
    expect(entities.getById("no-label")!.label).toBeUndefined();
    showLabels(viewer, ["with-label"], true);
    expect(shown()).toBe(true);
    expect(viewer.scene.requestRender).toHaveBeenCalledTimes(2);
  });
});

describe("a procedure point in its chart symbol (AV61)", () => {
  const at = Cesium.Cartesian3.fromDegrees(-78.79, 35.88, 120);

  it("a threshold bar turns clockwise from the local north by its course; an upright symbol has no axis; no text, no label", () => {
    const bar = new Cesium.Entity(fixMarker("bar", "threshold", at, "threshold", "#ffffff", 22, { text: "23L" }, 90));
    expect(value<number>(bar.billboard!.rotation)).toBeCloseTo(-Math.PI / 2, 12);
    const north = Cesium.Matrix4.getColumn(Cesium.Transforms.eastNorthUpToFixedFrame(at), 1, new Cesium.Cartesian4());
    const axis = value<Cesium.Cartesian3>(bar.billboard!.alignedAxis);
    expect(Cesium.Cartesian3.equalsEpsilon(axis, localNorth(at), 1e-12)).toBe(true);
    expect(Cesium.Cartesian3.dot(axis, new Cesium.Cartesian3(north.x, north.y, north.z))).toBeCloseTo(1, 12);
    expect(value<string>(bar.label!.text)).toBe("23L");
    expect(value<string>(bar.billboard!.image)).toBe(chartSymbolImage("threshold", "#ffffff"));

    const faf = new Cesium.Entity(fixMarker("faf", "FAF", at, "faf", "#fbbf24", 18));
    expect(faf.billboard!.alignedAxis).toBeUndefined();
    expect(faf.billboard!.rotation).toBeUndefined();
    expect(faf.label).toBeUndefined();
    expect(faf.point).toBeUndefined();
  });

  it("drawProcedureLimits: the FAF cross and the DA star of every candidate runway, their text on the switch, one runway designated", () => {
    // the fixture's one candidate, and it again as another runway
    const [candidate] = stageBSample().procedure;
    const procedure = [candidate, { ...candidate, index: candidate.index + 1 }];
    const entities = new Cesium.EntityCollection();
    const viewer = { entities, scene: { requestRender: () => undefined } } as unknown as Cesium.Viewer;
    const limits = drawProcedureLimits(viewer, procedure);
    const points = entities.values.filter((entity) => entity.billboard !== undefined);
    expect(points.length).toBe(2 * procedure.length);
    expect(points.map((entity) => value<string>(entity.billboard!.image))).toEqual(procedure.flatMap(() => [
      chartSymbolImage("waypoint", PROCEDURE_POINT_COLOR), chartSymbolImage("faf", PROCEDURE_POINT_COLOR)]));
    expect(points.every((entity) => entity.point === undefined)).toBe(true);
    for (const shown of [false, true, false]) {
      limits.showText(shown);
      expect(points.every((entity) => value<boolean>(entity.label!.show) === shown)).toBe(true);
    }
    // the designated runway's floor is the more opaque and its region's line the thicker; nothing is built again
    const before = [...entities.values];
    const alphaOf = (index: number) =>
      (entities.getById(`training-procedure-floor-${index}-0`)!.polygon!.material.getValue(Cesium.JulianDate.now()) as { color: Cesium.Color }).color.alpha;
    const widthOf = (index: number) => value<number>(entities.getById(`training-procedure-region-${index}`)!.polyline!.width);
    const [a, b] = [procedure[0].index, procedure[1].index];
    for (const [mine, other] of [[a, b], [b, a]]) {
      limits.designate(mine);
      expect(alphaOf(mine)).toBeCloseTo(PROCEDURE_FLOOR_ALPHA.mine);
      expect(alphaOf(other)).toBeCloseTo(PROCEDURE_FLOOR_ALPHA.other);
      expect(widthOf(mine)).toBeGreaterThan(widthOf(other));
    }
    expect(entities.values).toEqual(before);
    // each OCS floor is a surface, its edges the region's, at the floor's height (the user, 2026-11-22)
    const floors = entities.values.filter((entity) => entity.id.startsWith("training-procedure-floor-"));
    expect(floors.length).toBe(procedure.reduce((sum, limit) => sum + limit.floorRows.length - 1, 0));
    expect(floors.every((entity) => entity.polyline === undefined && value<boolean>(entity.polygon!.perPositionHeight))).toBe(true);
    const [limit] = procedure;
    const strips = floorStrips(limit);
    const { region, ocsFloor } = limit;
    const lastPoint = region.lat.length - 2;                  // the left edge at the threshold (the ring's last is its first)
    expect(strips[0].slice(0, 3)).toEqual([region.lon[0], region.lat[0], ocsFloor.heightHaeM[0]]);
    expect(strips[0].slice(9)).toEqual([region.lon[lastPoint], region.lat[lastPoint], ocsFloor.heightHaeM[0]]);
    const fafPoint = limit.floorRows.length - 1;
    const top = ocsFloor.heightHaeM[ocsFloor.heightHaeM.length - 1];
    expect(strips[strips.length - 1].slice(3, 9)).toEqual([region.lon[fafPoint], region.lat[fafPoint], top,
      region.lon[fafPoint + 1], region.lat[fafPoint + 1], top]);
  });
});

describe("a loss of separation", () => {
  it("is a dashed line between two rings, no filled point; thinner and fainter when no commanded aircraft answers for it", () => {
    const { flight } = stageDSelection(stageDSample(), 0, 0);
    const origin = trainingWindowOriginOf(flight)!;
    const [answered] = origin.end.losses;
    origin.end.losses.splice(0, origin.end.losses.length, answered, { ...answered, answering: [] });
    expect(answered.answering.length).toBeGreaterThan(0);
    const entities = new Cesium.EntityCollection();
    drawLosses({ entities } as unknown as Cesium.Viewer, origin, false);
    const lines = entities.values.filter((entity) => entity.polyline !== undefined);
    expect(lines.length).toBe(2);
    const materials = lines.map((line) => line.polyline!.material as Cesium.PolylineDashMaterialProperty);
    expect(materials.every((material) => material instanceof Cesium.PolylineDashMaterialProperty)).toBe(true);
    const [strong, faint] = materials.map((material) => value<Cesium.Color>(material.color).alpha);
    expect(faint).toBeLessThan(strong);
    expect(value<number>(lines[1].polyline!.width)).toBeLessThan(value<number>(lines[0].polyline!.width));
    expect(entities.values.filter((entity) => entity.point !== undefined)).toEqual([]);
    const rings = entities.values.filter((entity) => entity.billboard !== undefined);
    expect(rings.map((ring) => value<string>(ring.billboard!.image))).toEqual(Array(4).fill(chartSymbolImage("loss", TRAINING_FAILURE_COLOR)));
    // the hole is just a 9 px point with its outline
    expect(value<number>(rings[0].billboard!.width) * LOSS_HOLE).toBeCloseTo(13, 6);
  });
});

describe("a line coloured point by point", () => {
  it("is one line a run of one colour, each run ending on the next run's first point, so the line has no gap", () => {
    const positions = [0, 1, 2, 3, 4, 5, 6].map((k) => new Cesium.Cartesian3(k, 0, 0));
    const runs = airLineRuns("track", "the track", positions, ["#000000", "#000000", "#ffffff", "#ffffff", "#000000", "#000000", "#000000"], 3);
    expect(runs.map((run) => run.id)).toEqual(["track-0", "track-1", "track-2"]);
    expect(runs.map((run) => (run.polyline!.positions as Cesium.Cartesian3[]).map((point) => point.x)))
      .toEqual([[0, 1, 2], [2, 3, 4], [4, 5, 6]]);
    expect(runs.map((run) => (run.polyline!.material as Cesium.Color).toCssHexString())).toEqual(["#000000", "#ffffff", "#000000"]);
    expect(airLineRuns("one", "one colour", positions, positions.map(() => "#000000"), 3).map((run) => run.id)).toEqual(["one-0"]);
    expect(() => airLineRuns("bad", "bad", positions, ["#000000"], 3)).toThrow(/1 colours for 7 positions/);
  });
});
