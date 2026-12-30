/**
 * drawnTracks.ts
 * --------------
 * Many aircraft on their tracks, drawn through the viewer's one pose (`data/aircraftPose.ts`, `utils/trackSampling.ts`)
 * at the cost of few (the user, 2026-11-03: every track drawn by our own lookup; the Evaluation scenes of many aircraft
 * keep their frame rate). One layer holds, for every track:
 *
 *   • its whole track as one STATIC line, made once (and again at a change of width, `setLineWidth`): a 1 px line a GL line (`SimplePolylineGeometry`) in ONE `Primitive`
 *     of the layer, a wider one in one `PolylineCollection`. A collection's polyline costs its shader on ~4 vertices a
 *     point every frame, shown or not, whatever its width (KRDU Evaluation, 1000 tracks, 494,045 points: 43 ms a frame
 *     at 2 px, 1 px or hidden, 10 ms without the collection, 2026-11-04); a GL line is one vertex a point;
 *   • its aircraft as a POINT (`scene/aircraftPoint.ts`) in one `PointPrimitiveCollection`, moved by ONE loop a frame over
 *     the layer (`scene.preUpdate`) — never a callback per entity for the points;
 *   • its ENTITY (the caller's): its position and orientation become callbacks on the same lookup, read only by what
 *     reads an entity — the camera following it, a label or model the caller gives it, a pick (the point and the line
 *     carry the entity as their ``id``). An entity with a shown model is drawn by the model, without its point.
 *
 * The layer draws an entity's track and aircraft itself: the entity's own path and point graphics (a CZML's) are removed.
 * The entity the camera follows gets an INVISIBLE point of its own: Cesium moves a following camera only while one of the
 * entity's graphics gives it a bounding sphere (`CesiumWidget._onTick`), and a point-drawn entity has none.
 * A point is drawn while its entity shows and is available, from its track's first point on, parked at its last; the
 * line while its entity shows and is available, cut to the entity's availability when the caller set one (a comparison's
 * neighbour clipped to the clock, a scene reference's flown span), as Cesium cut a path. A line may change its colour
 * once, at a time of its track (`TrackLine.after`: a commanded aircraft red from its loss of separation, the user
 * 2026-11-15): two lines, the second picked as a part (`LinePart`), never as the entity. Positions between two points are
 * linear in Earth-fixed coordinates, precomputed per point (between points 1–2 s apart the chord is within a millimetre
 * of the arc).
 */

import * as Cesium from "cesium";
import { drawnAt, poseAt, type AircraftTrack } from "../data/aircraftPose";
import { bracketAt, clampedBracket, lerpAt, type Bracket } from "../utils/trackSampling";
import { poseOrientation } from "../utils/aircraftOrientation";
import { pointGraphics } from "./aircraftPoint";

/** A track's line: its colour and width (px), and from ``after.fromS`` (s on the track's clock) on another colour. */
export interface TrackLine {
  css: string;
  widthPx: number;
  after?: { fromS: number; css: string };
}

/** What a line drawn after its track's change of colour is picked as: its entity's part, not the entity. */
export interface LinePart {
  entity: Cesium.Entity;
  part: "after";
}

/** One track to draw. */
export interface DrawnTrack {
  entity: Cesium.Entity;
  /** The clock origin of the track's times. */
  epoch: Cesium.JulianDate;
  track: AircraftTrack;
  /** The point's colour and size (px); null: no point (a forecast's input window). */
  point: { css: string; px: number } | null;
  /** The line; null: no line. */
  line: TrackLine | null;
}

/** A drawn layer, removed whole. */
export interface TrackDrawing {
  /** Draws every line again ``px`` wide, or each its own track's width (null; the Evaluate panel's "Thick tracks");
   *  points and entities are kept. */
  setLineWidth(px: number | null): void;
  destroy(): void;
}

function lineMaterial(css: string): Cesium.Material {
  return Cesium.Material.fromType("Color", { color: Cesium.Color.fromCssColorString(css) });
}

interface Drawn {
  entity: Cesium.Entity;
  epoch: Cesium.JulianDate;
  tS: number[];
  x: Float64Array;
  y: Float64Array;
  z: Float64Array;
  point: Cesium.PointPrimitive | null;
  /** The line's parts and what each is picked as (empty: no line). */
  parts: { positions: Cesium.Cartesian3[]; css: string }[];
  ids: (Cesium.Entity | LinePart)[];
  /** The track's own line width (px). */
  widthPx: number;
  /** Shows or hides the track's line (null: no line), set by the lines' build. */
  showLine: ((show: boolean) => void) | null;
}

function placed(drawn: Pick<Drawn, "x" | "y" | "z">, at: Bracket, result: Cesium.Cartesian3): Cesium.Cartesian3 {
  return Cesium.Cartesian3.fromElements(lerpAt(drawn.x, at), lerpAt(drawn.y, at), lerpAt(drawn.z, at), result);
}

/**
 * The span of a track's line on its clock: within ``entity``'s availability (the whole track without one); null when the
 * two do not overlap.
 */
function lineSpan(entity: Cesium.Entity, epoch: Cesium.JulianDate, tS: number[]): [number, number] | null {
  const availability = entity.availability;
  let from = tS[0];
  let to = tS[tS.length - 1];
  if (availability !== undefined && availability.length > 0) {
    from = Math.max(from, Cesium.JulianDate.secondsDifference(availability.start, epoch));
    to = Math.min(to, Cesium.JulianDate.secondsDifference(availability.stop, epoch));
  }
  return from < to ? [from, to] : null;
}

/** The line of a track from ``from`` to ``to`` (s on its clock): its points between them, the ends placed on the track. */
function spanPositions(tS: number[], ecef: Pick<Drawn, "x" | "y" | "z">, from: number, to: number): Cesium.Cartesian3[] {
  const at = (t: number) => placed(ecef, clampedBracket(bracketAt(tS, t), tS.length), new Cesium.Cartesian3());
  const inner: Cesium.Cartesian3[] = [];
  tS.forEach((t, i) => { if (t > from && t < to) inner.push(new Cesium.Cartesian3(ecef.x[i], ecef.y[i], ecef.z[i])); });
  return [at(from), ...inner, at(to)];
}

/** The parts of a track's line, each its positions and colour: one, or two around its change of colour (`TrackLine`). */
export function lineParts(entity: Cesium.Entity, epoch: Cesium.JulianDate, tS: number[],
  ecef: { x: Float64Array; y: Float64Array; z: Float64Array }, line: TrackLine): { positions: Cesium.Cartesian3[]; css: string }[] {
  const span = lineSpan(entity, epoch, tS);
  if (span === null) return [];
  const [from, to] = span;
  const cut = line.after === undefined ? to : Math.min(Math.max(line.after.fromS, from), to);
  const parts = [];
  if (from < cut) parts.push({ positions: spanPositions(tS, ecef, from, cut), css: line.css });
  if (cut < to) parts.push({ positions: spanPositions(tS, ecef, cut, to), css: line.after!.css });
  return parts;
}


/** The colour a CZML (or the layer's colour contract, before it is drawn) put on ``entity``'s path. */
export function pathCss(entity: Cesium.Entity): string {
  const material = entity.path?.material;
  if (!(material instanceof Cesium.ColorMaterialProperty) || material.color === undefined) {
    throw new Error(`${entity.id}: its path has no colour`);
  }
  return (material.color.getValue(Cesium.JulianDate.now()) as Cesium.Color).toCssColorString();
}

/** Draws ``tracks`` in ``viewer``, shown while ``source`` shows; every line ``lineWidthPx`` wide, or each its own track's
 *  width (null; `TrackDrawing.setLineWidth`). */
export function drawTracks(viewer: Cesium.Viewer, source: Cesium.DataSource, tracks: DrawnTrack[],
  lineWidthPx: number | null = null): TrackDrawing {
  const points = viewer.scene.primitives.add(new Cesium.PointPrimitiveCollection()) as Cesium.PointPrimitiveCollection;
  const ours = new Set(tracks.map(({ entity }) => entity));
  let followed: Cesium.Entity | undefined;
  const drawn: Drawn[] = tracks.map(({ entity, epoch, track, point, line }) => {
    const positions = track.tS.map((_, i) => Cesium.Cartesian3.fromDegrees(track.lon[i], track.lat[i], track.altitudeHaeM[i]));
    const ecef = {
      x: Float64Array.from(positions, (p) => p.x), y: Float64Array.from(positions, (p) => p.y),
      z: Float64Array.from(positions, (p) => p.z),
    };
    const parts = line === null ? [] : lineParts(entity, epoch, track.tS, ecef, line);
    // the first part is picked as the entity, a part after the change of colour as its `LinePart`
    const ids: (Cesium.Entity | LinePart)[] = parts.map((_, k) => (k === 0 ? entity : { entity, part: "after" }));
    const one: Drawn = {
      entity, epoch, tS: track.tS, ...ecef,
      point: point === null ? null : points.add({ ...pointGraphics(point.css, point.px), show: false, id: entity }),
      parts, ids, widthPx: line?.widthPx ?? 1, showLine: null,
    };
    const at = (time: Cesium.JulianDate) => drawnAt(track.tS, Cesium.JulianDate.secondsDifference(time, epoch));
    entity.position = new Cesium.CallbackPositionProperty((time, result) => {
      const bracket = time === undefined ? null : at(time);
      return bracket === null ? undefined : placed(one, bracket, result ?? new Cesium.Cartesian3());
    }, false);
    entity.orientation = new Cesium.CallbackProperty((time) => {
      const pose = time === undefined ? null : poseAt(track, Cesium.JulianDate.secondsDifference(time, epoch));
      if (pose === null) return undefined;
      return poseOrientation(Cesium.Cartesian3.fromDegrees(pose.lon, pose.lat, pose.heightHaeM), pose);
    }, false);
    entity.path = undefined;
    entity.point = undefined;
    return one;
  });

  // Every line at its width (``override`` for all, else its own): 1 px a GL line in ONE `Primitive`, a wider one in one
  // `PolylineCollection` (see above)
  let thinLines: Cesium.Primitive | null = null;
  let lines: Cesium.PolylineCollection | null = null;
  const removeLines = () => {
    if (lines !== null) viewer.scene.primitives.remove(lines);
    if (thinLines !== null) viewer.scene.primitives.remove(thinLines);
    lines = null;
    thinLines = null;
  };
  const buildLines = (override: number | null) => {
    removeLines();
    const thin: Cesium.GeometryInstance[] = [];
    for (const one of drawn) {
      const { parts, ids } = one;
      const widthPx = override ?? one.widthPx;
      one.showLine = null;
      if (parts.length === 0) continue;
      if (widthPx === 1) {
        parts.forEach(({ positions, css }, k) => thin.push(new Cesium.GeometryInstance({
          geometry: new Cesium.SimplePolylineGeometry({ positions, arcType: Cesium.ArcType.NONE }),
          attributes: {
            color: Cesium.ColorGeometryInstanceAttribute.fromColor(Cesium.Color.fromCssColorString(css)),
            show: new Cesium.ShowGeometryInstanceAttribute(true),
          },
          id: ids[k],
        })));
        // an instance's attributes can be read once its primitive is built (its first render)
        let shown = true;
        let attributes: { show: Uint8Array }[] | undefined;
        one.showLine = (show) => {
          if (show === shown || thinLines === null || !thinLines.ready) return;
          attributes ??= ids.map((id) => thinLines!.getGeometryInstanceAttributes(id) as { show: Uint8Array });
          for (const each of attributes) each.show = Cesium.ShowGeometryInstanceAttribute.toValue(show, each.show);
          shown = show;
        };
      } else {
        // a line's own material: the collection destroys it with the line, so a material shared by two lines is
        // destroyed twice and the removal throws (seen 2026-11-04, a reload of Evaluation; sharing one a colour gained
        // 41 → 38 ms)
        lines ??= viewer.scene.primitives.add(new Cesium.PolylineCollection()) as Cesium.PolylineCollection;
        const collection = lines;
        const polylines = parts.map(({ positions, css }, k) =>
          collection.add({ positions, width: widthPx, material: lineMaterial(css), id: ids[k] }));
        one.showLine = (show) => { for (const each of polylines) if (each.show !== show) each.show = show; };
      }
    }
    if (thin.length > 0) {
      thinLines = viewer.scene.primitives.add(new Cesium.Primitive({
        geometryInstances: thin,
        appearance: new Cesium.PerInstanceColorAppearance({ flat: true, translucent: true }),
        asynchronous: false,
      })) as Cesium.Primitive;
    }
  };
  buildLines(lineWidthPx);

  const scratch = new Cesium.Cartesian3();
  const update = (_scene: Cesium.Scene, time: Cesium.JulianDate) => {
    const tracked = viewer.trackedEntity;
    if (tracked !== followed) {
      if (followed !== undefined) followed.point = undefined;
      followed = tracked !== undefined && ours.has(tracked) ? tracked : undefined;
      if (followed !== undefined) followed.point = new Cesium.PointGraphics({ pixelSize: 1, color: Cesium.Color.TRANSPARENT });
    }
    const shown = source.show;
    points.show = shown;
    if (lines !== null) lines.show = shown;
    if (thinLines !== null) thinLines.show = shown;
    if (!shown) return;
    for (const one of drawn) {
      const { entity, point, showLine } = one;
      const showing = entity.isShowing && entity.isAvailable(time);
      showLine?.(showing);
      if (point === null) continue;
      const modelled = entity.model !== undefined && entity.model.show?.getValue(time) !== false;
      const at = showing && !modelled
        ? drawnAt(one.tS, Cesium.JulianDate.secondsDifference(time, one.epoch)) : null;
      if (at === null) {
        if (point.show) point.show = false;
        continue;
      }
      point.position = placed(one, at, scratch);
      if (!point.show) point.show = true;
    }
  };
  viewer.scene.preUpdate.addEventListener(update);

  let destroyed = false;
  return {
    setLineWidth(px) {
      if (destroyed || viewer.isDestroyed()) return;   // a removed layer stays removed
      buildLines(px);
    },
    destroy() {
      destroyed = true;
      if (followed !== undefined) followed.point = undefined;
      if (viewer.isDestroyed()) return;          // the viewer took its scene, the primitives and the loop with it
      viewer.scene.preUpdate.removeEventListener(update);
      viewer.scene.primitives.remove(points);
      removeLines();
    },
  };
}
