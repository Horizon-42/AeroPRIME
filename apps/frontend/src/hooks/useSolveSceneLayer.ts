/**
 * useSolveSceneLayer.ts
 * ---------------------
 * The Solve task's two-tier scene on the globe (design `docs/apps/frontend/38-solve-view.md` §4):
 *
 *   • editing (no answer): each aircraft the mode flies at its edited start — the 3D model in its heading and path
 *     angle (in mode multiOne, the others of the scene, flying their records, a point), its observed rows moved with it,
 *     its callsign; the recorded traffic faint pink (not in mode single). While
 *     the editor is open (``editing``, `SolveEditor`), the selected aircraft has handles on the ground: a dot under it
 *     (drag: where it starts) and, in free editing, an arrow tip (drag: its heading); with it closed nothing drags. In the trained range the dot moves on an arc about the airport reference — a turn
 *     within the trained range turns the heading with it — and the arc is drawn.
 *   • an answer: every aircraft flown, on the viewer's clock in real UTC: its track (the observed rows dimmer), the 3D
 *     model moving along it in the attitude the backend computed (`SolveFlown.attitude`: bank included), its landing, a
 *     loss of separation marked red; the recorded traffic in pink, each recorded aircraft a moving point (no one
 *     controls it: `scene/aircraftPoint.ts`).
 *
 * A click on an aircraft selects it. The camera frames a scene when it is first shown, and an answer when it arrives.
 */

import * as Cesium from "cesium";
import { useEffect, useRef } from "react";
import { useApp } from "../context/AppContext";
import {
  compassBearingDeg,
  NO_TRAINED_EDIT,
  editInTrainedRange,
  editedStart,
  editsForMode,
  freeEditOf,
  horizontalOf,
  latLonOf,
  moveOf,
  movedRows,
  sceneHaeMinusMslM,
  solveColorOf,
  takesHere,
  turnedClockwise,
  wrap180,
  type SolveAircraft,
  type SolveAnswer,
  type SolveEdit,
  type SolveFlown,
  type SolveMode,
  type SolveScene,
  type SolveTrack,
} from "../data/solve";
import { AIRCRAFT_MODEL_URI, aircraftOrientation, poseOrientation } from "../utils/aircraftOrientation";
import { drawnAt, poseAt, poseOf, type AircraftPose, type AircraftTrack } from "../data/aircraftPose";
import { trafficPoint } from "../scene/aircraftPoint";
import { bracketAt, clampedBracket, lerpAt } from "../utils/trackSampling";
import { addDataSourceUntilRemoved } from "../utils/cesiumDataSource";
import { frameTrajectoryCamera } from "../utils/frameTrajectoryCamera";
import { coveredInsets } from "../utils/globeCover";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { COMPARISON_TRAFFIC_COLOR } from "../utils/trajectoryRenderModel";
import { TRAINING_FAILURE_COLOR } from "../utils/trainingWordColors";
import { pickPilotPlacementPosition } from "./usePilotInitialPlacement";

const EDIT_SOURCE = "solve-edit";
const RESULT_SOURCE = "solve-result";
/** The heading arrow's length on the ground. */
const ARROW_M = 3000;
const HANDLE_COLOR = "#facc15";
const AIRCRAFT_ID = "solve-aircraft:";
const HANDLE_ID = "solve-handle:";
const TIP_ID = "solve-tip:";
/** Starts closer than this stack their labels. */
const LABEL_NEAR_M = 4000;

export interface SolveSceneLayerParams {
  enabled: boolean;
  scene: SolveScene | null;
  shown: SolveAircraft[];
  showTraffic: boolean;
  mode: SolveMode;
  controlled: string | null;
  /** Every edit made; the globe draws what the mode sends of them (`editsForMode`). */
  edits: Record<string, SolveEdit>;
  free: boolean;
  selected: string | null;
  /** The editor is open: the selected aircraft's handles are drawn and drag. */
  editing: boolean;
  /** Label text on the globe (callsigns, landings, losses); points and models stay. */
  showLabels: boolean;
  answer: SolveAnswer | null;
  onSelect: (key: string) => void;
  onEdit: (key: string, edit: SolveEdit) => void;
}

const colour = (css: string, alpha = 1) => Cesium.Color.fromCssColorString(css).withAlpha(alpha);
const utcDate = (utcS: number) => Cesium.JulianDate.fromDate(new Date(utcS * 1000));

export function useSolveSceneLayer(params: SolveSceneLayerParams): void {
  const { viewer, autoReplay } = useApp();
  const latest = useRef(params);
  latest.current = params;
  // read when an answer is put on the clock; the bottom bar sets the clock's range at a later switch
  const replay = useRef(autoReplay);
  replay.current = autoReplay;
  // the scene framed last, and whether the editor was open at the last redraw: the camera frames a new scene, and the
  // scene again when the editor opens (into the area the editor leaves free)
  const framed = useRef<{ anchor: string | null; editing: boolean }>({ anchor: null, editing: false });
  // the editing layer: ONE source while the layer is on; its aircraft are updated in place (a model is loaded once, then
  // moved), the other entities drawn again at each change
  const editSource = useRef<Cesium.CustomDataSource | null>(null);

  const { enabled, scene, shown, showTraffic, mode, controlled, edits, free, selected, editing, showLabels, answer } = params;
  // read per frame by the answer's labels: a switch shows or hides them without a redraw (the clock stays)
  const labels = useRef(showLabels);
  labels.current = showLabels;

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || !enabled) return undefined;
    const source = new Cesium.CustomDataSource(EDIT_SOURCE);
    editSource.current = source;
    const remove = addDataSourceUntilRemoved(viewer, source);
    return () => {
      editSource.current = null;
      remove();
    };
  }, [viewer, enabled]);

  // ── editing: what the mode sends is what is drawn ──
  useEffect(() => {
    const source = editSource.current;
    if (source === null) return;
    // one change event for the whole redraw: an entity with an id (an aircraft, a handle) drawn again is updated in place,
    // then every entity not drawn this time is removed — an id is never removed and added again in the batch, which
    // Cesium's collection would report as no change at all (its visualisers would keep drawing the old entity)
    source.entities.suspendEvents();
    try {
      const before = [...source.entities.values];
      const placed = new Set<Cesium.Entity>();
      const place = (options: Cesium.Entity.ConstructorOptions) => { placed.add(placeEntity(source, options)); };
      if (isCesiumViewerUsable(viewer) && scene !== null && answer === null && controlled !== null) {
        const frame = framed.current.anchor !== scene.anchor || (editing && !framed.current.editing);
        drawEditing(viewer, place, scene, shown, showTraffic, mode, controlled, edits, free, selected, editing, showLabels,
          frame);
        if (frame) framed.current.anchor = scene.anchor;
      }
      // an editor open over an answer has framed nothing yet: the first redraw of the scene under it frames
      framed.current.editing = editing && answer === null;
      for (const entity of before) if (!placed.has(entity)) source.entities.remove(entity);
    } finally {
      source.entities.resumeEvents();
    }
  }, [viewer, enabled, scene, shown, showTraffic, mode, controlled, edits, free, selected, editing, showLabels, answer]);

  // ── the handles: click to select, drag to edit ──
  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || !enabled || scene === null || answer !== null) return;
    const { scene: cesiumScene } = viewer;
    const controller = cesiumScene.screenSpaceCameraController;
    const handler = new Cesium.ScreenSpaceEventHandler(cesiumScene.canvas);
    let dragging: { kind: "handle" | "tip"; key: string } | null = null;

    const idOf = (position: Cesium.Cartesian2): string | null => {
      const picked = cesiumScene.pick(position) as { id?: Cesium.Entity } | undefined;
      return typeof picked?.id?.id === "string" ? picked.id.id : null;
    };
    const release = () => {
      dragging = null;
      controller.enableInputs = true;
    };

    handler.setInputAction((event: { position: Cesium.Cartesian2 }) => {
      const id = idOf(event.position);
      if (id === null) return;
      if (id.startsWith(HANDLE_ID) || id.startsWith(TIP_ID)) {
        dragging = { kind: id.startsWith(HANDLE_ID) ? "handle" : "tip", key: id.slice(id.indexOf(":") + 1) };
        controller.enableInputs = false;
      } else if (id.startsWith(AIRCRAFT_ID)) {
        latest.current.onSelect(id.slice(AIRCRAFT_ID.length));
      }
    }, Cesium.ScreenSpaceEventType.LEFT_DOWN);

    handler.setInputAction((movement: { endPosition: Cesium.Cartesian2 }) => {
      if (dragging === null) return;
      const ground = pickPilotPlacementPosition(viewer, movement.endPosition);
      const current = latest.current;
      const aircraft = current.scene?.aircraft.find((a) => a.key === dragging?.key);
      if (!ground || !aircraft || current.scene === null || !takesHere(aircraft, current.mode, current.controlled).start) return;
      const { reference, trainedRange } = current.scene;
      const edit = current.edits[aircraft.key] ?? NO_TRAINED_EDIT;
      if (dragging.kind === "tip") {
        const free = freeEditOf(aircraft.start, edit, reference);
        const [e0, n0] = horizontalOf(free.latDeg, free.lonDeg, reference);
        const [e1, n1] = horizontalOf(ground.lat, ground.lon, reference);
        current.onEdit(aircraft.key, { ...free, headingDeg: Math.round(compassBearingDeg(e1 - e0, n1 - n0) * 10) / 10 });
      } else if (current.free) {
        current.onEdit(aircraft.key, { ...freeEditOf(aircraft.start, edit, reference),
          latDeg: Math.round(ground.lat * 1e6) / 1e6, lonDeg: Math.round(ground.lon * 1e6) / 1e6 });
      } else if (edit.kind === "trained") {
        const [e0, n0] = horizontalOf(aircraft.start.latDeg, aircraft.start.lonDeg, reference);
        const [e1, n1] = horizontalOf(ground.lat, ground.lon, reference);
        const turn = wrap180(compassBearingDeg(e1, n1) - compassBearingDeg(e0, n0));
        const bounded = Math.max(-trainedRange.turnDeg, Math.min(trainedRange.turnDeg, turn));
        current.onEdit(aircraft.key, { ...edit, turnDeg: Math.round(bounded * 10) / 10 });
      }
    }, Cesium.ScreenSpaceEventType.MOUSE_MOVE);

    handler.setInputAction(release, Cesium.ScreenSpaceEventType.LEFT_UP);
    return () => {
      handler.destroy();
      if (isCesiumViewerUsable(viewer)) controller.enableInputs = true;
    };
  }, [viewer, enabled, scene, answer]);

  // ── an answer, on the clock ──
  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || !enabled || scene === null || answer === null) return;
    const source = new Cesium.CustomDataSource(RESULT_SOURCE);
    const offset = sceneHaeMinusMslM(scene);
    const byKey = new Map(answer.aircraft.map((a) => [a.key, a]));
    let first = Number.POSITIVE_INFINITY;
    let last = Number.NEGATIVE_INFINITY;
    const extent: Array<{ lon: number; lat: number; altM: number }> = [];
    const tracks = new Map(answer.aircraft.map((flown) => [flown.key, flownTrack(flown, offset)]));
    // a landing's label stacks under those of earlier landings within LABEL_NEAR_M (one threshold, or parallel runways)
    const slotOf = new Map<string, number>();
    const landed: Cesium.Cartesian3[] = [];
    const landings = answer.aircraft.flatMap((flown) => flown.landing ? [{ key: flown.key, utc: flown.landing.utc }] : []);
    for (const { key, utc } of landings.sort((a, b) => a.utc - b.utc)) {
      const at = positionAt(tracks.get(key)!, utc);
      slotOf.set(key, landed.filter((other) => Cesium.Cartesian3.distance(other, at) < LABEL_NEAR_M).length);
      landed.push(at);
    }
    for (const flown of answer.aircraft) {
      const css = solveColorOf(scene, flown.key);
      const failed = flown.outcome !== "landed";
      first = Math.min(first, flown.times[0]);
      last = Math.max(last, flown.times[flown.times.length - 1]);
      const track = tracks.get(flown.key)!;
      const positions = flown.times.map((_, i) => Cesium.Cartesian3.fromDegrees(flown.lonDeg[i], flown.latDeg[i], flown.heightMslM[i] + offset));
      flown.times.forEach((_, i) => { if (i % 10 === 0) extent.push({ lon: flown.lonDeg[i], lat: flown.latDeg[i], altM: flown.heightMslM[i] }); });
      const startRow = Math.max(0, flown.times.findIndex((t) => t >= flown.startUtc));
      source.entities.add({ polyline: { positions: positions.slice(0, startRow + 1), width: 2, material: colour(css, 0.4) } });
      source.entities.add({ polyline: { positions: positions.slice(startRow), width: 3, material: colour(css, 0.95) } });
      // from its landing a landed aircraft is named by its landing label
      addMovingAircraft(source, `${AIRCRAFT_ID}${flown.key}`, track, css, flown.callsign, failed ? TRAINING_FAILURE_COLOR : css,
        flown.landing?.utc ?? null, labels);
      if (flown.landing) {
        const at = positionAt(track, flown.landing.utc);
        const landedAt = utcDate(flown.landing.utc);
        source.entities.add({
          position: at,
          point: { pixelSize: 9, color: colour(css), outlineColor: colour("#0b1220"), outlineWidth: 2, disableDepthTestDistance: Number.POSITIVE_INFINITY },
          label: {
            text: `${flown.callsign} · ${flown.landing.runway}`, font: "11px Inter, sans-serif", fillColor: colour(css),
            showBackground: true, backgroundColor: colour("#0b1220", 0.72),
            pixelOffset: new Cesium.Cartesian2(0, 18 + 16 * slotOf.get(flown.key)!),
            disableDepthTestDistance: Number.POSITIVE_INFINITY,
            // said once it has landed
            show: labelShown(labels, (time) => Cesium.JulianDate.greaterThanOrEquals(time, landedAt)),
          },
        });
      }
      if (flown.loss) {
        const at = positionAt(track, flown.loss.utc);
        const other = flown.loss.other === null ? null : byKey.get(flown.loss.other)?.callsign
          ?? answer.recorded.find((t) => t.key === flown.loss?.other)?.callsign ?? flown.loss.other;
        source.entities.add({
          position: at,
          point: { pixelSize: 13, color: colour(TRAINING_FAILURE_COLOR), outlineColor: colour("#ffffff"), outlineWidth: 2, disableDepthTestDistance: Number.POSITIVE_INFINITY },
          label: {
            text: `Lost separation${other ? ` with ${other}` : ""}`, font: "11px Inter, sans-serif",
            fillColor: colour(TRAINING_FAILURE_COLOR), showBackground: true, backgroundColor: colour("#0b1220", 0.8),
            pixelOffset: new Cesium.Cartesian2(0, -22), disableDepthTestDistance: Number.POSITIVE_INFINITY,
            show: labelShown(labels),
          },
        });
      }
    }
    for (const track of answer.recorded) {
      source.entities.add(trafficLine(track, offset));
      addMovingPoint(source, `solve-traffic:${track.key}`, track, offset, labels);
    }
    const remove = addDataSourceUntilRemoved(viewer, source);
    const clock = viewer.clock;
    clock.startTime = utcDate(first);
    clock.stopTime = utcDate(last);
    clock.currentTime = utcDate(first);
    clock.clockRange = replay.current ? Cesium.ClockRange.LOOP_STOP : Cesium.ClockRange.CLAMPED;
    clock.shouldAnimate = false;
    if (clock.multiplier < 1) clock.multiplier = 10;
    viewer.timeline?.zoomTo(clock.startTime, clock.stopTime);
    frameTrajectoryCamera(viewer, extent, { margin: 1.15, insets: coveredInsets(viewer.scene.canvas) });
    return () => {
      remove();
      if (isCesiumViewerUsable(viewer)) viewer.clock.shouldAnimate = false;
    };
  }, [viewer, enabled, scene, answer]);
}

/** The editing layer's entities, each given to ``place``. */
function drawEditing(
  viewer: Cesium.Viewer, place: (options: Cesium.Entity.ConstructorOptions) => void, scene: SolveScene, shown: SolveAircraft[], showTraffic: boolean,
  mode: SolveMode, controlled: string, edits: Record<string, SolveEdit>, free: boolean, selected: string | null,
  editing: boolean, showLabels: boolean, frame: boolean,
): void {
  const sent = editsForMode(mode, scene, controlled, edits);
  const offset = sceneHaeMinusMslM(scene);
  const { reference, trainedRange } = scene;
  const placed: Array<[number, number]> = [];
  for (const aircraft of shown) {
    const edit = sent[aircraft.key] ?? NO_TRAINED_EDIT;
    const start = editedStart(aircraft.start, edit, reference);
    const rows = movedRows(aircraft.observed, moveOf(aircraft.start, edit, reference), reference);
    const css = solveColorOf(scene, aircraft.key);
    const at = Cesium.Cartesian3.fromDegrees(start.lonDeg, start.latDeg, start.heightMslM + offset);
    const isSelected = aircraft.key === selected;
    const outside = !editInTrainedRange(aircraft.start, edit, reference, trainedRange);
    // starts within LABEL_NEAR_M of an earlier one stack their labels upward, so each stays readable
    const [pe, pn] = horizontalOf(start.latDeg, start.lonDeg, reference);
    const stacked = placed.filter(([e, n]) => Math.hypot(e - pe, n - pn) < LABEL_NEAR_M).length;
    placed.push([pe, pn]);
    const entry = aircraft.entryOffsetS + edit.entryShiftS;
    const model: Cesium.ModelGraphics.ConstructorOptions = {
      uri: AIRCRAFT_MODEL_URI, scale: 3.0, minimumPixelSize: isSelected ? 60 : 44, maximumScale: 20_000,
      color: colour(css), colorBlendMode: Cesium.ColorBlendMode.MIX, colorBlendAmount: 0.45,
      silhouetteColor: colour(isSelected ? "#ffffff" : css, isSelected ? 1 : 0.6),
      silhouetteSize: isSelected ? 2 : 1,
    };
    const label: Cesium.LabelGraphics.ConstructorOptions = {
      text: `${aircraft.callsign} ${entry > 0 ? "+" : ""}${Math.round(entry)} s${outside ? " · outside trained range" : ""}`,
      font: "12px Inter, sans-serif", fillColor: colour(outside ? "#fde68a" : css), showBackground: true,
      backgroundColor: colour("#0b1220", 0.72), pixelOffset: new Cesium.Cartesian2(0, -34 - 18 * stacked),
      disableDepthTestDistance: Number.POSITIVE_INFINITY, show: showLabels,
    };
    // an aircraft the mode does not command flies its record: a point (`scene/aircraftPoint.ts`); the same entity
    // turns from one to the other when the mode changes, so the other's graphics are cleared
    if (mode === "multiAll" || aircraft.key === controlled) {
      const orientation = aircraftOrientation(at, start.headingDeg, start.pathAngleDeg, 0);
      place({ id: `${AIRCRAFT_ID}${aircraft.key}`, position: at, orientation, model, point: undefined, label });
    } else {
      place({ id: `${AIRCRAFT_ID}${aircraft.key}`, position: at, orientation: undefined, model: undefined,
        point: trafficPoint(css), label });
    }
    place({
      polyline: {
        positions: rows.latDeg.map((lat, i) => Cesium.Cartesian3.fromDegrees(rows.lonDeg[i], lat, rows.heightMslM[i] + offset)),
        width: 2, material: colour(css, 0.55),
      },
    });
    if (!isSelected || !editing || !takesHere(aircraft, mode, controlled).start) continue;
    // the handles: the dot on the ground under its start, the line up to it, the heading arrow
    const ground = Cesium.Cartesian3.fromDegrees(start.lonDeg, start.latDeg);
    place({
      id: `${HANDLE_ID}${aircraft.key}`,
      position: ground,
      point: {
        pixelSize: 16, color: colour(HANDLE_COLOR), outlineColor: colour("#0b1220"), outlineWidth: 2,
        heightReference: Cesium.HeightReference.CLAMP_TO_GROUND, disableDepthTestDistance: Number.POSITIVE_INFINITY,
      },
    });
    place({
      polyline: {
        positions: [Cesium.Cartesian3.fromDegrees(start.lonDeg, start.latDeg, 0), at], width: 1,
        material: new Cesium.PolylineDashMaterialProperty({ color: colour(HANDLE_COLOR, 0.7) }),
      },
    });
    const [e, n] = horizontalOf(start.latDeg, start.lonDeg, reference);
    const heading = start.headingDeg * Math.PI / 180;
    const [tipLat, tipLon] = latLonOf(e + ARROW_M * Math.sin(heading), n + ARROW_M * Math.cos(heading), reference);
    place({
      polyline: {
        positions: Cesium.Cartesian3.fromDegreesArray([start.lonDeg, start.latDeg, tipLon, tipLat]),
        clampToGround: true, width: 4,
        material: new Cesium.PolylineArrowMaterialProperty(colour(HANDLE_COLOR, free ? 1 : 0.6)),
      },
    });
    if (free) {
      place({
        id: `${TIP_ID}${aircraft.key}`,
        position: Cesium.Cartesian3.fromDegrees(tipLon, tipLat),
        point: {
          pixelSize: 12, color: colour("#0b1220"), outlineColor: colour(HANDLE_COLOR), outlineWidth: 3,
          heightReference: Cesium.HeightReference.CLAMP_TO_GROUND, disableDepthTestDistance: Number.POSITIVE_INFINITY,
        },
      });
    } else {
      // the trained range: the arc the start moves on, about the airport reference
      const [e0, n0] = horizontalOf(aircraft.start.latDeg, aircraft.start.lonDeg, reference);
      const arc: number[] = [];
      for (let k = 0; k <= 48; k += 1) {
        const turn = -trainedRange.turnDeg + (2 * trainedRange.turnDeg * k) / 48;
        const [te, tn] = turnedClockwise(e0, n0, turn);
        const [lat, lon] = latLonOf(te, tn, reference);
        arc.push(lon, lat);
      }
      place({
        polyline: {
          positions: Cesium.Cartesian3.fromDegreesArray(arc), clampToGround: true, width: 3,
          material: new Cesium.PolylineDashMaterialProperty({ color: colour(HANDLE_COLOR, 0.8), dashLength: 12 }),
        },
      });
    }
  }
  if (showTraffic) for (const track of scene.recorded) place(trafficLine(track, offset));
  if (frame) {
    frameTrajectoryCamera(viewer, shown.map((a) => ({ lon: a.start.lonDeg, lat: a.start.latDeg, altM: a.start.heightMslM }))
      .concat([{ lon: scene.reference.lonDeg, lat: scene.reference.latDeg, altM: 0 }]),
    { margin: 1.15, insets: coveredInsets(viewer.scene.canvas) });
  }
}

/** A recorded aircraft's track, as a line. */
function trafficLine(track: SolveTrack, offset: number): Cesium.Entity.ConstructorOptions {
  return {
    polyline: {
      positions: track.times.map((_, i) => Cesium.Cartesian3.fromDegrees(track.lonDeg[i], track.latDeg[i], track.heightMslM[i] + offset)),
      width: 1.5, material: colour(COMPARISON_TRAFFIC_COLOR, 0.35),
    },
  };
}

/**
 * Put an entity into ``source``: one of the same id already there is updated in place — its graphics given again, so a
 * model keeps its primitive (Cesium's model visualiser loads a model again only for a new uri) — else it is added.
 */
function placeEntity(source: Cesium.CustomDataSource, options: Cesium.Entity.ConstructorOptions): Cesium.Entity {
  const existing = options.id === undefined ? undefined : source.entities.getById(options.id);
  if (existing === undefined) return source.entities.add(options);
  // Entity's setters wrap a plain value (a Cartesian3, a Quaternion, graphics options) in its property type
  const target = existing as unknown as Record<string, unknown>;
  for (const [name, value] of Object.entries(options)) if (name !== "id") target[name] = value;
  return existing;
}

/**
 * A commanded aircraft's track as every drawn aircraft's (`data/aircraftPose.ts`), on UTC seconds: its heights
 * ellipsoidal (MSL + ``offset``) and the attitude the backend computed at each point (`SolveFlown.attitude`); refused
 * unless each attitude field has a value a point.
 */
function flownTrack(flown: SolveFlown, offset: number): AircraftTrack {
  const n = flown.times.length;
  const { headingDeg, pathAngleDeg, bankRightDeg, attackDeg } = flown.attitude;
  for (const [name, values] of Object.entries({ headingDeg, pathAngleDeg, bankRightDeg, attackDeg })) {
    if (values !== null && values.length !== n) throw new Error(`${flown.key}: ${values.length} ${name} values for ${n} points`);
  }
  return {
    tS: flown.times, lon: flown.lonDeg, lat: flown.latDeg, altitudeHaeM: flown.heightMslM.map((h) => h + offset),
    attitude: { headingDeg, pathAngleDeg, bankRightDeg },
  };
}

/**
 * A recorded aircraft moved along ``track`` on the viewer's clock (UTC) as a POINT (`scene/aircraftPoint.ts`: no one
 * controls it), between two rows on the straight line, drawn from its first row and parked at its last; its callsign
 * shown until its last row.
 */
function addMovingPoint(source: Cesium.CustomDataSource, id: string, track: SolveTrack, offset: number,
  labels: { current: boolean }): void {
  const epoch = utcDate(track.times[0]);
  const until = utcDate(track.times[track.times.length - 1]);
  const heights = track.heightMslM.map((h) => h + offset);
  source.entities.add({
    id,
    position: new Cesium.CallbackPositionProperty((time) => {
      const at = time ? drawnAt(track.times, track.times[0] + Cesium.JulianDate.secondsDifference(time, epoch)) : null;
      return at === null ? undefined
        : Cesium.Cartesian3.fromDegrees(lerpAt(track.lonDeg, at), lerpAt(track.latDeg, at), lerpAt(heights, at));
    }, false),
    point: trafficPoint(COMPARISON_TRAFFIC_COLOR),
    label: {
      text: track.callsign, font: "11px Inter, sans-serif", fillColor: colour(COMPARISON_TRAFFIC_COLOR), showBackground: true,
      backgroundColor: colour("#0b1220", 0.7), pixelOffset: new Cesium.Cartesian2(0, -16),
      disableDepthTestDistance: Number.POSITIVE_INFINITY,
      show: labelShown(labels, (time) => Cesium.JulianDate.lessThan(time, until)),
    },
  });
}

/**
 * A commanded aircraft's 3D model flown along ``track`` on the viewer's clock (UTC): drawn from its first point, parked at
 * its last. Its label is shown before ``labelUntilUtc`` (its landing: aircraft parked on one threshold would stack their
 * labels on one point), always when it is null.
 */
function addMovingAircraft(source: Cesium.CustomDataSource, id: string, track: AircraftTrack,
  css: string, label: string, labelCss: string, labelUntilUtc: number | null,
  labels: { current: boolean }): void {
  const until = labelUntilUtc === null ? null : utcDate(labelUntilUtc);
  const epoch = utcDate(track.tS[0]);
  // the pose of the instant drawn, once for its position and its orientation
  let poseTime: Cesium.JulianDate | null = null;
  let pose: AircraftPose | null = null;
  const poseNow = (time: Cesium.JulianDate) => {
    if (poseTime === null || !Cesium.JulianDate.equals(poseTime, time)) {
      poseTime = Cesium.JulianDate.clone(time, poseTime ?? undefined);
      pose = poseAt(track, track.tS[0] + Cesium.JulianDate.secondsDifference(time, epoch));
    }
    return pose;
  };
  const position = new Cesium.CallbackPositionProperty((time) => {
    const now = time ? poseNow(time) : null;
    return now === null ? undefined : Cesium.Cartesian3.fromDegrees(now.lon, now.lat, now.heightHaeM);
  }, false);
  source.entities.add({
    id,
    position,
    orientation: new Cesium.CallbackProperty((time) => {
      const now = time ? poseNow(time) : null;
      const at = time ? position.getValue(time) : undefined;
      return now === null || at === undefined ? undefined : poseOrientation(at, now);
    }, false),
    model: {
      uri: AIRCRAFT_MODEL_URI, scale: 3.0, minimumPixelSize: 50, maximumScale: 20_000,
      color: colour(css), colorBlendMode: Cesium.ColorBlendMode.MIX, colorBlendAmount: 0.45,
    },
    label: {
      text: label, font: "11px Inter, sans-serif", fillColor: colour(labelCss), showBackground: true,
      backgroundColor: colour("#0b1220", 0.7), pixelOffset: new Cesium.Cartesian2(0, -30),
      disableDepthTestDistance: Number.POSITIVE_INFINITY,
      show: labelShown(labels, until === null ? undefined : (time) => Cesium.JulianDate.lessThan(time, until)),
    },
  });
}

/** A label's ``show`` on the clock: while the labels switch is on, and ``when`` holds at the instant drawn. */
function labelShown(labels: { current: boolean }, when?: (time: Cesium.JulianDate) => boolean): Cesium.CallbackProperty {
  return new Cesium.CallbackProperty((time) => labels.current && time !== undefined && (when?.(time) ?? true), false);
}

/** Where ``track`` is at ``utc`` (a readout's rule: its nearest end outside it). */
function positionAt(track: AircraftTrack, utc: number): Cesium.Cartesian3 {
  const pose = poseOf(track, clampedBracket(bracketAt(track.tS, utc), track.tS.length));
  return Cesium.Cartesian3.fromDegrees(pose.lon, pose.lat, pose.heightHaeM);
}
