/**
 * useTrainingWindowLayer.ts
 * -------------------------
 * The 3D scene of a window set beyond stage A's layers (`useTrainingTrackLayer` draws the commanded aircraft's flown path,
 * DA point and words as it does for stage A, since a round's sentence is read as a closed-loop one):
 *
 *  • THE OTHER AIRCRAFT (`traffic` switch, one for both): each one's track over the window, thin, in its role's colour
 *    (on its record; window A's inserted one; window D's moved one) — a recorded departure in a grey of its own
 *    (`trafficColour`) —, and where each is at the cursor's time — a point with
 *    its key, placed between the record's 2 s rows the cursor falls between (the only number computed here: a straight
 *    line between two of the exporter's points). An aircraft not in the air at the cursor is not drawn. The traffic is on
 *    the window's clock; the cursor is on the commanded aircraft's (`onAircraftClock`).
 *  • THE LOSSES OF SEPARATION (`loss` switch) of the round on screen, between any two of the window's aircraft (stage C's:
 *    the one its commanded aircraft is in): the two at the loss's time, each in a ring, joined by a dashed red line, with
 *    the minimum and the distance the judge found (the exporter's numbers); thinner and fainter when no commanded aircraft
 *    answers for it (D145).
 *  • STAGE D'S OTHER COMMANDED AIRCRAFT (frontend §5.4): each one's flown track of the round (`otherCommanded` switch),
 *    thinner and at half opacity, and its point at the cursor (always; a click selects it); a commanded aircraft's track
 *    from the row it is silent on is slate and dashed (D144), the one on screen's too.
 *  • THE PROCEDURE'S LIMITS (`procedure` switch), per candidate runway, as a prior set draws them
 *    (`scene/trainingProcedure.ts`): the runway in force at the cursor's row in the round's sentence on screen in the
 *    designated colour, the others in the candidates' grey.
 *  • WINDOW B'S MOVED START: its observed rows to the first predicted step as the start moved them, beside the recorded
 *    flight's observed track (stage A's layer draws that one; the flown path starts from the moved start) — with the
 *    observed track's switch (`trainingLayers.observed`).
 *
 * The keys and callsigns written beside the aircraft are under Draw "Aircraft labels", a loss's numbers under "Failure
 * labels" (`data/trainingLabels.ts`).
 *
 * Static entities, never time-sampled (`viewer.clock` belongs to Evaluation); the points follow the Training cursor. Called
 * from a leaf (`TrainingWindowScene`).
 */

import { useEffect } from "react";
import * as Cesium from "cesium";
import { useApp, useTrainingCursor } from "../context/AppContext";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { pickTrainingWindowAircraft, useTrainingWindowLayers } from "../data/trainingWindowLayers";
import { useTrainingLabels } from "../data/trainingLabels";
import {
  lostWith,
  onAircraftClock,
  onWindowClock,
  silentFromS,
  trackAt,
  trafficClassOf,
  trainingWindowOriginOf,
  windowAircraftAt,
  windowShiftText,
  type TrainingWindowOrigin,
  type TrainingWindowTraffic,
} from "../data/trainingWindowSample";
import { roundKind } from "../data/trainingSentenceKind";
import {
  TRAINING_FAILURE_COLOR, TRAINING_SENTENCE_COLOR, TRAINING_TRAFFIC_CLASS_COLOR, TRAINING_TRAFFIC_COLOR, TRAINING_TRAFFIC_TRACK_ALPHA,
} from "../utils/trainingWordColors";
import { TRAINING_LOSS_KIND_TEXT, TRAINING_OUTCOME_TAG, TRAINING_TRAFFIC_CLASS_TEXT } from "../data/trainingText";
import { POINT_OUTLINE_PX, TRAFFIC_POINT_PX } from "../scene/aircraftPoint";
import { LOSS_HOLE } from "../scene/chartSymbols";
import { airLine, entityGroup, fixMarker, lonLatHeights, marker } from "../scene/trainingEntities";
import useProcedureLimits from "./useProcedureLimits";
import { callsignOfKey } from "../utils/flightKey";

/** The id prefix of another commanded aircraft's point at the cursor: a click on one selects that aircraft. */
const COMMANDED_AT = "training-window-commanded-at-";

/** A traffic aircraft's colour: its class's, red when it is in a loss with the commanded aircraft on screen. */
function trafficColour(aircraft: TrainingWindowTraffic, lost: Set<string>): string {
  return lost.has(aircraft.key) ? TRAINING_FAILURE_COLOR : TRAINING_TRAFFIC_CLASS_COLOR[trafficClassOf(aircraft)];
}

/** Its runway as its label and its description name it: the one it departs from, or lands on. */
const runwayText = (aircraft: TrainingWindowTraffic, runway: string) =>
  `${trafficClassOf(aircraft) === "departure" ? "departing " : ""}${runway}`;

/** It as its track's description names it: its class, its shift, its runway. */
function trafficText(aircraft: TrainingWindowTraffic): string {
  const shift = aircraft.shiftS === null ? "" : `, shifted ${windowShiftText(aircraft.shiftS)}`;
  return `${callsignOfKey(aircraft.key)} (${TRAINING_TRAFFIC_CLASS_TEXT[trafficClassOf(aircraft)]}${shift}) · ` +
    runwayText(aircraft, `runway ${aircraft.runway}`);
}

const ENTITY = {
  track: (key: string) => `training-window-track-${key}`,
  at: (key: string) => `training-window-at-${key}`,
  loss: (k: number) => `training-window-loss-${k}`,
  lossOwn: (k: number) => `training-window-loss-own-${k}`,
  lossOther: (k: number) => `training-window-loss-other-${k}`,
  commandedTrack: (key: string) => `training-window-commanded-track-${key}`,
  commandedSilent: (key: string) => `training-window-commanded-silent-${key}`,
  commandedAt: (key: string) => `${COMMANDED_AT}${key}`,
  ownSilent: "training-window-own-silent",
  movedStart: "training-window-moved-start",
};
/** Window B's moved start: the colour of the moved aircraft of window D (a start moved, not the record). */
const MOVED_START_COLOR = TRAINING_TRAFFIC_CLASS_COLOR.moved;

/** The ring at each end of a loss of separation on screen (px): just around an aircraft's point with its outline. */
const LOSS_RING_PX = (TRAFFIC_POINT_PX + 2 * POINT_OUTLINE_PX) / LOSS_HOLE;

function drawTrafficTracks(viewer: Cesium.Viewer, origin: TrainingWindowOrigin) {
  const group = entityGroup(viewer);
  const lost = lostWith(origin);
  for (const aircraft of origin.window.traffic) {
    group.add(airLine(ENTITY.track(aircraft.key), trafficText(aircraft),
      Cesium.Cartesian3.fromDegreesArrayHeights(lonLatHeights(aircraft)), trafficColour(aircraft, lost), 1.5, TRAINING_TRAFFIC_TRACK_ALPHA));
  }
  return group;
}

/** ``timeS``: the cursor, on the commanded aircraft's flight clock; ``labelled``: each with its callsign and runway. */
function drawTrafficAt(viewer: Cesium.Viewer, origin: TrainingWindowOrigin, timeS: number, labelled: boolean) {
  const group = entityGroup(viewer);
  const lost = lostWith(origin);
  const windowS = onWindowClock(origin.aircraft, timeS);
  for (const aircraft of origin.window.traffic) {
    const at = trackAt(aircraft, windowS);
    if (at === null) continue;
    const name = `${callsignOfKey(aircraft.key)} · ${runwayText(aircraft, aircraft.runway)}`;
    group.add(marker(ENTITY.at(aircraft.key), `${name} at ${timeS.toFixed(0)} s`, Cesium.Cartesian3.fromDegrees(...at),
      trafficColour(aircraft, lost), TRAFFIC_POINT_PX, labelled ? name : undefined));
  }
  return group;
}

/** Every loss of separation of the round on screen, between any two of the window's aircraft (stage C's: the one its
 *  commanded aircraft is in): the two at the loss's time, each in a ring just around its point (a filled point is an aircraft), joined by a red
 *  line, dashed (a solid line is a track), with the minimum and the distance; thinner and fainter when no commanded aircraft
 *  answers for it (a loss the records also have, multi-aircraft control D145); ``labelled``: the numbers written at it. */
export function drawLosses(viewer: Cesium.Viewer, origin: TrainingWindowOrigin, labelled: boolean) {
  const group = entityGroup(viewer);
  const place = origin.window.rounds.indexOf(origin.end);
  origin.end.losses.forEach((loss, k) => {
    const [first, second] = loss.aircraft;
    const one = windowAircraftAt(origin.window, place, first, loss.timeS);
    const two = windowAircraftAt(origin.window, place, second, loss.timeS);
    if (one === null || two === null) return;
    const oneAt = Cesium.Cartesian3.fromDegrees(...one);
    const twoAt = Cesium.Cartesian3.fromDegrees(...two);
    const answered = loss.answering.length === 0 ? "no commanded aircraft answers for it"
      : `${loss.answering.map(callsignOfKey).join(", ")} answer${loss.answering.length === 1 ? "s" : ""} for it`;
    const text = `lost separation (${TRAINING_LOSS_KIND_TEXT[loss.kind]}) · ${loss.distanceM.toFixed(0)} m of ` +
      `${loss.requiredM.toFixed(0)} m required · ${answered}`;
    const [width, alpha] = loss.answering.length === 0 ? [2, 0.55] : [3, 1];
    group.add(airLine(ENTITY.loss(k), text, [oneAt, twoAt], TRAINING_FAILURE_COLOR, width, alpha, true));
    group.add(fixMarker(ENTITY.lossOwn(k), `${callsignOfKey(first)} at the loss (${loss.timeS.toFixed(0)} s of the window)`, oneAt, "loss",
      TRAINING_FAILURE_COLOR, LOSS_RING_PX, labelled ? { text } : undefined));
    group.add(fixMarker(ENTITY.lossOther(k), `${callsignOfKey(second)} at the loss`, twoAt, "loss", TRAINING_FAILURE_COLOR, LOSS_RING_PX));
  });
  return group;
}

/** The window's other commanded aircraft in the round on screen (frontend §5.4): each one's flown track in the colour
 *  of its round's sentences, thinner and at half opacity, slate and dashed from the row it is silent on (D144). */
function drawOtherCommandedTracks(viewer: Cesium.Viewer, origin: TrainingWindowOrigin) {
  const group = entityGroup(viewer);
  const place = origin.window.rounds.indexOf(origin.end);
  const colour = TRAINING_SENTENCE_COLOR[roundKind(origin.round, origin.sample.model.start)];
  for (const aircraft of origin.window.commanded) {
    if (aircraft === origin.aircraft) continue;
    const sentence = aircraft.rounds[place];
    const silentS = silentFromS(aircraft, sentence, origin.sample.model.rowIntervalS);
    const title = `${aircraft.head.callsign} · ${aircraft.head.runway}, commanded: ${TRAINING_OUTCOME_TAG[sentence.outcome]} · r ${sentence.reward.toFixed(2)}`;
    const [spoken, silent] = splitTrack(sentence.flown, silentS);
    group.add(airLine(ENTITY.commandedTrack(aircraft.datasetId), title, Cesium.Cartesian3.fromDegreesArrayHeights(lonLatHeights(spoken)),
      colour, 1.5, 0.5));
    if (silent !== null) {
      group.add(airLine(ENTITY.commandedSilent(aircraft.datasetId), `${title} · silent from ${silentS!.toFixed(0)} s`,
        Cesium.Cartesian3.fromDegreesArrayHeights(lonLatHeights(silent)), TRAINING_TRAFFIC_COLOR, 1.5, 0.6, true));
    }
  }
  return group;
}

/** The commanded aircraft on screen from the row it is silent on: its flown track there, slate and dashed, over the
 *  flown path stage A's layer draws (frontend §5.4, D144). */
function drawOwnSilence(viewer: Cesium.Viewer, origin: TrainingWindowOrigin) {
  const group = entityGroup(viewer);
  const silentS = silentFromS(origin.aircraft, origin.sentence, origin.sample.model.rowIntervalS);
  const [, silent] = splitTrack(origin.sentence.flown, silentS);
  if (silent !== null) {
    group.add(airLine(ENTITY.ownSilent, `silent from ${silentS!.toFixed(0)} s: it answered for a loss of separation and flies on its instructions in force`,
      Cesium.Cartesian3.fromDegreesArrayHeights(lonLatHeights(silent)), TRAINING_TRAFFIC_COLOR, 3, 0.9, true));
  }
  return group;
}

/** The window's other commanded aircraft at the cursor (``timeS``, on the flight clock of the aircraft on screen): each
 *  one's point from the row it joins to its end, always drawn (Draw "Other commanded aircraft" hides only the tracks); a
 *  click on one selects it (`pickTrainingWindowAircraft`); ``labelled``: each with its callsign. */
function drawOtherCommandedAt(viewer: Cesium.Viewer, origin: TrainingWindowOrigin, timeS: number, labelled: boolean) {
  const group = entityGroup(viewer);
  const place = origin.window.rounds.indexOf(origin.end);
  const windowS = onWindowClock(origin.aircraft, timeS);
  const colour = TRAINING_SENTENCE_COLOR[roundKind(origin.round, origin.sample.model.start)];
  for (const aircraft of origin.window.commanded) {
    if (aircraft === origin.aircraft) continue;
    const sentence = aircraft.rounds[place];
    const at = windowAircraftAt(origin.window, place, aircraft.datasetId, windowS);
    if (at === null) continue;
    const silentS = silentFromS(aircraft, sentence, origin.sample.model.rowIntervalS);
    const silent = silentS !== null && onAircraftClock(aircraft, windowS) >= silentS;
    group.add(marker(ENTITY.commandedAt(aircraft.datasetId), `${aircraft.head.callsign}: click to select it`,
      Cesium.Cartesian3.fromDegrees(...at), silent ? TRAINING_TRAFFIC_COLOR : colour, 11,
      labelled ? aircraft.head.callsign : undefined));
  }
  return group;
}

/** A flown track cut at flight time ``fromS``: the part before (to the row at it) and the part from it (null: no cut). */
function splitTrack<T extends { tS: number[]; lon: number[]; lat: number[]; altitudeHaeM: number[] }>(track: T, fromS: number | null
): [{ tS: number[]; lon: number[]; lat: number[]; altitudeHaeM: number[] }, { tS: number[]; lon: number[]; lat: number[]; altitudeHaeM: number[] } | null] {
  if (fromS === null) return [track, null];
  const cut = track.tS.findIndex((t) => t >= fromS);
  if (cut < 0) return [track, null];
  const part = (from: number, to: number) => ({ tS: track.tS.slice(from, to), lon: track.lon.slice(from, to),
    lat: track.lat.slice(from, to), altitudeHaeM: track.altitudeHaeM.slice(from, to) });
  return [part(0, cut + 1), part(cut, track.tS.length)];
}

/** Window B's observed rows to its first predicted step as its start moved them, beside the recorded flight's observed
 *  track (which stage A's layer draws). */
function drawMovedStart(viewer: Cesium.Viewer, origin: TrainingWindowOrigin) {
  const group = entityGroup(viewer);
  const start = origin.aircraft.movedStart;
  if (start === null) return group;
  const move = origin.aircraft.startMove;
  group.add(airLine(ENTITY.movedStart, `The start moved (window B): turned ${move.turnDeg.toFixed(1)}°, ${move.heightM.toFixed(0)} m, speed × ${move.speedScale.toFixed(3)}`,
    Cesium.Cartesian3.fromDegreesArrayHeights(lonLatHeights(start)), MOVED_START_COLOR, 3));
  return group;
}

export default function useTrainingWindowLayer(): void {
  const { viewer, mode, trainingSelection, trainingLayers } = useApp();
  const layers = useTrainingWindowLayers();
  const labels = useTrainingLabels();
  const flight = mode === "training" && trainingSelection !== null ? trainingSelection.flight : null;
  const origin = flight === null ? undefined : trainingWindowOriginOf(flight);
  const { trainingCursorS } = useTrainingCursor();
  useProcedureLimits(origin?.sample, flight, layers.procedure);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined || !layers.traffic) return;
    const group = drawTrafficTracks(viewer, origin);
    return () => group.remove();
  }, [viewer, origin, layers.traffic]);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined || !layers.traffic) return;
    const group = drawTrafficAt(viewer, origin, trainingCursorS, labels.aircraft);
    return () => group.remove();
  }, [viewer, origin, trainingCursorS, layers.traffic, labels.aircraft]);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined || !layers.loss) return;
    const group = drawLosses(viewer, origin, labels.failures);
    return () => group.remove();
  }, [viewer, origin, layers.loss, labels.failures]);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined || !trainingLayers.observed) return;
    const group = drawMovedStart(viewer, origin);
    return () => group.remove();
  }, [viewer, origin, trainingLayers.observed]);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined || !layers.otherCommanded) return;
    const group = drawOtherCommandedTracks(viewer, origin);
    return () => group.remove();
  }, [viewer, origin, layers.otherCommanded]);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined) return;
    const group = drawOtherCommandedAt(viewer, origin, trainingCursorS, labels.aircraft);
    return () => group.remove();
  }, [viewer, origin, trainingCursorS, labels.aircraft]);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined) return;
    const group = drawOwnSilence(viewer, origin);
    return () => group.remove();
  }, [viewer, origin]);

  // a click on another commanded aircraft's point selects it (frontend §5.2); only while a window with several is shown
  const several = origin !== undefined && origin.window.commanded.length > 1;
  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || !several) return;
    const handler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
    handler.setInputAction((click: Cesium.ScreenSpaceEventHandler.PositionedEvent) => {
      const picked: unknown = viewer.scene.pick(click.position);
      const id = (picked as { id?: { id?: unknown } } | undefined)?.id?.id;
      if (typeof id === "string" && id.startsWith(COMMANDED_AT)) pickTrainingWindowAircraft(id.slice(COMMANDED_AT.length));
    }, Cesium.ScreenSpaceEventType.LEFT_CLICK);
    return () => handler.destroy();
  }, [viewer, several]);
}
