import { useEffect, useRef, type MutableRefObject } from "react";
import { AIRCRAFT_MODEL_URI, compassFromPsiDeg, poseOrientation } from "../utils/aircraftOrientation";
import * as Cesium from "cesium";
import { useApp } from "../context/AppContext";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { drawnAt, poseOf, type AircraftTrack } from "../data/aircraftPose";
import type { LiveClock } from "../utils/liveClock";

/** One answer of the live flight, as the simulator gives it. */
export interface PilotAircraftPose {
  /** The flight's time (s) of the answer. */
  elapsedS: number;
  lon: number;
  lat: number;
  altM: number;
  /** ψ, math-ENU degrees (the simulator's). */
  headingDeg: number;
  flightPathDeg: number;
  /** Positive LEFT (the simulator's convention). */
  bankDeg: number;
}

interface UsePilotAircraftOptions {
  enabled: boolean;
  /** The flight's answers so far (the last ones kept), ascending in time; the last is the newest. */
  trail: PilotAircraftPose[];
  /** The instant drawn (`utils/liveClock.ts`). */
  clock: LiveClock;
  follow: boolean;
}

const PILOT_AIRCRAFT_ID = "pilot-mode-aircraft";
const PILOT_TRAIL_ID = "pilot-mode-trail";
const PILOT_TRAIL_COLOR = "#67e8f9";

/** The answers as the viewer's one track form (`data/aircraftPose.ts`), and their points on the globe. */
interface LiveTrack {
  track: AircraftTrack;
  points: Cesium.Cartesian3[];
}

/** ``trail`` as a track: ψ converted to a compass heading, the bank to right wing down, once here. */
export function liveTrackOf(trail: PilotAircraftPose[]): LiveTrack {
  return {
    track: {
      tS: trail.map((p) => p.elapsedS),
      lon: trail.map((p) => p.lon),
      lat: trail.map((p) => p.lat),
      altitudeHaeM: trail.map((p) => p.altM),
      attitude: {
        headingDeg: trail.map((p) => compassFromPsiDeg(p.headingDeg)),
        pathAngleDeg: trail.map((p) => p.flightPathDeg),
        bankRightDeg: trail.map((p) => -p.bankDeg),
      },
    },
    points: trail.map((p) => Cesium.Cartesian3.fromDegrees(p.lon, p.lat, p.altM)),
  };
}

/**
 * The live flight's aircraft and trail, drawn every frame at the clock's instant between the answers (`utils/liveClock.ts`,
 * the user 2026-11-04); the trail ends at the aircraft.
 */
export function usePilotAircraft({
  enabled,
  trail,
  clock,
  follow,
}: UsePilotAircraftOptions): void {
  const { viewer, setSelectedFlightId } = useApp();
  const aircraftRef = useRef<Cesium.Entity | null>(null);
  const trailRef = useRef<Cesium.Entity | null>(null);
  const liveRef = useRef<LiveTrack | null>(null);

  useEffect(() => {
    if (!viewer || !enabled || trail.length === 0) {
      removePilotEntities(viewer, aircraftRef, trailRef);
      liveRef.current = null;
      return;
    }
    liveRef.current = liveTrackOf(trail);

    if (!aircraftRef.current) {
      // the drawn instant and where it falls, read by both callbacks of a frame from the same answers
      const drawn = () => {
        const live = liveRef.current;
        if (live === null) return null;
        const { tS } = live.track;
        // the clock keeps the instant within the answers, so it always falls on the track
        const at = drawnAt(tS, clock.drawnS(performance.now(), tS[0], tS[tS.length - 1]));
        return at === null ? null : { live, at, pose: poseOf(live.track, at) };
      };
      aircraftRef.current = viewer.entities.add({
        id: PILOT_AIRCRAFT_ID,
        name: "Pilot Mode Aircraft",
        position: new Cesium.CallbackPositionProperty((_time, result) => {
          const now = drawn();
          return now === null ? undefined
            : Cesium.Cartesian3.fromDegrees(now.pose.lon, now.pose.lat, now.pose.heightHaeM, undefined, result);
        }, false),
        // the drawn pitch is the path angle (AV42: the point mass has no attack angle)
        orientation: new Cesium.CallbackProperty(() => {
          const now = drawn();
          return now === null ? undefined
            : poseOrientation(Cesium.Cartesian3.fromDegrees(now.pose.lon, now.pose.lat, now.pose.heightHaeM), now.pose);
        }, false),
        model: {
          uri: AIRCRAFT_MODEL_URI,
          scale: 3.0,
          minimumPixelSize: 36,
          maximumScale: 20_000,
          runAnimations: true,
        },
        label: {
          text: "PILOT",
          font: "bold 12px sans-serif",
          style: Cesium.LabelStyle.FILL_AND_OUTLINE,
          fillColor: Cesium.Color.WHITE,
          outlineColor: Cesium.Color.BLACK,
          outlineWidth: 3,
          pixelOffset: new Cesium.Cartesian2(0, -34),
          verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
          disableDepthTestDistance: Number.POSITIVE_INFINITY,
        },
      });
      trailRef.current = viewer.entities.add({
        id: PILOT_TRAIL_ID,
        name: "Pilot Mode Trail",
        polyline: {
          // the answers up to the drawn instant, then the aircraft
          positions: new Cesium.CallbackProperty(() => {
            const now = drawn();
            if (now === null) return [];
            const passed = now.live.points.slice(0, now.at.index + 1);
            return now.at.fraction === 0 ? passed
              : [...passed, Cesium.Cartesian3.fromDegrees(now.pose.lon, now.pose.lat, now.pose.heightHaeM)];
          }, false),
          width: 3,
          material: new Cesium.ColorMaterialProperty(Cesium.Color.fromCssColorString(PILOT_TRAIL_COLOR).withAlpha(0.78)),
          clampToGround: false,
        },
      });
    }

    if (follow) {
      if (viewer.trackedEntity !== aircraftRef.current) {
        viewer.trackedEntity = aircraftRef.current;
      }
      setSelectedFlightId(null);
    } else if (viewer.trackedEntity?.id === PILOT_AIRCRAFT_ID) {
      viewer.trackedEntity = undefined;
    }

    viewer.scene.requestRender();
  }, [clock, enabled, follow, setSelectedFlightId, trail, viewer]);

  useEffect(() => {
    return () => {
      removePilotEntities(viewer, aircraftRef, trailRef);
      liveRef.current = null;
    };
  }, [viewer]);
}

function removePilotEntities(
  viewer: Cesium.Viewer | null,
  aircraftRef: MutableRefObject<Cesium.Entity | null>,
  trailRef: MutableRefObject<Cesium.Entity | null>,
): void {
  if (!isCesiumViewerUsable(viewer)) {
    aircraftRef.current = null;
    trailRef.current = null;
    return;
  }

  if (viewer.trackedEntity?.id === PILOT_AIRCRAFT_ID) {
    viewer.trackedEntity = undefined;
  }
  for (const ref of [aircraftRef, trailRef]) {
    if (ref.current) {
      viewer.entities.remove(ref.current);
      ref.current = null;
    }
  }
  viewer.scene.requestRender();
}
