/**
 * The 3D wind layer: the particles of `windParticles` as streaks in ONE `BillboardCollection` (one draw for all of
 * them; positions and colours move every frame). Each streak is a white comet image (bright head downwind, fading
 * tail), tinted by its height's speed, sized in metres (its length by the speed, `streakLengthM`) and turned along the
 * wind (`alignedAxis`: the image's up is the direction the air moves TO). A billboard faces the camera, so its length
 * is foreshortened by hand — times the sine of the angle between the wind and the line of sight — as a level streak
 * would be: seen along the wind it shrinks (its width too), it never stands up as a vertical stripe.
 *
 * Heights: the field's are above mean sea level and the globe draws above the ellipsoid; the layers are drawn at the
 * MSL height as it is (about 30 m off over the US, under a streak's width).
 */

import { useEffect, useRef } from "react";
import * as Cesium from "cesium";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { DRAWN_HEIGHTS_M, type WindProfile } from "./windData";
import {
  advanceParticles,
  makeParticles,
  particleOpacity,
  streakLengthM,
  windSpeedColor,
} from "./windParticles";

const STREAK_WIDTH_M = 90;
const STREAK_OPACITY = 0.9;
/** A streak nearer the camera than this fades out (m): it would fill the view. */
const NEAR_FADE_M = 4000;
/** The longest frame step the particles take (a hidden tab comes back without a jump). */
const MAX_FRAME_S = 0.1;

/** A comet: transparent tail at the bottom, a bright rounded head at the top. */
function streakImage(): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = 16;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("no 2D canvas for the wind streaks");
  const gradient = ctx.createLinearGradient(0, canvas.height, 0, 0);
  gradient.addColorStop(0, "rgba(255,255,255,0)");
  gradient.addColorStop(0.75, "rgba(255,255,255,0.55)");
  gradient.addColorStop(1, "rgba(255,255,255,1)");
  ctx.fillStyle = gradient;
  ctx.beginPath();
  // a taper: a point at the tail, the full width at the head
  ctx.moveTo(canvas.width / 2, canvas.height);
  ctx.lineTo(canvas.width - 2, 10);
  ctx.arc(canvas.width / 2, 10, canvas.width / 2 - 2, 0, Math.PI, true);
  ctx.closePath();
  ctx.fill();
  return canvas;
}

interface LayerLook {
  /** Null: no wind known at this height (its streaks hidden). */
  axis: Cesium.Cartesian3 | null;
  lengthM: number;
  rgb: [number, number, number];
}

export function useWindLayer(
  viewer: Cesium.Viewer | null,
  centre: { lon: number; lat: number } | null,
  profile: WindProfile | null,
  visible: boolean,
): void {
  const collectionRef = useRef<Cesium.BillboardCollection | null>(null);
  const framesRef = useRef<Cesium.Matrix4[]>([]);
  const looksRef = useRef<LayerLook[]>([]);
  const windsRef = useRef<({ eastMps: number; northMps: number } | null)[]>([]);
  const lon = centre?.lon ?? null;
  const lat = centre?.lat ?? null;

  // One collection a (viewer, airport): the particles and their billboards, moved every frame.
  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || lon === null || lat === null) return undefined;
    const collection = new Cesium.BillboardCollection({ scene: viewer.scene });
    collection.show = false;
    viewer.scene.primitives.add(collection);
    collectionRef.current = collection;
    framesRef.current = DRAWN_HEIGHTS_M.map((h) =>
      Cesium.Transforms.eastNorthUpToFixedFrame(Cesium.Cartesian3.fromDegrees(lon, lat, h)));
    const image = streakImage();
    const particles = makeParticles(DRAWN_HEIGHTS_M.length);
    const billboards = particles.map(() => collection.add({
      image,
      sizeInMeters: true,
      width: STREAK_WIDTH_M,
      height: 1000,
      show: false,
      position: Cesium.Cartesian3.ZERO,
    }));
    const local = new Cesium.Cartesian3();
    const world = new Cesium.Cartesian3();
    const sight = new Cesium.Cartesian3();
    const color = new Cesium.Color();
    let last = performance.now();

    const update = () => {
      const now = performance.now();
      const dt = Math.min(MAX_FRAME_S, (now - last) / 1000);
      last = now;
      if (!collection.show) return;
      advanceParticles(particles, windsRef.current, dt);
      particles.forEach((particle, k) => {
        const look = looksRef.current[particle.layer];
        const billboard = billboards[k];
        if (!look || look.axis === null) {
          billboard.show = false;
          return;
        }
        billboard.show = true;
        local.x = particle.x;
        local.y = particle.y;
        local.z = 0;
        billboard.position = Cesium.Matrix4.multiplyByPoint(framesRef.current[particle.layer], local, world);
        billboard.alignedAxis = look.axis;
        Cesium.Cartesian3.subtract(world, viewer.camera.positionWC, sight);
        const distance = Cesium.Cartesian3.magnitude(sight);
        const along = Cesium.Cartesian3.dot(sight, look.axis) / distance;
        const across = Math.sqrt(Math.max(0, 1 - along * along));
        billboard.height = look.lengthM * across;
        billboard.width = STREAK_WIDTH_M * Math.min(1, 3 * across);
        const [r, g, b] = look.rgb;
        const opacity = STREAK_OPACITY * particleOpacity(particle) * Math.min(1, distance / NEAR_FADE_M);
        billboard.color = Cesium.Color.fromBytes(r, g, b, Math.round(255 * opacity), color);
      });
    };
    viewer.scene.preUpdate.addEventListener(update);
    return () => {
      if (!viewer.isDestroyed()) {
        viewer.scene.preUpdate.removeEventListener(update);
        viewer.scene.primitives.remove(collection);
      }
      collectionRef.current = null;
    };
  }, [viewer, lon, lat]);

  // The profile shown: each height's axis, streak length and colour.
  useEffect(() => {
    const frames = framesRef.current;
    looksRef.current = (profile?.layers ?? []).map((layer, k) => {
      const wind = layer.wind;
      if (wind === null || frames[k] === undefined || wind.speedMps <= 0) {
        return { axis: null, lengthM: 0, rgb: [0, 0, 0] };
      }
      const east = Cesium.Matrix4.getColumn(frames[k], 0, new Cesium.Cartesian4());
      const north = Cesium.Matrix4.getColumn(frames[k], 1, new Cesium.Cartesian4());
      const axis = new Cesium.Cartesian3(
        east.x * wind.eastMps + north.x * wind.northMps,
        east.y * wind.eastMps + north.y * wind.northMps,
        east.z * wind.eastMps + north.z * wind.northMps,
      );
      return {
        axis: Cesium.Cartesian3.normalize(axis, axis),
        lengthM: streakLengthM(wind.speedMps),
        rgb: windSpeedColor(wind.speedMps),
      };
    });
    windsRef.current = (profile?.layers ?? []).map((layer) => layer.wind);
  }, [profile, viewer, lon, lat]);

  useEffect(() => {
    const collection = collectionRef.current;
    if (collection) collection.show = visible && profile !== null && profile.layers.some((l) => l.wind !== null);
  }, [visible, profile, viewer, lon, lat]);
}
