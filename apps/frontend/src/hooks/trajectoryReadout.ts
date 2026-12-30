/**
 * trajectoryReadout.ts
 * --------------------
 * The live readout of a played trajectory (the dynamics comparison's playback): a throttled sampler on Cesium's clock
 * that also reads the exact end, and the trajectory at a clock time.
 */
import type { MutableRefObject } from "react";
import * as Cesium from "cesium";
import type { TrajectorySample } from "../pilot/trajectorySample";
import { bracketBy, mix, mixAngleDeg } from "../utils/trackSampling";

const READOUT_THROTTLE_MS = 80;

/**
 * The readout emitter of the dynamics-comparison playback. Two handlers:
 *
 *   `tick` — attach to `clock.onTick`: samples the current clock time,
 *   wall-clock throttled (~12 Hz) to cap re-renders.
 *
 *   `stop` — attach to `clock.onStop`: emits the EXACT stop-time sample,
 *   bypassing the throttle. The readout is wall-throttled while the clock runs
 *   at multiplier× sim speed, so the last throttled tick can land up to
 *   (throttle × multiplier) sim-seconds short of the end — ~25-50 m of flight
 *   at 8×. Cesium raises `onStop` precisely when the clock reaches the stop
 *   time, BOTH when CLAMPED clamps there and when LOOP_STOP wraps past it
 *   (Clock.js raises it inside the wrap — the wrapped currentTime keeps the
 *   overshoot and never dwells at the end, so no tick-side elapsed heuristic
 *   can see the terminal instant reliably). Hooking the event makes the final
 *   readout match the rollout's true terminal state; Reset and backward
 *   scrubs never raise it.
 */
export function makeReadoutEmitter(
  viewer: Cesium.Viewer,
  startTimeRef: MutableRefObject<Cesium.JulianDate | null>,
  emitAt: (tSimS: number) => void,
): { tick: () => void; stop: () => void } {
  let lastEmitMs = 0;
  let lastEmitT: number | null = null;
  return {
    tick: () => {
      const start = startTimeRef.current;
      if (!start) return;
      const now = performance.now();
      if (now - lastEmitMs < READOUT_THROTTLE_MS) return;
      lastEmitMs = now;
      const elapsedS = Cesium.JulianDate.secondsDifference(viewer.clock.currentTime, start);
      lastEmitT = elapsedS;
      emitAt(elapsedS);
    },
    stop: () => {
      const start = startTimeRef.current;
      if (!start) return;
      const stopS = Cesium.JulianDate.secondsDifference(viewer.clock.stopTime, start);
      // While parked at a CLAMPED end Cesium re-raises onStop every animated
      // frame — emit only when the reading would actually change.
      if (lastEmitT === stopS) return;
      lastEmitMs = performance.now();
      lastEmitT = stopS;
      emitAt(stopS);
    },
  };
}

/**
 * The trajectory at time `t` (seconds from start), for the live readout: every value linear between the two samples
 * around it, the heading the shorter way round (`trackSampling`); the actuators too (each a continuous lag state), the
 * bank like every drawn bank (the user, 2026-11-03). Its first sample before
 * the start, its last after the end (a readout's rule).
 */
export function sampleTrajectoryAt(
  samples: TrajectorySample[],
  t: number,
): TrajectorySample | null {
  if (samples.length === 0) return null;
  const placement = bracketBy(samples.length, (index) => samples[index].t, t);
  if (placement === "before") return samples[0];
  if (placement === "after") return samples[samples.length - 1];
  const a = samples[placement.index];
  const b = samples[Math.min(placement.index + 1, samples.length - 1)];
  const f = placement.fraction;
  return {
    t,
    lon: mix(a.lon, b.lon, f),
    lat: mix(a.lat, b.lat, f),
    altM: mix(a.altM, b.altM, f),
    speedMps: mix(a.speedMps, b.speedMps, f),
    headingDeg: mixAngleDeg(a.headingDeg, b.headingDeg, f),
    flightPathDeg: mix(a.flightPathDeg, b.flightPathDeg, f),
    thrustFraction: mix(a.thrustFraction, b.thrustFraction, f),
    bankDeg: mix(a.bankDeg, b.bankDeg, f),
    loadFactor: mix(a.loadFactor, b.loadFactor, f),
    thrustN: mix(a.thrustN, b.thrustN, f),
    thrustCeilingFraction: mix(a.thrustCeilingFraction, b.thrustCeilingFraction, f),
    liftCoefficient: mix(a.liftCoefficient, b.liftCoefficient, f),
    dragCoefficient: mix(a.dragCoefficient, b.dragCoefficient, f),
    actualLoadFactor: mix(a.actualLoadFactor, b.actualLoadFactor, f),
  };
}
