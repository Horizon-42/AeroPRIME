/**
 * renderProbe.ts
 * --------------
 * A development-only measure of the globe's frame cost (the dev server only: `import.meta.env.DEV`). A page in an
 * automation tab is hidden, so the browser runs no animation frame and a frame rate cannot be read; instead
 * `window.__aeroviz.measureRender(frames, stepS)` makes ``frames`` frames itself, the clock ``stepS`` on each, as the
 * render loop does (`clock.tick`: its listeners, the camera following an entity among them; `viewer.render`: the data
 * sources' update and the scene's render — it ticks no clock), and waits for the GPU after each (a
 * one-pixel read), so the time is the frame's whole cost. It answers the median and 95th percentile in ms, and restores
 * the clock.
 */

import * as Cesium from "cesium";

export interface RenderMeasure {
  frames: number;
  medianMs: number;
  p95Ms: number;
  entities: number;
  primitives: number;
}

function percentile(sorted: number[], p: number): number {
  return sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
}

/** Puts the probe on ``window.__aeroviz`` for ``viewer``; returns its removal. */
export function installRenderProbe(viewer: Cesium.Viewer): () => void {
  const measureRender = (frames = 120, stepS = 2): RenderMeasure => {
    const clock = viewer.clock;
    const saved = { time: clock.currentTime.clone(), animate: clock.shouldAnimate };
    // the WebGL context is not public; a development measure only reads a pixel through it
    const gl = (viewer.scene as unknown as { context: { _gl: WebGLRenderingContext } }).context._gl;
    const pixel = new Uint8Array(4);
    clock.shouldAnimate = false;
    const times: number[] = [];
    try {
      for (let i = 0; i < frames; i += 1) {
        clock.currentTime = Cesium.JulianDate.addSeconds(saved.time, i * stepS, new Cesium.JulianDate());
        const started = performance.now();
        // a frame as the render loop makes it: the clock's tick (paused, it keeps the time) runs its listeners — the
        // camera following an entity, the readouts — then the scene renders
        clock.tick();
        viewer.render();
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        times.push(performance.now() - started);
      }
    } finally {
      clock.currentTime = saved.time;
      clock.shouldAnimate = saved.animate;
    }
    const sorted = [...times].sort((a, b) => a - b);
    let entities = 0;
    for (let i = 0; i < viewer.dataSources.length; i += 1) entities += viewer.dataSources.get(i).entities.values.length;
    return { frames, medianMs: percentile(sorted, 0.5), p95Ms: percentile(sorted, 0.95), entities,
      primitives: viewer.scene.primitives.length };
  };
  (window as unknown as { __aeroviz?: unknown }).__aeroviz = { viewer, measureRender };
  return () => { delete (window as unknown as { __aeroviz?: unknown }).__aeroviz; };
}
