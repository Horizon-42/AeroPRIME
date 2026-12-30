/**
 * useCursorPlayback.ts
 * --------------------
 * THE CURSOR'S PLAYBACK (the user, 2026-10-12): Play moves the Training cursor on along an axis at the chosen speed, so
 * every reader of the cursor plays the exported tracks — the aircraft in the scene, the other aircraft, the sentence bar
 * and the read-back charts. It flies nothing (the live executor is another thing) and drives no Cesium clock (Training
 * runs none).
 *
 * TWO BUTTONS, ONE PLAYBACK (the user, 2026-11-22): the cursor slider of the left panel and the sentence bar at the bottom
 * each have a Play button. The playback and its speed are one, in this module (`shared`): each button shows Pause while
 * either plays, and either pauses it. The button that started it is its OWNER: its axis gives the start and the end, and
 * only its hook moves the cursor. The speed is chosen at the slider's right; the bar plays at that speed.
 *
 * Play at the axis's end starts again from its 0. The playback stops at the owner's end, when the owner's axis changes
 * (another flight, another window: its `key`; stage D's aircraft and rounds keep the window's scene, so they keep
 * playing), when the owner unmounts, when the user takes a slider (`stop`), and outside the Training task (the panel
 * stays mounted there, hidden).
 *
 * A LEAF's hook: it reads the Training cursor, which moves on every chart hover.
 */

import { useEffect, useId, useRef, useSyncExternalStore } from "react";
import { useApp, useTrainingCursor } from "../context/AppContext";
import type { TrainingSliderAxis } from "../data/trainingSlider";

/** The speeds offered, × real time. */
export const PLAYBACK_SPEEDS = [1, 2, 5, 10, 20, 50];
export const DEFAULT_PLAYBACK_SPEED = 10;
/** The least real time between two moves of the cursor (ms): each move re-renders the bar, the charts and the scene. */
const FRAME_MS = 33;
/** The most real time one move plays (ms): a tab hidden for a while resumes where it was, not at the end. */
const LONGEST_FRAME_MS = 250;

export interface CursorPlayback {
  playing: boolean;
  speed: number;
  setSpeed: (speed: number) => void;
  /** Play, or pause. */
  toggle: () => void;
  stop: () => void;
}

interface SharedPlayback {
  /** The hook that started the playback (`useId`), or null: none plays. */
  owner: string | null;
  /** The key of the owner's axis when it started. */
  key: string | null;
  speed: number;
}

let shared: SharedPlayback = { owner: null, key: null, speed: DEFAULT_PLAYBACK_SPEED };
const listeners = new Set<() => void>();

function publish(next: SharedPlayback): void {
  shared = next;
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Stop the playback, whichever button started it: the user takes a slider. */
export function stopCursorPlayback(): void {
  if (shared.owner !== null) publish({ ...shared, owner: null, key: null });
}

/** Set the one speed of the playback, × real time. */
export function setPlaybackSpeed(speed: number): void {
  publish({ ...shared, speed });
}

export default function useCursorPlayback(axis: TrainingSliderAxis | null): CursorPlayback {
  const { mode } = useApp();
  const { trainingCursorS, setTrainingCursorS } = useTrainingCursor();
  const { owner, key, speed } = useSyncExternalStore(subscribe, () => shared);
  const me = useId();
  const startS = axis === null ? 0 : axis.offsetS;
  const endS = axis === null ? 0 : axis.offsetS + axis.endS;
  const playing = owner !== null && mode === "training";
  // this hook moves the cursor: it started the playback, on the axis it still has, in the Training task
  const running = owner === me && axis !== null && key === axis.key && mode === "training";
  // a playback that stopped by itself (another axis, another task) does not come back unasked
  useEffect(() => {
    if (owner === me && !running) stopCursorPlayback();
  }, [owner, me, running]);
  useEffect(() => () => {
    if (shared.owner === me) stopCursorPlayback();
  }, [me]);
  // THE END is judged when the CURSOR moves, never on a change of the axis alone: stage D's session renders a newly
  // selected aircraft's axis once with the last aircraft's cursor, before the new flight and its cursor are on screen
  const atEnd = useRef(false);
  atEnd.current = running && trainingCursorS >= endS - 1e-9;
  useEffect(() => {
    if (atEnd.current) stopCursorPlayback();
  }, [trainingCursorS]);

  const latest = useRef({ speed, endS });
  latest.current = { speed, endS };
  useEffect(() => {
    if (!running) return;
    let frame = 0;
    let last = performance.now();
    const tick = (now: number) => {
      if (now - last >= FRAME_MS) {
        const stepS = (Math.min(now - last, LONGEST_FRAME_MS) / 1000) * latest.current.speed;
        const stopS = latest.current.endS;
        last = now;
        setTrainingCursorS((currentS) => Math.min(currentS + stepS, stopS));
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [running, setTrainingCursorS]);

  const toggle = () => {
    if (axis === null) return;
    if (playing) {
      stopCursorPlayback();
      return;
    }
    if (trainingCursorS >= endS - 1e-9 || trainingCursorS < startS) setTrainingCursorS(startS);
    publish({ ...shared, owner: me, key: axis.key });
  };
  return { playing, speed, setSpeed: setPlaybackSpeed, toggle, stop: stopCursorPlayback };
}
