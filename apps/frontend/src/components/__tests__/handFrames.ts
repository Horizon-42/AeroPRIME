/**
 * Animation frames run by hand, for the cursor's playback (`useCursorPlayback`) in the tests.
 */
import { vi } from "vitest";
import { act } from "@testing-library/react";

/** Animation frames run by hand: ``frame`` moves the clock once and runs the frames asked for; ``advance`` does so
 *  every 100 ms. */
export function handFrames() {
  let clock = 0;
  let next = 0;
  const frames = new Map<number, FrameRequestCallback>();
  const now = vi.spyOn(performance, "now").mockImplementation(() => clock);
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    next += 1;
    frames.set(next, callback);
    return next;
  });
  vi.stubGlobal("cancelAnimationFrame", (id: number) => frames.delete(id));
  return {
    restore: () => now.mockRestore(),
    frame(ms: number) {
      clock += ms;
      const due = [...frames.values()];
      frames.clear();
      act(() => due.forEach((callback) => callback(clock)));
    },
    advance(ms: number) {
      for (let done = 0; done < ms; done += 100) this.frame(Math.min(100, ms - done));
    },
  };
}
