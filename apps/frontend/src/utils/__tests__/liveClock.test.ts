import { describe, expect, it } from "vitest";
import { LIVE_LEAD_S, LIVE_MOST_STEP_S, LIVE_STEP_S, LiveClock } from "../liveClock";

describe("LiveClock", () => {
  it("runs on wall time from the instant drawn last and stops at the newest answer", () => {
    const clock = new LiveClock();
    expect(clock.drawnS(1000, 0, 0)).toBe(0);              // nothing drawn yet: the newest answer
    expect(clock.drawnS(1150, 0, 0.4)).toBeCloseTo(0.15);
    expect(clock.drawnS(2000, 0, 0.4)).toBe(0.4);          // stopped there, frame after frame
    expect(clock.drawnS(2990, 0, 0.4)).toBe(0.4);
    expect(clock.drawnS(3000, 0, 0.6)).toBeCloseTo(0.41);  // runs on from where it stopped, not from the wall time
    expect(clock.drawnS(3100, 0, 0.6)).toBeCloseTo(0.51);
    expect(clock.drawnS(3200, 2, 3)).toBe(2);               // a clock before the answers: their first
  });

  it("asks for what the lead misses in whole steps, at least one and at most the largest; nothing while it holds", () => {
    const clock = new LiveClock();
    expect(clock.stepS(0, 0)).toBe(LIVE_STEP_S);                       // nothing drawn yet
    clock.drawnS(1000, 0, 0.2);                                         // drawn at 0.2 (the newest)
    expect(clock.stepS(1000, 0.2 + LIVE_LEAD_S)).toBeNull();
    expect(clock.stepS(1000, 0.2 + LIVE_LEAD_S - 0.01)).toBeCloseTo(LIVE_STEP_S);
    expect(clock.stepS(1000, 0.2)).toBeCloseTo(3 * LIVE_STEP_S);       // the whole lead missing: 0.6 s at once
    expect(clock.stepS(1300, 0.2 + LIVE_LEAD_S)).toBeCloseTo(2 * LIVE_STEP_S);   // the clock ran on 0.3 s
    expect(clock.stepS(9000, 0.2)).toBe(LIVE_MOST_STEP_S);
    clock.answered(0.3);
    clock.answered(0.1);
    expect(clock.stepS(1000, 0.2 + LIVE_LEAD_S)).toBeCloseTo(2 * LIVE_STEP_S);   // the longest kept round trip, 0.3 s, more
    clock.restart();                                                    // a new flight: asked as if nothing were drawn
    expect(clock.stepS(1000, 0)).toBe(LIVE_STEP_S);
  });

  it("holds the drawn instant on a pause and runs on from it on a resume", () => {
    const clock = new LiveClock();
    clock.drawnS(1000, 0, 0);
    expect(clock.drawnS(1100, 0, 1)).toBeCloseTo(0.1);
    clock.hold(1200);
    expect(clock.drawnS(5000, 0, 1)).toBeCloseTo(0.2);
    expect(clock.stepS(5000, 1)).toBeNull();                            // 0.8 s ahead of the held instant
    clock.release(6000);
    expect(clock.drawnS(6100, 0, 1)).toBeCloseTo(0.3);
  });

  it("keeps the flight at real time through a stretch of slow answers (each 140–700 ms)", () => {
    // the page: a frame every 17 ms, a look every 40 ms, one request at a time, answered after its delay
    const clock = new LiveClock();
    const delays = [0.14, 0.7, 0.3, 0.55, 0.7, 0.2, 0.6, 0.45, 0.7, 0.35];
    let lastS = 0;
    let pending: { atMs: number; s: number; sentMs: number } | null = null;
    let sent = 0;
    let frozenFrames = 0;
    let previousS = -1;
    const endMs = 60_000;
    for (let nowMs = 0; nowMs <= endMs; nowMs += 1) {
      if (pending !== null && nowMs >= pending.atMs) {
        lastS = pending.s;
        clock.answered((nowMs - pending.sentMs) / 1000);
        pending = null;
      }
      if (nowMs % 40 === 0 && pending === null) {
        const dtS = clock.stepS(nowMs, lastS);
        if (dtS !== null) {
          pending = { atMs: nowMs + 1000 * delays[sent % delays.length], s: lastS + dtS, sentMs: nowMs };
          sent += 1;
        }
      }
      if (nowMs % 17 === 0) {
        const s = clock.drawnS(nowMs, 0, lastS);
        if (nowMs > 2000 && s === previousS) frozenFrames += 1;
        previousS = s;
      }
    }
    expect(clock.drawnS(endMs, 0, lastS) / (endMs / 1000)).toBeGreaterThan(0.97);
    expect(frozenFrames).toBeLessThan(0.02 * (endMs / 17));
  });
});
