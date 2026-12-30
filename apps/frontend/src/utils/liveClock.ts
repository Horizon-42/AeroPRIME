/**
 * liveClock.ts
 * ------------
 * The instant Fly's live flight is drawn at (the user, 2026-11-04: the aircraft jerked — it was put at each answer of the
 * backend, about 8 a second at uneven times, and stood still between them).
 *
 * The page asks the backend for the flight step by step; the aircraft is drawn every frame between the answers
 * (`data/aircraftPose.ts`) at a clock that runs on WALL time from the instant it last drew. The clock never runs past the
 * newest answer: there it stops and waits (an answer late), and runs on from there when the next answer comes — so the
 * flight is drawn at real time and never jumps forward. A pause holds the clock where it is; a resume runs it on from
 * there.
 *
 * The page asks for the next step whenever the newest answer is less than `LIVE_LEAD_S` plus the longest of the last
 * `ROUND_TRIPS_KEPT` requests' round trips (`answered`) ahead of the drawn instant, and asks for what is missing (`stepS`): in `LIVE_STEP_S` steps, at most `LIVE_MOST_STEP_S`.
 * The round trip is added because the clock runs on while a request is answered: slow answers (the page's own work or a
 * busy machine: 140–700 ms measured in the browser on 2026-11-04, against 1.5 ms in the backend) then still keep the
 * flight at real time instead of letting the clock use up the lead and wait.
 */

/** The flight time of one step (s): the finest the page asks for. */
export const LIVE_STEP_S = 0.2;
/** The most the page asks for in one request (s). */
export const LIVE_MOST_STEP_S = 1.0;
/** How far the newest answer is kept ahead of the drawn instant (s of flight): a command is flown from that far on. */
export const LIVE_LEAD_S = 0.6;
/** The requests whose round trips are kept: the longest of them is added to the lead. */
export const ROUND_TRIPS_KEPT = 8;

export class LiveClock {
  /** The instant drawn at a wall time (ms, `performance.now()`); null: nothing drawn yet. */
  private anchor: { s: number; ms: number } | null = null;
  private held = false;
  private roundTripsS: number[] = [];

  private run(nowMs: number): number | null {
    if (this.anchor === null) return null;
    return this.held ? this.anchor.s : this.anchor.s + (nowMs - this.anchor.ms) / 1000;
  }

  /** The instant drawn at wall time ``nowMs`` on answers from ``firstS`` to ``lastS``: the clock run on, stopped at
   *  ``lastS``; at ``lastS`` when nothing was drawn yet, at ``firstS`` when the clock is before it (a new flight). */
  drawnS(nowMs: number, firstS: number, lastS: number): number {
    const run = this.run(nowMs) ?? lastS;
    if (run >= firstS && run < lastS) return run;
    const s = run < firstS ? firstS : lastS;
    this.anchor = { s, ms: nowMs };
    return s;
  }

  /** Holds the clock at the instant it has reached at ``nowMs`` (a pause). */
  hold(nowMs: number): void {
    const run = this.run(nowMs);
    if (run !== null) this.anchor = { s: run, ms: nowMs };
    this.held = true;
  }

  /** A request answered ``roundTripS`` after it was sent. */
  answered(roundTripS: number): void {
    this.roundTripsS = [...this.roundTripsS.slice(1 - ROUND_TRIPS_KEPT), roundTripS];
  }

  /** Forgets the instant drawn (a new flight): the next frame draws its newest answer. */
  restart(): void {
    this.anchor = null;
  }

  /** Runs the clock on from where it was held, from ``nowMs`` (a resume). */
  release(nowMs: number): void {
    if (this.held && this.anchor !== null) this.anchor = { s: this.anchor.s, ms: nowMs };
    this.held = false;
  }

  /** The flight time the page asks for at wall time ``nowMs``, its newest answer at ``lastS``: what the lead and the
   *  longest kept round trip miss, in whole steps, at least one and at most `LIVE_MOST_STEP_S`; null while they hold. */
  stepS(nowMs: number, lastS: number): number | null {
    const run = this.run(nowMs);
    if (run === null) return LIVE_STEP_S;
    const missing = LIVE_LEAD_S + Math.max(0, ...this.roundTripsS) - (lastS - run);
    if (missing <= 0) return null;
    const steps = Math.max(1, Math.ceil(missing / LIVE_STEP_S - 1e-9));
    return Math.min(LIVE_MOST_STEP_S, steps * LIVE_STEP_S);
  }
}
