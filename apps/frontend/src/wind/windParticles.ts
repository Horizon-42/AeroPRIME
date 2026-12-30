/**
 * The drawn wind as drifting streaks: in each drawn height a fixed number of particles over a disc around the airport,
 * each moving with that height's wind (sped up `ANIMATION_SPEEDUP` times: one second on screen is a minute of wind),
 * fading in and out over a short life and born again at a random point of the disc. The colour says the speed
 * (`windSpeedColor`, one scale for the 3D view and the legend). Pure: the Cesium layer (`useWindLayer`) only draws it.
 */

export interface WindParticle {
  layer: number;
  /** East and north of the airport, m. */
  x: number;
  y: number;
  ageS: number;
  lifeS: number;
}

/** Particles in each drawn height. */
export const PARTICLES_PER_LAYER = 260;
/** The disc the particles fly in, m from the airport. */
export const WIND_DISC_RADIUS_M = 32_000;
/** One second on screen moves a particle as far as the wind moves the air in this many seconds. */
export const ANIMATION_SPEEDUP = 60;
const LIFE_MIN_S = 3;
const LIFE_MAX_S = 7;
const FADE_IN = 0.2;
const FADE_OUT = 0.3;

export type Random = () => number;

function bornAt(particle: WindParticle, random: Random, ageS = 0): void {
  // uniform over the disc: the radius goes with the square root
  const r = WIND_DISC_RADIUS_M * Math.sqrt(random());
  const theta = 2 * Math.PI * random();
  particle.x = r * Math.cos(theta);
  particle.y = r * Math.sin(theta);
  particle.lifeS = LIFE_MIN_S + (LIFE_MAX_S - LIFE_MIN_S) * random();
  particle.ageS = ageS;
}

/** ``layers`` × `PARTICLES_PER_LAYER` particles, their ages spread so they do not fade together. */
export function makeParticles(layers: number, random: Random = Math.random): WindParticle[] {
  const particles: WindParticle[] = [];
  for (let layer = 0; layer < layers; layer += 1) {
    for (let k = 0; k < PARTICLES_PER_LAYER; k += 1) {
      const particle: WindParticle = { layer, x: 0, y: 0, ageS: 0, lifeS: 1 };
      bornAt(particle, random);
      particle.ageS = particle.lifeS * random();
      particles.push(particle);
    }
  }
  return particles;
}

/** The particles ``dtS`` seconds of screen time on: moved by their height's wind (east, north m/s; null: still), a
 * particle past its life or out of the disc born again. */
export function advanceParticles(
  particles: WindParticle[],
  winds: ReadonlyArray<{ eastMps: number; northMps: number } | null>,
  dtS: number,
  random: Random = Math.random,
): void {
  for (const particle of particles) {
    const wind = winds[particle.layer];
    if (wind) {
      particle.x += wind.eastMps * ANIMATION_SPEEDUP * dtS;
      particle.y += wind.northMps * ANIMATION_SPEEDUP * dtS;
    }
    particle.ageS += dtS;
    if (particle.ageS > particle.lifeS || Math.hypot(particle.x, particle.y) > WIND_DISC_RADIUS_M) {
      bornAt(particle, random);
    }
  }
}

/** A particle's opacity, 0–1: rising over the first part of its life, falling over the last. */
export function particleOpacity(particle: WindParticle): number {
  const t = particle.ageS / particle.lifeS;
  return Math.max(0, Math.min(1, t / FADE_IN, (1 - t) / FADE_OUT));
}

/** The streak's length on the ground, m: as far as the air moves in two seconds on screen, at least 400 m. */
export function streakLengthM(speedMps: number): number {
  return Math.max(400, speedMps * ANIMATION_SPEEDUP * 2);
}

/** The speed scale (m/s → colour): calm cyan through green and yellow to red at 30 m/s and above. */
export const WIND_SPEED_STOPS: ReadonlyArray<readonly [number, string]> = [
  [0, "#a5f3fc"],
  [5, "#5eead4"],
  [10, "#a3e635"],
  [15, "#facc15"],
  [20, "#fb923c"],
  [30, "#f43f5e"],
];
export const WIND_SPEED_SCALE_MAX_MPS = 30;

function rgbOf(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** The colour of ``speedMps`` on the scale, as `[r, g, b]` 0–255 (linear between the stops, the last above them). */
export function windSpeedColor(speedMps: number): [number, number, number] {
  const stops = WIND_SPEED_STOPS;
  if (speedMps <= stops[0][0]) return rgbOf(stops[0][1]);
  for (let k = 1; k < stops.length; k += 1) {
    const [s1, c1] = stops[k];
    if (speedMps <= s1) {
      const [s0, c0] = stops[k - 1];
      const a = (speedMps - s0) / (s1 - s0);
      const [r0, g0, b0] = rgbOf(c0);
      const [r1, g1, b1] = rgbOf(c1);
      return [r0 + a * (r1 - r0), g0 + a * (g1 - g0), b0 + a * (b1 - b0)].map(Math.round) as [number, number, number];
    }
  }
  return rgbOf(stops[stops.length - 1][1]);
}

/** The scale as a CSS gradient from 0 to `WIND_SPEED_SCALE_MAX_MPS` (the legend's bar). */
export function windSpeedGradientCss(): string {
  const parts = WIND_SPEED_STOPS.map(([s, c]) => `${c} ${(100 * s) / WIND_SPEED_SCALE_MAX_MPS}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}
