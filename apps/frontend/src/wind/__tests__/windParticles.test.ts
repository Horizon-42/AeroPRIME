import { describe, expect, it } from "vitest";
import {
  advanceParticles,
  ANIMATION_SPEEDUP,
  makeParticles,
  PARTICLES_PER_LAYER,
  particleOpacity,
  streakLengthM,
  WIND_DISC_RADIUS_M,
  windSpeedColor,
} from "../windParticles";

/** A fixed sequence for the particles' births. */
function seeded(seed = 7): () => number {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
}

describe("windParticles", () => {
  it("spreads each height's particles over the disc", () => {
    const particles = makeParticles(3, seeded());
    expect(particles).toHaveLength(3 * PARTICLES_PER_LAYER);
    expect(particles.every((p) => Math.hypot(p.x, p.y) <= WIND_DISC_RADIUS_M)).toBe(true);
    expect(particles.filter((p) => p.layer === 2)).toHaveLength(PARTICLES_PER_LAYER);
  });

  it("moves a particle with its own height's wind, sped up; a height without wind holds still", () => {
    const particles = makeParticles(2, seeded()).filter((p) => p.ageS + 0.1 < p.lifeS && Math.hypot(p.x, p.y) < 20_000);
    const before = particles.map((p) => ({ ...p }));
    advanceParticles(particles, [{ eastMps: 10, northMps: -5 }, null], 0.1, seeded(3));
    particles.forEach((p, k) => {
      const dx = p.layer === 0 ? 10 * ANIMATION_SPEEDUP * 0.1 : 0;
      const dy = p.layer === 0 ? -5 * ANIMATION_SPEEDUP * 0.1 : 0;
      expect(p.x).toBeCloseTo(before[k].x + dx, 9);
      expect(p.y).toBeCloseTo(before[k].y + dy, 9);
    });
  });

  it("gives a particle past its life or out of the disc a new birth inside it", () => {
    const particles = makeParticles(1, seeded());
    particles[0].ageS = particles[0].lifeS;
    particles[1].x = WIND_DISC_RADIUS_M * 2;
    advanceParticles(particles, [{ eastMps: 0, northMps: 0 }], 0.01, seeded(5));
    expect(particles[0].ageS).toBe(0);
    expect(Math.hypot(particles[1].x, particles[1].y)).toBeLessThanOrEqual(WIND_DISC_RADIUS_M);
  });

  it("fades a particle in and out", () => {
    const p = { layer: 0, x: 0, y: 0, ageS: 0, lifeS: 10 };
    expect(particleOpacity(p)).toBe(0);
    expect(particleOpacity({ ...p, ageS: 5 })).toBe(1);
    expect(particleOpacity({ ...p, ageS: 10 })).toBe(0);
  });

  it("colours by speed from calm cyan to red at the scale's top, and lengthens a streak with the speed", () => {
    expect(windSpeedColor(0)).toEqual([0xa5, 0xf3, 0xfc]);
    expect(windSpeedColor(30)).toEqual([0xf4, 0x3f, 0x5e]);
    expect(windSpeedColor(55)).toEqual([0xf4, 0x3f, 0x5e]);
    expect(windSpeedColor(12.5)).not.toEqual(windSpeedColor(10));
    expect(streakLengthM(1)).toBe(400);
    expect(streakLengthM(20)).toBeGreaterThan(streakLengthM(10));
  });
});
