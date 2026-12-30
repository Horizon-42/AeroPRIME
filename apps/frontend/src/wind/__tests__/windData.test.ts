import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DRAWN_HEIGHTS_M,
  fetchWindProfile,
  NoRecordedWind,
  parseWindProfile,
  uniformProfile,
  windOf,
  windTimeBucket,
} from "../windData";

/** A backend answer: every grid height 0–5,000 m, the wind known up to 2,800 m. */
function answer() {
  const layers = [];
  for (let h = 0; h <= 5000; h += 100) {
    layers.push({
      heightM: h,
      wind: h <= 2800 ? { eastMps: h / 100, northMps: -1, fromDeg: 300, speedMps: Math.hypot(h / 100, 1) } : null,
    });
  }
  return { ok: true, airport: "KSMF", utcS: 1_779_084_000, layers };
}

describe("windData", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("a wind from a direction moves the air the other way (mirror of wind.field.wind_vector)", () => {
    const west = windOf(270, 10);
    expect(west.eastMps).toBeCloseTo(10, 12);
    expect(west.northMps).toBeCloseTo(0, 12);
    const north = windOf(0, 5);
    expect(north.eastMps).toBeCloseTo(0, 12);
    expect(north.northMps).toBeCloseTo(-5, 12);
    expect(windOf(135, 7)).toMatchObject({ fromDeg: 135, speedMps: 7 });
  });

  it("keeps the drawn heights of an answer, unknown heights null", () => {
    const profile = parseWindProfile(answer());
    expect(profile.layers.map((l) => l.heightM)).toEqual([...DRAWN_HEIGHTS_M]);
    expect(profile.layers[0].wind?.eastMps).toBe(3);
    expect(profile.layers[profile.layers.length - 1].wind).toBeNull();          // 3,600 m: not recorded
  });

  it("refuses an answer without a drawn height, or with a broken wind", () => {
    const missing = answer();
    missing.layers = missing.layers.filter((l) => l.heightM !== 900);
    expect(() => parseWindProfile(missing)).toThrow("no height 900 m");
    const broken = answer() as { layers: { wind: unknown }[] };
    broken.layers[3].wind = { eastMps: 1 };
    expect(() => parseWindProfile(broken)).toThrow("invalid northMps");
  });

  it("a set wind is the same at every drawn height", () => {
    const profile = uniformProfile(windOf(90, 4));
    expect(profile.layers).toHaveLength(DRAWN_HEIGHTS_M.length);
    expect(new Set(profile.layers.map((l) => l.wind?.speedMps))).toEqual(new Set([4]));
  });

  it("asks once a minute of the shown time and keeps the answer; a 404 says no recorded wind", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify(answer()), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const t = 1_779_084_017;
    await fetchWindProfile("KSMF", t);
    await fetchWindProfile("KSMF", t + 30);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0]).toEqual([`http://127.0.0.1:8765/wind/profile?airport=KSMF&utcS=${windTimeBucket(t)}`]);
    expect(windTimeBucket(t)).toBe(1_779_084_000);

    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ ok: false, error: "no recorded wind for KJFK" }),
      { status: 404 })));
    await expect(fetchWindProfile("KJFK", t)).rejects.toBeInstanceOf(NoRecordedWind);
  });
});
