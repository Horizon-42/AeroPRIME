import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchTrafficArrivals, isTrafficArrivals } from "../trafficArrivals";

const arrival = { flightKey: "K", callsign: "AAL1", runway: "05L", type: "A320", entryUtc: "x", landingUtc: "y" };

function respond(body: unknown) {
  const fetchMock = vi.fn(async (_url: string) => ({
    ok: true, status: 200, headers: new Headers({ "content-type": "application/json" }),
    json: async () => body, text: async () => JSON.stringify(body),
  }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => vi.unstubAllGlobals());

describe("the arrivals of a day", () => {
  it("accepts what the backend sends", () => {
    expect(isTrafficArrivals({ airport: "KRDU", date: "2026-05-21", arrivals: [arrival, { ...arrival, type: null }] })).toBe(true);
    // a flight the roster has no callsign of must not refuse the whole day
    expect(isTrafficArrivals({ airport: "KRDU", date: "2026-05-29", arrivals: [arrival, { ...arrival, callsign: null }] })).toBe(true);
  });

  it("refuses what it does not", () => {
    expect(isTrafficArrivals({ airport: "KRDU", date: "d", arrivals: [{ ...arrival, runway: 5 }] })).toBe(false);
    expect(isTrafficArrivals({ airport: "KRDU", date: "d", arrivals: [{ ...arrival, callsign: 12 }] })).toBe(false);
    expect(isTrafficArrivals({ airport: "KRDU", date: "d", arrivals: [{ ...arrival, callsign: undefined }] })).toBe(false);
    expect(isTrafficArrivals({ airport: "KRDU", arrivals: [] })).toBe(false);
  });

  it("asks for a day's arrivals of an airport", async () => {
    const mock = respond({ airport: "KRDU", date: "2026-05-21", arrivals: [arrival] });
    const found = await fetchTrafficArrivals("KRDU", "2026-05-21");
    expect(String(mock.mock.calls[0][0])).toMatch(/\/traffic\/arrivals\?airport=KRDU&date=2026-05-21$/);
    expect(found.arrivals).toHaveLength(1);
  });

  it("refuses an answer that is not an arrivals list", async () => {
    respond({ airport: "KRDU", arrivals: [] });
    await expect(fetchTrafficArrivals("KRDU", "2026-05-21")).rejects.toThrow("is not a traffic arrivals list");
  });
});
