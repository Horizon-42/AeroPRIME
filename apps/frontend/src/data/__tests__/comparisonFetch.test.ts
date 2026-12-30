import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  COMPARISON_PACKETS_PATH,
  fetchComparisonIndex,
  fetchComparisonPackets,
  forgetComparisonIndexes,
} from "../comparisonFetch";
import { AEROVIZ_BACKEND_URL } from "../../pilot/pilotClient";

const fetchMock = vi.fn();

const answer = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

beforeEach(() => {
  forgetComparisonIndexes();
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => vi.unstubAllGlobals());

describe("fetchComparisonIndex", () => {
  it("downloads a category's index once for every reader, and gives each the same object", async () => {
    fetchMock.mockImplementation(() => answer({ groups: [] }));
    const read = await Promise.all([1, 2, 3, 4].map(() => fetchComparisonIndex("KRDU", "runway")));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe("/published/airports/KRDU/comparison/runway/comparison_index.json");
    expect(new Set(read).size).toBe(1);
  });

  it("asks a failed index again", async () => {
    fetchMock.mockImplementationOnce(() => answer({ error: "boom" }, 500)).mockImplementation(() => answer({ groups: [] }));
    await expect(fetchComparisonIndex("KRDU", "runway")).rejects.toThrow("HTTP 500");
    await expect(fetchComparisonIndex("KRDU", "runway")).resolves.toEqual({ groups: [] });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("keeps the last four categories read, the most recently read last", async () => {
    fetchMock.mockImplementation(() => answer({ groups: [] }));
    for (const category of ["a", "b", "c", "d"]) await fetchComparisonIndex("KRDU", category);
    await fetchComparisonIndex("KRDU", "a");          // read again: now the most recent
    await fetchComparisonIndex("KRDU", "e");          // a fifth: the oldest (b) goes
    expect(fetchMock).toHaveBeenCalledTimes(5);
    await fetchComparisonIndex("KRDU", "a");
    expect(fetchMock).toHaveBeenCalledTimes(5);
    await fetchComparisonIndex("KRDU", "b");
    expect(fetchMock).toHaveBeenCalledTimes(6);
  });
});

describe("fetchComparisonPackets", () => {
  it("asks the backend for the file's packets of the ids, with the page's abort signal", async () => {
    fetchMock.mockImplementation(() => answer([{ id: "document" }, { id: "opt-a" }]));
    const signal = new AbortController().signal;
    const packets = await fetchComparisonPackets({ airportCode: "KRDU", categoryDir: "runway" },
      "comparison_KRDU_05L_x.czml", ["ref-a", "opt-a"], signal);
    expect(packets).toEqual([{ id: "document" }, { id: "opt-a" }]);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe(`${AEROVIZ_BACKEND_URL.replace(/\/+$/, "")}${COMPARISON_PACKETS_PATH}`);
    expect(init.method).toBe("POST");
    expect(init.signal).toBe(signal);
    expect(JSON.parse(init.body as string)).toEqual({
      airport: "KRDU", category: "runway", file: "comparison_KRDU_05L_x.czml", ids: ["ref-a", "opt-a"] });
  });
});
