import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import WindLegend, { RECORDED_WIND_SOURCE, windFootnote } from "../WindLegend";
import { uniformProfile, windOf, DRAWN_HEIGHTS_M } from "../../wind/windData";
import { utcCaption } from "../../wind/windText";

describe("WindLegend", () => {
  it("lists the drawn heights highest first, each with where the wind is from and its speed", () => {
    const profile = uniformProfile(windOf(270, 12.34));
    profile.layers[profile.layers.length - 1] = { heightM: 3600, wind: null };
    render(<WindLegend shown={{ profile, caption: utcCaption(1_779_084_000), note: null, recorded: true }} />);
    expect(screen.getByText("18 May 2026, 06:00 UTC")).toBeTruthy();
    const rows = screen.getAllByRole("row").map((row) => row.textContent);
    expect(rows).toHaveLength(DRAWN_HEIGHTS_M.length);
    expect(rows[0]).toBe("3,600 mnot recorded");
    expect(rows[1]).toBe("2,400 mfrom 270°12.3 m/s");
    expect(screen.getByText("m/s")).toBeTruthy();
  });

  it("shows only its note when nothing is drawn", () => {
    render(<WindLegend shown={{ profile: null, caption: "No wind", note: "The flight is set to fly without wind.", recorded: false }} />);
    expect(screen.getByText("The flight is set to fly without wind.")).toBeTruthy();
    expect(screen.queryByRole("row")).toBeNull();
  });
});

describe("the wind panel's footnote", () => {
  it("names the recorded wind's source, and only for the recorded wind", () => {
    const profile = uniformProfile(windOf(270, 5));
    render(<WindLegend shown={{ profile, caption: "x", note: null, recorded: true }} />);
    const foot = screen.getByText(windFootnote(true));
    expect(foot.textContent).toContain(RECORDED_WIND_SOURCE);
    expect(RECORDED_WIND_SOURCE).toContain("MADIS");
    expect(windFootnote(false)).not.toContain(RECORDED_WIND_SOURCE);
    // two lines at the narrowest column (about 37 characters a line at 10 px); the CSS clamps it too
    expect(windFootnote(true).length).toBeLessThanOrEqual(74);
  });
});

describe("trainingUtcS", () => {
  it("is the flight's entry time plus the flight time", async () => {
    const { trainingUtcS } = await import("../../wind/windSource");
    expect(trainingUtcS("2026-07-06T11:00:00Z", 90)).toBe(Date.UTC(2026, 6, 6, 11, 1, 30) / 1000);
  });
});

describe("flightUtcS", () => {
  it("puts the Evaluate clock on the selected recorded flight's UTC: its landing less its duration, plus the clock", async () => {
    const { flightUtcS } = await import("../../wind/windSource");
    const { landingUtcSOfKey } = await import("../../utils/flightKey");
    const key = "MXY408_23L_a282e5_20260706T110924Z";
    expect(landingUtcSOfKey(key)).toBe(Date.UTC(2026, 6, 6, 11, 9, 24) / 1000);
    expect(landingUtcSOfKey("group-17")).toBeNull();
    const flights = { [key]: { durationS: 384, callsign: "MXY408" } };
    expect(flightUtcS(key, flights, 384)).toBe(landingUtcSOfKey(key));
    expect(flightUtcS(key, flights, 0)).toBe((landingUtcSOfKey(key) as number) - 384);
    expect(flightUtcS("group-17", flights, 0)).toBeNull();
    expect(flightUtcS(null, flights, 0)).toBeNull();
  });
});
