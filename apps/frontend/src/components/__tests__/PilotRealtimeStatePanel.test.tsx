import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import PilotRealtimeStatePanel from "../PilotRealtimeStatePanel";
import type { PilotSnapshot } from "../../pilot/pilotClient";

const snapshot: PilotSnapshot = {
  ok: true,
  elapsedS: 12.4,
  state: {
    lon: -114.05,
    lat: 51.02,
    altM: 1234,
    speedMps: 121.5,
    headingDeg: -14.2,
    flightPathDeg: 2.25,
    massKg: 69309,
    aircraftType: "B38M",
  },
  command: { thrustFraction: 0.35, bankDeg: 20, loadFactor: 1.1 },
  actuators: { thrustFraction: 0.3, bankDeg: 12.5, loadFactor: 1.05 },
  thrustN: 66780,
  thrustCeilingFraction: 0.62,
  aero: {
    liftCoefficient: 0.412,
    dragCoefficient: 0.038,
    actualLoadFactor: 1.234,
  },
  utcS: null,
  wind: null,
};

describe("PilotRealtimeStatePanel", () => {
  beforeEach(() => {
    document.body.innerHTML = '<div class="cesium-overlay-container"></div>';
  });

  it("renders the realtime readouts into the overlay container", async () => {
    const { container } = render(
      <PilotRealtimeStatePanel snapshot={snapshot} visible={true} />,
    );

    const panel = await screen.findByRole("complementary", {
      name: "Realtime aircraft state",
    });
    const overlay = document.querySelector(".cesium-overlay-container");

    expect(overlay?.contains(panel)).toBe(true);
    expect(container.contains(panel)).toBe(false);
    expect(screen.getByText("Live State")).toBeTruthy();
    expect(screen.getByText("Altitude")).toBeTruthy();
    // the simulator's ψ shown as the compass heading (90 − ψ): ψ −14.2 → 104°
    expect(screen.getByText("Heading")).toBeTruthy();
    expect(screen.getByText("104°")).toBeTruthy();
    expect(screen.getByText("Path Angle")).toBeTruthy();
    expect(screen.getByText("Lift n")).toBeTruthy();
    expect(screen.getByText("Drag Coefficient")).toBeTruthy();
    expect(screen.getByText("1234 m")).toBeTruthy();
    expect(screen.getByText("1.234 g")).toBeTruthy();
  });

  it("shows the command as set and the actuators as they are, the thrust against its ceiling", async () => {
    render(<PilotRealtimeStatePanel snapshot={snapshot} visible={true} />);

    expect(await screen.findByText("thrust 35.0 % | bank 20.0° | n 1.10")).toBeTruthy();
    expect(screen.getByText("30.0 % (66.8 kN) | ceiling 62.0 %")).toBeTruthy();
    expect(screen.getByText("12.5°")).toBeTruthy();
    expect(screen.getByText("1.050 g")).toBeTruthy();
  });

  it("shows the wind where the aircraft is: from where and how strong, on the heading, and over the ground", async () => {
    render(
      <PilotRealtimeStatePanel
        snapshot={{
          ...snapshot,
          wind: {
            kind: "field", eastMps: 8, northMps: 0, fromDeg: 270, speedMps: 8, headwindMps: -2.1,
            crosswindMps: -7.7, groundSpeedMps: 128.3, trackDeg: 101.6,
          },
        }}
        visible={true}
      />,
    );
    expect(await screen.findByText("Airspeed")).toBeTruthy();
    expect(screen.getByText("from 270° · 8.0 m/s")).toBeTruthy();
    expect(screen.getByText("tail 2.1 m/s · cross 7.7 m/s from right")).toBeTruthy();
    expect(screen.getByText("128.3 m/s · track 102°")).toBeTruthy();
  });

  it("says none in still air and shows no wind rows in a comparison playback", async () => {
    const still = {
      kind: "none" as const, eastMps: 0, northMps: 0, fromDeg: 0, speedMps: 0, headwindMps: 0, crosswindMps: 0,
      groundSpeedMps: 121.5, trackDeg: 104,
    };
    const { unmount } = render(<PilotRealtimeStatePanel snapshot={{ ...snapshot, wind: still }} visible={true} />);
    expect(await screen.findByText("none")).toBeTruthy();
    expect(screen.queryByText("Ground")).toBeNull();
    unmount();
    render(<PilotRealtimeStatePanel snapshot={snapshot} visible={true} />);
    expect(screen.queryByText("Wind")).toBeNull();
  });

  it("stays hidden when simulation is not flying", () => {
    render(<PilotRealtimeStatePanel snapshot={snapshot} visible={false} />);

    expect(
      screen.queryByRole("complementary", { name: "Realtime aircraft state" }),
    ).toBeNull();
  });

  it("overlays A/C/D deviations vs B in compare mode, keeping B as the main value", async () => {
    const systems = [
      { key: "A", label: "A · fixed tangent", colorRgba: [244, 114, 22, 240] as [number, number, number, number], isReference: false },
      { key: "B", label: "B · reference", colorRgba: [226, 232, 240, 245] as [number, number, number, number], isReference: true },
      { key: "C", label: "C · geodetic", colorRgba: [56, 189, 248, 240] as [number, number, number, number], isReference: false },
      { key: "D", label: "D · no transport", colorRgba: [250, 204, 21, 240] as [number, number, number, number], isReference: false },
    ];
    render(
      <PilotRealtimeStatePanel
        snapshot={snapshot}
        visible={true}
        comparisonDeltas={{
          A: { horiz: 335.2, alt: -3.4, head: 0.14, speed: 0.2, fpa: 0.27 },
          C: { horiz: 0.03, alt: 0, head: 0, speed: 0, fpa: 0 },
          D: { horiz: 145.6, alt: -5.1, head: 0.08, speed: -0.1, fpa: -0.12 },
        }}
        comparisonSystems={systems}
      />,
    );

    // The main value is still the reference B's state (altitude here).
    expect(await screen.findByText("1234 m")).toBeTruthy();
    // The new horizontal-error row appears (B is the zero reference).
    expect(screen.getByText("Horizontal Error (vs B)")).toBeTruthy();

    const chips = Array.from(
      document.querySelectorAll<HTMLElement>(".pilot-realtime-delta"),
    );
    // Altitude row carries the signed A delta (-3.4), tinted with A's colour.
    const altA = chips.find((c) => c.textContent?.includes("-3.4"));
    expect(altA?.textContent).toContain("A");
    expect(altA?.style.color).toBe("rgb(244, 114, 22)");

    // Horizontal deltas are magnitudes (no sign); large values drop decimals
    // (335.2 → "335", 145.6 → "146").
    expect(chips.find((c) => c.textContent?.includes("335"))?.textContent).toContain("A");
    expect(chips.find((c) => c.textContent?.includes("146"))?.textContent).toContain("D");

    // Flight-path-angle deltas are signed: A +0.27, D -0.12.
    expect(chips.find((c) => c.textContent?.includes("+0.27"))?.textContent).toContain("A");
    expect(chips.find((c) => c.textContent?.includes("-0.12"))?.textContent).toContain("D");

    // B is the reference, so it never gets a delta chip.
    expect(chips.some((c) => c.title === "B · reference")).toBe(false);
  });

  it("does not render delta chips or the horiz-error row when no deltas are given", () => {
    render(<PilotRealtimeStatePanel snapshot={snapshot} visible={true} />);
    expect(screen.queryByText("Horizontal Error (vs B)")).toBeNull();
    expect(document.querySelector(".pilot-realtime-delta")).toBeNull();
  });
});
