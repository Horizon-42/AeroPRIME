import { afterEach, describe, expect, it, vi } from "vitest";
import {
  fetchFlyCatalog,
  resetPilotSimulation,
  stepPilotSimulation,
  type PilotCommand,
  type PilotResetState,
} from "../pilotClient";
import { FLY_CATALOG } from "./aircraftCatalog.fixture";

const state: PilotResetState = {
  lon: -78.79,
  lat: 35.87,
  altM: 1500,
  speedMps: 120,
  headingDeg: 30,
  flightPathDeg: 0,
  massKg: 69309,
  aircraftType: "B38M",
};

const command: PilotCommand = { thrustFraction: 0.3, bankDeg: 20, loadFactor: 1.1 };

const snapshot = {
  ok: true,
  elapsedS: 0.2,
  state,
  command,
  actuators: { thrustFraction: 0.3, bankDeg: 2.1, loadFactor: 1.02 },
  thrustN: 66780,
  thrustCeilingFraction: 0.62,
  aero: {
    liftCoefficient: 0.41,
    dragCoefficient: 0.03,
    actualLoadFactor: 1.02,
  },
  utcS: null,
  wind: {
    kind: "uniform",
    eastMps: 10,
    northMps: 0,
    fromDeg: 270,
    speedMps: 10,
    headwindMps: -5,
    crosswindMps: 8.66,
    groundSpeedMps: 128.9,
    trackDeg: 34.2,
  },
};
const wind = { kind: "uniform", fromDeg: 270, speedMps: 10 } as const;

describe("pilotClient", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("posts the reset payload of /simulation/reset and reads the command and the actuators apart", async () => {
    const fetchMock = mockFetch(snapshot);

    const result = await resetPilotSimulation(state, command, wind);

    expect(result).toEqual(snapshot);
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8765/simulation/reset",
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ state, command, wind }),
      }),
    );
  });

  it("posts the step payload of /simulation/step: the command, the frame dt and the integrator dt", async () => {
    const fetchMock = mockFetch(snapshot);

    await stepPilotSimulation(command, 0.2, 0.1);

    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8765/simulation/step",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ command, dtS: 0.2, integratorDtS: 0.1 }),
      }),
    );
  });

  it("refuses a snapshot without the wind, or with an unknown kind of wind, by name", async () => {
    const { wind: _wind, ...withoutWind } = snapshot;
    mockFetch(withoutWind);
    await expect(stepPilotSimulation(command, 0.2, 0.1)).rejects.toThrow("missing wind");
    mockFetch({ ...snapshot, wind: { ...snapshot.wind, kind: "gusty" } });
    await expect(stepPilotSimulation(command, 0.2, 0.1)).rejects.toThrow("invalid wind kind gusty");
  });

  it("refuses a snapshot without the flight's UTC time (null when it flies no recorded wind)", async () => {
    const { utcS: _utcS, ...withoutTime } = snapshot;
    mockFetch(withoutTime);
    await expect(stepPilotSimulation(command, 0.2, 0.1)).rejects.toThrow("invalid utcS");
    mockFetch({ ...snapshot, utcS: 1_779_084_000 });
    expect((await stepPilotSimulation(command, 0.2, 0.1)).utcS).toBe(1_779_084_000);
  });

  it("refuses a snapshot without the actuators by name", async () => {
    const { actuators: _actuators, ...withoutActuators } = snapshot;
    mockFetch(withoutActuators);

    await expect(stepPilotSimulation(command, 0.2, 0.1)).rejects.toThrow("missing actuators");
  });

  it("loads the catalog: the offered types, the default one and the actuators' limits", async () => {
    const fetchMock = mockFetch({ ok: true, ...FLY_CATALOG });

    const result = await fetchFlyCatalog();

    expect(result).toEqual(FLY_CATALOG);
    expect(fetchMock).toHaveBeenCalledWith("http://127.0.0.1:8765/simulation/aircraft");
  });

  it("refuses a catalog whose default type is not offered, or a type of no size class", async () => {
    mockFetch({ ok: true, ...FLY_CATALOG, defaultAircraft: "A320" });
    await expect(fetchFlyCatalog()).rejects.toThrow("defaultAircraft A320 is not offered");

    mockFetch({ ok: true, ...FLY_CATALOG, aircraft: [{ ...FLY_CATALOG.aircraft[0], sizeClass: "huge" }] });
    await expect(fetchFlyCatalog()).rejects.toThrow("invalid sizeClass huge");
  });

  it("throws the server error message when the response is not ok", async () => {
    // This keeps Python validation errors visible in the Fly panel.
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ ok: false, error: "dtS must be finite" }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      }),
    ));

    await expect(stepPilotSimulation(command, Number.NaN, 0.1)).rejects.toThrow(
      "dtS must be finite",
    );
  });
});

function mockFetch(payload: unknown) {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(JSON.stringify(payload), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}
