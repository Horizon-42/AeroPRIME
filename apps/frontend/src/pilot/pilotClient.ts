/**
 * The Fly view's live flight and aircraft catalog (`apps/aeroviz_backend/simulation_backend.py`, `fly_aircraft.py`): the
 * two-tier executor's C++ plant (three first-order actuators behind the point mass) on the type's openap airframe at
 * its landing mass. The pilot sets three commands; the backend flies them under the optimizer's and the executor's
 * limits and answers with the actuators as they are.
 */

import { isRecord, readNumber, readRecord, readString } from "./responseValidators";

/** The pilot's three commands, or the actuators' three values, in the same units. */
export interface PilotCommand {
  /** Thrust as a fraction of the static installed maximum (negative: speed brakes, flaps and gear). */
  thrustFraction: number;
  /** Bank, deg, positive LEFT (the simulator's convention). */
  bankDeg: number;
  loadFactor: number;
}

export type PilotAircraftType = string;

export type AircraftSizeClass = "large" | "medium" | "small";

/** One offered type and every number Fly flies it by (backend `fly_aircraft._entry`). */
export interface PilotAircraftConfig {
  code: PilotAircraftType;
  name: string;
  sizeClass: AircraftSizeClass;
  /** The flown mass: the published maximum landing mass (the scenarios' mass). */
  massKg: number;
  maxTakeoffMassKg: number;
  wingAreaM2: number;
  clMax: number;
  cd0: number;
  k: number;
  stallThreshold: number;
  kStall: number;
  maxThrustN: number;
  bypassRatio: number;
  /** The published approach speed at the flown mass. */
  terminalSpeedKt: number;
  finalApproachMinNm: number;
  finalApproachMaxNm: number;
  finalApproachLateralHalfWidthNm: number;
  finalApproachGlideAngleDeg: number;
  thresholdCrossingHeightM: number;
}

/** The actuators' limits, one set for every type (`simulation/aerodynamic_model/actuators.py`). */
export interface PilotLimits {
  thrustFraction: [number, number];
  maxBankDeg: number;
  loadFactor: [number, number];
  rollRateDegS: number;
  timeConstantsS: { thrust: number; bank: number; loadFactor: number };
}

export interface FlyCatalog {
  aircraft: PilotAircraftConfig[];
  /** The type Fly opens with (one of `aircraft`). */
  defaultAircraft: PilotAircraftType;
  limits: PilotLimits;
}

export interface PilotResetState {
  lon: number;
  lat: number;
  altM: number;
  speedMps: number;
  /** ψ, math-ENU (0 = East, counter-clockwise), deg. */
  headingDeg: number;
  flightPathDeg: number;
  massKg: number;
  aircraftType: PilotAircraftType;
}

/** The wind a flight is in (backend `simulation_backend.read_wind`): none; one wind everywhere (FROM a compass
 * direction); the airport's recorded wind from a UTC start time on. */
export type PilotWindSetting =
  | { kind: "none" }
  | { kind: "uniform"; fromDeg: number; speedMps: number }
  | { kind: "field"; airport: string; startUtcS: number };

/** The wind where the aircraft is (backend `format_wind`) and its ground velocity. */
export interface PilotWindReadout {
  kind: PilotWindSetting["kind"];
  eastMps: number;
  northMps: number;
  fromDeg: number;
  speedMps: number;
  /** On the heading: positive against the nose. */
  headwindMps: number;
  /** On the heading: positive when the wind comes from the left. */
  crosswindMps: number;
  groundSpeedMps: number;
  /** Compass track over the ground, deg. */
  trackDeg: number;
}

export interface PilotSnapshot {
  ok: true;
  elapsedS: number;
  state: PilotResetState;
  /** What the pilot set. */
  command: PilotCommand;
  /** What the actuators have reached (the point mass flies these). */
  actuators: PilotCommand;
  /** The actual thrust, N. */
  thrustN: number;
  /** The largest thrust fraction at this speed and height. */
  thrustCeilingFraction: number;
  aero: {
    liftCoefficient: number;
    dragCoefficient: number;
    /** The load factor the lift holds (below the actual one once the wing stalls). */
    actualLoadFactor: number;
  };
  /** The flight's UTC time (s) when it flies the recorded wind; null otherwise. */
  utcS: number | null;
  /** The wind where the aircraft is; null in a dynamics-comparison playback (it flies without wind). */
  wind: PilotWindReadout | null;
}

interface PilotErrorResponse {
  ok: false;
  error: string;
}

const DEFAULT_AEROVIZ_BACKEND_PORT = "8765";

function defaultAeroVizBackendUrl(): string {
  const browserHostname = typeof window === "undefined"
    ? ""
    : window.location.hostname;
  const backendHostname = !browserHostname || browserHostname === "localhost"
    ? "127.0.0.1"
    : browserHostname;
  const urlHostname = backendHostname.includes(":") && !backendHostname.startsWith("[")
    ? `[${backendHostname}]`
    : backendHostname;
  const backendPort = import.meta.env.VITE_AEROVIZ_BACKEND_PORT
    || DEFAULT_AEROVIZ_BACKEND_PORT;

  return `http://${urlHostname}:${backendPort}`;
}

export const AEROVIZ_BACKEND_URL =
  import.meta.env.VITE_AEROVIZ_BACKEND_URL || defaultAeroVizBackendUrl();

export async function resetPilotSimulation(
  state: PilotResetState,
  command: PilotCommand,
  wind: PilotWindSetting,
): Promise<PilotSnapshot> {
  return postPilot("/simulation/reset", { state, command, wind });
}

export async function stepPilotSimulation(
  command: PilotCommand,
  dtS: number,
  integratorDtS: number,
): Promise<PilotSnapshot> {
  return postPilot("/simulation/step", { command, dtS, integratorDtS });
}

export async function fetchFlyCatalog(): Promise<FlyCatalog> {
  const response = await fetch(`${AEROVIZ_BACKEND_URL}/simulation/aircraft`);
  const data = await response.json() as unknown;

  if (!response.ok) {
    const message = readPilotError(data) ?? `AeroViz backend returned ${response.status}`;
    throw new Error(message);
  }
  return parseFlyCatalog(data);
}

async function postPilot(path: string, payload: unknown): Promise<PilotSnapshot> {
  const response = await fetch(`${AEROVIZ_BACKEND_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json() as unknown;

  if (!response.ok) {
    const message = readPilotError(data) ?? `AeroViz backend returned ${response.status}`;
    throw new Error(message);
  }
  return parsePilotSnapshot(data);
}

function readPilotError(value: unknown): string | null {
  if (!isRecord(value)) return null;
  const response = value as Partial<PilotErrorResponse>;
  return response.ok === false && typeof response.error === "string"
    ? response.error
    : null;
}

export function parsePilotCommand(value: Record<string, unknown>): PilotCommand {
  return {
    thrustFraction: readNumber(value, "thrustFraction"),
    bankDeg: readNumber(value, "bankDeg"),
    loadFactor: readNumber(value, "loadFactor"),
  };
}

function parsePilotSnapshot(value: unknown): PilotSnapshot {
  if (!isRecord(value) || value.ok !== true) {
    throw new Error("AeroViz backend returned an invalid response");
  }
  const state = readRecord(value, "state");
  const aero = readRecord(value, "aero");
  return {
    ok: true,
    elapsedS: readNumber(value, "elapsedS"),
    state: {
      lon: readNumber(state, "lon"),
      lat: readNumber(state, "lat"),
      altM: readNumber(state, "altM"),
      speedMps: readNumber(state, "speedMps"),
      headingDeg: readNumber(state, "headingDeg"),
      flightPathDeg: readNumber(state, "flightPathDeg"),
      massKg: readNumber(state, "massKg"),
      aircraftType: readString(state, "aircraftType"),
    },
    command: parsePilotCommand(readRecord(value, "command")),
    actuators: parsePilotCommand(readRecord(value, "actuators")),
    thrustN: readNumber(value, "thrustN"),
    thrustCeilingFraction: readNumber(value, "thrustCeilingFraction"),
    aero: {
      liftCoefficient: readNumber(aero, "liftCoefficient"),
      dragCoefficient: readNumber(aero, "dragCoefficient"),
      actualLoadFactor: readNumber(aero, "actualLoadFactor"),
    },
    utcS: value.utcS === null ? null : readNumber(value, "utcS"),
    wind: parseWindReadout(readRecord(value, "wind")),
  };
}

const WIND_KINDS: readonly PilotWindSetting["kind"][] = ["none", "uniform", "field"];

function parseWindReadout(value: Record<string, unknown>): PilotWindReadout {
  const kind = value.kind;
  if (!WIND_KINDS.includes(kind as PilotWindSetting["kind"])) {
    throw new Error(`AeroViz backend response has invalid wind kind ${String(kind)}`);
  }
  return {
    kind: kind as PilotWindSetting["kind"],
    eastMps: readNumber(value, "eastMps"),
    northMps: readNumber(value, "northMps"),
    fromDeg: readNumber(value, "fromDeg"),
    speedMps: readNumber(value, "speedMps"),
    headwindMps: readNumber(value, "headwindMps"),
    crosswindMps: readNumber(value, "crosswindMps"),
    groundSpeedMps: readNumber(value, "groundSpeedMps"),
    trackDeg: readNumber(value, "trackDeg"),
  };
}

const SIZE_CLASSES: readonly AircraftSizeClass[] = ["large", "medium", "small"];

function parseFlyCatalog(value: unknown): FlyCatalog {
  if (!isRecord(value) || value.ok !== true || !Array.isArray(value.aircraft)) {
    throw new Error("AeroViz backend returned invalid aircraft config");
  }
  const limits = readRecord(value, "limits");
  const timeConstants = readRecord(limits, "timeConstantsS");
  const aircraft = value.aircraft.map((item): PilotAircraftConfig => {
    if (!isRecord(item)) {
      throw new Error("AeroViz backend returned invalid aircraft config");
    }
    const sizeClass = item.sizeClass;
    if (!SIZE_CLASSES.includes(sizeClass as AircraftSizeClass)) {
      throw new Error(`AeroViz backend response has invalid sizeClass ${String(sizeClass)}`);
    }
    return {
      code: readString(item, "code"),
      name: readString(item, "name"),
      sizeClass: sizeClass as AircraftSizeClass,
      massKg: readNumber(item, "massKg"),
      maxTakeoffMassKg: readNumber(item, "maxTakeoffMassKg"),
      wingAreaM2: readNumber(item, "wingAreaM2"),
      clMax: readNumber(item, "clMax"),
      cd0: readNumber(item, "cd0"),
      k: readNumber(item, "k"),
      stallThreshold: readNumber(item, "stallThreshold"),
      kStall: readNumber(item, "kStall"),
      maxThrustN: readNumber(item, "maxThrustN"),
      bypassRatio: readNumber(item, "bypassRatio"),
      terminalSpeedKt: readNumber(item, "terminalSpeedKt"),
      finalApproachMinNm: readNumber(item, "finalApproachMinNm"),
      finalApproachMaxNm: readNumber(item, "finalApproachMaxNm"),
      finalApproachLateralHalfWidthNm: readNumber(item, "finalApproachLateralHalfWidthNm"),
      finalApproachGlideAngleDeg: readNumber(item, "finalApproachGlideAngleDeg"),
      thresholdCrossingHeightM: readNumber(item, "thresholdCrossingHeightM"),
    };
  });
  const defaultAircraft = readString(value, "defaultAircraft");
  if (!aircraft.some((config) => config.code === defaultAircraft)) {
    throw new Error(`AeroViz backend catalog's defaultAircraft ${defaultAircraft} is not offered`);
  }
  return {
    aircraft,
    defaultAircraft,
    limits: {
      thrustFraction: readPair(limits, "thrustFraction"),
      maxBankDeg: readNumber(limits, "maxBankDeg"),
      loadFactor: readPair(limits, "loadFactor"),
      rollRateDegS: readNumber(limits, "rollRateDegS"),
      timeConstantsS: {
        thrust: readNumber(timeConstants, "thrust"),
        bank: readNumber(timeConstants, "bank"),
        loadFactor: readNumber(timeConstants, "loadFactor"),
      },
    },
  };
}

function readPair(value: Record<string, unknown>, key: string): [number, number] {
  const nested = value[key];
  if (!Array.isArray(nested) || nested.length !== 2 || !nested.every((v) => typeof v === "number" && Number.isFinite(v))) {
    throw new Error(`AeroViz backend response has invalid ${key}`);
  }
  return [nested[0] as number, nested[1] as number];
}
