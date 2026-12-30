/**
 * Fly's aircraft catalog as the backend writes it (`apps/aeroviz_backend/fly_aircraft.aircraft_catalog`, read on 2026-11-04):
 * two of the ten offered types, each value the backend's own (the openap airframe at the published maximum landing
 * mass), and the actuators' limits.
 */
import type { FlyCatalog, PilotAircraftConfig, PilotLimits } from "../pilotClient";

export const B38M_CONFIG: PilotAircraftConfig = {
  code: "B38M",
  name: "Boeing 737 MAX 8",
  sizeClass: "medium",
  massKg: 69309,
  maxTakeoffMassKg: 82000,
  wingAreaM2: 124.6,
  clMax: 2.5984340177053573,
  cd0: 0.02,
  k: 0.042,
  stallThreshold: 0.9,
  kStall: 0.1,
  maxThrustN: 222600,
  bypassRatio: 8.5,
  terminalSpeedKt: 145,
  finalApproachMinNm: 5,
  finalApproachMaxNm: 10,
  finalApproachLateralHalfWidthNm: 0.8,
  finalApproachGlideAngleDeg: 3,
  thresholdCrossingHeightM: 15,
};

export const B763_CONFIG: PilotAircraftConfig = {
  code: "B763",
  name: "Boeing 767-300",
  sizeClass: "large",
  massKg: 145150,
  maxTakeoffMassKg: 158700,
  wingAreaM2: 283.3,
  clMax: 2.393373997347921,
  cd0: 0.021,
  k: 0.049,
  stallThreshold: 0.9,
  kStall: 0.1,
  maxThrustN: 462160,
  bypassRatio: 5.1,
  terminalSpeedKt: 140,
  finalApproachMinNm: 6,
  finalApproachMaxNm: 12,
  finalApproachLateralHalfWidthNm: 1,
  finalApproachGlideAngleDeg: 3,
  thresholdCrossingHeightM: 15,
};

export const FLY_LIMITS: PilotLimits = {
  thrustFraction: [-0.2, 1],
  maxBankDeg: 45,
  loadFactor: [0.5, 2],
  rollRateDegS: 15,
  timeConstantsS: { thrust: 1.5, bank: 2, loadFactor: 0.8 },
};

/** The catalog in the backend's order (large first), opening on its default, the B38M. */
export const FLY_CATALOG: FlyCatalog = {
  aircraft: [B763_CONFIG, B38M_CONFIG],
  defaultAircraft: "B38M",
  limits: FLY_LIMITS,
};
