/**
 * One sample of the dynamics comparison's reference trajectory B (backend `_reference_samples`): its state, the actuators
 * there (thrust fraction, bank, load factor — the same for every system), the thrust and the engines' ceiling, and the
 * lift and drag. The frontend samples them at the Cesium clock time for the live readout (`hooks/trajectoryReadout.ts`).
 */
export interface TrajectorySample {
  t: number;
  lon: number;
  lat: number;
  altM: number;
  speedMps: number;
  headingDeg: number;
  flightPathDeg: number;
  thrustFraction: number;
  bankDeg: number;
  loadFactor: number;
  thrustN: number;
  thrustCeilingFraction: number;
  liftCoefficient: number;
  dragCoefficient: number;
  actualLoadFactor: number;
}
