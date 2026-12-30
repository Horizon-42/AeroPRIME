/**
 * trainingProcedure.ts
 * --------------------
 * The procedure's limits per candidate runway, from the airport's procedure file (`TRAINING_PROCEDURE_FILE` beside the
 * indexes of the sets, `campaign.training_procedure` writes it; the user, 2026-11-14: the procedure is the runways', not
 * a set's) — the outline of the region the procedure masks rule (inside the FAF and the LPV cone, on the ground), the
 * floor the masks allow there along the course (the W OCS, FAA Order 8260.58D 3-4-4), the DA point where the glidepath
 * reaches the decision height and the entry point at the FAF. Read here once for the sets of every stage (B, C, D); the
 * runway the masks act on is the one in force in the sentence on screen (`runwayInForce`). A set written before the
 * file (prior sample v6, window sample v8) still holds a procedure block of its own; no reader reads it.
 *
 * COMPUTES NO LIMIT: every coordinate is the exporter's; the reader checks the bookkeeping (the file is the airport's,
 * its candidates are the set's, in order) and adds the candidate runway's HAE − MSL once, for the 3D scene.
 */

import { airportTrainingDirectory } from "./airportData";
import { Reader } from "./trainingReader";
import type { TrainingCandidate, TrainingEvent } from "./trainingSample";

/** MIRROR of `training_procedure.PROCEDURE_SCHEMA`: a name changes with the file's shape, on both sides, in the same
 *  change (v1: per candidate the region, the OCS floor, the DA point and the entry point, heights MSL). */
export const TRAINING_PROCEDURE_SCHEMA = "aeroviz-training-procedure-v1";
/** MIRROR of `training_procedure.PROCEDURE_FILE`. */
export const TRAINING_PROCEDURE_FILE = "procedure_v1.json";

/** A point of the procedure's limits: the airport frame, the globe, and its height MSL and as Cesium draws it. */
export interface TrainingProcedurePoint {
  eM: number;
  nM: number;
  lat: number;
  lon: number;
  heightMslM: number;
  heightHaeM: number;
  /** Metres before the threshold along the course. */
  beforeThresholdM: number;
}

/** The W OCS floor along the course: a height at each point, and where and at what angle the surface rises. */
export interface TrainingOcsFloor {
  /** Metres before the threshold where the surface starts to rise; before it, the threshold's elevation. */
  originBeforeThresholdM: number;
  angleDeg: number;
  lat: number[];
  lon: number[];
  heightMslM: number[];
  heightHaeM: number[];
  beforeThresholdM: number[];
}

/** One candidate runway's final as the procedure masks read it. */
export interface TrainingProcedure {
  index: number;
  ident: string;
  fafBeforeThresholdM: number;
  /** The closed outline of the region the masks rule (inside the FAF and the LPV cone), on the ground. */
  region: { eM: number[]; nM: number[]; lat: number[]; lon: number[] };
  /** The floor the masks allow inside the region. */
  ocsFloor: TrainingOcsFloor;
  /** Where the glidepath reaches the decision height. */
  decision: TrainingProcedurePoint;
  /** The entry point at the FAF, at the entry height. */
  entry: TrainingProcedurePoint;
}

function procedurePoint(reader: Reader, haeMinusMslM: number): TrainingProcedurePoint {
  const heightMslM = reader.number("heightMslM");
  return {
    // the exporter writes a point's place as lists of one (`placed`)
    eM: reader.numbers("eM", 1)[0], nM: reader.numbers("nM", 1)[0], lat: reader.numbers("latDeg", 1)[0],
    lon: reader.numbers("lonDeg", 1)[0], heightMslM, heightHaeM: heightMslM + haeMinusMslM,
    beforeThresholdM: reader.number("beforeThresholdM"),
  };
}

function ocsFloor(block: Reader, haeMinusMslM: number): TrainingOcsFloor {
  const points = block.numbers("latDeg").length;
  if (points < 2) block.fail("the floor has fewer than two points");
  const heightMslM = block.numbers("heightMslM", points);
  return {
    originBeforeThresholdM: block.number("originBeforeThresholdM"), angleDeg: block.number("angleDeg"),
    lat: block.numbers("latDeg", points), lon: block.numbers("lonDeg", points), heightMslM,
    heightHaeM: heightMslM.map((value) => value + haeMinusMslM), beforeThresholdM: block.numbers("beforeThresholdM", points),
  };
}

/** The airport's procedure file read for a set of ``airport`` with ``candidates``: refused unless it is this schema's,
 *  this airport's, and names the set's candidates in the set's order. */
export function parseTrainingProcedure(raw: unknown, airport: string, candidates: TrainingCandidate[]): TrainingProcedure[] {
  const file = Reader.of(raw, "procedure file");
  file.oneOf("schema", [TRAINING_PROCEDURE_SCHEMA]);
  const fileAirport = file.string("airport");
  if (fileAirport !== airport) file.fail(`it is ${fileAirport}'s, not ${airport}'s`);
  file.string("masks");
  const idents = file.strings("candidates");
  const wanted = candidates.map((candidate) => candidate.ident);
  if (idents.join(",") !== wanted.join(",")) {
    file.fail(`its candidates are ${idents.join(", ")}, the set's ${wanted.join(", ")}`);
  }
  const procedure = file.children("procedure").map((item, position) => {
    const index = item.integer("index", 0, candidates.length - 1);
    if (index !== position) item.fail(`index is ${index}, expected ${position}: the limits are in the candidates' order`);
    const ident = item.string("ident");
    if (candidates[index].ident !== ident) item.fail(`ident ${ident} is not candidate ${index}'s (${candidates[index].ident})`);
    const hae = candidates[index].haeMinusMslM;
    const region = item.child("region");
    const ring = region.numbers("eM");
    if (ring.length < 4) region.fail("the outline has fewer than four points");
    const ringN = region.numbers("nM", ring.length);
    if (ring[0] !== ring[ring.length - 1] || ringN[0] !== ringN[ringN.length - 1]) {
      region.fail("the outline is not closed: its last point is not its first");
    }
    return {
      index, ident, fafBeforeThresholdM: item.number("fafBeforeThresholdM"),
      region: { eM: ring, nM: ringN, lat: region.numbers("latDeg", ring.length), lon: region.numbers("lonDeg", ring.length) },
      ocsFloor: ocsFloor(item.child("ocsFloor"), hae),
      decision: procedurePoint(item.child("decision"), hae), entry: procedurePoint(item.child("entry"), hae),
    };
  });
  if (procedure.length !== candidates.length) file.fail(`procedure lists ${procedure.length} runways, the set has ${candidates.length} candidates`);
  return procedure;
}

/** Where the airport's procedure file is. */
export function trainingProcedurePath(airportCode: string): string {
  return `${airportTrainingDirectory(airportCode)}/${TRAINING_PROCEDURE_FILE}`;
}

/** The runway in force at Δ row ``row`` of a sentence: the last runway word (not a go-around) said at or before it, else the
 *  first one said; the masks act on this runway, whatever the observed flight landed on. */
export function runwayInForce(events: TrainingEvent[], row: number): number {
  const runways = events.filter((event) => event.column === 0 && event.says.column === "runway" && !event.says.goAround);
  const said = runways.filter((event) => event.row <= row);
  const event = said.length > 0 ? said[said.length - 1] : runways[0];
  return (event.says as { runwayIndex: number }).runwayIndex;
}
