/**
 * trainingProcedure.ts (scene)
 * ----------------------------
 * The procedure's limits in 3D, for a prior set (`useTrainingProcedureLayer`) and a window set (`useTrainingWindowLayer`)
 * alike, per candidate runway: the outline of the region the masks rule (inside the FAF and the LPV cone) on the ground,
 * the floor the masks allow along the course (the W OCS, a line at its height), the DA point where the glidepath reaches the decision
 * height and the entry point at the FAF — every coordinate the exporter's (`data/trainingProcedure.ts`), none computed
 * here. The two points are in their chart symbols (`chartSymbols.ts`: the FAF a Maltese cross, the DA point an RNAV
 * waypoint star), so they never look like an aircraft; their text is under Draw "Runway labels". Static entities.
 */

import * as Cesium from "cesium";
import type { TrainingProcedure } from "../data/trainingProcedure";
import { TRAINING_CANDIDATE_COLOR, TRAINING_DESIGNATED_COLOR } from "../utils/trainingWordColors";
import { airLine, entityGroup, fixMarker, groundLine, lonLatHeights, planDegrees } from "./trainingEntities";

/** The OCS floor's colour. */
export const PROCEDURE_FLOOR_COLOR = "#c084fc";
/** The decision altitude point's and the FAF entry point's colour. */
export const PROCEDURE_POINT_COLOR = "#fbbf24";
/** The two points' symbols on screen (px). */
const POINT_PX = 18;

const ENTITY = {
  region: (index: number) => `training-procedure-region-${index}`,
  floor: (index: number) => `training-procedure-floor-${index}`,
  decision: (index: number) => `training-procedure-decision-${index}`,
  entry: (index: number) => `training-procedure-entry-${index}`,
};

/** A candidate's floor line, in words. */
export function floorText(limit: TrainingProcedure): string {
  const floor = limit.ocsFloor;
  return `the W OCS floor (FAA Order 8260.58D: ${floor.angleDeg.toFixed(2)}° from ${floor.originBeforeThresholdM.toFixed(0)} m before the threshold)`;
}

/** The procedure's limits of every candidate runway, the one the masks act on (``designated``) in the designated colour, the
 *  others in the candidates' grey; ``labelled``: the DA and FAF points with their text. */
export function drawProcedureLimits(viewer: Cesium.Viewer, procedure: TrainingProcedure[], designated: number, labelled: boolean) {
  const group = entityGroup(viewer);
  for (const limit of procedure) {
    const mine = limit.index === designated;
    const hue = mine ? TRAINING_DESIGNATED_COLOR : TRAINING_CANDIDATE_COLOR;
    group.add(groundLine(ENTITY.region(limit.index), `Runway ${limit.ident}: the region the procedure's masks rule (inside the FAF and the LPV cone)`,
      planDegrees(limit.region), hue, !mine));
    const line = limit.ocsFloor;
    group.add(airLine(ENTITY.floor(limit.index), `Runway ${limit.ident}: ${floorText(limit)}`,
      Cesium.Cartesian3.fromDegreesArrayHeights(lonLatHeights({ lon: line.lon, lat: line.lat, altitudeHaeM: line.heightHaeM })),
      PROCEDURE_FLOOR_COLOR, mine ? 3 : 2, mine ? 1 : 0.6));
    const da = limit.decision;
    group.add(fixMarker(ENTITY.decision(limit.index), `Runway ${limit.ident}: decision altitude (DA), where the glidepath reaches the decision height`,
      Cesium.Cartesian3.fromDegrees(da.lon, da.lat, da.heightHaeM), "waypoint", PROCEDURE_POINT_COLOR, POINT_PX,
      labelled ? `DA ${limit.ident} · ${da.heightMslM.toFixed(0)} m MSL` : undefined));
    const entry = limit.entry;
    group.add(fixMarker(ENTITY.entry(limit.index), `Runway ${limit.ident}: final approach fix (FAF), where the final approach segment begins`,
      Cesium.Cartesian3.fromDegrees(entry.lon, entry.lat, entry.heightHaeM), "faf", PROCEDURE_POINT_COLOR, POINT_PX,
      labelled ? `FAF ${limit.ident} · ${entry.heightMslM.toFixed(0)} m MSL` : undefined));
  }
  return group;
}

