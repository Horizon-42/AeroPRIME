/**
 * trainingProcedure.ts (scene)
 * ----------------------------
 * The procedure's limits in 3D, for a prior set (`useTrainingProcedureLayer`) and a window set (`useTrainingWindowLayer`)
 * alike, per candidate runway: the outline of the region the masks rule (inside the FAF and the LPV cone) on the ground,
 * the floor the masks allow inside it (the W OCS, a translucent surface at its height, as wide as the region), the DA point where the glidepath reaches the decision
 * height and the entry point at the FAF — every coordinate the exporter's (`data/trainingProcedure.ts`), none computed
 * here. The two points are in their chart symbols (`chartSymbols.ts`: the FAF a Maltese cross, the DA point an RNAV
 * waypoint star), so they never look like an aircraft; their text is under Draw "Runway labels". Static entities.
 */

import * as Cesium from "cesium";
import type { FloorRow, TrainingProcedure } from "../data/trainingProcedure";
import { TRAINING_CANDIDATE_COLOR, TRAINING_DESIGNATED_COLOR } from "../utils/trainingWordColors";
import { colour, entityGroup, fixMarker, groundLine, groundLineLook, planDegrees, showLabels } from "./trainingEntities";

/** The OCS floor's colour. */
export const PROCEDURE_FLOOR_COLOR = "#c084fc";
/** The floor's opacity: the runway's the masks act on, the other candidates'. */
export const PROCEDURE_FLOOR_ALPHA = { mine: 0.6, other: 0.3 };
/** The decision altitude point's and the FAF entry point's colour. */
export const PROCEDURE_POINT_COLOR = "#fbbf24";
/** The two points' symbols on screen (px). */
const POINT_PX = 18;

const ENTITY = {
  region: (index: number) => `training-procedure-region-${index}`,
  floor: (index: number, strip: number) => `training-procedure-floor-${index}-${strip}`,
  decision: (index: number) => `training-procedure-decision-${index}`,
  entry: (index: number) => `training-procedure-entry-${index}`,
};

/** A candidate's floor, in words. */
export function floorText(limit: TrainingProcedure): string {
  const floor = limit.ocsFloor;
  return `the W OCS floor (FAA Order 8260.58D: ${floor.angleDeg.toFixed(2)}° from ${floor.originBeforeThresholdM.toFixed(0)} m before the threshold)`;
}

/** A candidate's floor as a surface: a strip between each two rows (`floorRows`), its four corners (lon, lat, HAE) right, right,
 *  left, left at the region's edges and the floor's height. Strips, not one outline: one polygon of the whole final is cut
 *  into triangles kilometres long, which miss the floor by up to 4 m (KRDU 32). */
export function floorStrips(limit: TrainingProcedure): number[][] {
  const { region, ocsFloor, floorRows } = limit;
  const corner = (row: FloorRow, side: "right" | "left") => [region.lon[row[side]], region.lat[row[side]], ocsFloor.heightHaeM[row.floor]];
  return floorRows.slice(1).map((far, k) => {
    const near = floorRows[k];
    return [...corner(near, "right"), ...corner(far, "right"), ...corner(far, "left"), ...corner(near, "left")];
  });
}

/** The drawn limits: ``designate`` colours the runway the masks act on (its index; -1: none), ``showText`` the DA and FAF
 *  points' text. */
export interface ProcedureLimits {
  designate: (index: number) => void;
  showText: (shown: boolean) => void;
  remove: () => void;
}

/** The procedure's limits of every candidate runway, all in the candidates' grey and without text until `designate` and
 *  `showText` say otherwise. */
export function drawProcedureLimits(viewer: Cesium.Viewer, procedure: TrainingProcedure[]): ProcedureLimits {
  const group = entityGroup(viewer);
  const textIds: string[] = [];
  let designated = -1;
  const regions = procedure.map((limit) => {
    const region = group.add(groundLine(ENTITY.region(limit.index), `Runway ${limit.ident}: the region the procedure's masks rule (inside the FAF and the LPV cone)`,
      planDegrees(limit.region), TRAINING_CANDIDATE_COLOR, true));
    const floorName = `Runway ${limit.ident}: ${floorText(limit)}`;
    // read each frame, one for all its strips: a constant's change would tessellate every strip again
    const alphas = { mine: colour(PROCEDURE_FLOOR_COLOR, PROCEDURE_FLOOR_ALPHA.mine), other: colour(PROCEDURE_FLOOR_COLOR, PROCEDURE_FLOOR_ALPHA.other) };
    const floorFill = new Cesium.ColorMaterialProperty(
      new Cesium.CallbackProperty(() => (limit.index === designated ? alphas.mine : alphas.other), false));
    floorStrips(limit).forEach((corners, strip) => group.add({
      id: ENTITY.floor(limit.index, strip), name: floorName,
      polygon: {
        hierarchy: new Cesium.PolygonHierarchy(Cesium.Cartesian3.fromDegreesArrayHeights(corners)),
        perPositionHeight: true, material: floorFill,
      },
    }));
    const da = limit.decision;
    group.add(fixMarker(ENTITY.decision(limit.index), `Runway ${limit.ident}: decision altitude (DA), where the glidepath reaches the decision height`,
      Cesium.Cartesian3.fromDegrees(da.lon, da.lat, da.heightHaeM), "waypoint", PROCEDURE_POINT_COLOR, POINT_PX,
      { text: `DA ${limit.ident} · ${da.heightMslM.toFixed(0)} m MSL` }));
    const entry = limit.entry;
    group.add(fixMarker(ENTITY.entry(limit.index), `Runway ${limit.ident}: final approach fix (FAF), where the final approach segment begins`,
      Cesium.Cartesian3.fromDegrees(entry.lon, entry.lat, entry.heightHaeM), "faf", PROCEDURE_POINT_COLOR, POINT_PX,
      { text: `FAF ${limit.ident} · ${entry.heightMslM.toFixed(0)} m MSL` }));
    textIds.push(ENTITY.decision(limit.index), ENTITY.entry(limit.index));
    return { index: limit.index, line: region.polyline! };
  });
  const showText = (shown: boolean) => showLabels(viewer, textIds, shown);
  showText(false);
  return {
    designate: (index) => {
      designated = index;
      for (const region of regions) {
        const look = groundLineLook(region.index === index ? TRAINING_DESIGNATED_COLOR : TRAINING_CANDIDATE_COLOR, region.index !== index);
        region.line.material = look.material;
        region.line.width = new Cesium.ConstantProperty(look.width);
      }
      viewer.scene.requestRender();
    },
    showText,
    remove: group.remove,
  };
}
