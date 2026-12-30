/**
 * useProcedureLimits.ts
 * ---------------------
 * The procedure's limits of a prior set's or a window set's flight in 3D (`scene/trainingProcedure.ts`), per candidate
 * runway: the outline of the region the masks rule (inside the FAF and the LPV cone) on the ground, the floor the masks
 * allow there as a surface, the DA point where the glidepath reaches the decision height and the entry point at the FAF —
 * every coordinate the exporter's, none computed here. The runway in force at the cursor's row in the sentence on screen
 * (its own runway words, not the observed flight's) is in the designated colour, the others in the candidates' grey; the
 * two points' text is under Draw "Runway labels".
 *
 * Built once a set: another runway in force recolours it, the label switch shows and hides its text.
 */

import { useEffect, useState } from "react";
import { useApp, useTrainingCursor } from "../context/AppContext";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { useTrainingLabels } from "../data/trainingLabels";
import { runwayInForce, type TrainingProcedure } from "../data/trainingProcedure";
import type { TrainingFlight } from "../data/trainingSample";
import { drawProcedureLimits, type ProcedureLimits } from "../scene/trainingProcedure";

/** ``sample``: the set's, or undefined when the flight on screen is not of such a set; ``shown``: the Draw switch. */
export default function useProcedureLimits(
  sample: { procedure: TrainingProcedure[]; model: { rowIntervalS: number } } | undefined, flight: TrainingFlight | null, shown: boolean,
): void {
  const { viewer } = useApp();
  const { trainingCursorS } = useTrainingCursor();
  const labels = useTrainingLabels();
  const procedure = shown ? sample?.procedure : undefined;
  const closed = flight === null || sample === undefined ? null : flight.closedLoop[String(sample.model.rowIntervalS)];
  const designated = closed === null ? -1
    : runwayInForce(closed.events, Math.max(Math.floor((trainingCursorS - closed.startS) / closed.rowIntervalS + 1e-9), 0));

  const [limits, setLimits] = useState<ProcedureLimits | null>(null);
  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || procedure === undefined) return;
    const drawn = drawProcedureLimits(viewer, procedure);
    setLimits(drawn);
    return () => {
      drawn.remove();
      setLimits(null);
    };
  }, [viewer, procedure]);
  useEffect(() => limits?.designate(designated), [limits, designated]);
  useEffect(() => limits?.showText(labels.runways), [limits, labels.runways]);
}
