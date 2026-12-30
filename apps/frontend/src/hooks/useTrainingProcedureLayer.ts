/**
 * useTrainingProcedureLayer.ts
 * ----------------------------
 * The 3D scene of a prior set beyond stage A's layers (`useTrainingTrackLayer` draws the sentence on screen's flown path, DA
 * point and words as it does for stage A, since the prior's sentence is read as a closed-loop one):
 *
 *  • THE PROCEDURE'S LIMITS (`procedure` switch), per candidate runway: the outline of the region the masks rule (inside the FAF
 *    and the LPV cone) on the ground, the floor the masks allow along the course (a line at its height), the DA point where the
 *    glidepath reaches the decision height and the entry point at the FAF (their text under Draw "Runway labels") — every
 *    coordinate the exporter's, none computed here. The runway in force at the cursor's row in the sentence on screen (its own runway words, not the observed flight's) is drawn in the designated colour, the others in the candidates' grey.
 *
 * Static entities, never time-sampled (`viewer.clock` belongs to Evaluation). Called from a leaf (`TrainingPriorScene`).
 */

import { useEffect } from "react";
import { useApp, useTrainingCursor } from "../context/AppContext";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { useTrainingPriorLayers } from "../data/trainingPriorLayers";
import { useTrainingLabels } from "../data/trainingLabels";
import { trainingPriorOriginOf } from "../data/trainingPriorSample";
import { runwayInForce } from "../data/trainingProcedure";
import { drawProcedureLimits } from "../scene/trainingProcedure";

export default function useTrainingProcedureLayer(): void {
  const { viewer, mode, trainingSelection } = useApp();
  const layers = useTrainingPriorLayers();
  const labels = useTrainingLabels();
  const flight = mode === "training" && trainingSelection !== null ? trainingSelection.flight : null;
  const origin = flight === null ? undefined : trainingPriorOriginOf(flight);
  const { trainingCursorS } = useTrainingCursor();
  // the runway the masks act on: the one in force at the cursor's row in the sentence on screen
  const closed = flight === null || origin === undefined ? null : flight.closedLoop[String(origin.sample.model.rowIntervalS)];
  const designated = closed === null ? -1
    : runwayInForce(closed.events, Math.max(Math.floor((trainingCursorS - closed.startS) / closed.rowIntervalS + 1e-9), 0));

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || origin === undefined || !layers.procedure) return;
    const group = drawProcedureLimits(viewer, origin.sample.procedure, designated, labels.runways);
    return () => group.remove();
  }, [viewer, origin, designated, layers.procedure, labels.runways]);
}
