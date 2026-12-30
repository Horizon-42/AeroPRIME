/**
 * useTrainingProcedureLayer.ts
 * ----------------------------
 * The 3D scene of a prior set beyond stage A's layers (`useTrainingTrackLayer` draws the sentence on screen's flown path, DA
 * point and words as it does for stage A, since the prior's sentence is read as a closed-loop one):
 *
 *  • THE PROCEDURE'S LIMITS (`procedure` switch), per candidate runway (`useProcedureLimits`).
 *
 * Static entities, never time-sampled (`viewer.clock` belongs to Evaluation). Called from a leaf (`TrainingPriorScene`).
 */

import { useApp } from "../context/AppContext";
import { useTrainingPriorLayers } from "../data/trainingPriorLayers";
import { trainingPriorOriginOf } from "../data/trainingPriorSample";
import useProcedureLimits from "./useProcedureLimits";

export default function useTrainingProcedureLayer(): void {
  const { mode, trainingSelection } = useApp();
  const layers = useTrainingPriorLayers();
  const flight = mode === "training" && trainingSelection !== null ? trainingSelection.flight : null;
  const origin = flight === null ? undefined : trainingPriorOriginOf(flight);
  useProcedureLimits(origin?.sample, flight, layers.procedure);
}
