/**
 * useDrawnTrainingLayers.ts
 * -------------------------
 * The Draw switches every set kind shares (`trainingLayers`: observed track, heading bands, altitude tubes, other candidate
 * runways) AS DRAWN: during the trajectory comparison (`data/trainingCompare.ts`) the envelopes and the candidates are the
 * mode's choice, and a switch set then sets the mode's choice — the user's own come back when the mode ends. The observed
 * track is a trajectory: always the user's. Its readers: the panel's switches, the 3D track layer, the legend and the
 * read-back window.
 */

import { useCallback, useMemo } from "react";
import { useApp, type TrainingLayers } from "../context/AppContext";
import { comparedLayer, setCompareLayer, useTrainingCompare } from "../data/trainingCompare";

export default function useDrawnTrainingLayers(): {
  layers: TrainingLayers;
  setLayer: (layer: keyof TrainingLayers, shown: boolean) => void;
  /** Whether the comparison is on (the selected sentence's own flown path is then drawn by it). */
  comparing: boolean;
} {
  const { trainingLayers, setTrainingLayer } = useApp();
  const compare = useTrainingCompare();
  const layers = useMemo(() => (compare.on ? {
    ...trainingLayers,
    headingBands: comparedLayer(compare, "headingBands", trainingLayers.headingBands),
    vertical: comparedLayer(compare, "vertical", trainingLayers.vertical),
    candidates: comparedLayer(compare, "candidates", trainingLayers.candidates),
  } : trainingLayers), [trainingLayers, compare]);
  const setLayer = useCallback((layer: keyof TrainingLayers, shown: boolean) => {
    if (compare.on && layer !== "observed") setCompareLayer(layer, shown);
    else setTrainingLayer(layer, shown);
  }, [compare.on, setTrainingLayer]);
  return { layers, setLayer, comparing: compare.on };
}
