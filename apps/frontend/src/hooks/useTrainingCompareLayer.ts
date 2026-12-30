/**
 * useTrainingCompareLayer.ts
 * --------------------------
 * The trajectory comparison in 3D (`data/trainingCompare.ts`): while the mode is on, every flown output of the item on
 * screen — the closed loop at each Δ, the closed loop and each sample, each round — as a line in its own colour (its
 * tab's, `flownOutputs`), the one the sentence bar shows thicker. The track layer hides the selected sentence's own flown path meanwhile. Static entities;
 * called from `useTrainingTrackLayer` (a leaf).
 */

import { useEffect, useMemo } from "react";
import * as Cesium from "cesium";
import { useApp } from "../context/AppContext";
import { useTrainingCompare } from "../data/trainingCompare";
import { flownOutputs } from "../data/trainingSentenceKind";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { airLine, entityGroup, lonLatHeights } from "../scene/trainingEntities";

const ENTITY = (key: string) => `training-compare-${key}`;

export default function useTrainingCompareLayer(): void {
  const { viewer, mode, trainingSelection, trainingIntervalS } = useApp();
  const compare = useTrainingCompare();
  const selection = mode === "training" && compare.on ? trainingSelection : null;
  const tracks = useMemo(() => (selection === null ? [] : flownOutputs(selection, trainingIntervalS)), [selection, trainingIntervalS]);

  useEffect(() => {
    if (!isCesiumViewerUsable(viewer) || tracks.length === 0) return;
    const group = entityGroup(viewer);
    for (const item of tracks) {
      group.add(airLine(ENTITY(item.key), item.title, Cesium.Cartesian3.fromDegreesArrayHeights(lonLatHeights(item.track)),
        item.colour, item.selected ? 4 : 2, item.selected ? 1 : 0.85));
    }
    return () => group.remove();
  }, [viewer, tracks]);
}
