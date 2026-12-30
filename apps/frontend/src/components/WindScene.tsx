/**
 * WindScene.tsx
 * -------------
 * The wind in 3D while the wind switch (`AppContext.windOn`, `WindSwitch`) is on: the task's wind (`wind/windSource.ts`),
 * fetched and published (`useWindProfile`) and drawn (`useWindLayer`). Its key is the wind panel in the right column
 * (`WindPanel`), which reads what is published.
 *
 * A leaf (frontend AV29): the clock's minute, the Learning cursor and the flight's time re-render only this.
 */

import { useEffect, useMemo, useState } from "react";
import * as Cesium from "cesium";
import { useApp, useTrainingCursor } from "../context/AppContext";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { useFlyShownWind, useSolveSceneTime, useWindShown } from "../wind/windStores";
import { windTimeBucket } from "../wind/windData";
import { trainingUtcS, windSourceOf } from "../wind/windSource";
import { useWindProfile } from "../wind/useWindProfile";
import { useWindLayer } from "../wind/useWindLayer";
import type { ObservedFlightSummary } from "../utils/observedFlightSummary";

/** How the clock's time is read: since the clock's start (Evaluate's fixed epoch) or as UTC (a Solve answer). */
type ClockReading = "sinceStart" | "utc";

/** The clock's time (s, ``reading``), a minute at a time; null while ``reading`` is null or not read yet. */
function useClockMinute(viewer: Cesium.Viewer | null, reading: ClockReading | null): number | null {
  const [read, setRead] = useState<{ reading: ClockReading; minute: number } | null>(null);
  useEffect(() => {
    if (reading === null || !isCesiumViewerUsable(viewer)) {
      setRead(null);
      return undefined;
    }
    const onTick = (clock: Cesium.Clock) => {
      const minute = windTimeBucket(reading === "utc"
        ? Cesium.JulianDate.toDate(clock.currentTime).getTime() / 1000
        : Cesium.JulianDate.secondsDifference(clock.currentTime, clock.startTime));
      setRead((current) => (current?.reading === reading && current.minute === minute ? current : { reading, minute }));
    };
    onTick(viewer.clock);
    return viewer.clock.onTick.addEventListener(onTick);
  }, [viewer, reading]);
  return read !== null && read.reading === reading ? read.minute : null;
}

export default function WindScene({ flights }: { flights: Record<string, ObservedFlightSummary> }) {
  const { viewer, airport, mode, windOn, selectedFlightId, trainingSelection, solvePlayable } = useApp();
  const { trainingCursorS } = useTrainingCursor();
  const fly = useFlyShownWind();
  const solveScene = useSolveSceneTime();
  const clockMinute = useClockMinute(viewer, !windOn ? null
    : mode === "evaluation" ? "sinceStart"
    : mode === "optimize" && solvePlayable ? "utc"
    : null);
  const trainingMinute = windOn && mode === "training" && trainingSelection !== null
    ? windTimeBucket(trainingUtcS(trainingSelection.flight.entryTimeUtc, trainingCursorS))
    : null;

  const source = useMemo(() => !windOn ? null : windSourceOf({
    mode, airport: airport?.code ?? null, fly, selectedFlightId, flights, clockMinute, solveScene, solvePlayable,
    training: trainingSelection === null || trainingMinute === null ? null
      : { airport: trainingSelection.airport, callsign: trainingSelection.flight.callsign, utcS: trainingMinute },
  }), [windOn, mode, airport, fly, selectedFlightId, flights, clockMinute, solveScene, solvePlayable, trainingSelection, trainingMinute]);
  useWindProfile(source);

  const shown = useWindShown();
  useWindLayer(viewer, airport, shown?.profile ?? null, windOn && shown !== null);
  return null;
}
