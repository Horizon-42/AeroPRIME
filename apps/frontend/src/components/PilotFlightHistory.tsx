/**
 * PilotFlightHistory.tsx
 * ----------------------
 * Fly's last flights (`pilot/flownFlights.ts`): the list, each with a checkbox, and the checked ones' whole paths in 3D.
 * Kept by the page: a reload or another airport starts an empty history (the panel mounts this anew for each airport).
 */

import { useEffect, useState } from "react";
import * as Cesium from "cesium";
import { useApp } from "../context/AppContext";
import type { PilotWindSetting } from "../pilot/pilotClient";
import { HISTORY_LENGTH, historyColor, type FlownFlight } from "../pilot/flownFlights";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";
import { formatFromDeg, utcCaption } from "../wind/windText";
import TrackVisibilityList from "./TrackVisibilityList";

const keyOf = (flight: FlownFlight) => String(flight.number);

function windText(wind: PilotWindSetting): string {
  if (wind.kind === "none") return "no wind";
  return wind.kind === "uniform"
    ? `wind ${formatFromDeg(wind.fromDeg)} ${wind.speedMps} m/s`
    : `wind ${utcCaption(wind.startUtcS)}`;
}

export function flightText(flight: FlownFlight): string {
  const durationS = flight.poses[flight.poses.length - 1].elapsedS;
  return `#${flight.number} · ${flight.aircraftType} · ${durationS.toFixed(0)} s · ${windText(flight.wind)}`;
}

interface PilotFlightHistoryProps {
  /** Newest first. */
  flights: FlownFlight[];
  /** Fly is shown: the checked paths are drawn. */
  drawn: boolean;
}

export default function PilotFlightHistory({ flights, drawn }: PilotFlightHistoryProps) {
  const [hiddenKeys, setHiddenKeys] = useState<string[]>([]);
  return (
    <section className="pilot-control-zone" aria-label="Flight history">
      <h4 className="pilot-panel-section-title">Flight history</h4>
      {flights.length === 0 ? (
        <p className="dyncmp-hint">The last {HISTORY_LENGTH} flights are listed here when they end.</p>
      ) : (
        <TrackVisibilityList
          label="Flight visibility"
          tracks={flights.map((flight) => ({
            key: keyOf(flight), label: flightText(flight), css: historyColor(flight),
          }))}
          hiddenKeys={hiddenKeys}
          onChange={setHiddenKeys}
        />
      )}
      {flights
        .filter((flight) => drawn && !hiddenKeys.includes(keyOf(flight)))
        .map((flight) => <FlightPath key={keyOf(flight)} flight={flight} />)}
    </section>
  );
}

/** A leaf (no page content): the path is built once a flight, however often the panel renders. */
function FlightPath({ flight }: { flight: FlownFlight }) {
  const { viewer } = useApp();
  useEffect(() => {
    if (!isCesiumViewerUsable(viewer)) return undefined;
    const entity = viewer.entities.add({
      id: `pilot-history-${flight.number}`,
      name: `Flight #${flight.number}`,
      polyline: {
        positions: flight.poses.map((pose) => Cesium.Cartesian3.fromDegrees(pose.lon, pose.lat, pose.altM)),
        width: 3,
        material: Cesium.Color.fromCssColorString(historyColor(flight)).withAlpha(0.85),
        clampToGround: false,
      },
    });
    viewer.scene.requestRender();
    return () => {
      if (!isCesiumViewerUsable(viewer)) return;
      viewer.entities.remove(entity);
      viewer.scene.requestRender();
    };
  }, [viewer, flight]);
  return null;
}
