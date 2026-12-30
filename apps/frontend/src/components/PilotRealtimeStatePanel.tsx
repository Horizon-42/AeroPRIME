import type { ReactNode } from "react";
import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import type { PilotSnapshot } from "../pilot/pilotClient";
import type {
  DynamicsComparisonDelta,
  DynamicsComparisonDeltas,
  DynamicsComparisonSystem,
} from "../pilot/dynamicsComparisonClient";
import { shownHeadingDeg } from "../utils/aircraftOrientation";
import { formatCoord } from "./PilotInitialStateOverlay";
import type { PilotWindReadout } from "../pilot/pilotClient";
import { formatFromDeg } from "../wind/windText";

interface PilotRealtimeStatePanelProps {
  snapshot: PilotSnapshot | null;
  visible: boolean;
  /**
   * Per-row deviations appended as coloured chips: Fly's dynamics comparison passes the A/C/D/F
   * errors vs the reference B. The main rows keep showing B's state and each chip is its
   * keyed deviation.
   */
  comparisonDeltas?: DynamicsComparisonDeltas | null;
  /** The systems backing ``comparisonDeltas`` (for the per-chip colours/labels). */
  comparisonSystems?: DynamicsComparisonSystem[] | null;
}

export default function PilotRealtimeStatePanel({
  snapshot,
  visible,
  comparisonDeltas = null,
  comparisonSystems = null,
}: PilotRealtimeStatePanelProps) {
  const [portalTarget, setPortalTarget] = useState<HTMLElement | null>(null);

  useEffect(() => {
    setPortalTarget(
      document.querySelector<HTMLElement>(".cesium-overlay-container"),
    );
  }, []);

  if (!visible || !snapshot || !portalTarget) return null;
  const { command, actuators } = snapshot;

  // During a dynamics comparison, build the colored A/C/D deviation strip for a given
  // error field; returns null otherwise so the rows render exactly as before.
  const showDeltas = comparisonDeltas !== null && comparisonSystems !== null;
  const compareExtra = (
    field: keyof DynamicsComparisonDelta,
    fractionDigits: number,
    signed: boolean,
  ): ReactNode =>
    comparisonDeltas !== null && comparisonSystems !== null ? (
      <ComparisonDeltaStrip
        systems={comparisonSystems}
        deltas={comparisonDeltas}
        field={field}
        fractionDigits={fractionDigits}
        signed={signed}
      />
    ) : null;

  return createPortal(
    <aside className="pilot-realtime-panel" aria-label="Realtime aircraft state">
      <span className="pilot-realtime-title">Live State</span>
      <dl className="pilot-realtime-readouts" aria-live="polite">
        <RealtimeReadout label="Time" value={`${snapshot.elapsedS.toFixed(1)} s`} />
        <RealtimeReadout label="Latitude" value={formatCoord(snapshot.state.lat, "N", "S")} />
        <RealtimeReadout label="Longitude" value={formatCoord(snapshot.state.lon, "E", "W")} />
        <RealtimeReadout
          label="Altitude"
          value={`${snapshot.state.altM.toFixed(0)} m`}
          extra={compareExtra("alt", 1, true)}
        />
        {showDeltas ? (
          <RealtimeReadout
            label="Horizontal Error (vs B)"
            value="0 m"
            extra={compareExtra("horiz", 1, false)}
          />
        ) : null}
        <RealtimeReadout
          label="Airspeed"
          value={`${snapshot.state.speedMps.toFixed(1)} m/s`}
          extra={compareExtra("speed", 1, true)}
        />
        <RealtimeReadout
          label="Heading"
          value={`${shownHeadingDeg(snapshot.state.headingDeg).toFixed(0)}°`}
          extra={compareExtra("head", 2, false)}
        />
        <RealtimeReadout
          label="Path Angle"
          value={`${snapshot.state.flightPathDeg.toFixed(2)}°`}
          extra={compareExtra("fpa", 2, true)}
        />
        {snapshot.wind ? <WindReadouts wind={snapshot.wind} /> : null}
        <RealtimeReadout
          label="Command"
          value={`thrust ${percent(command.thrustFraction)} | bank ${command.bankDeg.toFixed(1)}° | n ${command.loadFactor.toFixed(2)}`}
          wide
        />
        <RealtimeReadout
          label="Thrust"
          value={`${percent(actuators.thrustFraction)} (${(snapshot.thrustN / 1000).toFixed(1)} kN) | ceiling ${percent(snapshot.thrustCeilingFraction)}`}
          wide
        />
        <RealtimeReadout label="Bank" value={`${actuators.bankDeg.toFixed(1)}°`} />
        <RealtimeReadout label="Load Factor" value={`${actuators.loadFactor.toFixed(3)} g`} />
        <RealtimeReadout
          label="Lift n"
          value={`${snapshot.aero.actualLoadFactor.toFixed(3)} g`}
        />
        <RealtimeReadout
          label="Lift Coefficient"
          value={snapshot.aero.liftCoefficient.toFixed(3)}
        />
        <RealtimeReadout
          label="Drag Coefficient"
          value={snapshot.aero.dragCoefficient.toFixed(3)}
        />
      </dl>
    </aside>,
    portalTarget,
  );
}

/** The wind where the aircraft is (a live flight; a comparison playback flies none and shows none): what it is, what
 * it does to the aircraft on its heading, and the aircraft's motion over the ground. */
export function WindReadouts({ wind }: { wind: PilotWindReadout }) {
  if (wind.kind === "none") return <RealtimeReadout label="Wind" value="none" />;
  const cross = Math.abs(wind.crosswindMps) < 0.05
    ? "0.0 m/s"
    : `${Math.abs(wind.crosswindMps).toFixed(1)} m/s from ${wind.crosswindMps > 0 ? "left" : "right"}`;
  const head = wind.headwindMps >= 0
    ? `head ${wind.headwindMps.toFixed(1)}`
    : `tail ${(-wind.headwindMps).toFixed(1)}`;
  return (
    <>
      <RealtimeReadout label="Wind" value={`from ${formatFromDeg(wind.fromDeg)} · ${wind.speedMps.toFixed(1)} m/s`} />
      <RealtimeReadout label="Head / Cross" value={`${head} m/s · cross ${cross}`} wide />
      <RealtimeReadout
        label="Ground"
        value={`${wind.groundSpeedMps.toFixed(1)} m/s · track ${formatFromDeg(wind.trackDeg)}`}
      />
    </>
  );
}

/** A thrust fraction as a percentage of the installed maximum. */
function percent(fraction: number): string {
  return `${(fraction * 100).toFixed(1)} %`;
}

/** Signed value with a "+" on positives and small magnitudes collapsed to 0
 * (no trailing unit), e.g. "+5.2", "-2.1", "0.0". */
function formatSignedCompact(value: number, fractionDigits: number): string {
  const zeroThreshold = 0.5 * 10 ** -fractionDigits;
  const normalizedValue = Math.abs(value) < zeroThreshold ? 0 : value;
  const prefix = normalizedValue > 0 ? "+" : "";
  return `${prefix}${normalizedValue.toFixed(fractionDigits)}`;
}

function RealtimeReadout({
  label,
  value,
  wide = false,
  extra = null,
}: {
  label: string;
  value: string;
  wide?: boolean;
  extra?: ReactNode;
}) {
  return (
    <div className={wide ? "pilot-realtime-readout pilot-realtime-readout-wide" : "pilot-realtime-readout"}>
      <dt>{label}</dt>
      <dd>{value}</dd>
      {extra}
    </div>
  );
}

/** Dynamics comparison: one colored chip per compared system (A/C/D) showing its error
 * vs the reference B for a single field, appended under the B value. */
function ComparisonDeltaStrip({
  systems,
  deltas,
  field,
  fractionDigits,
  signed,
}: {
  systems: DynamicsComparisonSystem[];
  deltas: DynamicsComparisonDeltas;
  field: keyof DynamicsComparisonDelta;
  fractionDigits: number;
  signed: boolean;
}) {
  return (
    <div className="pilot-realtime-deltas">
      {systems.map((system) => {
        const delta = deltas[system.key];
        if (delta === undefined) return null; // B (the reference) has no delta
        const [r, g, b] = system.colorRgba;
        const value = delta[field];
        // Decimals only help small deviations; for large ones (e.g. a km-scale
        // horizontal error early in a trajectory) they are noise — drop them.
        const digits = Math.abs(value) >= 100 ? 0 : fractionDigits;
        return (
          <span
            key={system.key}
            className="pilot-realtime-delta"
            style={{ color: `rgb(${r}, ${g}, ${b})` }}
            title={system.label}
          >
            {system.key}{" "}
            {signed ? formatSignedCompact(value, digits) : Math.abs(value).toFixed(digits)}
          </span>
        );
      })}
    </div>
  );
}
