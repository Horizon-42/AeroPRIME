/**
 * PilotAircraftCard.tsx
 * ---------------------
 * Fly's aircraft: the ten offered types (large, medium, small — backend `fly_aircraft.FLY_AIRCRAFT`) in one select, and
 * every number the chosen type is flown by: the openap airframe (wing area, lift and drag polar, stall, installed
 * thrust, bypass ratio), the flown mass (the published maximum landing mass), its approach speed there, and the
 * actuators' limits and time constants (one set for every type). The backend sends each number; nothing is computed here.
 */

import type { AircraftSizeClass, PilotAircraftConfig, PilotAircraftType, PilotLimits } from "../pilot/pilotClient";
import { knotsToMetresPerSecond } from "../utils/procedureGeoMath";

const SIZE_CLASS_LABELS: Record<AircraftSizeClass, string> = {
  large: "Large (wide body)",
  medium: "Medium (narrow body)",
  small: "Small (regional)",
};
const SIZE_CLASS_ORDER: readonly AircraftSizeClass[] = ["large", "medium", "small"];

interface PilotAircraftCardProps {
  aircraftConfigs: PilotAircraftConfig[];
  limits: PilotLimits | null;
  selected: PilotAircraftConfig | null;
  disabled: boolean;
  onChange: (aircraftType: PilotAircraftType) => void;
}

export default function PilotAircraftCard({
  aircraftConfigs,
  limits,
  selected,
  disabled,
  onChange,
}: PilotAircraftCardProps) {
  return (
    <section className="pilot-control-zone pilot-aircraft-card" aria-label="Aircraft">
      <h4 className="pilot-panel-section-title">Aircraft</h4>
      <label className="pilot-aircraft-select">
        <span>Type</span>
        <select
          className="pilot-select-input"
          value={selected?.code ?? ""}
          disabled={disabled || aircraftConfigs.length === 0}
          onChange={(event) => onChange(event.target.value)}
        >
          {aircraftConfigs.length === 0 ? <option value="">Unavailable</option> : null}
          {SIZE_CLASS_ORDER.map((sizeClass) => {
            const members = aircraftConfigs.filter((aircraft) => aircraft.sizeClass === sizeClass);
            return members.length === 0 ? null : (
              <optgroup key={sizeClass} label={SIZE_CLASS_LABELS[sizeClass]}>
                {members.map((aircraft) => (
                  <option key={aircraft.code} value={aircraft.code}>
                    {aircraft.code} · {aircraft.name}
                  </option>
                ))}
              </optgroup>
            );
          })}
        </select>
      </label>
      {selected ? (
        <dl className="pilot-plan-readouts pilot-aircraft-parameters" aria-label="Aircraft parameters">
          <Parameter label="Mass (MLW)" value={`${thousands(selected.massKg)} kg`}
            title={`The flown mass: the maximum landing mass (MTOW ${thousands(selected.maxTakeoffMassKg)} kg)`} />
          <Parameter label="Vref" value={`${knotsToMetresPerSecond(selected.terminalSpeedKt).toFixed(0)} m/s`}
            title={`The published approach speed at the flown mass (${selected.terminalSpeedKt.toFixed(0)} kt)`} />
          <Parameter label="Wing S" value={`${selected.wingAreaM2.toFixed(1)} m²`} />
          <Parameter label="CL max" value={selected.clMax.toFixed(2)}
            title={`Lift beyond ${(selected.stallThreshold * 100).toFixed(0)} % of it is cut by the stall factor ${selected.kStall}`} />
          <Parameter label="CD0" value={selected.cd0.toFixed(3)} />
          <Parameter label="k" value={selected.k.toFixed(3)} title="Induced drag: CD = CD0 + k·CL²" />
          <Parameter label="Max thrust" value={`${(selected.maxThrustN / 1000).toFixed(1)} kN`}
            title="Static installed maximum; the ceiling falls with speed and height by the bypass ratio" />
          <Parameter label="BPR" value={selected.bypassRatio.toFixed(1)} />
          {limits ? (
            <>
              <Parameter label="Thrust" value={`${percent(limits.thrustFraction[0])} … ${percent(limits.thrustFraction[1])}`}
                title={`Time constant ${limits.timeConstantsS.thrust} s; negative = speed brakes, flaps and gear`} />
              <Parameter label="Bank" value={`± ${limits.maxBankDeg.toFixed(0)}°`}
                title={`Time constant ${limits.timeConstantsS.bank} s; rolls at most ${limits.rollRateDegS}°/s`} />
              <Parameter label="Load factor" value={`${limits.loadFactor[0]} … ${limits.loadFactor[1]}`}
                title={`Time constant ${limits.timeConstantsS.loadFactor} s`} />
              <Parameter label="Lag τ" value={`${limits.timeConstantsS.thrust} / ${limits.timeConstantsS.bank} / ${limits.timeConstantsS.loadFactor} s`}
                title="Thrust / bank / load factor: each actuator follows its command as a first-order lag" />
            </>
          ) : null}
        </dl>
      ) : null}
    </section>
  );
}

function Parameter({ label, value, title }: { label: string; value: string; title?: string }) {
  return (
    <div title={title}>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

/** A mass as the dock writes it: whole kilograms with thousands separators. */
export function thousands(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}

function percent(fraction: number): string {
  return `${(fraction * 100).toFixed(0)} %`;
}
