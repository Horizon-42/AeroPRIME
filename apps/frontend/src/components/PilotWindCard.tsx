/**
 * PilotWindCard.tsx
 * -----------------
 * Fly's wind: the wind the next flight starts in (backend `simulation_backend.read_wind`) — no wind, one wind set by
 * hand (the direction it blows FROM and its speed, the same at every height), or the wind recorded near the airport
 * on a day and at a UTC time (it changes with the height and through the flight).
 * The days offered are those the backend's field knows (`GET /wind/days`). What it shows and sets is `wind/useFlyWind.ts`'s.
 */

import type { FlyWind, PilotWindKind } from "../wind/useFlyWind";
import { DEFAULT_START_OF_DAY_S } from "../wind/useFlyWind";
import { clockText, dayLabel } from "../wind/windText";
import { EnglishNumberInput } from "./PilotInitialStateOverlay";

const DAY_S = 86_400;

const KIND_LABELS: Record<PilotWindKind, string> = { none: "No wind", uniform: "Set", field: "Recorded" };

interface PilotWindCardProps {
  wind: FlyWind;
  /** The airport whose recorded days are offered. */
  airport: string;
  disabled: boolean;
  /** The live flight flies another wind until the next Reset. */
  awaitsReset: boolean;
}

export default function PilotWindCard({ wind, airport, disabled, awaitsReset }: PilotWindCardProps) {
  const { kind, uniform, startUtcS } = wind;
  const days = wind.days.status === "ready" ? wind.days.days : [];
  const noField = wind.days.status === "ready" && days.length === 0;
  const day = startUtcS === null ? null : Math.floor(startUtcS / DAY_S) * DAY_S;
  const secondsOfDay = startUtcS === null || day === null ? DEFAULT_START_OF_DAY_S : startUtcS - day;

  return (
    <section className="pilot-control-zone pilot-wind-card" aria-label="Wind">
      <h4 className="pilot-panel-section-title">Wind</h4>
      <div className="pilot-wind-kinds" role="group" aria-label="Wind kind">
        {(Object.keys(KIND_LABELS) as PilotWindKind[]).map((option) => (
          <button
            key={option}
            type="button"
            aria-pressed={kind === option}
            disabled={disabled || (option === "field" && noField)}
            onClick={() => wind.choose(option)}
          >
            {KIND_LABELS[option]}
          </button>
        ))}
      </div>

      {kind === "uniform" ? (
        <div className="pilot-wind-fields">
          <label>
            <span>From (°)</span>
            <EnglishNumberInput
              value={uniform.fromDeg}
              min={0}
              max={360}
              step="5"
              disabled={disabled}
              onCommit={(fromDeg) => wind.setUniform({ ...uniform, fromDeg: fromDeg % 360 })}
            />
          </label>
          <label>
            <span>Speed (m/s)</span>
            <EnglishNumberInput
              value={uniform.speedMps}
              min={0}
              max={60 /* MIRROR of simulation_backend.MAX_UNIFORM_WIND_MPS */}
              step="1"
              disabled={disabled}
              onCommit={(speedMps) => wind.setUniform({ ...uniform, speedMps })}
            />
          </label>
        </div>
      ) : null}

      {kind === "field" && day !== null ? (
        <div className="pilot-wind-fields">
          <label>
            <span>Day</span>
            <select
              className="pilot-select-input"
              value={day}
              disabled={disabled}
              onChange={(event) => wind.setStart(Number(event.target.value) + secondsOfDay)}
            >
              {days.map((d) => <option key={d} value={d}>{dayLabel(d)}</option>)}
            </select>
          </label>
          <label>
            <span>Start (UTC)</span>
            <input
              type="time"
              className="pilot-select-input"
              value={clockText(secondsOfDay)}
              disabled={disabled}
              onChange={(event) => {
                const [h, m] = event.target.value.split(":").map(Number);
                if (Number.isFinite(h) && Number.isFinite(m)) wind.setStart(day + h * 3600 + m * 60);
              }}
            />
          </label>
        </div>
      ) : null}

      {noField ? <p className="dyncmp-hint">No recorded wind for {airport}.</p> : null}
      {kind === "field" && wind.days.status === "loading" ? <p className="dyncmp-hint">The recorded days are loading.</p> : null}
      {wind.days.status === "failed" ? (
        <p className="dyncmp-hint" role="alert">
          Recorded wind not available: {wind.days.problem}{" "}
          <button type="button" onClick={wind.retryDays}>Retry</button>
        </p>
      ) : null}
      {awaitsReset ? <p className="dyncmp-hint">The flight keeps its wind until Reset.</p> : null}
      <p className="dyncmp-hint">
        {kind === "none" ? "The aircraft flies in still air." : null}
        {kind === "uniform" ? "One wind at every height; the aircraft moves with the air." : null}
        {kind === "field" ? "The wind measured by aircraft near the airport, at the flight's height and time." : null}
      </p>
    </section>
  );
}
