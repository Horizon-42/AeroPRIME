/**
 * WindLegend.tsx
 * --------------
 * The wind layer's key, in the right column under the Camera panel (`WindPanel`): what is shown (time or kind), the
 * wind at each drawn height (highest first: an arrow the way the air moves, the direction it blows from, its speed, in
 * the streaks' colour), the speed scale, and a footnote of at most two lines (the heights, the streaks' speed-up and,
 * for the recorded wind, its source).
 */

import type { WindShown } from "../wind/windStores";
import { formatFromDeg } from "../wind/windText";
import {
  ANIMATION_SPEEDUP,
  WIND_SPEED_SCALE_MAX_MPS,
  windSpeedColor,
  windSpeedGradientCss,
} from "../wind/windParticles";

const SCALE_TICKS_MPS = [0, 10, 20, WIND_SPEED_SCALE_MAX_MPS];

/** The recorded wind's source: NOAA's MADIS aircraft reports (ACARS/AMDAR), served as hourly netCDF files
 *  (`data_pipe/trajectory_data_process/madis/fetch_madis_acars.py`; the field: `simulation/wind/field.py`). */
export const RECORDED_WIND_SOURCE = "Source: NOAA MADIS ACARS, netCDF";

/** The footnote (CSS clamps it to two lines; the whole text is its title). */
export function windFootnote(recorded: boolean): string {
  const drawn = `Heights MSL · streaks ${ANIMATION_SPEEDUP}× real speed`;
  return recorded ? `${drawn} · ${RECORDED_WIND_SOURCE}` : drawn;
}

export default function WindLegend({ shown }: { shown: WindShown }) {
  const rows = shown.profile ? [...shown.profile.layers].reverse() : [];
  return (
    <aside className="wind-legend" aria-label="Wind legend">
      <header className="wind-legend-head">
        <span className="wind-legend-title">Wind</span>
        <span className="wind-legend-caption">{shown.caption}</span>
      </header>
      {shown.note ? <p className="wind-legend-note">{shown.note}</p> : null}
      {rows.length > 0 ? (
        <table className="wind-legend-rows">
          <tbody>
            {rows.map(({ heightM, wind }) => {
              const rgb = wind ? windSpeedColor(wind.speedMps) : null;
              return (
                <tr key={heightM}>
                  <th scope="row">{heightM.toLocaleString("en-US")} m</th>
                  {wind && rgb ? (
                    <>
                      <td className="wind-legend-arrow">
                        <svg viewBox="-8 -8 16 16" width="16" height="16" aria-hidden="true"
                          style={{ transform: `rotate(${wind.fromDeg + 180}deg)`, color: `rgb(${rgb.join(",")})` }}>
                          <path d="M0 -7 L4.5 1 L1.4 1 L1.4 7 L-1.4 7 L-1.4 1 L-4.5 1 Z" fill="currentColor" />
                        </svg>
                      </td>
                      <td>from {formatFromDeg(wind.fromDeg)}</td>
                      <td className="wind-legend-speed">{wind.speedMps.toFixed(1)} m/s</td>
                    </>
                  ) : (
                    <td colSpan={3} className="wind-legend-unknown">not recorded</td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : null}
      {shown.profile ? (
        <div className="wind-legend-scale">
          <div className="wind-legend-bar" style={{ background: windSpeedGradientCss() }} />
          <div className="wind-legend-ticks">
            {SCALE_TICKS_MPS.map((tick) => (
              <span key={tick}>{tick === WIND_SPEED_SCALE_MAX_MPS ? `${tick}+` : tick}</span>
            ))}
            <span className="wind-legend-unit">m/s</span>
          </div>
          <p className="wind-legend-foot" title={windFootnote(shown.recorded)}>{windFootnote(shown.recorded)}</p>
        </div>
      ) : null}
    </aside>
  );
}
