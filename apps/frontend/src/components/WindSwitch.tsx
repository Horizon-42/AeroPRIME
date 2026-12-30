/**
 * WindSwitch.tsx
 * --------------
 * THE PAGE'S WIND SWITCH (`AppContext.windOn`), on by default, in the Camera panel above the layers. ONE control for the
 * wind input and the wind layer (the user, 2026-11-22): on, the backend flies with the wind AND the wind is drawn in 3D
 * with its panel; off, neither.
 *
 * What it does in each task: `AppContext.windOn`.
 */

import { useApp } from "../context/AppContext";

export const WIND_SWITCH_TITLE = "Wind: the input and the 3D layer together. On: live flights of an air-referenced " +
  "Learning set and Solve runs fly with the recorded wind, and the wind is drawn with its panel. Off: a live flight sees " +
  "no wind from the picked instruction on (so it may leave the stored path), a Solve run none at all, and nothing is " +
  "drawn. A ground-referenced set or line flies the same either way. In Fly, off is the Wind card's No wind.";

export default function WindSwitch() {
  const { windOn, setWindOn } = useApp();
  return (
    <label className="hud-wind-switch" title={WIND_SWITCH_TITLE}>
      <span className="hud-wind-switch-title">Wind</span>
      <span className="hud-wind-switch-state">{windOn ? "Input and layer on" : "Off"}</span>
      <input type="checkbox" role="switch" checked={windOn} onChange={() => setWindOn(!windOn)} aria-label="Wind" />
      <span className="hud-switch-track" aria-hidden="true"><span className="hud-switch-knob" /></span>
    </label>
  );
}
