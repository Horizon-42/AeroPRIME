/**
 * WindPanel.tsx
 * -------------
 * The wind panel in the right column, under the Camera panel (the user, 2026-11-22): the key of what the wind scene
 * draws (`WindScene` publishes it), shown while the wind switch is on and a task draws a wind. The right column sits
 * above the Procedure panel's area (grid areas `hud` over `ops`), so the wind panel is always above it.
 */

import { useWindShown } from "../wind/windStores";
import WindLegend from "./WindLegend";

export default function WindPanel() {
  const shown = useWindShown();
  return shown === null ? null : <WindLegend shown={shown} />;
}
