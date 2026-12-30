/**
 * InspectorColumn.tsx
 * -------------------
 * The right column's panels, top to bottom: the Camera panel (with the wind switch and the layer toggles), then the wind
 * panel. The Procedure panel is in the grid area below the column (`ops` under `hud`), so the wind panel is always
 * above it (the user, 2026-11-22).
 */

import HUD from "./HUD";
import HudLayers from "./HudLayers";
import WindPanel from "./WindPanel";
import WindSwitch from "./WindSwitch";

export default function InspectorColumn() {
  return (
    <>
      <HUD>
        <WindSwitch />
        <HudLayers />
      </HUD>
      <WindPanel />
    </>
  );
}
