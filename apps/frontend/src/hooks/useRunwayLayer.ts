/**
 * useRunwayLayer.ts
 * -----------------
 * The airport's runways on the ground: `runway.geojson` (from OurAirports, `preprocess_airports.py`) loaded as one
 * GeoJSON data source "runways", every polygon draped on the terrain (`ClassificationType.TERRAIN`, so it never hides an
 * aircraft or a procedure entity). A runway surface is dark grey with a yellow edge; a feature whose `zone_type` is
 * `landing_zone` is pale green with a green edge and lies above the surface where they overlap.
 *
 * Shown by `layers.runways`; loaded again when the airport changes. A missing file is a warning (an airport not
 * preprocessed yet), any other failure an error.
 */

import { useEffect, useRef } from "react";
import * as Cesium from "cesium";
import { useApp } from "../context/AppContext";
import { airportDataUrl } from "../data/airportData";
import { fetchJson, isMissingJsonAsset } from "../utils/fetchJson";
import { isCesiumViewerUsable } from "../utils/isCesiumViewerUsable";

const RUNWAY_SURFACE_FILL = new Cesium.Color(0.15, 0.15, 0.15, 0.85);
const RUNWAY_SURFACE_STROKE = Cesium.Color.YELLOW;
const LANDING_ZONE_FILL = new Cesium.Color(0.65, 0.9, 0.65, 0.35);
const LANDING_ZONE_STROKE = new Cesium.Color(0.3, 0.7, 0.3, 0.9);

export function useRunwayLayer(): void {
  const { viewer, layers, activeAirportCode } = useApp();
  // A direct reference: GeoJsonDataSource.load() renames the source after its URL, so a lookup by name is unreliable.
  const dsRef = useRef<Cesium.GeoJsonDataSource | null>(null);

  useEffect(() => {
    if (!viewer || !activeAirportCode) return;

    let cancelled = false;
    let added = false;
    const runwayUrl = airportDataUrl(activeAirportCode, "runway.geojson");
    const dataSource = new Cesium.GeoJsonDataSource("runways");

    fetchJson<unknown>(runwayUrl)
      .then((geojson) => dataSource.load(geojson, {
        clampToGround: true,
        fill: RUNWAY_SURFACE_FILL,
        stroke: RUNWAY_SURFACE_STROKE,
        strokeWidth: 2,
      }))
      .then((ds) => {
        if (cancelled) return;
        viewer.dataSources.add(ds);
        added = true;
        dsRef.current = ds;
        ds.show = layers.runways;

        // Each polygon: its zone's colours, the landing zone above the surface, draped on the terrain only.
        ds.entities.values.forEach((entity) => {
          if (!entity.polygon) return;
          const zoneType = entity.properties?.zone_type?.getValue(Cesium.JulianDate.now());
          const isLandingZone = zoneType === "landing_zone";
          entity.polygon.material = new Cesium.ColorMaterialProperty(isLandingZone ? LANDING_ZONE_FILL : RUNWAY_SURFACE_FILL);
          entity.polygon.outline = new Cesium.ConstantProperty(true);
          entity.polygon.outlineColor = new Cesium.ConstantProperty(isLandingZone ? LANDING_ZONE_STROKE : RUNWAY_SURFACE_STROKE);
          entity.polygon.zIndex = new Cesium.ConstantProperty(isLandingZone ? 2 : 1);
          entity.polygon.classificationType = new Cesium.ConstantProperty(Cesium.ClassificationType.TERRAIN);
        });
      })
      .catch((error) => {
        if (isMissingJsonAsset(error)) {
          console.warn(`[RunwayLayer] ${runwayUrl} not found.`);
        } else {
          console.error("[RunwayLayer] Failed to load runway.geojson:", error);
        }
      });

    dataSource.show = layers.runways;

    return () => {
      cancelled = true;
      dsRef.current = null;
      if (added && isCesiumViewerUsable(viewer)) {
        viewer.dataSources.remove(dataSource, true);
      }
    };
  }, [viewer, activeAirportCode]);

  useEffect(() => {
    if (dsRef.current) dsRef.current.show = layers.runways;
  }, [layers.runways]);
}
