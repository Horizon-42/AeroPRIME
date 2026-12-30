# Architecture overview

Moved out of the root `CLAUDE.md` on 2026-11-05 to keep it small. Subsystem detail lives in each
directory's own `CLAUDE.md` and reference doc.

## Data flow

```
OpenSky history DB → trajectory_data_process.harvest → tracks/manifest.json (all outcomes, HAE)
    ├→ observed evaluation + generate_czml.py → trajectories.czml → useCzmlLoader
    └→ arrivals/manifest.json (model-ready final arrivals)
         ├→ flight_scenarios → optimization/evaluation
         └→ ts_transformer training/prediction
```

`harvest/` stages: fetch → reconstruct → assign (one runway per track) → `tracks/` + `approach/`.

Static data: OurAirports CSV → `preprocess_airports.py` → `runway.geojson`; ARINC 424 CIFP →
`preprocess_waypoints.py` / `preprocess_procedures.py` → `waypoints.geojson` / procedure details.

Modeling pipeline: `arrivals/manifest.json` → `flight_scenarios` (`FlightScenario`: initial+target
`GeodeticState`, `AircraftSpec`, `AeroParams`, source incl. `entry_time_utc`) →
`optimization/scenario_solve.py` (one solve; `traffic_optimization.py` over the shared traffic windows;
`*_states.json` + `*_eval.json`) →
`build_scenario_comparison_czml.py` (3-colour comparison CZML) + `evaluation` (report JSON/HTML).
TS training reads the same arrival manifest directly. `flight_scenarios` sits between the data
plane and the modeling plane — depends downward on modeling primitives, imported upward by both
consumers (no cycles); it is a package of its own deliberately (an optimizer or learning lane package would be a cycle).

## Key data formats

- **CZML**: JSON array; first element is a "document" packet (clock config), subsequent entity
  packets carry time-sampled positions via `cartographicDegrees: [secondsOffset, lon, lat, altMetres, ...]`
- **GeoJSON**: static layers (runways, waypoints, OCS surfaces)
- **Airport config**: `aeroviz-4d/public/data/airports/<CODE>/airport.json` (per airport) — `{code, lon, lat, height}`
- **Evaluation record** (one JSON/trajectory): `{source, initial_state, target_state, final_time_s, states[], controls[]}`
  — controls 1:1 ZOH-aligned with states; unsolved = empty states+controls; reference records
  (observed track in same contract) have `controls == []`; solved records require
  `final_time_s == states[-1].t`
