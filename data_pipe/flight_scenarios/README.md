# flight_scenarios

`flight_scenarios` is the data-to-modeling seam. It reads model-ready arrivals through
`data/harvest/<ICAO>/arrivals/manifest.json` and produces serializable
`FlightScenario` records for optimization and evaluation.

## Architecture

```text
harvest tracks (HAE)
  → arrivals/manifest.json (assigned, published CIFP path, final-entry crop)
  → datum.flights_to_msl() (HAE → MSL)
  → FlightScenario
       ├─ initial: observed state at terminal entry
       ├─ target: observed end or published runway Path Point
       ├─ aircraft: per-flight type resolved from type/icao24/fallback
       └─ aero: matching aerodynamic parameters
  → optimizer / reference evaluation
```

The package does not glob JSON files and does not accept the removed per-runway landing
arrays. The arrival manifest is already the all-runway, de-duplicated roster.

## Scenario record

```python
FlightScenario(
    initial=GeodeticState(lat, lon, alt, V, psi, gamma, m),
    target=GeodeticState(...),
    aircraft=Aircraft,
    aero=AeroParams,
    source={
        "id": ...,
        "icao24": ...,
        "runway": ...,
        "landing_time_utc": ...,
        "entry_time_utc": ...,
        "target_source": ...,
        "altitude_source": ...,
    },
)
```

Position comes from the track. Velocity, math-ENU heading, and flight-path angle are fit
from a short sample window. Aircraft resolution finds the ICAO type (declared type, then
`icao24`), then flies a hand-tuned preset, the decision of `simulation/aircraft/performance_index.json`
(the type's own parameters, a substitute airframe, or excluded), or the type's own OpenAP
model; a flight with no dynamics is kept without them and says so (`NoAircraftDynamics`).

## Target modes

- Default: target the final observed sample.
- `target_from_threshold=True`: target the arrival record's `runway_target`, whose position,
  threshold crossing height, course, and glidepath came from the published CIFP Path Point.

Canonical harvest arrivals always carry that target. The static
`runway_thresholds.json` lookup remains only for synthetic/in-memory scenarios.

## Vertical datum

Harvest geometry is HAE because Cesium needs ellipsoidal height. Scenario state, runway
elevations, CIFP altitudes, and evaluation gates are MSL. `datum.flights_to_msl()` converts
HAE → MSL exactly once and tags the result, while `build_scenario()` also protects direct
in-memory callers. Unknown altitude sources fail instead of being guessed.

## Use

The callers build one scenario at a time: `build_scenario(flight, ...)` on a converted flight
(`datum.flights_to_msl`), or `build.scenario_from_rows(...)` on a shared-layer window's MSL rows
(the optimizer's commanded aircraft). The scenario-set CLI (`./py -m flight_scenarios`) and its
batch layer were deleted on 2026-11-20 (architecture review §5: no consumer left); the sets it wrote
stay in `data/flight_scenarios/`.

## Tests

```bash
conda run -n aviation pytest -o "pythonpath=. simulation/geokit/src" data_pipe/flight_scenarios/tests -q
```
