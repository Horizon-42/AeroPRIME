# judge — file-based trajectory judging + batch metrics (the evaluation's core)

Moved from `apps/evaluation/` (architecture step 2, 2026-11-11): the core (`records`, `arrival`, `thresholds`,
`speed_gate`, `wind`, `context`, `metrics`, `reference`, `stats`; `record_writer`, the write side, moved here by
architecture review 2.1, 2026-11-20). The executor's landing judge (from `ts_transformer/autopilot/judge.py`) is
`simulation/landing_judge.py` since architecture review 2.4 (2026-11-20): in `judge/` it made judge ⇄ executor and
judge ⇄ vocabulary cycles; the core reads neither (`tests/test_architecture.py`). The reports stay in `apps/evaluation/` (`cli`, `__main__`, `visualize`), its tests in `apps/evaluation/tests/`; the assessment context is built from the harvest's runways by
`trajectory_data_process.harvest.assessment_context`. Imports nothing outside `simulation/`.

It reads `geokit`, `final_approach`, `aircraft`, `aerodynamic_model`, `wind`, `traffic_scene` and numpy (checked
2026-11-20, architecture review §5; the core reads no executor and no vocabulary). Judges records against
published approach geometry; the harvest (`final_approach`) decides *which* runway, this
tree decides *how good*. Report schema: `terminal-approach-evaluation-v10`.

**This file is an index**: each line ends in the ID of its full text in
`docs/apps/evaluation/EVALUATION_REFERENCE.md` (moved there verbatim 2026-09-16, with dated corrections). A new
fact gets a new ID there and one line here.

## Gates & batch metrics (`simulation/judge/thresholds.py`, `simulation/judge/speed_gate.py`)

- **Lateral = half the published runway width, and that is the whole rule**
  (`LATERAL_CRITERION_ID = "runway_half_width_at_threshold"`, 15.24–22.86 m) — a
  landing-geometry claim, NOT navigation containment (EV1).
- **Vertical ∈ [−22, +22] m** from the published LTP+TCH path (ICAO Doc 9613 RNP APCH Baro-VNAV
  FAS): LPV always; LNAV/VNAV when the runway's own RNAV approach publishes those minima and a
  runway-leg path (`Runway.baro_vnav_minima`: KRDU 32, KSMF 35R — no caller flag); a runway with
  no RNAV procedure (KRDU 14) grades vertical indeterminate. Gates judge the TRUE-dynamics
  rollout's final state (EV2).
- **Speed ∈ [V_ref,lo·√max(n,1), V_ref,hi + 20 kt] at the crossing, anchored on the type's
  PUBLISHED approach speed** (v9; design and sources `docs/apps/evaluation/THRESHOLD_SPEED_GATE.md`). The table is
  `simulation/aircraft/reference_speeds.json` — **adding a type is a cited JSON row, never a code change**.
  Type from `source.dynamics_typecode` (computed) or `source.aircraft_type` (observed); composed
  into the verdict for ALL subjects; observed = the fitted ground speed along the course less the airport's wind
  field, as an indicated airspeed (`judge.field_wind`, wind design W7, the user 2026-11-20), else a STATED ground-speed
  proxy; pass/fail against a determinate window;
  `indeterminate` only when nothing can be judged, reason on the row. **Never compare observed and
  computed speed rates as one quantity; quote speed rates per `target_source`** (EV3).
- **A jet with no published minimum mass takes its class's median ratio** (business jet 0.655, airliner 0.642;
  `reference_speeds.json` v2 `min_mass_classes`, user 2026-11-14): derived and stated (`min_mass_class` on the bounds,
  `speed_class_min_mass` in the report); observed windows only (EV26).
- **A computed speed read as a ground speed, on request** (`ground_speed_wind` /
  `--computed-speed-is-ground-speed`, default OFF): a model flown without wind is judged plus the METAR headwind at the
  crossing's UTC; off, nothing changes (EV23).
- **A computed record flown IN the wind is judged on the indicated airspeed it flew** (`flown_airspeed_ms`, criterion
  `…_flown_indicated_airspeed`; the landing judge's `FlownWind`, wind design W7): never beside `ground_speed_wind`, never
  for an observed record (EV27).
- **Report v10 records each wind field it read by its file's SHA-256** (`wind_fields`); v9 is not read, its reports
  are made again (the user 2026-11-20) (EV28).
- Batch metrics: solve/success rates, lateral mean/p95/max, vertical spreads, flight times,
  path-shape deviation at 101 arc-length fractions (EV4).
- Read side is **manifest-ONLY** (`summary.json` roster; no glob fallback — globbing counted
  orphans); `categories.json` entries carry an explicit `"constrained": bool`, written and checked only by the root module `published_categories` (a malformed manifest refused by name; review 4.4) (EV5).

## Gotchas (recurring, verified)

- **A navigation-standard bound that never binds is worse than no bound at all** — the old
  guidance term bound 0 times and published `guidance_lateral_m` 2× wrong, unnoticed because it
  was inert (EV6).
- **A record's `target_state` is not authority on where the runway is — the assessment context
  is**: the frame origin is `context.threshold_lat/lon`, both coordinates cross-checked when
  `target_source == "runway_threshold"`; a record with no `target_source` gets the STRICT
  reading (EV7).
- **The report schema version has FOUR homes** (producer; `data_pipe/flight_series/lateral_eligibility.py`
  imports it; `apps/frontend/src/data/evaluationReport.ts` mirrors it; fixtures import it). A frontend
  "evaluation report is malformed" usually means the VERSION disagrees. Same for
  `thresholds.CONTEXT_SCHEMA_VERSION` (EV8).

## Judging observed (ADS-B) data

- Observed grading is the SAME state interpolation as computed grading: `source.crossing_span`
  (`short_line_bracket` / `fitted_tail`, `final_approach.crossing`) says where the crossing lives;
  `final_time_s` stays on the last MEASURED row (the report's `methodology.event.final_time_s` says
  so); an estimated event on a record without a span is stale and raises (the harvest's
  `--observed-only` rebuilds it) (EV9).
- **An observed bracket's height is read from the short final line before it** (robust line over the 1500 m up to
  the bracket), never the pair's interpolation (near the ground the sample past the threshold repeats a stale
  altitude); the marker's `alt_msl_m`, null → vertical indeterminate (user 2026-11-14) (EV24).
- **The published observed baseline holds only the flights a model can fly** (user 2026-11-14):
  `evaluate_batch_and_subset` makes the whole report and a subset's in one pass; the subset's `population` block names
  its rule and each reason's count. The harvest's whole report stays (the training data's lateral roster reads it) (EV25).
- **An observed track's `states[-1]` is NOT its arrival** (966/996 KRDU tracks end a median 325 m
  short, airborne) — grading the final state measures where coverage stopped (EV10).
- ADS-B altitude is quantised to 25 ft = 7.62 m, so a single sample cannot resolve a crossing;
  the least-squares fit does (EV11). The fit window `[−5000, −300]` m
  (`final_approach.fit.DEFAULT_WINDOW_M`) is a methodological choice: starting at the FAF biases
  HIGH, below ~3 km the baseline is too short (EV13).

## Seams, streaming, precision

- **`_require_target_agrees_with_runway_data` binds EVERY producer claiming
  `target_source == "runway_threshold"` to `harvest.airports.Runway` within 1 cm** — changing the
  tolerance or any producer's target needs both ends checked together
  (`apps/evaluation/tests/test_pipeline_integration.py::test_constrained_optimizer_target_is_graded_against_the_same_threshold`) (EV14).
- **Batches are STREAMED** (`iter_records`, contexts resolved from `summary.json` alone; ~0.5 MB
  per materialized record); a roster row that cannot be placed RAISES (EV15).
  `evaluation.visualize` reads in two passes and its verdicts must equal the streaming ones (EV16);
  `load_records` is kept for tests only (EV17).
- Records are written at a declared precision (`judge.record_writer.STATE_DECIMALS` /
  `CONTROL_DECIMALS`; 0 verdict changes on A/B) (EV18) — EXCEPT `initial_state` / `target_state`
  (the 1 cm target check), `t` (hard contracts) and controls (their own table) (EV19);
  `final_time_s` is read back off the serialized array, never recomputed (EV20);
  `build_scenario_comparison_czml.py` mirrors the table — **change them together** (EV21).
- **The record contract's write side is `judge/record_writer.py`** (state keys, precision, the solved / reference /
  unsolved kinds); every producer imports it, the batch layout stays in `simulation/judge/record_files.py` (EV22).
