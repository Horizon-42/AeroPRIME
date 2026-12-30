# final_approach — the single final-approach geometry

Runway frame, segment fit, arg-min runway assignment, threshold-event contract, and (`crossing.py`) the ONE
crossing-fraction/channel-interpolation pair plus the **crossing-span marker contract**. Pure `geokit` + stdlib:
**no I/O, no regulation constants**. Imported by BOTH `data_pipe/trajectory_data_process/harvest` and
`simulation/judge/arrival.py`.

**The split of responsibility is deliberate: assignment asks *which* runway (relative), `simulation/judge/arrival.py`
asks *how good* (absolute).**

## Contracts

- **`crossing.bracket_fraction` / `interpolate_channels` are the single definition of "where a sampled path crosses
  the plane"** — the harvest's direct bracket, the evaluator's crossing (computed AND observed) and the ts dataset's
  supervision truncation all call them (three hand-rolled copies used to exist).
- **Whether a crossing can be a landing on a runway is one rule** (`crossing.plane_crossing`,
  `within_landing_structure`, `parallel_cross_limit_m`, `MAX_PARALLEL_COURSE_DELTA_DEG`; architecture step 2.8,
  2026-11-11): the harvest's direct bracket, the labeller's landing passages (`labeller.read.landing_passages`), the
  executor's and the landing judge's limit (`vocabulary.airport.landing_cross_limit_m`) read it here; each caller keeps
  only its own projection (the harvest its runway's HAE frame, the others the airport frame). WHICH runway is assigned
  stays the harvest's alone (`assign_runway` / its bracket selection); the labeller reads that assignment.
- **`crossing_span` (validated here by `validate_crossing_span`, produced by `flight_scenarios.crossing_span`) is how an
  OBSERVED record says where its crossing lives**: `short_line_bracket` (the instrument-selected direct bracket:
  left_index + fraction, reproduced from the event, never re-derived; its `alt_msl_m` is
  `fit.short_line_threshold_height_m` — the robust fit over the 1500 m before the bracket, null when none is
  fittable — judge EV24) or `fitted_tail` (exactly one inferred crossing row appended after the measured states;
  `start_index` marks it). Computed subjects must NOT carry one — the artifact under test does not author the quantity
  it is graded on (`judge.records.record_from_dict` enforces this).
- **The threshold-event schema has exactly one validator: `final_approach.event_contract.validate_event`.** The
  producer (`harvest.threshold_event.require_current_threshold_event`) and the evaluator
  (`judge.arrival._observed_arrival`) call it and keep only the binding they alone can make (producer against a
  `Runway`: frame fingerprint + snapshot; evaluator against an `AssessmentContext`). Order in both is **identity first,
  payload second**, so a stale artifact reports as stale ("run --reclassify-existing") instead of complaining about a
  field that was fine for the data it was measured against.

- **The published glidepath's height is one formula** (`glidepath.glidepath_height_m`: TCH + d·tan θ + d²/(2R), R
  `curvature_radius_m` along the course; + and × only, so the optimizer's casadi window reads it too): the landing
  judge, the procedure masks, the corrector, the prior's inputs (through `vocabulary.airport.published_glidepath_height_m`)
  and the optimizer's glidepath window (architecture review 1.4, 2026-11-20).
- **A departure runway is the arrival's assignment mirrored** (`depart.assign_departure_runway`, the user 2026-11-20):
  the track reversed in time with along negated goes through the SAME fitter (first outbound straight run after
  lift-off, stops on a reversal or a turn), one arg-min over every frame by median cross-track, direction picks the
  end; outcomes `departed` / `ambiguous` / `unassignable` / `not_departure`, facts only. Audit:
  `./py -m trajectory_data_process.departure_audit` (design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`).

## Gotchas (recurring, verified)

- **A landing is assigned to ONE runway by an arg-min over ALL thresholds at once, never a per-threshold test plus a
  guard.** The predecessor tested per threshold (1000 m radius; parallels sit 250–400 m apart on one heading) and
  undid double assignment with a pairwise guard; the shipped artifacts still had **232 of KSJC's 319 unique landings
  (72.7 %) in two runways' files** (32 at KSTL). `assign_runway` fits once per candidate and takes the arg-min, so two
  runways are unrepresentable. What discriminates: **median absolute cross-track** separates parallels (13.9 m
  correct vs 230.5 m wrong at KSJC, separation 228.4 m); distance to threshold does NOT (763 vs 791 m); **direction of
  travel** is the only thing separating the two ends of one runway. Signature of the old bug downstream: an observed
  lateral error whose MEDIAN *is* the parallel separation.
- **Fit only the FINAL INBOUND RUN, never an along-track range.** A real arrival occupies the same along-track band
  more than once (downwind, vectoring, go-around, a track exported against the wrong runway end). A range filter mixed
  downwind samples into one KSJC track and produced a **median cross-track of 8.7 km**, which then decided a runway
  assignment. `_final_inbound_run` walks backward from the window's inner edge and stops on a reversal (an outbound
  track yields no fit at all).
- **Assignment must never filter on approach quality.** If the harvest rejected tracks on the criterion `evaluation`
  later reports, every survivor would pass by construction and the established rate would be 1.0 — manufactured, not
  measured. Hence `final_approach` exposes facts only (no `established` flag, no gate constant), and the harvest quota
  counts **assigned landings, not established ones**.
- **A validator comparing two optional fields passes when BOTH are missing, and `get(key, DEFAULT)` returns `None` for
  a present null** (root CLAUDE.md, Coding Conventions). Both bit `validate_event` and the authoritative-threshold
  cross-check: an `estimated` event with no method and no observability validated clean (`None != None`) and was
  graded as a real crossing. The lookup must RESOLVE (`expected is None` → reject); use `get(key) or DEFAULT` where a
  null means "unspecified".
