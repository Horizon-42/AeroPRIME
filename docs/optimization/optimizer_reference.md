# 4dTrajectory optimizer — gotchas, defaults and constants (reference)

Full text behind the index lines of `optimization/CLAUDE.md`, moved here VERBATIM on 2026-09-16 so that
file stays a short index (it is injected into every session that touches the tree). Only the
`### <ID>` headings and the dated **Correction / Note** paragraphs are new; every heading has
exactly one index line in that CLAUDE.md ending in its ID (`grep -n '^### # ·' docs/optimization/optimizer_reference.md`).

**Maintenance: when a fact here changes, edit it HERE and keep its index line true; a new fact
gets a new ID here and ONE new line in the index.**

## Gotchas (recurring, verified)

### O1 · casadi symbolic construction is not thread-safe

- **casadi symbolic construction is NOT thread-safe** (global SXElem pools; concurrent NLP builds
  → heap corruption → C++ `abort()`/SIGABRT that Python can't catch). Casadi-heavy endpoints run
  in an isolated worker subprocess (`apps/aeroviz_backend/isolated_backend.py`); all in-process casadi
  entry points serialize on `casadi_lock.CASADI_LOCK`. Toggle isolation off with
  `AEROVIZ_ISOLATE_SOLVER=0` (to get a native traceback).

### O2 · IPOPT is sensitive to CasADi symbol-creation order

- **IPOPT is sensitive to CasADi symbol-creation order** — `make_dynamics()` must run before NLP
  decision symbols are created.

### O3 · heading convention: ψ is math-ENU

- **Heading convention**: the dynamics model ψ is math-ENU (0 = East, CCW toward North;
  `V_east = V·cosγ·cosψ`). `approach_constraints.geometry.course_bearing` returns this convention
  (`atan2(Δn, Δe)`). Mixing in compass convention reads an aligned aircraft as a 90° intercept.

### O4 · the "batch edition" seam class

- **2026-11-16: the per-airport batch is archived** (the thesis repository, the user's word):
  `scenario_optimization.py`, `scenario_references.py`, `prepare_scenario_inputs.py`, `run_scenario_optimization.py`.
  The text below is its history; the kernel (`scenario_solve`), the replay (`scenario_replay`) and the record files and
  driver (`scenario_batch`) stay live.

- **"Batch edition" seam class**: the batch callers in `scenario_optimization.py` duplicate wiring
  the backend HTTP path also has — several bugs (stale `_solve_iaf` unpack, trapezoidal left
  behind after the HS flip, missing `n_seg_per_phase`) came from updating one path and missing
  the other. When changing optimizer wiring, update BOTH and their seam tests. The worst
  intra-file instance is gone: `optimize_scenarios` and `optimize_scenarios_constrained_iaf`
  are thin fronts over ONE `_run_batch` driver (2026-08-23) — batch mechanics changes go there,
  once.
- **Note (2026-10-05):** the batch is split by job (`code_review.md` F4–F6 in
  `docs/optimization/multi_aircraft_optimization/`): the driver is `scenario_batch.run_batch` (pool, resume, stale sweep,
  summary, the record filenames), the reference records `scenario_references`, the replay and the record
  types `scenario_replay`; `scenario_optimization.py` keeps the solves, the pool workers and the CLI. The
  procedure geometry left the backend for `optimization/procedure/` (`constraint`, `segments`, `iaf`): the
  backend and the batch build a procedure's legs through the one `procedure.segments.build_constraint_segments`,
  which refuses a procedure without a leg; the optimizer imports nothing from `aeroviz_backend`. The batch's
  `--dt` and `--airport` are gone (no solve read `dt`; the airport is the scenario's `arr_airport`).

### O5 · the dense plan export carries the solver's own node times

- **The dense plan export carries the solver's OWN node times, never an even spread.**
  Multiphase node spacing is `(T_p/n_seg)/m_sub_p` with `m_sub` auto-selected per phase, so
  spreading dense nodes evenly over `[0, T]` time-warps every constrained plan (the orange
  "Optimizer plan" CZML track animated wrong until 2026-08-23). A solve's
  `CollocationSolution` carries `dense_times_s` (pure helper `dense_node_times`); any new exporter of
  its `dense_states_geo` must consume it. States files written before the fix have wrong
  `optimizer_states[].t` (positions correct; eval/rollout records unaffected).

### O6 · the constrained solve does not move its target

- **The constrained solve does NOT move its target, and must not.** `_iaf_setup` used to
  snap it onto the procedure document's last waypoint; that waypoint and the arrival
  manifest's `runway_target` are two renderings of one CIFP threshold and round differently
  (0.05-0.22 m over the 25 runways in service; KRDU 32 = 2.98 m, KSMF 35R = 39.45 m), which
  put every `runway_cons` record outside `evaluation`'s 1 cm target check and killed the
  whole sweep. `_require_procedure_threshold_agrees` now validates the procedure AGAINST the
  scenario target at `FRAME_ANCHOR_TOLERANCE_M` (150 m) instead — the displaced-threshold
  case the snap existed to catch (KSJC 12L, 390 m against the NASR config) still fails loudly.
  The optimizer, the evaluator and the arrival manifest all read `harvest.airports.Runway`.

### O7 · `--max-iterations` is the batch's biggest cost lever

- **`--max-iterations` is the batch's biggest cost lever.** Measured serially on KRDU: a
  scenario that ends `Maximum_Iterations_Exceeded` costs ~56 s (the full 3000-iteration
  budget) against ~4.3 s for one that solves — **6.7 % of the flights, ~48 % of an
  unconstrained batch's CPU**. Plumbed from both runners through both solve paths, and
  recorded in `summary.json`'s `optimization_config`: a lower cap turns slow successes into
  failures, so it is a different experiment and `--skip-optimize` refuses to reuse across it.
  The default stays 3000 — lowering it is a research decision, not a performance one.

### O8 · `--resume` and the end-of-run `summary.json`

- **`--resume` exists because `summary.json` is written only at the end.** A 70k-solve batch
  runs for tens of hours; before, a crash discarded every finished record with it. Resume
  reads back complete record pairs whose identity matches a CURRENT scenario and solves the
  rest. `_clear_stale_records` still sweeps orphans — resume narrows which files survive, it
  never turns the sweep off — and summary counts come from the roster, not from what the
  process happened to write (a roster that ends up incomplete raises).

### O9 · resume verifies the solver config, not just identity

- **Resume verifies the solver CONFIG, not just identity** (2026-08-23): every eval record
  (solved and failed) is stamped with the batch's `optimization_config`, and
  `_resumable_record` rejects a mismatch or a missing stamp — a resume across a changed
  `--max-iterations`/`--fitting`/`--rollout-dt` re-solves instead of laundering the old
  records into a summary that claims the new config (which `--skip-optimize` would then
  trust). Pre-stamp records are therefore never resumable. Summary rows quote the EVAL
  record's `final_time_s` (the replay's last sample, shorter than the plan for
  guard-truncated replays), so fresh and resumed rows agree.

### O10 · reference records quote a shared observed track

- **Reference records quote a SHARED observed track.** The two prepared target datasets
  reference the same flights and their reference records differ only in `target_state`, so
  the states live once in `shared_references/observed_tracks/` and each record points at
  them through the contract's `states_ref` (134 KB/flight -> 64 KB). Cache contract
  `optimization-references-v3-shared-tracks` hashes the track alongside the record; the store
  is swept against the UNION of all sibling reference dirs, never one dataset's roster (that
  would delete the other's tracks).
- **Note (2026-09-25):** `write_reference_records` finds each scenario's observed flight by
  `flight_key` (`trajectory_data_process.identity`, the key its filenames already are); it matched on
  `(id, icao24, landing_time_utc)` before — the same flights, one identity fewer.

### O11 · stale-artifact hygiene (write side)

- **Stale-artifact hygiene (write side)**: `_clear_stale_records` deletes top-level
  `*_states.json`/`*_eval.json` at optimization-batch start; `write_reference_records` clears
  reference records when rebuilding and its v3 manifest anchors every record by source identity +
  SHA-256 (record AND shared observed track). Comparison publication never pre-deletes the live batch: immutable
  generation-suffixed CZML/report files are written first, `comparison_index.json` is the atomic
  commit point, and only then are unreferenced generations pruned. `--skip-optimize` validates
  the complete summary/eval/states/reference roster, reference hashes, identities, and available
  prepared-input signatures before reuse. Record-filename suffixes + `REFERENCES_DIR` + the
  `summary.json` row shape (`summary_row`) + the reference cache contract
  (`REFERENCE_CACHE_SCHEMA`, `file_sha256`, `observed_track_path`) are single-sourced in
  `simulation/judge/record_files.py` — the pipeline runner imports them (its restated
  mirror is gone).
- **Note (2026-09-25):** `summary_row` reads the scenario source's identity fields as REQUIRED
  (`ROW_REQUIRED_SOURCE_FIELDS`: `id`, `icao24`, `landing_time_utc`, `arr_airport`, `runway`,
  `target_source` — a missing or null one is refused by name) and `callsign` as OPTIONAL (the key
  is absent when the flight has none). It used to write every field as `source.get(name)`, so a
  missing field became an explicit JSON null, which a reader's `row.get(key, default)` reads as
  null. Nothing on disk changes; the optimizer's and ts's writers build every row through it.

### O12 · stale design docs kept on purpose

- Stale docs (historically inaccurate, kept): `docs/optimization/direct_collocation_hermite_simpson.zh.md`
  §5 and `geodetic_dynamics_transport.zh.html` describe the old HS-planner + RK4-polish pipeline.

### O13 · the multi-aircraft package reads ts_transformer through one module

- **`optimization/traffic/` imports no `ts_transformer`** (2026-11-02; until then `traffic/rules.py` read
  `inference.separation` + `inference.runway_schedule` from it). The rules, the day split, the row grid and the stage D
  window records live in the top-level `traffic_scene` (one definition for both sides); `traffic/rules.py` is the one
  adapter that reads the rules. `traffic/tests/test_rules.py` pins the rules' results on fixed scenes and checks (AST)
  that no traffic module imports `ts_transformer` or torch and only the adapter reads the rules.
- **The judge at an instant IS the window layer's** (architecture review 1.1, 2026-11-20; the user: "一项一项来"):
  `check.check` builds the instant's aircraft on the airport's chart (`AirportGeometry.frame`, carried by
  `Traffic.geometry` from the layer window) and calls `traffic_windows.judge.traffic` and `step_losses` — the judge
  every method's windows are published by (`evaluation.windows.judge`). So the optimizer plans against the same
  geometry, the same "established" (`vocabulary.established_at`: the finals of `labeller.procedure.airport_finals`, the
  cone of the runway's length, the CIFP FAF projected on the course) and the same motion (the displacement over the 2 s
  row before, `Traffic.row_s`; before its first flown instant the commanded aircraft's is read off its record) as the
  judge that grades it. Each recorded aircraft is judged on its runway in force R and go-around flag G at the instant
  (`RecordedFlight.runway_in_force`, `.go_around`: the layer's `Recorded.runway_in_force`, the one rule). An aircraft
  over its threshold (a recorded arrival at its last sample, the commanded aircraft at its replay's end) is judged where
  it is, marked over (the wake minimum behind it), and the commanded aircraft over its threshold answers for nothing —
  as the layer's judges read a landed aircraft (until 2026-11-20 the optimizer judged it AT the threshold, still
  established). The solver keeps its own frame (`Window.frame`, the commanded target's) for its rows. Records:
  `optimization-traffic-v7`, `-block-v7`, `-joint-v3` (the field `runways_without_faf` deleted: every candidate has a
  final). History: 2026-11-03 the inputs became the two-tier scene's through `traffic_scene.final` (the cone of the
  runway's length, the FAF projected, past the threshold not established); 2026-11-14 R and G by sample.
- **The Solve view's job flies the layer's windows too** (2026-11-14, architecture plan step 4.5e): the line's worker
  makes the edited window as the optimizer flies it (`layer_window.optimizer_window`, the page's pinned runways as
  ``runways``) and passes it as JSON (`OptimizerWindow.to_json`); the job puts the page's start in place of each
  scenario's own and flies the mode. The roster readers of `traffic/scene.py` (`airport_traffic`, `cut_at`,
  `recorded_flight`) and `traffic_roster.airborne_in` are deleted; no optimizer path reads the roster.
- **The windows are the shared layer's** (2026-11-14, architecture plan step 4.5b; the user: one data pipeline for all
  methods): every window is rebuilt from its record by `data_pipe/traffic_windows` on the instruction artefact it was
  drawn on, and `traffic/layer_window.py` makes the block's inputs — each commanded aircraft's scenario from its record's
  2 s rows from its start (t0 for the anchor and a taken-over aircraft, its first step for a joiner; the optimizer's own
  start fit, `flight_scenarios.build.scenario_from_rows`; window B fitted on its rows moved by `motion.moved_positions`),
  the traffic the window's scene, every flight named by its `flight_key` (`identity.key_fields`; a moved copy by its
  moved landing). No roster is read; `traffic/aligned.py` and the mirror `traffic/kinds.py` are deleted.
- **Windows mode** (`traffic_optimization.py windows`, 2026-11-02): a seeded sample of a stage D round's real windows
  (`--per-group` per airport and span), of one split (`--split`), on stage D's grid (`--interval-s` = Δ; the check step
  is Δ), rebuilt on `--instructions` as the round drew them (`fixed_sets.rebuilt_as_drawn`). Each window is an M2 block
  (slot order); `--joint` then runs M3 (`traffic/joint.py`, design §5.7).
- **The separation rows have no branch** (2026-11-02, design MD17): a "horizontal OR vertical" loss is one exact smooth
  row with its own `λ ∈ [0, 1]` (`traffic/rows.py` `either_row`). The optimizer hook is `extra_rows(nodes, times, aux)`;
  `aux.new(lb, ub, guess)` (`collocation.optimizer.AuxVariables`) adds a variable after the durations, and
  `_extract` / the solution's `decision_vector` leave the aux variables out, so a warm start keeps the trajectory's length
  (`warm_x0` adds the next solve's aux guesses). Design and readout:
  `docs/optimization/multi_aircraft_optimization/design.md`; runner `optimization/traffic_optimization.py`.

- **Fixed windows** (2026-11-09, design §5.8 MD15 (c)): `traffic_optimization.py fixed --fixed-windows <set>.json` flies
  every window of a fixed set of the train, select or val days, each rebuilt by the layer (`fixed_sets.rebuilt`,
  refused by name when its record differs); one directory per window, `window.json` its done mark, resumable by the same
  command. A set of the test days is read by the `read` mode alone, with `--test` (2026-11-14, step 4.5d; the mode
  named `test` until 2026-11-16, when it came to read a list of the val days too, unclaimed): the recipe
  (`traffic/test_read.py`), the set's checksum, a clean tree, the read claimed in the test artefact's ledger
  (`data_pipe/labeller/test_reads.py`, reader `optimizer_windows_<list>`) and spent once the readout is written.

### O14 · the optimizer solves and replays the two-tier executor's plant

- **One plant for the executor, the NLP and the replay** (2026-11-03, the user's order on branch `optimizer-lag`):
  `simulation/aerodynamic_model/casadi_lag_dynamics.py` — the point mass of `make_geodetic_dynamics_model(transport="full")` with
  three first-order actuators `ȧ = (u − a)/τ` (`simulation/aerodynamic_model/actuators.py`, the one definition: τ = 1.5 / 2.0 /
  0.8 s for thrust fraction / bank / load factor; the executor spec imports it). The point mass
  flies the ACTUAL actuators; thrust is the fraction × `engine.max_thrust_total_n`; the airframe is `openap`
  (`aircraft.openap_performance.openap_airframe`: OpenAP's C_D0, k and C_L,max, the project's S and stall shape) — the
  executor's (spec v31). `optimization/tests/test_replay_plant.py` flies it and the executor's C++ `Plant` on the same
  commands: the gap is RK4 truncation only (×16–18 a halving of the step; ≤ 3 cm at 0.5 s, ≤ 0.1 mm at 0.125 s). (The
  torch reference both were once checked against was deleted on 2026-11-15.)
- **The replay flies the executor's C++ plant itself** (2026-11-11, the user: "改 放一起 而且回放也用cpp"; architecture
  step 2): `scenario_replay.ExecutorPlant` wraps `executor._executor_cpp.Plant` (`simulation/executor/cpp/src/plant.cpp`)
  behind the rollout's `step(LagState, Actuators, dt)`, its chart anchored at the replay's start; casadi stays for the
  NLP. `optimization/tests/test_replay_plant.py` holds it to the casadi plant on fixed commands with the same bounds as
  above (≤ 3 cm at 0.5 s, ≤ 0.1 mm at 0.125 s), ψ continuous as casadi writes it. The plant integrates in RK4 steps of at
  most 0.5 s, so `--rollout-dt 1.0` coarsens the samples, no longer the integration. The backend's interactive
  simulation page still steps the casadi `LagSimulator`.
- **Decision state** = 6 normalized point-mass values + the 3 actuators (`STATE_DIM = 9`, mass appended frozen);
  **control** = the COMMANDS `(thrust_fraction, bank_rad, load_factor)`. The actuators start as the executor's (bank 0,
  load factor 1, thrust = the first command, `start_actuators`); the terminal pin holds the 6 point-mass values only.
  The actuator states have no bounds (none could bind: they lie between the commands, which are bounded).
- **A record's `controls` are the ACTUATORS reached**, as in the two-tier records: row i = the actuators at the start of
  the step that ends at state i (row 0 the start's own), so the evaluation reads the same load factor at a crossing as
  `autopilot/judge`. Columns `thrust_fraction, bank_rad, load_factor`. The backend's response gives the commands with
  `thrustN` = fraction × the static maximum, and its playback samples the actuators.
- **Only the normalized full-transport family is left** (the user, 2026-11-03): `{trapezoidal, hermiteSimpson,
  rk4}NormalizedFullTransport`. The plain-geodetic, approx-transport, local-ENU and re-anchored-ENU schemes, their backend
  names and the two studies that solved them are in the thesis repository.
- **Cost and fidelity, measured** (2026-11-03, A320, Hermite-Simpson, the same three problems on both plants — a
  120 s straight-in, a 90° turn, the straight-in under a three-leg LPV procedure; two runs each, identical): solve wall
  time 1.03–1.09 s against the point mass's 0.62–0.76 s (≈ 1.5×, mostly IPOPT setup of the larger NLP); replay
  terminal drift 0.0003 / 0.19 / 0.03 m against 0.04 / 0.02 / 0.04 m — far inside K9's 50 m.
- **Fly flies it too** (audit F, 2026-11-04): the viewer's live flight (`apps/aeroviz_backend/simulation_backend.py`) steps
  `LagSimulator`; the dynamics comparison (`optimization/dynamics_comparison.compare_lag_dynamics`) puts the same lag
  behind every compared point mass — `lag_rhs_of(point_mass)` builds the 10-state lag RHS around any 7-state one, and
  `lag_rhs()` is `lag_rhs_of` of the full-transport point mass (system F). The 30 km study's `compare_dynamics` stays on
  the bare point masses.
- **Records of the old plant are another dynamics**: `optimization_run_config.DYNAMICS`
  (`first-order-lag/thrust-fraction/openap`) is stamped in every `optimization_config`, so `--resume` never reads a
  record written before it (O9). Nothing on disk was regenerated.

### O15 · a start already established on the procedure enters at its leg

- **The bug** (found 2026-11-15 on the it1000 test read of the real windows, 318 of 1500 windows flown): the phase plan
  always began at the procedure's FIRST fix. A start farther than `_first_fix_join_tolerance_m` from it got a
  start → first-fix transition, and when that fix is the pre-FAF fix (an IF-first path, e.g. KMSY RW11 FIGUR → KUSTE)
  the transition's end had to lie in its k·RNP disc (926 m); a start past the FAF still had to make the FAC join
  upstream of it. KMSY's IF lies ~26.7 km from the field, outside the 25 km arrival slice, so every straight-in starts
  ~3 km PAST it: the plan turned the aircraft round. 70 of the 360 distinct flights failed their ETA solve
  (`Maximum_Iterations_Exceeded`, also at 3000 iterations; KMSY 11 55, KMSY 29 13, KRDU 23R 2), and 48 "solved" ones
  that started aligned flew a U-turn back to the IF (DAL2224: 11 km back from just before the FAF).
- **The rule** (the user, 2026-11-15): `CollocationOptimizer._entered_leg` — only for a start that would get the
  transition — finds the LAST leg the start is established on: past the leg's start fix along its course (the first
  final leg: past the upstream edge of the join window, `d_FAF + max_offset`), not past its end fix, inside the leg's own
  lateral and vertical rows (box corridor k·RNP and step-down floor; LPV cone, gated glidepath window and pre-FAF floor;
  the descent cap is left out, the start's γ is not a node), and within `max_intercept_deg` of the leg's course. The plan
  starts on that leg (`_phase_plan(..., entry)`), the ψ hull walks forward from the start
  (`_route_psi_profile(..., entry)`); a start on the final has no join (`_final_join` → None). Every other start — at the
  first fix, off the procedure, crossing it — gets the plan it always had, the same NLP. Test:
  `collocation/tests/test_optimizer.py::test_a_start_established_on_the_procedure_enters_at_its_leg`.
- **Measured** on the 75 distinct ETA failures of that read (1000 iterations): 64 solve. Of the 11 left, 5 are not
  established (KMSY 29 base-leg starts 1.2–1.6 km off the leg and 50° off course, one 244 m outside k·RNP, one below the
  leg floor, one past KUSTE outside the LPV rows) and 6 are entered on the IF leg descending at 3.2–5.0°, steeper than the
  intermediate leg's 3° cap: the first command is held over a third of the leg, so it cannot both lift γ above −3° by the
  first node and not climb after — without that leg's cap all four tried solve. The user's decision (2026-11-15): the cap stays, these flights fail.
- An entered final keeps the two-tier heading alignment rows, on the course its procedure's join would have had
  (`_procedure_join`; review S2, 2026-11-15). Known corner (review S3): a start between the FAF and the join window's
  downstream edge that fails the LPV rows falls back to the IF leg, whose join is then behind it.
- **Records**: the single-aircraft batch uses the same optimizer; a record whose start enters a leg is a different plan
  and must be re-solved; the others are the same NLP.

## Key defaults & constants (current)

### K1 · mesh

- **Mesh**: `collocation/optimizer.py` `DEFAULT_N_SEGMENTS = 8`, `DEFAULT_N_SEG_PER_PHASE = 3`
  (single source; backend + traffic batch import them). Frontend/backend unconstrained `n_segments` default = 10 (a different
  knob). Multiphase mesh = n_seg_per_phase × legs (`n_segments` doesn't apply).

### K2 · state substeps

- **State substeps**: auto per phase ≈ 3 s state step, cap 16 (`_TARGET_STATE_STEP_S` /
  `_MAX_STATE_SUBSTEPS`); explicit `--state-substeps` / frontend "State substeps" (0 = auto,
  clamp 0–64) overrides. Do NOT lower below auto (M=4 → 14.5 km rollout error); on unconstrained
  solves M=32 improves accuracy/optimum; constrained solves don't need big M (per-node inequality
  rows make big M explode solve time).

### K3 · fitting scheme

- **Fitting**: constrained + unconstrained default = Hermite-Simpson
  (`hermiteSimpsonNormalizedFullTransport`; frontend
  `DEFAULT_TRAJECTORY_OPTIMIZER = casadiMultiphaseNormalizedFullTransport`). `FITTING_SCHEMES`:
  `hs` / `trapezoidal` / `rk4` via `--fitting-type`. Trapezoidal is dynamically unfaithful on
  aggressive min-time floor-riding solves (5–15 km rollout drift vs HS metres); rk4 is
  basin-fragile there (needs M=64) — both kept for comparison studies only.

### K4 · IPOPT iterations and linear solver

- **IPOPT**: `components.DEFAULT_MAX_ITERATIONS = 3000` (`ipopt.max_iter` set explicitly on BOTH
  IPOPT constructions — verbose and quiet; request `maxIterations` reaches both backend
  branches). The backend's HTTP request default is its own `DEFAULT_MAX_ITERATIONS = 1000`
  (`aeroviz_backend/optimization_backend.py`, 2026-10-05: kept, the docs said 3000). IPOPT is the only NLP solver
  (the `sqpmethod` backend, which no caller chose, was deleted 2026-11-03). Linear solver:
  `AEROVIZ_IPOPT_LINSOL` (default `mumps`) + `AEROVIZ_IPOPT_HSLLIB` — HSL hook dormant (free MA27
  measured 3–27× slower than MUMPS on these small NLPs; kept for a future MA57 attempt). Batch
  speed levers, in order of measured effect: `--max-iterations` (see above), then `--jobs`
  (the pipeline driver defaults to cores−4; the library auto is half the cores).

### K5 · altitude floor and rollout guard

- **Altitude floor**: `altitude_floor_m(target) = target − 5 m` (a real operational floor min-time
  solves ride; was −300 m which they dove to). Transition-phase floor = min(start alt, first
  leg's published entry floor `_first_leg_entry_floor_m`) − margin. Rollout guard:
  `ROLLOUT_GUARD_MARGIN_M = 5.0`, `rollout_guard_altitude_m(target) = altitude_floor_m(target) − 5`
  (zero margin truncated faithful floor-riding replays on cm integration noise). `min_altitude_m`
  is REQUIRED on `rollout_controls` (no silent sea-level default; `simulate_controls` removed 2026-10-05, no caller).

### K6 · ψ corridor

- **ψ corridor**: constrained solves bound the heading variable to the route's heading hull ± 90°
  (`_route_psi_profile`, `_PSI_CORRIDOR_SLACK_RAD`) — this killed the whole looping/crawling
  local-optimum family. Terminal ψ pinned on the route-unwrapped branch (the first element of
  `_route_psi_profile`'s return); per-phase heading guesses = own leg course.

### K7 · join / passage constraints

- **Join/passage constraints** (`approach_constraints` + `collocation/optimizer.py`): the ONE
  forced fix passage is the pre-FAF fix, within its leg's k·RNP disc; FAC join = on-course
  (`fac_cross_track = 0`) with along-course distance in
  `[d_FAF + L_final/5, d_FAF + max_offset]` (max_offset auto = half the leg into the FAF; join
  guess = window middle; `max_join_offset_m=0` → the single point 1/5 before the FAF);
  branch-aware intercept box `|ψ_join − course_branch| ≤ 30°`; two-tier FAC alignment ±30°
  join→FAF, ±10° (`_FAC_ALIGN_TIGHT_DEG`) FAF→threshold; vertical glidepath window binds only
  `d ≤ d_faf_m`, upstream the published FAF minimum (`prefaf_floor_m`) applies. Tiny
  duration-split regularizer `1e-4·Σ(Tp/T_max)²` on free-time multi-phase solves. Constraint
  families are explicit functions dispatched from `_build`: `_terminal_pin_rows` /
  `_fac_join_rows` / `_prefaf_fix_rows` / `_leg_path_rows` / `_fac_alignment_rows`.

### K8 · transition phase

- **Transition phase**: prepended (unconstrained) when the start is farther than
  `_first_fix_join_tolerance_m` from the first fix (= first leg's k·RNP when it has one, 2 km
  fallback for LPV-first) — unless the start is already established on a leg, when the plan starts on that leg (O15).
  Frame-anchor contract validated loudly (`segments[-1].end_ne` +
  `lpv.ltp_ne` at origin ±150 m). `DEFAULT_K_MARGIN` + `STANDARD_INTERCEPT_MAX_DEG`
  single-sourced in `approach_constraints`.

### K9 · playback drift guard

- **Playback drift guard**: `playbackDriftM` on every optimize response; stderr WARNING above
  `PLAYBACK_DRIFT_WARN_M = 50`. The playback IS the batch's replay (2026-11-03): `trajectory_playback` calls
  `scenario_replay.rollout_controls` with `DEFAULT_ROLLOUT_DT_S` and the guard `rollout_guard_altitude_m(target)` (K5),
  so the drift is measured on the replay the evaluation grades; before, it had its own 0.1 s rollout guarded at 0 m —
  the guard K5 removed from the batch.

### K12 · the replay flies on to the threshold plane

- The plan ends ON the threshold and its open-loop replay within metres of it, on either side; the evaluation needs a
  crossing of the plane or an end within `TERMINAL_PLANE_TOLERANCE_M` = 1 m. A replay ending 1.1–2.8 m short failed 6
  of 30 KRDU Solve scenes (2026-11-04). So `rollout_controls(..., hold_to=target)` flies a replay that ends short on with
  its last command held to its first sample past the plane (through the target, across its course ψ), for at most
  `HOLD_TO_THRESHOLD_S` = 5 s (`optimization_run_config`; none crossed in it: the replay as it ended). `hold_to` is
  REQUIRED (`None` for a target-less replay). The eval record's `final_time_s` is then the replay's last sample, later
  than the record header's plan horizon. Stamped into the recipe (`hold_to_threshold_s`).
- Measured with K10's former 0.5 m/s pin on the same 30 scenes: 6 → 21 pass; the 9 that still fail are long-horizon replays that
  drift 41–250 m from their plan (Solve design O11 (c), left open by the user) — they now cross the plane and fail on
  lateral/vertical/speed, one (UAL2498) ends 2.9 km short.

### K11 · the executor's limits on the commands

- **Boxes**: thrust fraction `[MIN_THRUST_FRACTION, MAX_THRUST_FRACTION] = [−0.2, 1.0]` (`aerodynamic_model.actuators`;
  the floor stands for speed brakes, flaps and gear), bank ±45° (`MAX_BANK_RAD`), load factor 0.5–2.0 (the flyability
  band the v11 executor reads). The thrust guess is `approach.thrust_guess_n / T_max`.
- **Thrust ceiling**: every segment's thrust command ≤ OpenAP's `max_thrust_share(bpr, V, h)` at its start node and at
  every state node of the segment (`_command_rows`; the executor holds it every cycle, `inverse.thrust_range`).
- **Roll rate**: `|u_φ − φ(segment start)| ≤ τ_φ · 15°/s = 30°` (`ROLL_RATE_DEG_S`, the executor's law commands
  `φ̂ + τ_φ ρ`, `|ρ| ≤ p`). One row a segment suffices: the actual bank only moves toward the command.
- **Terminal bank cap** now bounds the ACTUAL bank at the last node (an actuator state), not a bank derived from ψ̇.
- Both rows bind on a 90° turn from wings level (`test_a_turn_holds_the_executor_s_roll_rate_and_thrust_ceiling`:
  the first segment's lead = 30.0°, two segments ride the ceiling).

### K10 · terminal speed and velocity floor

- **The `runway`-mode target speed is the airframe's published approach speed at the solve mass**
  (2026-09-24): the scenario target's V is `aircraft.approach.reference_speed_ms(m)` — the airframe's row
  in `simulation/aircraft/reference_speeds.json` (FAA Aircraft Characteristics Database at MALW) × sqrt(m / MALW),
  the threshold speed gate's own law and upper reference. Before, it was a weight-class
  default (145 kt for every 5.7–150 t type, 155 kt above), which the gate failed as too fast for light
  narrow-bodies and business jets (`docs/apps/evaluation/THRESHOLD_SPEED_GATE.md` §7);
  `docs/data_pipe/flight_scenarios/population_reference.md` FS5.
- **The terminal speed is a window, not a pin** (the user, 2026-11-16): the last node's position, height, ψ and γ equal
  the target's; its V lies in `[V_min + δ, V_max − δ]` (`collocation.optimizer.terminal_speed_window`), where `V_min`
  and `V_max` are the threshold speed gate's own bounds (`judge.speed_gate.speed_gate_bounds`, the function the
  landing gate judges with) at the solve mass, and `δ = f · (V_max − V_min)`, `f = TERMINAL_SPEED_WINDOW_MARGIN_FRACTION`
  = 0.1 (`optimization_run_config`; the user's "10 % buffer"; a fraction of the WIDTH, since 10 % of the speed itself
  would empty the window: an A320's is 20 kt ≈ 10.3 m/s wide). A320 at MTOW: gate [76.06, 86.35] m/s, δ ≈ 1.03 m/s, window [77.09, 85.32] m/s. One stated approximation: the window takes the load factor 1; the gate lifts its lower edge by
  `sqrt(n)` at a crossing `n > 1`. The target's V is no longer read by the terminal rows (it stays V_ref, FS5; a
  `fitted_adsb` target keeps its observed speed, which now only seeds the guess, held inside the window); every phase's
  end-speed guess is the target's V inside the window. Every mode takes the window: the batch's three modes, the
  traffic solves and the backend's Solve job all build the NLP in `CollocationOptimizer._build`. A min-time solve that
  arrives fast ends on `V_max − δ` (`test_min_time_solve_ends_on_the_window_upper_edge`): in a traffic window that is
  every ETA solve, every M2 slot solve not delayed (its fixed time is the ETA's) and every M3 cluster (free time).
  Stamped into the recipe (`terminal_speed_window_margin_fraction`), so no record of another window resumes or is
  reused by `--skip-optimize`.
  - History: from 2026-11-04 to 11-16 the pin held the whole state, V at the target's `V_ref + 0.5 m/s`
    (`TERMINAL_SPEED_MARGIN_MS`, recipe `terminal_speed_margin_ms`): V_ref is the gate's lower edge for a single-valued
    type, and a replay ending 0.0x m/s below a pin on it failed 9 of 30 KRDU Solve scenes on the speed gate; 0.5 m/s
    above it still left a plan 0.5 m/s from the edge. Merged the same day with δ = 0 (57ef0330), then 10 % of the
    width (the user, after min-time plans were seen to end on the upper edge).
- **Velocity floor** (`scenario_optimization`): `_STALL_MARGIN · V_s1g(initial mass)` with
  `_STALL_MARGIN = 1.10` on the project stall model. Its former `V_ref` cap was removed on 2026-09-24
  because it cannot bind: 1.10 · V_s1g is at most 0.93 × the published lower edge on every buildable
  airframe (`test_the_stall_margin_floor_stays_below_every_published_lower_edge`). The floor itself
  still comes from the stall model (`notes/code-health-followups.md` #23, remaining half).
- **Interactive default floor**: `CollocationOptimizer` without `min_speed_ms` (the backend's optimize
  path) floors the whole path at `approach.minimum_speed_ms(initial mass)`, the gate's 1-g lower edge;
  `CasadiOptimizer(..., mass_kg)` builds its NLP with the floor at the given solve mass. The backend
  solves every Pilot state at `pilot_mass_kg` (MTOW), and its catalog quotes the target speed and range
  at that same mass, so the panel's range starts at the floor. A320 at MTOW: 147.8 kt (was 145).
- **`--resume` re-solves a record flown to another target**: `_resumable_record` compares the record's
  `target_state` with the scenario's target, so records solved to the 145 kt targets are re-solved
  after the scenario files are regenerated.
- `fitted_adsb` / `track_end` targets carry the observed crossing speed and are unaffected.
- **Prepared scenario files are stale**: `flight_scenarios/outputs/*_threshold_scenarios.json` prepared
  before 2026-09-24 carry 145 kt targets and `FlightScenario.from_dict` refuses them; rerun
  `optimization/prepare_scenario_inputs.py` before a re-solve (`--resume` then re-solves every runway record). The 70,267 records on disk were solved against the old
  targets; regenerating their reports does not change that, only a re-solve does.
- The benchmark scripts (`solver_backend_benchmark.py`, `collocation_scheme_comparison.py`,
  `geodetic_vs_reanchored_error.py`) start from `V_ref(MTOW)` + 10–12 m/s, so their printed numbers
  shift on a re-run.

### O16 · the constrained final is the judge's geometry

- **The cone of the runway's length** (architecture review 1.3, 2026-11-20): `procedure.segments._lpv_spec` builds the
  LPV cone (`final_approach.fas_geometry.fas_course_geometry`) of the runway the procedure lands on, its length from the
  CIFP Runway record (`harvest.airports.runway_lengths_m`, `data_roots.CIFP_FILE`; the document's `RW05L` read as
  `05L`, `segments.runway_length_m`), as the judge's finals (`labeller.procedure.airport_finals`). Until then the 9023 ft
  floor: on a runway longer than 2,750 m the corridor the plan kept was wider than the cone that judges "established".
- **The glidepath over the curved earth** (architecture review 1.4): `approach_constraints.vertical.glidepath_altitude`
  is TDZE plus the one formula `final_approach.glidepath.glidepath_height_m` (TCH + d·tan θ + d²/(2R), R the radius of
  curvature along the inbound course at the target, `LpvFinalSpec.radius_m`), the formula the landing judge's decision
  check, the procedure masks and the corrector read. The flat line was 8 m low at 10 km, 31 m at 20 km.
- **Records**: a constrained recipe stamps `final_geometry` (`optimization_run_config.FINAL_GEOMETRY`); a record solved
  on the old geometry has none and never resumes into a new batch. Every published optimizer number is from the old
  geometry and must be made again before it is quoted.

### O17 · a loss's row follows its measure

- **The row family is the requirement's measure** (judge rules J-e, 2026-11-23; design
  `docs/simulation/traffic_scene/judge_rules.md` §7): `traffic_scene.separation.Loss` carries `measure` and `heights`,
  the optimizer's `Conflict` copies them and `traffic/rows.row_spec` reads only those — M1 `either` (heights) or
  `horizontal`, M3 `crossing`, M4 `landing_after` (the wake), M5/M6 `landing_after` (J14, J15 on the landed commanded
  aircraft: the earliest landing from which the departure's record keeps the rule, `check.landing_clear_s`), M2 the
  flown release on the one node nearest the roll start, M2e the estimate row (`ifr-departures-v1`).
- **A release decided before the solve** (the roll start before the window's start) has no row: a window left with
  only such losses ends `decided_before_solve`, in M1 (`loop.py`) and M3 (`joint._rowable`).
- Until 2026-11-23 the family was the loss's kind; J14 and J15 at the landing (answered since 7811d278) had no row and
  ended the re-solve as `solve_failed`.
