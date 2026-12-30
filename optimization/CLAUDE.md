# 4dTrajectory — optimizer, constraints, batch tooling

`optimization/` holds the casadi/IPOPT direct-collocation optimizer, approach constraints and
batch runners, as ONE package `optimization` imported from the repository root (architecture review 2.7,
2026-11-20: `from optimization.traffic import loop`; run a runner as `./py -m optimization.traffic_optimization`; the
directory never goes on `sys.path`, its `traffic` would hide the library). `ts_transformer/` (learned prediction) has its **own** `CLAUDE.md` — read that
one for anything torch-side.

**This file is an index**: each line ends in the ID of its full text in
`docs/optimization/optimizer_reference.md` (`O` gotchas, `K` defaults; moved there verbatim 2026-09-16). A new
fact gets a new ID there and one line here. Open items (KRDU RW32, per-leg RNP, CIFP speed
restrictions, HSL): repo `notes/open-items.md`, "Optimizer".

## Gotchas (recurring, verified)

- **casadi symbolic construction is NOT thread-safe** (heap corruption → a SIGABRT Python cannot
  catch): casadi-heavy endpoints run in an isolated worker subprocess
  (`apps/aeroviz_backend/isolated_backend.py`), in-process entry points serialize on
  `casadi_lock.CASADI_LOCK`; `AEROVIZ_ISOLATE_SOLVER=0` for a native traceback (O1).
- **IPOPT is sensitive to CasADi symbol-creation order** — `make_dynamics()` must run before the
  NLP decision symbols are created (O2).
- **ψ is math-ENU** (0 = East, CCW toward North; `approach_constraints.geometry.course_bearing` =
  `atan2(Δn, Δe)`); mixing in compass convention reads an aligned aircraft as a 90° intercept (O3).
- **"Batch edition" seam class**: one solve is `scenario_solve.py` (the kernel; `traffic/` builds on it); the record
  files and the batch driver are `scenario_batch.py`; the per-airport batch (`scenario_optimization.py` and its CLIs) is
  archived (2026-11-16); a procedure's legs come only from
  `procedure.segments` (O4).
- The dense plan export carries the solver's OWN node times (`CollocationSolution.dense_times_s`), never
  an even spread; states files from before 2026-08-23 have wrong `optimizer_states[].t` (O5).
- **The constrained solve does NOT move its target, and must not** —
  `_require_procedure_threshold_agrees` validates the procedure against the scenario target at
  `FRAME_ANCHOR_TOLERANCE_M` (150 m) instead (O6).
- **`--max-iterations` is the batch's biggest cost lever** (6.7 % of flights hit the cap ≈ 48 % of
  an unconstrained batch's CPU); a lower cap is a different experiment (`--skip-optimize` refuses
  to reuse across it) — the default stays 3000 (O7).
- `--resume` reads back complete record pairs whose identity matches a CURRENT scenario (O8) AND
  whose stamped `optimization_config` matches the batch — pre-stamp records are never
  resumable (O9).
- Reference records point at ONE shared observed track through `states_ref`
  (`optimization-references-v3-shared-tracks`); the store is swept against the UNION of sibling
  reference dirs, never one dataset's roster; a scenario finds its observed flight by `flight_key` (O10).
- Write-side hygiene: stale records are swept at batch start; publication writes immutable
  generation-suffixed files, commits via `comparison_index.json`, then prunes; filename suffixes,
  `REFERENCES_DIR`, `summary_row` and the reference cache contract are single-sourced in
  `simulation/judge/record_files.py`; a summary row's identity fields are required (refused when
  null), `callsign` optional (absent, never null) (O11).
- `docs/optimization/direct_collocation_hermite_simpson.zh.md` §5 and `geodetic_dynamics_transport.zh.html`
  describe the OLD HS-planner + RK4-polish pipeline (kept, historically inaccurate) (O12).

- **The optimizer solves and replays the two-tier executor's plant** (2026-11-03): `casadi_lag_dynamics` (three
  first-order actuators, thrust fraction × static T_max, airframe `openap`); state = 6 normalized + 3 actuators, control =
  the commands; a record's `controls` are the actuators reached; only `{trapezoidal, hermiteSimpson, rk4}NormalizedFullTransport`
  remain (the rest archived); `optimization_config.dynamics` keeps older records from resuming; the replay flies the
  executor's C++ `Plant` (`scenario_replay.ExecutorPlant`, 2026-11-11; held to casadi by `tests/test_replay_plant.py`) (O14).
- **Multi-aircraft (`optimization/traffic/`)**: no module imports `ts_transformer`; the rules come from the shared
  `traffic_scene` through the one adapter `traffic/rules.py`; M1/M2 archived 2026-11-13; every
  window is the shared layer's (`traffic_windows`), rebuilt on its instruction artefact and flown as `traffic/layer_window.py` makes it (own
  start fit on the record's rows, no roster); `windows` mode flies a stage D round's windows, `fixed` mode a fixed window set, resumable,
  `read` mode a fixed set's list by a recipe (a test list only with `--test`, once a recipe: claimed and spent in `labeller.test_reads`'s ledger); `--joint` adds M3 (`traffic/joint.py`);
  the judge at an instant is the window layer's (`traffic_windows.judge`, on the airport chart, architecture review 1.1), each recorded aircraft's R and G by sample; the Solve job
  flies the same windows, made by the Solve worker (no roster read anywhere) (O13).
- **A loss's row follows its measure, not its kind** (2026-11-23): J14/J15 at the landing ask for a later landing, a
  flown release one row at its roll start, a release decided before the solve none (`decided_before_solve`) (O17).
- **A start already established on the procedure enters at its leg** (the user, 2026-11-15): the plan used to begin at
  the first fix, turning straight-ins past the IF (every KMSY RW11 one) round into its disc, or failing; a start inside a
  leg's rows and aligned now flies from that leg, every other start the same NLP as before (O15).
- **The constrained final is the judge's geometry** (architecture review 1.3/1.4, 2026-11-20): the LPV cone of the
  runway's length (CIFP Runway record) and the glidepath over the curved earth (`final_approach.glidepath`); stamped as
  `final_geometry` in a constrained recipe (O16).

## Key defaults & constants (current)

- Mesh: `collocation/optimizer.py` `DEFAULT_N_SEGMENTS = 8`, `DEFAULT_N_SEG_PER_PHASE = 3`
  (single source); the frontend/backend
  unconstrained `n_segments` default 10 is a different knob (K1).
- State substeps: auto ≈ 3 s state step per phase, cap 16; do NOT lower below auto (M=4 → 14.5 km
  rollout error); constrained solves do not need big M (K2).
- Fitting: Hermite-Simpson (`hermiteSimpsonNormalizedFullTransport`) for constrained and
  unconstrained; `trapezoidal` / `rk4` are kept for comparison studies only (K3).
- Command limits = the executor's: thrust fraction [−0.2, 1] under OpenAP's ceiling at every node of its segment, bank
  ±45°, load factor 0.5–2.0 (all in `simulation/aerodynamic_model/actuators.py`, which the executor's envelope and the flyability
  grader read too), bank command within τ_φ·15°/s = 30° of the actual bank at its segment start (K11).
- IPOPT (the only NLP solver): `components.DEFAULT_MAX_ITERATIONS = 3000` on both IPOPT constructions (the HTTP
  request default is the backend's own 1000); linear solver `AEROVIZ_IPOPT_LINSOL` (default `mumps`; the HSL hook is dormant) (K4).
- Altitude floor `altitude_floor_m(target) = target − 5 m`; rollout guard = floor − 5 m;
  `min_altitude_m` is REQUIRED on `rollout_controls` (K5).
- ψ corridor: constrained solves bound heading to the route's heading hull ± 90° — this killed the
  looping/crawling local-optimum family (K6).
- Join/passage: the ONE forced fix passage is the pre-FAF fix within its k·RNP disc; the FAC join
  is on-course within `[d_FAF + L_final/5, d_FAF + max_offset]`; alignment ±30° join→FAF, ±10°
  FAF→threshold; the glidepath window binds only inside the FAF (K7).
- Transition phase: prepended when the start is farther than `_first_fix_join_tolerance_m` from
  the first fix and not established on a leg (O15); frame-anchor contract validated at ±150 m (K8).
- Playback drift guard: `playbackDriftM` on every optimize response; WARNING above
  `PLAYBACK_DRIFT_WARN_M = 50` (K9).
- Target speed: the `runway`-mode target's V is the airframe's PUBLISHED approach speed at the
  solve mass (`approach.reference_speed_ms(m)`, the speed gate's own law; since 2026-09-24, was 145 kt
  for every 5.7–150 t type); velocity floor `1.10 · V_s1g` (its V_ref cap could not bind); the
  interactive optimizer's default floor is the published lower edge at the solve mass; `--resume`
  re-solves records flown to another target; the terminal V is not pinned but held in the speed gate's window
  `[V_min + δ, V_max − δ]` (`judge.speed_gate.speed_gate_bounds` at the solve mass, 1 g; δ = 10 % of the window's width,
  `TERMINAL_SPEED_WINDOW_MARGIN_FRACTION`, stamped; user 2026-11-16) (K10).
- Replay: one that ends short of the threshold plane flies on with its last command held to the plane, at most
  `HOLD_TO_THRESHOLD_S` = 5 s (`rollout_controls` `hold_to`, required); both in the stamped recipe (K12).
