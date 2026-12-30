# ts_transformer — learned trajectory prediction (the two-tier model)

The two-tier model: a prior that says controller-like words, an executor that flies them, several aircraft under
separation (design `docs/learning/ts_transformer/two_tier/design/outline.md`, rewritten 2026-11-11 after the thesis; the
thesis's symbols ↔ code names: `symbols.md`). Also the position-only baselines (`baselines/`).

**This file is the INDEX: one line per live contract, rule, runner and trap, each ending in the ID of its full text**
under `docs/learning/ts_transformer/reference/` — `C` contracts (`contracts.md`), `L` layout (`layout.md`), `R` runners
(`runners.md`), `T`/`W`/`Q` traps (`traps.md`), `D`/`S`/`G` defaults
(`defaults.md`). Find one with `grep -n '^### C7 ·' docs/learning/ts_transformer/reference/*.md`. **A new fact goes into
its reference file under a new ID, and this index gains ONE line.** Measurements, campaign logs and runner manuals never
go here.

## Commands

```bash
conda activate aeroviz                                     # the single thesis env (has torch)
python learning/run_ts.py --list                                    # every runner (experiments/<name>.py)
python -m pytest learning/ts_transformer/tests -q --import-mode=importlib

# the position-only baselines (C39, R85): one model on the instruction artefact's positions, val read once
python learning/run_ts.py baseline_train --model maiformer --artefact outputs/learning/POOLED/instruction_language/v24_20261101 --out <dir>
python learning/run_ts.py baseline_evaluate --checkpoint <dir>/checkpoint.pt --like <prior_free_generation dir> --out <new dir>
# the trajectory optimizer from the two-tier start, judged without wind, in the baselines' format; CPU, nice 19 (R90)
OMP_NUM_THREADS=1 nice -n 19 python learning/run_ts.py optimizer_evaluate --recipe docs/paper_materials/results/optimizer/recipe_solve_defaults.json --like <prior_free_generation dir> --out <new dir> --processes 4
# arc ADE / arc FDE and the end against the observed runway's landing gate, of a baseline or free-generation readout (R88)
python learning/run_ts.py track_end_readout --readout <readout dir> --out <new dir>
```

## Contracts (violating these breaks loading, or silently scores the wrong thing)

- Channels `(e, n, u, edot, ndot, udot)`: names AND order are load-bearing; velocities are exact chart derivatives,
  not raw ENU (C1). Distance-to-go is measured from `FlightSeries.target_chart`, never `hypot(e, n)` (C2).
- "It crossed the threshold" is `d ≤ 0` AND on the final (`final_approach_geometry.threshold_crossing_mask`; the
  observed-row scan of an unfitted flight reads it) — the plane alone fires ABEAM on a downwind; no crossing means
  say so, never cut somewhere (C3).
- `dt_s = 2.0`, `seq_len = 60` (`flight_series.series_settings.SeriesSettings`, data lane) — sized from MEASURED durations; do not resize
  from the "3.5–5 min" estimate (C6). `SeriesSettings.record()` is what `signals.json` records and
  `labeller.flights.rebuild_series` compares (L36).
- **The ts data identity is the eligible SET** (`ts-arrival-data-v4-eligible-set`, `arrival_data_provenance`), never
  the roster's bytes or counts (C26).
- **No A320 stand-in; every flight is kept by its aircraft**: one without dynamics is kept with no aircraft and mass
  NaN; anything needing dynamics asks `scenario.dynamics(purpose)`; the executor flies only flights with dynamics
  (C31).
- Controls are DIMENSIONLESS — thrust fraction, bank, load factor (`aerodynamic_model.actuators`); the thrust floor is
  negative on purpose (C4). τ past RK4's stability limit gives NaN; `executor.plant.require_stable_time_constants`
  refuses exactly `h/τ > 2.785` (C16).
- **The instruction sentence artefact** (`data_pipe/labeller/`; v4: reading `instruction-v8`, spec `ts-instruction-spec-v10`,
  sentences `ts-instruction-sentences-v6`, each with its stratum, D70; the altitude words are heights above the airport elevation E, D58): one spec sha, written once and refused on a sha mismatch; the LABELLER is
  identified by what it reads, never by its source (design D21, D73): `conformance/` holds a reference sample (its
  sentences on the 2 s rows and on the Δ grid at 4 and 8 s, D49), written with the labels, and read again (`data_pipe/labeller/conformance.py` `require_conforming_labeller`, 1.7 s)
  only in the tests, by `conformance` and at a campaign's start (the user 2026-11-16; before that in every process) —
  no passed record, no digest of code; candidates = the runway ends with a published vertical path, no flight decides
  one (D78; `ts-instruction-candidates-v5` since 2026-10-12: each candidate carries the evaluation's assessment context
  of its runway end, which the judge's landing verdict reads; v6 since 2026-12-06: its missed approach altitude M, which
  the executor's go-around climb and mask rule 13 read); one
  gate (`read.admit`) for labelling and measuring; a sentence's words align with the FIRST `len(words)` rows of its
  signals (it ends before the landing); a flight with go-arounds is read approach by approach (D26); since v6
  (2026-10-02) every row is on the UTC even seconds; a change of speed says its 5 m/s steps, each reached one speed lead after it is heard (D43, D228);
  `--spec-from` keeps another artefact's spec; a flight's observed-track faults (jump, held position, reversal) are
  marked when read, `data_pipe/labeller/faults.py`, D111 (C30).
- **The closed-loop sentences** (`<artefact>/closed_loop/`, `ts-instruction-closed-loop-v11`; vocabulary §4.9, D32; on the lined-up final e_y from the centreline and e_h from the glidepath, the corrections on to the threshold, D201, D203; read as
  `rows` apart from `withheld`, D82 — the observed rows' velocity by the spec's start rule, D77): each
  split × row interval — the 2 s open-loop words flown from the first predicted step by an executor spec, each said at the
  Δ row nearest where the observed aircraft heard it (D42, D45), a heading word in the frame where it is heard (D46), with
  heading and angle corrections (none past the end of the observed path, D44), to the executor's end, and its outcome by name (the judge's on what it flew, D74 — for readouts and selection, never an input); the flown states on the data's 2 s rows, the Δ rows marked (D51), the errors against the observed path and the rows that allow no correction
  (D34); written once by `instruction_closed_loop` with its own reference (row intervals added later beside, never over, `additions.json`, the user 2026-12-06), opened by its readers with `closed_loop.open_closed_loop`; the
  labeller's, the executor's and the closed loop's checks (`require_conforming_closed_loop`, D69, D73) run only in
  the tests, by `conformance` and at a campaign's start (the user 2026-11-16); a speaker's closed loop starts where the reading does,
  through `autopilot/start.py` (`start`, `Loop.step`, D67; `Loop.copy`, `Loop.halt`, `start_moved`, D97) (C38).
- **An executor spec opens only for executor code that flies its reference tracks within the bounds** (2026-10-01, the
  user: checked by what it flies, not by its source; D73 until 2026-11-16: checked every time it is opened, since
  then only in `tests/test_formal_conformance.py`, by `conformance` and at a campaign's start; `ts-executor-spec-v11`: the
  start rule a parameter, D77; a flight ended where the judge ends it, D79; the chart at the airport, D81, checked by the
  way ``moved``; v9: a
  sentence said on its own rows, D57; a level word flown at T + E MSL, D58): `conformance/` beside the spec — 250
  labelled train flights flown by the spec's code in the run that wrote the spec — and the check (`replay.open_executor`; every reader and the backend open with `replay.open_spec`; the backend
  refuses an answer past the bound from the stored states, D73, A43) flies them again in every way
  (single-aircraft batch, multi-aircraft batch, single flight; and a taken-over flight, the loop against the single flight with its seed, D232) within 1e-6 m first (`conformance.require_conforming_executor`,
  ~27 s, of which the taken-over way ~2.6 s), refused by name otherwise; no passed record, no digest of code, no clean-checkout rule for a check; a code change
  that stays within the bounds opens everything and nothing is retrained; the vocabulary binds by its spec sha, the labeller by its conformance; **a
  landing is the evaluation package's verdict on the approach crossing** (`landing_judge.landing_verdict` → `evaluate_record`:
  `landed` / `landing_failed`; the user, 2026-10-12 — the outcomes `unstable_at_minimums`, `crossed_too_high`,
  `crossed_off_runway` are deleted; the decision-altitude check stays, a record on the crossing that decides nothing;
  where a flight ends, `simulation/executor/ends.py`, is unchanged) (C33).
- **Loss of separation has ONE judge and ONE reading** (`simulation/traffic_scene/separation.py`): JO 7110.65BB's IFR rules as written,
  no visual approach clearance, no visual separation (the user 2026-11-01, post-training D262; `VISUAL` deleted); stage C
  and D's checks, reward and left-out windows and the optimizer's traffic loop read it; "established" includes the course
  beyond the FAF to 10 NM, half scale (post-training D279, 2026-11-07) (C36).
- **The two-tier line splits BY OPERATING DAY** (2026-09-24): a flight's day = its landing day (UTC − 9 h); the
  90-day deal (14 test / 14 val / 9 select / 53 train) is COMMITTED (`data_pipe/scenes/day_split_20260924.json`) and a harvest
  with other days is refused; test days are sealed — never opened, labelled, counted as context or put in a scene;
  the instruction artefact refuses a test-day flight on write and read; only a TEST artefact (`--open-test`, beside its
  source, `test_opening`) holds them, read once a model (`labeller.test_reads`; the user 2026-11-07); a HELD-OUT airport's
  test artefact (`--open-test <source> --held-out KAUS`: every day of D158's deal, `data_pipe/scenes/held_out_split.py`; its
  own candidates; rebuilt from `harvest-heldout`; ledger `<source>.KAUS.test_reads/`) holds KAUS (D296) (C32).
- **The recorded-traffic artefact (`ts-recorded-traffic-v2`, departures and `other` tracks on the 2 s grid, MSL; v2: each departure from its estimated lift-off, S10) belongs to
  ONE instruction artefact** (its `signals.json` SHA-256) and keeps its day split; test days refused on write and read (C41).
- **The traffic features are `post-edges-v3`** (2026-11-24): each other aircraft's kind (arrival/departure/other), a
  departure's time since its lift-off (negative before it, `ifr-departures-v3`), the runway relation (a departure's
  departure runway), and the judge's own horizontal and vertical separation with their minima
  (`separation.judged_pair`, the window's contract); the edge reference stores each departure's first turn (`ifr-departures-v4`; `post-edges-reference-v3`, `edges_v3.npz`, 2026-11-26); no threshold rules, no time minimum; an older round starts only
  with `--start-traffic new` (C42).
- **The position-only baselines (`baselines/`) read `e_m, n_m, altitude_m` of the instruction artefact and nothing
  fitted**: the C1 velocity channels and the artefact's track / speeds come from a least-squares fit centred on each
  sample (±7.5 s), so at an anchor they read the future; a history ends at the anchor; the labelled flights only, day
  split as C32 (the two-tier experiments' data); no absolute horizontal position: inputs relative to the own last row
  (MAIFormer: the scene's mean last row), outputs displacements, all in km (`baselines/frame.py`); evaluated only
  by rolling 8 rows a step from the two-tier start to the threshold and judging as the executor's flights are, and their
  separation from the recorded traffic as stage C's (C39).
- **A measurement reads distances on the ground** (`geometry/ground.py`, from geodetic positions: 3D between WGS84
  earth-centred positions, horizontal on the ellipsoid, components in the local frame at their point; only the gate's
  components on the threshold's tangent plane): the airport frame's metres are chart metres, 0.1–0.4 % off; the
  closed loop's judgements (separation, established, the landing) still read the chart (step 1 of the plan, ordered by the
  user 2026-11-08; step 2 not ordered) (C40).

## How to read results here

- **A per-airport number without its ROUTE MIX is not a comparison.** Inside a matched stratum every airport scores
  the same; the whole spread is the share of flights in that stratum (reweighted to the pooled mix KSJC went 483 →
  1526 m, best of five to worst). The signature: ADE and cross-track improve while **FDE does not** →
  `data/approach_difficulty.py`.
- **Treat any margin under ~1.5× as provisional** — both a split change and a ≤0.3 % data rescale moved effects of
  that size.
- **At n=1404 the paired sign test returns p = 3e-16 for pure seed noise.** Read magnitudes, never p.
- Truth values (flown-track bank RMS, shared share) are **per-airport and must be measured**.
- **Quote ONLY current-artifact numbers.**

## Layout

- A regular package under `learning/` (moved from `4dTrajectory/` 2026-11-11); **every import is qualified**
  (`from ts_transformer.prior.checkpoint import …`) and `learning/` — NEVER `ts_transformer/` itself — goes on
  `sys.path` (`import_roots.install()`), or a SECOND copy of every module loads and identity checks fail silently
  (L1, L22).
- Grouped by plane: `data/`, `geometry/` (the series, channels, settings, provenance, eligibility and the corridor
  moved to `data_pipe/flight_series/`, architecture review 2.3, 2026-11-20), `backbone/` (the vendored models), `outputs/dynamics/context.py`
  (`rollout_context`, stage A's attitude export), the two-tier layers (`autopilot/`, `prior/`, `post/`, `multi/`,
  `campaign/`; since architecture step 2, 2026-11-11, the vocabulary, the executor's flying part, the dynamics and the
  judges are `simulation/{vocabulary,executor,dynamics,judge}/`, the labeller `data_pipe/labeller/`, the day split
  `data_pipe/scenes/`), `baselines/`, `experiments/`, plus top-level `published_records`, `repo_layout`; a group's
  `__init__.py` re-exports nothing (L2).
- Runners are `experiments/<name>.py` behind `python learning/run_ts.py <name>` (`--list`); nothing in the package
  imports a runner; `repo_layout.py` is the one definition of repository paths (L3). The code the runners share is
  `campaign/` (speaking and window loops, GRPO round, campaign round, speaker workers, Training flights; the ceiling
  readout, the command line of a campaign of stage C or D (`arguments`), the host clock; the test windows' recipe
  (`test_window_set`), a judged baseline's or optimizer's record (`baseline_records`; the judge itself is
  `track_judge`); stage B's free generation,
  choice and plan; the Training sets of stages A and B; stage D's `multi_{settings,draw,readout,process,round}`), above
  the layers and below the runners; no runner imports another runner (L33).
- Measurement code is CODE — package + tests, or `experiments/`; `docs/` holds documents and no `.py` (L20).
  `tests/` is one file per topic; shared fixtures in `tests/support.py` (L21). Import direction rules, all enforced by
  `tests/test_architecture.py` (L24).
- **The vocabulary** (`simulation/vocabulary/`, the labeller `data_pipe/labeller/`; split from `instructions/`
  2026-11-11): the second layer's language — vocabulary, grammar (one function the labeller checks and a speaker
  masks with), signals, envelopes, labeller, its conformance, the artefact; torch-free, below every model; **the
  grammar's rules and masks, and the procedure masks, are C++ since 2026-11-02** (`simulation/vocabulary/cpp/`, built
  per worktree, by category — README; `grammar.py`, `masks/procedure.py` hold the data, the state and the messages) (L30, D266); so is the
  separation mask's judgement of a row since 2026-11-16 (`RowJudge`; `masks/separation.py` holds the rules and the
  words) (D310); its rule 104 reads the windows' judge contract, departures' rules by time (contract
  `approach-v7-terrain-table-ocs-as-judged`; design `docs/simulation/traffic_scene/judge_rules.md` §6), rule 102
  `ifr-arrivals` as before. The masks are named by a contract, its rules written out, each rule one function
  (`masks/contracts.py` `MaskContract`, the setting `mask_contract`, `--masks`; a contract never changes; the user
  2026-11-21; design `vocabulary.md` §4).
- **`autopilot/` + `simulation/executor/`**: the executor — flies the words through the point-mass model with three
  first-order actuators (not a second flight model; the optimizer's casadi plant flies the same track, P8) one 1 s cycle
  at a time, exact inverse, limits in order; three ways to fly (a single-aircraft batch, a multi-aircraft batch —
  `Executor(start_cycle=…)`, each flight from its own cycle, `halt` — and the single flight, `single.py`); **the
  computation is C++ since 2026-11-02** (`simulation/executor/cpp/`, built per worktree; `executor.py` / `single.py` are
  its Python faces); imports no model, training or path package; `autopilot/closed_loop.py` is the closed-loop reading
  (back from the labeller, architecture review 2.3) (L31).
- **`prior/`**: the prior, stage B (network, constrained decoding, cache, checkpoint; design `prior.md`) (L32).
- **An answer computed by rule (a route, a glidepath, a procedure) is a baseline and a diagnostic beside the learned
  second layer, never the model's fix** (the user's rule; first written for the archived rule guidance, L9).
- **`baselines/`** (2026-11-06): PatchTST, iTransformer (vendored, per aircraft) and MAIFormer (scene) on one data and
  training contract; imports only `baselines.`, `backbone.vendor.`, `labeller.signals`, `io_utils`; only the
  `baseline_*` runners import it; its rolled tracks are judged by `data_pipe/track_judge.py` (L34).
- **The executor's speed is a ground speed** (the user, 2026-11-06: it flies without wind): `judge.CrossingWind`
  (default none) has the evaluation judge an approach crossing's speed plus the METAR headwind (evaluation EV23); used
  only by `prior_wind_regrade` (R86) and the baselines, never inside training.
- **The one-tier pipeline is archived** (2026-11-06): stage A's `executor_replay` writes its records through
  `campaign/executor_records.py` (the old `inference/export`'s control part, the format unchanged); the publisher keeps
  the executor and generation modes only (L35). The settings live where they are read: `executor.plant`,
  `SeriesSettings`, `published_records.py` (L36).
- A runner's flags are named after the settings they set, parsers use `allow_abbrev=False` (L25).
- **On-disk run/category directories are historical record — never rename them** (L26).
  `docs/learning/ts_transformer/experiments/intents.json` — **no campaign entry ⇒ the publication is blocked**; a run's
  own line is optional, empty by default (the user, 2026-11-15) (L27); its text is not stamped into categories (written
  in Chinese; the frontend shows no Chinese — viewer AV63).

## Runners (full text: `docs/learning/ts_transformer/reference/runners.md`)

- **Stage A, the labelled data** (design `vocabulary.md`): `instruction_signals` → `instruction_spec` (measured on TRAIN
  only) → `instruction_labels` (writes the labeller's reference) → `conformance --instructions` (the labeller's check;
  `--executor` adds the executor's and the closed loop's, `--edges` the edge features'; run it after a change of that
  code and once before a batch of readouts, the user 2026-11-16) (R10) → `executor_spec` (no value from data; writes its reference tracks with it; clean tree) (R12) →
  `instruction_closed_loop` (the closed-loop sentences of every split at each row interval and their reference,
  `--workers` a part a process, `--parts` every split; clean tree; `--check` runs the readers' checks) (R50) →
  `executor_replay` (`--row-interval-s`, `--closed-loop`; no criterion is read; select and val from a clean tree)
  (R12); `conformance --instructions … --executor <spec>` also checks a spec's reference after an `autopilot/` change
  (R42); `closed_loop_start_check`
  says stored closed-loop sentences through `autopilot/start.py` and requires their stored states back (A26, D67, R53);
  `training_export` writes the Training sets of stage A (`training/index_v5.json`, sample v13; every closed-loop
  sentence flown again with today's executor: within 0.25 m of its stored states and to its stored outcome kept,
  otherwise left out and named, D305; `aeroviz_backend.autopilot_segment.check_live` checks a set against it) (R54);
  `instruction_figures` draws select pages (R10).
- **Stage B, the prior**: `prior_train` (one run or a fold; memory checked at size; clean tree) (R56) →
  `prior_free_generation` (`--split val` only for the base, under the val read's lock and claim, D128) (R57),
  `prior_validation` (the base's teacher-forced val readout) (R58), `prior_select` (§5's choice) (R59), all run by
  `prior_campaign` (resumable; the behaviour check and the conformance checks once a process, at its start or resume —
  the steps run none, the user 2026-11-16; D108) (R60) with `prior_behaviour` (the check on
  fixed inputs) (R61); `prior_sizes` (the size comparison, O32, R80); `prior_holdout` (each configuration's learning
  rate by a range test, D261, R82); `prior_training_export` (the Training sets of stage B, `training/index_prior_v3.json`,
  sample v7, the procedure file `procedure_v1.json`; `training_procedure` for older sets, R96) (R62).
- **Stages C and D, post-training**: `campaign_train --stage C|D` (version 2, standard GRPO only; the settings keep
  only the value kept, `C_KEPT`/`D_KEPT` (stage C's group weight `spread` or `equal` again, `--group-weight`, 2026-11-26; stage C's margin shortfall row by row in every group, `--shortfall-credit rows`, D325); a mixed forced go-around (mask rule 105: the last `runs` draws of a group forced, the word's own probability and weight recorded, `vocabulary.masks.forced`) only in stage C; the newest round's rollouts kept, `round_<r>/rollouts_<k>.pt`; every tied term recorded by kind of group, `tied_terms`) (R65, R84, R87); `campaign_validation` reads a chosen round once on the val
  days (R87); `campaign_ceiling` reads a campaign's models on the select windows N times each (P48, R64, R77, R87);
  `campaign_training_export` writes the Training sets of stage C or D (R95); `campaign_helper` speaks a stage D
  campaign's batches on a second machine beside a ``--shared-speaking`` campaign (NFS-shared directory, claims) (R102); `campaign_status` shows a stage D
  campaign at a glance from its own records (import-light) (R99); `waste_buffer_read` reads stage D models' waste and buffer
  entries on the select windows under this checkout's code, CPU workers (R103); `window_list` (`ts-window-list-v1`, D176, R67); `window_behaviour` digests the window loop
  on fixed inputs, `--against` another code's record (D183, R68); `multi_window_census` counts D232's windows (O29,
  R76); `closed_loop_rules` reads a drawn sample in closed
  loop under a correction rule (R81); `kv_cache` (D304, R94); `fixed_windows` draws a fixed window set, the val days by
  default, a test artefact's only with `--test` (`traffic-fixed-windows-v1`, D295, R91); the KAUS chain is R89's with `instruction_signals --held-out
  KAUS` (D296, R92); the multi-aircraft optimizer reads a fixed list itself (`optimization/traffic_optimization.py
  read`); `campaign_test` reads a chosen stage D round on a fixed list (a test list only with `--test`, once), KAUS too (`kaus_test.sh`); the read is `campaign/multi_list_read`, which `evaluation.windows.two_tier` runs too to write the window tracks (R100); `recorded_traffic` writes C41's artefact (R104); `recorded_traffic_census` counts the losses with its kinds on the select windows, on the records and under a stage D model (R105). `judge_step_readout` reads a stage C model's select windows judged also at the 2 s rows between Δ steps (R107). `add_record_fields` adds fields to a record written before they existed — readers refuse a missing field by name, no default fills it (the user 2026-11-28) (R108). `hard_windows` writes the hard list (train windows a model lands in few runs) that `campaign_train --hard-list` draws from; `--teach-lr` teaches the landed sentences of hard windows after the pass (R110). `post_windows` builds stage C's windows and their census; `multi_profile` and `multi_speed`
  measure stage D's memory and time at the formal size (no reference entries yet).
- **Readouts for the Evaluate view and the paper**: `generation_records` (a free-generation readout's sentences as
  evaluation records, R97); `rollout_records` (a baseline's or the optimizer's rolled readout, R98);
  `qualitative_cases` (the thesis's qualitative cases of a stage D round, as Training sets for `set_records`, R101);
  `case_export` (the case library's cases, one stage C Training set each, exported incrementally, R106);
  `baseline_train` / `baseline_evaluate` / `baseline_profile` (R85); `optimizer_evaluate` (R90); `track_end_readout`
  (R88); `prior_wind_regrade` (R86).

## Traps (full text `docs/learning/ts_transformer/reference/traps.md`)

- Arrival separation is a DISTANCE rule compared on the APPROACH CLOCK —
  `simulation/traffic_scene/runway_schedule.py` is the one definition, every value cited (T3).
- A runway / configuration model cannot be judged on the per-flight split — split by OPERATING day
  (`data_pipe/scenes/day_split.operational_day`, 09Z cut) (T4).
- The root `.gitignore`'s `data` and `learning/.gitignore`'s `outputs` match the package's `data/` and `outputs/` — a
  new group named like an artifact directory needs a negation; check `git status --ignored` (T17).
- In a container `/proc/meminfo` and `os.cpu_count` are the host's: stage D's workers read the cgroup limits
  (`speaker_workers.memory_limits_left`, `usable_cores`) (T24).

## Where to go next

| doing this | read first |
|---|---|
| building or reading the two-tier model | `docs/learning/ts_transformer/two_tier/design/`: `outline.md` (the problem, the closed loop, the documents and their public interfaces, the principles), `vocabulary.md`, `executor.md`, `prior.md`, `training.md`, `symbols.md`, `frontend.md` |
| comparing airports or quoting an ADE | `data/approach_difficulty.py` |
| the separation rules, runway intent (history) | `simulation/traffic_scene/runway_schedule.py`, repo `docs/literature/arrival_separation/` |
| the full text behind any line of this index | `docs/learning/ts_transformer/reference/*.md`, by ID |
| vertical datum, velocity seam, flight identity | `data_pipe/flight_scenarios/CLAUDE.md` |
