# ts_transformer reference — contracts

Full text behind the index lines of `learning/ts_transformer/CLAUDE.md`, moved here
VERBATIM on 2026-09-16 when that file had grown to 118 KB (1,202 lines) and was loaded into
every ts session. Only the `### <ID>` headings are new. Every heading has exactly one
index line in CLAUDE.md that ends in its ID; find one with `grep -n '^### C7 ·' docs/learning/ts_transformer/reference/*.md`.

**Maintenance: when a fact here changes, edit it HERE and keep its index line true; a new fact
gets a new ID here and ONE new line in the index.** Measurements and campaign evidence still
belong in the design documents.

**2026-09-18:** the main line's 2026-09-14…09-17 additions to that CLAUDE.md (the control
contracts, the two-tier axes and traps) were placed here the same way when this branch was
rebased — same rule, new IDs.

## Contracts (violating these breaks loading, or silently scores the wrong thing)

(C26 stood under Layout in the old file; it is a contract.)

### C1 · channel names and order

- **Channels = `(e, n, u, edot, ndot, udot)`, and names AND order are load-bearing.** The tuple
  indexes tensors, normalizer stats and checkpoints; `load_checkpoint` refuses a mismatch. The
  velocity channels are the EXACT chart derivatives of the position channels (full-transport
  Jacobian, `geokit.wgs84_curvature_radii`), not raw physical ENU components — see the velocity
  seam in `data_pipe/flight_scenarios/CLAUDE.md`.

### C2 · the chart origin is `target_chart`

- **The chart origin is NOT "the threshold"; `FlightSeries.target_chart` is.** `enu` /
  `runway-aligned` anchor at the assigned threshold (target_chart ≡ 0), `airport-enu` at the
  airport reference point. Every consumer that judges distance-to-go must measure from
  `target_chart`; **a new one that reads `hypot(e, n)` is silently wrong under the airport frame
  and only there.**

### C3 · "it crossed the threshold" = `d ≤ 0` AND on the final

- **"It crossed the threshold" is `d ≤ 0` AND on the final — never the plane alone**
  (`final_approach_geometry.threshold_crossing_mask`, the one rule; since 2026-09-26 the dataset's scan of the
  OBSERVED rows of a flight without a fitted crossing reads it (`series._observed_threshold_crossing`: 3 of the 44
  unfitted flights had been cut at a plane pass off the final; a fitted flight is scanned after its fit, on the
  final). The forecast cut and the trombone that also read it are archived with the one-tier paths, and its
  first-run index `threshold_crossing_index` was deleted on 2026-11-15 with no live caller). A vectored flight's
  DOWNWIND is parallel to the course and opposite it, several km abeam, and passes `d = 0` out
  there, so the plane-only rule fired ABEAM (2026-09-09: 96.5 % of the vectored
  `--truncate-at-threshold` cuts > 1 km from the threshold, median |xt| 8.7 km at a median
  1.75 km above it; the trombone's `tromboneRefNoCrossing` 31.6 % and ~12 km of reference path
  on a 25 km approach). Straight-in records are unaffected — there the two rules answer the same
  row. A trajectory that never satisfies it has NO crossing, and the caller must say so rather
  than cut somewhere — so `tromboneRefNoCrossing` now means "never got ONTO the final" and reads
  HIGHER, not lower, than the 31.6 % above, and under `--truncate-at-threshold` the crossing rule
  OWNS `truncatedAtThreshold`: a record with no crossing is whole with the flag CLEARED, even
  where the fixed-time postprocessor's closest-approach rule had set it (`horizonCapped` marks
  the records that rule never reached, so whether it cut one stays recoverable). Two things a reader must know are true of the answer, not the
  rule: the caller's alignment is a central difference over POSITIONS, so the flying just after a
  row is in its direction; and `MEMBERSHIP_FLOOR_M` (500 m) is what decides whether a record is
  cut at all.

### C4 · controls are dimensionless; the thrust floor is negative

- **Controls are DIMENSIONLESS** (`simulation/aerodynamic_model/actuators.py` is the single source, `ACTUATOR_NAMES`):
  `(thrust_fraction ∈ [-0.2, 1.0], bank_rad ∈ ±π/4, load_factor ∈ [0.5, 2.0])`, the same box on every airframe; the
  executor and the optimizer command in it. Newtons appear only in a record (`campaign/executor_records.executor_track`:
  the thrust fraction times the flight's maximum thrust). **The thrust floor is negative on purpose** (an approach
  needs net-negative force this clean polar does not model). The load-factor band is the flyability grader's
  (`flyability.Envelope`); the one-tier head's wider 0.2 floor (decided 2026-09-09 to differ on purpose, review C-12)
  was deleted with that head's contracts on 2026-11-15.

### C6 · `dt_s`, `seq_len`, `pred_len` and the measured horizon

- `dt_s = 2.0`, `seq_len = 60` (120 s), `pred_len` = 30 (window, 60 s) / **300** (full, 600 s).
  The horizon was sized from the MEASURED duration distribution (p50 328 s / p95 651 s), covering
  **97.8 %** of flights — the "an arrival is ~3.5–5 min" straight-line estimate was WRONG (real
  arrivals are vectored), **do not resize from it**. The ~2 % over the horizon are cut at H and
  flagged `horizonCapped`; their gate verdicts are cap artifacts, not model error.

### C7 · a new loss term goes in `loss_component_names`

- **A new loss term must be added to the path strategy's `loss_component_names`**, not only to the
  objective's `extras` — otherwise `KeyError` on the first batch, *after* the slow dataset
  build.

### C16 · τ past RK4's stability limit

- **τ past RK4's stability limit produces NaN, not a worse answer** (explicit RK4 on
  `y' = -y/τ` is unstable above `h/τ = 2.785`, `executor.plant.RK4_REAL_AXIS_STABILITY_LIMIT`);
  `executor.plant.require_stable_time_constants` refuses exactly that bound at the plant's 0.5 s step
  (`ExecutorParams.check` calls it) — until 2026-09-09 the rule refused `τ < h`, 2.8× stricter than the instability it
  cited (review C-13).

### C26 · the ts data identity is the eligible SET, never roster bytes

**The ts identity of an eligibility roster is its eligible SET, never the roster file's
bytes** (`data_provenance.arrival_data_provenance`, schema `ts-arrival-data-v4-eligible-set`, 2026-09-08; the
instruction artefact records it). The roster embeds UPSTREAM provenance — `sources.evaluation_report_sha256` — so
regenerating the observed evaluation moves its bytes over an eligible set that did not change by one flight. That is
not hypothetical: on 2026-09-07 the five observed reports went v6 → v9 with byte-identical eligible sets (KRDU 14 378
keys), and the byte-bound v3 identity then refused EVERY checkpoint trained before it. So the recorded eligibility
entry is `{schema_version, policy, eligible_set_sha256}`, hashed by `eligible_set_digest(keys)` — THE one definition.
**The roster's `counts` are NOT in it**: three of the five are reject tallies read off the observed evaluation
(`excluded_lateral_indeterminate`, `evaluation_only`), so a re-graded flight that never was eligible would move them
— the same defect, one level down. The other two are already recorded as `arrival_candidate_count` and
`source_records`. (The comparison side — `require_matching_data_provenance`, the reading of a v3 checkpoint, the
replay runners' `checkpoint_data_provenance`, the roster's `eligibility_sources` — lost its readers with the one-tier
pipeline and was deleted on 2026-11-15.)

### C30 · the instruction sentence artefact: one spec sha, written once, rows aligned with the signals

2026-09-23 (the instruction labeller); **v4 since 2026-10-03** (`docs/learning/ts_transformer/two_tier/design/vocabulary.md` §4, §7.2, §12.1 A1–A3,
A8, A20; the altitude words heights above the airport elevation E since A20, D58). An artefact directory under `4dTrajectory/outputs/POOLED/instruction_language/<name>/` is written by the runners in
order and never overwritten (`labeller.artefact._fresh` refuses an existing file):
`signals_{train,select,val}.npz` + `signals.json` (the flights, from the live harvest's eligible arrivals, split BY
OPERATING DAY (C32) — a test day's tracks are never opened, and `write_signals` / `load_signals` refuse a test-day flight
or one filed under another split; each flight carries `entry_time_utc` (row 0) and `landing_time_utc` — built by
`build_series` + `usable_series` under the default `TSConfig`, so the population is the models'), `candidates.json`
(each airport's candidate runways — since A32 (D78, `ts-instruction-candidates-v4`) every runway end that publishes a
vertical path in the harvest's FAA CIFP runway data, decided by no flight (a flight landed on another end is refused by
name and counted); before, the arrival manifest's `runway_targets` — their position, elevation, true course, and since
A22 (D61) each candidate's published vertical path `VerticalPath` — TCH, glidepath angle and DA above the threshold, read
once from the harvest's runway data by the first runner; the judge reads them from here,
nothing reads the CIFP after the first runner — and every runway end the harvest builds, which the landing rule reads;
E is `reference.elevation_m`), `spec.json` + `measurements.json`,
`sentences_{train,select,val}.npz` + `labels.json` + `readout.{json,md}`, `conformance/` (below) and, once an executor spec
flies them, `closed_loop/` (C38). Every file code reads back carries its format's name (`SIGNALS_SCHEMA`,
`CANDIDATES_SCHEMA`, `SPEC_SCHEMA` `ts-instruction-spec-v10`, `SENTENCES_SCHEMA` `ts-instruction-sentences-v6` (v8 / v6 since A29, D73: no digest of
code in either; spec v9 since 2026-10-12: `closed_loop_final_lateral_m`; v10 since 2026-10-13: `level_angle_deg`,
`closed_loop_two_class_factor`): since A27 (D70) each sentence's stratum by its name, `readout.stratum`
of its reading — for readouts and strata, never an input) and is
refused under any other; **a name changes with its file's shape**, in the same change (2026-09-24, the user's rule). The
spec's sha covers every word, grid, class, tolerance and the reading rule (`vocabulary.spec.READING_RULE`,
`instruction-v6`: the level words above E, read from the smoothed MSL height minus E, E = `candidates.json`
`reference.elevation_m`, `AirportGeometry.elevation_m`; since A24 (D66) the closed loop's vertical tolerance in the final
descent, `closed_loop_final_vertical_m`, chosen by the user, `instruction_spec --closed-loop-final-vertical-m`; since
2026-10-12 the lateral one, `closed_loop_final_lateral_m`, `--closed-loop-final-lateral-m`, the user: half of Y); `load_sentences` refuses a sentences file read with another sha, `VocabularySpec.from_dict` refuses a
missing or extra key and another reading rule — no compatibility.

**The labeller is identified by what it reads, never by its source** (design D21, 2026-10-03; until v3 `spec.json`
recorded `labeller_source_sha256` and every runner refused other code): `instruction_labels` writes `conformance/` — a
fixed reference sample (`labeller.conformance`: train, seed 1337, 50 labelled and 10 refused flights an airport, their
signals, outcomes and word grids; since A15 (v2; v3 since A20, D58; v4 since A27, D70: a labelled flight's record holds its
stratum; v5 since A29, D73: no digest of code), `ts-instruction-conformance-reference-v5`, each labelled sentence's word
grid also on its UTC Δ grid at 4 and 8 s, `labeller.interval.on_utc_grid`, or why that grid refuses it, D49), in the run
that writes the labels. **Since 2026-11-16 (the user: a check of the code runs where the code is checked, not in every run) these checks run only in the tests (`tests/test_formal_conformance.py`, on the formal artefacts), by `learning/run_ts.py conformance` and at a campaign's start (`campaign_train`; `prior_campaign`, `prior_holdout`, `prior_sizes` once a process); every other runner opens the spec with `replay.open_spec` / `closed_loop.open_closed_loop` and records no `checks`.** **Since A29 (D73, 2026-10-04) there is no passed record and no digest of code**: every process
that uses the labeller on an artefact reads the reference again first, on the 2 s rows and every Δ grid
(`require_conforming_labeller` → `check`, 1.7 s on a formal artefact: opening an executor spec for it, a replay, the closed
loop, the figures; **not the backend since A43**, 2026-10-05: it runs no check at its start, because it produces no compared
result — each answer's distance from the stored states, refused past `STATE_BOUND_M`, checks what it shows, and the checks run
where the code changes, D73), and a difference refuses by name; `conformance --instructions` (R10) runs the same
check as information. (Until A29 a `passed-<code12>.json` per labeller code, named by the logic of `LABELLER_MODULES`,
stood in for the check.)

A sentence's words line up row for row with the FIRST `len(words)` rows of its flight's signals (`signal_index` names
the flight): the sentence ends before its landing — the harvest's and the evaluator's condition (`read.landing_passages`:
the threshold plane crossed, interpolated with `final_approach.crossing.bracket_fraction`, within `LandingScreen`'s
1000 m of the centreline capped at half the spacing to a parallel runway — `airport.landing_cross_limit_m`, a MIRROR of
the harvest's `_runway_bracket_cross_limit` — and within its 100 m above the threshold). The landing is the passage the
flight never comes back from; a passage it comes back from must lie in a go-around's low pass (`read.flight_go_arounds`)
or the flight is refused — `read.admit` is the one gate the labeller, the measurements and the figures share. A flight
with go-arounds is read APPROACH BY APPROACH (D26): each go-around row is the row of its climb word, the descent that
reaches it says "no level-off", each approach has its own capture row, "unspecified" and speed words, row 0 says the
first low pass's runway and the runway word that ends a go-around the next approach's; the sentence file keeps each
go-around's row and the row its runway is said again (`go_around_offsets`). A change of speed says its STEPS (D43,
`labeller.speed.run_steps`): each 5 m/s grid value from the word in force to the run's target, at the first row where the
smoothed speed is nearer to it than to the value before, the target at the latest at the run's last row; the executor
flies a speed word at a_max (`speed_accel_max_mps2`) and "unspecified" at its own pace a_U (`executor.speed`). A flight's `typecode` is its OWN ICAO type
(`source["resolved_typecode"]`) or null; the default `TSConfig` keeps flights without aircraft dynamics (C31). **Since
artefact v6 (2026-10-02, the user) every row is on the UTC clock's even seconds** (`data.series.on_utc_steps`); a
sentence is put on a coarser row interval Δ (2, 4, 8 s, D25) by `labeller.interval.on_interval` on the UTC multiples of Δ,
never stored: each 2 s word on the NEAREST Δ row, a tie on the later (D45), a heading word moved across a runway word in
the frame where it is heard (D46: the class nearest its absolute track under the new course; no refusal). A spec is the vocabulary's format, not the data's: `instruction_spec --spec-from <artefact>`
(`artefact.keep_spec`) keeps another artefact's spec byte for byte, and `spec_from.json` says so.

**The faults of an observed track** (A40, D111, 2026-10-05; `data_pipe/labeller/faults.py`): `track_faults(signals)` marks the points
of a flight's stored track no aircraft flies — a 2 s step more than `JUMP_RATIO` (3) times the median of the up to
`AROUND_STEPS` (5) steps on each side (a jump), less than a third of it (a held position), a turn over `REVERSAL_DEG`
(120°) between two consecutive moves (a reversal) — and `faulty_flights(artefact, split)` gives a split's marked flights
by their place in the signals. Read when the artefact is read; the artefact is not changed. On A34's artefact at Δ = 4 s:
train 498 of 40,530 closed-loop sentences marked (469 landed), select 177 of 6,199 (157 landed); held positions are most
of them. Stage B's selection `landed` leaves them out (prior D111, B11).

**2026-10-12 (the user: one landing judgement, the evaluation package's)**: `candidates.json` is
`ts-instruction-candidates-v5` — each candidate also carries ``evaluation``, the evaluation's assessment context of its runway
end (`trajectory_data_process.harvest.assessment_context.assessment_for_runway`, built by the first runner from the same harvest `Runway` as the
candidate), which the judge's landing verdict reads (C33). The vertical path stays: the judge's decision-altitude check
(a record), the prior's inputs, the procedure masks and the Training view read it.

### C31 · every flight is kept by its aircraft; a flight is dropped only where dynamics are used

2026-09-24 (user decisions: "去掉 all 的 A320 回退", then "ts 用2 按需丢弃"). The retired `all` filter flew every
type without dynamics as an A320; it is gone. `build_series` keeps every flight: one whose type has no dynamics (the
performance index excludes it, or nothing models it, or its identity is unresolved) is kept as a scenario WITHOUT
dynamics — no aircraft, mass NaN — and counted in `BuildReport.without_dynamics` (`selected_typecodes` and
`without_dynamics` count BUILT series only). Everything that needs dynamics asks `scenario.dynamics(purpose)`, which
raises `NoAircraftDynamics` naming the purpose. The executor (`autopilot/`) flies only the flights with dynamics:
`replay.group_of` counts a flight without them ("no aircraft dynamics"), and its `STAND_IN` group is the performance
index's substitutes only. `signals.json` records `aircraft_filter: "all-flights"`, the name of this one way. (The
filters `modelled`, for the archived control output, and `openap-direct` were deleted on 2026-11-15 with no live
constructor.)

Size (the 2026-09-24 census of the eligible roster, before the build's own skips): train 50,693 flights,
of which 46,260 (91.3 %) have dynamics and 36,294 (71.6 %) are OpenAP-direct; 4,433 have none (3,821
excluded by the index, 612 unresolved identity). Val 10,635 / 9,668 / 7,574. Test sealed.

### C32 · the two-tier line splits by operating day, dealt once and committed; test days are sealed

2026-09-24 (`docs/learning/ts_transformer/two_tier/prior_design.zh.md` §3.3). `data_pipe/scenes/day_split.py`: an operating day is the UTC date
9 h earlier (`OPERATIONAL_DAY_SHIFT`, the overnight traffic minimum); a flight's day is its LANDING day (the one time
both the arrivals and the tracks roster carry; 20 of 72,247 eligible arrivals enter and land on different days).
The days are dealt by COUNT over sha256(seed:day): round-half-up 15 % test, 15 % val, 1/7 of the rest `select`
(the internal model-selection set), the remainder train — 14 / 14 / 9 / 53 of the 90 days, seed 1337. A count deal
depends on the whole list (7 more days move a development day into test, 16 a test day out), so it is made ONCE and
committed: `data_pipe/scenes/day_split_20260924.json` (`pinned_day_split`); `instruction_signals` refuses a harvest whose days
differ — extending the split is a decision that keeps these test days sealed, never a re-deal. `DaySplit.from_dict`
re-deals the recorded list and refuses a mismatch; `split_of` refuses a day not in the list; `development_split`
refuses a test day by name (`SealedDay`). Sealed means: no test-day flight's track is opened, labelled, counted in the
landing context (`prior.scene.context_landings`) or put in a scene. The per-flight split (`data.splits`) stays the
other ts models'; a cross-model comparison uses the flights both hold out (1,458: on a test day AND in the flight
split's test).

**The test days opened (the user, 2026-11-07: "现在做 base 和 基线都读" — the paper's comparison of the base and the
baselines is read on the test days).** Only a TEST artefact holds them: `instruction_signals --open-test <source>`
writes the test days' flights alone beside their development artefact, ``signals.json`` carrying ``test_opening``
(`artefact.TEST_OPENING`: the source's directory name), the source's harvest (each airport's eligible set), build
configuration and candidates (refused otherwise; no `--limit`; the candidates.json copied from the source byte for
byte, and the harvest's candidates today may differ from it only in the label of the runway width's source,
`instruction_signals.SOURCE_LABEL`, which TD29 renamed on 2026-11-04 with every width the same — the user, 2026-11-07;
the difference is recorded in ``test_opening.candidates``), the spec kept by `instruction_spec --spec-from <source>`,
the closed loop read under the source's correction rule and executor parameters; `instruction_labels` and
`instruction_closed_loop` read it as any artefact (its splits: `artefact.artefact_splits`), sealed in their readouts
(`SEALED_READINGS` holds test). A development artefact still refuses a test-day flight on write and read; a test artefact
refuses every other split. Its code checks (labeller, executor, closed loop) read its source's reference
(`artefact.reference_artefact`), refused once a kept file (`KEPT_FROM_SOURCE`: spec, measurements, candidates) is not
the source's bytes. A model is read on the test days once a reader (`labeller.test_reads`: a claim in
``<source>.test_reads/``, shared by every test artefact of the source, spent when the readout is written; never a
smoke): `prior_free_generation --split test`
(the base model only), `baseline_evaluate` from that readout (its checkpoint's artefact is the test artefact's source).
Nothing is chosen on the test days. The baselines read the test split only of a test artefact (`baselines.tracks`
mirrors the key).

**A held-out airport's test artefact** (outline D296, the user 2026-11-09: KAUS all test): `instruction_signals
--open-test <source> --held-out KAUS` builds, beside the source and under its build configuration, a test artefact of
every eligible arrival of the airport's harvest in `trajectory_data_process/outputs/harvest-heldout/` (never the live
root), refused unless the harvest's operating days are the airport's committed deal (`data_pipe/scenes/held_out_split.py`,
D158: 33/32/32 days, seed 1337). ``test_opening.held_out`` holds the airport, the harvest root (relative to the
repository) and the deal. On write and read every flight must be of that airport and land on a day of the deal
(`artefact._require_days`); its day split is its source's, it keeps the source's spec and measurements byte for byte
(`HELD_OUT_KEPT`) and has its own candidates (the configuration and CIFP of every artefact); its flights are rebuilt
from its own root (`labeller.flights.rebuild_series` via `artefact.recorded_harvest_root`). Its code checks read the
source's reference, as every test artefact's. Its test reads go to the airport's own ledger,
``<source>.<airport>.test_reads/``: a model is read once on the test days and once on the held-out airport.

### C33 · the executor spec: written once, opened for executor code that flies its reference tracks within the bounds

2026-09-24 (`simulation/executor/spec.py`, `autopilot/replay.py`), **changed 2026-10-01 (the user): the executor is checked by what
it flies, not by its source**, **and since A29 (D73, 2026-10-04) every time it is opened** (until 2026-11-16: **Since 2026-11-16 (the user: a check of the code runs where the code is checked, not in every run) these checks run only in the tests (`tests/test_formal_conformance.py`, on the formal artefacts), by `learning/run_ts.py conformance` and at a campaign's start (`campaign_train`; `prior_campaign`, `prior_holdout`, `prior_sizes` once a process); every other runner opens the spec with `replay.open_spec` / `closed_loop.open_closed_loop` and records no `checks`.**); v5 (`ts-executor-spec-v9`,
vocabulary §5, §7.2 #3, §12.1 A4–A6, A19, A20, A29: one word clock — a sentence said on its own rows, D57 — a level word
flown at T + E MSL, D58 — and no digest of code, D73); v6 (`ts-executor-spec-v10`, A32): the start rule among the
parameters (`start_rule`, D77: the start state's velocity from the observed rows at or before its row, `flights.start_state`;
the user's choice from A33, only a rule of `FORMAL_START_RULES` is written or opened), the flight ended where the judge
ends it (`simulation/executor/ends.py`, D79), the bank's limits from the first cycle (D84), the dynamics' chart at the airport
reference (D81); the reference tracks (`ts-executor-conformance-reference-v6`) hold up to 10 train flights an airport
with a labelled go-around besides the 50, and the check flies a fourth way, ``moved`` (every candidate's vertical path
changed and the chart moved: the same states, commands, limits and end cycles, the behaviour check of D81 that
replaced the scan of names in `tests/test_architecture.py`; its states horizontally within their own bound,
`MOVED_HORIZONTAL_BOUND_M` 1e-4 m, the user's choice in A33: moving the chart's origin sideways changes the rounding by up
to 2.2e-6 m on real flights, every discrete value the same; vertically within 1e-6 m as every way). An executor spec is a directory
written once (`spec.json` + `measurements.json`, an existing file refuses): the parameters under their own sha
(`ExecutorParams`: cycle, roll rate, τ_γ, γ̇_max factor, timeout factor — every value from the vocabulary, the
procedure standards or a fixed choice, nothing from data; the decision-altitude check has none, D38), the vocabulary spec
sha it was measured against, and `source` (the git state and the labeller check's count, information). Beside it,
`conformance/` (`autopilot/conformance.py`, runner `conformance --executor`, R42): the REFERENCE TRACKS — 50 labelled train
flights an airport (the replay's draw, seed 1337, own dynamics) flown on their labelled words by the code that measured
the spec in the run that writes it, every cycle and every verdict, with each flight's input digest (a digest of DATA: the
inputs the flight is flown from). `replay.open_executor` refuses a spec of another schema or vocabulary, then runs the
labeller's check (C30) and the executor's (`conformance.require_conforming_executor`, ~27 s on a formal spec): the
reference flown again in EVERY way the executor flies (single-aircraft batch, multi-aircraft batch with staggered starts,
the single-flight executor), states ≤ 1e-6 m horizontally and vertically, other floats ≤ 1e-6, every limit, mode, done
cycle, outcome and word verdict equal — a difference refuses by name, the largest differences are printed for the run's
log; `replay.open_spec` opens it without, for the check itself and for the backend (A43: it checks each answer instead). **A code change whose tracks stay within the bounds opens
everything with nothing run beforehand, and no spec, training or readout is redone; one that leaves them needs a new
spec.** No passed record, no digest of code (until A29 a `passed-<code12>.json` named by the logic of every `autopilot/`
module stood in for the check), no clean-checkout rule for a check; `conformance --executor` runs it as information.

**2026-10-12 (the user: one landing judgement, the evaluation package's)**: the outcomes `unstable_at_minimums`,
`crossed_too_high` and `crossed_off_runway` are deleted. The decision-altitude check (D38, `judge.decision_check`) stays,
unchanged, as a record on every approach crossing (`decision`, beside `evaluation`); it decides no outcome (the user,
2026-10-12).
Where a flight ends is unchanged (`simulation/executor/ends.py`: an approach crossing of R, another runway, ground contact, a
dynamics failure, the time limit). At an approach crossing the judge asks the evaluation (`landing_judge.landing_verdict`:
`judge.metrics.evaluate_record` on the flown state at the interpolated crossing, against the candidate's assessment
context, the flown airframe's type for the speed gate) and names the outcome `landed` (pass) or `landing_failed` (fail, with
the gates failed). The input digests of the reference tracks include the assessment contexts. A spec written before
cannot be opened by this code: its reference outcomes carry the old names.

### C36 · loss of separation is judged by `simulation/traffic_scene/separation.py` under ONE reading: JO 7110.65BB's instrument rules as written

2026-09-27 (multi-aircraft design §3.2; readout `two_tier/readouts/2026-09-27_parallel_runway_separation.md`); one reading
since 2026-11-01 (the user; post-training D262: the `VISUAL` reading, `_turned_in`, `READINGS`,
`runway_schedule.FAA_VISUAL_INTERCEPT_MAX_DEG` and `faa_separation(visual_parallels=)` are deleted). `losses(traffic,
separation)` / `judged_pairs` judge every pair at one instant; `next_behind` / `wake_at_threshold` (TBL 5-5-2 at the
leader's threshold). No visual approach clearance (7-4-4 c) and no visual separation (7-2-1) is assumed: parallels at
least 2,500 ft apart keep the diagonal once both are established on dependent ones (none on independent ones, 5-9-7),
and two aircraft established on finals of other directions keep 3 NM or 1,000 ft (3-10-4 not modelled). A close pair
(< 2,500 ft) is one runway. Stage C and D's checks, event, reward and left-out windows read it (`traffic_windows.judge`), and so
does the optimizer's traffic loop (`traffic_scene.separation.step_losses` through `optimization/traffic/rules.py`; records `optimization-traffic-v6`,
`-block-v6`, `-joint-v2`, catalog `traffic-scenario-catalog-v3`). "Established" is one definition too (`simulation/traffic_scene/final.py`
`established`, the two-tier scene's `traffic_windows/established.py`): inside the final, or on the course beyond the FAF to 10 NM
within half the LPV cone's half-width (post-training D279, 2026-11-07; the optimizer's records and the comparison
builder's mirrors moved to v6 / joint v2 with it, the user's permission 2026-11-07). `Traffic` holds its contract: along, signed track − course (in
[−180, 180]) and signed distance right of the centreline are finite exactly when a runway is in force; an established
aircraft has a runway. `Separation.right_nm` (from `parallel_relations`) carries each parallel centreline's signed
offset, both orders. The package does not reach `instructions` (architecture test): the caller measures capture, clock
position and the angles.

### C38 · the closed-loop sentences: flown by an executor spec, corrected toward the observed path, checked by what they read

2026-10-04 (`learning/ts_transformer/autopilot/closed_loop.py`, `data_pipe/labeller/artefact.py` `write_closed_loop` / `load_closed_loop` /
`closed_loop_sentences(artefact, split, Δ, spec)` — since A22 (D61) the public reader; since A32 (D82) each sentence a
`ClosedLoopSentence` of two parts: `rows` (`SentenceRows`: its first row, words, correction marks, all its states on the
2 s rows, `STATE_COLUMNS`, with the Δ rows marked — what a model may read) and `withheld` (`Withheld`: the landed runway
and its index and the landing time from the signals' records, the capture row, go-around rows and stratum from the
sentence file, the outcome, `timed_out`, e_y, e_h, the matched and observed rows and the rows without a correction —
never an input) — runner
`instruction_closed_loop` R50; design §4.9, D32–D34, D42, D44–D46). `<artefact>/closed_loop/` is written once, from a clean checkout (it records the commit); row intervals are added later beside the stored ones, never over one, once the code reads the stored reference as it was read and draws the same flights (R50; `additions.json` records each addition's intervals, time and commit; the user 2026-12-06),
with an executor spec (C33): for each split and each row interval given (D25), `<split>_<Δ>s.npz`
(`ts-instruction-closed-loop-v7` since A31, D74; v8 since A32: the observed rows' velocity by the spec's start rule, D77,
the track in [0°, 360°), the flight ended where the judge ends it, D79, e_y from the path's segments, D83; refused unless
every field is there and its spec sha is the artefact's): each flown
flight's words from its first predicted step (Δ row 16 s / Δ; row 0 says every column), which words the reading added
(`correction`), its states on the data's 2 s rows from its first row to its last said row, its Δ rows marked
(`on_interval`, D51, since A15; v3 stored the Δ rows only), observed before the first predicted step, flown from it — a
flown row between two Δ rows the executor's state at the end of its cycle there (airport-frame e/n, MSL height, track,
ground speed, vertical rate); the replay check compares every 2 s row, its errors against the observed path (`lateral_m` right positive,
`vertical_m`, NaN past the end of the observed path), the rows where §4.9 makes no heading / angle correction
(`uncorrectable`, D34), the last 2 s row of the open-loop reading whose words each row has said (`observed_row`) and the
matched point's observed time there (`matched_row`, 2 s rows), whether each flight was done at its time limit (`timed_out`), its
outcome by name (`outcome`, D74: the judge's, `judge.outcome_of`, on what the reading's executor flew to its end — the same
as the replay's and the start's for that sentence; later rows decide it, so it is for readouts and selection, never an
input) and the executor parameters' sha it was flown with; `summary.json` counts the flights without a sentence by reason (not flown by `replay.group_of`,
refused on the row interval, refused by the closed loop — the grammar read at the flown height), the sentences by outcome (`outcomes`, D74), the correction words per
column, the D34 readings (since A15 also `outside_the_tolerance`: per column the correctable rows, those outside Y / H —
the share is D34's third reading — and of those the rows after which no correction TOWARD the path is in force
(`without_a_correction_toward_the_path`, `corrector.outside_rows`, read from the stored sentence and its open-loop
reading: the heading word in force on the path's side of the observed word's track, the angle class steeper when too
high): the rule of D50 that §14.6 checks; since A16 an overshoot — the error changing its sign beyond the tolerance —
takes the opposite correction in its own row (D53); since 2026-10-12 the corrections read the errors ahead (below), so
a row outside the tolerance whose error closes fast gets none and the count is a record, not zero by construction), the rows past the end and the lateness of the observed heading words. The reading says each
observed word at the PLACE where the observed aircraft heard it, not at its time (D42): the words of the 2 s open-loop
reading (not the Δ grid), each said at the first Δ row whose matched observed time is less than Δ/2 before the word's
2 s time (D45: the nearest row; of several, each column's last word), so the words wait while the flown aircraft is
behind (a tie goes to the later row, as on the Δ grid, A14); the first predicted step says the words in force before Δ/2
after its observed time. A heading word is said in the frame
where it is heard (D46), when the observed word in force or the correction changes and its track differs from the one the
executor holds; a change of runway alone says none. Past the end of the observed path (D44) e_y is measured against the
last segment's line, there is no e_h, no correction is said (one in force ends: Claude's reading) and the rows count as
rows without correction. The flight runs until
the executor is done or reaches the replay's time limit (`replay.time_limits_s`: the remaining observed time from the
sentence's first row × 1.5, plus 900 s a go-around), so a sentence has the flown rows and its replay the same limit. It adds one-class heading
corrections beyond the lateral tolerance in force and one-class angle corrections beyond the vertical tolerance in
force under a descent class (while "no level-off" is in force `closed_loop_final_lateral_m`, Y_final — the user,
2026-10-12: half of Y — and `closed_loop_final_vertical_m`, H_final; elsewhere `closed_loop_lateral_m`, 30 m, and
`closed_loop_vertical_m`, 15 m — one definition each, `corrector.lateral_tolerance_m` and
`corrector.vertical_tolerance_m`, which the corrections, the rule of D50 and the readings of D34 read at each row,
D66), ending under half of it, at a sign change or at a new observed word. The corrections read each error AHEAD at
the rate it changes now (the user's choice, 2026-10-12; `ObservedPath.rates`, from the flown track, ground speed and
vertical rate): a correction starts on e + ė (Δ/2 + L) and ends on e + ė (Δ/2 + L/2), L the column's lead
(`heading_lead_s`, `angle_lead_s`) — a word said now has its full effect L later, the next row comes Δ later, and a
turn back over L moves the aircraft half as far; at ė = 0 these are the errors now;
the correction rule's four settings (2026-10-31, the user's relabel arms; `corrector.CorrectionRule`, each default the
rule above): no opposite correction on an overshoot (`overshoot_flip`), the lateral start read from the track the
executor holds (`start_rate`), a longer lateral lead (`lateral_lead_extra_s`), an end within a share of the tolerance
(`end_within`); the summary and the reference record it as `correction_rule`, `check` reads the reference by it, and one
written before it reads as the default rule (`instruction_closed_loop --no-overshoot-flip --start-rate --lateral-lead-extra-s
--end-within`);
a level hold is the executor's capture of the level in force (Claude's reading). `conformance/` holds a reference sample
(train, seed 1337, 10 flights an airport, every row interval written), written with the sentences; **Since 2026-11-16 (the user: a check of the code runs where the code is checked, not in every run) these checks run only in the tests (`tests/test_formal_conformance.py`, on the formal artefacts), by `learning/run_ts.py conformance` and at a campaign's start (`campaign_train`; `prior_campaign`, `prior_holdout`, `prior_sizes` once a process); every other runner opens the spec with `replay.open_spec` / `closed_loop.open_closed_loop` and records no `checks`.** Until then every process that
reads closed-loop sentences or flies them again first calls `require_conforming_closed_loop(artefact, executor_dir)` (D69,
D73): it opens the spec (the labeller's and the executor's checks) and reads the reference again — the same words, flags
and refusals and states within 1e-6 m (16.5 s on a formal artefact) — refusing by name, and returns what
`replay.open_executor` returns; no passed record (until A29 one per code, named by a digest of the executor's and the
labeller's logic). So `executor_replay --closed-loop`, which refuses sentences of
other executor parameters, flies each from its first predicted step on the time clock and requires each flight to fly its
stored states again.

**The start of a closed loop** (vocabulary §6 item 5, D67, §12.1 A26; `autopilot/start.py`, 2026-10-04): `start(instructions,
split, Δ, sentences, executor_dir, most_go_arounds=…)` takes closed-loop sentences as `closed_loop_sentences` gives them and
the executor spec's DIRECTORY (since A28, D71: it opens the spec itself with `replay.open_executor` — the spec's vocabulary
against the artefact's, the labeller and executor conformance — so no caller handles executor parameters; the words are the
artefact's) and returns a `Loop` at each flight's first predicted step — the flight rebuilt and compared with its stored signals
(`flights.rebuild_series`), its aircraft and approach speed by the replay's rule, its time limit (`start.time_limit_s`: the
observed time left from the first predicted step to the end of its labelled sentence × the timeout factor) and 900 s for
each go-around up to the most given. `Loop.step(words [B, 5])` flies one Δ row and gives the states of the 2 s rows
flown (`STATE_COLUMNS`) and the flights done; the most go-arounds sets only the time limit's reserve (the bound is the speaker's
grammar mask, `speaker.go_around_bound`; the loop flies the words it is given); `Loop.outcome(f)` is `judge.outcome_of` on what the executor recorded. `Loop.halt(flights)`
holds flights (held where they are, their recorded command repeating, hearing no words, never becoming done); `Loop.copy(flights)` (A38, D97 (2)) is a loop
of copies of chosen flights, repeats permitted, with everything the loop holds of them (`Executor.take`, `Spoken.take`, the
grammar's words in force, the go-arounds, the time limits, which stay hidden, D90): flown on with the same words, a copy
flies what its original flies and gets its outcome. A flight's states do not depend on the other flights of its loop
(D97 (3)): measured on A34's artefact (train, Δ = 4 s, CPU) the batch's composition changes nothing, its size (a flight
alone against chunks of 2048) moves states by <= 7.9e-10 m; the tests hold words, done and outcome exact and states within
`STATE_BOUND_M` (the user, 2026-10-05). `start_moved(…, moves)` (A38, D97 (4)) starts each flight from a moved
start: the flight checked against its stored signals unmoved, then its observed rows to the first predicted step turned
about the airport reference, raised, and stretched about the first predicted step by the speed scale (positions and
heights: the path angle kept) (`Move`, `moved_signals`); the start rule gives the state from the moved rows (so the
speed follows the frame's ground scale at the moved rows, D87), the moved rows come back, the time limit is the
flight's own (the user, 2026-10-05); `NO_MOVE` is `start` bit for bit. The closed-loop reading
builds its `Loop` from the same pieces, so its sentences said through `start` give back their stored states and the
replay's outcome (`tests/test_start.py`). The artefact's formats do not change.

**2026-10-12**: `ts-instruction-closed-loop-v9` — the outcomes are the judge's of C33 (2026-10-12): `landed` /
`landing_failed` for an approach crossing, by the evaluation's verdict.

**2026-10-13**: `ts-instruction-closed-loop-v10` — on the final, while "no level-off" is in force and the observed
heading word in force says the course of the runway in force, e_y (and the stored `lateral_m`) is the distance from that
runway's extended centreline, and the heading corrections aim there (vocabulary D201; `Corrector.lateral_reference`,
`centreline_error`).

**2026-10-14**: `ts-instruction-closed-loop-v11` — on the final (the condition of v10), e_h (and the stored
`vertical_m`) is the flown height above that runway's published glidepath, and the angle corrections aim there; the
centreline and the glidepath go on past the end of the observed path, so on the final the corrections go on to the
threshold and `vertical_m` is a number there (vocabulary D203; `Corrector.final_runway`, `final_errors`). Off the final,
past the end, v10's rule (D44).

### C39 · the position-only baselines read positions and nothing fitted

2026-11-06 (`baselines/`; the user: "把输入改成单纯的position输入（之前有速度 而速度是拟合的 泄漏了数据）"). The one-tier
state path's input channels carry `edot, ndot, udot` (C1). They come from `flight_scenarios.state_samples_from_track`:
a least-squares velocity over a window CENTRED on each sample (`DEFAULT_WINDOW_S` = 15 s, so ±7.5 s). At the anchor row
that velocity already reads up to 7.5 s of positions after the anchor: the input sees the future. The instruction
artefact's `track_deg`, `ground_speed_mps` and `vertical_rate_mps` come from the same fit.

The baselines (PatchTST, iTransformer, MAIFormer) therefore read three variates only: `e_m`, `n_m`, `altitude_m` of the
artefact's signals (`baselines.config.VARIATES`; airport frame, MSL). `baselines/tracks.load_tracks` loads only those and
`offsets`, `time_s`; the fitted arrays are never decompressed (`tests/test_baselines.py::
test_load_tracks_reads_positions_only` stores them as NaN). A window's history ends at the anchor row and holds no later
row (`test_history_ends_at_the_anchor_and_reads_no_later_row`). The rows themselves are the artefact's: the 2 s UTC
grid is a linear interpolation of the ADS-B reports, so the anchor row's position is interpolated between the reports
around it (at most one report interval, ~1 s, after it) — the position AT the anchor time, not a later state.

Who is in a scene depends on the past only (the review of 2026-11-06, S1). A MEMBER of the scene at τ is a flight with
`history_rows` rows up to τ; MAIFormer attends to every member. A member is SCORED (the loss) only when it also has
`future_rows` rows after τ. Asking for a whole future to be a member would tell MAIFormer that a neighbour still flies
16 s later — for example that the aircraft ahead goes around rather than lands
(`test_who_is_in_a_scene_depends_on_the_past_only`). The neighbours are the artefact's eligible arrivals only; departures
and other traffic are absent.

Rolled (2026-11-06, the user: "肯定要滚动预测到入口"): a baseline is evaluated as the two-tier model is, never by an
error of its own. From the flights, starts and time limits of a two-tier free-generation readout, the 9 observed rows up
to the first predicted step (the prior's 16 s observation) are the first history; each step predicts 8 rows (16 s) and
the next history is the last 9 rows, predicted rows among them (`baselines/rollout.py`). The other aircraft of
MAIFormer's scene are the recorded traffic: at each step's τ the members by the rule above, their observed rows to τ.
The rolled positions become executor states (velocity by central differences, a coordinated level turn's load factor,
the scenario's mass) and the judge reads them with the executor's events, R the landed runway, G false, the landing the
evaluation's verdict with the speed a ground speed plus the METAR headwind (`data_pipe/track_judge.py`, R85).

The relative frame (2026-11-06, the user: "要用相对坐标，尽量和two-tier2对齐 但是不要搞得太复杂 不要引入runway";
`baselines/frame.py`). No model reads an absolute horizontal position, as the prior reads none (prior D5). The inputs are
east and north less an origin: a single-aircraft model's own last observed row, MAIFormer's one origin for the scene (the
mean of its members' last observed rows, so the aircraft keep their places relative to each other); the height is the
observed height MSL. The outputs are each aircraft's displacements from its own last observed row in all three variates.
Every value is in km (`POSITION_SCALE_M`, the prior's scale of a distance, D204), one scale for the three, so the loss
weighs a metre the same in every direction. No runway and no airport value is read. The checkpoint
(`ts-baseline-checkpoint-v3`) stores the frame and a checkpoint of another frame is refused. Why: in the airport frame
with a z-score of the train rows (v2), MAIFormer's select loss rose in every epoch from the first (`maiformer_v24_20261106`:
6.4e-4 at epoch 0 to 9.0e-3 at epoch 10, train loss falling; constant velocity scores 4.7e-4, holding the last position
4.9e-3, in that run's units); the same model in the relative frame (a scratch run, translation only) read 2.0e-4 and
1.7e-4 in its first two epochs. A rolled flight moves with its scene (`test_a_rolled_flight_moves_with_its_scene`).

Separation (2026-11-06, the user: "对于多机模型，评估里也加上对separation的评估"). Each rolled flight is judged against the
recorded traffic as stage C judges a commanded aircraft: at each Δ step after the start, before the row the outcome is read
at, the one judge (`traffic_windows.judge.traffic`, `commanded_loss`, C36) on the rolled aircraft (R the landed runway, G false,
never the leader over its threshold) and the other flights of its airport and split (`traffic_windows.scene.scenes_of`: observed
rows, R and G from their labelled sentences); the first loss it answers for is the flight's event
(`track_judge.separation_loss`). Every model is judged so, MAIFormer with the single-aircraft models beside it. The
recorded traffic does not react. The strict IFR reading finds losses on recorded flights too: 18 of 300 select flights'
observed tracks, judged by the same function (2026-11-06, a scratch check).

Data: the two-tier experiments' own (the user, 2026-11-06): the artefact's labelled flights only
(`labeller.artefact.labelled_flights`; v24 train 44,303 of 44,703, select 6,827 of 6,913), as targets and as
neighbours; the artefact's day split (C32). Training reads train and select; `baseline_evaluate` on the val readout reads val
once (the line's sealed reading); a test-day flight is refused (`SealedDay`).

### C40 · a measurement reads distances on the ground, never the airport frame's chart metres

2026-11-08 (the user: step 1 of `docs/apps/evaluation/2026-11-08_exact_distances_in_evaluation.zh.md`, the measurements only;
the same day its §10: no tangent-plane approximation). The airport frame is an equirectangular chart,
`e = (λ − λ0)·a·cos φ0`, `n = (φ − φ0)·a` (`a` the WGS84 semi-major axis): an exact, invertible representation, but its
metre is not a ground metre. At the five airports (30.0–38.7°) a north–south chart distance is 0.28–0.42 % longer than
the ground distance and an east–west one 0.08–0.13 % shorter, and a direction turns by up to 0.13° (a runway on a 045°
course). The executor and the channels convert velocities with the exact factors (`chart_velocity_factors`), so flown
tracks are right; a distance read as `hypot(Δe, Δn)` is not.

Every measurement therefore reads geodetic positions (`geometry/ground.py`, `chart_geodetic`) and measures each quantity
where it applies, on no common plane: a 3D distance between the WGS84 earth-centred positions (`distance_3d_m`, exact); a
horizontal distance on the ellipsoid, the chord at height 0 (`horizontal_distance_m`: d³/(24R²) short of the geodesic,
8 mm at 20 km; within 1 cm of pyproj's geodesic up to 20 km); a height difference as heights subtracted; horizontal
components in the local frame at their point (`east_north_m`, `local_enu_rotation`). The three distances are each exact,
so `3D² = horizontal² + height²` does not hold exactly. A horizontal distance is on the ellipsoid, not at the aircraft's
height (the §9 step read it there, `H/R` longer: 0.05 % at 3,000 m). The height MSL stands for the ellipsoidal height
(`N/R`, 5·10⁻⁶ of a 3D distance, nothing of a horizontal one). Readers: `geometry/metrics.common_physical_time_flight_metrics`
(required `frame`; along / cross in the local frame at the truth point, the truth's direction from the gradient of its
earth-centred positions there; the baselines' and stage A's records' ADE / FDE), `geometry/geometric_metrics` (geodetic
rows `geodetic_rows`; the arc, chamfer and Fréchet on the ellipsoid, nearest points by the chord; the heading reversals
in the local frame of each step), `geometry/arc_length_geometry` (the arc on the ellipsoid, linear interpolation in
latitude, longitude and height), `campaign/track_end.py` (arc ADE / FDE and `h2min_*` geodetic, R88 v5). Only the gate's
components (`track_end.at_threshold`, `chart_on_ground`) stay on the plane tangent at the gate runway's threshold: the end
is near the threshold and the gate is defined there. Tests: `tests/test_ground.py` (against pyproj's geodesic and the
repository's other ECEF function; the chart's and the tangent plane's errors locked; a purely along-track offset has no
cross-track error at 0°, 35.9° and 60°). The functions are numpy, so they live in `ts_transformer/geometry/`, not in
`geokit` (the plan's §4), which is plain `math` with no dependency; step 2, whose readers (`traffic_scene`,
`final_approach`) cannot import `ts_transformer`, decides where its copy goes.

NOT changed (step 2, the user's decision): every judgement inside the closed loop reads the chart —
`simulation/traffic_scene/separation.py` (3 NM: up to 23 m lenient north–south at KMSY, 7 m strict east–west),
`simulation/traffic_scene/final.relative_to_threshold` (established, inside the final: up to 41 m off the course at 10 NM against
a half-scale ±323–377 m), `simulation/final_approach/frame.py` (the evaluation's landing judgement, exact enough at the threshold).

### C41 · the recorded-traffic artefact (`ts-recorded-traffic-v1`) belongs to ONE instruction artefact and keeps its day split

2026-11-20 (the user: departures and every other track near the airport are recorded aircraft of the traffic windows;
design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`, S4). `labeller/recorded_traffic.py` writes and reads
the departures and the `other` tracks (rosters `trajectory_data_process.harvest.recorded_kinds`, TD31) as the scenes
replay them: positions in the airport frame and MSL heights on the 2 s rows on even UTC seconds inside each slice
(linear interpolation of the altitude filter's view; HAE→MSL once, `flight_scenarios.datum.recorded_to_msl`: a
departure by its runway's offset, `other` by the airport's), keys `trajectory_data_process.identity.recorded_key` (never an
arrival `flight_key`). A track's day is the operating day (UTC − 9 h) of its first row: a departure's lift-off, an
`other` slice's ring entry — but a rostered arrival kept as `other` takes its landing day (the arrival's own rule, so a
test-day landing is sealed whatever its entry; `labeller.recorded_traffic.day_time_utc`); it is dealt to the split of that day in the instruction artefact's day split. A test day
is refused on write and on read (`SealedDay`, as C32); a test artefact's split holds only its own days (`test_opening`,
a held-out deal by `HeldOutSplit`). The record binds the instruction artefact by the SHA-256 of its `signals.json`; a
reader with another artefact, a split the record does not hold, or an airport its scenes do not hold is refused by
name. The runner (R104) refuses rosters written against other arrival rosters than the artefact's `sources`; it
leaves out an `other` slice of one of the artefact's own arrivals (`artefact_arrival`, counted) and keeps an arrival the
arrival roster lists but the artefact does not hold (refused or not labelled) as `other` traffic; any other slice of
an artefact flight is refused by name. Tests: `tests/test_recorded_traffic.py`.

### C42 · the traffic features `post-edges-v3`: each other aircraft's kind, its time since lift-off, the runway relation and the judge's own separation

2026-11-23 (the user: the v1 features read only arrivals, their separation only on the final and the same runway).
`post/edges.py` (`EDGES_SCHEMA = "post-edges-v2"`, 20 features `TOKEN_FEATURES`; design `prior.md`, "Traffic
features"): per other aircraft its place (front, left, height), its kind one-hot (`recorded.KINDS`: arrival, departure,
other; `AircraftAt.kind`, a departure and only a departure with its departure runway, refused by name otherwise), the
relation of my runway in force and its runway (an arrival's in force, a departure's departure runway; none for `other`),
and four separation numbers read from the judge itself (`separation.judged_pair` under the window's judge contract, on
the step's `separation.Traffic` scene): the horizontal measure the rule compares and its minimum, the height difference
and 1,000 ft where the rule counts heights; a pair the contract leaves alone, or whose measure is infinite (no release),
reads the pair's distance and no minimum. A pair is judged as `(min, max)`, as the judge does, so a row's tokens are the
same alone (`tokens`, `each_tokens`) and in the window (`window_tokens`; it reads the pairs the judge judged after the
row before, `_Tick.judged`, when it judged that scene). The threshold rules (J13–J15) are not features, and no time
minimum (the judge has none). A checkpoint's traffic identity carries the schema (`TrafficConfig.to_dict`), so a v1
round is refused as a start unless `--start-traffic new` (R65) takes its prior alone with new zero-output modules
(`traffic_attention.load_prior`). The reference `<census>/conformance/edges_v2.npz` (`post-edges-reference-v2`) stores
the steps' aircraft with their kinds, departure runways, lift-off times, established flags and releases and the judge
contract, and is rebuilt by `judge.traffic_of`. Tests: `tests/test_post_edges.py`.

2026-11-24 `post-edges-v3` (21 features; the user: a departure enters the scene 10 min before its roll start, contract
`ifr-departures-v3`, recorded-traffic design S12): + `since_liftoff`, a departure's time since its estimated lift-off
(`AircraftAt.since_liftoff_s`, the judge's own) / `LIFTOFF_SCALE_S` = 600 s, at most 1, negative before its lift-off;
0 for any other aircraft. A v2 round starts a v3 campaign only with `--start-traffic new`.
