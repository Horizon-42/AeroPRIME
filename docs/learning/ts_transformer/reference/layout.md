# ts_transformer reference — layout

Full text behind the index lines of `learning/ts_transformer/CLAUDE.md`, moved here
VERBATIM on 2026-09-16 when that file had grown to 118 KB (1,202 lines) and was loaded into
every ts session. Only the `### <ID>` headings are new, plus two corrected references: L1 pointed at a "Conventions" section that never existed (it is L22), and L22's example imported `ts_transformer.control.envelope`, which is `dynamics.envelope` since the §4.2 layout. Every heading has exactly one
index line in CLAUDE.md that ends in its ID; find one with `grep -n '^### C7 ·' docs/learning/ts_transformer/reference/*.md`.

**Maintenance: when a fact here changes, edit it HERE and keep its index line true; a new fact
gets a new ID here and ONE new line in the index.** Measurements and campaign evidence still
belong in the design documents.

**2026-09-18:** the main line's 2026-09-14…09-17 additions to that CLAUDE.md (the control
contracts, the two-tier axes and traps) were placed here the same way when this branch was
rebased — same rule, new IDs.

## Layout

### L1 · a regular package under `4dTrajectory/`

A regular package under `4dTrajectory/` (`ts_transformer/__init__.py`, `learning/pyproject.toml`);
modules are imported by their qualified names — see the package rule, L22.

### L2 · grouped by plane

**The package is grouped by plane** (2026-09-10, the review's §4.2 layout, done last as pure
moves — every module keeps its name and content, only its directory changed):

| directory | what lives there |
|---|---|
| `data/` | the data plane: `dataset`, `splits`, `data_provenance`, `channels`, `coordinate_frames`, `time_grids`, `anchor_grid` / `anchor_strata`, `lateral_eligibility`, `target_conditioning` / `intent_conditioning`, `synthetic`, `development_cohorts`, `approach_difficulty`, `fixed_dt_supervision`, `batch_contract` |
| `geometry/` | final-approach geometry and the metrics read off a trajectory: `final_approach_geometry`, `arc_length_geometry`, `geometric_metrics`, `metrics`, `flyability`, `physical_criteria`, `terminal_state_loss` |
| `backbone/` | `adapters` (the one interface over the two vendored networks, formerly `models.py`) and `vendor/` |
| `outputs/` | one package per prediction path behind one strategy (§4.2): `state/`, `control/`; the rule guidance `guidance/` (L8); what every rollout shares: `dynamics/`, `constraints/`, `envelope`, `conditioning`; `base`, the lazy registry, `duration_heads` (`closure/` and `plan/` archived 2026-09-18, L19) |
| `training/` | `train`, `validation`, `fixed_anchor_validation`, `objective`, `batching`, `cross_validation`, `training_performance`, `experiment_index` |
| `inference/` | `forecast`, `calibration`, `export`, `evaluation_protocol`, `intent_explainability`, `build_multiflight_capacity_report` |
| `cli/` | one module per subcommand, `common`, and `benchmark_batch` (formerly `batch_benchmark.py`) |
| `experiments/` | the runners, behind `learning/run_ts.py <name>` |
| `instructions/` | the two-tier model's language: vocabulary, signals, envelopes, labeller, artefact (L30) |
| `autopilot/` | the executor that flies the words (L31) |
| `prior/` | the prior that says the words (L32) |
| `manoeuvre/` | the no-token closed loop of two-tier v3 stage A (L29) |
| `approach_clustering/` | the approach-cohort tooling behind `approach-cohorts` |
| top level | `config`, `run_naming`, `io_utils`, `repo_layout`, `__main__` — what every plane reads |

A group's `__init__.py` re-exports nothing: a group is a directory, not a namespace, and
the torch-free boundaries (`data.data_provenance`, `data.splits`, `inference.evaluation_protocol`,
`data.anchor_strata`) survive only because importing one module of a group imports nothing else
of it (`tests/test_import_boundaries.py`).

### L3 · the runners behind `learning/run_ts.py <name>`; `repo_layout.py`

**The experiment runners are `experiments/<name>.py` behind ONE door** (2026-09-10, review §4.5):
`python learning/run_ts.py <name> [args]` at the repository root (`--list` prints the names with their
first docstring line), or `./py -m ts_transformer.experiments <name>` with `4dTrajectory/` on
the path. They used to be 22 `run_ts_*.py` files at the root, each inserting `4dTrajectory/`
into `sys.path` by hand. A runner is a CONSUMER of the package — it may import anything in it,
and nothing in the package imports a runner (`tests/test_architecture.py`; `batch_benchmark`
used to import the pipeline runner for the harvest paths). **`repo_layout.py` is the one
definition of where this repository keeps things** — `REPO_ROOT`, `HARVEST_ROOT`,
`OPT_OUTPUTS_ROOT`, `COMPARISON_AIRPORTS_ROOT`, `TS_SCRIPT`, `discover_k_airports` /
`arrival_manifest_path` — read by the CLI, the benchmark and the runners (`experiments/support.py`
re-exports them and holds the runners' own `series_digest`; `parse_airports` is `cli.common`'s).
The pipeline's `HARVEST_ROOT` / `OPT_OUTPUTS_ROOT` are module globals on purpose: the tests
point them at a fixture harvest with `monkeypatch`.

### L9 · `controller.PlanGuidance` — the one plan hook; the hold is at most ~3 s (ARCHIVED 2026-11-04)

**Live, moved**: lifted to `outputs/guidance/` on 2026-09-18 (`route`, `controller`, `timing`, `skeleton`); read `outputs/plan/guidance/` and `outputs/plan/` below as `outputs/guidance/`. `fly_plans` went to the archive with the plan head.

`controller.PlanGuidance` is the one `CommandHook` that flies it on the lagged rollout: an
L1 look-ahead tracker with the route's curvature fed forward (bank), the height profile to
the capture height and the glidepath (load factor), the corridor barrier composed on the
final BEFORE the thrust is priced (the floor and the drag read the load factor actually
flown), then the speed schedule — `V_mid` held, a 0.5 m/s² deceleration to `V_final`, a
ground-speed law converted to the airspeed the dynamics carry — through the speed floor's
own thrust inversion, every command inside `flyability`'s envelope; the thrust clamped at
idle is counted beside the thrust over the maximum (`hook_plan_thrust_idle_steps`: a
deceleration the airframe's drag cannot fly). `outputs/plan/forecast.py`'s `fly_plans` is
the batch entry point (the shape `forecast_control_batch` has; a plan's capture height is
clamped into the glidepath window at the join and the clamp counted). **The hold is at
most ~3 s** (`n_segments_for`, one segment count per batch, so a shorter flight's hold is
shorter — `planHoldS` on the record says which): at 7 s the tracker oscillated ±300 m on
the final.

### L20 · measurement code is code; `docs/` holds documents

**Measurement code is CODE.** Reusable logic goes in the package with tests
(`outputs/control/basis_fit.py`, `geometry/geometric_metrics.py`, `approach_difficulty.strata_masks`);
a runnable experiment goes in `experiments/<name>.py` behind `python learning/run_ts.py <name>`;
**`docs/` holds documents** — no `.py` under it (`tests/test_architecture.py::test_docs_holds_no_python`). The
thirteen `docs/*.py` scripts that predated this rule were moved on 2026-09-26: the readouts still worth running
became runners (`score_control_arms`, `compare_control_arms_paired`, `compare_control_arms_stratified`,
`compare_frame_arms`, `compare_constraint_arms`, `specific_force_teacher_distribution`, `trace_architecture`). `tests/conftest.py` already puts the package's PARENT on `sys.path`,
so a new test file needs no path preamble.

### L21 · `tests/` one file per topic, `tests/support.py`

**`tests/` is one file per topic, and `tests/support.py` holds what more than one file
shares** (2026-09-10, review §4.6): `test_ts_transformer.py` — 5,855 lines, 203 tests — is 23
single-topic files (`test_windows`, `test_anchor_policies`, `test_validation_replay`,
`test_control_objective`, `test_end_to_end`, …), each carrying only the helpers it uses.
`support.py` has the fixtures that were copied byte for byte across files —
`fake_data_provenance(*airports)`, `dynamics_context(batch, cta_s=None)`,
`terminal_contexts()` — imported as `from ts_transformer.tests.support import …` (`tests/`
is a namespace package under the package). A `_config` / `_series` recipe with its own
defaults stays in its file: two helpers with the same name and different defaults are two
helpers, not one copied.

**2026-10-04: the one-tier prediction fixtures have their own module, `tests/support_prediction.py`**
(`support.py` keeps the two-tier line's: instruction artefacts, executor, closed loop). It holds the helpers that were
byte-identical in several files (`series` ×14, `series_for` ×4, `control_config` ×3, `identity_normalizer` ×3) and the
ones another test file imported (`quantile_config`, `latent_config`, `given_cta_config`, the ETA-calibration cohort and
runner stubs): a test module imported by a test module is loaded twice under `--import-mode=importlib`. A test file
imports them under the name it always used (`series as _series`), so no call site changed; a test file never imports
another test file. The two-tier files that still do (`test_closed_loop`, `test_autopilot`, `test_instruction_*`,
`test_executor_*`, `test_training_export`) are being edited on the development line and were left for the end of that work.

### L22 · `ts_transformer` is a package; every import is qualified

**`ts_transformer` is a PACKAGE (2026-09-09, review §4.1), and every import is qualified:**
`from ts_transformer.config import TSConfig`, `import flight_series.channels as ch`,
`from dynamics.envelope import …`. What goes on `sys.path` is `4dTrajectory/`
(the package's parent — `__main__.py`, `tests/conftest.py` and every runner do it; `pip
install -e 4dTrajectory` makes it unnecessary, like `geokit`), NEVER `ts_transformer/`
itself: with the directory on the path the flat names resolve again and load a SECOND copy
of every module beside the qualified one — its own `TSConfig`, its own registries — and
every identity check between the two fails silently. `tests/test_architecture.py` refuses
both a flat import and a bootstrap that inserts the package directory.

### L24 · import direction

**Direction**: the loop, the replay, the export and the CLI import `outputs/`, never the
reverse. Only a path's STRATEGY SEAM (`strategy`, `forecast`, `supervision`, `loss` /
`loss/objective`) reaches the spine's shared modules (`objective`, `forecast`, `models`,
`dataset`); the path's inner modules (heads, dynamics, constraints, the loss terms) may
import `dataset` (`Normalizer` and the window types are data-plane values they genuinely
consume) but not `objective`/`forecast`/`models`, and nothing under `outputs/` imports
`train`/`validation`/`batching`/`export`/`cli`. `dataset` imports the registry (`outputs`)
and nothing under it, and the registry and `outputs/base.py` import no spine module at
runtime — that is the whole reason the strategies can import `dataset`, `forecast` and
`objective` back without a cycle. `data/batch_contract.py` holds
`unpack_batch`/`model_forward`/`anchor_state` and the `LossComponents` contract so a loss
module can read a batch and return an objective without importing `objective`, which imports
it. `tests/test_architecture.py` enforces all of it.

`outputs/control/__init__.py` re-exports nothing on purpose — flattening forty names into
one namespace would restore the undifferentiated listing the package exists to remove.

### L25 · every CLI flag is named after its `TSConfig` field

**Every CLI flag is named after the `TSConfig` field it sets** (`--dt-s`,
`--control-rollout-integrator-dt-s`, `--control-state-supervision-clock`, …; fifteen were
renamed on 2026-09-07). `cli/common.CLI_CONFIG_FIELDS` is therefore a list of field names,
asserted against `fields(TSConfig)` at import; `tests/test_architecture.py` checks both
remaining directions — each listed field has a flag spelled as itself, and every parser dest
is either a listed field or one of the frozen `NON_CONFIG_DESTS` (so DELETING a name from
the list fails instead of leaving its flag silently ignored). **Every parser passes
`allow_abbrev=False`**: without it argparse accepts any unambiguous prefix and four of the
renamed flags kept working under their old spellings. Exceptions, all recorded where they
occur — on train: `batch_size` (its flag also takes `"auto"`), `use_norm`/`revin` (one
`--instance-norm`), `control_recipe_name` (resolved against `--config-overrides` first). Predict's config comes
from the CHECKPOINT; since 2026-11-04 it overrides none of it (its command-hook overrides, `PREDICT_CONFIG_FLAGS`,
are archived with the control path, the thesis repository). Predict refuses
repeated `--data` with `--airport` exactly as train does
(`cli/common.refuse_airport_override_for_pooled_data`, review C-19).

### L26 · run and category naming; never rename on-disk directories

**Run and category naming**: `run_naming.py` is the single source for one grammar —
`output · backbone · dynamics · loss · meta` — rendered from the run's serialized config by
every surface that names a trained run. A default change deliberately shifts old runs' names.
**Every `TSConfig` field is in a naming list or excused by name in
`run_naming.KNOWN_UNNAMED_FIELDS`**, asserted at import in both directions (review C-3: five
CLI-settable fields named nothing, so two runs differing only in `--validation-common-grid-points`
shared a name and a slug; it names the run now, `grid-points=`, and no stored run moves).
**The three identity-bearing fields that were unnamed are named since 2026-09-09 (decided):**
`lr_plateau_patience` / `lr_plateau_factor` (`lr-patience=` / `lr-factor=`; the named recipes
pin both, so a recipe run is unchanged) and `random_train_anchor_min_future_s`
(`anchor-min-future=`). Measured before landing it: 146 of the 219 stored runs' display names
and slugs moved (75 gain a spelled token, 71 only move their folded `+N more` count and slug
hash), 0 changed loadability, and 132 published frontend categories carried the old label:
109 publisher-managed ones (`apps/publish_ts_experiment_trajectories.py --refresh-labels-only`,
run once per publication root) and 23 hand-published `ts_*` ones — labels only; no CZML, records, keys or directories
move. Only `device` and the never-set backbone knobs stay excused.
**On-disk run/category directories are historical record — never rename them.** Grammar,
fallbacks and the relabel tooling.

### L27 · `run_parameter_rows` and `experiment.intent`

**The grammar has a structured form, `run_parameter_rows(config)`** (2026-09-12) —
`{section, name, value[, field]}` rows: `Model` (output, backbone, dynamics, loss design, horizon,
seed — always), `Loss edits vs <base>` (every edit from `loss_design_parts`' base: the NAME hashes
a long loss design, the rows never do), then every non-default META field, recipe-frozen ones
included, under `SETTING_SECTIONS` — asserted at import to place every META field but `seed`
exactly once, so **a new META field needs a section** or the import fails. `loss_design_name` is
rendered from `loss_design_parts`; the split was measured name-preserving on all 513 stored
configs. The publisher stamps the rows as `experiment.parameters` and **`experiment.intent` from
`docs/learning/ts_transformer/experiments/intents.json`**: `campaigns[<picker group>]` title + intent,
`campaigns[<training campaign>].runs[<run id>]`, optional `variants[<run>@<variant id>]` (an
anytime bin's group is its RECORD campaign, its run intent still the training campaign's). **No
campaign entry ⇒ the publication is blocked** before any predict/CZML work; a run's own line is optional and absent
by default (the user, 2026-11-15: an intent a campaign, never one line a round); `--refresh-labels-only
--output-root <root>` restamps a published root (metadata only, all-or-nothing on intents).

### L30 · `instructions/`: the second layer's language, below every model

2026-09-23; v4 since 2026-10-03 (`docs/learning/ts_transformer/two_tier/design/vocabulary.md` §3, §4). The instruction vocabulary (`spec`, `words`:
five columns, "go-around" in the runway column), the grammar (the rules of vocabulary §3.7 written ONCE, in C++ since 2026-11-02 — `cpp/`, the
module `_masks_cpp`, D266 — `check_row` for `apply`, which the labeller checks every row with, and `column_mask`, a
speaker's mask of a column given the later columns' permitted words, D62; `grammar.py` is their Python face), the per-step signals in the airport frame (`signals`, `airport`: each
candidate's `VerticalPath` and `published_glidepath_height_m`, D61), the envelopes (`envelope`, the one implementation the labeller and the executor's judge share), the piecewise
fit, the labeller (`labeller/`: `records`, `lateral`, `vertical`, `speed`, `go_around`, `sentence`, `interval` — a
sentence on a coarser row interval — and `read`), the labeller's conformance (`conformance`, C30), the measurements
(`measure`), the artefact (`artefact`, the closed-loop file format included, C38), the readout and the eye-check
figures. Torch-free; inside the package it imports only `data.channels`, `data.coordinate_frames`, `scenes.day_split` and
`io_utils` (outside it: `final_approach`, `flight_scenarios`, `aerodynamic_model.common`, `geokit`, numpy)
(`tests/test_architecture.py::test_the_instructions_package_sits_below_the_models`), and only the runners, the
executor (`autopilot/`, L31) and the prior (`prior/`, L32) consume it
(`test_only_the_runners_the_executor_and_the_prior_reach_the_instructions_package`). The
closed-loop reading flies the executor, so it lives in `learning/ts_transformer/autopilot/closed_loop.py`; its file format stays here, torch-free,
for a reader that must not import the executor (the prior, stage B). The frontend's Training files (`display`,
`training_files`) are archived with instruction-v3; stage D rebuilds them.

### L31 · `autopilot/`: the executor, flying the words through the shared dynamics

2026-09-24; v4 since 2026-10-03 (`docs/learning/ts_transformer/two_tier/design/vocabulary.md` §5). `frame` (the dynamics' geodetic rows read the way
the words read a flight — airport frame, compass track, geometric MSL height; a positive bank turns LEFT), `sentence` (the
word in force per column per control cycle, the runway in force R and the go-around state G; a word takes effect when it
is said; a sentence said on its own rows, D57), `flights` (a labelled flight rebuilt from the recorded manifest with `build_series`, refused
unless it reproduces the stored signals row for row; its physical context is
`outputs.dynamics.context.rollout_context` at the row it is flown from), `plant` (the settings of one cycle of the
point-mass scaled-chart dynamics with the actuators' lag, P8; C++ since 2026-11-02), `inverse` (wanted rates → bank, load factor, thrust; limits in the
design's order, each recorded), `lateral` / `vertical` / `speed` (the three laws: no capture, no landing aim, no
glidepath floor; "go-around" changes no target, a climb under G at the thrust-limited angle within 1.885°–3°),
`params` (the executor's parameters and the constraints on them), `executor` (the cycle loop, `fly`; a multi-aircraft batch
by `start_cycle`), `single` (the single flight in plain floats, mirroring the batch operation for operation), `judge` (the
outcomes and their order, the decision-altitude check with the evaluation's bounds — each candidate's published TCH,
glidepath angle and DA from `candidates.json`, D61 — the words), `replay` (who is flown — own dynamics or a
stand-in's; a flight without aircraft dynamics is counted, never flown, C31 — drawing, a sentence on a row interval,
flying and reading a batch), `conformance` (the spec's reference tracks and their check, C33), `closed_loop` (the
labeller's closed-loop reading and its conformance, C38) and `spec` (`ts-executor-spec-v8`, C33). It may import the data
plane (`data.dataset`), the shared dynamics and geometry, and `instructions/`; never `training`, `experiments`, `cli`,
`backbone`, `inference`, `manoeuvre`, `outputs.control`, `outputs.guidance`, `outputs.state`
(`tests/test_architecture.py::test_the_executor_flies_through_the_shared_dynamics_only`); only the runners consume it
(`test_only_the_runners_reach_the_executor_for_now`).

**Since 2026-11-02 the executor's computation is C++** (`simulation/executor/cpp/`, module `_executor_cpp`; the user 2026-11-02:
"引入进来。包括前端，也用cpp版"): one per-flight core `Flight` (a transcription of the former plain-float `single.py`,
operation by operation, `-ffp-contract=off`), two interfaces — `Batch` (`executor.Executor` is its Python face, torch
tensors on the host in and out; `Loop.step` flies a Δ row in one call, `fly_row`) and `Single` (`single.SingleExecutor`, the
backend's live segments). `plant`, `inverse`, `lateral`, `vertical` and `speed` keep their design docstrings and the
constants the generated header reads (`gen_cpp_constants`), plus `Runways` and `approach_speeds`; the torch laws and the
plain-float `single.py` are deleted (the latter archived with the airframe measurement that flew its airframe variants,
the thesis repository). The executor lives in the host's memory: stage D's `--executor-device` is gone. The
`.so` is built per worktree (`simulation/executor/cpp/README.md`); v31's reference flies within 2.4e-8 m in every way.

### L32 · `prior/`: the prior, saying the words

**Archived 2026-10-03 with instruction-v3** (the thesis repository, vocabulary §12.1 A0): this entry is the
record of that package; stage B rebuilds `prior/` from design §6 (§14.3).

2026-09-24 (`docs/learning/ts_transformer/two_tier/prior_design.zh.md`, `docs/learning/ts_transformer/two_tier/post_training_design.zh.md`). Stage 5 of the two-tier
framework: `data` (the sentence artefact as training data, one flight at a time, only what is known before each step),
`scene` (scenes and the airport's landing context, sealed test days left out), `model` (causal attention over steps,
attention between the aircraft of one step, the six column heads in order, the runway column a pointer over the
candidates), `train` (teacher forcing; `RewardTuner` for the landing reward), `generate` (the `Speaker`: column order,
`vocabulary.grammar` as the decode mask), `readout`, `landing_reward`, `procedure` (the glidepath lower edge, torch-free)
and `augment` (augmented starts, post-training stage 2, not adopted, kept). Inside the package it reads only the
instruction language, the day split and `data.runway_context` — never the executor, a prediction-path model, the training
plane or a runner (`tests/test_architecture.py::test_the_prior_reads_only_the_instruction_language`); only the runners
consume it (`test_only_the_runners_reach_the_prior_for_now`), and they are what joins it to the executor. Its checkpoint
contract is C34.

### L33 · `campaign/`: the code the runners of the two tiers share

2026-11-04 (code review 2026-11-03 §6.1). The layers of the two tiers do not import each other where they meet: the
instruction language, the executor and the prior are three packages, and the post-training (`post/`) and the
multi-aircraft control (`multi/`) do not import the executor. What joins them was in `experiments/` beside the runners,
eight modules without a `main`, which the runners imported as libraries (L3 says nothing in the package imports a
runner; the rule could not see them because they were in `experiments/` too). `campaign/` is that layer: above
`instructions/`, `autopilot/`, `prior/`, `post/` and `multi/`, below `experiments/`. Its modules: `speaking_loop` (the
step of a speaker's closed loop, prior §7 item 7; was `prior_speaking_loop`), `window_loop` (stage C's window loop; was
`post_window_loop`), `grpo_round` (one round's samples by GRPO; was `post_branches`), `round_loop` (the round of a
post-training campaign: its stage, its speaking in one process, its checkpoint, its start and resume; was
`post_campaign`; its steps apart since code review §6.2: `round_settings` the constants, settings and inputs,
`round_draw` the draw, `round_speak` a batch spoken and its record, `round_pass` the training pass, `round_readout` the
selection readout), `speaker_workers` (the round's speakers
in worker processes; was `post_speakers`), `memory_measure` (one update's memory, `pass_memory`, out of the runner
`post_profile`), and the Training view's `training_flights` and `training_attitude`, which the backend's live executor
imports too. Stage D's parts (M2, out of the runner `multi_train`, now `campaign_train --stage D`): `multi_settings` (the formats,
`MultiSettings`, the rules a record's settings are read by), `multi_draw` (the windows of a round), `multi_readout` (the
selection readout), `multi_process` (the workers sized from the profile, the process options) and `multi_round`
(`stage_d`, the speaking of a batch, the model of a round, the start and identities, the command line a campaign and its
profile share); none imports a later one in that order but `multi_round`, which joins them. A stage's runners may import
its own campaign modules (`campaign.multi_*` for stage D's, `STAGE_C_CAMPAIGN` for stage C's), never another stage's. The readouts' shared parts (M3a): `ceiling` (the ceiling readout of stage C and D, `readout` taking a stage's parts), `host_clock` (the device's wait and the host of a timing). 2026-11-06 (R87): one runner each for stages C and D, `campaign_train --stage C|D`, `campaign_ceiling` and `campaign_validation` (the stage by the campaign's format), their shared command line `arguments`; the diagnoses and `campaign/diagnose.py` archived (the thesis repository; the seal is `io_utils.seal`). Stage B's and the Training exports' (M3b): `free_generation` (the prior's free generation, its stored sentences and draw), `prior_choice` (§5's choice and `CAMPAIGN_SCHEMA`, read by the campaign), `prior_plan` (the campaign's steps, children and hold), `training_sets` (stage A's Training sets) and `prior_training_sets` (stage B's); each runner keeps its `main`. **No runner imports another runner** (`test_no_runner_imports_another_runner`): what two runners share is in the package. `repo_layout.this_checkout` (out of the runner `training_export`) reads a recorded path as this checkout
does. Nothing in `campaign/` imports a runner (`tests/test_architecture.py::
test_the_runners_are_consumers_of_the_package_never_the_reverse`); stage C's rule of imports covers its campaign
modules (`STAGE_C_CAMPAIGN`).

### L34 · `baselines/`: the position-only baselines

2026-11-06. One package for the three baselines of the thesis, beside the two-tier line, on one data and training
contract: `config` (`BaselineConfig`, MAIFormer's sizes and schedule for all three) → `tracks` (positions of one artefact
split, torch-free, C39) → `scenes` (an airport's aircraft at one UTC anchor time with a whole window, torch-free) →
`frame` (the relative frame, C39) → `batches` (padded scenes and an agent mask) → `models` (the vendored PatchTST and iTransformer run on
each agent alone; `maiformer` reads the scene) → `training` (fit, the epoch kept by the select loss, checkpoint) →
`rollout` (a model rolled from a flight's start, the recorded traffic around it). It has no evaluation of its own: the
rolled tracks are judged by `data_pipe/track_judge.py` and recorded by `campaign/baseline_records.py` (the executor's events, the evaluation package,
stage A's record format, stage C's separation judge), which imports no module of `baselines/`; the runner joins them (C39, R85). Its imports
are `baselines.`, `backbone.vendor.`, `labeller.signals` (the schema name) and `io_utils` only — no module of the
one-tier line, whose channels carry the fitted velocity; only the `baseline_*` runners import it
(`tests/test_architecture.py::test_the_baselines_read_only_positions_and_the_vendored_models`,
`test_only_the_baseline_runners_reach_the_baselines`). The one-tier `pipeline` (C1 channels) is left as it was.


### L35 · the one-tier pipeline is archived (2026-11-06)

The user, 2026-11-06 ("就按这个范围归档"), after the position-only baselines (L34, C39) replaced the first PatchTST /
iTransformer baseline, whose C1 inputs carry a fitted velocity. the thesis repository (README there)
holds, unmodified: `__main__.py` and `cli/`, `experiments/pipeline.py`, `training/`, `inference/`, the strategy
registry (`outputs/__init__.py`, `outputs/base.py`), `outputs/{state,control}/`, `outputs/duration_heads.py`,
`backbone/adapters.py`, `data/{dataset,batch_contract,fixed_dt_supervision,anchor_grid,anchor_strata,
development_cohorts}.py`, `geometry/terminal_state_loss.py`, `run_naming.py`, and the root publisher's checkpoint mode
(the whole publisher as it was). What the two-tier line took from it:

- `campaign/executor_records.py`: stage A's `executor_replay` writes its records here — the control-path part of
  `inference/export` (`ExecutorTrack`, `build_record`, `observed_series_metrics`, `write_batch`). The record format did
  not change: the replay of 20 train flights (v25, executor v32) wrote byte-identical files by the old and the new code
  (a check run once, not kept). The one-tier fields an executor flight never sets are still written, null.
- `experiments/instruction_signals.long_enough`: a built flight is kept when it has ``seq_len`` observed rows and one
  supervision row after them — `training.train.usable_series` under the default `TSConfig`; the same flights on 28,597
  KRDU and KSJC train/select flights and on 28 cut series at the boundary (checked once).
- `geometry/arc_length_geometry.py` keeps only the numpy resampler that `geometry/geometric_metrics.py` reads (the
  paper's `docs/paper_materials/results/scripts/arc_metrics.py` reads that module); `data/synthetic.py` stayed (tests of
  live code read it; moved to `tests/support_synthetic.py` 2026-11-20, architecture review §5).
- `apps/publish_ts_experiment_trajectories.py` keeps the executor and generation modes; the split prefix of a label
  (`SPLIT_DISPLAY`, `category_display_label`) moved into it from `run_naming`, the same wording.
- `outputs/__init__.py` is a package docstring: `outputs/` holds the shared dynamics, the envelope and the
  conditioning, which the executor flies.

The L-entries above that describe the spine (L4, L5, L6, L23, L24's path rules, L25's CLI, L26's grammar) are the
archived line's record.


### L36 · `TSConfig` is archived; the settings live where they are read (2026-11-06)

The user, 2026-11-06 ("依次做3 4 5 确保不会影响模型训练", item 4 of the readability review). `config.py` with
`data/{time_grids,intent_conditioning,target_conditioning}.py`, `outputs/conditioning.py` and their tests went to
the thesis repository (README there: a table of where each name went). The live code reads:

- `simulation/executor/plant.py`: the plant's integrator step `INTEGRATOR_DT_S`, the chart units, and
  `require_stable_time_constants` (C16). (`DynamicsSettings`, which named a flight model, a chart and a control contract
  for rollouts that each had one value, was deleted on 2026-11-15 with the control contracts.)
- `data/series_settings.py` `SeriesSettings` (torch-free): what `build_series` reads (`dt_s`, `seq_len`, the fitted
  weights); the defaults are `TSConfig()`'s, and `SeriesSettings.record()` is what a `signals.json` records and
  `labeller/flights.rebuild_series` compares (the `aircraft_filter`, `coordinate_frame` and `reference_velocity_source`
  fields, set by no live constructor, were deleted on 2026-11-15: the record keeps their one value's name). A flight is built
  with `seq_len + 1` rows (`minimum_build_samples`; it was `default_anchor + 2` with the anchor floor 0).
- `data/splits.py`: the flight split's seed and fractions and
  `split_name_for_dataset_id` alone. `published_records.py`: the prediction-output and horizon names the published
  records carry and the frontend mirrors. `data/lead_landings.py`: the lead landing of each arrival.
- `outputs/dynamics/context.py` keeps `rollout_context` only (stage A's attitude export reads it).

Every moved value was checked equal to `config.py`'s before the move. The rules above that name `TSConfig` (C5,
C31's default by need, T18) are the archived line's record, except where this entry restates them.

### P8 · the plant is the point-mass model plus three actuators

The plant the executor flies (C++, `simulation/executor/cpp/src/plant.cpp`; its settings `executor.plant`) integrates the
point-mass force equations, stall handling and WGS84 transport term on the scaled transport chart, with three
first-order actuators (thrust fraction, bank, load factor) — the point-mass model plus the actuators, not a second
flight model. The optimizer's casadi lag plant is the same dynamics on the geodetic state
(`optimization/tests/test_replay_plant.py` holds the two to one track). The torch rollouts it was transcribed from, the
point-mass and the re-anchored backends were deleted on 2026-11-15.

