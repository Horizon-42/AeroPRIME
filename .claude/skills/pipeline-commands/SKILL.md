---
name: pipeline-commands
description: Command reference for the AeroPRIME pipeline — harvest download, CZML render, optimize, ts_transformer pipeline, cleaning regenerable outputs, running all tests, starting the fullstack app. Load before running any of these from the repo root.
---

# Pipeline commands (repo root)

(frontend/Vitest, ts_transformer train/predict/eval) live in that subsystem's `CLAUDE.md`.
Always `conda activate` the thesis env first (root `CLAUDE.md` → Environment).

```bash
# Run scripts (scripts/, inputs in scripts/lib/defaults.sh): the val days by default, --test for the test days (once a model)
scripts/pretrain.sh <out>                                   # stage B, as B22 (prior_holdout A–E)
scripts/prior_base_test.sh <prior run> <out> [--test]       # base model, single aircraft (1000 flights)
scripts/post_train.sh C|D <out> <rounds> <seed> [<start campaign> <start round>]
scripts/prior_final_test.sh <stage D campaign> <round> <out> [--test]   # multi-aircraft (1500 real + 1500 augmented)
scripts/baseline_train.sh <patchtst|itransformer|maiformer> <relative|runway> <out>
scripts/baseline_test.sh <checkpoint.pt> <out> [--test]     # single 1000 + multi 1500/1500
JOBS=10 scripts/optimization_test.sh <out> [--test]         # optimizer single + multi
# Full observed pipeline: download from OpenSky history → manifests → CZML/evaluation
./py -m trajectory_data_process.harvest --airport CYYC

# A new FAA CIFP cycle, extracted whole into data/CIFP/CIFP_<YYMMDD>/ (refuses an existing one); then change
# the one line data_roots.CIFP_ROOT to use it.
./py -m airport_data.download_cifp --cycle 260806

# Render an existing flight-array JSON directly (does not create a harvest).
./py -m publishing.generate_czml --airport CYYC \
    --input path/to/flight_array.json \
    --output data/airports/CYYC/trajectories.czml

# The optimizer reads the shared traffic windows (optimization/CLAUDE.md O13): `read` mode reads a fixed set's list by a recipe (val; a test list only with --test, once),
# `fixed` mode flies a fixed window set (resumable).
./py -m optimization.traffic_optimization read --help

# ts_transformer position-only baselines (PatchTST / iTransformer / MAIFormer; ts C39, R85): train, then val once.
python learning/run_ts.py baseline_train --model maiformer --artefact outputs/learning/POOLED/instruction_language/v24_20261101 --out <dir>
python learning/run_ts.py baseline_evaluate --checkpoint <dir>/checkpoint.pt --split val --out <file>

# Preview the allow-listed regenerable outputs for one airport (frontend comparison/observed CZML, harvest
# arrivals/ + approach/), then clean them. Everything under outputs/, data/flight_scenarios, downloaded tracks,
# mixed experiment comparison trees, static data and archives are never selected.
# WARNING: rebuilding arrivals/ re-rosters every ts split (root CLAUDE.md Open Items).
conda run -n aeroviz python data_pipe/clean_pipeline_data.py --airport KRDU --dry-run
conda run -n aeroviz python data_pipe/clean_pipeline_data.py --airport KRDU

./run_all_tests.sh                   # every Python suite: 3 pytest groups at once, each on xdist workers (~3 min); exit 0 expected
./start_app.sh         # supervisor: frontend + backend
cd apps/frontend && npm run dev         # frontend only — more commands in apps/frontend/CLAUDE.md
```
