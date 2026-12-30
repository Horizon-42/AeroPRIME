# AeroPRIME

**4D approach trajectory prediction** (position + time) for multi-aircraft terminal
airspace, with a terrain and procedure digital twin. The repository combines

- a Python **data pipeline** that turns OpenSky ADS-B history into rostered, runway-assigned arrivals;
- a shared **simulation** base (geodesy, aircraft performance, point-mass dynamics, runway geometry, judging);
- the **learned model** (the two-tier model: a prior that issues controller-like instructions and an executor that
  flies them, under separation) and position-only baselines (PatchTST, iTransformer, MAIFormer);
- a CasADi/IPOPT **trajectory optimizer**, the classical baseline;
- **applications**: a React/TypeScript/CesiumJS viewer, its Python backend, and the evaluation reports.

## Branches

- `main`: the version of the paper.
- `dev` (this branch): the newest development. Its instruction vocabulary differs from the paper's, so it refuses the
  paper's labelled data and models; to reproduce the paper, use `main`.

## Architecture

The code is organised as one shared base and three lanes, plus the applications. Each package keeps its own import
name (`import evaluation`, `import geokit`); the lane directories are put on the path by
[`import_roots.py`](import_roots.py).

```
simulation/     the shared environment every lane uses
  geokit/         geodesy and unit constants (single source of every conversion; pip install -e)
  aircraft/       aircraft identity and performance data (OpenAP, ICAO Doc 8643, FAA)
  aerodynamic_model/, dynamics/   point-mass aircraft models
  final_approach/ runway frame, segment fit, runway assignment, threshold event
  judge/          the evaluation's judging core (arrival, thresholds, speed gate, landing judge)
  executor/       the two-tier executor (autopilot: instruction -> thrust, bank, load factor); C++ core
  vocabulary/     the instruction vocabulary; C++ core
  traffic_scene/  the multi-aircraft scene shared by the learned model and the optimizer
data_pipe/      data processing
  trajectory_data_process/  ADS-B download (harvest/), reconstruction, runway assignment
  flight_scenarios/         observed track -> FlightScenario (the data -> modeling seam; HAE -> MSL here)
  labeller/                 instruction labels for the two-tier model's training data
  scenes/, traffic_windows/ the day split and the traffic windows every method flies
  *_downloader/             terrain (USGS TNM, 3DEP LiDAR)
learning/       the learned model
  ts_transformer/           two-tier model (prior/, post/, multi/, autopilot/) and baselines/
  run_ts.py                 the door to every experiment runner
optimization/   the trajectory optimizer (collocation/, traffic/, scenario_solve.py, traffic_optimization.py)
apps/
  frontend/                 CesiumJS viewer
  aeroviz_backend/          simulation / solve / observed-track API for the viewer
  publishing/               the CZML builders
  evaluation/               batch evaluation CLI and HTML report
scripts/        the run scripts of the thesis's experiments (see below)
data/           inputs and the data stage (git-ignored): downloads, harvest*/, flight_scenarios/, airports/
outputs/        products (git-ignored): outputs/{learning,optimization,apps}/, outputs/published/ (what the viewer draws)
docs/           the current documents, mirroring the lanes (docs/<lane>/<package>/)
```

`data_roots.py` is the one definition of the `data/` and `outputs/` layout.

### Data flow

```
OpenSky history DB
  -> trajectory_data_process.harvest      fetch -> reconstruct -> assign (one runway per track)
       tracks/manifest.json               every track, all outcomes (ellipsoidal altitude, HAE)
       ├─> observed evaluation + CZML     -> the viewer
       └─> arrivals/manifest.json         model-ready final arrivals
             ├─> flight_scenarios         initial + target state, aircraft, aero parameters (MSL)
             │     └─> optimization       one solve per flight, or the shared traffic windows
             ├─> labeller -> ts_transformer   two-tier model: pre-train (B), post-train with GRPO (C, D)
             └─> evaluation / judge       pass rates, ADE/FDE, landing verdicts -> reports + comparison CZML
```

Static airport data: ARINC 424 CIFP and FAA charts → `data_pipe/airport_data/preprocess_*.py` → `data/airports/<ICAO>/`
(runways, waypoints, procedures, terrain).

Further reading:
[`docs/architecture-overview.md`](docs/architecture-overview.md) (data formats: CZML, airport.json, evaluation
record), [`docs/learning/ts_transformer/two_tier/design/outline.md`](docs/learning/ts_transformer/two_tier/design/outline.md)
(the two-tier model). Each subsystem has its own `CLAUDE.md` / `README.md` beside its code.
Some documents cite earlier design notes, readouts and archived code; those are not in this repository.

## Data and models

`data/` and `outputs/` are not in git; they are distributed separately from this repository. The table names what they
hold.

| Directory | Holds |
|---|---|
| `models/` | the trained models: base, stage C final (round 45), stage D final (D309 round 7), executor |
| `data/harvest/` | the ADS-B arrival tracks of the five development airports (KMSY, KRDU, KSJC, KSMF, KSTL) |
| `data/harvest-heldout/` | KAUS, the held-out test airport |
| `data/CIFP/`, `data/RNAV_CHARTS/`, `data/airports/` | FAA CIFP, approach charts, airport geometry, procedures, obstacles, a CZML sample |
| `outputs/learning/POOLED/` | the labelled datasets (v24), windows, profiles, the recorded test and validation results |
| `outputs/published/` | the Learning view's samples of KRDU |

### What the snapshot leaves out, and how to make it

- **Val and test results of the models.** The recorded results are in `outputs/` (the thesis's numbers); the read
  ledgers are empty, so each model can be read again:
  `scripts/prior_base_test.sh` (single aircraft, base model), `scripts/prior_final_test.sh` (multi-aircraft, a
  stage D round), `scripts/baseline_test.sh`, `scripts/optimization_test.sh`; each reads the val days, and with
  `--test` the test days. Example: `scripts/prior_final_test.sh models/stage_d_final 7 <out> --test` (a read needs only the checkpoint of the round it reads).
- **The frontend's published sets**: `outputs/published/` holds the Learning view's samples of KRDU only (the default
  airport): the labelling at Δ 2/4/8 s (40 flights), the base model on the select days, the stage C final model (round
  45) and the stage D final model (D309 round 7). The other airports and the Evaluate view show nothing until a set is
  exported.
- **The observed CZML** of every arrival (5.4 GB): `data/airports/<ICAO>/trajectories.czml` holds 200 arrivals of
  each airport (seed 0; `sample.json` beside it says so), drawn by
  `./py -m trajectory_data_process.harvest.czml_sample KAUS KMSY KRDU KSJC KSMF KSTL --per-airport 200`.
- **The frontend's terrain** (`local-terrain/heightmap`, 3.1 GB) and its raw USGS data (15 GB):
  `scripts/download_terrain_sources.sh --rebuild` downloads the data and builds the heightmaps (needs GDAL, PDAL for
  KRDU, Node; USGS adds products over time, so a rebuild can differ from the thesis's).
- The frontend needs a Cesium ion token: copy `apps/frontend/.env.example` to `apps/frontend/.env` and set it.

`models/` holds the trained models (base, stage C final, stage D final, executor) as their own files, shipped with the data snapshot: see `models/README.md`.

## Setup

```bash
./setup_env.sh         # conda env `aeroviz` (Python 3.12) when conda is on PATH, else a venv at .venv
./setup_env.sh --venv  # a venv even when conda is there
```

The script installs `requirements.txt` and `geokit` (editable), builds the two C++ modules (`executor`,
`vocabulary`), runs `npm install` for the frontend when npm is there, and checks the result through the activator the
other scripts use. Without conda, the venv's Python 3.12 comes from pyenv (installed by it when missing) or a
`python3.12` on PATH. A C++17 compiler is needed. Run it again after pulling a change to `requirements.txt` or the C++
sources. For a specific CUDA build of torch, install torch from its index first (see `requirements.txt`).

Every script finds the env through `scripts/lib/activate_env.sh`: the conda env `aeroviz` (or `aviation`) whose
Python can `import casadi`, else the repository's `.venv`; set `AEROVIZ_CONDA_ENV` to pin a conda env. In your own
shell, `conda activate aeroviz` (or `source .venv/bin/activate`) rather than calling the env's `python` directly — a
CXXABI clash between torch and matplotlib returns otherwise under conda on Linux. Details:
[`docs/environment.md`](docs/environment.md).

Run modules with **`./py -m <package>`** from the repository root: it puts this checkout's lanes on the path.

## Key scripts

### Data

```bash
# Download and process one airport's ADS-B arrivals from OpenSky (tracks, arrivals, approach manifests)
./py -m trajectory_data_process.harvest --airport KRDU

# Static airport data for the viewer (runways, procedures, waypoints, charts, terrain)
data_pipe/preprocess_aeroviz_airport.sh KRDU
data_pipe/generate_aeroviz_airport_procedure_data.sh KRDU      # procedures + chart index only

# FAA RNAV(GPS)/RNAV(RNP) approach charts -> data/RNAV_CHARTS/<ICAO>/ (published by the step above)
./py -m airport_data.download_faa_rnav_charts KRDU --cycle 2604 [--dry-run] [--modes RNAV_GPS]

# Preview, then delete, one airport's regenerable outputs (an allow-list; downloads and products are never touched)
python data_pipe/clean_pipeline_data.py --airport KRDU --dry-run
```

`KAUS` is held-out test data and lives in `data/harvest-heldout/`, not the live `data/harvest/`.

### Experiments (`scripts/`)

Every script sources `scripts/lib/defaults.sh` (it activates the env and names the shared inputs). `scripts/lib/` holds
only files that are sourced, never run. The scripts read the
**val days by default**; `--test` reads the test days, **once per model** (a second test read is refused). Formal runs
need a clean tree — run a campaign from a detached worktree at the merged commit.

| Script | What it does |
|---|---|
| `scripts/pretrain.sh <out> [A B C D E]` | Stage B: pre-train the prior (base model) for each size configuration; `choice.json` names the chosen run |
| `scripts/prior_base_test.sh <prior run> <out> [--test]` | Read a base model on single aircraft (1000 flights, 200 per airport) |
| `scripts/post_train.sh C\|D <out> <rounds> <seed> [<start campaign> <start round>]` | Stages C/D: post-train with GRPO (C: one commanded aircraft per window; D: every arrival, under separation). Rerun the same command to resume |
| `scripts/prior_final_test.sh <stage D campaign> <round> <out> [--test]` | Read a final model on multi-aircraft traffic (1500 real + 1500 augmented windows) |
| `scripts/campaign_status.sh [words…]` | A stage D campaign at a glance (`scripts/campaign_status.sh 310`) |
| `scripts/baseline_train.sh <patchtst\|itransformer\|maiformer> <relative\|runway> <out>` | Train a position-only baseline |
| `scripts/baseline_test.sh <checkpoint.pt> <out> [--test]` | Read a baseline: single 1000 flights + multi 1500/1500 windows |
| `JOBS=10 scripts/optimization_test.sh <out> [--test]` | Read the trajectory optimizer on the same flights and windows (resumable) |
| `scripts/optimizer_read_status.sh [<read dir>]` / `optimizer_read_resume.sh` | Watch / resume a detached optimizer read |

The underlying runners are `python learning/run_ts.py <name> --help` (`--list` names them all; it needs the C++
builds) and `python optimization/traffic_optimization.py read --help`.

### Evaluation and publishing

```bash
./py -m evaluation --input <records dir>                  # judge a batch of trajectory records, write the report
python apps/run_all_evaluations.py                        # re-evaluate every airport's observed batch
python apps/publish_ts_experiment_trajectories.py --help  # publish flown records to the viewer's Experiments picker
```

### Viewer, tests

```bash
./start_app.sh                   # backend (port 8765) + Vite frontend, supervised; restart after backend changes
cd apps/frontend && npm run dev  # frontend only
scripts/start_demo_tunnel.sh     # public demo through a Cloudflare quick tunnel (needs the backend running)
./run_all_tests.sh               # every Python suite (two pytest groups in parallel, ~3 min)
```

## Conventions worth knowing

- **Vertical datum**: ADS-B altitude is ellipsoidal (HAE); everything it is judged against is MSL. It is converted once,
  at the `flight_scenarios` seam, and back to HAE only for CZML.
- **Flight identity** is `flight_key = id_runway_icao24_landingTime`; `id` alone is a callsign, not unique.
- **Manifests are the rosters**: loaders follow `tracks/manifest.json` and `arrivals/manifest.json` and never glob.
  The stored `tracks/` are never edited; repairs and slices happen on read.

## Known issue: two colour definitions for the comparison CZML

The comparison CZML bakes a colour into every path packet
(`apps/publishing/comparison_sources.py`: `PREDICTION_COLOR`, `LOOKBACK_COLOR`, …), but the viewer
repaints most paths from its own legend (`apps/frontend/src/utils/trajectoryRenderModel.ts`,
`useComparisonTrajectoryLayer.ts`): the builder bakes predictions purple, the viewer draws each group in its
terminal-verdict colour (green pass, red fail, gray indeterminate). A consumer without the viewer sees the old purple.
Preferred fix: generate the builder's colour table from the same source as the frontend legend (as `geoConstants.json`
is generated from `geokit`), so there is one colour contract.

## License

Code: MIT (`LICENSE`). The vendored PatchTST and iTransformer keep their own licences
(`learning/ts_transformer/backbone/vendor/`). Third-party data and excerpts keep the terms of their sources.
