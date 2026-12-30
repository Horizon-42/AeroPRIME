# CLAUDE.md

AeroPRIME: 4D approach trajectory prediction (position + time) for multi-aircraft terminal airspace, with a terrain and
procedure digital twin. A React/TypeScript/CesiumJS viewer, a Python data and modelling pipeline, two C++ modules.

- **Overview, data, scripts**: `README.md`. **Commands**: skill `pipeline-commands`. **Data formats**:
  `docs/architecture-overview.md`. **Environment**: `docs/environment.md`.
- **Branches**: `main` is the version of the paper and does not move; `dev` is the development. New work starts from
  `dev`, on its own branch in its own worktree, and the user merges it.
- **Layout**: `simulation/` the shared environment; `data_pipe/` data processing; `learning/` the learned model
  (`ts_transformer`, `run_ts.py`); `optimization/` the optimizer (one package, imported from the root, never a path
  entry: its `traffic` would hide the library); `apps/` the viewer, its backend, evaluation and publishing. A package
  keeps its own name (`import evaluation`); the lanes are listed once, in `import_roots.py`.
  **`./py -m <package>`** runs a module with this checkout's lanes, never `python -m` from the root.
- **Data in `data/`, products in `outputs/<lane>/`**, both git-ignored; `data_roots.py` is the one definition of their
  places. A path recorded at an old place is read through its rename table; stored files are never rewritten.
- Each subsystem has its own `CLAUDE.md`: read it before changing that tree. It is an index, one line a fact ending in
  an ID; the full text is in the subsystem's reference document under `docs/`.

## Keep the repository light

- **git holds the history, the tree holds the present.** Retired code, tests and documents are deleted, never moved to
  an archive directory.
- A document states the current design only: no change log, no "earlier we tried", no dated readouts or handovers.
- Working notes and handovers go to `notes/` (git-ignored, never published). So do host names, addresses and
  personal paths, which never enter a tracked file.
- No data, model or run output in git; no file over 1 MB without the user's word.
- This repository is public: no token, no `.env`, nothing from a private exchange.

## Environment

- Python 3.12, built by `./setup_env.sh`: the conda env `aeroviz`, or `.venv` without conda. The scripts find it by
  content (`scripts/lib/activate_env.sh` probes `import casadi`); `AEROVIZ_CONDA_ENV` pins one.
- Always `conda activate`; never run the env's `python` directly (a CXXABI clash returns).
- Each worktree needs its own two C++ builds and links to `data/` and `outputs/`.
- A campaign runs from a detached worktree at the merged commit, never from the main checkout.

## Domain context

- **TMA** — Terminal Maneuvering Area, the controlled airspace around airports.
- **OCS** — Obstacle Clearance Surface, the PANS-OPS / TERPS geometry of terrain clearance on approach.
- **4D trajectory** — position (lon, lat, alt) + time. **CTA** — Controlled Time of Arrival at a fix.

## Coding conventions

- **Clear contracts over scattered guards.** Give a parameter a sensible default or make it required; validate once at
  the boundary; otherwise fail loudly. Fix the root cause upstream, not the consumer.
- **No silent approximation or cap**: an approximation is an explicit option with a notice; bounded coverage is stated.
- **Single source of truth** for constants, conversions and course math; a mirror only where an import is impossible,
  commented as one. A fixture never restates a schema literal.
- **A bound that can never bind is deleted.**
- **No compatibility code**: no `.get(key, default)` fallback, no schema-version branch. A reader takes every field from
  the record and refuses by name one written before the field existed; `add_record_fields` adds it explicitly. A default
  is the newest design. A schema that an experiment writes is settled before the experiment runs.
- **`get(key, DEFAULT)` returns `None` for a key present with a null value.**
- Results of different code may be compared once a behaviour check on fixed inputs shows that the code behaves the same.
- A test that only checks a refactor is run during the refactor and deleted with it.
- SI units everywhere in code and records.

## Code review

- One independent review for each change before its commit; the author never reviews their own code. A small change (one
  constant, one name, tests only, about 30 lines in one place) needs none.
- The scope is the diff. S1: a leak, a split violation, a second read of val or test, a reported number moved beyond its
  tolerance: fix. S2: a latent leak, a boundary that does not refuse, a decided rule without a test, an unmeasured
  effect: fix when cheap, else an open item. S3: style, or a difference within a stated bound: fix when it is a few
  lines. "Rare" or "within a bound" carries its count on a run, or the reason the path
  cannot be reached; an uncounted effect is S2, and a broken user rule is never S3. An S3 that changes results is
  recorded with its count as an open item. Code for an input that cannot occur is deleted or refuses it by name.
- A second round only for the lines that fixed an S1 or S2; never a third.

## Invariants

- **Vertical datum**: observed ADS-B altitude is ellipsoidal (HAE), everything it is judged against is MSL. Converted
  once, at the `flight_scenarios` seam, and back to HAE only for CZML.
- **Flight identity is `flight_key` = `id_runway_icao24_landingTime`**, never `id` alone (a callsign).
- **KAUS is held-out test data**, in `data/harvest-heldout/`: moving it to `data/harvest/` makes it training data.
- **The test days are read once a model**, and only with `--test`.
- **Manifests are the rosters**: loaders follow `tracks/manifest.json` and `arrivals/manifest.json`, never a glob.
- **`tracks/` is never edited**; repairs and slices happen on read. Rebuilding `arrivals/` changes every split: never
  under a running campaign.
- **Assignment asks which runway (relative); evaluation asks how good (absolute).** The harvest never filters on
  approach quality.
- **Every published experiment states its intent** in `docs/learning/ts_transformer/experiments/intents.json`; the
  publisher refuses a campaign without one.
- **casadi symbolic construction is not thread-safe**: an isolated worker process and `CASADI_LOCK`.
- **The backend does not hot-reload**: restart `./start_app.sh` after a change to it.
