# aeroviz_backend — Python HTTP backend

Simulation / dynamics-comparison / Solve endpoints, plus the observed-track service the
frontend reads. Solver internals and defaults live in `optimization/CLAUDE.md`.

- **The backend does NOT hot-reload** — restart `./start_app.sh` after backend
  changes. The launcher is a supervisor: restarts a dead child individually (crash-loop
  protection: >5 deaths within 8 s ⇒ give up); Ctrl-C/SIGTERM kills both subtrees.
- **casadi is not thread-safe**, so casadi-heavy endpoints run in an isolated worker subprocess
  (`isolated_backend.py`) and in-process entry points serialize on `casadi_lock.CASADI_LOCK`.
  `AEROVIZ_ISOLATE_SOLVER=0` disables isolation (to get a native traceback). Full rationale:
  `optimization/CLAUDE.md`.
- **A backend's child ends with it** (`parent_watch.exit_with_parent(backend pid)`, audit B2 2026-11-04): a casadi worker
  and a Solve optimizer job check their parent every 1 s and exit 70 once it is not the backend (SIGKILL/OOM leave no
  orphan). `PR_SET_PDEATHSIG` was rejected on purpose: it fires when the starting THREAD ends — a request thread.
- **One route table a method, one error map** (audit E1, 2026-11-04; `http_server.get_routes`/`post_routes`, `answer_of`):
  a route answers or raises an `http_errors` class — `Refused` 400, `NotFound` 404, `Conflict` 409, `NotReady` 503 (with
  its fields, e.g. a Solve line's `state`); ANY other exception is the backend's own fault, a 500 with `Type: reason` and
  its traceback on stderr (a half-written file, IPOPT, a worker's `KeyError` are never a 400). 400/404 log as `refused`,
  500 as `error`; 409/503 are the page's normal course, not logged. `/health` and the live frame log are deleted.
- **One definition of the backend's paths and names** (audit D4, 2026-11-04): `paths.py` holds `REPO_ROOT` and `AIRPORT_CODE`;
  the data places are `data_roots.py`'s (`PUBLISHED_AIRPORTS_ROOT`, `HARVEST_ROOT`; architecture step 3) — every endpoint whose airport names a path takes it upper case as the page sends it and refuses anything else (never
  normalised; `/trajectories` used to upper-case it). `solve/registry.py` reads `models.json` for the service and the
  worker alike. `solve/optimizer_job.py` keeps its own `REPO_ROOT` and its main imports only stdlib-only modules (`parent_watch`):
  importing `paths` would put the lanes first on its `sys.path` (a test runs the main's imports).
- **No app is built at import** (B1): `make_request_handler(app)` binds it; a spawned worker imports this module as its
  main. `OptimizerJobs` makes its /tmp root at the first job.
- **One casadi worker a runner, no sessions** (audit D2, 2026-11-04): the first run starts it, an idle watchdog
  (`AEROVIZ_WORKER_IDLE_TIMEOUT_S`, default 600) or the backend's stop reclaims it. The page opens no session.
- **Fly flies the executor's C++ plant** (audit F, 2026-11-04; the user 2026-11-20: casadi is only the optimizer's flight
  model): `simulation_backend` steps `executor.airframe_plant` (thrust lag one constant) on the type's openap airframe at its landing mass; commands `{thrustFraction, bankDeg, loadFactor}` boxed by `aerodynamic_model.actuators`,
  thrust capped at `max_thrust_share` where the aircraft is, bank command within τ_φ·15°/s of the actual bank; every field
  required, read before anything changes. The ten offered types and `GET /simulation/aircraft` are `fly_aircraft.py`. The
  comparison (`compare_lag_dynamics`) keeps its runs in `outputs/apps/dynamics_comparison_history/lag_openap/` (older runs untouched).
- **Fly flies in a wind** (the user, 2026-11-20; `simulation_backend.read_wind`): a reset's required `wind` —
  `{kind: none}` (the flight as before), `{kind: uniform, fromDeg, speedMps ≤ 60}` or `{kind: field, airport,
  startUtcS}` (the airport's `wind.field.WindField`, read at the flight's UTC and height; an unknown point refused by
  name). The page's V/ψ/γ are the AIR velocity; the plant's row holds the ground velocity (air + wind, `ground_row` /
  `air_state`), the wind read at each integrator step's start and held over it, as the executor flies it (a wind change between steps keeps the ground velocity and changes the airspeed). The snapshot adds `utcS` and `wind`
  (from, speed, head/crosswind on the heading, ground speed and track). `GET /wind/days`, `GET /wind/profile`
  (`wind_fields.py`): the field's days and its profile at every grid height, 404 an airport without a field.
- **The single-aircraft optimizer is deleted** (audit D1, 2026-11-04: `/optimization/run`, `/optimization/session/*`,
  `optimization_backend.py`, `trajectory_playback.py`): the page never reached it since the Solve view; the Solve
  optimizer (`solve/`) is the one optimizer of the page.
- **The Solve optimizer's outcome is the evaluation's verdict** on each replay (`solve/optimizer_job.landing`; pass →
  `landed`, fail → `landing_failed`), graded as the two-tier answer is (no wind).
- **`GET /trajectories` keeps what it reads** (`observed_trajectories`, 2026-11-04): each window's roster by its manifest's
  (mtime, size), each flight read compact (~17 KB), the last `FLIGHTS_KEPT = 4000`; a changed manifest reads both again.
  KRDU 200 flights 1.6–2.3 s → 0.04 s once read (viewer AV57).
- **`GET /trajectories` finds an airport in the live harvest root, then the held-out one** (`DEFAULT_HARVEST_ROOTS`,
  2026-11-14, the user: KAUS's Evaluate dock was empty since 09-27); an airport in both is refused by name (TD27). Only
  the view reads the held-out root; the training airport lists read the live root alone.
- **`GET /trajectories`'s `full` window (the Evaluation view) serves only the flights a model can fly** (`_flyable`:
  `flight_scenarios.scenario.airframe_refusal` of the identity resolver's type, 2026-11-14, the user): the published
  observed report holds only those (EV25), so the view's tracks, verdicts and counts are the report's. The `arrival`
  window keeps every flight (a position-only predictor's reference).
- **Every JSON answer is gzip-compressed when the page accepts it** (`_send_json`, level 1; a `RawJson` is sent as its text).
- **`POST /comparison/packets`** `{airport, category, file, ids}` (`comparison_packets.py`): a published comparison CZML's
  document packet + the packets of `ids`, in file order (an id not in the file is not in the answer); names checked (no path
  out of `outputs/published/airports/<ICAO>/comparison/<category>/`), 400 refused by name, 404 not published; the last 8 files
  kept as per-packet JSON text, a changed file read again (viewer AV57).
- **`POST /autopilot/segment`** (the `autopilot_segment/` package, the Training view's live executor; rewritten for stage A
  of the two-tier vocabulary, A23, 2026-10-04): flies one word of a Training flight's CLOSED-LOOP sentence at the row
  interval Δ the view shows (`{clientId, seq, airport, setId, flightKey, rowIntervalS, column, row}`, ``row`` a Δ row) with
  the SINGLE-FLIGHT executor (`simulation/executor/single.py`), set up as the Training export and the formal replay set
  it up (`ts_transformer/experiments/training_flights.py`: from the first predicted step, its time limit and reserve) — to
  the cycle the next word of its column is heard (a heading word a lead later), or, the column's last word, to its outcome,
  judged. The answer (`aeroviz-autopilot-segment-v11`) is the flight every cycle from the word on, the crossing with its
  decision-altitude check when flown to the outcome, and its distance from the set's exported track (`stored`).
  Sets are read from `<airport>/training/index_v5.json` (`labeller.training_files.INDEX_FILE`; never `index.json`); the set's sample names its artefact and
  executor spec, opened with `replay.open_spec`: **the backend runs no conformance check at its start** (D73, A43 — it
  produces no compared result; the checks run in the tests, by `conformance` and at a campaign's start, the user
  2026-11-16 — `check_live` and `set_records` run none either), and checks what it shows by
  what it flies: an answer farther than the executor conformance's bound `STATE_BOUND_M` (1e-6 m) from the set's own
  exported track, or ending at another outcome or end cycle, is refused by name (`ExecutorDiffers`,
  `fly.apart_from_exported`, ONE check for stages A–D, a 500 with its reason). The user 2026-11-14: stage A compared with
  the artefact's stored states within the export's 0.25 m until then — measured as a horizontal distance where the export
  reads each axis, so a kept flight (0.236 m east, 0.230 m north) was refused; the export (D305) alone judges the
  stored states. 400 a bad request, 404 not listed, 409 superseded by a later request of the same page (`clientId` + rising
  `seq`), 500 anything else with its reason. Warmed up at start (`http_server.warm_autopilot`), each set under its own lock, never the request lock: a request waits
  only for the set it needs (the page says "the backend is opening the set" after 2 s). The three endpoints (stage A, prior,
  window) share one scaffold (`request.py`: `Flight` → `backend.serve`, audit B3/D3 2026-11-04): a request finds its flight
  and opens its set BEFORE it takes the request lock — only the flight is one at a time; the parsed samples of the last
  `SAMPLES_KEPT = 2` sets are kept while their index and sample files stand (`ListedSets`, B5). `--training-airports-root`
  points the server at a test stack's own airports tree. `./py -m aeroviz_backend.autopilot_segment.check_live` flies
  every word of a published set against its sample (outline §6 item 6). `./py -m aeroviz_backend.autopilot_segment.set_records --stage A|B|C|D --set-id <set> --out <dir>` flies every
  flight a published set draws whole, by the same setup, checked against the set, and writes them as evaluation records
  for the Evaluate view (the publisher's `--set-records`; the user 2026-11-14: Learning's sets in Evaluate, names one to
  one); since records v2 (2026-11-15) each category's `lost_separation.json` beside them: each record's first loss of
  separation its aircraft answered for, which the Evaluate view draws red from (viewer AV70).

**The wind switch** (the user 2026-11-21): the three live endpoints and `/solve/run` take a required bool `windOn`. Off, an
air-referenced set's segment is flown in its wind to the word and from the word's cycle on in its fields made calm (`WindField.calm`,
`fly.wind_switched`, `single.fly(then=)`; the user 2026-11-22), the rows to the word held to the export's bound, the rest
measured but not refused (`apart_from_exported(compared=False)`); the answer says `wind: {on, comparedWithExport}` and,
under air, its rows in the air (`track.air`). Solve off: the speaker's wind inputs (`AirportWinds.calm`), the masks and
the executor see no wind (`Start.moved(calm_wind=True)`). A ground set or line flies the same either way.

## Solve — the two-tier model or the optimizer on an edited scene (`solve/`, design `docs/apps/frontend/38-solve-view.md`)

One worker process a model line (`solve/models.json`: two campaigns and rounds; the base is the single-control
campaign's), started by `POST /solve/open` (~6 s, 2.7 GB; no labeller or executor check, as the live segments run none — D73, A43, the user 2026-11-04: they were ~29 of 39 s), closed after `AEROVIZ_SOLVE_IDLE_TIMEOUT_S` (1800) idle by a
reaper thread and when the backend stops; a stopped worker reads `failed` and opens again. `GET /solve/lines`,
`/solve/scenes?line=&airport=&span=`, `/solve/scene?line=&anchor=&span=`, `POST /solve/run`: 404 unknown line, 503 not
open (its state), 400 refused by name (every field checked in the worker before the engine), 500 a worker failure. Select
days only; the October line (v19/v24) is not registered: its executor conformance fails since c6c64e1b (design O4).
The optimizer flies the same edited scene: `POST /solve/optimize` reads the page's `settings` first (`solve/optimizer_settings.py`:
collocation `hs`/`trapezoidal`/`rk4`, segments a leg, state substeps or null, IPOPT's cap — every field required, the
library's solve keywords), asks the line for the scene (`Line.optimizer_scene`, worker op `optimizerScene`) and starts a job (`solve/optimizer_job.py`, a process of its own, `nice` 10, one solver thread; ONE at a
time, 409; `GET /solve/optimize/<id>`, `POST .../cancel`; stopping the backend cancels it). The job only calls the
optimizer's library (`traffic.loop`/`block`/`check`): **it reads no roster** (architecture plan step 4.5e, the user
2026-11-14) — the line's worker makes the edited window as the optimizer flies it with the batch's own code
(`traffic.layer_window.optimizer_window`: scenarios fitted on the records' rows, the scene's traffic with R and G, every
candidate's published threshold) and hands it to the job as JSON in `spec.json`; a pinned runway is the aircraft's
scenario's and its record's, so the others are judged against it.
**Every commanded aircraft of an answer carries the attitude Learning draws** (`training_attitude`, one value a point): the
two-tier model's flown rows from the executor's record (`campaign/window_training_export.sentence_payload`), its observed rows from
the observed flight, the optimizer's from its record's actuators (`optimizer_job.drawn_attitude`); `computeS` is the
model's loop only (design §3, SV13).

## The old multi-aircraft endpoints

`GET /traffic/arrivals` (the scene time of a published M1/M2 category) is DELETED with that category's reader (2026-11-20,
architecture review §5, the user). The old Optimize task's multi-aircraft jobs (`traffic_jobs.py`: `/traffic/jobs`,
`/traffic/scenarios`, `--traffic-jobs-root`, `--traffic-outputs-root`) are DELETED (2026-11-03, the user): the Solve view's
optimizer replaces them; their job process and census (`traffic_job.py`, `traffic_scenarios.py`) are archived in
(2026-11-03, not in this repository). The batch (`traffic_optimization.py`) stays.

## Observed tracks have TWO windows — the comparison overlay must use the model one

A stored track's `samples[i][0]` is relative to FIRST RECEPTION (`store.track_record`; absolute
time in `start_time_utc`), but every modeling artifact lives on the ARRIVAL slice, rebased by
`load_arrival_flights` (`t0 = waypoints[0][0]`) so `t = 0` is the 25 km terminal-ring entry — and
`t0` is discarded there. Measured over 300 random KRDU arrivals it is a median **45.1 s**
(p95 123.1, max 526.3). Draw a full-track reference beside a group built on the arrival origin
and the group renders that far early: median **5055 m** apart at group start over the 471 KRDU
05L prediction groups (p95 47.1 km). Undetectable downstream — both start at `t = 0`, both name
the right flight, the schema is satisfied — and it reads as model error, not a publication bug.

Hence `aeroviz_backend.observed_trajectories` takes `window` ∈ `full` (default; Evaluation/Ground Truth;
rostered by `tracks/manifest.json`) | `arrival` (the comparison reference; rostered by
`arrivals/manifest.json`), and the arrival window is built by **`load_arrival_flights` itself** —
the same loader the scenario/optimizer/training paths use, so there is no second slicer to drift
from. The slice is READ-TIME: `tracks/` is never edited and no artifact is written (same rule as
the altitude-outlier repair). `observed-trajectories-v2` echoes `trackWindow` and the frontend
refuses anything but `arrival` for the reference — a v1 backend would ignore the argument and
silently serve full tracks. `anchorTimeS` is still added on top for predictions (that shift is ③
of three origins; this one is ②).

Corollary: the pre-entry segment is *not* missing from the comparison view by accident — it was
never model input, supervision target, or evaluated, and drawing it as white "truth" beside a
forecast invites reading it as something the model failed to produce.
