# aeroviz-4d — React + CesiumJS viewer (and its Python CZML tooling)

Frontend app plus `apps/frontend/python/` (CZML generation, comparison-CZML builder).
The Python tooling here **must not import the modeling tree**; the file that duplicates
modeling logic (`python/flight_identity.py`) is a declared MIRROR — see `data_pipe/flight_scenarios/CLAUDE.md`
before touching it. (The EGM96 mirror `python/vertical_datum.py` had no caller and was deleted on
2026-09-25: the comparison CZML adds each record's own `source.hae_minus_msl_m` back.)

**Gotchas, the colour contract and the CZML split are indexed below**: each line ends in the ID
of its full text in `docs/apps/frontend/35-viewer-reference.md` (moved there verbatim 2026-09-16, with a dated
correction). A new fact gets a new ID there and one line here. Open items (local terrain vs
aircraft CZML ~33 m datum gap, the approach view): repo the open items, "Viewer".

## Commands

```bash
cd apps/frontend
npm install
npm run dev                          # Vite dev server with HMR
npm run backend                      # the Python backend, from here
npm run build                        # tsc + vite production build
npm test                             # Vitest (watch mode)
npx vitest run                       # Single run, no watch
npx vitest run src/utils/__tests__/cameraDial.test.ts  # Single test file
npm run test:coverage                # Coverage report
npm run build:local-terrain          # Airport-local heightmap terrain tiles
npm run build:local-terrain:visual-assets
# Does the picker load what was just published? The frontend's own guards over
# categories.json + every comparison_index.json (names the rejected category and field),
# the referenced CZML/report files, every Training set `training/index_v4.json` lists through the Training reader, and
# — with --server — what the RUNNING dev server answers (a served Training sample is parsed too).
npm run check-publication -- --airport KSMF --server http://localhost:5173   # all airports if no --airport
npm run check-publication -- --airports-root /tmp/export   # another airports directory (not with --server)
npm run typecheck:scripts            # tsc over scripts/ (outside tsconfig.json's `src` include)

# Python side
pip install -r python/requirements.txt
python -m pytest python/tests/test_generate_czml.py -v
python -m pytest python/tests/ --cov=. --cov-report=html
```

## State & component structure

Global state lives in `AppContext` (context + useState, no Redux). Key state: `viewer` (CesiumJS
Viewer instance), `airport` config, `selectedFlightId`, `layers` visibility toggles,
`playbackSpeed`. Components read context via `useApp()`, which spreads EVERY context — so **a value that changes
per mousemove, tile or slider step is its own context with its own hook, never in what `useApp` spreads**: the
Training cursor (`useTrainingCursor`), the local terrain's tile counts (`useAirportLocalTerrainProgress`), the range
ring radius (`useRangeRingRadiusKm`); read them only where they are shown or in a leaf (AV29).

CesiumJS logic is encapsulated in custom hooks:
- `useCesiumViewer` — initializes Viewer, loads airport.json, sets camera
- `useCzmlLoader` — loads CZML data source, syncs Cesium clock
- `useRunwayLayer` / `useTerrainLayer` — data layer management
- `useAirportLocalTerrainLayer` — loads preprocessed `.f32` heightmap tiles via
  `terrain/airportLocalTerrain.ts`; returns `{ status, metadata, provider, error, … }`;
  controlled by the `layers.airportLocalTerrain` toggle

UI components (ControlPanel, HUD, FlightTable) overlay on the Cesium canvas via CSS grid with
`pointer-events: none`.

## Utility modules

- `utils/procedureGeoMath.ts` — the single TS geo/units module (constants imported from generated
  `geoConstants.json`; regenerated from `geokit` — see `simulation/geokit/CLAUDE.md`)
- `src/data/evaluationReport.ts` — `EVALUATION_REPORT_SCHEMA_VERSION` is a declared MUST-match
  mirror of `judge.metrics.REPORT_SCHEMA_VERSION` (fixtures import it, never restate it); the
  reader accepts that version only — every published report is v9 (checked 2026-11-15) (AV1).
- `utils/trajectoryResultSources.ts` → `categoryResultSource` is the ONE classifier splitting
  categories into `optimization | prediction | experiment` — don't re-derive it locally; a campaign's category goes
  where `data/experimentCampaigns` lists its campaign or run (Experiments = Learning's sets only); a test records
  publication's `experiment.flights` is the denominator of its landing / pass / solve rates, the thesis's (AV2).
- **The Evaluate sidebar**: the panel holds controls and colour keys only; the Evaluation card a short head, folded
  groups and an info button of general definitions — no notes block, nothing said twice, no experiment text (AV67).
- **"Thick tracks"** (Evaluate panel): every trajectory 3 px instead of 1 px, its lines rebuilt without a reload
  (`TrackDrawing.setLineWidth`); a wider line is a `PolylineCollection` polyline, slower with many tracks (AV71).
- **Experiments picker = `ExperimentPicker` + `ExperimentDetails`**, reading the publisher-stamped
  `experiment.runName / variantLabel / parameters` — optional, but SHAPE-checked when
  present, so a malformed one empties the airport's picker; a run's details are the shown category's own rows
  (`experimentOptionOf`: each split's category carries its own); only what a reader can read is shown — no checkpoint, path, fingerprint, id, stage letter or
  code-named row (`utils/shownValue`; the user: "用户能看懂吗？"); only the campaigns `data/experimentCampaigns` lists
  are shown, by their names there — a newly published campaign needs its entry (AV3).
- **No Chinese on the frontend** (the user, 2026-11-09): the intent registry (`intents.json`, written in Chinese) is
  shown nowhere — no set intent line, no `GET /experiments/intent`, no picker question; `experiment.intent` is unread;
  the publisher still blocks a run without its entry but stamps nothing of it (AV63).

## Build config

- Requires `VITE_CESIUM_ION_TOKEN` in `.env` (Cesium Ion access token)
- Vite config uses `vite-plugin-cesium` (asset copying, `CESIUM_BASE_URL`)
- TypeScript strict mode (strict null checks, noUnusedLocals, noUnusedParameters)
- Test environment: jsdom with vitest globals
- `apps/frontend/public/data` is **git-ignored** (local artifacts; regenerate via preprocess scripts)

## Gotchas (recurring, verified)

- **Vite must never watch `public/data`** (`vite.config.ts` → `server.watch.ignored`): ~40k tiles
  exhaust `fs.inotify.max_user_watches` and vite dies with `ENOSPC`; `Port 5173 is in use` plus a
  restart streak means a stale dev server is alive — `ss -ltnp | grep 5173` (AV4).
- **…and the price of that ignore: a RUNNING dev server never sees a newly published category**
  (it 404s into the SPA fallback: "Expected JSON … but received HTML"). Restart the frontend after
  publishing NEW categories — **kill the `vite` NODE process, not the `npm run dev` wrapper**, or
  the old process keeps 5173 and the new one binds 5175 (AV5).
- **An EMPTY picker on every airport after a publication is the manifest validator, not the
  server** — ONE category with an unlisted `predictionOutput` fails `.every(isComparisonCategory)`;
  run `npm run check-publication`; the mirror is pinned by `test_frontend_mirrors.py` (AV6).
- `.flight-ops-panel` has `backdrop-filter` → floating windows must render via a portal into
  `document.body` (AV7).
- All aircraft CZML sets `forwardExtrapolationType: "HOLD"` — an outward time-walk must stop when
  the position stops changing, not only on null (AV8).
- Cesium `Clock.tick()` LOOP_STOP preserves overshoot — use `clock.onStop` for exact end-of-playback
  emits (AV9).
- CZML document clock intervals must use `iso_ms` (second precision stopped the clock up to 1 s
  early) (AV10).
- Comparison-overlay entities are TIME-WINDOWED — an empty scene is not a broken overlay; pause
  inside a window before diagnosing (AV11).
- The comparison reference must be requested on the `arrival` track window — see
  `apps/aeroviz_backend/CLAUDE.md` (AV12).

- **Training reads ONE vocabulary: `instruction-v6`, stage A of the two-tier model** — the index `training/index_v4.json` (`aeroviz-training-index-v2`; the old view's `training/index.json` is NEVER read), the set kind `closed-loop-readback`, the sample `aeroviz-training-sample-v9`, the reading rule and the FIVE columns IN ORDER (runway with go-around, heading relative to the course of the runway in force, altitude above E or "no level-off", angle, speed — no approach column) are pinned mirrors (`data/trainingSample.ts`, pinned by `apps/aeroviz_backend/tests/test_autopilot_segment.py::MirrorTest`); any other schema is refused BY NAME, with the schema found and the one expected (`check-publication` too) (AV19, AV45).
- **The Training views compute NO envelope and decode NO word**: every heading band and row verdict, tube and speed span is
  exported (`training_export.envelopes`, the labeller's and the judge's own checks), every word carries what it says
  (`says`, decoded by `Words`); the reader checks only the bookkeeping (AV20). One drawn shape is computed — the heading
  word's fan, a picture of its band; the verdict stays the export's rows (AV49).
- **Training highlights ONE selected word, never a step**: `trainingColumn` (the word class) + the shared
  cursor → `sentenceWordAt`; only that column's word lights up (its own envelope yellow — a line — or its hue deepened with a
  yellow edge — a fill — and its in-force rows), in the sentence bar, the read-back window and 3D alike; every other word's
  envelope recedes (× 0.3); red rows outside never fade (AV21).
- Training in 3D: what bounds position is draped on the ground under the judged track's ground trace — a heading word's judged rows and its FAN (target ± tolerance from its first judged row, the one shape the view computes: a picture, the verdict is the rows'); switches `observed` (the observed track, its aircraft, its chart lines, and the labelled sentence's envelopes) / `headingBands` / `vertical` / `candidates`; the procedure's limits in stage B and C/D sets, from the airport's `training/procedure_v1.json` for every set, the OCS floor (AV49); the observed track and the executor's FLOWN path (a closed-loop reading) are drawn beside each other, with the DA point and the words the reading added; the tubes are walls in exported HAE with edge lines; a selected flight is framed once; the charts' axis is flight time (AV22, AV45, AV49).
- **A heading word is a BAND over the rows it is judged on**: from its row plus the 4 s lead on, the track within ±4.5° of its target row by row; drawn as rectangles on the heading chart, its judged rows on the ground in 3D, rows outside red everywhere; the envelope of a closed-loop word is the judge's, found by its row × Δ/2 s (`trainingEnvelopeIndex`) (AV23, AV45).
- **`EXPERIMENT_HORIZON_MODES` = `config.HORIZON_MODES` + the executor replay's `sentence`** — its records' horizon, stamped
  by the comparison builder; unlisted, one executor category would empty the airport's picker (AV25).
- **Training's live executor flies the CLICKED word of the closed-loop sentence on the backend, every time** (`POST /autopilot/segment`, `aeroviz-autopilot-segment-v9`; `trainingPick`, never the hover cursor): request `{clientId, seq, airport, setId, flightKey, rowIntervalS, column, row}` — a column NAME and the word's Δ row in `closedLoop[Δ].words`; the executor is flown again from the sentence's first predicted step to where the word's segment stops (the next word of its column; a column's last word on to the judge's outcome, with the crossing and the DA check); the answer's cycles count 1 s from that step and are put on the flight clock; refused unless it is the segment of the word the bar shows; the pick belongs to the flight at its Δ (`trainingSelectionKey` + `trainingIntervalS`); status line "how it ended · N s flown · computed M ms"; blue `#2563eb`, the failure red `#ff2d2d` when flown on to an outcome other than a landing; a later request from the same page supersedes the earlier (409); backend 400 / 404 / 409 / 500 (AV26, AV45).
- **Training's code: one reader (`data/trainingReader.ts`) for every Training file; shared wording in `data/trainingText.ts`; the read-back is a pure model + four charts + a window shell (`components/training/`); the 3D scene is `scene/trainingEntities.ts`, built once per flight and reading — Draw switches set `show`, they rebuild nothing**; the sentence read is a `TrainingReading` (`trainingReadingOf`: the labelled sentence, or the closed loop at Δ — `trainingIntervalS`); a reading given only in a tooltip is also page text behind an ⓘ (`training/NotesToggle.tsx`) or on the details page (AV27).
- **The Training cursor is its own context (`useTrainingCursor`), which `useApp` does not read — it moves on every chart
  hover; read it only in leaves (`TrainingScene` runs the 3D layer; never a hook in `FlightApp`, or every hover re-renders
  the workbench). The Training panel stays mounted after a visit (`hidden` in other tasks), so its session
  survives a task switch at the same airport (another airport opened elsewhere drops it — no background download) —
  anything drawing Training state must check `mode`** (AV28).
- **The Training docks end ABOVE the sentence bar**: the bar publishes its measured height as `--training-bar-height` on
  the page's root (`document.documentElement`, 2026-09-28: Cesium's credits read it too), `.workbench:has(> .training-sentence-bar)`
  pads the overlay container by it; the flight list takes the leftover dock height (min ~5 two-line rows), the dock scrolls past
  that (AV30).
- **The Training dock never unfolds long content**: what is read once (the module, the switches, the vocabulary) and every
  readout's tables are on the modal DETAILS PAGE (`training/TrainingDetails.tsx`, portalled, a tab per section, a section
  with nothing to show listed disabled with its reason); the dock reaches it by the set's "Landed" line (AV33, AV68).
- **The Learning sidebar** (AV68): set → items → the item on screen, one line each, nothing said twice; the header ⓘ
  (`LearningGlossary`) explains the set kinds and the terms of the kind shown, nothing of one set.
- **Learning's colours and trajectory comparison** (AV69): each flown sentence of an item its own colour in its kind's
  family (`TRAINING_SENTENCE_FAMILY` via `sentenceColours` / `flownOutputs` — tab, 3D path, read-back, legend alike);
  the bar's "Compare" switch right of the tabs draws them all in 3D; envelopes off by default in the mode, its switch
  choices kept apart from the user's (`comparedLayer`, `useDrawnTrainingLayers`).
- **Scrollbars are styled ONCE, globally** (top of `index.css`: `--scrollbar-*` tokens, `::-webkit-scrollbar*` for
  Chromium/Safari, the standard properties only under `@supports not selector(::-webkit-scrollbar)` — Chromium 121+ lets them
  override the parts); a component never styles its own scrollbar, it changes the tokens (AV34).
- **Training hides Cesium's clock console** (dial, timeline, full-screen button — Training runs no clock): body class `workbench-training-active` from `mode` (WorkbenchShell), `visibility: hidden` (the viewer's `forceResize` reads it, so the credits are laid out without them); the sentence bar sits at the bottom edge (`--training-bar-bottom`), Cesium's credits are lifted above it right of the left dock (`!important` over the viewer's inline position; `--overlay-left-width` on `:root`); the live executor's cursor on its word's row reads the 3D fly-out's clock (`autopilotPlaybackS`), a leaf moving itself per frame (AV36).
- **Learning's slider PLAYS and stage D's spans the window's scene** (user, 2026-10-12): a `TrainingSliderAxis` (`sentenceAxis` A/B/C, `sceneAxis` D: window clock, `offsetS` = the aircraft's `clockS`; the cursor stays the aircraft's flight time); Play/Pause + speed moves the cursor (`useCursorPlayback`), flies nothing; Draw "Surrounding traffic" (was "Other aircraft and tracks") is ONE switch; "Aircraft labels" / "Failure labels" / "Runway labels" in every stage hide label TEXT only (`data/trainingLabels.ts`, `showLabels`) (AV50, AV61).
- **Learning's procedure points are chart symbols, never dots** (user, 2026-11-08): FAF Maltese cross, DA point RNAV waypoint star, threshold a bar across the runway turned by its course (`scene/chartSymbols.ts`, `trainingEntities.fixMarker`); the legend lists only what is drawn, grouped, in the scene's symbols and the thesis's terms (instruction, commanded aircraft, surrounding traffic; "selected time", never "cursor"; every visible "word" is "instruction", code names keep `word`); only exceptions are marked — a verdict dot only for an instruction NOT held, no point per correction on a flown trajectory, the 3D flown trajectory coloured by its lateral distance from the observed one instead (≤ 25 m own colour, 25–60 m light orange, > 60 m deep orange: what corrections answer; `data/trainingDeviation.ts`, `airLineRuns`); the sentence bar's axis under the rows is the time scrubber (`TimeScrubber`, press/drag/keys move the cursor only; a band click selects), nothing above the rows is a control (AV61).
- **A model's word carries its probability** (stages B, C, D: `wordProbability`, prior sample v6, window sample v7 and later): its band's fill opacity 0.04–0.45 by it (`bandFillOpacity`, never opaque; selection is the outline), a header switch "Words | p" makes the bands say it (`bandText`; disabled for a sentence without it), the selected word's in a header chip, the number in the tooltip; the tick is plain (its gauge was removed, D247); one reader `parseWordProbability`, one writer `training_files.word_probabilities`; the labelled and closed-loop readings keep their words and fixed fills, and so does a set exported before the field — absent, it reads as not recorded in the same format (the user, 2026-10-24: a field only the view draws; root CLAUDE.md) (AV51).
- **The sentence bar's header is ONE line by construction**: tabs, then `.training-sentence-facts` (callsign, chips, live status; `flex: 1 1 0`, cut and faded at its end), then the controls at their own width — a new chip goes inside the facts, a new control after them; stage B lists its sets newest first and opens the newest (the index only appends) (AV52).
- **The live executor has NO panel block** (2026-09-29, the user: redundant): its answer is the sentence bar's line (`TrainingAutopilotStatus`), the cursor, 3D and the read-back window; a band click of a closed-loop sentence always flies; ↻ Fly again asks anew; the labelled sentence is not flown (AV38).
- **A failure is ONE red, `TRAINING_FAILURE_COLOR` `#ff2d2d`** (a flown flight that did not land, a failed DA check, the live
  executor flown on to an outcome other than a landing); **an SVG `fill` attribute loses to any stylesheet `fill`
  rule** — colour data-driven SVG text with `style={{ fill }}` (two marks were grey for that reason) (AV40).
- **Every Training aircraft is the 3D model in the attitude the Python exporters computed** (`experiments/training_attitude.py`: heading, path angle, right bank, an attack READING; every track's `attitude` block — sample v9 observed and flown tracks, live answer v9); the viewer computes no attitude (`trainingAttitude.trainingPoseAt` only interpolates, on `aircraftPose`: AV54); **the drawn pitch is the path angle, the attack only in the label** (user, 2026-09-30: the lift curve has no flaps); a flight without an airframe has no bank/attack (null: wings level, said); ONE model orientation (`utils/aircraftOrientation.ts`) for Fly, Optimize and Training (AV42).
- **Four tasks, tabs in the user's order Fly ‖ Optimize · Learning · Evaluate ‖ Procedures (`TASK_GROUPS`, one gap
  rule): Evaluation (was Observe; tab label "Evaluate" — name only, mode `evaluation`; its observed source is
  Ground Truth, id `groundTruth`), Learning (only the
  module's NAME — tab and dock heading; it still shows training, so mode `training` and every code/data name stay), Fly,
  Optimize — Compare is part of Fly.** `PilotPanel` takes the workbench task as its mode (no tabs of its own). Fly is one
  aircraft and ONE command set flown two ways: live, or held fixed in the dynamics comparison (AV59); a command edit drops a
  computed comparison, and the controls are frozen while a request runs; the two runs hand
  over the screen, the live sim's state (`liveSnapshot`) is never a playback's (`playbackSnapshot`), and the bottom bar
  drives the live sim (`pilotTransport`) or, with a comparison loaded, the clock — which a playback stops when it unloads. The published key `rawKinematics.observedBaseline` keeps
  its name (a Python contract) (AV43).
- **The Camera panel is a drag disc, orbiting the screen-centre point** (`HUD.tsx`, math in `utils/cameraDial.ts`): heading/pitch are
  ACCUMULATED during a drag and never read back from the camera (they differ at long range); the 10 Hz readout is quantised and skips
  re-renders when nothing visible changed; orbit pitch is limited to −89°…−1°; no effect while following a flight (AV44). The layer toggles are `HudLayers`, the HUD's children under it (no top-bar button, no drawer; "Legacy FAF OCS Debug" is gone; Labels is a child of Obstacles — shown only while it is on).

- **ONE lookup of an instant on a track, ONE pose of a drawn aircraft** (user, 2026-11-03): `utils/trackSampling.ts`
  (`bracketAt`; a readout clamps to the nearest end, a drawn aircraft is nothing before its first point and parked at its
  last; every value linear, the bank too, a heading the shorter way) and `data/aircraftPose.ts` (times, lon/lat, HAE,
  compass heading, path angle as the pitch, right bank or null — each source converted once where read); Training, Fly's
  playback and Solve draw through them — never a lookup or interpolation of one's own (AV54).
- **An aircraft no one controls (flying its record) is a POINT in every view, never the model** (user, 2026-11-03):
  one look, `scene/aircraftPoint.ts` — Learning's window traffic, Solve's recorded traffic, a comparison's recorded
  neighbours; Solve's commanded aircraft fly in the answer's attitude, computed by the backend (AV55).
- **Every drawn CZML track goes through the one pose** (user, 2026-11-04): `data/czmlTrack.ts` (packet → `AircraftTrack`,
  attitude read from positions, no bank) + `scene/drawnTracks.ts` (one point and one line collection and one `preUpdate`
  loop a layer; the entity keeps follow/label/model/pick; its CZML path and point removed; WHOLE static lines); Evaluation is
  points, only the selected flight a model; the followed entity gets an invisible Cesium point (Cesium follows
  only an entity with a bounding sphere); lines are 1 px GL lines in ONE `Primitive` a layer (a `PolylineCollection`
  polyline costs its shader every frame even hidden: 1000 tracks 43 → 10.7 ms; too thin to hover) (AV56).
- **One display rule a clock; a comparison downloads what it draws** (user, 2026-11-04): on a group's own clock every
  track (reference, result, neighbour) is its whole line with its aircraft parked at its last point; on an M2 scene's
  clock each shows only while it flies; result packets of the DRAWN groups only via `POST /comparison/packets`, in
  parallel; one shared read of a category's index; the observed CZML carries no attitude; the backend gzips JSON; a comparison's group sample is seeded by airport, category and
  runway (the same groups every visit) (AV57).
- **The PilotPanel serves Fly alone** (`hidden` in the other tasks): the single-aircraft optimizer and the casadi worker
  sessions are deleted (audit D1/D2, 2026-11-04) (AV58).
- **Fly flies the Solve optimizer's plant** (audit F, 2026-11-04): three commands (thrust % of the installed maximum, bank,
  load factor) behind the actuators' lag, on the type's openap airframe at its landing mass; ten types large/medium/small
  in the dock's Aircraft card with every number they are flown by (the backend's catalog; the page computes none); the
  readout shows command vs actuators and the thrust ceiling; the drawn pitch is the path angle (AV59).
- **Fly's live aircraft is drawn every frame on a wall clock** (user, 2026-11-04: it jerked): between the step answers through
  the one pose, `utils/liveClock.ts` stops at the newest answer and never jumps, a pause holds it; while the newest is under
  0.6 s + the longest recent round trip ahead the page asks for what is missing (0.2 s steps, ≤ 1 s), so the flight runs at real time; the trail ends at the
  aircraft (AV60).
- **Solve (was Optimize; mode `optimize` keeps its name)**: Mode (Single | One in traffic | All in traffic) × Solver
  (Two-tier model | Optimizer), ONE `SolvePanel` for both: same scene and edits; the optimizer is a backend job (progress,
  Cancel, cancelled by any change and by a pagehide beacon); reads `/solve/*`, names no stage, edits in the trained range
  unless "Free editing", draws edits with the scene's frame projection, drops the answer on any change; mode/model/span/
  solver names pinned by `test_solve_page_mirrors.py`; the old job panel is deleted (AV53, `docs/apps/frontend/38-solve-view.md`).
  Every edit is in ONE editor (`SolveEditor`) opened by a button; globe handles only while it is open; the bar plays
  only an answer (`solvePlayable`); a panel over the globe marks its edge `data-covers-globe`, and Solve frames into the
  free area (`coveredInsets` → `frameTrajectoryCamera` ``insets``) (AV53, SV10, SV11). The optimizer's settings: Collocation
  (HS / trapezoidal / RK4) on one line, the mesh and IPOPT's cap under one **Mesh** chip; defaults mirror the library (SV16).

- **Learning names set kinds, not stages; the start is "Start"; the bar's ⓘ compares the models** (user, 2026-11-14):
  chooser Labelled / Base Model / Single Command / All Commanded (`TRAINING_SET_KIND_NAME`); the start's model by name only
  in the notes; a click-to-open table of every model of the airport (base models, campaigns, unpublished start
  campaigns) — size, hyperparameters, loss weights — from the blocks the export writes (`data/trainingSettings.ts`, a
  pinned mirror); stage C and D rounds one colour family (AV69); only a closed-loop reading's flown path is coloured by deviation —
  a model's sentence is its kind's colour, as its aircraft (AV64).
- **Learning shows what the data says, not how it was made** (display audit 2026-11-14): sets named from their data
  (`data/trainingSetNames.ts`; the ID only in the notes/details), a flight by its callsign (`utils/flightKey`), loss kinds
  and pairs in words (`trainingText` mirrors), no path, decision ID or stage letter on screen (AV65; `39-display-audit.md`).
- **One typeface, set on `body`; controls inherit it; a developer view behind `?dev=1`** (display audit 2026-11-14): a
  panel never needs its own font to avoid the serif default; debug-only controls and counts (Procedures' Debug level,
  3D status) read `utils/appUrl.isDeveloperView`, kept across in-app moves; a count and its noun are `utils/countText` (AV66).
- **Procedures, the approach view and the 3D procedure layer are split by role** (2026-11-08): the page/panel/renderer
  files keep loading, selection and order; `components/procedureDetails/`, `components/approachView/`,
  `scene/procedureEntities/` hold the charts, cards, formats and entity builders; a 2D chart element's visibility is
  `isProcedureElementShown`; every procedure chart's distance ticks (1–2–5, inside the domain) and labels (zero unsigned)
  are `utils/chartDistance.ts` (AV62).

## Comparison CZML colour contract

- Group status is entity `properties.status` ∈ solved/offTarget/failed; **the frontend repaint
  skip is keyed on "a verdict colour was baked", NOT on `status` alone** (AV13).
- **`otherRunway`** = a two-tier generation sentence that passed on ANOTHER runway than the observed flight's (the
  landed-runway grading, `--landed-runway-report`): light sky blue, never the pass green; the frontend must learn a status
  before any index carries it (an unknown status refuses the whole index) (AV41).
- **A traffic window's index group may carry `traffic: {outcome, recorded, startOffsetsS}`** (a `--summary` of mode `traffic:m1`, any other `traffic:` mode refused: its sidecars
  are required for every solved row, its arrivals roster is the one the summary names; no flags): the recorded neighbours as `ref-<flight_key>`
  ids, each with the seconds it enters after the commanded aircraft (no CZML holds an absolute time, so the frontend shifts each neighbour's
  epoch by it, per shown group); drawn pink `COMPARISON_TRAFFIC_COLOR`, the references' model budget, the clock stays the groups' own span and each neighbour's availability is clipped to it on purpose (airborne at the clock start: shown mid-flight; entering after the clock stop: not loaded; no clock: an error); their keys
  are requested in arrival-window requests of at most `MAX_FLIGHT_KEYS_PER_REQUEST` (1000); an unsolved row has no `traffic`; the `categories.json`
  entry carries no new field. **An index of windows is drawn ONE window at a time** — the selected flight's group, the first by default; its
  own reference, result and neighbours, on its own clock; the other windows stay in the Flights table, their neighbours are not fetched
  until shown (drawn together they flew beside another window's controlled aircraft); only a selected GROUP KEY changes the window (Reset view does not).
  Legend: "Controlled aircraft — its record" / "— optimized path" (+ the off-target yellow explained there), "Recorded traffic — not controlled".
  A traffic scene has a **"Scene time (UTC)"** readout (`SceneTimeReadout`: real = `sceneTime.startUtc` + clock − epoch; an M1 window's start is its flight's roster entry) (AV46).
- **An M2 run's index is ONE scene** (a `--summary` of mode `traffic:m2`): index `scene: {startUtc, background: {recorded, startOffsetsS}}`, every group
  `scene: {startOffsetS, outcome, delayS}` (never with `traffic`); the clock starts at the earliest group entry (solved and unsolved), result paths are written
  on it, the frontend shows every group (no sample, no runway filter), shifts each reference by its offset (available only while it flies), takes the clock
  from the groups' spans on the scene clock, and loads the background once (pink, model budget, clipped to the clock); its pink legend row reads
  "…, outside the scheduled set" (AV47).
- **The window outcomes a published M1/M2 category shows** come by plain names from ONE mapping (`utils/trafficOutcome.ts`;
  the raw string follows in the title; an unknown one is shown raw), a MIRROR pinned by `python/tests/test_traffic_mirrors.py`;
  **while a published scene is shown the animation widget and the timeline's TICK labels read real UTC** (`SceneClockLabels`;
  the timeline is redrawn with `zoomTo` — `resize()` does nothing at an unchanged size —, nothing is restored on a destroyed
  viewer), its entry read from `/traffic/arrivals` (`data/trafficArrivals.ts`). The old Optimize task's multi-aircraft job
  panel (AV48: `TrafficJobPanel`, `/traffic/jobs`, `/traffic/scenarios`, the job source of the comparison layer) is DELETED
  (2026-11-03, the user): Solve's optimizer replaces it (AV53).
- `states_schema` dispatches on record keys: `opt-`/`sim-` entities, or `pred-` plus `look-` for
  predictions (AV14).
- **Predictions never get the off-target bake** (`mark_off_target = off_target and schema ==
  "optimizer"`) (AV15).
- **`look-` takes its forecast's verdict colour, faded — never a hue of its own**; this is a
  contract, not a preference (the builder still bakes purple: a known open item) (AV16).
- **A loss scene** (an index with a group's `lostSeparationS`, a Learning set's records, `utils/comparisonLoss.ts`):
  references grey, the responsible aircraft's forecast red from its loss (verdict first), other commanded passes light
  green; a group without the field reads as no loss (the user, 2026-11-15, this field alone); a group's
  `referenceLostSeparationS` (a qualitative case set's) draws its observed track red from the loss on its record and
  also makes a loss scene (the user, 2026-11-16, absent = no loss) (AV70).

## Comparison CZML is split by group count, not by runway alone

- One CZML per runway stops working at thesis scale; `build_scenario_comparison_czml.py
  --max-groups-per-czml N` writes `comparison_<ICAO>_<RW>_pNNN_<generation>.czml` (AV17).
- The split is transparent to the frontend: every `comparison_index.json` group carries its own
  `czml`, and pruning keeps files by the same set (AV18).
