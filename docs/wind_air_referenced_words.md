# Wind, and words in the air's frame

The user's decisions (2026-11-20): the system gets wind; the wind source is MADIS (aircraft reports, hourly profiles
per airport — the measurements: `docs/literature/wind_aloft/README.md` §3.x, §3.y); the speed and heading words become
air-referenced, as a controller says them, so the labelling and the training B → C → D are done again. The meaning of
each column (the user, 2026-11-20; §2):

| Column | Before | Now |
|---|---|---|
| heading | the track's class relative to the runway course | the HEADING's class (where the nose points), the same grid |
| speed | the ground speed | the INDICATED airspeed (the airspeed a controller assigns; speed limits and approach speeds are published as IAS) |
| angle | the flight path over the ground | unchanged: the path over the ground (the glidepath is a ground path; no controller assigns an angle) |
| altitude, runway | — | unchanged |
 Until now the executor flew without wind and the words were ground-referenced
(track and ground speed).

## Status

| Step | What | State |
|---|---|---|
| W1 | MADIS reports near the six airports, every day of the harvests (data stage) | DONE 11-20 (merged 9a844cfd): 154 days, 86 MB, no hour missing |
| W2 | The wind field: one definition, wind at (airport, time, height) from the reports | DONE 11-20 (merged 332d9974, fill 92fcd47b): `data/wind_field/<ICAO>.npz` + `.json`, every node of the report days known. 11-25: top 6,000 m and the height fill (`wind-field-v2`, branch `wind-field-top-6000`) |
| W3 | The executor flies in the wind (air velocity + wind = ground velocity) | DONE 11-20 (merged c90bdf21): setting `words_frame`, default `ground` = the old executor |
| W4 | The labeller reads air-referenced words (ground velocity − wind); new reading and spec | DONE 11-20 (merged f6308a26): spec setting `words_frame`, `labeller.air` |
| W5 | The prior's input: the wind at the aircraft | DONE 11-20 (merged f6308a26): candidate-feature set `wind`, headwind and crosswind of each candidate |
| W6 | The masks read the wind (straight runs, separation prediction) | DONE 11-20 (merged f6308a26): the wind to every flying caller, speed floor, procedure masks, separation mask |
| W7 | The judges: the landing speed gate on the airspeed | DONE 11-20 (merged f6308a26, report v10 a3aca72d); observed reports of the six airports regenerated as v10 and republished 11-20 (v9 kept in `data/archive/observed_reports_v9_20261120/`, SHA256SUMS) |
| W8 | Relabel, closed loop, B → C → D | relabel + B DONE 11-21: `instruction_language/v27_20261121` (air, heading classes 2.5°, `instruction_spec --heading-step-deg`, 31e44c68), `executor/v35_20261121` (= v31 + air); closed loop after the air commanded-track fix (d7928cfe): landed train 2/4/8 s 99.55/99.37/94.26 % (v24 99.44/99.43/81.51 %); base `prior/prior_holdout_wind_20261121` A/s1337 (A, B; variant `wind`), val TF 1.115/step, free generation landed 97.75 % of 2000 (B22 96.50 % of 1942). Fixes on the way: ground contact ends a flight anywhere (7befeb1f; v31/v33 references re-flown, old kept as `conformance.ground-before-threshold`), wind grid from −100 m (97192034), prior_behaviour under air (21256517). Training view + Solve under air and the global wind switch (856fc854); the base's Training sets `prior_wind_base_{val,select}_20261121` published 11-21 (24 live words each way: wind on 0 m from the export, off 13–1144 m, not refused). Stage C with the executor variation (`--variation-seed 2026 --variation-floor 0.7`, 3a0a5549) RUNNING from 11-21 09:36 Berlin (`post/post_grpo_c_wind_20261121`). Open: the backend's live segment and `campaign_test` (`multi_list_read`) and a round's free generation fly a varied campaign at the spec's values — settle before the first varied Training export or test read |

W3–W7 change the code that the recorded-traffic branch (`docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`)
changes too (the masks, the scene); they start after that branch is merged.

## 1 The wind field (W1, W2)

- **Data (W1).** The MADIS public archive (`madisPublic1/data/archive/YYYY/MM/DD/point/acars/netcdf/`, one gzip netCDF
  an hour, anonymous). For each harvest day of each airport (the training harvest, the KAUS held-out harvests): the
  reports within 60 km of the airport reference point and below 6,000 m pressure altitude, with their QC flags, kept as
  one file per airport and day under `data/madis/<ICAO>/`, with a provenance file (each source URL and its SHA-256).
  The source files are not kept (about 40 MB a day for the whole country). Test days are weather, not flights: their
  reports are fetched too (a test flight read once needs its wind), and no flight is opened by it.
- **Field (W2).** One module (`simulation/wind/`, numpy only): the wind vector (east, north, m/s) at an airport, a
  time and a height = the vector mean of the reports within ±30 min and ±250 m (the estimator measured in the literature
  note: leave-out RMS 2.4–2.5 m/s, 96–99 % covered). Heights: MADIS gives pressure altitude, the tracks geometric MSL;
  the two are read as the same height, an approximation (stated). The difference, computed and not measured: about 8 m a
  hPa of the sea level pressure's departure from 1013.25 hPa, and the temperature's departure from the standard
  atmosphere (15 °C warmer: about 50 m at 1,000 m, 160 m at 3,000 m, in warm air always the same way) — tens of metres
  near the ground, 100–250 m high up on a warm day, so up to the ±250 m window. A height read 100 m off moves the wind by
  0.7–1.0 m/s RMS, 200 m off by 1.0–1.7 m/s (the six fields, 2026-11-22). Removing it needs the pressure and temperature
  profile at the time (HRRR, RAP or ERA5) and a new version of the field and of all read from it. Where
  the window holds no report: open point §3.1. Precomputed on a grid per airport (time step and height step chosen in
  W2) and stored as an artefact `wind-field-v2` with its source files' SHA-256.

**W1 result** (`data/madis/<ICAO>/`, log `data/madis/fetch_20261120.log`): reports with good QC below 4,500 m and,
for each airport's arrivals, the share whose landing has reports within ±30 min (any height):

| Airport | days | good reports | median per hour | arrivals with ≥ 10 / ≥ 1 / none |
|---|---:|---:|---:|---|
| KMSY | 58 | 99,358 | 81 | 94.5 % / 98.0 % / 1.98 % |
| KRDU | 88 | 93,268 | 41 | 89.0 % / 98.5 % / 1.54 % |
| KSJC | 87 | 592,627 | 326 | 99.6 % / 99.8 % / 0.16 % |
| KSMF | 56 | 175,602 | 147 | 98.2 % / 99.1 % / 0.86 % |
| KSTL | 73 | 280,732 | 163 | 97.3 % / 98.6 % / 1.36 % |
| KAUS (held-out, both harvests) | 96 | 356,230 | 182 | 97.8 % / 98.8 % / 1.17 % |

**W2 result** (`simulation/wind/field.py`, runner `trajectory_data_process.madis.build_wind_field`; grid 300 s ×
100 m, −100–6,000 m (the user 11-20: below KMSY's runways, near 0 m MSL; first built from 0 m; top 5,000 m until
11-25, below), bilinear; a point with an unknown corner is refused, `NoWindKnown`). Nodes of the report days known
(first window / second window), and on 400 arrival tracks per airport the points known and the flights known at every
point:

| Airport | nodes known (±30 min / ±60 min) | track points known | flights wholly known |
|---|---|---|---|
| KMSY | 81.4 % (64.5 / 17.0) | measured 96.4–99.5 % over the six airports | 376–398 of 400 |
| KRDU | 81.9 % (51.8 / 30.1) | | |
| KSJC | 90.5 % (83.1 / 7.4) | | |
| KSMF | 87.1 % (74.8 / 12.3) | | |
| KSTL | 87.2 % (77.4 / 9.8) | | |
| KAUS | 86.2 % (76.7 / 9.5) | | |

Before the fill, 0.5–6 % of the flights had an unknown point: whole quiet hours (at 42–94 % of those points no
height of that time was known; the nearest known node at the same height 20–85 min away, median, up to about 4 h).
**The fill** (the user, 2026-11-20: "从附近拟合"; HRRR would need about 3,600 hours): an unknown node at the same
height, linear in time between the nearest estimated nodes, when one lies within 6 h; marked `FILLED` with its gap.
A node taken from 1 h away differs by 1.5–2.0 m/s RMS, from 3 h away by 2.5–3.7 m/s (no wind: 6–10 m/s). After it:
every node of the report days known (filled 9–19 %, longest fill 3.75–5.9 h), every point of the 400 sampled tracks
per airport known.

**The top at 6,000 m and the height fill** (the user, 2026-11-25). Until then the field ended at 5,000 m, under the
vocabulary's top levels (4,950 and 5,400 m above the airport): a stage C run (`post_grpo_c_inservice_v3_20261124`,
round 16, KSTL `SWA3555_12L_abf29f_20260904T003636Z`) said a go-around to 5,400 m 40 s into its window and climbed out
of the field at 5,008 m MSL; the executor refused it and the campaign stopped. The top is now 6,000 m, the height the
reports are fetched to: above every level a word can say (5,400 m + its band 235 m over KSTL's 188 m: 5,823 m), and the
executor refuses a flight whose field ends under that height (`executor.in_wind.require_winds`,
`Words.highest_height_m`), before it flies. Up there few reports reach: built to 6,000 m, 0–5.7 % of the nodes at
5,100–6,000 m stayed unknown after the fill in time (KRDU most). **The height fill**: a node still unknown takes the
wind of the nearest known node at its own time (the lower at a tie), marked `FILLED_HEIGHT` — never 0 (0 m/s up there is
an error of 10–20 m/s and a step the executor would fly). Measured on the report days (2026-11-25):

| Airport | nodes filled along height | distance to the node taken: p50 / p90 / max |
|---|---:|---|
| KMSY | 0.117 % | 200 / 400 / 600 m |
| KRDU | 0.375 % | 100 / 300 / 800 m |
| KSJC | 0 | — |
| KSMF | 0.008 % | 100 / 100 / 100 m |
| KSTL | 0.031 % | 400 / 800 / 900 m |
| KAUS | 0 | — |

Its error, two estimated nodes (±30 min window) at 3,000 m or higher against each other, by their distance: 500 m
2.2–3.0 m/s RMS, 1,000 m 3.4–4.8 m/s, 1,500 m 4.2–6.1 m/s over the six airports (closer pairs share reports, so not
measured). The reports are fetched up to 6,000 m, so a node within a window's height of the top (above 5,500 m at
most) is estimated from the reports below it only (not measured). The nodes up to 5,000 m are the ones of the 5,000 m field (the estimate and the fill in time read each height
alone; the values differ by at most 1e-14 m/s, the order of a sum).

## 2 Air-referenced words (W3–W7)

- **Executor (W3).** Each flight reads the field along its position and time; the point-mass model integrates the air
  velocity (true airspeed, heading) and the ground velocity is air velocity + wind. A heading word is a heading target;
  a speed word an indicated airspeed, converted to the true airspeed at the aircraft's height by the standard
  atmosphere (one conversion, defined once); an angle word the path angle over the ground, flown as the vertical speed
  that gives it at the present ground speed. A new executor spec; its conformance is flown again. On the final the
  model keeps saying the corrections (no course-tracking mode: an answer computed by rule is never the model's fix),
  so in a crosswind its heading words hold the drift.

**W3 in detail** (the executor, `simulation/executor`; a new executor spec, conformance flown again):

| Part | Rule |
|---|---|
| State | The state row keeps its columns and its meaning: the velocity OVER THE GROUND (V, ψ the track, γ the path angle over the ground), what every record reader, the judges and the prior read today. |
| Plant | Each cycle the air velocity = the row's ground velocity − the wind of the field at the cycle's start time and height; the forces act on the air velocity; the position moves at air velocity + wind, the wind held over the cycle (1 s; the field changes over 300 s and 100 m); the row at the end is the ground velocity again. The ground velocity is continuous, so a wind that changes along the path changes the airspeed, as it does an aircraft's. The transport rate reads the ground velocity. A zero wind adds and subtracts exact zeros: under `ground` the plant is the old one bit for bit. |
| Inputs | Each flight its UTC time at its own cycle 0; the batch each airport's `wind.WindField`. A point the field does not know refuses the flight by name (`NoWindKnown`). |
| Kinematics | What the laws read (C++ `Kin`): the true airspeed, the heading and the air path angle (the physics and the words), and the ground track, ground speed and ground path angle (the ends, the angle word). `executor.read_rows` reads stored rows with no wind: its fields are the ground's. |
| Indicated airspeed | IAS = TAS · √(ρ/ρ₀) with the ISA density at the height (`plant.isa_density`; the conversion "unspecified" already uses). Compressibility is left out: below 250 kt IAS it moves the speed by less than 1 % (stated). |
| Heading word | The heading target = the course of R + the word; the law turns the heading (no longer the track). |
| Speed word | An indicated airspeed: the target TAS = the word · √(ρ₀/ρ) (no longer the ground speed / cos γ). "Unspecified" unchanged. |
| Angle word | The path angle over the ground: the goal γ_g of the word becomes the air path angle with sin γ = G tan γ_g / V (G the ground speed, V the TAS), each cycle; the level capture and the stop angle read the height and the air path angle (the physics of the pull-up). The go-around's climb angle stays the air's (the aircraft's performance). |
| Ends | The crossing and the lined-up check read the ground track (what the runway sees). |
| Start state | Unchanged: the observed ground velocity (`labeller.flights.start_state`); the first cycle reads the wind. |
| Spec | `words_frame` ∈ `ground` (today: heading word = track, speed word = ground speed, no wind) \| `air`. A spec without the field reads as `ground` (the standing permission of 2026-10-07): the old specs fly as before, checked by their own conformance at 1e-6 m. Under `air` every flight takes its airport's field and its UTC start (`executor.in_wind.FlightWinds`); the callers (closed loop, campaigns, the backend) pass it from W4/W8 on. |

- **Labeller (W4).** The observed ground velocity minus the field's wind at each row is the air velocity; the heading
  word is read from its direction, the speed word from its magnitude (true → indicated airspeed at the row's height);
  the angle word stays the ground path's. The closed loop flies the same field, so a labelled sentence flies back to its track
  whatever the field's error; the error lands in the word values (≈ 1.5–2.5 m/s in a speed, ≈ 1–2° in a heading at
  approach speeds). A new reading and spec.
  Built (W4, 11-20) as the spec's setting `words_frame` (`ground` | `air`), the same name as the executor's: a spec
  without it reads as `ground` and a ground spec is written without it, so every existing spec keeps its bytes and its
  sha; an air spec is another spec (its own sha), so its artefact, sentences and conformance are new. `labeller.air`:
  the smoothed ground velocity (track, ground speed, the vertical rate smoothed as the speed) minus the field's wind at
  each row's UTC time and smoothed MSL height gives the air velocity; its direction is the heading word's value, its
  magnitude the true airspeed, converted to the indicated airspeed by the executor's ISA density
  (`executor.speed.ias_from_tas_mps`); a row without known wind refuses the flight (`no wind known`). The gate's range
  refusal reads the speed the words say (`airspeed outside the speed words`); the spec's measurements (turn bank, speed
  holds, heading grid) read the same frame. The crossing, the runway frame, the go-arounds and the altitude/angle
  words read the ground path. The fields come from `data/wind_field/<ICAO>.npz`; an air spec's `spec.json` records
  each field's SHA-256 beside the spec (`wind_fields`, not part of the spec's sha), and every reader of the artefact
  (labels, conformance, replay, Training flights) refuses a field rebuilt since (`labeller.artefact.load_winds`). "no
  wind known" is a refusal of the track (the flight may not be commanded); "airspeed outside the speed words" one of
  the vocabulary. The IAS conversion and the ISA constants are defined once, torch-free, in
  `aerodynamic_model/isa.py` (the labeller imports no executor). Not yet under air: the Training sets' envelopes (the
  view; W8, with the user's permission) and the old diagnostic runners (`exact_targets`, `exact_corrections`,
  `heading_step_read`), which refuse an air spec.
- **Prior (W5).** An added input: the field's wind at the aircraft's height and time, what a controller knows from
  reports and radar. Built as a new candidate-feature set `wind` (`prior/batch.py` `VARIANTS`; `full` stays the old
  prior, so every checkpoint opens as before): `full`'s six features and `WIND_FEATURES` = (headwind, crosswind), the
  wind in each candidate's frame — along its course, and to the right of it — divided by 10 m/s
  (`prior/inputs.py` `wind_components`, `WIND_SCALE_MPS`); in the candidate's frame because the heading words are said
  relative to the course. The network's candidate layer is as wide as the set, so a prior of `wind` is a new model,
  trained from stage B.
  - **The time a row reads.** Its own recorded time: the flight's `entry_time_utc` + (the sentence's first 2 s row +
    the row's) × 2 s (`row_winds`); in a loop the same (`LoopRows(winds=, row0_utc_s=)`, bit for bit the training's
    rows, a test), also for an aircraft a compressed window moves in time (the wind of the hour it flew; the field
    changes little in a window's shift); a row before an aircraft joins (not present) reads its row 0's. The height is
    the row's MSL height; the field has no horizontal extent (one column an airport, §1).
  - **Where the field comes from.** `ArtefactSource` and every loop read the artefact's own fields through one
    function, `prior.source.artefact_winds` (`labeller.artefact.load_winds`, each sha-checked against the spec's
    record, W4): `wind` refuses a ground-referenced artefact by name; a variant that reads no wind is given none, and
    `state_inputs` / `LoopRows` refuse a wind not read or a read wind not given.
  - **A point the field does not know** (`NoWindKnown`: a time past the field, a height outside −100–6,000 m MSL) is
    refused, not clamped: the rule of the executor (W3), which reads the same field at the same flight's time and
    height every cycle and refuses such a flight (at its next cycle at the latest). The training rows read only recorded points, which the
    labeller already required known. How often a loop meets one is counted in the first `wind` free generation. Wired: `SpeakingLoop(winds=)`, `speak_and_fly`, `LoopInputs.winds`
    (stage C/D: `Context.winds`), `prior_free_generation`, `kv_cache`. Not wired: the backend's live segment (no change
    without permission; a `wind` prior there is refused by `LoopRows`) and `prior_behaviour`'s fixed inputs (`full`).
  - Built 11-20 on branch `wind-w5` (on `wind-w4`), tests `test_prior_wind.py`.
- **Masks (W6).** A heading word's straight run (rules 4, 5, 9) is flown at the heading plus the wind's drift; the
  separation mask's prediction of a commanded aircraft likewise; the speed floor is read as an indicated
  airspeed (the speed gate's window as published), no longer converted to a true airspeed at the height.
  - **The wind reaches every flight first** (W6 part A, built 11-20 on branch `wind-w6`): under an air-referenced
    artefact each flying caller gives the executor each flight's field and the UTC time of its own cycle 0 — the
    observed row it is flown from (entry time + that row's `time_s`): `replay.Batch.wind_fields` /
    `flight_winds(rows)` (from `Drawn.winds`, the artefact's `load_winds`), `fly_sentences`, the conformance's five ways
    (its input digests add the start time under air only, so a ground reference keeps its bytes), the closed-loop
    reading (from the first predicted step), `Start`/`Loop` (copies and joined loops carry them by flight,
    `FlightWinds.take`), the Training flights' single flight. A ground artefact gives none; an executor spec of the
    other frame refuses either by name (W3). Not wired: the backend (no change without permission).
  - **Speed floor.** Under air the speed words (indicated) are compared with the floor as published
    (`UnspecifiedSpeed.floor_ias_mps`); under ground as before (the true airspeed at the height).
  - **Procedure masks** (C++ `procedure.cpp` `ground_run`; `AirMotion`, `Position.air`): under air a heading word's
    straight run is the heading flown at the present horizontal true airspeed plus the wind, both held over T (the
    field changes over 300 s and 100 m; T is under a minute) — its track and its speed over the ground are what rules
    4, 5, 8 and 9 read in place of the word and the ground speed. The wind is the executor's (`Loop.winds`) at the
    row's own recorded time and the aircraft's MSL height (the time W5's input reads); the airspeed the ground
    velocity less it (`SpeakingLoop._air_motion`). Under ground the numbers are the old ones exactly. Rule 12's
    descent still reads the ground speed (the angle words are the ground path's).
  - **Separation mask** (C++ `RowJudge`, `masks.separation.Own.air`; W6 part B, branch `wind-w6`): under air the
    commanded aircraft's predicted path is the same exact integral, of the air: its air velocity is its present
    ground velocity less the wind (heading and airspeed from the one vector); the heading turns from the present one
    to the word's, the true airspeed moves from the present one to the word's (an indicated one × √(ρ0/ρ(h)) at the present height; "unspecified" the executor's true
    airspeed as before), and the wind of the procedure masks (`Position.air`), held over the horizon, adds wind × t;
    the track it reads is the ground velocity's. The turn rate's bank limit reads the airspeed; the reach (the
    farthest the aircraft can go) the largest airspeed plus the wind's speed. The vertical answer, kept per
    (altitude, angle, speed) whatever the heading, runs the air's distance plus the present along-track wind (the
    ground speed less the airspeed) held. A commanded partner's speed target is its word's true airspeed at its
    height; every partner still holds its track (as under ground: its wind is not added). Under ground every number
    is the old one. Tested: the calm equals the ground reading, the drift, the bank's turn rate at the airspeed, the
    tailwind's run in the descent, the reach; not tested: the partner target's conversion in `window_loop._targets`
    (needs a window loop under air; W8's first air campaign reads it).
  - **The closed-loop corrector under air** (`executor.corrector`, read 11-20): it works on the observed WORDS — the
    word in force, one class toward the path while a correction is in force — so under air it says heading classes
    and is right as it stands. One test reads the frame: "lined up" (`Corrector.final_runway`, ON THE FINAL: the errors
    from the centreline once the observed heading word says the course). In a crosswind a lined-up aircraft's heading
    is off the course by its drift (a 5° class holds ±2.5°, about 3 m/s across at 70 m/s), so under air the test reads
    the observed GROUND track's class (W3: the lined-up check reads the ground track). Built 11-20 on branch `wind-w8`
    (`Corrector(ground_track_deg=)`, from the reading's smoothed track; refused by name in the other frame).
- **Judges (W7).** The landing speed gate reads the airspeed the executor flew (no longer the ground speed plus the
  METAR headwind of `judge.CrossingWind`); the observed baseline's gate reads the field's wind instead of the METAR's.
  - **Built (computed side, 11-20, branch `wind-w7`).** `landing_judge.FlownWind` (the flight's field and the UTC of
    its cycle 0, from the executor's `FlightWinds`): the crossing's indicated airspeed is the state's ground velocity
    less the field's wind at the crossing's time and MSL height (the executor's `read_state_in_wind`, mirrored), the
    true airspeed converted at that height; the evaluation judges it in the computed window
    (`evaluate_record(flown_airspeed_ms=)`, criterion `…_flown_indicated_airspeed`). The judge refuses by name a
    flight whose vocabulary frame and wind disagree (an air executor flying ground words; a ground flight given a
    wind), and a METAR correction beside the flown wind. Layer 2 (did the flight do what its words said) reads the
    heading and speed words in the words' frame (`vocabulary.word_frame`, moved from `labeller.air`: one reading for
    the labeller and the judge) on the flight's own clock (its cycle 0's UTC, which the closed loop puts at the first
    predicted row). Callers: the replay batch, the conformance's single flight, `Start`/`Loop`. Under ground nothing
    changes. Not yet under air (refused by name): the baselines' and the optimizer's judge (`outcome_of_track`; they
    fly no wind — W8 decides), the Training sets' readings (`read_flown`, the view).
  - **The observed baseline (the user 2026-11-20: "换成风场空速"; built on branch `wind-w7-observed`).**
    `judge.field_wind.observed_field_airspeed`: the crossing's ground speed along the runway course (the event records
    no track) less the field's wind at the record's landing time and the threshold's MSL elevation, its length the
    true airspeed, converted there to the indicated airspeed — the computed side's quantity; criterion
    `…_wind_field_indicated_airspeed` (EV3). Where the field knows no wind, the ground-speed proxy, stated per row.
    `evaluate_record(observed_wind=)`, `evaluate_batch(wind_fields=)`; the harvest's `--wind-field-root` replaces
    `--metar-root`; the METAR stays only for a computed record read as a ground speed (EV23). The report stays v9 (the
    user: `crossing_airspeed_estimate_ms` keeps its meaning, the criterion names the method); the Evaluate view's
    tooltip names the method by the criterion (the one frontend line the user allowed). The published observed reports
    change when regenerated (`apps/run_all_evaluations.py`, then the publication): after the merge.
- **Recorded traffic** is unchanged: a recorded aircraft flies its observed ground track.

## 3 Open points

1. Decided 11-20 (W2): a wider window, then the fill from nearby in time; a point the field still does not know is
   refused by name (`NoWindKnown`) — none on the sampled tracks.
2. A random perturbation of the field for the simulator (about the field's own error, 1.5–2.5 m/s): a setting, default
   none.
