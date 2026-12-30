# Recorded traffic of three kinds: arrivals, departures, other traffic

The user's order (2026-11-20): the traffic windows take departure tracks, and the other tracks near the airport, as
RECORDED aircraft (never commanded); the window code adds the two kinds step by step, so that learning can go from
arrivals only to every aircraft in the air. Separation rules for a departure and who answers for a loss with one: not
now (the user, 2026-11-20 — the judge stays as it is). The departure runway: the arrival's assignment, mirrored (the
user: "两者是对称的").

## Status

| Step | What | State |
|---|---|---|
| S1 | Departure screen and runway assignment (`simulation/final_approach`), with its audit on the six airports | done d6d95049 (`depart.py`, `departure_audit.py`; audit `data/recorded_traffic_kinds_20261120/departure_audit.json`) |
| S2 | Rosters `departures/` and `other/` beside `arrivals/` (harvest, read-time, manifest-only) | done 5b60ecbd (`harvest/recorded_kinds.py`, TD31; rosters `data/recorded_traffic_kinds_20261120_r2/rosters/`, 37483047) |
| S3 | The seam: datum (HAE → MSL) and identity of the two kinds (`flight_scenarios`) | done f2ebafe1 (`identity.recorded_key`, `datum.recorded_to_msl`) |
| S4 | The recorded-traffic artefact and its runner (2 s rows, day split, test days sealed) | done c0181c8c (`labeller/recorded_traffic.py`, C41, R104; 6aeaa2d9; v24: `outputs/learning/POOLED/recorded_traffic_20261120_r3/v24_20261101`) |
| S5 | Scene and windows: the setting `recorded_traffic`, `Recorded` by kind, the separation mask's partner prediction by kind | done (`traffic_windows/traffic_levels.py`, `recorded.traffic_track`; compressed windows: the new kinds keep their recorded times, the user 11-20; open: a partner predicted past its last row, §3 item 4) |
| S6 | Census before any training: losses with the new kinds, recorded against recorded and under a current model | done 728b2ca0 (R105; §4; `outputs/learning/POOLED/multi/recorded_traffic_census_d309_r7_20261120/`); the gate is the user's reading (§4) |
| S7 | The optimizer: a recorded non-arrival is no landing slot | built 11-20 on branch `recorded-s7` (3575469f, on `separation-s9`); waits for the user's merge |
| S8 | The views (Training, Solve) draw the kinds — only with the user's permission (frontend/backend rule) | Training: done 715fe76f (the user 2026-11-22: departures in a grey of their own, `#78716c`; level `all` still refused); Solve: arrivals only |
| S9 | The separation judge reads JO 7110.65's departure rules (3-9, 3-10, 5-8) for a pair with a departure (the user, 2026-11-20) | built 11-20 on branch `separation-s9` (§5); the rules' text `docs/literature/arrival_separation/departure_rules.md` (0ade2f3e); waits for review, the census again (§5), the user's merge |
| S10 | A departure's lift-off estimated from its samples, not taken at the ground flag's turn; one roll time for the judge (the user, 2026-11-22) | done, merged into two-tier2 9598eec1 (§5, §8): `harvest/liftoff.py`, rosters `harvest-departures-v2` in `data/recorded_traffic_kinds_20261122_r2/rosters/` with the audit `liftoff_audit.json` beside them (the first rosters deleted by the user, 2026-11-22), artefact `outputs/learning/POOLED/recorded_traffic_20261122/v27_v2_liftoff`; the judge reads 5-8-4 at the roll start and 3-10-3 a2; census §8 |
| S11 | The tower's runway rules for a departure and an arrival on other runways (the user, 2026-11-23, after readout §13 of `2026-11-22_c_departures_small_lr.zh.md`): 5-8-4 on wide parallels where 5-8-5 does not hold; 3-10-4 a for crossing flight paths; 5-8-5 d | built on branch `departure-s11` (36ef2b88, reviewed, full suites pass); waits for the user's merge (§5) |
| S12 | A departure enters the scene before its lift-off (the user 2026-11-23/24): 10 min before its roll start at a holding point beside its runway, then its 32 s roll, under the judge contract `ifr-departures-v3`; the model reads its time to lift-off (`post-edges-v3`) | built on branch `departures-early` (§9); the mask and the optimizer refuse v3 by name until built for it (the user 2026-11-24) |

## 1 What is in the data today (verified 2026-11-20)

- The harvest asks OpenSky for every state vector in a 30 km box around the airport, by time chunk
  (`harvest/runner.py:198`, no `airport=` filter), so departures and overflights are downloaded with the arrivals.
- The landing screen files every track that did not land as `tracks/not_landing/` (KRDU: 77,033 files);
  `tracks.py:456` starts a new track at lift-off, and the stored track is the last run inside 30 km, so a departure is
  lift-off → 30 km. A stored track holds `[t, lon, lat, alt HAE]`, ground speeds, no departure runway, no on-ground flag.
- A heuristic on 400 `not_landing` tracks per airport (starts low within 5 km, climbs > 500 m, ends > 5 km further
  out) gives about 7.8k (KMSY), 25k (KRDU), 18k (KSJC), 9.6k (KSMF), 14k (KSTL), 31k (KAUS, held-out root) departures —
  as many as the arrivals. No new download is needed.
- From `arrivals/` on, every layer assumes an arrival: the roster, the datum (the landed runway's HAE−MSL), the
  labeller's signals (`runway`, `landing_time_utc`), the day split (the landing day), `Recorded` (`runway_index`,
  `landing_s`, `last_step` = over the threshold), the optimizer (`RecordedFlight` → a landing slot,
  `block.py:202`). `scene.py:22` states the limit: "a departure … is not in the data".

## 2 The design

**Kinds.** `arrival` (today's recorded traffic: the labelled arrivals of the instruction artefact), `departure`
(S1's assignment says `departed`), `other` (every other track of `tracks/` that is in the ring at some time: an
overflight, a landing the arrival roster refused or could not assign, a departure the screen could not assign). A track
is in one kind only; an arrival of the instruction artefact is never `other`, and an arrival the arrival roster lists but
the instruction artefact does not hold (refused or not labelled) is `other` (the S2 roster lists it, the S4 runner
keeps it). A stated limit: a departure's later runs in the ring (a return) are in no kind.

**The departure runway (S1).** The mirror of `assign_runway`: a departure screen (an aligned climb that starts low near
a runway end — the mirror of `LandingScreen`), the FIRST OUTBOUND RUN after lift-off fitted (the mirror of
`_final_inbound_run`: walk forward from the runway, stop on a reversal or a turn), one arg-min over every runway frame
by the median cross-track, the direction of travel deciding the end. Outcomes `departed`, `ambiguous`, `unassignable`,
`not_departure`; facts only, no quality filter (the rule of `final_approach`). Asymmetries, stated: the lift-off point
is along the runway, not at a threshold; ADS-B often starts a departure some height above the runway; an RNAV departure
turns early, so the straight run can be short (its length is recorded; a minimum is S1's audit, not a guess).

**The slice.** Every kind is read inside the arrival slice's ring (25 km about the airport reference point,
`arrival_segment.ENTRY_RADIUS_KM`, with its hysteresis): a departure from its first sample to its exit, an `other` track
for each run inside the ring.

**Seam (S3).** HAE → MSL once at the `flight_scenarios` seam: a departure by its runway's `hae_minus_msl_m`, an
`other` track by the airport's (the geoid at the airport reference point; stated). Identity: a new key namespace per
kind, never colliding with `flight_key` (`id_runway_icao24_landingTime`): a departure `id_D<runway>_icao24_liftoffTime`,
an `other` track `id_X_icao24_entryTime` (names fixed in S3). The day: a departure's lift-off, an `other` track's entry,
by `day_split.operational_day`; a test day is refused on write and read, as for arrivals (C32).

**Artefact (S4).** A new artefact `ts-recorded-traffic-v1` beside the instruction artefact it belongs to (same airports,
splits, row grid: 2 s rows on even UTC seconds, the airport frame), written once by a runner; the instruction artefact
is unchanged. Each track: kind, key, runway (a departure's) or none, its rows. No words: these aircraft are never
commanded.

**Windows (S5).** A campaign and a fixed window set read `recorded_traffic` ∈ `arrivals` < `departures` < `all` (each
level adds a kind: `departures` = arrivals + departures, `all` = + other). Default `arrivals`: the old behaviour (the
standing permission of 2026-10-07); a fixed set records its level and a set of another level is another set (its own
name). The new kinds are never commanded, never drawn by kinds A and D, never the anchor; a compressed window moves
only arrivals; a departure or `other` aircraft keeps its recorded time (the user, 2026-11-20: "keep recorded times"). In the window loop a recorded departure or `other` aircraft is present from its first row to
its last and never "over the threshold"; R = none, G = false. A pair with a departure is judged by JO 7110.65's departure rules
for the minute after its lift-off where they apply (S9, §5), otherwise by the radar rule (3 NM / 1000 ft, `NO_RUNWAY`)
with today's responsibility; a pair with an `other` aircraft by the radar rule. The separation mask's partner
prediction is by kind: an arrival as today; a departure or `other` aircraft holds its track, vertical speed and present
speed (no approach-speed target, no threshold exit) and leaves the scene with its last row.

**Optimizer (S7, built).** `RecordedFlight` gains its kind and a departure's runway; a departure or `other` aircraft
(`layer_window.traffic_flight`: named by its recorded key, R none, no signals read) is traffic to separate from, not a
landing slot (`block.fly_block`) or a landing instant (`check.check_times`, `check.check`); the check hands S9's judge
each aircraft's departure runway, time since lift-off (since its first row) and track; a 5-8-4 loss is an either row
(2 NM or 1000 ft, `rows._EITHER`). The fixed and read modes open a set at its header's level; the windows mode takes
`--recorded-traffic` (default `arrivals`) and stamps it in its config. The evaluation's methods still refuse a level
above `arrivals`.

## 3 Open points

1. **S6 is a gate.** With the judge unchanged, a departure lifting off ahead of an arrival on the same runway is a
   radar-rule loss (< 3 NM, < 1000 ft) that the tower's runway rules (JO 7110.65 3-9, 3-10) allow. A loss present in
   both records counts for nobody (stage D), so recorded-against-recorded losses are excused; how many losses a model's
   flights get from the new kinds is measured before any training at the new levels.
   **Read 2026-11-20 (§4), the user's decisions:** (a) a departure pair is judged by JO 7110.65's departure rules
   (the tower's runway separation, 3-9 and 3-10, and the diverging-course rules after take-off, 5-8), written into the
   one separation judge, before any training at `departures` (step S9); (b) the level `all` is set aside: training goes
   `arrivals` → `departures`; how `other` tracks are judged (VFR, helicopters, low tracks) is decided later. The code of
   `all` stays.
2. Decided 2026-11-20 (the user): in a compressed window the departures and `other` aircraft keep their recorded
   times; only the arrivals move.
3. The views (S8). The Training export takes `arrivals` and `departures` (2026-11-22, 715fe76f; each traffic aircraft
   with its kind) and refuses `all`, and
   the backend's Solve view opens every campaign with arrivals only (`apps/aeroviz_backend/solve/engine.py` passes no
   `recorded_traffic` to `open_context`).
4. The separation mask predicts a departure or `other` partner (R none: track, vertical speed and present speed held,
   no threshold exit) over its whole horizon; it does not yet leave the prediction at its last recorded row (the C++
   `Scene::predict` has no end time). Conservative: a partner may be predicted beyond the ring it leaves.

## 4 The census S6 (measured 2026-11-20)

**What was read.** The runner `recorded_traffic_census` (R105) at each level, on the SELECT days only: the select windows
of stage D's selection readout (the campaign's rule: 100 an airport and span, spans 300/600/1200 s; 1,500 windows at
every level; the arr–arr counts are equal at `arrivals` and `departures` and differ a little at `all`, where a
commanded aircraft opening in a loss left some windows out and others took their places), the separation judge unchanged. Model: D309 round 7 (`multi_d309_least_gap_from_d308_r11_20261115`,
round 7 — the model of the last test read `test_reads_d309_r7_20261118`, its `config.json`), its campaign's settings
(masks: procedure final, general; no go-around, no separation mask), draw 0, under this checkout's code (728b2ca0). At
`arrivals` the read lands 96.19 %, D309 r7's own round readout 96.67 % and the read of 2026-11-18 (R103) 96.63 %: the
difference is the code merged since (executor limits, masks in groups), not the level; the three levels below are read
on one code. Outputs: `outputs/learning/POOLED/multi/recorded_traffic_census_d309_r7_20261120/{arrivals,departures,all}/`
(`census.json`, `config.json`, `SHA256SUMS`); the command: `….run/run.sh`.

**The runway rule (a count only).** A loss of an arrival and a departure, or of two departures, is "allowed" when the
departure's runway (the artefact's assignment) and the arrival's runway in force (R) at that step are one strip, either
end (17L = 35R). It stands for JO 7110.65 3-9/3-10 (a departure ahead of an arrival on the same runway; an arrival and
a departure on the runway) without their distances and times: an upper count of what the tower's rules would allow.
An `other` aircraft is never allowed.

**(a) Recorded against recorded** (every pair of a window on its records; a window's counts are its own, a loss in two
windows counted twice):

| level | pair kind | steps with a loss | losses (pair × step) | runway rule allows | pairs | pairs allowed | windows |
|---|---|---:|---:|---:|---:|---:|---:|
| arrivals | arr–arr | 4,599 | 5,005 | — | 361 | — | 242 |
| departures | arr–arr | 4,599 | 5,005 | — | 361 | — | 242 |
| departures | arr–dep | 8,594 | 8,858 | 4,026 (45 %) | 1,280 | 525 (41 %) | 660 |
| departures | dep–dep | 2,423 | 2,507 | 1,569 (63 %) | 217 | 124 (57 %) | 144 |
| all | arr–arr | 4,615 | 5,039 | — | 368 | — | 249 |
| all | arr–dep | 8,520 | 8,777 | 3,916 (45 %) | 1,273 | 519 (41 %) | 661 |
| all | arr–other | 9,015 | 10,274 | 0 | 881 | 0 | 280 |
| all | dep–dep | 2,423 | 2,507 | 1,569 (63 %) | 217 | 124 (57 %) | 144 |
| all | dep–other | 3,061 | 3,362 | 0 | 370 | 0 | 142 |
| all | other–other | 24,703 | 45,818 | 0 | 2,022 | 0 | 454 |

**(b) Under D309 r7**, the readout (5,847 commanded aircraft; 5,846 at `all`):

| level | landed | lost separation | go-arounds | timeout | landing failed | ground contact | other runway |
|---|---:|---:|---:|---:|---:|---:|---:|
| arrivals | 96.19 % | 3.37 % | 16 | 0.12 % | 0.26 % | 0.02 % | 0 |
| departures | 83.17 % | 15.55 % | 26 | 0.29 % | 0.82 % | 0.12 % | 0 |
| all | 50.05 % | 28.91 % | 362 | 8.86 % | 9.44 % | 2.17 % | 0.51 % |

By airport, landed / lost: arrivals KMSY 97.7/1.9, KRDU 91.3/7.9, KSJC 95.7/3.8, KSMF 99.0/0.8, KSTL 98.6/1.2;
departures 88.5/9.6, 75.0/24.1, 77.2/19.7, 89.1/10.7, 88.8/10.7; all 58.9/18.6, 38.1/37.1, 51.4/40.0, 70.8/18.6,
38.4/25.6.

The losses a commanded aircraft takes, by partner; excused = the same pair loses on the records at that step (counts
for nobody), charged = every other (losses: one a commanded aircraft a step; a loss of two commanded aircraft counted
for each):

| level | partner | excused losses (aircraft) | charged losses (aircraft) | runway rule allows, excused / charged |
|---|---|---:|---:|---:|
| arrivals | commanded | 0 | 1,028 (106) | — |
| arrivals | recorded arrival | 228 (23) | 821 (188) | — |
| departures | commanded | 0 | 1,210 (130) | — |
| departures | recorded arrival | 247 (26) | 876 (203) | — |
| departures | departure | 2,040 (389) | 3,428 (714) | 811 (40 %) / 1,651 (48 %) |
| all | commanded | 0 | 6,236 (555) | — |
| all | recorded arrival | 234 (24) | 1,599 (320) | — |
| all | departure | 1,980 (368) | 3,774 (700) | 769 (39 %) / 1,708 (45 %) |
| all | other | 2,432 (275) | 3,531 (524) | 0 / 0 |

**Reading.** (1) Departures: on the records alone arr–dep losses are 1.8× the arr–arr ones (8,858 vs 5,005), and a
model trained without them loses 15.6 % of its aircraft instead of 3.4 %; 714 of 5,847 aircraft (12 %) are charged a loss
with a departure. Less than half of these losses (45–48 %) are on one strip, so the runway rule alone would not excuse
most of them: the rest are a departure on another runway, or climbing out, within 3 NM and 1000 ft of an arrival —
the radar rule judging a pair the tower may separate by its own rules (e.g. diverging courses, 5-8). (2) `all`: `other`
traffic adds losses (arr–other 10,274; other–other 45,818), and the
model's flying itself breaks (timeouts 8.9 %, landing failed 9.4 %, 362 go-arounds, commanded–commanded losses ×6): its
inputs now hold aircraft it never saw, not only new partners to separate from. (3) As measured, training at a level above
`arrivals` would train mostly against losses the real tower does not count as such; the judge for a departure pair, or
a rule that excuses it, is the user's decision (§3 item 1) before any training at the new levels.

## 5 The departure rules in the judge (S9)

The text and its values: `docs/literature/arrival_separation/departure_rules.md` (JO 7110.65BB Change 3; its §5 lists
the checks J1–J10 that a judge could read). What the one judge (`simulation/traffic_scene/separation.py`) reads, each
point a reading of the text where the data lacks what the text names (stated in the module docstring):

| case | rule | the judge |
|---|---|---|
| a departure and an arrival established on one runway (the same end, or a parallel < 2,500 ft) | 5-8-4 (J6) | the release: the arrival ≥ 2 NM from its threshold at the departure's roll start (S10: the lift-off less 32 s), estimated as its distance now plus its ground speed times the time since the roll start; vertical separation does not count; both answer |
| an arrival over its threshold and a departure off the same runway end | 3-10-3 a2 (J5) | the departure has crossed the runway's end, or is ≥ 6,000 ft (1,829 m) from the threshold (category III for every pair: a departure has no type); both answer |
| a departure and an arrival established on a parallel ≥ 2,500 ft, the departure's track ≥ 30° off the arrival runway's course | 5-8-5 a (J8) | no minimum |
| the same, the departure's track under 30° off (S11) | 5-8-4 (J6): "Except as provided in paragraph 5-8-5" | the release, as on one runway |
| a departure and an arrival established on runways of other directions whose flight paths cross (S11) | 3-10-4 a (J9) | until the departure has passed the crossing, the arrival stays before it (`crossing_paths`); a crossing at or past the arrival's threshold is judged when the arrival is over it (`crossing_at_threshold`); the departure must precede: an arrival already past the crossing at the departure's roll start is the radar rule's; both answer |
| runways of other directions that do not intersect and diverge ≥ 15° (centrelines meeting behind both thresholds), the departure's track ≥ 30° off the arrival's course (S11) | 5-8-5 d (J8) | no minimum |
| two departures off one runway, tracks diverging ≥ 15° | 5-8-3 a (J3) | 1 NM, unless 1,000 ft vertically; both answer |
| two departures off parallels ≥ 2,500 ft, diverging ≥ 15° | 5-8-3 b (J4) | no minimum |
| every other pair with a departure (an opposite end, paths meeting beyond 10 km, a runway that is no candidate), and every pair after the minute | 5-5-4 (J10) | the radar rule, 3 NM / 1,000 ft (a departure has no runway in force) |

- **When.** A departure rule judges a pair from the departure's lift-off for 60 s (5-8-4's "within 1 minute after
  takeoff"; two departures: from the later lift-off); then the radar rule (J10's choice, the minute rather than 1 NM
  beyond the runway end: both are in the text; the minute needs no runway-end geometry).
- **Lift-off and roll start.** The lift-off is estimated from the departure's samples (S10, §8); the roll start is the
  lift-off less one roll time, 32 s, for every departure (the user, 2026-11-22). 5-8-4 NOTE 1 places the 2 NM at the
  roll start: "This separation is determined at the time the departing aircraft commences takeoff roll." Placed at the
  lift-off it would be STRICTER, not lenient (the arrival is nearer the runway by then; the literature note's §5 said
  lenient, corrected 2026-11-22). The arrival's distance at the roll start is estimated from its distance and ground
  speed now (a straight-in at a steady speed); it is checked at every step of the minute.
- **Runways.** By `Separation.relation` of the departure runway (S1's ident) and the arrival's runway in force: the
  candidates' parallels (SINGLE < 2,500 ft; DEPENDENT / INDEPENDENT ≥ 2,500 ft); runways of other directions by their
  geometry (S11: crossing paths, diverging runways); an opposite end or a departure runway that is no candidate is none
  of them (the radar rule).
- **Not judged** (no data for them): the wake intervals (3-9-6 e–k, 3-9-7; timed from the leader's roll start), the
  same-runway release distances at the roll start (3-9-6 a, J1), a departure released behind an arrival on an
  intersecting or converging runway (3-9-8, 3-9-9: the departures are replayed), a departure behind a landing (3-9-6 b, J7: an arrival leaves the scene at its threshold), an RNAV SID's
  10° (5-8-3 c), the missed approach course (5-8-5: the runway's course stands for it) and the thresholds' stagger.
- **Who answers.** The departure rules make both aircraft of a pair responsible (the tower separates the pair); the
  caller applies its own rule (a recorded aircraft answers for nothing).
- **3-10-3 a2 (J5)** is judged at each step an arrival is over its threshold (S10). Under 5-8-4's release reading the
  rows before no longer hold an arrival 2 NM from a departure (the release looks back at the roll start), so this rule
  can now change an answer. It binds a pair of RECORDED aircraft only: a commanded aircraft over its threshold answers
  for nothing (the campaign loop, the evaluation, the optimizer's check), so it never charges the model, and the
  optimizer has no row for it.
- **3-10-4 (S11).** Radar separation is one form the order allows, not the only one (5-5-1: "Radar separation may be
  applied between … an aircraft taking off and another radar identified aircraft"); the tower's runway rule stands for
  it on crossing paths (the user's choice of direction 1, 2026-11-23). Readings (Claude's): a flight path is the
  runway's centreline, an arrival's from 10 km before its threshold to 10 km past its runway's end (the missed approach on
  the runway's course), a departure's from its threshold to 10 km past its end (`FLIGHT_PATH_M`; it covers about 5 km
  in its minute); "airborne and turning to avert any conflict" is not read (stricter); 3-10-4 c's wake intervals are not
  judged (a departure has no type). The candidates reach the judge as `Traffic.runway_lines`
  (`traffic_windows.judge.traffic`). Measured: readout §14 of `2026-11-22_c_departures_small_lr.zh.md` (stage C r20,
  select, one draw: landed 840 → 851, departure losses 72 → 60).
- **The optimizer** (`optimization/traffic/rows.py`, S10): the release is its own row family, `release`: the commanded
  aircraft's distance before its threshold plus its speed times the time since the departure's roll start ≥ 2 NM with
  the margin, at the nodes near the loss (the judge's estimate, as a row); no longer the "either" row. S11: a
  `crossing_paths` loss is the family `crossing` (the commanded aircraft's distance before its threshold ≥ the crossing's,
  with the margin); `crossing_at_threshold` has no row (a commanded aircraft over its threshold answers for nothing).
- **The scene.** `Recorded.departure_runway` (from the recorded-traffic artefact) → `Aircraft` / `AircraftAt`
  (`departure_runway`, `since_liftoff_s`) → `traffic_windows.judge.traffic` → `Traffic` (with every aircraft's track).
  A scene without departures (the optimizer, `arrivals`) is judged as before.
- **Open.** The separation mask (`vocabulary.masks.separation`, its C++ `RowJudge`) still predicts a departure partner
  under the radar rule: stricter than the judge, so it forbids words the judge would allow (to be aligned before a
  campaign at `departures` relies on the mask).
- **The census under the new judge (measured 2026-11-20).** §4's read at `departures` again, the same select windows
  (1,500), model, settings and draw, on branch `separation-s9` (660d2fd0); outputs
  `outputs/learning/POOLED/multi/recorded_traffic_census_d309_r7_s9_20261120/departures/` (the command: `….run/run.sh`).
  The "allowed" column is still §4's runway-rule count.

| | §4 (radar rule) | S9 (departure rules) |
|---|---:|---:|
| records arr–dep: losses / pairs / windows | 8,858 / 1,280 / 660 | 5,207 / 870 / 509 |
| records dep–dep: losses / pairs / windows | 2,507 / 217 / 144 | 1,181 / 123 / 101 |
| records arr–arr (unchanged rule) | 5,005 | 5,005 |
| D309 r7 landed / lost separation (of 5,847 / 5,849) | 83.17 % / 15.55 % | 83.62 % / 15.15 % |
| charged losses with a departure (aircraft) | 3,428 (714) | 2,839 (691) |
| excused losses with a departure (aircraft) | 2,040 (389) | 552 (72) |

  **Reading.** On the records the rules remove 41 % of the arr–dep losses and 53 % of the dep–dep ones: the rest are
  pairs the text separates by the radar rule (after the minute, an opposite or crossing runway, or a departure track
  under 30° off a parallel's course). Under D309 r7 almost nothing changes (lost 15.55 → 15.15 %, 691 aircraft still
  charged a loss with a departure): the model was trained without departures, so it flies into their path where no
  rule excuses it; fewer losses are excused because fewer recorded pairs lose. The gap to `arrivals` (3.37 %) is now
  the model's to close by training at `departures`, not the judge's.


## 6 The census on stage C's current model (2026-11-22)

The user, 2026-11-22: departures in the training data, step by step — the artefact of the current instruction
artefact, the census on the current model, then the user's decision on training. Only the traffic windows change: the
artefact is its own directory, read as recorded aircraft when the scenes are built; the labelling (v27) and the
single-aircraft data are not touched.

- **Artefact.** `outputs/learning/POOLED/recorded_traffic_20261122/v27_20261121` (R104, read-only): the same counts as
  v24's in every airport, kind and split.
- **Read.** R105 on stage C (merged d5b83cf8): campaign `post_grpo_c_ocs_lr13_from_terrain_r11_20261122` round 11, the
  select readout's 1,000 windows (200 an airport) at `arrivals` and at `departures`, draw 0, OMP 1, the S9 judge.
  Outputs `outputs/learning/POOLED/post/recorded_traffic_census_c_ocs_r11_20261122/{arrivals,departures}/` (read-only;
  logs in `….run/`). At `arrivals` the readout is the round's own (`readout_is_rounds`: true).

| | arrivals | departures |
|---|---:|---:|
| landed | 90.9 % | 85.3 % |
| lost separation | 7.9 % | 13.7 % |
| losses with an arrival: records too / model only | 8 / 71 | 6 / 69 |
| losses with a departure: records too / model only | — | 32 / 30 |
| records: arr–dep losses / pairs / windows | — | 1,607 / 268 / 211 |
| records: dep–dep losses / pairs / windows | — | 226 / 40 / 34 |

By airport, landed / lost (%): arrivals KMSY 93.5/4.0, KRDU 79.5/18.5, KSJC 92.5/7.0, KSMF 93.5/6.5, KSTL 95.5/3.5;
departures 91.5/8.0, 74.5/24.0, 80.5/18.5, 90.5/9.0, 89.5/9.0.

**Reading.** Departures add 5.8 points of lost separation (62 windows end in a loss with a departure). Half of them
(32) are pairs the records lose at that step too: the recorded departure and the recorded arrival were that close in
reality, under the S9 rules. Stage C charges them all (it excuses nothing). KSJC takes the most (+11.5 points).

## 7 Who answers for a loss with a recorded aircraft: the setting `recorded_losses` (2026-11-22)

The user, 2026-11-22: "d也改成不豁免 否则永远学不会避让recorded航迹", for stage C and stage D alike, as a new campaign
setting whose default is the old behaviour (merged 8e25925e; `traffic_windows.answering.every_recorded_loss`).

- `by_rules` (the default, every campaign before it): stage C's commanded aircraft answers only where the separation
  rules make it responsible; stage D also where only the recorded aircraft is responsible and the records kept their
  separation (`records_kept`), never where the records lose it too (`recorded_only`, excused).
- `commanded` (`--recorded-losses commanded`): the commanded aircraft answers for every loss it has with a recorded
  aircraft, whatever the rules and the records say; a loss of two commanded aircraft keeps the rules. The separation
  mask then predicts every recorded partner (`either`), as stage D's mask did.
- One place: the window loop (`LoopInputs.recorded_losses` from the context); every reader of a campaign opens its
  context with the campaign's own setting. The evaluation's window judge (`apps/evaluation/windows`) keeps stage D's
  rule: a list read's lost-separation count of a `commanded` campaign is higher than that judge's.

## 8 A departure's lift-off and its roll (S10, 2026-11-22)

**Why.** `tracks` starts a departure where OpenSky's ground flag turns false (S1). That is not the lift-off: at KMSY,
KSJC, KSMF and KSTL most stored tracks start on the runway mid-roll (median 2 m above it at 49 m/s) and lift off a
median 9–18 s later; at KRDU 99 % start in the air (median 56 m up). The samples before the flag turned are not stored
(none of 1,500 KSJC departures has an earlier track of its aircraft ending within 60 s of it). So S9's minute started
up to 18 s before the lift-off, and the roll start, which 5-8-4 is timed from, was not known at all.

**The lift-off** (`harvest/liftoff.py`, in the departure roster, schema `harvest-departures-v2`):

- a track that starts with a ground run (heights level within 12 m near the runway, ≥ 3 samples over ≥ 3 s): the
  run's last sample. A stated, unmeasured bias: late by up to some 3 s (the heights come in 25 ft steps, so the first
  seconds of the climb stay inside the run), plus up to one sample;
- otherwise a straight climb line through the first 10 s, traced back to the runway's elevation; checked on the
  ground-run tracks cut at 60 m: a median 1.2 s after their lift-off (10–90 %: −0.6 to +3.3 s);
- neither: counted out (`no_liftoff_estimate`, 700 of 74,115 departures, mostly a reception gap of ~10 s after the
  first sample; KRDU 303, KSTL 305).

The slice starts at the lift-off (or the first sample after it); the recorded-traffic artefact (`ts-recorded-traffic-v2`)
carries each departure's `liftoff_utc`, and the time since lift-off (S9's minute) is counted from it, in the scenes and
in the optimizer's check.

**The roll** (the user, 2026-11-22: one value for every departure). The roll's first half is not stored. 27 tracks hold
a nearly complete jet roll (first speed ≤ 20 m/s, lift-off ≥ 60 m/s): roll time median 32.0 s, 10–90 % 20–43 s. A
roll extrapolated per track from its second half at constant acceleration is a third too long (median × 1.32); with
the unseen start modelled from the complete rolls its error stays about ±10 s, no better than one value. The judge uses
32 s: the roll start is the lift-off less 32 s.

| airport | ground run | climb back | counted out | lift-off after the first sample (median) |
|---|---:|---:|---:|---|
| KMSY | 7,396 | 561 | 32 | 15 s |
| KRDU | 166 | 23,376 | 303 | 4 s before it |
| KSJC | 15,476 | 1,424 | 16 | 16 s |
| KSMF | 9,208 | 543 | 44 | 18 s |
| KSTL | 9,748 | 5,517 | 305 | 9 s |

**The census again (S10, 2026-11-22).** §6's read at `departures` (stage C r11, the same 1,000 select windows, draw 0,
OMP 1) on branch `departure-roll-start` (d361ed5b): the rosters `data/recorded_traffic_kinds_20261122_r2/rosters/`
(the climb line now needs 1 m/s: 853 of 73,415 departures counted out, was 700; the first rosters of 2026-11-22 were
deleted by the user; the audit, rerun on these rosters, gives the same numbers), the artefact `outputs/learning/POOLED/recorded_traffic_20261122/v27_v2_liftoff`, the census
`outputs/learning/POOLED/post/recorded_traffic_census_c_ocs_r11_s10_20261122/departures/` (read-only; log in `….run/`).
Both changes act together (the lift-off and the judge); `arrivals` is untouched by either (no departure in its scenes).

| `departures` | §6 (S9 judge, lift-off at the first sample) | S10 |
|---|---:|---:|
| landed | 85.3 % | 88.3 % |
| lost separation | 13.7 % | 10.8 % |
| losses with a departure: records too / model only | 32 / 30 | 9 / 24 |
| records: arr–dep losses / pairs / windows | 1,607 / 268 / 211 | 1,011 / 199 / 157 |
| records: dep–dep losses / pairs / windows | 226 / 40 / 34 | 176 / 35 / 31 |

By airport, landed / lost (%): KMSY 93.5/6.0, KRDU 76.5/22.5, KSJC 88.0/11.0, KSMF 91.0/8.5, KSTL 92.5/6.0 (§6:
91.5/8.0, 74.5/24.0, 80.5/18.5, 90.5/9.0, 89.5/9.0); `arrivals` 90.9 / 7.9 %.

**Reading.** Departures now add 2.9 points of lost separation (§6: 5.8). Most of the fall is losses the records lose
too (32 → 9): a departure released with the arrival 2 NM out at its roll start was charged under the old reading as
the two closed up. KSJC falls most (18.5 → 11.0 %). 24 windows still end in a loss the model alone makes with a
departure.

## 9 A departure before its lift-off (S12, the user 2026-11-23/24)

Why: the model never saw a departure before it lifted off, about half a minute before the arrival landed (readout
`2026-11-22_c_departures_small_lr.zh.md` §8, §16; `notes/departures_handover.zh.md` §2), so it could not avoid one.

- **When it enters.** `DEPARTURE_HOLDING_S` = 600 s before its roll start (its estimated lift-off less
  `DEPARTURE_ROLL_S`; the user 2026-11-24: a tower knows its departures well before they roll). A scene is one
  timeline for every window of an airport, so the entry is the aircraft's own, not each window's start: in a window of
  the mean length (340–400 s) a departure that rolls in the window is there from its start, and one rolling up to
  10 min after it is there, holding.
- **Its rows are constructed at read time** (`traffic_windows.recorded.ground_rows`, called by `traffic_track` only
  when the scene's contract has a holding time; the artefact is unchanged), on its record's 2 s grid:
  - until its roll start: at its holding point, `HOLDING_OFFSET_M` (250 ft) right of its runway's threshold (a runway
    end of the airport; the threshold's elevation, a candidate's, else the field's), speed 0 — not on the runway;
  - its roll: from the threshold along the centreline, uniformly accelerated over `DEPARTURE_ROLL_S`, to its lift-off
    point: its row 0's place along the course less its speed at row 0 times the seconds between lift-off and row 0;
  - from the lift-off to its row 0: straight, its height from the threshold's to row 0's.
- **Where the lift-off estimate and the record disagree** (the point above is not past the threshold: 0.4 % of the
  departures of `v27_v2_liftoff`, mostly KRDU's slow first rows and KMSY's long climb-backs) the lift-off point is row
  0's place along the course. **A record beginning before its runway's threshold** (0.1 %: train 60 of 45,307, select
  6 of 7,200, val 17 of 10,946) keeps its record's rows alone, entering at its row 0 as under v2; the scene's builder
  prints the count.
- Measured on `v27_v2_liftoff` (every departure of train, select and val): the constructed roll and airborne rows'
  largest speed per departure has median 100 m/s and 99th percentile 164 m/s; the step from the holding point to the
  threshold is one row of 76 m (38 m/s).
- **Judged** under `ifr-departures-v3` (judge_rules.md §2, §3): holding, no rule (J17); rolling, the release rules as
  v2, 3-10-3 a and 3-10-4 a at the threshold (J19, J20), no other minimum on the ground (J18).
- **Read by the model** as `since_liftoff` (`post-edges-v3`, prior.md §1): its time since its lift-off over 600 s,
  negative before it.
- **Not built yet** (the user 2026-11-24: refused by name until then): the separation mask's rule 104 and the
  optimizer. The views draw a departure's rows as they draw its record (frontend unchanged; whether to draw the ground
  rows is the user's decision, handover §6).

