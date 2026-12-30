# 38 — The Solve view

The Solve task replaces the Optimize task. The user places aircraft in a scene cut from a multi-aircraft window, edits
their starts, and solves the scene with the optimizer or with the two-tier model. Source of the order: the user,
2026-11-02 and the answers of the same day (U1–U6 below).

## 0. Status

| Stage | What | State | Commit |
|---|---|---|---|
| SV1 | `Move` gains an east/north shift (two-tier `autopilot/start.py`) | done | 64a4d0df |
| SV2 | Backend: scenes and one scene (select days, the airports of the line) | done | 4238e862 |
| SV3 | Backend: two-tier solve worker (base, single-aircraft control, multi-aircraft control), pinned runway mask | done | 4238e862 |
| SV4 | The optimizer flies the same edited scene (single, one controlled, all controlled): backend job + the Solve panel for both solvers | done: two review rounds (1 S1 + 2 S2 fixed), browser check passed | this commit |
| SV5 | Frontend: Optimize → Solve, mode and solver, scene picker, aircraft list, inspector, map editor, entry strip | done: two review rounds (5 + 1 S2 fixed), browser check passed; whole frontend suite green but one test already failing on the base (code-health-followups) | 97ee58d9 |
| SV6 | Browser check, viewer reference, CHANGELOG, CLAUDE.md lines | done | 97ee58d9 |
| SV7 | Delete the old multi-aircraft job panel and its backend (O6) | done: two review rounds (1 S2 fixed), browser check passed | aaac4a50 |
| SV8 | A drag of a start left extra aircraft models (user, 2026-11-03): the editing layer is one data source, its entities with an id updated in place (`placeEntity`); sources added and removed by `addDataSourceUntilRemoved` | done: two review rounds (1 S1 fixed: handles), two browser checks | this commit |
| SV9 | One lookup of an instant on a track and one pose of a drawn aircraft for the whole viewer (user, 2026-11-03; AV54): Solve's models move and turn linearly between rows and stay where they ended; its bank waits for the answer's attitude (O7) | done: two review rounds (1 S2 fixed: the Fly readout tests), tests of the changed modules green | b910d133 |
| SV10 | The dock in four steps and one editor of the initial state (user, 2026-11-03): scene as one line, aircraft read-only, the editor opened by a button only (start state, edit, runway, entry lanes), collapsed by a solve, closed by ✕; globe handles only while it is open; the bottom bar plays only an answer | done: two review rounds (2 S2 fixed: the editor's start state showed an edit the mode does not fly; three rules untested), browser check passed | ab1b53ba |
| SV11 | Three findings of SV10's browser check (user, 2026-11-03): the camera frames into the area the panels leave free (`data-covers-globe` + `coveredInsets`, `frameTrajectoryCamera` ``insets``) — a new scene, the editor opening, an answer; landing labels within 4 km (one threshold, parallel runways) stack in landing order and show from the landing, when a landed aircraft's own label goes; the playback follows Auto-replay | done: two review rounds (1 S2 fixed: no reframe when the editor opened over an answer), two browser checks; the label fix after them a small change | c54f7865 |
| SV12 | (user, 2026-11-03) the computing time shown for the two-tier model as for the optimizer; a Labels switch for every label text on the globe | done: one review round (no S1/S2), browser check passed | e6c92a41 |
| SV13 | O7 (user, 2026-11-03): every commanded aircraft is drawn in the attitude Learning draws (`training_attitude`), computed by the backend: the two-tier model's flown rows from the executor's record (the C/D export's own block, `post_training_export.sentence_payload`), its observed rows in the observed flight's attitude, the optimizer's from its plant's actuators; no model or optimizer code changed | done: two review rounds (2 S2 fixed: `computeS` counted the drawing; the attitude rules untested), browser check passed (the two-tier bank comes in 2–3-row peaks, as the executor rolls at 15°/s from bank 0 at its start; the optimizer's smooth) | 3e5d3829 |
| SV14 | O8 (user, 2026-11-03: "非控制飞机 画成点 这个要统一 不仅是在这里"): an aircraft no one controls is a point in every view — one look (`scene/aircraftPoint.ts`) for Learning's window traffic, Solve's recorded traffic (`drawnTrack` deleted; in the One in traffic preview the scene's other aircraft too) and a comparison's recorded neighbours (AV55) | done: one review round (1 S2 fixed: the recorded point's clock and label rules untested), browser check passed (Solve and a published M1 comparison); the preview's points after it, a small change | cbecedb8 |
| SV15 | O9 (user, 2026-11-03: "改"): a taken-over aircraft's flown block starts at the end of its given rows — `post_training_export.sentence_payload` (`flownFromRow`, the halted aircraft's `last`, the judge given only the words after the given rows), Solve's head rows from `flownFromRow`, Learning's reader checks first predicted step + given rows and counts replay cycles, envelope rows and words not reached from the executor's start (`givenRows`, `closedFlownStartS`) | done: two review rounds (round 1: 1 S2 fixed — the words were judged and read K rows late), backend, export and frontend tests | this commit |
| SV16 | (user, 2026-11-04: "Collocation 方法, 每段 segment 数, IPOPT 迭代上限, State substeps … 要注意ui设计好 不要搞得太臃肿") the optimizer's settings on the page: the collocation method (Hermite–Simpson default, trapezoidal, RK4) on one line, the mesh (segments a leg, substeps or auto) and IPOPT's cap folded under one **Mesh** chip; every field required in `POST /solve/optimize`, read at the route before the line is asked (`solve/optimizer_settings.py`), the library's solve keywords; the page's defaults a mirror of the library's (pinned) | done: one review round (1 S2 fixed: a test that the job flies the spec's settings, checked to fail when they are dropped), browser check passed (a trapezoidal run's request carried its settings; the block fits the 194 px dock) | this commit |

Branch `solve-view`, worktree `.claude/worktrees/solve-view`, from `origin/two-tier2` baaa8f3c; `origin/two-tier2` merged
in at 1f385bf1 (D268's campaign setting `windows_per_piece`, which D264's record carries since its resume of 22:01 UTC). Both C++ modules are
built in the worktree. The user merges. Each stage gets one review before its commit (root CLAUDE.md "Code review").
Tests run at low priority beside the running campaigns: changed modules only, `nice -n 19`, few workers.

Measured (KRDU, select days, CPU one thread, `nice`): a line opens in 39–45 s at 2.66 GB resident with the labeller's and the executor's checks, 6.1 s without them (the user 2026-11-04: the Solve view runs none at its start, as the live segments do not, D73, A43; the rest: geoid offsets 2.1 s, fault rows 1.5 s, two models 1.4 s); 1,914 scenes of
600 s listed in 0.6 s; a solve takes 0.4–0.6 s alone, 1.3–1.5 s for three aircraft together. A free edit asked at
(36.0523243, −78.6437388, 1620.7 m) is flown from exactly that point; a joiner shifted −40 s starts 40.0 s earlier.
The optimizer (KRDU, DAL822's scene of 600 s, 3 aircraft, one taken over): Single 3.0 s, One in traffic 2.5 s, All in
traffic 122 s (the anchor turned 10°, the joiner −40 s and pinned to 23L: it starts at 116 s and lands on 23L); the
flown start equals the drawn start to 1e-7°.

## 1. Decisions

| ID | Decision | Source |
|---|---|---|
| U1 | The tab "Optimize" becomes "Solve". | User, note line 44 |
| U2 | Three modes: **Single aircraft** (no other aircraft), **Multi-aircraft, one controlled** (the others fly their records), **Multi-aircraft, all controlled**. A single-aircraft scene is one aircraft drawn at random from a window. | User, 2026-11-02 |
| U3 | Every scene comes from a multi-aircraft window. | User, note line 44 |
| U4 | Two solver families: the optimizer and the two-tier model. The two-tier model offers three models: **Base model**, **Single-aircraft control model**, **Multi-aircraft control model**. The frontend shows no stage letter, round, artefact or vocabulary version: the backend's model registry (`apps/aeroviz_backend/solve/models.json`) maps each name to its checkpoint. The user asked for both lines (B21/v19 and base A/v24); only base A/v24 is registered (O4). | User, 2026-11-02 |
| U5 | Start editing has two levels. **Trained range** (default): only the changes the model saw in training. **Free editing** (a switch): position, heading, height, speed and entry time freely. A free start is marked when it leaves the trained range. | User, 2026-11-02 |
| U6 | The target state is the runway only. No landing time, no landing order. | User, 2026-11-02 |
| U7 | `Move` gains an east/north shift, default 0 (no shift: the start is the same bit for bit). | User, 2026-11-02 |
| U8 | A runway the user pins is enforced on the two-tier model by a mask on the runway column (an option of the window loop, default none: the loop is the same bit for bit). Unpinned, the model chooses. | User, 2026-11-02 |
| U9 | The multi-aircraft control model of the base A line is D264's newest finished round until the user chooses a round; the registry names the round. | User, 2026-11-02 |

Claude's decisions inside these (the user may change them):

| ID | Decision | Why |
|---|---|---|
| C1 | Scenes come from the **select days** only. | Test days are sealed (C32). Val reads are spent one at a time (outline D85). Select days are what every campaign readout reads; they are few (9 days), so the worker opens fast. |
| C2 | The trained range: a turn about the airport reference within ±15°, a height change within ±300 m, a speed scale within 1 ± 0.1 (window B, post-training D123); an entry-time shift by whole Δ = 4 s within ±120 s (window D, D103). | The ranges the models saw. |
| C3 | Free editing = the trained edit's turn about the airport reference, to the new heading, then a shift to the new position (`start.turned_about_reference`, the one turn both use), a height change, a speed scale, an entry-time shift by whole Δ. The 16 s of observed history keep the recorded shape. | No invented history. One transform for both levels. |
| C4 | Every model may fly in every mode. Each mode has a default model: Single → Base, One controlled → Single-aircraft control, All controlled → Multi-aircraft control. | The user named the models after the modes. |
| C5 | The two-tier solve runs in one resident worker process for each model line, on the CPU, at low priority. | Opening the artefact and the executor takes ~30 s; the model needs no GPU (≈ 20 ms a row). The campaigns keep the GPU. |
| C6 | The optimizer flies the scene the page draws: each commanded aircraft starts at the page's start (the executor's start rule with its edit) at the time it is commanded; a taken-over aircraft at t0 from its record; its target is its runway's threshold (the pinned one when pinned) as the constrained batch builds it. | "The start it draws is the start it flies", for both solvers. |
| C7 | The optimizer's modes are its own: single = its baseline solve alone; One in traffic = M1's loop in the recorded traffic; All in traffic = M2 (first-come slots, then the loop). An aircraft without a flight model, or without a solution, flies its record and is listed as not flown. | No optimizer code changes (the user, 2026-11-02: frontend and backend only). |
| C8 | The optimizer's recorded traffic is the arrivals roster of the scene's split days (filtered on the roster before a track opens); the two-tier scene's is the instruction artefact's flights. Each flown aircraft is judged by the optimizer's own judge (IFR) against all the others as flown; its first loss it answers for is drawn. Its outcome is the evaluation's verdict on its replay record (pass → landed, fail → landing failed; `optimizer_job.landing`), on the runway's context and with no wind, as the two-tier answer's (`landing_judge.landing_verdict`); its landing time is the evaluation's crossing (2026-11-03, the optimizer audit; before, every flown aircraft read "landed" by construction). | Since architecture step 4.5e (2026-11-14) both sides read the same scene: the worker makes the optimizer's window from the edited layer window (`traffic.layer_window`), the job reads no roster (before: the arrivals roster, which differed in flights the labeller refused). |
| C9 | An optimizer solve is a job (a process of its own, `nice` 10, one solver thread), one at a time for the backend; the page asks every 2 s, shows the phase and the aircraft done, and can cancel. Any change of the scene, mode, solver or edits cancels it. | casadi is not thread-safe; a scene of several aircraft takes minutes. |

## 2. Data

**A scene** = one real window of the select days (`traffic_windows.scene.real_windows`, stage C), widened to a span L ∈ {300,
600, 1200} s by stage D's rule (`traffic_windows.multi.aligned`, D232). Its aircraft: the anchor (role `anchor`: the scene's
clock, its entry never moves), the joiners (`joins`: row 0 in [anchor row 0, + L)), the aircraft in the air at t0
(`takenOver`: flies its record to t0, then is commanded in mode multiAll; never edited). Every other arrival of the
same airport and split is recorded traffic (pink).

**The modes.** `single`: the controlled aircraft's real window with no other flight. `multiOne`: the controlled
aircraft's real window; the others fly their records and take an entry shift only. `multiAll`: the scene; every
aircraft but the taken-over ones takes an edit, the joiners an entry shift inside [0, L).

**An aircraft's start** = the state at its first predicted step (16 s after its row 0), read by the executor's start
rule from its observed rows: lat, lon, height MSL, compass heading, ground speed, path angle.

**An edit** of one aircraft, as the page sends it (every field required; the worker refuses any other):

```
trained: {"kind": "trained", "turnDeg", "heightM", "speedScale", "entryShiftS", "runway": null | "<ident>"}
free:    {"kind": "free", "latDeg", "lonDeg", "headingDeg", "heightMslM", "speedMps", "entryShiftS", "runway"}
```

A trained edit is refused outside the trained range (C2). A free edit is converted to a `Move` (C3). The page draws an
edit with the airport frame's own projection (the scene's `reference`: lat0, lon0, metres per degree), so the start it
draws is the start the backend flies; the observed rows are drawn moved as `moved_signals` moves them.

## 3. Backend

One worker process for each model line (`solve/worker.py`, JSON lines on stdin/stdout, `nice` 10, one torch thread),
started by `POST /solve/open`, closed after 30 min idle by a reaper thread and when the backend stops
(`solve/service.py`). The registry `solve/models.json` names each line's two campaigns and rounds; the base model is
the single-control campaign's base.

- `GET /solve/lines` — each line: id, label, state (`closed | opening | ready | failed`), error, airports.
- `POST /solve/open {line}` — start its worker (a failed or stopped one again).
- `GET /solve/scenes?line=&airport=&span=` — anchor, callsign, type, row 0 UTC, aircraft, taken over, runways.
- `GET /solve/scene?line=&anchor=&span=` — the aircraft (role, entry offset, start, observed rows), candidates (with
  HAE − MSL), trained range, recorded traffic, the frame's reference.
- `POST /solve/run {line, mode, anchor, spanS, model, controlled, edits, seed}` — each aircraft's track from its row 0
  (UTC s, lat/lon/MSL) with its attitude at each point (below), outcome, landing (runway, UTC), loss of separation (UTC,
  other aircraft), whether its start was in the trained range; the recorded traffic.

**The attitude** (`attitude`: `headingDeg`, `pathAngleDeg`, `bankRightDeg`, `attackDeg`, one value a point, as a Training
file writes it: `training_attitude.attitude_payload`; bank and attack null for a flight without an airframe) is computed
by the ONE function Learning uses, `training_attitude.attitude`, from three sources:

- the two-tier model's rows from the executor's first state (the first predicted step; t0 for a taken-over aircraft): the
  executor's own record after the window loop (`executor.flown()`), through the stage C/D Training export's block
  (`post_training_export.sentence_payload` → `training_export.flown_sentence`: the 2 s rows, positions unrounded, the
  bank and load factor the actuators reached). Inside one window the loop never joins batches (`together`), so a flight's
  place in the loop is its place in the executor. Checked on the November line (KRDU): every row equals the loop's own
  states to 0.000 m (all in traffic with a taken-over aircraft; single with a 10° turn; one in traffic); the track ends at
  the judged end (one row before the loop's last, as the export draws it);
- its rows before that (observed, as the start moved them): the observed flight's attitude
  (`training_attitude.observed_attitudes`, the series rebuilt from the arrivals: 1.2 s for the first call, 0.1 s a
  flight; kept per flight for the line's life) at the signal rows `firstRow + i`, the heading turned by the edit's turn;
  the bank and path angle are the record's (a height or speed edit moves them a little; the user accepted it). The
  heading at the seam to the flown rows: 0.0–2.7° apart (the start rule's trailing fit), 0.0° with a 10° turn;
- the optimizer's states: its record's `controls` (the actuators reached at each state, `casadi_lag_dynamics`) and the
  airframe it flew (`openap_airframe`, the executor's `openap` row, ordered by `executor.inputs.AeroRow`). Checked on
  FDX1738 alone (KRDU, 3 s): 337 points, bank −2.4…16.8°, path angle −5.9…0.0°, the heading 0.13° (median, max 0.42°)
  from the bearing of the step to the next point.

The recorded traffic carries no attitude: it is drawn as points (O8).

- `POST /solve/optimize {line, mode, anchor, spanS, controlled, edits, settings}` — the settings read first
  (`solve/optimizer_settings.py`: `{fitting: hs | trapezoidal | rk4, nSegPerPhase ≥ 1, stateSubsteps ≥ 1 or null (the
  optimizer's: about a 3 s step, at most 16), maxIterations ≥ 1}`, every field required, 400 by name), then the line
  describes the edited scene (`engine.Line.optimizer_scene`, the same window, edits and refusals as `/solve/run`), a job
  flies it with the settings as every solve's keywords (`solve/optimizer_job.py`, `solve/optimizer_jobs.py`): `{jobId}`,
  409 while a job runs.
- `GET /solve/optimize/<id>` — `{state: running | done | failed | cancelled, progress: {phase, done, total}, error}`
  and, done, `answer`: the two-tier answer's form with `solver: "optimizer"` and `notFlown` ({key, callsign, reason}).
  `POST /solve/optimize/<id>/cancel` stops its process group. Stopping the backend cancels a running job.

404 an unknown line or job, 503 a line not open (with its state), 400 a request refused by name, 500 a worker failure.

## 4. Frontend

- Top bar: the tab reads **Solve** (the mode keeps its name `optimize`, as Learning keeps `training`).
- Dock header (`SolveTaskHeader`): **Mode** Single | One in traffic | All in traffic; **Solver** Two-tier model |
  Optimizer. One panel (`SolvePanel`) serves both: a switch keeps the scene and the edits and drops the answer.
- The dock (`SolvePanel`): the line's state while it opens, then four steps in the order they are done.
  **1 Scene**: once picked, one line (callsign · UTC · aircraft · length) and "Change scene", which opens the list
  (length, an aircraft-count filter, Random, 80 cards a page: callsign · type · runways, UTC, aircraft and how many in
  the air); a pick or "Done" closes it. **2 Aircraft**: a read-only list (colour, callsign, type, entry seconds,
  "controlled", "in air", a pinned runway, "edited" / "untrained"); a click selects; "Edit initial state…" opens the
  editor; its head holds the **Labels** switch (off by default, the user 2026-11-22; every label text on the globe — callsigns, landings, losses, the
  recorded traffic's — while editing and in the answer; points and models stay; a switch during playback redraws
  nothing and keeps the clock). **3 Solve**: **Model** (the mode's default) and **Draw** (the seed) for the two-tier model; for the optimizer
  **Collocation** (Hermite–Simpson, trapezoidal, RK4) and a **Mesh** chip that unfolds one row (segments a leg,
  substeps — auto or 1–16 —, max iterations; its title says them folded), a change dropping the answer; **Solve**;
  while it runs, who computes and for how long, to 0.1 s ("Multi-aircraft control: computing · 1.2 s"; "Optimizer:
  <phase> · k of n aircraft done · 75.3 s" and **Cancel**). **4 Result** (after a
  solve): landed of all, losses, time; a card an aircraft; for the optimizer the aircraft not flown, with the reason.
- The editor (`SolveEditor`, bottom centre above the bar; the user, 2026-11-03): the ONE place where anything is edited.
  Aircraft tabs; the selected aircraft's start as it will fly (type, role, entry, position, height, heading, speed,
  path angle, in the trained range or not) beside its edit ("Control this aircraft" in single and multiOne; "Free
  editing"; Turn / Height / Speed sliders in the trained range, Lat / Lon / Heading / Height / Speed fields in free
  editing; Runway: "The model chooses" or a candidate; Reset this aircraft); in the multi modes the entry lanes (the
  anchor fixed at 0, joiners' handles dragged in steps of Δ, inside the trained ±120 s unless editing freely, inside the
  scene in multiAll; the taken-over aircraft's time in the air). Three states: open, collapsed to its header (a solve
  collapses it, the edits kept), closed (✕). With an answer on screen it says an edit drops the result.
- Globe (`useSolveSceneLayer`): the aircraft at their edited starts (3D model in heading and path angle, tinted by
  their colour, the moved observed rows, callsign; in One in traffic the others, flying their records, a point); only while the editor is open (``editing``), the selected one's
  yellow dot on the ground (drag: the start; in the trained range along the dashed arc about the airport reference) and
  heading arrow (free editing: drag its tip). After a solve: tracks (the observed part dimmer), moving models on the
  viewer clock in UTC in the answer's attitude (heading, path angle as the pitch, bank; `flownTrack` refuses a field
  whose count is not the points'), landing points, a red mark at a loss of separation, the recorded traffic in pink
  (each a moving point: no one controls it, `scene/aircraftPoint.ts`, AV55).
- Bottom bar: in Solve, Play, Reset, the speeds and Auto-replay are disabled until an answer is on screen
  (`solvePlayable` in the app context, published by the panel).
- Camera: Solve frames into the area the panels leave free — each panel over the globe marks the edge it covers
  (`data-covers-globe`), `utils/globeCover.coveredInsets` measures them, `frameTrajectoryCamera` ``insets`` fits the
  frame into the free area and centres it there; it frames a new scene, the scene again when the editor opens (never
  on an edit or a drag), and an answer. After a solve, a landing's label shows from the landing, stacked under those of
  earlier landings within 4 km (one threshold, parallel runways); from its landing a landed aircraft's callsign label
  goes (the landing label names it), the recorded traffic's at its track's end; one that did not land keeps it. The playback loops or stops by the bar's Auto-replay.

## 5. Open items

| ID | Item | State |
|---|---|---|
| O2 | The optimizer's traffic catalog on disk is `traffic-scenario-catalog-v2`; the code reads v3. The backend no longer serves it (O6). | closed (O6) |
| O3 | D264's round for the registry (U9) is the user's choice once the campaign ends (registered: round 12, its newest round with a checkpoint on 2026-11-02 23:50 Berlin; round 9 until D264 resumed with D268). | open |
| O4 | The October line (B21 base, C `post_grpo_spread_r24_20261018` r19, D `multi_d255_nodata_from_d252_20261028` r40, artefact v19, executor v24) does not open: its executor conformance fails ("the reference's draw no longer gives its flights (the data under it moved)"), broken by c6c64e1b (see the executor C++ notes). Registered again once its reference is rewritten. | open |
| O5 | SV4: the optimizer on the edited scenes. | done (SV4) |
| O6 | The old Optimize panels' multi-aircraft part (`TrafficJobPanel` and its hooks, `/traffic/jobs`, `/traffic/scenarios`, `traffic_jobs.py`, the comparison layer's job source) was no longer reachable. | deleted (SV7, the user 2026-11-03); `/traffic/arrivals` stays (`traffic_arrivals.py`) for the published categories' scene time |
| O7 | The answer carries no attitude: Solve draws its heading and path angle read from positions and no bank (wings level). The user (2026-11-03): the drawn attitude is the one Learning draws (`training_attitude.attitude`). The two-tier side needs no model-side record: in one window the executor keeps every flight to the end, so its record is read after the loop, as the C/D export reads it. | done (SV13) for the commanded aircraft; the recorded traffic: O8 |
| O9 | `post_training_export.sentence_payload` put a taken-over aircraft's (D232, K given rows) flown block at the window's first predicted step: `flownFromRow` = first × every, and an aircraft halted by its window ended K Δ rows too late (`last` counted from there). Display only (the export and Solve; no training path); no published set holds a taken-over aircraft; reachable in Solve All in traffic. | done (SV15) |
| O10 | Learning's live executor of a window (`autopilot_segment/window.py`) flies a commanded aircraft alone from the window's first predicted step; a taken-over aircraft's export starts after its given rows, so its live segment is refused by name (`apart_from_exported`), not drawn wrong. No published set holds one. | open |
| O11 | (user, 2026-11-04: "查一下", ASA677 "landing failed") The Solve optimizer passes 6 of 30 KRDU single-mode scenes (seed 7 draw of the 1914 select-day scenes, default settings hs/3/auto/3000; probe scripts in the session's job tmp). Every plan ends ON its target (0.0 m); the evaluation grades the open-loop replay of its commands. Three kinds of failure: **(a) speed on the gate's edge, 9/30** — the target speed is Vref at the landing mass, which is the speed gate's lower bound itself (`speed_gate.lower_ms`, at n ≤ 1), and the replay ends 0.0x m/s below it (margin −0.0); **(b) 1.1–2.8 m short of the threshold plane, 6/30** — the plan ends at the plane, the replay 1–3 m short of it, beyond `TERMINAL_PLANE_TOLERANCE_M` = 1.0 m (`not_reached`; ending just past it would pass, interpolated); **(c) 41–250 m short and 9–69 m high, 9/30** — every scene with a horizon of 316–349 s (the others 153–189 s): the replay drifts from the plan. A finer mesh does not cure (c): auto substeps → 16 gave 115/51/81 m (was 115/250/248 m), 8 segments a leg 1.4/456/442 m. A probable cause, not verified: the lag time constants (0.8–2 s) far below the collocation step (about 3 s). | (a) and (b) done (the user, 2026-11-04: the terminal pin 0.5 m/s above V_ref; the replay flies on to the plane, at most 5 s — optimizer K10, K12): 6 → 21 of the same 30 pass, all 15 of (a)+(b); (c) open (the user: left for now) — its 9 now cross and fail lateral/vertical/speed, UAL2498 ends 2.9 km short |
| O8 | The recorded traffic is drawn with a heading and path angle read from its positions and wings level (`useSolveSceneLayer` `drawnTrack`). The two-tier answer's recorded flights are select-day signals (`observed_attitudes` would serve them); the optimizer's are read by the optimizer job from the tracks, on their own times, and may hold flights the instruction artefact does not. The user (2026-11-03): an aircraft no one controls is a point, in every view. | done (SV14) |

## 6. Key code

| What | Where |
|---|---|
| The shift of a start; the one turn of a point | `learning/ts_transformer/autopilot/start.py:104`, `:116` |
| The pinned runway mask | `learning/ts_transformer/experiments/post_window_loop.py:308` (`pinned_runways`), `_masks` |
| A model line; scenes; a scene; a solve | `apps/aeroviz_backend/solve/engine.py:112`, `:166`, `:186`, `:213` |
| The window of each mode; the loop options | `apps/aeroviz_backend/solve/engine.py:266`, `:254` |
| An edit as the page sends it | `apps/aeroviz_backend/solve/engine.py:411` (`edit_of`), `worker.py:83` (`edit_fields`) |
| The worker's protocol | `apps/aeroviz_backend/solve/worker.py:40` (`answer_of`), `:109` (`serve`) |
| The workers, the reaper | `apps/aeroviz_backend/solve/service.py:114`, `:174` |
| The drawn attitude: two-tier, optimizer | `apps/aeroviz_backend/solve/engine.py:409` (`_flown`), `:454` (`_observed_attitudes`); `optimizer_job.py:97` (`drawn_attitude`) |
| The routes | `apps/aeroviz_backend/http_server.py:201`, `:243`, `:294` |
| The optimizer's scene; its job; the jobs | `apps/aeroviz_backend/solve/engine.py` (`optimizer_scene`), `optimizer_job.py` (`run`), `optimizer_jobs.py` (`OptimizerJobs`) |
| The page's client, edit maths, the edits a mode sends | `apps/frontend/src/data/solve.ts:292` (`moveOf`), `:306` (`movedRows`), `:460` (`editsForMode`) |
| The session; the globe | `apps/frontend/src/hooks/useSolveSession.ts:83`, `useSolveSceneLayer.ts:71` |
| The dock | `apps/frontend/src/components/SolveTaskHeader.tsx`, `SolvePanel.tsx`, `SolveEditor.tsx`, `WorkbenchLeftDock.tsx`, `WorkbenchBottomBar.tsx` |
