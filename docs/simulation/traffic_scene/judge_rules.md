# The separation judge as rules: one function per rule, a named contract, one definition for judge, mask and optimizer

The user's order (2026-11-23, after the review of the S11 judge): build the loss-of-separation judge the way the masks
are built — each rule one atomic function, the judge a composition of them — and where the judge and the separation
mask hold the same logic, keep one code for both. The user's decisions of the same day: 5-8-4's release reads the
arrival's FLOWN position at the departure's roll start (§4, M2); 3-10-3 a2 holds only for a departure off the same
runway end, never a parallel separated as one (§2, J11).

Scope: `simulation/traffic_scene/separation.py` (the judge), its input layer `data_pipe/traffic_windows/judge.py`, the
separation mask's rule tables (`simulation/vocabulary/masks/separation.py`, C++ `RowJudge`) and the optimizer's rows
(`optimization/traffic/rows.py`). The rules' text: `docs/literature/arrival_separation/departure_rules.md` and
`runway_schedule.py`'s citations. The departure-rule design that this builds on: `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`
§5, §8 (S9–S11).

## Status

| Step | What | State |
|---|---|---|
| J-a | This design | confirmed by the user 2026-11-23 (and §9 item 2: the record moved whole) |
| J-b | The rule functions and the contracts in `traffic_scene` (§2, §3); the judge's callers read a contract by name | DONE 2026-11-23, `judge-rules` 41eb7867 (on `departure-s11` 36ef2b88): `traffic_scene/judge_rules.py`; the contract from the setting `recorded_traffic.judge` (default above arrivals `ifr-departures-v1`) to `Scene.judge` to every judge call, the optimizer's `Traffic.judge`; the mask's `pair_case`; `--judge-contract` on the three runners. Refactor check (deleted): select windows of the departures line, 76,234 steps, v1 = S10 and v2 with J16's estimate as release = S11 pair for pair, the mask's 5,184 pair cases = `pair_rule`'s. Reviewed (2 rounds) |
| J-c | The flown release (§4 M2): the history input of the judge (§5) in every caller | DONE 2026-11-23, `judge-rules` c49f35d0 (reviewed, 2 rounds): `traffic_windows.judge.PositionAt` / `scene_position_at` / `releases`, `traffic(..., time_s, position_at)` required; `Recorded.position_at`; `Positions.position_at`; every caller (window loop from its states, the landed aircraft's release over the whole set; the optimizer's check from its replay). Smoke on the select windows of the departures line on their records (1,000 windows, 76,234 steps, 35,624 releases, 4,038 of them +inf): no refusal; under v2 the flown release gives 262 `departure_arrival` losses where J16's estimate gives 288 (every other kind equal, 2,857 vs 2,883 losses); flown − estimate median −1.09 km, p5 −19.3 km, p95 +0.80 km (the estimate takes the ground speed as progress along the course: a vectored arrival progressed less) |
| J-d1 | Who answers over the threshold (§5.1, the user 2026-11-23) | DONE 2026-11-23, `judge-mask` 7811d278 (reviewed, 2 rounds; 2,314 tests) |
| J-d | The mask reads the same rules (§6): the rule tables by time, mask rule 104 | DONE 2026-11-23: J-d1 7811d278 (§5.1), J-d2 7e09f2b5 (the mask, rule 104; 2,321 tests) on `judge-mask` |
| J-e | The optimizer's rows by measure (§7) | DONE 2026-11-23, `judge-mask` eeface1e (reviewed, 2 rounds; 2,325 tests) |
| J-f | Review, full suites, the merge | DONE 2026-11-23: merged into two-tier2 f381b54c (2,325 tests), indexes 06e9a924, backend restarted |
| J-g | `ifr-departures-v4` (§2 J21, J22; §3; §5 the first turn): 5-8-5 on wide parallels read from the departure's track in its first 40 s after lift-off (the user 2026-11-25) | built on `departures-v4-forced-mix` (2026-11-25); the mask and the optimizer refuse it, as v3 |

## 1 What the review found (2026-11-23, on 36ef2b88)

1. **5-8-4's release is re-estimated at every step from the arrival's present ground speed.** The rule checks one
   past instant (the departure's roll start). The judge estimates the arrival's distance then as its distance now plus
   its ground speed now × (time since lift-off + 32 s), at every step of the minute. At a constant speed the estimate
   is exact; when the arrival slows the estimate falls (0.5 NM for 10 m/s at the minute's end), so one release can be
   judged kept and then lost, slowing (the right action) makes it worse and speeding up makes it better. The
   optimizer's `release` row (`before + V·(t − t_roll) ≥ S'`) can be met by a larger V. The departure enters the scene
   at its lift-off, after the release: the words said after that cannot change the release, except through this
   estimate.
2. **The mask's docstring says the mask is stricter than the judge for a departure's pair, never looser; it is not.**
   The mask judges a departure's pair by `pair_rule` alone (the radar rule): with an established arrival only the
   departure is responsible there, so under `recorded_losses by_rules` the mask does not count the pair, while the
   judge's 5-8-4 and 3-10-4 a make both responsible; 3-10-4 a reads neither the pair's distance nor the heights (an
   arrival past a crossing 8 km out on the departure's path, the departure just airborne 6.5 km away: the radar rule
   holds, 3-10-4 a is lost); 3-10-3 a2 and 3-10-4 a at the threshold are not in the mask at all. No contract in use
   holds the separation mask, so no training read it.
3. **"One runway" differs between rules**: a parallel under 2,500 ft is one runway for 5-8-4 and in trail, and not
   for 3-10-3 a2 (the runway's ident). Settled by the user: 3-10-3 a2 stays on the same runway end (J11).
4. **"The aircraft next behind" at a threshold has two definitions**: the judge's `next_behind` reads "one runway"
   against the leader's runway, the C++ `wake_lost` reads it against the commanded aircraft's runway; on three close
   parallels "one runway" is not transitive and the two can choose different aircraft.
5. **One condition is written in two places**: a crossing at or past the arrival's threshold is left by
   `departure_rule` to `crossing_at_threshold`, which computes `path_crossing` and the runways' relation again; the
   two agree only by their comments.

No two rules give opposite verdicts on one situation. The problems are the estimate (1), definitions that differ
between rules or copies (2–4) and logic written twice (4, 5).

## 2 The rules (each one function)

A rule is a pure function of one pair's situation (`PairView`, §5) that returns one of three answers:
**not applicable** (the next rule of the contract is asked), **exempt** (the rule applies and sets no minimum: the
pair is not judged) or a **requirement** (`Requirement`: kind, the runways' relation, the minimum, the measure M of §4,
whether vertical separation counts, the responsible ones). A threshold rule is a function of an aircraft over its
threshold and the scene; it returns requirements, one for each aircraft it judges against it.

| ID | Paragraph | Applies when | Answer | Measure | Heights count | Responsible |
|---|---|---|---|---|---|---|
| J1 | TBL 5-5-1, 5-5-4 g, 5-9-6 a5 (in trail) | both arrivals established on one runway (same or `SINGLE`) | the larger of the one-runway radar minimum and the directly-behind wake minimum (a category unknown: the radar minimum, `wake_known` false) | M1 | no | the one behind on the approach clock (a tie: the one listed later) |
| J2 | 5-9-6 a2/a3 (diagonal) | both established on `DEPENDENT` parallels | the pair's diagonal minimum | M1 | yes | the one behind |
| J3 | 5-9-7 (independent) | both established on `INDEPENDENT` parallels | exempt | — | — | — |
| J4 | 5-5-4 a/b, 5-5-5, 4-5-1 a (radar) | always (the last rule of every contract) | 3 NM | M1 | yes | the one not established when exactly one is; else both |
| J5 | 5-8-4 (release) | a departure within `DEPARTURE_RULES_S` of its lift-off and an established arrival, runways one runway | 2 NM | M2 | no | both |
| J6 | 5-8-5 a | as J5, runways `DEPENDENT`/`INDEPENDENT`, the departure's track diverging ≥ 30° from the arrival runway's course | exempt | — | — | — |
| J7 | 5-8-4 on wide parallels | as J6, not diverging | as J5 | M2 | no | both |
| J8 | 3-10-4 a (crossing paths) | as J5, runways `UNRELATED`, both candidates, the flight paths cross before the arrival's threshold, the departure preceded (the arrival was before the crossing at the roll start, M2) and has not passed the crossing | the crossing's distance before the arrival's threshold | M3 | no | both |
| J9 | 3-10-4 a (passed or at the threshold) | as J8 with the departure past the crossing, or the crossing at or past the arrival's threshold | exempt (the latter judged by J13) | — | — | — |
| J10 | 5-8-5 d | as J5, runways `UNRELATED`, the paths do not cross, the runways diverge ≥ 15° and meet behind both thresholds, the departure's track diverging ≥ 30° | exempt | — | — | — |
| J11 | 5-8-3 a | two departures, the later within `DEPARTURE_RULES_S` of its lift-off, tracks diverging ≥ 15°, runways one runway | 1 NM | M1 | yes | both |
| J12 | 5-8-3 b | as J11, runways `DEPENDENT`/`INDEPENDENT` | exempt | — | — | — |
| J13 | 5-5-4 h, TBL 5-5-2 (wake at the threshold) | threshold rule: the leader over its threshold, the established aircraft next behind it (§2.1) | the on-approach wake minimum (a category unknown: not judged, counted by the caller) | M4 | no | the follower |
| J14 | 3-10-3 a2 | threshold rule: an arrival over its threshold, each departure off the same runway end (the ident, not `SINGLE`: the user 2026-11-23) | past the runway's end, or `ARRIVAL_BEHIND_DEPARTURE_M` from the threshold | M5 | no | both |
| J16 | 5-8-4 (release, estimated) | as J5 | 2 NM | M2e | no | both |
| J15 | 3-10-4 a at the threshold | threshold rule: an arrival over its threshold, each departure within its minute whose path crosses the arrival's at or past the arrival's threshold (runways `UNRELATED`) | the departure past the crossing | M6 | no | both |
| J17 | — (holding, v3) | a departure before its roll start (`since_liftoff_s` < −`DEPARTURE_ROLL_S`: at its holding point, not on the runway) and any aircraft | exempt | — | — | — |
| J18 | — (on the ground, v3) | a departure before its lift-off (rolling) and any aircraft no release rule judged (after J5–J10) | exempt: no radar separation on the ground; two departures from when both are airborne (J11, J12) | — | — | — |
| J19 | 3-10-3 a (v3) | threshold rule: J14, a holding departure not judged, a rolling one read as at the threshold (M5 = 0: it has not departed) | as J14 | M5 | no | both |
| J20 | 3-10-4 a at the threshold (v3) | threshold rule: J15, a holding departure not judged (it has not begun its take-off) | as J15 | M6 | no | both |
| J21 | 5-8-5 a (v4) | as J6, with the departure's first turn (§5) in place of its track now: one of its two tracks ≥ 30° from the arrival runway's course; a first turn not known never diverges | exempt | — | — | — |
| J22 | 5-8-4 on wide parallels (v4) | as J21, not turning away | as J5 | M2 | no | both |

J1–J12, J16–J18, J21, J22 are pair rules, J13–J15, J19, J20 threshold rules (J16 is J5 as S10 measured it, kept apart so that a contract names which one it holds; J17–J20 read a departure before its lift-off, which only a scene of `ifr-departures-v3` or `v4` holds). **Why J21** (the user 2026-11-25): 5-8-5 is decided at the release, on the course the departure is cleared to fly, which "diverges immediately"; J6 reads the track at the step judged, which on the roll is the runway's, so on wide parallels J6 never held during the roll and every such pair took J7's release. On the select windows' records 83 such release pairs: the departure turned 30° at 21–36 s after lift-off in 26 (23 at KSMF) and only after 49 s in the rest (`outputs/learning/POOLED/post/release_check_records_20261125/j7.json`); 40 s splits them. Each rule reads only the conditions in its row; a condition two
rules share is one function of `PairView` (the runways' relation, `tracks_diverge`, `path_crossing`,
`runways_diverge`, `departure_preceded`), so J8, J9 and J15 read one `path_crossing` (finding 5).

### 2.1 The aircraft next behind

One definition, read by J13 and by the mask (§6): the established aircraft with the largest position on the approach
clock under the leader's, on a runway that is one runway with the LEADER's runway. The mask's `between` is given per
pair of partners against the leader (§6), not against the commanded aircraft (finding 4).

## 3 The contracts

A judge contract is a name and its rules in order, written out (as `vocabulary.masks.contracts.MaskContract`): the
pair rules are asked in order and the first that applies answers; the threshold rules are all applied. A contract
never changes; a change of a rule or of what it means is a new contract. A record holds the name; a name not in the
table is refused.

| Contract | Pair rules, in order | Threshold rules | Who reads it |
|---|---|---|---|
| `ifr-arrivals` | J1, J2, J3, J4 | J13 | the mask rule 102 (`Rule.SEPARATION`), which every existing mask contract that holds it means |
| `ifr-departures-v1` | J11, J12, J16, J6, J1, J2, J3, J4 | J13, J14 | S10, the judge on two-tier2 since 9598eec1 |
| `ifr-departures-v2` | J11, J12, J5, J6, J7, J8, J9, J10, J1, J2, J3, J4 | J13, J14, J15 | S11 with the flown release (M2) |
| `ifr-departures-v3` | J17, J5, J6, J7, J8, J9, J10, J18, J11, J12, J1, J2, J3, J4 | J13, J19, J20 | v2 with each departure in the scene `DEPARTURE_HOLDING_S` = 600 s before its roll start (`JudgeContract.departure_holding_s`; the user 2026-11-24; recorded-traffic design S12). The mask (rule 104) and the optimizer refuse it by name until they are built for it (the user 2026-11-24) |
| `ifr-departures-v4` | J17, J5, J21, J22, J8, J9, J10, J18, J11, J12, J1, J2, J3, J4 | J13, J19, J20 | v3 with 5-8-5 on wide parallels read from the departure's first turn (J21, J22 in place of J6, J7; the user 2026-11-25). J10 (5-8-5 d) still reads the track now. Refused by the mask and the optimizer as v3 |

**The setting** is a field of the setting `recorded_traffic` (`RecordedTraffic.judge`; the departures come into a
scene only through it): absent at the level `arrivals` (it reads `ifr-arrivals`), required above it, a name of
`CONTRACTS`. A record above arrivals written without the field reads as `ifr-departures-v1`, the judge every such
record was made under (the standing permission of 2026-10-07: a new setting defaults to the old code's behaviour);
the runners take it as `--judge-contract`, required above arrivals. It reaches the judge as `Scene.judge` (every
window's scene, a moved or compressed one its base's) and, in the optimizer, `Traffic.judge` (by name, as the solve's
traffic is written). On a scene of
arrivals only `ifr-departures-v1` and `ifr-departures-v2` give the same verdicts as `ifr-arrivals` (no departure rule
applies). The default of a new campaign is the user's choice when it is launched.

S11 is merged with this design: its code becomes the rules J6–J10 and J15, read only under `ifr-departures-v2`; a
record without the setting is judged as before.

**A contract decides when a departure enters the scene** (`JudgeContract.departure_holding_s`; None for every contract
but v3: at its record's row 0, after its lift-off). Under v3 the scene's builder constructs its rows before its record
(`traffic_windows.recorded.ground_rows`, recorded-traffic design S12), so `Traffic.since_liftoff_s` is negative until
its lift-off; the release (M2, `traffic_windows.judge.releases`) is read only from its roll start on. v1 and v2 scenes
never hold such a departure, so their verdicts are unchanged.

## 4 The measures

A requirement is compared with one measure. Each measure is one function; M1, M2, M3 and M6 are plain arithmetic on
their inputs, so the optimizer evaluates the same functions on casadi symbols (§7).

| ID | Measure | Reads |
|---|---|---|
| M1 | the pair's horizontal distance now | both positions |
| M2 | the arrival's distance before its threshold at the departure's roll start (`DEPARTURE_ROLL_S` before its lift-off), from the position it FLEW then; an arrival not in the air then (its record starts later: it entered the arrival slice later) is farther than any minimum (+inf) | the history input (§5) |
| M2e | M2 estimated: the distance now + the ground speed now × (time since lift-off + `DEPARTURE_ROLL_S`) | only in `ifr-departures-v1` |
| M3 | the arrival's distance before its threshold now | the arrival |
| M4 | the follower's gap behind the leader on the approach clock | both positions on the clock |
| M5 | the departure's straight distance from the threshold, with "past the runway's end" (distance past the threshold along the course ≥ the runway's length) | the departure, the runway |
| M6 | the departure's distance past its threshold along its course | the departure |

Lost: the measure is under the minimum and, where the heights count, the vertical distance is under the vertical
minimum. The margin (`Judged.margin`, D301) is the measure over the minimum, or the larger of that and the vertical
distance over the vertical minimum where the heights count.

## 5 The judge's inputs

`Traffic` stays one record (the split by reader was not needed: each field is read by name, `_PER_AIRCRAFT` lists
them once for `take` and `joined`): the arrivals' fields, the departures' fields, the motions, the airport's runway
lines and the history input below. The contract checks it holds stay; a departure field is required where a
departure is in the scene, never filled with a default.

**The history input (M2).** `Traffic` holds `before_at_roll_m` `[N, N]`: row a departure d, column an arrival a with a
runway in force — a's distance before the threshold of its runway in force now, at d's roll start, from a's position
then; +inf where a was not in the air then; NaN elsewhere. The window layer computes it
(`traffic_windows.judge.traffic`) from a lookup the caller gives, `position_at(key, utc_s)` → (e, n) or None (not in
the air), the form of `traffic_windows.answering.Positions`:

| Caller | Its lookup |
|---|---|
| the window loop (stage C, D) | a commanded aircraft: its flown rows kept by the loop, before its first predicted step its record; a recorded aircraft: its record |
| `answering.on_records`, `multi.py`, `multi/census.py`, `post/fault_census.py`, `track_judge.py`, `evaluation/windows/judge.py` | the records (a moved start, window B or compressed: the moved positions, `motion.moved_positions`) and, where a track is flown, the flown track |
| the optimizer's check (`optimization/traffic/check.py`) | the solve's dense states, before the solve's start the record |

The roll start is the lift-off less `DEPARTURE_ROLL_S` (one value, S10); the position at it is interpolated between
the two rows around it.

**The first turn (v4).** `Traffic.departure_turn_deg` `[N, 2]`: for a departure, the two compass tracks furthest left
and right of its first track in its first `DEPARTURE_TURN_S` = 40 s after its lift-off (each row from the lift-off: the
track over the next 4 s, `separation.departure_turn`); NaN for any other aircraft and where it has no track then. It is
a property of the departure's record, computed once when the scene reads it (`traffic_windows.recorded.traffic_track`
→ `Recorded.departure_turn_deg` → `Aircraft`, `AircraftAt`), so it needs no lookup; the scene's builder states how many
departures have none. The edge features' reference stores it with the other aircraft (`post-edges-reference-v3`,
`conformance/edges_v3.npz`: a census built before it has only v2 and is read by its own code). Reading (Claude's,
approved by the user 2026-11-25): the record's turn stands for the course the clearance gave; between its two tracks
the track turns, so the track furthest from any course is one of them.

### 5.1 Who answers over the threshold

Found by the review of J-d (2026-11-23): every judge of a flown window read a commanded aircraft over its threshold
(one that landed, judged once more at its last flown state) as a recorded one, answering for nothing — a rule made for
J13, where the leader over its threshold is never responsible. J14 and J15 are judged on the arrival over its threshold
and make it responsible with the departure, so a model landing behind a departure not yet clear of the runway, or
before a departure has passed a crossing at or past its threshold, was never charged; and stage C (one commanded
aircraft) did not judge the landing step at all. The user chose (2026-11-23): **an aircraft over its threshold answers
for a loss of a threshold rule judged on it that makes it responsible (J14, J15), and for no other loss.** One
definition, `traffic_scene.separation.answers_over_threshold` (with `THRESHOLD_KINDS`), read through
`traffic_windows.answering.answers` / `over_of` by `classify`, `Answering`, `every_recorded_loss`, stage C's
`window_loop.responsible`, the two censuses; and directly by `track_judge.separation_loss` (a landed flight judged once
more at its crossing row, `landed` required), the optimizer's `check` (at the replay's end) and
`evaluation.windows.judge` (the landed flyer answers, through `Answering`). The window loop judges a landed aircraft in
every window (stage C's too: `_landed`, `_judged` on the whole set) and a loss it answers for is its result's
(`lost_separation`). On the records of the select windows J14 found 2 losses (J-c's smoke): the change of the reward is
small.

## 6 The mask reads the same rules

The mask cannot ask a Python function for each pair, path and time; it reads the rules as tables made once per
partner from the same rule functions (`Context.partner_rules`), and C++ computes only the measures.

- **The table.** Today `[J, 8]` by (own established, its established, own ahead). A departure partner's rule changes
  with time (the minute after its lift-off ends; it passes a crossing): its table is `[J, K, 2]` by judged time and own
  established, each entry the requirement's minimum, measure, whether the heights count and whether the commanded
  aircraft answers. The Python side fills it by asking the contract's rules for each judged time with the partner's
  predicted time since lift-off and its predicted distance past its threshold (the partner predicted on its straight
  line, as `Scene::predict` does; the one prediction is C++'s, read back for the table).
- **The measures in C++.** M1 and M3 exist (`RowJudge::lateral`: the distance, the position on the approach clock);
  M6 is the projection that `course_frame` already computes; M4 is `wake_lost`'s, with `between` per pair of partners
  against the leader (§2.1). M2 is not computed in the mask: the release is decided by the arrival's position before
  the row, so no word of the row can change it; the mask leaves J5 and J7 out (stated in its docstring).
- **Threshold rules.** J14 and J15 are judged at the first judged time at which the commanded aircraft's predicted
  path is over its threshold, against each departure partner predicted then.
- **Mask rules.** Rule 102 (`SEPARATION`) keeps its meaning: the contract `ifr-arrivals` (a departure partner judged
  by J4). A new rule 104 (`SEPARATION_AS_JUDGED`) reads the campaign's `judge_contract`; a mask contract holds 102 or
  104, never both. The docstring's claim "stricter than the judge, never looser" is deleted; it states which rules
  the mask reads.
- **How J-d builds it (Claude's reading, 2026-11-23, within the above).**
  - An arrival partner keeps its `[8]` table (the pair rules of arrivals are the same in every contract). Only a
    departure partner's table is by time: `[K, 2]`, own established or not (a departure has no runway in force: never
    established, never ahead on the clock). Python fills it per row from the contract's own rule functions, asked on
    one `Traffic` of the commanded aircraft and the departure at each judged time (its time since lift-off then, its
    place past its threshold from its straight-line prediction read back from C++).
  - A requirement on M2 (J5, J7) gives no minimum in the mask. J8's "the departure precedes" reads M2 against the
    runway after the row's runway word: the commanded aircraft's distance before that runway's threshold from where it
    was at the departure's roll start (the loop's `_position_at`), +inf where it was not in the air then.
  - Rule 104 refuses a contract holding J16: the estimate reads the arrival's ground speed on the predicted path, not a
    table.
  - J14 and J15: at the first judged time the commanded aircraft's predicted path is past its threshold (before it now,
    out of a go-around), a `[K]` verdict per departure, read in C++ as a loss with no heights (the landed aircraft
    answers for them, §5.1).
  - Under rule 104 the pairs and J13 are judged only at the judged times before that crossing (`as_judged`): from there
    on the aircraft has landed and the judge holds it only to the threshold rules on it (§5.1). Without the cut a
    departure off the arrival's runway at its height loses the radar rule after the crossing, so every arrival behind
    a departure would be sent around. Rule 102 keeps the whole horizon (its meaning unchanged).
  - J13: `between` becomes `[J, J]`, partner m between leader j and the commanded aircraft when m's runway is one runway
    with j's (§2.1).
  - The place past the threshold of a departure (`past_threshold_m`, `from_threshold_m`) and the candidates' lines
    (`runway_lines`) get one definition each beside `relative_to_runway` (`vocabulary.airport`), read by the window
    layer's `traffic` and the mask.
  - A new mask contract holds 104 in place of 102: `approach-v7-terrain-table-ocs-as-judged` (stage D's newest with the
    judge's rules).

## 7 The optimizer's rows

The row family follows the requirement's measure and whether the heights count (no branch on the kind): M1 with the
heights → `either`; M1 without → `horizontal`; M3 → `crossing`; M4 → `landing_after`; M2 → `release`. The `release` row
holds M2 on the solve's states: the commanded aircraft's distance before its threshold at the node nearest the
departure's roll start (an approximation of the node grid, stated in the row's docstring and in the recipe); where the
roll start is before the solve's start, the release is decided by the record and gets no row (the loss is counted as
one the solve cannot change). M1, M3 and the release distance are the functions of §4 evaluated on casadi symbols.

**How J-e builds it (Claude's reading, 2026-11-23, within the above).**

- `Loss` and `Judged` carry the requirement's measure and whether the heights count; the optimizer's `Conflict`
  copies them and `rows.row_spec` reads only those (the kind is no longer read).
- M2e (J16, `ifr-departures-v1`) keeps the estimate row it had (`release_estimated`: `before + V·(t − t_roll) ≥ S'` on
  the nodes near the loss); M2 (J5, J7 under v2) is the new `release` row on the one node nearest the roll start.
- M5 and M6 (J14, J15 on the commanded aircraft at its landing, §5.1): the departure's place is data, so only the
  landing time can keep them. The row is `landing_after` (as M4): the landing no earlier than the departure sample
  after the last one at which the rule, asked on `traffic_scene.separation.against_departure` (the scene the mask
  asks too), is lost with the minimum × (1 + κ) (`check.landing_clear_s`; read at the departure's samples: the bound
  can be late by one sample interval). Under a fixed landing time it is no row, as the wake row.
- A release decided before the solve: `row_spec` gives None; a window whose remaining losses are all such ends
  `decided_before_solve` (a new outcome of the M1 loop and of the joint loop M3, which starts a cluster only from an
  aircraft with a loss a row can change, `joint._rowable`).
- `landing_clear_s` reads the departure from its sample at or before the loss: the interval that holds the loss
  counts as lost, so the bound is always past the present landing.

## 8 Tests

- Each rule J1–J16 on fixed pairs: applies / not applicable / exempt, the minimum, the measure, the responsible ones
  (from the existing `test_departure_separation.py` and `test_separation.py` cases, rewritten per rule).
- Each contract's table (in `test_departure_separation.py`: J4 last and once, a rule of the wrong kind or an unknown name refused, J16 only in v1 and J5 only in v2).
- M2 on a scene whose arrival slows after the roll start: the verdict does not change over the minute (finding 1).
- The mask against the judge on fixed scenes: for every row the mask permits under 104, the judge under the same
  contract finds no loss the commanded aircraft answers for at the judged times on the predicted path (the mask's
  prediction given to the judge as positions).
- While the refactor is made, `ifr-departures-v1` composed of the rules is run against today's judge on the select
  windows' census (R105) and must give the same losses; this check is deleted with the refactor (CLAUDE.md: a test
  that checks a refactor is not kept).

## 9 Open points for the user

1. Settled (the user, 2026-11-23): round 20 of the departures line alone is read again under `ifr-departures-v2`, the
   new baseline (the earlier readouts §1–§14 stay as read under S10/S11); the next departures campaign launches with
   `ifr-departures-v2`. Both after J-c and the user's merge, from a run worktree at the merged commit.
2. Settled (the user, 2026-11-23): a moved recorded aircraft's record is shifted whole (`scene.flight(key)`), so its
   position at a roll start before the window's first row is read from the moved record like any other.
