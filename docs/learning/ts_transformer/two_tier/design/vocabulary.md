# The instruction vocabulary

**Summary.** The vocabulary is the language between the two tiers. The prior draws the instructions, the executor
flies them, and the labeller reads them from observed tracks; all three use this one vocabulary. It defines the four
instruction primitives, their classes and the position inside a class, the time grid on which instructions are said,
the model of one step's vertical reach, the grammar (the rules that say which words are allowed at a step) and the
feasibility masks. The thesis describes it in Methodology, "Instruction Primitives Definition" (`mtd:instrs`), and
Table `tab:vocab-summary`.

The symbols are the thesis's (`symbols.md` maps each symbol to its code name). The code is the fact: where the thesis
text says something else, `symbols.md` §3 lists the difference.

---

## 1 Primitives, classes and positions

An instruction step (a row) $u_i$ has one word for each of the four primitives, in the ordered set
$\mathcal{Q} = (\mathrm{rwy}, \mathrm{hdg}, \mathrm{alt}, \mathrm{spd})$. The order is also the order in which the
prior draws them (the runway first, the speed last). In the code a primitive is a *column*:
`COLUMNS = ("runway", "heading", "altitude", "speed")`.

Every column has the word "unchanged" (`UNCHANGED = -1`): no new instruction, the word in force stays. The words in
force at step $i$ are $\bar u_i$ (`InForce`): the last word said in each column, the runway in force $R$ and the
go-around state $G$.

**Classes and positions.** The runway column says a class only. The heading, altitude and speed columns say a class
and a position $p \in [0, 1]$ in the class's band: the value is $\text{lower} + p \cdot \text{width}$
(`vocabulary.positions`). The bands tile each column. A row that keeps the class in force may still say a new
position (an update); a row that says a new class always says its position.

| Primitive | What it says | Classes (without "unchanged") | Band of a class |
|---|---|---|---|
| rwy | the runway of the approach, or a go-around | the $K$ candidate runways; "go-around" | — |
| hdg | the heading, relative to the course of the runway in force, clockwise | 72 (5° grid) | the class's heading ± 2.5° |
| alt | a path angle to fly, or a level to capture | 3 angle classes + 40 level classes | angle: its range of angles; level: half the gap to each neighbour |
| spd | the indicated airspeed to hold | 47 (20–250 m/s, 5 m/s grid) | the class's speed ± 2.5 m/s |

The values (instruction spec `ts-instruction-spec-v15`, reading rule `instruction-v12`, `words_frame = "air"`):

- **Runway.** A candidate is a runway end of the airport with a published LPV approach and a published missed
  approach altitude $M$. "Go-around" (`RUNWAY_GO_AROUND = -2`) does not change the runway in force; it sets $G$. The
  next runway word ends $G$. The candidates and their geometry (threshold, course, threshold crossing height TCH,
  glidepath angle, decision altitude, $M$) are the artefact's `candidates.json` (`ts-instruction-candidates-v6`).
- **Heading.** The heading (where the nose points) relative to the course of the runway in force, so one class means
  the same at every airport. A heading word is turned into a heading only with a course (`Words.heading_track_deg`).
- **Altitude: two kinds of word in one column.**
  - **Angle classes** (the first three classes): `CLIMB` $[-15°, -0.5°]$, `LEVEL_FLIGHT` $[-0.5°, +0.5°]$,
    `DESCENT` $[0.5°, 10°]$. Angles are path angles over the ground, descending positive; the value
    $\text{lower} + p \cdot \text{width}$ is the signed angle. The aircraft flies the angle said until a new altitude
    word (`executor.md` §2). An angle word has no height target.
  - **Level classes** (class 3 + $k$ for level $k$): 40 levels above the airport elevation $E$, 60 m steps up to
    1 260 m, 120 m steps up to 2 700 m, 450 m steps up to 5 400 m. A level's band reaches half the gap to each
    neighbour; its tolerance $\epsilon$ is that half gap plus 10 m (40, 70 or 235 m). The value is the exact level
    $T$. The aircraft captures $T$ gradually, with no due time, and flies level there until a new altitude word
    (`executor.md` §2). The lowest band reaches 30 m below $E$; the top of the grid, 5 625 m above $E$, is a ceiling
    (§5).
  - One column holds both kinds: the class head, the loss, the inputs and the grammar need nothing more, and the masks
    already judge by class. A row that changes only the kind says a new class (rule 7 below).
- **Speed.** The indicated airspeed, the speed a controller assigns. Every row of the whole track has a speed word in
  force, the final approach and the missed approach included; there is no "unspecified". The model is the tower and
  the autopilot together, so the controllers' 5 NM limit on speed instructions does not bind it.

**The air frame.** The heading and speed words are read in the air's frame (wind from the MADIS wind field,
`docs/wind_air_referenced_words.md`). The angle words stay over the ground: the glidepath is a ground path, and no
controller assigns an angle.

## 2 Time: the instruction step

Instructions are said every $\Delta$ seconds, at the instruction steps $i$; step $i$ is at time $i\Delta$. $\Delta$ is
8 s. The steps lie on whole multiples of $\Delta$ of the UTC clock, so all aircraft of a scene share one grid
(`vocabulary.interval`). $\Delta$ must divide the 16 s of observed history, so 2, 4 or 8 s are allowed; the labels and
the closed loop are read at all three.

The first 16 s of a flight are only observed (`OBSERVATION_S`). The first predicted step $i_0$ is the step 16 s after
the first step of the flight.

**Step targets.** A word says the value the aircraft reaches one step after it is heard: the change of heading, speed
and path angle is spread over the step $\Delta$ after the word, then held. There is no lead. A level word is the one
exception: a level has no due time, and the capture takes as many steps as it needs.

## 3 The vertical reach

One model says how the path angle turns and what height a step reaches (`vocabulary.reach`, one definition in C++
`reach.hpp`). The executor's altitude law, the masks and the labeller's corrector all read it; only the executor adds
its own load-factor lag, which the model does not know.

- **The angle law.** From the ground path angle $\gamma_0$ flown when the word is heard, the path angle goes linearly
  to the angle said $\gamma_1$ over the step, then holds it (`ramp_height_m`). A turn of 0.3° at 70 m/s over 8 s asks
  about 0.005 g.
- **The angles of one step.** The angles a step may turn to are those the normal acceleration $a_n$ turns in one step
  at the ground speed $V$, at most $a_n \Delta / V$ from $\gamma_0$ (`step_angles_deg`), within 0.7 of the descent and
  climb limits. The normal acceleration is the executor's full value, not varied.
- **The stop point.** The height where the aircraft ends if it starts to level off now, its path angle turned to 0 at
  $a_n/V$ (`stop_height_m`).
- **The angle interval.** The angles an angle class may say at a row: those of one step whose ramp, and the stop
  point at its end, stay between the row's floor and ceiling (`angle_interval_deg`; the lowest and highest point of
  the ramp — where the ramp crosses level flight, if it does — and the stop point are monotone in $\gamma_1$, so both
  ends are found by bisection). The end of the ramp needs no check of its own: the ramp turns no faster than the
  model of the bounds.

## 4 Grammar

The grammar is one set of rules (C++ `check_row`), used in two ways: the labeller checks each labelled row with it
(`grammar.apply`), and the prior's constrained decoding turns it into the feasibility mask $\mathbf{M}_i^q$ of each
column (`grammar.column_mask`). Heights are above $E$.

1. The first step says a word in every column, and its runway is a candidate.
2. A runway word $k$ after the first step: only if $k \ne R$ while $G$ is false; any candidate while $G$ is true (it
   ends $G$). "Go-around" only while $G$ is false, never at the first step.
3. The altitude class in force after the step must have its band meet the values its kind may say at this row: a
   level class the levels $[L, U]$ (the masks' floor and ceiling, §5, within one step's reach); an angle class the
   angle interval (§3). A value said (a new class with its position, or a position alone) lies inside its kind's
   interval. A row that holds the value in force says no position; where the value in force has left the interval,
   the row must say a new position. $L > U$ is refused by name; the masks never give it.
7. After the first step, a heading, altitude or speed class is never the class in force in its column: "unchanged"
   (with or without a new position) is the one way to keep it. A heading class is relative to the course of its
   runway, so after a change of runway the same heading class may be said again (a new heading).

The numbers of rules 4–6 and 8 are not given again.

**The mask is the rules.** `column_mask` gives, for each word of the column asked, whether some words of the later
columns, among those the caller permits, make the row pass `apply`. A heading or speed word enters the rules only
through rules 1 and 7, so the mask evaluates only the completions of the later altitude column; the tests compare the
mask with every completion through `apply`.

## 5 Masks

The masks remove words. Each mask is one *rule* (`masks/contracts.py` `Rule`); a *contract* names the rules a loop
applies (below). The grammar (§4) and the bound on go-arounds per flight are the language's and always on.

### 5.1 The bounds of the altitude column

At each row, before the altitude word, the masks give the interval $[L, U]$ that the height one step later must lie
in. Each row has one floor and one ceiling, chosen by where the aircraft is, so the floors never contradict each
other:

- **The floor.** Inside the final's region (inside the FAF and the LPV cone): rule 1. Outside it: rule 2, replaced by
  rule 6 on the legs and by rule 11 after a go-around, each raised by rule 15's terrain. In $G$: rule 13 over them.
- **The ceiling.** Rule 13's $M$ under $M$; rule 3's height; the top of the grid (5 625 m above $E$) always.
- **Reach.** A floor that one step cannot reach (a start under it, a floor that rises ahead, terrain) is the highest
  height the step reaches: the aircraft climbs back as steeply as it can. A ceiling under the lowest reachable height
  is that height; a floor above a ceiling wins (`within_reach`, C++). So $[L, U]$ is never empty.
- **The stop-point invariant.** Each row keeps the stop point between the floor and the ceiling. An angle class says
  only angles of its interval (§3). A level class says a level $T$ inside the floor and ceiling, which the step need
  not reach: the capture takes the aircraft no farther than $T$ or the stop point at the word, and both are inside.
  So a level class always has a legal $T$, and every row has a word to say. The test
  `test_every_permitted_altitude_word_keeps_the_flight_within_its_bounds` flies every permitted altitude word with the
  real executor and checks that the next row's stop point is still inside and a word is still sayable.

### 5.2 The procedure masks

From the published procedure of each candidate runway (`masks/procedure.py`, C++ `procedure.hpp`). They act on the
heading and altitude columns, and in the runway column on "go-around". The altitude rules give the floor and ceiling
of §5.1, read for the exact value said, not the class's nominal height. The numbers 7, 12 and 17 are not given again.

1. **The OCS floor.** Inside the region, no height under the W OCS of the LPV minima (FAA Order 8260.58D 3-4-4,
   `Final.ocs_m`), read where the target is due: one $\Delta$ on along the final at the ground speed, past the
   threshold the threshold's elevation. The OCS starts at the threshold's elevation and rises from
   $d_0 = \max(200\ \mathrm{ft},\ 1154\ \mathrm{ft} - \mathrm{TCH}/\tan\theta)$ before the threshold at the angle
   $\arctan(\theta/102)$ ($\theta$ the glidepath angle in degrees), with earth curvature ($r = 20\,890\,537$ ft;
   Formulas 3-4-1, 3-4-2, 3-4-5, 3-4-6). With a 3° glidepath it rises at 1.68°. The X and Y surfaces beside it are not
   read: laterally the region is the LPV cone.
2. **Decision altitude.** Outside the region (and, under rule 6, off the legs), no height under the DA. The DA is a
   decision point on the final (14 CFR 91.175 (c), (e)), so it is no floor inside the region. Outside, the real floors
   (segment altitudes, the minimum vectoring altitude) are higher; the DA is a lower bound, stated.
3. **No climb before the join.** Before the aircraft joins the final, once it has been below the entry height (the
   glidepath at the FAF) by more than the band of the level nearest it, the ceiling is the aircraft's height. Under the
   angle classes: a climbing angle only in a go-around or where a floor asks for it.
4. **Stay in the LPV cone.** Inside the region, no heading word whose straight run of $T = 2\Delta$ at the ground speed
   ends outside the region (`stays_inside`). The region is convex, so the end point decides. No turn is modelled: the
   approximation is stated. "Unchanged" is never blocked.
5. **Stay on the legs** (with 6). Before the FAF, outside the region, on the legs: a heading word only where its
   straight run of $T$ ends on a leg the aircraft may be on, a leg following them, or the region when one of them ends
   at the FAF (`stays_on_legs`). A leg's area is its primary area (8260.58D 3-1-3, 3-1-4, 1-2-5, Table 1-2-1). An
   aircraft falls into one branch and stays on it.
6. **The legs' floor** (with 5). On the legs, no height under the lowest floor of the legs it may be on (the at-or-above
   or at altitude coded at a leg's last fix — Claude's reading, the same as the optimizer's `segments.py`), in place of
   the DA. Under the floor the aircraft may climb back to it over rule 3.
8. **The approach after a go-around.** From a go-around until the aircraft joins a final again (where rule 14 does
   not rule): a heading word whose straight line meets the final approach course only at the approach gate + 2 NM or
   farther (JO 7110.65BB 5-9-1 a), and, where it reaches the course within $T$, at 30° at most (5-9-2 a, TBL 5-9-1).
9. **The interception angle.** Out of $G$, before the join, outside the region: a heading word whose straight line
   reaches the final approach course within $T$ only at 30° at most (5-9-2 a, TBL 5-9-1).
10. **No go-around past the DA point.** Inside the region, at or past the point where the glidepath is at the DA,
    "go-around" is not permitted.
11. **The floor after a go-around.** From a go-around until a join, outside the region, rule 2's floor is the entry
    height, not the DA (AIM 5-4-15 b1). Under it the aircraft may climb back over rule 3.
13. **The missed approach altitude.** In $G$, $M$ is where the climb ends, not a height each step must reach: under $M$
    the height one step later lies between the aircraft's height and $M$; at or above $M$, at or above $M$. A final
    without $M$ is refused by name.
14. **The straight climb.** In $G$, under $M$ by more than the band of the level nearest $M$, the only heading word is
    "unchanged" (JO 7110.65BB 5-6-3 a; the MVA is not read, $M$ stands for it).
15. **The terrain floor.** Outside the region: a heading word $h$'s look-ahead floor $F(h)$ is the highest grid floor
    along its straight run of 60 s. A heading word only where $F(h)$ is at most the aircraft's height or the level in
    force. The floor of rules 2, 6 and 11 is raised to $F$ of the row's heading word once it is drawn ("unchanged":
    the present track).
16. **The terrain floor from a table** (with 15). $F(h)$ read from the airport's look-ahead table.

While $G$ is true, rules 3–6 do not apply. A go-around clears the join and the passage below the entry height. The
runway column permits a runway word only if some heading word stays sayable under it. The procedure masks are named
`procedure-masks-v7`; a prior and a campaign round record the name they were trained under, and no other name opens.

### 5.3 The speed masks

Read in the speaking loop, on the aircraft's approach-speed window (the landing judge's speed window at load factor 1
and its mass, `executor.md` §6), as an indicated airspeed. A type that publishes no approach speed has no window.

- **101, the floor.** Everywhere, no speed class under the window's lower edge plus 1 m/s
  (`SPEED_FLOOR_MARGIN_MPS`). Under the window the executor flies down to its own speed floor, and a climb then
  stalls; the margin covers the executor's tracking at the threshold.
- **106, the ceiling.** On the final (inside the region, out of $G$), no speed class above the window's upper edge,
  and no "unchanged" while the class in force is above it.
- **107, the target.** Rules 101 and 106 test a class's speed; the position moves it up to half a step. Rule 107 keeps
  the speed said (class and position) within the floor (with its margin) and, where 106 binds, the ceiling: the
  speaker draws a new position only in that part of the band (`speed_target_part`), and a position held outside it
  is said again.

### 5.4 Masks of the traffic loops

- **102, the separation mask** (the window loop, `training.md` §5): JO 7110.65BB's IFR separation, its go-around forced
  on the final. Under an angle class its height prediction is not yet extended along the angle law (an open item of
  stage C): it predicts no height there and does not act on angle words.
- **103, the forced go-around** (training rounds only, never a readout): a share of the commanded aircraft is drawn
  each round; on its first approach, inside the region and before the DA point, the runway column permits only
  "go-around" where the other masks permit it. 105 is the same in the last runs of a group only.

### 5.5 Contracts

A contract is a name and its rules written out (`masks/contracts.py`). A campaign, a reader and an export name a
contract (the setting `mask_contract`, the option `--masks <name>`); the code acts on its rules alone, each rule its
own function. A contract never changes: a new rule set is a new contract. One exception: a contract no formal run has
used yet may take a change under its name. The contracts before v9 speak the deleted angle column; their names are
refused by name (`RETIRED`).

| Contract | Rules |
|---|---|
| `approach-v9` | 1, 2, 3, 4, 8, 9, 10, 11, 13, 14, 15, 16, 101, 102, 106 |
| `approach-v10` (default) | `approach-v9` and 107 |
| `approach-v10-no-separation` (stage C) | `approach-v10` without 102 |

Stage C commands one aircraft and draws no separation mask; a loss of separation is still judged. The contracts of
stage D are named when that stage is built.

## 6 Public interface

What the other parts read from the vocabulary:

- `VocabularySpec` and `Words` (`simulation/vocabulary/spec.py`, `words.py`): the grids, the classes, the bands.
- The positions (`vocabulary.positions`) and the step grid (`vocabulary.interval`, `traffic_scene.grid`).
- The reach model (`vocabulary.reach`; C++ `reach.hpp`, which the executor includes).
- The grammar and its masks (`grammar.column_mask`, `procedure.ProcedureMasks`, `masks.speed`, the contracts).
- The candidate runways and their geometry (`vocabulary.airport`).

## 7 Key code

| What | Where |
|---|---|
| The columns, "unchanged", "go-around", the angle classes | `simulation/vocabulary/words.py:46`, `:56` |
| The classes, the bands and the grids | `simulation/vocabulary/words.py:59` (`Words`) |
| The spec (every constant of the reading) | `simulation/vocabulary/spec.py:59` (`VocabularySpec`) |
| The positions in force | `simulation/vocabulary/positions.py:37` (`positions_in_force`) |
| The step grid and the step targets | `simulation/vocabulary/interval.py:84` (`step_target_m`), `:134` (`on_interval`) |
| The observed history | `simulation/traffic_scene/grid.py:21` (`OBSERVATION_S`) |
| The reach model (Python face; C++ `cpp/include/reach/reach.hpp`) | `simulation/vocabulary/reach.py:66` (`ramp_height_m`), `:73` (`angle_interval_deg`) |
| The grammar (Python face; C++ `cpp/src/grammar/`) | `simulation/vocabulary/grammar.py` |
| The mask contracts | `simulation/vocabulary/masks/contracts.py:36` (`Rule`), `:146` (`APPROACH_V9`, `APPROACH_V10`) |
| The procedure masks and their rules | `simulation/vocabulary/masks/procedure.py:576` (`ProcedureMasks`), `:247` (`ProcedureRules`) |
| The OCS floor (definition; C++ `floor_m` computes it) | `simulation/vocabulary/masks/procedure.py:490` (`Final.ocs_m`) |
| The speed masks | `simulation/vocabulary/masks/speed.py:56`, `:64`, `:149` (`speed_target_part`) |
| The separation mask | `simulation/vocabulary/masks/separation.py:456` (`RowCheck`) |
| The forced go-around | `simulation/vocabulary/masks/forced.py:31` (`ForcedGoAround`) |
