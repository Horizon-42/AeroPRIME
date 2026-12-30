# The instruction vocabulary

**Summary.** The vocabulary is the language between the two tiers. It is shared by the prior, which draws the
instructions, the executor, which flies them, and the labeller, which reads them from observed tracks. It defines the
five instruction primitives, their discrete values, the time grid on which instructions are issued, and the grammar,
that is, the rules that say which values are allowed at a step. The thesis describes it in Methodology, "Instruction
Primitives Definition" (`mtd:instrs`), and Table `tab:vocab-summary`.

The symbols are the thesis's (`symbols.md` maps each symbol to its code name). The code is the fact: where the thesis
text says something else, `symbols.md` §3 lists the difference.

---

## 1 Primitives and their order

An instruction $u_i$ has one value for each of the five primitives, in the ordered set
$\mathcal{Q} = (\mathrm{rwy}, \mathrm{hdg}, \mathrm{alt}, \mathrm{fpa}, \mathrm{spd})$. The order is also the order in
which the prior predicts them (the runway first, the speed last). In the code, a primitive is a *column* and a value is
a *word*: `COLUMNS = ("runway", "heading", "altitude", "angle", "speed")`.

Every primitive has the value "unchanged" (`UNCHANGED = -1`): no new instruction, the previous value stays in force.
The instructions in force at step $i$ are $\bar u_i$ (`InForce`): the last value said in each column, plus the runway in
force $R$ and the go-around state $G$.

| Primitive | What it says | Values | Classes (with "unchanged") |
|---|---|---|---|
| rwy | The runway of the approach, or a go-around | one of the $K$ candidate runways of the airport; "go-around" | $K + 1 + 1$ |
| hdg | The track to fly, relative to the course of the runway in force, clockwise | 5° grid | 72 + 1 |
| alt | The level to hold, above the airport elevation $E$ | 40 levels; "no level-off" | 41 + 1 |
| fpa | The steepness of the change to that level | level; descent 1–4; climb | 6 + 1 |
| spd | The ground speed to hold | 20–250 m/s on a 5 m/s grid; "unspecified" | 48 + 1 |

The values (instruction spec `ts-instruction-spec-v10`, reading rule `instruction-v8`, artefact
`instruction_language/v24_20261101`):

- **Runway.** A candidate is a runway end of the airport with a published LPV approach. "Go-around" (`RUNWAY_GO_AROUND = -2`)
  does not change the runway in force; it sets $G$. The next runway value ends $G$. The candidate set and its geometry
  (threshold, course, threshold crossing height TCH, glidepath angle, decision altitude) are the artefact's
  `candidates.json`.
- **Heading.** The track is relative to the course of the runway in force, so the same value means the same thing at
  every airport. Since wind is not modelled, track and heading are the same here. The tolerance of a heading value is
  4.5°.
- **Altitude.** The grid is 60 m steps up to 1 260 m, 120 m steps up to 2 700 m and 450 m steps up to 5 400 m above
  $E$. Each level has a band $\epsilon$ (half the larger gap to its neighbours plus 10 m: 40, 70 or 235 m). "No level-off"
  means: descend on the angle in force and do not stop at a level (the final descent).
- **Angle.** The descent classes have the edges −0.5°, 2.0°, 2.75°, 3.75°, 10.0° and fly the centres 1.5°, 2.5°, 3.0°,
  4.5°. "Level" holds the height, "climb" climbs at 1.25° (up to 15° when read). The edges come from the data.
- **Speed.** Ground speed, not airspeed, because the observed tracks give ground speed. "Unspecified" leaves the
  speed to the executor's approach speed schedule (the final approach).

## 2 Time: the instruction step and the lead

Instructions are issued every $\Delta$ seconds, at the instruction steps $i$; step $i$ is at time $i\Delta$. $\Delta$ is
4 s. The steps lie on whole multiples of $\Delta$ of the UTC clock, so all aircraft of a scene share one grid
(`vocabulary.interval`). $\Delta$ must divide the 16 s of observed history, so 2, 4 or 8 s are allowed (the ablation of
$\Delta$ reads these three).

The first $16\ \mathrm{s}$ of a flight are only observed (`OBSERVATION_S`). The first predicted step $i_0$ is the step
16 s after the first step of the flight.

An instruction describes the target that the aircraft must reach one lead $T_{\mathrm{lead}}$ after the step at which it
is issued, not its state at that step. $T_{\mathrm{lead}} = 4\ \mathrm{s}$. The spec holds one lead for each kind of
target: `heading_lead_s`, `angle_lead_s` (also for the altitude value and for a go-around, which are issued with the
angle) and `speed_lead_s`; all three are 4 s.

## 3 Grammar

The grammar is one set of rules (C++, `check_row`), used in two ways: the labeller checks each labelled step with it
(`grammar.apply`), and the prior's constrained decoding turns it into the feasibility mask $\mathbf{M}_i^q$ of each
column (`grammar.column_mask`). Heights are above $E$.

1. The first step says a value in every column, and its runway is a candidate.
2. A runway value $k$ after the first step: only if $k \ne R$ while $G$ is false; any candidate while $G$ is true (it
   ends $G$). "Go-around" only while $G$ is false, never at the first step.
3. When an altitude or angle value is said, the level and the angle in force must agree at the aircraft's height: a
   level more than its band below the aircraft needs a descent class, more than its band above it needs the climb.
4. "No level-off" needs a descent class in force or in the same step.
5. "No level-off" is not said while $G$ is true.
6. A go-around said while "no level-off" is in force also says a level above the aircraft (so that rule 3 makes it
   climb).

## 4 Procedure masks

More masks come from the published procedure of each candidate runway. They act on the heading, altitude and angle
columns only, and only in post-training and in closed-loop generation (`vocabulary.procedure`, C++ `procedure.hpp`):

1. **OCS floor.** Inside the final approach region (inside the final approach fix and the LPV cone), no level below
   the W OCS of the LPV minima (FAA Order 8260.58D 3-4-4; `Final.ocs_m`, C++ `floor_m`): it starts at the threshold's
   elevation, rises from $d_0 = \max(200\ \mathrm{ft},\ 1154\ \mathrm{ft} - \mathrm{TCH}/\tan\theta)$ before the
   threshold at the angle $\arctan(\theta/102)$ ($\theta$ the glidepath angle in degrees), with earth curvature
   ($r = 20\,890\,537$ ft; Formulas 3-4-1, 3-4-2, 3-4-5, 3-4-6). With a 3° glidepath it rises at 1.68°, so it is
   61 m–127 m before the threshold at the threshold's elevation and some 200–360 m below the glidepath at the final
   approach fix of the five airports. The X and Y surfaces beside it are not read: the region is the LPV cone.
2. **Decision altitude.** Outside that region (and, under rule 6, off the legs), no level below the decision altitude.
3. **No climb before the join.** Before the aircraft joins the final, once it has been below the entry height (the
   glidepath at the final approach fix), no climb.
4. **Stay in the LPV cone (optional, off by default).** Inside the region, no heading word whose straight run leaves
   the region: the aircraft flies the word's track (its class relative to the course of the runway in force) at its
   current ground speed for $T = \Delta + L_h$ ($L_h$ the heading lead, 4 s), and the word is blocked when the end
   point is outside the region (C++ `stays_inside`). Only the end point is checked; the
   region is convex, so the straight run between two inside points stays inside. No turn is modelled: the
   approximation is stated, not silent. A run past the threshold, or back beyond the final approach fix, is outside, so
   near the threshold every said heading word except those that stay within the cone for $T$ is blocked; "unchanged"
   is never blocked. The first step of a sentence is 25 km out, never inside the region, so its required heading word
   is never blocked.
5. **Stay on the legs (optional, off by default).** Before the final approach fix the procedure is a set of legs:
   the final branch from the IF to the FAF and every transition from an IAF to the fix it merges on (straight IF/TF
   legs; a leg two branches share is one leg; a hold in lieu of a procedure turn and a transition from a VOR whose
   position the procedure document does not hold give none). A leg's area is its primary area (FAA Order 8260.58D
   3-1-3, 3-1-4, 1-2-5, Table 1-2-1): 2 NM each side of the line, 4 NM beyond 30 NM of the airport reference point
   narrowing at 30° after it, narrowing from 2 NM before the FAF to the X OCS's outer boundary there
   ($X = 0.10752\,d + 678.496$ ft, Formula 3-4-7), cut square at both ends, with a disk about a fix a turn follows
   (radius the half width there: the outer arc of a fly-by turn). A turn whose fly-by cut,
   $R(\sec(	heta/2) - 1)$ with $R$ of 1-2-5 c at 250 KIAS + 30 kt and 25.49° bank, leaves the area is refused
   when the legs are built. Each aircraft keeps the legs it may be on (C++ `legs_after`): before it is
   on the procedure, every leg holding it; on it, the legs it was on and those following them that hold it; none of
   those, every leg holding it again. Cleared by a go-around and once the final is joined. So an aircraft falls into
   one branch and stays on it: where branches overlap it may be on both, flying on leaves one. On the legs (outside
   the region, before the join), a heading word is blocked when its straight run of $T$ ends on none of the legs it
   may be on, the legs following them, or the region when a leg into the FAF is one of them (C++ `stays_on_legs`): the union over every branch it may be on.
6. **The legs' floor (with 5).** On the legs, no level below the lowest floor of the legs it may be on, and no "no
   level-off" more than its band below it; a leg's floor is the at-or-above or at altitude coded at its last fix
   (the CIFP codes a fix's altitude on the leg that ends at it; 8260.58D does not say which segment a fix's altitude
   rules — Claude's reading, the same as the optimizer's `segments.py`). It replaces the decision altitude there. No
   ceiling: an "at" or "at or below" altitude holds at the fix, and the mask does not know how far the fix is. Over
   mask 3 (the user, 2026-11-14): an aircraft more than the band of "no level-off" below the floor may climb back to
   it — mask 3 then bars only the levels more than their band above the floor, and not the climb class.

The rules are named by one setting, `procedure_rules` ∈ `PROCEDURE_RULES`: `final` (1–3, the default; a record
without it reads so, the standing permission of 2026-10-07), `lpv-cone` (1–4), `full` (1–6) — free generation and
stage C and D `--procedure-rules`. Rules 5 and 6 are for a model trained under them, not for the models trained
before: they do not know radar vectors (the user, 2026-11-14). Every landed aircraft enters the procedure: the final
is the last part of every branch.

A mask blocks a value when it is drawn, never "unchanged". While $G$ is true, masks 3–6 do not apply.

**The structure.** The rules a loop speaks under are one value, `ProcedureRules` (C++ `ProcedureRules`), built once
where the loop is built (`ProcedureRules.of(procedure_rules, Δ, spec)`: $T$ under `lpv-cone` and `full`, the legs under `full`); the
masks of each column are one function (`heading_rules`, `altitude_rules`, `angle_rules`) over one reading of where the
aircraft stands (`Standing`). A rule that is off removes no word, so under `final` the masks, the words and the tracks
are those before rules 4–6, and under `lpv-cone` the legs change nothing. The runway column reads the heading column's procedure mask under each runway word (a runway word
is permitted only if some heading word stays sayable).

The masks are named `procedure-masks-v6` (`PROCEDURE_MASKS`; a prior and a campaign round record the name they were
trained under; rules 4–6 are v6 as well — v6 was never used before them, the user
2026-11-14). The masks before the OCS floor, `procedure-masks-v5`, read mask 1 as the glidepath minus 60 m; a model
recorded under v5 opens and speaks under v6 (the user, 2026-11-14: `EARLIER_MASKS`, `opens_under_today`); no other name
opens. The measurement behind the change (the labelled words, the observed and the closed-loop tracks against both
floors): `readouts/2026-11-14_lpv_ocs_floor.zh.md`.

## 5 Public interface

What the other parts read from the vocabulary:

- `VocabularySpec` and `Words` (`simulation/vocabulary/spec.py`, `words.py`): the grids, the leads, the class counts.
- The grammar and its masks (`grammar.column_mask`, `procedure.ProcedureMasks`).
- The step grid (`vocabulary.interval`, `traffic_scene.grid`).
- The candidate runways and their geometry (`vocabulary.airport`).

## 6 Key code

| What | Where |
|---|---|
| The columns, "unchanged", "go-around" | `simulation/vocabulary/words.py:23` |
| The class counts and the grids | `simulation/vocabulary/words.py:31` (`Words`) |
| The spec (every constant of the reading) | `simulation/vocabulary/spec.py:51` (`VocabularySpec`) |
| The grammar (Python face) | `simulation/vocabulary/grammar.py` |
| The grammar and masks (C++) | `simulation/vocabulary/cpp/` |
| The Δ grid | `simulation/vocabulary/interval.py` |
| The observed history | `simulation/traffic_scene/grid.py:19` (`OBSERVATION_S`) |
| The procedure masks | `simulation/vocabulary/procedure.py:189` (`ProcedureMasks`) |
| The OCS floor (definition; C++ `floor_m` computes it) | `simulation/vocabulary/procedure.py:129` (`Final.ocs_m`) |
| The speed mask (the caller's, in post-training: `training.md` §5) | `simulation/vocabulary/speed_mask.py:110` (`speed_check`) |
| The separation mask (the caller's, in post-training: `training.md` §5) | `simulation/vocabulary/separation_mask.py:194` (`RowCheck`) |
