"""The procedure masks: feasibility masks from the procedure of the runway R on the heading and altitude words (the
hdg and alt primitives) that the prior draws. Torch-free.

For each candidate runway (its final, `Final`), the region is inside its FAF and its LPV cone; the join is the first
row inside it. The heading rules remove heading words; the altitude rules bound the exact target an altitude word says
(notes/two_tier4_offset_stage_b_handover.zh.md §2.4): a floor (the lower bound L) and a ceiling (the upper bound U),
which grammar rule 3 intersects with the reach of one step (`vocabulary.reach`); the altitude column permits a class
whose band meets them (`altitude_permitted`, C++). Each rule is one `vocabulary.masks.contracts.Rule`; a loop applies
those its mask contract names (`ProcedureRules.of`), and the groups below (`contracts.Group`) only name rules that go
together: the final rules 1 and 3, the legs 5 and 6, the general group 2 and 9, the go-around group 8, 10, 11, 13 and
14. Rules 7 (the go-around straight to the MAP; deleted 2026-11-20), 12 and 17 (the level-offs of a descent class;
deleted with the angle column, 2026-12-06) are not given again.

1. **The OCS floor** (the procedure group), inside the region: the final's W obstacle clearance surface (OCS) of FAA Order 8260.58D
   3-4-4, the surface under the glidepath that the LPV minima protect (nowhere else: the RNAV floors outside the FAF
   disagree with 10–14 % of the recorded tracks). The floor: the OCS where the target is due — one Δ on along the
   final at the ground speed (`ProcedureRules.due_s`), past the threshold the threshold's elevation (the user,
   2026-12-06: a floor is read where the height it bounds is flown; read where the aircraft is, it lay above the last
   word's target on the glidepath within ~535 m of the threshold at Δ 8 s).
2. **The DA** (the general group), outside the region (read from the geometry, also with the procedure group off:
   below the DA an approach continues to the landing, 14 CFR 91.175 (c)) and, under rule 6, off the legs: before the
   join, and after it when the aircraft has left the region. The floor: the DA (after a go-around, under rule 11, the
   entry height).
3. **No climb** (the procedure group), before the join, once the aircraft has been below the entry height (the glidepath at the FAF) by more
   than the band ε of the level nearest the entry height: the ceiling is the aircraft's height.
4. **The LPV cone** (the procedure group ``full``), inside the region: a heading
   word only where its track (relative to the course of R, `Words.heading_relative_deg`) flown straight for T at the
   aircraft's ground speed ends inside the region (`stays_inside`). T = 2Δ: after a heading word, the
   next one is said a Δ later at the earliest and its track is reached one Δ after that (step targets), so for T the
   aircraft flies this word. The region is convex, so the end alone decides; past the threshold or back beyond the FAF is outside it
   (the final is left by a go-around only). An approximation, stated: the line has no turn; the executor turns at a
   bounded rate, so the flown path bulges a little more to the turn's side, and the mask is a little wide. The first
   step (which must say a heading word) is said at the start of a sentence, 25 km out, never inside the region.
5. **The legs** (the procedure group ``full``, with 6), before the join, outside the region, on the legs: a
   heading word only where its straight run of T ends on a leg the aircraft may be on, a leg following them, or inside
   the region when one of them ends at the FAF (`stays_on_legs`). The union over every branch it may be on.
6. **The legs' floor**, where rule 5 reads: the floor is the lowest floor of the legs it may be on (`Standing.floor_m`,
   C++; in place of the DA). No ceiling. Over rule 3 (the user, 2026-11-14): under the floor, the aircraft may climb
   back to it — rule 3's ceiling is then the floor.
8. **The approach after a go-around** (the go-around group), from the go-around until the aircraft joins a final
   again, where rule 14 does not rule: a heading word whose straight line meets the final approach course only at the approach gate + 2 NM or
   farther from the threshold (7110.65BB 5-9-1 a; the gate: the P/CG's, max(FAF + 1 NM, 5 NM)), and, where it would
   reach the course within T, at an angle of at most 30° (5-9-2 a, TBL 5-9-1). A word that meets no course is
   permitted. The quoted texts and our reading: `procedure.cpp` `go_around_rules`; the numbers: `traffic_scene.final`.
   No altitude floor after the go-around beyond rules 1 and 2 (the MVA of 4-8-9 d is not read).
9. **The interception angle** (the general group): out of G, before the
   aircraft joins a final, outside the region, a heading word whose straight line reaches the final approach course
   within T only at 30° from the course at most (7110.65BB 5-9-2 a, TBL 5-9-1). After a go-around rule 8 holds the
   same test. The text and our reading: `procedure.cpp` `intercept_rule`.

10. **The go-around before the DA point** (the go-around group): inside the region of the runway in force, at or past its DA point
   (`Final.da_point_m`: where the published glidepath is at the DA) the runway word "go-around" is not permitted —
   the model's own and a forced one alike. Outside the region it stays permitted. The runway column's rule, in
   `runway_allowed` (`compose.cpp`).
11. **The floor after a go-around** (the go-around group): from a go-around until the aircraft joins a final again, outside the region, rule 2's floor is the
   entry height (the glidepath at the FAF, `Final.entry_m`), not the DA. AIM 5-4-15 b1: "The assigned altitude must be
   maintained until intercepting the glidepath, unless cleared otherwise by ATC" (quoted in
   `docs/literature/arrival_separation/established_and_wide_parallels.md`); our reading: the vectored approach after a
   go-around meets the glidepath from its entry height or above, never from the DA. The published missed approach
   altitude is read by rules 13 and 14, not by this rule. Inside the region rule 1 rules. Under the entry height, the
   aircraft may climb back to it over rule 3 (as under rule 6).
13. **The missed approach altitude** (the go-around group): in G (from the row that says "go-around" until a runway word
   ends it) the published missed approach altitude M (`Final.missed_m`: the CIFP's at-or-above altitude of the missed
   approach holding fix, the altitude the published missed approach climbs to) is where the climb ends, not a target
   each step must reach (the user, 2026-12-06): under M a target between the aircraft's height and M (the floor the
   height, the ceiling M); at or above M, a target at or above M. No M published: no rule. Measured (v24): M is 538–1,383 m above E (median
   726 m), 175 m above the entry height at the median; the 72 recorded train go-arounds climbed to a median 781 m within
   10 min (5 % quantile 599 m). The published missed approach track is not read: the heading in G is free but for
   rule 8 and the separation mask.

14. **The straight climb under the missed approach altitude** (the go-around group): in G, where the aircraft is under M by more than the band of
   the level nearest M (`masks.base` `under_level`, the one reading the separation mask shares), the only heading word
   is "unchanged": the go-around climbs straight (rule 13 and grammar rule 3 make it climb) until it reaches M. At or
   above M the heading is free but for rule 8. Our reading of
   7110.65BB 5-6-3 a (summarised in `docs/literature/go_around/README.md`): a missed approach is vectored below the
   minimum altitude only under facility rules, one of them with its climb uninterrupted; the MVA is not read, M stands
   for it.

15. **The terrain floor** (`masks.terrain`, whose module docstring defines the grid; the user 2026-11-21), outside the
   region (inside it rule 1): a heading word h's look-ahead floor F(h) is the highest grid floor along its straight
   run of T = 60 s ("unchanged": the present track at the ground speed). A heading word (not "unchanged") only where
   F(h) ≤ max(the aircraft's height, the level of its altitude class in force) — rule 14 over this part. The floor of
   rules 2, 6 and 11 is raised to F of the row's heading word once it is drawn ("unchanged": the present track; the
   user 2026-11-21: the heading first, then the altitude for it); before the draw — the heading draw's look-ahead at
   the later columns — to the highest F(h) of the heading words every heading rule permits, "unchanged" included;
   under it rule 3 does not bar the climb back (terrain over rule 3). The two floors differ both ways: a higher one
   raises L and frees the climb back to it, so the heading draw's look-ahead is no promise that a caller's altitude
   mask leaves a word after the draw (D62 names such a row).
   Every aircraft's track is then an input (`permitted`'s ``track_deg``).
16. **The terrain floor from a table** (`masks.terrain`, rule 16; the user 2026-11-22), only with 15: F(h) read from
   the airport's look-ahead table (at or above rule 15's sampled F; a run longer than the table's last tier sampled).

A heading rule never blocks "unchanged". In the altitude column "unchanged" is permitted where the band of the class
in force meets the bounds (grammar rule 3 the same, within the reach).

THE BOUNDS AND THE REACH (the user, 2026-12-06: a floor is never passed below; the floors' order and reach must not
contradict). Each row's floor is the highest floor that applies where it rules: rule 1 inside the region; outside it
rule 2, or rule 6 on the legs, or rule 11 after a go-around, each raised by rule 15's terrain; in G, rule 13 over them.
The ceilings: rule 13's M under M, rule 3's height. A floor one step cannot reach (the aircraft is under it: a start
state, a floor that rises ahead, terrain) is the highest height the step reaches — the aircraft climbs back as steeply
as it can, no step must reach the floor —, a ceiling under the lowest reachable height that height, and a floor above
a ceiling wins (`within_reach`, C++). So [L, U] is never empty and never below a floor the step can reach. **While G (the go-around flag) is true** rules
3–6 do not apply (rules 8 and 14 do); a go-around clears the join and the passage below the entry height, and while G is true neither is kept.
Rules 1 and 2 are floors and apply. At the row whose runway word ends G, G is false after the word: the join and the
passage start again at that row (its masks read the row's own state, `permitted`, and keep it, `after_row`), not one
row later.

THE OCS FLOOR (the user, 2026-11-14: the LPV minima as the order writes them, in place of the published glidepath
− 60 m, the optimizer's own tolerance). The W OCS is a flat plane that begins at the threshold's elevation and rises
along the course from its origin, `max(200 ft, 1154 ft − TCH / tan θ)` before the threshold (Formula 3-4-2), at the
angle `atan(θ / 102)` (Formulas 3-4-1, 3-4-5; θ the glidepath angle in degrees: 1.68° for 3°). Its elevation abeam
a point d before the threshold, over the curved earth, is Formula 3-4-6: `(r + LTPelev) cos(angle) / cos((d − origin)
/ r + angle) − r`, r the order's earth radius (1-2-2: 20,890,537 ft). Between the threshold and the origin it is the
threshold's elevation. The floor binds inside the region as the edge did; laterally the region stays the LPV cone (the
W surface is 4–8 % wider; its X and Y surfaces, for obstacles off the course, are not read).

Heights are above the airport elevation E, as the level words are. The vertical path (TCH, glidepath angle, DA) is the
artefact's (`candidates.json`); the FAF and the LPV cone are the FAA CIFP procedure's
(`flight_scenarios.procedure_final`, `final_approach.fas_geometry`), read by `labeller.procedure`
(`airport_finals`), and their documents' sha256 are part of a prior's identity of its masks (`procedure_digests` there).
A prior recorded under `EARLIER_MASKS` (the glidepath − 60 m edge) opens and speaks under today's `PROCEDURE_MASKS`
(the user, 2026-11-14: one permission; its files are not changed, and what it writes now records `PROCEDURE_MASKS`):
`opens_under_today`. The rules a loop applies are its mask contract (`vocabulary.masks.contracts`).

THE LEGS (the user, 2026-11-14: the whole GPS procedure, every branch or'd; for a model trained under them, not the
models before, so radar vectors are not considered; every landed aircraft enters it, the final being the last part of
every branch). Before the FAF the procedure is legs (`Leg`, `build_legs`): the final branch from the IF to the FAF and
every transition, straight IF/TF legs, a leg two branches share one leg. A leg's area is its primary area (8260.58D
3-1-3, 3-1-4, 1-2-5, Table 1-2-1; `PRIMARY_HALF_WIDTH_M` and the constants after it): 2 NM each side, 4 NM beyond
30 NM of the ARP narrowing at 30° after it, narrowing from 2 NM before the PFAF to the X OCS's boundary there, cut
square at both ends, with a disk about a fix a turn follows (the outer arc of a fly-by turn). The primary area alone,
not the secondary (Claude's choice: where the aircraft flies by design; one constant). A leg's floor is its last
fix's at-or-above or at altitude (Claude's reading; 8260.58D is silent; the optimizer's `segments.py` reads the same).
Each aircraft keeps, for each final, the legs it may be on (`legs_after`, C++): before it is on the procedure, every leg
holding it; on it, the legs it was on and those following them that hold it; none of those, every leg holding it
again; cleared by a go-around (and kept as the row's own on the row whose word ends G) and once it joins the final.
So it falls into one branch and converges on it. Not built: ceilings ("at" and "at or below" hold at the fix), the
direction along a leg (a run back along it stays on it; the reward rules that), a descent to reach a fix's altitude.

THE STRUCTURE (the user, 2026-11-14: a switch acts in one place). The procedure data (each candidate's final), the state
(where each aircraft has joined each final and dipped under its entry height) and the rules (each rules one column and
only removes words or narrows the bounds): the columns are always the two of `ProcedureMasks.columns`. The rules a loop applies are a
value built once, when the loop is built, from its mask contract (`ProcedureRules.of`); in C++ each rule is one
function (or one condition of the shared standing: the floor that binds), and a rule that is off removes no word and
bounds nothing. The
legs before the FAF are more procedure data (`Final.legs`), state (`on_legs`) and rules (5, 6) of the same kind. Where
two rules rule one word, both apply (rule 8 permits only words rule 9 permits). Rules 8 and 11 read
one more state: `reapproach`, in a go-around since it last joined a final.

The masks are computed for every aircraft at once, in C++ (`simulation/vocabulary/cpp/`, `procedure.hpp`). This module holds
the data and the state: each aircraft's finals as numbers by aircraft and candidate (`final_values`, in the C++ field
order `cpp.FINAL_FIELDS`), each value computed as `Final` and `vocabulary.airport.relative_to_runway` compute it (the
course's unit vector with `math`, the OCS's origin and angle), and where each aircraft has joined each final and dipped
under its entry height. The region and the OCS floor are computed once, in C++ (`procedure.cpp` `on_final`,
`floor_m`): `Final.inside` and `Final.floor_m` read them through `cpp.region`; `Final.ocs_m` is the floor's definition
in Python. Rules 4–6 are C++ alone (2026-11-16, the user: the masks are C++; their numpy definitions and the tests that
compared the C++ with them are not in this repository).

Design: prior.md §4, §6, §8, §9 (D14, D58, D64, D96); vocabulary.md (D52, D61); outline.md (D187); multi_control.md
(D150, D188).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from geokit import FT_M, NM_M

from final_approach.fas_geometry import FasCourseGeometry
from traffic_scene.final import (APPROACH_GATE_BEYOND_FAF_M, APPROACH_GATE_MIN_M, INTERCEPT_OUTSIDE_GATE_M,
                                 MAX_INTERCEPT_DEG)
from final_approach.glidepath import curvature_radius_m
from vocabulary.airport import AirportGeometry, published_glidepath_height_m
from vocabulary.grammar import cpp, vocabulary
from vocabulary.masks.contracts import PROCEDURE_RULES, MaskContract, Rule
from vocabulary.masks.terrain import HORIZON_S, SAMPLE_M, SECTOR_DEG, TIERS_M
from vocabulary.terrain import GridStack, LookaheadTable, grid_stack
from vocabulary.words import ALTITUDE, HEADING, Words

#: FAA Order 8260.58D, the W OCS: its angle is atan(θ / `OCS_SLOPE_DEGREES`) for a glidepath angle θ in degrees
#: (Formulas 3-4-1, 3-4-5: the slope 102/θ).
OCS_SLOPE_DEGREES = 102.0
#: 8260.58D Formula 3-4-2: the rising slope begins `max(OCS_ORIGIN_MIN_M, OCS_ORIGIN_BASE_M − TCH / tan θ)` before the
#: threshold (200 ft and 1154 ft).
OCS_ORIGIN_MIN_M = 200.0 * FT_M
OCS_ORIGIN_BASE_M = 1154.0 * FT_M
#: 8260.58D 1-2-2: the mean radius of the earth r of its formulas, 20,890,537 ft.
OCS_EARTH_RADIUS_M = 20890537.0 * FT_M
#: FAA Order 8260.58D, the legs before the FAF (`docs/literature/procedure_hard_constraints/
#: faa_8260_58d_initial_intermediate.md`): the initial and intermediate segments are RNP APCH, XTT 1.00 NM, the primary
#: area 2 × XTT either side of the course (3-1-3, 3-1-4, 1-2-5 b(2)(a), Table 1-2-1) ...
PRIMARY_HALF_WIDTH_M = 2.0 * 1.00 * NM_M
#: ... with an effective XTT of 2.00 beyond 30 NM from the ARP (Table 1-2-1 footnote 2), ...
WIDE_HALF_WIDTH_M = 2.0 * 2.00 * NM_M
TERMINAL_RADIUS_M = 30.0 * NM_M
#: ... narrowing inbound from the 30 NM point at 30° to the course (1-2-5 b(2)(b), 1 a): over (4 − 2) NM / tan 30°.
WIDE_TAPER_M = (WIDE_HALF_WIDTH_M - PRIMARY_HALF_WIDTH_M) / math.tan(math.radians(30.0))
#: Into an LPV final the primary area narrows uniformly from 2 NM before the PFAF to the X OCS's outer boundary abeam
#: it (3-1-4 d(2)), X = 0.10752 d + 678.496 ft, d the PFAF's distance from the LTP, 200 ft ≤ d ≤ 50,200 ft (3-4-4 e(1),
#: Formula 3-4-7).
PFAF_TAPER_M = 2.0 * NM_M
X_OCS_SLOPE = 0.10752
X_OCS_BASE_M = 678.496 * FT_M
X_OCS_RANGE_M = (200.0 * FT_M, 50200.0 * FT_M)
#: A fly-by turn of θ at a fix cuts inside it, at most R (sec(θ/2) − 1) from the fix; `build_legs` refuses a turn
#: whose cut would leave the two legs' areas. R = V² / (tan φ · 68625.4) NM, V in knots (8260.58D 1-2-5 c): V the
#: ground speed of 250 KIAS (initial and intermediate, CAT C/D, Table 1-2-2) taken as true airspeed, plus the 30 kt
#: tailwind of 1-2-5 c; φ = 25.49° (XTT ≥ 1.00). An assumption, stated: the speed is the order's design speed, not the
#: executor's (70–130 m/s ground speed, a smaller R).
TURN_RADIUS_M = (250.0 + 30.0) ** 2 / (math.tan(math.radians(25.49)) * 68625.4) * NM_M
#: The most legs a final may have: the masks hold a set of legs as 64 bits.
MOST_LEGS = 64
#: How far a CIFP document's threshold may lie from the candidate's, m. MIRROR of the optimizer's
#: `scenario_solve.FRAME_ANCHOR_TOLERANCE_M` (not on this package's import path); `tests/test_prior_speaker.py`
#: checks the two agree.
THRESHOLD_TOLERANCE_M = 150.0
#: The name of the procedure data and of rules 1–3 a prior's files carry (its ``procedure_masks.json``, its teacher-forced
#: val readout, `prior_validation`, and the Training view's procedure file). v5: the row whose runway word ends G reads
#: and keeps its own state. v6: the OCS floor in place of the glidepath − 60 m edge. Which rules a loop applies is its
#: mask contract (`vocabulary.masks.contracts`, 2026-11-21), which checkpoints and readouts of loops record. v7: the
#: altitude rules bound the exact target (a floor and a ceiling), no angle column, rules 12 and 17 deleted
#: (notes/two_tier4_offset_stage_b_handover.zh.md §2.4).
PROCEDURE_MASKS = "procedure-masks-v7"
#: The earlier sets whose priors open under `PROCEDURE_MASKS` (module docstring): none — a prior of v5 or v6 speaks
#: angle words.
EARLIER_MASKS: tuple[str, ...] = ()


def opens_under_today(recorded: str) -> bool:
    """Whether a prior whose record names the masks ``recorded`` opens and speaks under `PROCEDURE_MASKS`:
    today's set, or one of `EARLIER_MASKS`."""
    return recorded == PROCEDURE_MASKS or recorded in EARLIER_MASKS


#: The rules on when a loop names none: rules 1–3, the final and the DA floor (a prior's teacher-forced readout,
#: `prior_validation`; a speaker built without a contract).
ALWAYS_ON = frozenset({Rule.OCS_FLOOR, Rule.DA_FLOOR, Rule.NO_CLIMB_BEFORE_JOIN})
#: The rules that read T, the time a heading word is flown straight before another can act.
HEADING_HORIZON_RULES = frozenset({Rule.LPV_CONE, Rule.LEGS, Rule.REAPPROACH, Rule.INTERCEPT_ANGLE})


@dataclass(frozen=True)
class ProcedureRules:
    """The procedure rules a speaking loop applies (module docstring: the structure) and the times they read, built once
    when the loop is built from its mask contract (`of`). ``rules``: procedure rules only (`contracts.PROCEDURE_RULES`);
    ``heading_horizon_s``: T of rules 4, 5, 8 and 9, required where one of them is on. The default: `ALWAYS_ON`.
    ``due_s``: the row interval Δ, always given — an altitude target is due one Δ after it is said, and rule 1 reads the
    OCS where it is due (one Δ on along the final at the ground speed; the user, 2026-12-06)."""

    rules: frozenset[Rule] = ALWAYS_ON
    heading_horizon_s: float | None = None
    due_s: float = field(kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", frozenset(Rule(r) for r in self.rules))
        if not self.rules <= PROCEDURE_RULES:
            raise ValueError(f"procedure rules: {sorted(self.rules - PROCEDURE_RULES)} act in the loops, not here")
        if (Rule.LEGS in self.rules) != (Rule.LEGS_FLOOR in self.rules):
            raise ValueError("rules 5 and 6 read the same legs, one with the other")
        if (self.heading_horizon_s is None) != (not self.rules & HEADING_HORIZON_RULES):
            raise ValueError("T of rules 4, 5, 8 and 9 is given exactly where one of them is on")
        if not self.due_s > 0.0:
            raise ValueError(f"the row interval Δ the targets are due after: {self.due_s} s")

    @staticmethod
    def of(contract: MaskContract, interval_s: float) -> ProcedureRules:
        """The procedure rules of the mask contract ``contract`` (`contracts.MaskContract.procedure`) in a loop of row
        interval Δ ``interval_s``: T = 2Δ for rules 4, 5, 8 and 9 where one of them is on — after a heading word, the
        next one is said a Δ later at the earliest, and its track is reached one Δ after that (step targets: a word
        says the value at the next row)."""
        rules = contract.procedure
        return ProcedureRules(rules, 2.0 * interval_s if rules & HEADING_HORIZON_RULES else None, due_s=interval_s)

    def values(self) -> dict[str, object]:
        """The rules as the C++ masks read them (`procedure_rules` in `bindings/module.cpp`): the rules' numbers, T (0
        where no rule reads it), Δ and the regulations' numbers of rules 8 and 9 (`traffic_scene.final`)."""
        return {"rules": sorted(int(r) for r in self.rules),
                "heading_horizon_s": self.heading_horizon_s or 0.0, "due_s": self.due_s,
                "max_intercept_deg": MAX_INTERCEPT_DEG, "gate_beyond_faf_m": APPROACH_GATE_BEYOND_FAF_M,
                "gate_min_m": APPROACH_GATE_MIN_M, "outside_gate_m": INTERCEPT_OUTSIDE_GATE_M}


@dataclass(frozen=True)
class ProcedurePoint:
    """A fix of a branch of the procedure in the airport frame, with the lowest altitude coded on the leg that ends at
    it (its at-or-above or at value) above E, or None (a branch's first fix)."""

    ident: str
    e_m: float
    n_m: float
    floor_m: float | None


@dataclass(frozen=True)
class Leg:
    """One leg of a final's procedure before its FAF, from one fix to the next (`build_legs`): its line, its primary
    area (`half_width_at`) and its floor, heights above E; ``following`` the legs (indices into the final's legs) that
    follow it; ``into_final`` when it ends at the FAF (the final's region follows)."""

    start_e_m: float
    start_n_m: float
    along_e: float
    along_n: float
    length_m: float
    wide_until_m: float          # NaN: never beyond 30 NM from the ARP
    taper_from_m: float          # NaN: never within 2 NM of the PFAF
    faf_half_width_m: float
    turn_radius_m: float         # NaN: no turn follows
    floor_m: float
    following: tuple[int, ...]
    into_final: bool

    def half_width_at(self, s: np.ndarray) -> np.ndarray:
        """The primary area's half width at the distances ``s`` along the leg: `PRIMARY_HALF_WIDTH_M`; the wide one
        before the 30 NM point, narrowing over `WIDE_TAPER_M` after it; narrowing over `PFAF_TAPER_M` from
        ``taper_from_m`` to ``faf_half_width_m`` (the same operations as `procedure.cpp` `half_width_at`)."""
        s = np.asarray(s, dtype=np.float64)
        w = np.full(s.shape, PRIMARY_HALF_WIDTH_M)
        tapering = WIDE_HALF_WIDTH_M + (s - self.wide_until_m) * (PRIMARY_HALF_WIDTH_M - WIDE_HALF_WIDTH_M) \
            / WIDE_TAPER_M
        w = np.where(s < self.wide_until_m, WIDE_HALF_WIDTH_M,
                     np.where(s < self.wide_until_m + WIDE_TAPER_M, tapering, w))
        narrowing = PRIMARY_HALF_WIDTH_M + (s - self.taper_from_m) * (self.faf_half_width_m - PRIMARY_HALF_WIDTH_M) \
            / PFAF_TAPER_M
        return np.where(s > self.taper_from_m, narrowing, w)

    def values(self) -> np.ndarray:
        """This leg as the C++ masks read it, in the field order `cpp.LEG_FIELDS`."""
        field = {"start_e": self.start_e_m, "start_n": self.start_n_m, "along_e": self.along_e,
                 "along_n": self.along_n, "length_m": self.length_m, "half_width_m": PRIMARY_HALF_WIDTH_M,
                 "wide_half_width_m": WIDE_HALF_WIDTH_M, "wide_until_m": self.wide_until_m,
                 "wide_taper_m": WIDE_TAPER_M, "taper_from_m": self.taper_from_m, "taper_length_m": PFAF_TAPER_M,
                 "faf_half_width_m": self.faf_half_width_m, "turn_radius_m": self.turn_radius_m,
                 "floor_m": self.floor_m, "into_final": float(self.into_final)}
        return np.array([field[name] for name in cpp.LEG_FIELDS])


def x_ocs_half_width_m(faf_m: float) -> float:
    """The X OCS's outer boundary abeam the PFAF, ``faf_m`` from the LTP (8260.58D Formula 3-4-7); refused outside the
    formula's range."""
    low, high = X_OCS_RANGE_M
    if not low <= faf_m <= high:
        raise ValueError(f"a PFAF {faf_m:.0f} m from the LTP is outside Formula 3-4-7's range ({low:.0f}–{high:.0f} m)")
    return X_OCS_SLOPE * faf_m + X_OCS_BASE_M


def _wide_until_m(start: np.ndarray, along: np.ndarray, length_m: float, name: str) -> float:
    """Where a leg from ``start`` along ``along`` crosses 30 NM from the ARP (the frame's origin) inbound, the distance
    along it; NaN where it starts within 30 NM. Refused: a leg leaving the 30 NM circle, and one whose 30° narrowing
    runs past its last fix (not built: none of the airports' legs does)."""
    if math.hypot(*start) <= TERMINAL_RADIUS_M:
        if math.hypot(*(start + length_m * along)) > TERMINAL_RADIUS_M:
            raise ValueError(f"leg {name} leaves 30 NM of the ARP: an outbound leg before the FAF is not built")
        return math.nan
    reach = float(start @ along)
    root = reach ** 2 - (float(start @ start) - TERMINAL_RADIUS_M ** 2)
    crossing = -reach - math.sqrt(root) if root >= 0.0 else math.inf
    if not 0.0 <= crossing <= length_m - WIDE_TAPER_M:
        raise ValueError(f"leg {name}: its narrowing from 30 NM of the ARP does not end on it (not built)")
    return crossing


def build_legs(final_branch: Sequence[ProcedurePoint], transitions: Sequence[Sequence[ProcedurePoint]], faf_m: float
               ) -> tuple[Leg, ...]:
    """The legs of one final's procedure before its FAF: ``final_branch`` its fixes from the IF to the FAF, each of
    ``transitions`` its fixes from the IAF to the fix it merges on. A leg between the same two fixes in several
    branches is one leg. Each leg's floor is its last fix's (`ProcedurePoint.floor_m`, required; module docstring, rule
    6: the reading of the CIFP, which codes a fix's altitude on the leg that ends at it); its primary area narrows from
    2 NM before the PFAF (``faf_m`` from the LTP) along the procedure. Refused: a shared leg whose branches code other
    floors, no leg into the FAF, a fix two legs leave, a leg ending at no FAF and followed by none, a turn whose fly-by cut leaves the legs' areas
    (`TURN_RADIUS_M`), more than `MOST_LEGS` legs."""
    pairs: dict[tuple[str, str], tuple[ProcedurePoint, ProcedurePoint]] = {}
    for branch in (final_branch, *transitions):
        for a, b in zip(branch, branch[1:]):
            first = pairs.setdefault((a.ident, b.ident), (a, b))
            if first[1].floor_m != b.floor_m:
                raise ValueError(f"leg {a.ident}–{b.ident}: two branches code other floors ({first[1].floor_m}, "
                                 f"{b.floor_m})")
    if len(pairs) > MOST_LEGS:
        raise ValueError(f"{len(pairs)} legs: the masks hold at most {MOST_LEGS}")
    ends = list(pairs.values())
    faf = final_branch[-1].ident
    leaving: dict[str, list[int]] = {}
    for i, (a, _) in enumerate(ends):
        leaving.setdefault(a.ident, []).append(i)
    if any(len(v) > 1 for v in leaving.values()):
        raise ValueError(f"fixes two legs leave: {sorted(k for k, v in leaving.items() if len(v) > 1)}")
    following = [() if b.ident == faf else tuple(leaving.get(b.ident, ())) for _, b in ends]
    if not any(b.ident == faf for _, b in ends):
        raise ValueError(f"no leg ends at the FAF {faf}")
    for i, (a, b) in enumerate(ends):
        if b.ident != faf and not following[i]:
            raise ValueError(f"leg {a.ident}–{b.ident} ends at no FAF and no leg follows it")
        if b.floor_m is None:
            raise ValueError(f"leg {a.ident}–{b.ident}: its last fix codes no lowest altitude")
    vectors = [np.array([b.e_m - a.e_m, b.n_m - a.n_m]) for a, b in ends]
    lengths = [float(np.hypot(*v)) for v in vectors]
    alongs = [v / length for v, length in zip(vectors, lengths)]
    for i, (a, b) in enumerate(ends):
        for j in following[i]:
            turn = math.acos(max(-1.0, min(1.0, float(alongs[i] @ alongs[j]))))
            cut = TURN_RADIUS_M * (1.0 / math.cos(turn / 2.0) - 1.0)
            if turn >= math.pi or cut > PRIMARY_HALF_WIDTH_M:
                raise ValueError(f"the turn at {b.ident}, {math.degrees(turn):.1f}°, cuts {cut:.0f} m inside the fix, "
                                 f"beyond the legs' areas ({PRIMARY_HALF_WIDTH_M:.0f} m)")

    def to_faf_m(i: int) -> float:
        """The distance along the procedure from leg i's last fix to the FAF."""
        return 0.0 if not following[i] else lengths[following[i][0]] + to_faf_m(following[i][0])

    faf_half_width = x_ocs_half_width_m(faf_m)
    legs = []
    for i, (a, b) in enumerate(ends):
        start = np.array([a.e_m, a.n_m])
        rest = to_faf_m(i)
        taper_from = lengths[i] + rest - PFAF_TAPER_M if rest < PFAF_TAPER_M else math.nan
        leg = Leg(a.e_m, a.n_m, float(alongs[i][0]), float(alongs[i][1]), lengths[i],
                  _wide_until_m(start, alongs[i], lengths[i], f"{a.ident}–{b.ident}"), taper_from, faf_half_width,
                  math.nan, float(b.floor_m), following[i], not following[i])
        if following[i]:   # the turn disk: the outer arc's radius, the half width at the fix
            leg = dataclasses.replace(leg, turn_radius_m=float(leg.half_width_at(np.array(lengths[i]))))
        legs.append(leg)
    return tuple(legs)


@dataclass(frozen=True)
class Final:
    """One candidate's final, heights above E: the glidepath, the FAF, the LPV cone and the DA, and the legs of its
    procedure before the FAF (`build_legs`; none in a test's airport without a procedure)."""

    geometry: AirportGeometry
    index: int                      # the candidate's index (the runway word's pointer)
    faf_m: float                    # the FAF's distance before the threshold along the course
    cone: FasCourseGeometry
    legs: tuple[Leg, ...]
    #: the published missed approach altitude above E (the candidate's `VerticalPath.missed_altitude_m` less E, as
    #: `labeller.procedure.airport_finals` writes it; rule 13); refused where not a number — every published branch
    #: has its MAHF altitude (`flight_scenarios.procedure_final`)
    missed_m: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.missed_m):
            raise ValueError(f"{self.geometry.code} candidate {self.index}: no missed approach altitude M "
                             f"({self.missed_m})")

    @property
    def threshold_m(self) -> float:
        """The threshold's height above E."""
        return self.geometry.candidates[self.index].elevation_m - self.geometry.elevation_m

    @property
    def decision_m(self) -> float:
        return self.threshold_m + self.geometry.candidates[self.index].vertical_path.decision_height_m

    @property
    def da_point_m(self) -> float:
        """The DA point: where the published glidepath (`published_glidepath_height_m`) is at the DA, its distance
        before the threshold — the root of TCH + d · tan θ + d² / (2 R) = DH, DH the decision height above the
        threshold."""
        candidate = self.geometry.candidates[self.index]
        path = candidate.vertical_path
        tan = math.tan(math.radians(path.glidepath_deg))
        radius = curvature_radius_m(self.geometry.frame.lat0, candidate.course_deg)
        return radius * (math.sqrt(tan * tan + 2.0 * (path.decision_height_m - path.crossing_height_m) / radius) - tan)

    @property
    def entry_m(self) -> float:
        """The entry height: the glidepath at the FAF."""
        return float(self.glidepath_m(np.array(self.faf_m)))

    def glidepath_m(self, before_threshold_m: np.ndarray) -> np.ndarray:
        return self.threshold_m + published_glidepath_height_m(self.geometry, self.index, before_threshold_m)

    @property
    def ocs_origin_m(self) -> float:
        """Where the W OCS starts to rise, before the threshold (8260.58D Formula 3-4-2)."""
        path = self.geometry.candidates[self.index].vertical_path
        tan = math.tan(math.radians(path.glidepath_deg))
        return max(OCS_ORIGIN_MIN_M, OCS_ORIGIN_BASE_M - path.crossing_height_m / tan)

    @property
    def ocs_angle_rad(self) -> float:
        """The W OCS's angle above the horizontal at its origin (8260.58D Formulas 3-4-1, 3-4-5)."""
        return math.atan(self.geometry.candidates[self.index].vertical_path.glidepath_deg / OCS_SLOPE_DEGREES)

    def ocs_m(self, before_threshold_m: np.ndarray) -> np.ndarray:
        """The W OCS's height above E at each distance before the threshold (8260.58D Formula 3-4-6; the threshold's
        elevation between the threshold and the origin): the OCS floor's definition."""
        r, r_ltp = OCS_EARTH_RADIUS_M, OCS_EARTH_RADIUS_M + self.geometry.candidates[self.index].elevation_m
        run = np.maximum(np.asarray(before_threshold_m, dtype=np.float64) - self.ocs_origin_m, 0.0)
        angle = self.ocs_angle_rad
        return self.threshold_m + (r_ltp * math.cos(angle) / np.cos(run / r + angle) - r_ltp)

    def values(self) -> np.ndarray:
        """This final as the C++ masks read it, in the field order `cpp.FINAL_FIELDS`: each value computed as `Final`
        and `relative_to_runway` compute it (the course's unit vector with `math`), and the W OCS's origin, angle and the
        order's earth radius (`ocs_m`)."""
        candidate = self.geometry.candidates[self.index]
        course = math.radians(candidate.course_deg)
        field = {"threshold_e": candidate.threshold_e_m, "threshold_n": candidate.threshold_n_m,
                 "along_e": math.sin(course), "along_n": math.cos(course), "faf_m": self.faf_m,
                 "course_width_m": self.cone.course_width_m, "garp_m": self.cone.d_garp_m,
                 "threshold_m": self.threshold_m, "ocs_origin_m": self.ocs_origin_m, "ocs_angle": self.ocs_angle_rad,
                 "earth_r_m": OCS_EARTH_RADIUS_M, "earth_r_ltp_m": OCS_EARTH_RADIUS_M + candidate.elevation_m,
                 "decision_m": self.decision_m, "da_point_m": self.da_point_m, "entry_m": self.entry_m,
                 "missed_m": self.missed_m}
        return np.array([field[name] for name in cpp.FINAL_FIELDS])

    def _region(self, e: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(inside, floor)`` at the points ``(e, n)`` (any shape, broadcast), each in their shape (`cpp.region`)."""
        e, n = np.broadcast_arrays(np.asarray(e, dtype=np.float64), np.asarray(n, dtype=np.float64))
        inside, floor, _ = cpp.region(np.repeat(self.values()[None], e.size, axis=0), np.ascontiguousarray(e.ravel()),
                                   np.ascontiguousarray(n.ravel()))
        return inside.reshape(e.shape), floor.reshape(e.shape)

    def inside(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Inside the FAF and the LPV cone: where the floor binds and where an aircraft has joined the final."""
        return self._region(e, n)[0]

    def floor_m(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """The OCS floor above E (`ocs_m` at the distance before the threshold) at ``(e, n)``, NaN outside the
        region."""
        return self._region(e, n)[1]


def within_reach(bounds_m: tuple[float, float], reach_m: tuple[float, float]) -> tuple[float, float]:
    """(floor, ceiling), metres above E: one aircraft's bounds (`ProcedureMasks.bounds`) within its step's reach
    ``reach_m`` (L, U), as the speaking loop reads them (C++ `within_reach`): a floor above the reach is the highest
    reachable height, a ceiling under it the lowest, a floor above the ceiling wins. NaN: no bound on that side."""
    floor, ceiling = (float(v) for v in bounds_m)
    lower, upper = (float(v) for v in reach_m)
    return cpp.procedure_within_reach(floor, ceiling, lower, upper)


def entry_low_m(final: Final, words: Words) -> float:
    """The entry height less the band of the level nearest it: below this, an aircraft passed under (rule 3)."""
    return final.entry_m - words.altitude_tolerance_m(words.level_class(words.altitude_index(final.entry_m)))


def final_values(finals: Sequence[Sequence[Final]], width: int) -> np.ndarray:
    """Each aircraft's finals as the C++ masks read them, ``[B, width, len(cpp.FINAL_FIELDS)]`` (`Final.values`); a
    candidate an aircraft does not have is NaN (never inside, never below its entry)."""
    values = np.full((len(finals), width, len(cpp.FINAL_FIELDS)), np.nan)
    for b, finals_b in enumerate(finals):
        for k, final in enumerate(finals_b):
            values[b, k] = final.values()
    return values


def leg_values(finals: Sequence[Sequence[Final]], width: int) -> tuple[np.ndarray, np.ndarray]:
    """Each aircraft's legs as the C++ masks read them: ``[B, width, L, len(cpp.LEG_FIELDS)]`` (`Leg.values`; NaN where
    a final has fewer than L legs, L the most of the batch) and the legs following each, ``[B, width, L]`` uint64 (bit j
    for leg j)."""
    count = max((len(final.legs) for finals_b in finals for final in finals_b), default=0)
    values = np.full((len(finals), width, count, len(cpp.LEG_FIELDS)), np.nan)
    following = np.zeros((len(finals), width, count), dtype=np.uint64)
    for b, finals_b in enumerate(finals):
        for k, final in enumerate(finals_b):
            for l, leg in enumerate(final.legs):
                values[b, k, l] = leg.values()
                for j in leg.following:
                    following[b, k, l] |= np.uint64(1) << np.uint64(j)
    return values, following


def require_float64(*positions: np.ndarray) -> None:
    """Positions and heights in float64, the type the masks compute in."""
    if any(np.asarray(v).dtype != np.float64 for v in positions):
        raise TypeError(f"the procedure masks read float64 positions, got {[np.asarray(v).dtype for v in positions]}")


class ProcedureMasks:
    """The rules on a batch of aircraft the prior speaks to (module docstring): each aircraft's finals (its airport's
    candidates, in the pointer's order) and, as of its newest row, where it has joined each and dipped under its entry
    height before that (`track`, a row at a time), every aircraft at once, under the optional rules ``rules``."""

    #: the columns the rules rule, always both (an optional rule that is off removes no word of its column)
    columns = (HEADING, ALTITUDE)

    def __init__(self, finals: Sequence[Sequence[Final]], words: Words, rules: ProcedureRules) -> None:
        self.finals, self.words, self.rules = [tuple(f) for f in finals], words, rules
        #: rule 15's floors of each aircraft, m above E (`vocabulary.terrain.GridStack` of its airport's
        #: `AirportGeometry.terrain`); None where rule 15 is off
        self.terrain: GridStack | None = None
        if Rule.TERRAIN in rules.rules:
            self.terrain = grid_stack([f[0].geometry for f in self.finals], "floor_msl", above_elevation=True)
        #: rule 16's look-ahead table of each airport by code (`AirportGeometry.lookahead`, shared, never copied); None
        #: where rule 16 is off
        self.tables: dict[str, LookaheadTable] | None = None
        if Rule.TERRAIN_TABLE in rules.rules:
            self.tables = {f[0].geometry.code: f[0].geometry.require_lookahead() for f in self.finals}
            for table in self.tables.values():
                if table.sector_deg != SECTOR_DEG or tuple(table.tiers_m) != TIERS_M:
                    raise ValueError(f"{table.code}: a look-ahead table of {table.sector_deg}° and {table.tiers_m}, "
                                     f"rule 16 reads {SECTOR_DEG}° and {TIERS_M}")
        width = max(len(f) for f in self.finals)
        self.joined = np.zeros((len(self.finals), width), dtype=bool)
        self.dipped = np.zeros((len(self.finals), width), dtype=bool)
        #: each aircraft's newest row was taken on under G (its joined and dipped cleared, not kept)
        self.cleared = np.zeros(len(self.finals), dtype=bool)
        #: each aircraft's entry heights less the band of the level nearest them: below this, it passed under (rule 3)
        self.entry_low = np.full((len(self.finals), width), np.nan)
        for b, finals_b in enumerate(self.finals):
            for k, final in enumerate(finals_b):
                self.entry_low[b, k] = entry_low_m(final, words)
        self.n_candidates = np.array([len(f) for f in self.finals], dtype=np.int64)
        #: each aircraft's finals as numbers (`final_values`), their legs and the legs following each (`leg_values`)
        self.values = final_values(self.finals, width)
        self.legs, self.following = leg_values(self.finals, width)
        #: the legs each aircraft may be on before joining each final (a set as bits; `procedure.cpp` `legs_after`)
        self.on_legs = np.zeros((len(self.finals), width), dtype=np.uint64)
        #: each aircraft has been in a go-around and has not joined a final since (rule 8)
        self.reapproach = np.zeros(len(self.finals), dtype=bool)
        #: each aircraft is drawn for the forced go-around and has not yet gone around (`masks.forced`; none unless a
        #: training round draws them, `force`)
        self.forced = np.zeros(len(self.finals), dtype=bool)

    def select(self, indices: Sequence[int]) -> ProcedureMasks:
        """The masks of the aircraft ``indices`` (repeats permitted), in that order, with their state (a speaker's
        copy)."""
        indices = list(indices)
        out = object.__new__(ProcedureMasks)
        out.finals, out.words, out.rules = [self.finals[i] for i in indices], self.words, self.rules
        out.joined, out.dipped = self.joined[indices].copy(), self.dipped[indices].copy()
        out.cleared = self.cleared[indices].copy()
        out.entry_low = self.entry_low[indices].copy()
        out.n_candidates = self.n_candidates[indices].copy()
        out.values = self.values[indices].copy()
        out.legs, out.following = self.legs[indices].copy(), self.following[indices].copy()
        out.on_legs = self.on_legs[indices].copy()
        out.reapproach = self.reapproach[indices].copy()
        out.forced = self.forced[indices].copy()
        out.terrain = None if self.terrain is None else self.terrain.select(indices)
        out.tables = self.tables
        return out

    @staticmethod
    def together(parts: Sequence[tuple[ProcedureMasks, Sequence[int]]]) -> ProcedureMasks:
        """The masks of aircraft of several copies of one batch's as one (a speaker's aircraft together): ``parts`` each
        masks and their aircraft (repeats permitted), in that order, with their state. Refused unless the parts' rules
        are one."""
        if len({masks.rules for masks, _ in parts}) != 1:
            raise ValueError(f"masks of several rules are not one: {sorted({str(m.rules) for m, _ in parts})}")
        index = [np.asarray(list(aircraft), dtype=np.int64) for _, aircraft in parts]

        def rows(get: Callable[[ProcedureMasks], np.ndarray]) -> np.ndarray:
            return np.concatenate([get(masks)[i] for (masks, _), i in zip(parts, index)])

        first = parts[0][0]
        out = object.__new__(ProcedureMasks)
        out.finals = [masks.finals[b] for (masks, _), i in zip(parts, index) for b in i]
        out.words, out.rules = first.words, first.rules
        for name in ("joined", "dipped", "cleared", "entry_low", "n_candidates", "values", "on_legs", "reapproach",
                     "forced"):
            setattr(out, name, rows(lambda masks, name=name: getattr(masks, name)))
        out.legs, out.following = leg_values(out.finals, out.values.shape[1])   # the parts' L may differ
        out.terrain = (None if first.terrain is None else
                       GridStack.together([masks.terrain.select(i) for (masks, _), i in zip(parts, index)]))
        out.tables = None if first.tables is None else {code: table for masks, _ in parts
                                                        for code, table in masks.tables.items()}
        return out

    def keep(self, earlier: ProcedureMasks, aircraft: np.ndarray) -> None:
        """The state of the aircraft ``aircraft`` (``[B]`` bool) set back to ``earlier``'s (a copy of these masks, the
        same aircraft): a row that is not one of theirs takes nothing on (an aircraft that has not joined its loop)."""
        for name in ("joined", "dipped", "cleared", "on_legs", "reapproach", "forced"):
            value = getattr(self, name).copy()
            value[aircraft] = getattr(earlier, name)[aircraft]
            setattr(self, name, value)

    def track(self, e: np.ndarray, n: np.ndarray, height_m: np.ndarray, go_around: np.ndarray) -> None:
        """Each aircraft's joined and dipped taken on to its newest row at ``(e, n)``, ``height_m`` above E, with G
        ``go_around`` in force before the row (while G, nothing is kept: the stretch starts again after it)."""
        require_float64(e, n, height_m)
        self.cleared = np.asarray(go_around, dtype=bool).copy()
        self.reapproach = self.reapproach | self.cleared
        self.forced = self.forced & ~self.cleared                       # the first approach ends with a go-around
        self._take_on(self.cleared, ~self.cleared, e, n, height_m)

    def after_row(self, e: np.ndarray, n: np.ndarray, height_m: np.ndarray, go_around: np.ndarray) -> None:
        """The newest row said, with G ``go_around`` in force after its runway word: an aircraft whose word ended G
        keeps the row's own joined and dipped (the stretch starts again at that row)."""
        require_float64(e, n, height_m)
        ends = self.cleared & ~np.asarray(go_around, dtype=bool)
        self._take_on(np.zeros_like(ends), ends, e, n, height_m)
        self.cleared = self.cleared & np.asarray(go_around, dtype=bool)

    def _take_on(self, clear: np.ndarray, take: np.ndarray, e: np.ndarray, n: np.ndarray, height_m: np.ndarray
                 ) -> None:
        """`track`'s and `after_row`'s step: the aircraft ``clear`` cleared; the aircraft ``take`` taken on to the row at
        ``(e, n)``, ``height_m`` — on each final, joined once inside its region, dipped once under its entry height
        before joining it, its legs (`procedure.cpp` `legs_after`) until it joins; the others unchanged. An aircraft
        that has joined a final is no longer in its approach after a go-around (rule 8)."""
        self.joined, self.dipped, self.on_legs = cpp.take_on(self.arrays(), clear, take, e, n, height_m)
        self.reapproach = self.reapproach & ~self.joined.any(axis=1)

    def force(self, aircraft: np.ndarray) -> None:
        """The aircraft ``aircraft`` (``[B]`` bool) drawn for the forced go-around (`masks.forced`), before the first
        row of their loop."""
        aircraft = np.asarray(aircraft, dtype=bool)
        if aircraft.shape != self.forced.shape:
            raise ValueError(f"forced aircraft of shape {aircraft.shape}, not {self.forced.shape}")
        self.forced = aircraft.copy()

    def forced_due(self, runway: np.ndarray, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """``[B]``: the aircraft whose go-around is forced at this row (`masks.forced`): drawn and not yet gone around,
        a runway ``runway`` in force before the row (-1: none) and at ``(e, n)`` inside its final's region (past the FAF,
        inside the LPV cone), before its DA point."""
        require_float64(e, n)
        runway = np.asarray(runway, dtype=np.int64)
        due = self.forced & (runway >= 0)
        if not due.any():
            return due
        rows = np.flatnonzero(due)
        values = self.values[rows, runway[rows]]
        inside, _, before = cpp.region(np.ascontiguousarray(values), np.ascontiguousarray(e[rows]),
                                       np.ascontiguousarray(n[rows]))
        da_point = values[:, cpp.FINAL_FIELDS.index("da_point_m")]
        due[rows] = inside & (before > da_point)
        return due

    def arrays(self) -> tuple[np.ndarray, ...]:
        """The finals and the state as the C++ masks read them: ``(values, joined, dipped, cleared, entry_low, legs,
        following, on_legs, reapproach)``."""
        return (self.values, self.joined, self.dipped, self.cleared, self.entry_low, self.legs, self.following,
                self.on_legs, self.reapproach)

    def _inputs(self, runway: np.ndarray, go_around: np.ndarray, e: np.ndarray, n: np.ndarray, height_m: np.ndarray,
                ground_speed_mps: np.ndarray, altitude_in_force: np.ndarray, air, need_air: bool) -> tuple:
        """The arguments `permitted` and `bounds` pass the C++ masks after the vocabulary: refused where an
        air-referenced vocabulary's heading runs read no ``air`` (``need_air``) or a ground-referenced one is given
        one."""
        require_float64(e, n, height_m, ground_speed_mps)
        air_words = self.words.spec.words_frame == "air"
        if (air is not None and not air_words) or (air is None and air_words and need_air):
            what = "each aircraft's airspeed and wind (``air``)" if air is None else "no airspeed or wind"
            raise ValueError(f"a {self.words.spec.words_frame}-referenced vocabulary's heading masks read {what}")
        return (self.arrays(), self.n_candidates, np.asarray(runway, dtype=np.int64), np.asarray(go_around, dtype=bool),
                e, n, height_m, ground_speed_mps, np.asarray(altitude_in_force, dtype=np.int64), self.rules.values(),
                None if air is None else tuple(np.ascontiguousarray(a, dtype=np.float64) for a in air))

    def permitted(self, column: int, runway: np.ndarray, go_around: np.ndarray, e: np.ndarray, n: np.ndarray,
                  height_m: np.ndarray, ground_speed_mps: np.ndarray, altitude_in_force: np.ndarray,
                  air: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                  track_deg: np.ndarray | None = None, heading_said: np.ndarray | None = None) -> np.ndarray:
        """``[B, words]`` (`vocabulary.grammar.column_words` order) of ``column`` (heading or altitude): the words each
        aircraft may say at its newest row, under the runway ``runway`` and G ``go_around`` in force after this row's
        runway word, at ``(e, n)``, ``height_m`` above E, at the ground speed ``ground_speed_mps``, with the altitude
        class ``altitude_in_force`` in force before the row (`UNCHANGED`: none); ``air`` under an air-referenced
        vocabulary each aircraft's true airspeed and the wind at it (east, north), the motion a heading word's straight
        run reads (C++ `AirMotion`; None: ground-referenced). The heading column: rules 4, 5, 8, 9, 14, 15, "unchanged"
        always permitted. The altitude column: a class where its band meets `bounds`, "unchanged" where the class in
        force does. Each aircraft's rules on its runway's final, those ``rules`` turn on (module docstring); rule 15
        reads each aircraft's track ``track_deg`` (compass degrees true; refused without it where rule 15 is on,
        `terrain_inputs`) and, in the altitude column, the row's heading words ``heading_said`` once drawn (None:
        before the draw, the highest floor of every permitted heading word)."""
        (arrays, candidates, runway, go_around, e, n, height_m, speed, altitude, rules, air) = self._inputs(
            runway, go_around, e, n, height_m, ground_speed_mps, altitude_in_force, air, column == HEADING)
        return cpp.procedure_permitted(vocabulary(self.words), column, arrays, candidates, runway, go_around, e, n,
                                       height_m, speed, altitude, rules, air=air,
                                       **self.terrain_inputs(track_deg, heading_said))

    def bounds(self, runway: np.ndarray, go_around: np.ndarray, e: np.ndarray, n: np.ndarray, height_m: np.ndarray,
               ground_speed_mps: np.ndarray, altitude_in_force: np.ndarray,
               air: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None, track_deg: np.ndarray | None = None,
               heading_said: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(floor ``[B]``, ceiling ``[B]``), metres above E: the heights an altitude target may be said at under the
        altitude rules (module docstring: 1, 2, 3, 6, 11, 13, 15; NaN: no bound on that side), the ceiling never above
        the top of the grid (the upper edge of the highest band: a real ceiling, the user 2026-12-06); the inputs as
        `permitted`'s (``air`` refused when missing under an air-referenced vocabulary where rule 15 is on: its floor is
        the terrain ahead of the heading word's run in the air). Grammar rule 3 intersects them with the reach."""
        (arrays, candidates, runway, go_around, e, n, height_m, speed, altitude, rules, air) = self._inputs(
            runway, go_around, e, n, height_m, ground_speed_mps, altitude_in_force, air, self.terrain is not None)
        return cpp.procedure_bounds(vocabulary(self.words), arrays, candidates, runway, go_around, e, n, height_m,
                                    speed, altitude, rules, air=air, **self.terrain_inputs(track_deg, heading_said))

    def terrain_inputs(self, track_deg: np.ndarray | None, heading_said: np.ndarray | None = None
                       ) -> dict[str, object]:
        """Rule 15's inputs of the C++ masks (``terrain``, ``track_deg``, ``heading_words``; rule 16's ``tables``): none
        where it is off; where it is on, the terrain, each aircraft's track ``track_deg`` (refused when not given), the
        row's heading words ``heading_said`` once drawn (module docstring, rule 15) and, under rule 16, each airport's
        look-ahead table in the order of the grids."""
        if self.terrain is None:
            return {}
        if track_deg is None:
            raise ValueError("rule 15 reads each aircraft's track (``track_deg``): none given")
        require_float64(track_deg)
        out = {"terrain": (*self.terrain.arrays(), SAMPLE_M, HORIZON_S), "track_deg": track_deg}
        if self.tables is not None:   # rule 16: each airport's table, in the order of the grids
            out["tables"] = ([self.tables[code].values for code in self.terrain.codes], SECTOR_DEG,
                             np.array(TIERS_M, dtype=np.float64))
        if heading_said is not None:
            out["heading_words"] = np.ascontiguousarray(heading_said, dtype=np.int64)
        return out
