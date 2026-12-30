"""The procedure masks: feasibility masks from the procedure of the runway R on the heading, altitude and angle words
(the hdg, alt and fpa primitives) that the prior draws. Torch-free.

For each candidate runway (its final, `Final`), the region is inside its FAF and its LPV cone; the join is the first
row inside it. The word rules, each level T checked with the band ε of its level (`Words.altitude_tolerance_m`):

1. **The OCS floor**, inside the region: the final's W obstacle clearance surface (OCS) of FAA Order 8260.58D
   3-4-4, the surface under the glidepath that the LPV minima protect (nowhere else: the RNAV floors outside the FAF
   disagree with 10–14 % of the recorded tracks). A level T only where T ≥ floor − ε(T); "no level-off" not where the
   aircraft is already more than ε("no level-off") below the floor.
2. **The DA**, wherever the aircraft is not inside the region (nor, under rule 6, on the legs): before the join, and
   after it when the aircraft has left the region. A level T only where T ≥ DA − ε(T) (after a go-around, under rule
   11, the entry height in place of the DA; a "no level-off" in force is levelled off there by rule 12).
3. **No climb**, before the join, once the aircraft has been below the entry height (the glidepath at the FAF) by more
   than the band ε of the level nearest the entry height: no level above the aircraft's height + ε(T), no climb class.
4. **The LPV cone** (an optional rule, off unless a loop turns it on: `ProcedureRules`), inside the region: a heading
   word only where its track (relative to the course of R, `Words.heading_relative_deg`) flown straight for T at the
   aircraft's ground speed ends inside the region (`stays_inside`). T = Δ + the heading lead: after a heading
   word, the next one is said a Δ later at the earliest and acts a heading lead after that, so for T the aircraft flies
   this word. The region is convex, so the end alone decides; past the threshold or back beyond the FAF is outside it
   (the final is left by a go-around only). An approximation, stated: the line has no turn; the executor turns at a
   bounded rate, so the flown path bulges a little more to the turn's side, and the mask is a little wide. The first
   step (which must say a heading word) is said at the start of a sentence, 25 km out, never inside the region.
5. **The legs** (optional, with 6: `ProcedureRules.branches`), before the join, outside the region, on the legs: a
   heading word only where its straight run of T ends on a leg the aircraft may be on, a leg following them, or inside
   the region when one of them ends at the FAF (`stays_on_legs`). The union over every branch it may be on.
6. **The legs' floor**, where rule 5 reads: a level T only where T ≥ the lowest floor of the legs it may be on − ε(T)
   (`Standing.floor_m`, C++; in place of the DA), "no level-off" not where the aircraft is more than ε below it. No ceiling.
   Over rule 3 (the user, 2026-11-14): there, the aircraft may climb back to the floor — rule 3 bars only the levels
   more than ε(T) above the floor, and not the climb class.
7. **The go-around before the MAP** (optional, with 8: `ProcedureRules.go_around`, off under ``final-intercept-da``:
   a go-around is the signal of leaving the final and its heading is free): while G is
   true and the aircraft is before the threshold of its runway (the MAP of these LPV procedures) and has not passed it
   in this go-around (state `passed`), the only heading word is the course (relative 0°). P/CG MISSED APPROACH a:
   "continue along the final approach to the MAP".
8. **The approach after a go-around**, from the go-around until the aircraft joins a final again, where rule 7 does
   not rule: a heading word whose straight line meets the final approach course only at the approach gate + 2 NM or
   farther from the threshold (7110.65BB 5-9-1 a; the gate: the P/CG's, max(FAF + 1 NM, 5 NM)), and, where it would
   reach the course within T, at an angle of at most 30° (5-9-2 a, TBL 5-9-1). A word that meets no course is
   permitted. The quoted texts and our reading: `procedure.cpp` `go_around_rules`; the numbers: `traffic_scene.final`.
   No altitude floor after the go-around beyond rules 1 and 2 (the MVA of 4-8-9 d is not read).
9. **The interception angle** (optional: `ProcedureRules.intercept`): out of G, before the
   aircraft joins a final, outside the region, a heading word whose straight line reaches the final approach course
   within T only at 30° from the course at most (7110.65BB 5-9-2 a, TBL 5-9-1). After a go-around rule 8 holds the
   same test. The text and our reading: `procedure.cpp` `intercept_rule`.

10. **The go-around before the DA point** (optional: `GoAroundRules.before_da`, under ``final-intercept-da``): inside the region of the runway in force, at or past its DA point
   (`Final.da_point_m`: where the published glidepath is at the DA) the runway word "go-around" is not permitted —
   the model's own and a forced one alike. Outside the region it stays permitted. The runway column's rule, in
   `runway_allowed` (`compose.cpp`).
11. **The floor after a go-around** (optional: `GoAroundRules.entry_floor`, under ``final-intercept-da``): from a go-around until the aircraft joins a final again, outside the region, rule 2's floor is the
   entry height (the glidepath at the FAF, `Final.entry_m`), not the DA. AIM 5-4-15 b1: "The assigned altitude must be
   maintained until intercepting the glidepath, unless cleared otherwise by ATC" (quoted in
   `docs/literature/arrival_separation/established_and_wide_parallels.md`); our reading: the vectored approach after a
   go-around meets the glidepath from its entry height or above, never from the DA. The published missed approach
   altitude is read by rules 13 and 14, not by this rule. Inside the region rule 1 rules. More than the
   band of "no level-off" under the entry height, the aircraft may climb back to it over rule 3 (as under rule 6).
12. **The level-off at the floor** (optional: `ProcedureRules.level_off_horizon_s`, under every named set): "no level-off" flies its descent class's angle with no level to stop at, so one said
   high outside the region (92 % of the recorded select sentences' "no level-off" words are, at a median 1,100 m above
   E) flies on below the floor of rule 2 or 11 — under forced go-arounds, to the ground. Out of G, outside the
   region, with "no level-off" in force, where the aircraft flown straight for T (Δ + the angle lead) at its ground
   speed down its class's nominal angle would be less than the band of "no level-off" above the floor, the level-off
   is due: the altitude column permits only the levels at or above the floor — not "unchanged", not "no level-off";
   rule 3's ceiling and climb bar do not hold then (a level at or above the floor always exists). Elsewhere outside the
   region "no level-off" is not said more than its band below the floor. A silent row keeps its "unchanged" (where
   the masks meet, `compose.cpp` `silent_kept`). On the recorded select sentences (v24, Δ 4 s, under
   ``final-intercept-da``) the level-off is due on 19 rows of 5 of 6,199 flights. An approximation, stated: the descent
   is read at its class's nominal angle and the present ground speed, straight; the executor's ramp is not flown.
13. **The missed approach altitude** (optional: `GoAroundRules.missed_altitude`, under ``final-intercept-da``): in G (from the row that says "go-around" until a runway word ends it) a level only where it is at
   or above the published missed approach altitude M (`Final.missed_m`: the CIFP's at-or-above altitude of the missed
   approach holding fix, the altitude the published missed approach climbs to) less its band, and "unchanged" not
   where the level in force is below M by more than its band (nor "no level-off" in force: grammar rule 6 asks a level
   then anyway) — the go-around's row says its level M or above. Measured (v24): M is 538–1,383 m above E (median
   726 m), 175 m above the entry height at the median; the 72 recorded train go-arounds climbed to a median 781 m within
   10 min (5 % quantile 599 m). The published missed approach track is not read: the heading in G is free but for
   rule 8 (rule 7 is off under ``final-intercept-da``) and the separation mask.

14. **The straight climb under the missed approach altitude** (optional: `GoAroundRules.straight_climb`, under
   ``final-intercept-missed``): in G, where the aircraft is under M by more than the band of
   the level nearest M (`masks.base` `under_level`, the one reading the separation mask shares), the only heading word
   is "unchanged": the go-around climbs straight (rule 13 and grammar rule 3 make it climb) until it reaches M. At or
   above M the heading is free but for rule 8, and the go-around may level off (grammar rule 6). Our reading of
   7110.65BB 5-6-3 a (summarised in `docs/literature/go_around/README.md`): a missed approach is vectored below the
   minimum altitude only under facility rules, one of them with its climb uninterrupted; the MVA is not read, M stands
   for it.

A mask blocks a word when it is drawn, never "unchanged" — but rules 12 and 13, in the altitude column (a due level-off,
a go-around under its missed approach altitude). **While G (the go-around flag) is true** rules 3–6 do
not apply (rules 7 and 8 do); a go-around clears the join and the passage below the entry height, and while G is true neither is kept.
Rules 1 and 2 are lower limits and apply. At the row whose runway word ends G, G is false after the word: the join and the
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
A prior or campaign recorded under `EARLIER_MASKS` (the glidepath − 60 m edge) opens and speaks under today's
`PROCEDURE_MASKS` (the user, 2026-11-14: one permission; its files are not changed, and what it writes now records
`PROCEDURE_MASKS`): `opens_under_today`.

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
only removes words): the columns are always the three of `ProcedureMasks.columns`. The optional rules a loop turns on
are a value built once, when the loop is built (`ProcedureRules`); a rule that is off removes no word, and nothing else
reads the switch. The legs before the FAF are more procedure data (`Final.legs`), state (`on_legs`) and rules (5, 6)
of the same kind; one setting names the rules (`PROCEDURE_RULES`: "final" 1–3, "lpv-cone" 1–4, "full" 1–6,
"final-go-around" 1–3, 7, 8, "final-intercept-go-around" 1–3, 7–9, "final-intercept-da" 1–3, 8–11, 13,
"final-intercept-missed" 1–3, 8–11, 13, 14; rule 12 under every one). Rules 7 and 8 read two more states: `passed`, in its go-around the aircraft has passed
a final's threshold; `reapproach`, in a go-around since it last joined a final.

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
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from geokit import FT_M, NM_M

from final_approach.fas_geometry import FasCourseGeometry
from traffic_scene.final import (APPROACH_GATE_BEYOND_FAF_M, APPROACH_GATE_MIN_M, INTERCEPT_OUTSIDE_GATE_M,
                                 MAX_INTERCEPT_DEG)
from vocabulary.airport import AirportGeometry, curvature_radius_m, published_glidepath_height_m
from vocabulary.grammar import cpp, vocabulary
from vocabulary.spec import VocabularySpec
from vocabulary.words import ALTITUDE, ANGLE, HEADING, Words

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
#: The procedure rules a loop may speak under (the setting ``procedure_rules``; `ProcedureRules.of`): ``final`` rules
#: 1–3, ``lpv-cone`` rules 1–4, ``full`` rules 1–6. The first is the default (the masks before rule 4).
PROCEDURE_RULES = ("final", "lpv-cone", "full", "final-go-around", "final-intercept-go-around", "final-intercept-da",
                   "final-intercept-missed")
#: The set with rule 14: the separation mask `IFR_SEPARATION` is flown with it only.
MISSED_PROCEDURE_RULES = "final-intercept-missed"
#: How far a CIFP document's threshold may lie from the candidate's, m. MIRROR of the optimizer's
#: `scenario_solve.FRAME_ANCHOR_TOLERANCE_M` (not on this package's import path); `tests/test_prior_speaker.py`
#: checks the two agree.
THRESHOLD_TOLERANCE_M = 150.0
#: The name of this set of masks, recorded beside a prior. v5: the row whose runway word ends G reads and keeps its own
#: state. v6: the OCS floor in place of the glidepath − 60 m edge, and the optional rule 4 (`ProcedureRules`; the
#: user, 2026-11-14: changes made before a set is used are that set's).
PROCEDURE_MASKS = "procedure-masks-v6"
#: The earlier sets whose priors and campaigns open under `PROCEDURE_MASKS` (module docstring; the user, 2026-11-14).
EARLIER_MASKS = ("procedure-masks-v5",)


def opens_under_today(recorded: str) -> bool:
    """Whether a prior or campaign whose record names the masks ``recorded`` opens and speaks under `PROCEDURE_MASKS`:
    today's set, or one of `EARLIER_MASKS`."""
    return recorded == PROCEDURE_MASKS or recorded in EARLIER_MASKS


@dataclass(frozen=True)
class GoAroundRules:
    """Rules 7, 8, 10, 11, 13 and 14, the go-around and the approach after it (module docstring; the regulations in
    `procedure.cpp` `go_around_rules` and `runway_allowed`): T of rule 8's angle test, s; whether rule 7 is on (the
    sets before ``final-intercept-da``), whether rule 10 is, and whether rules 11 and 13 are; the numbers of the regulations are
    `traffic_scene.final`'s."""

    horizon_s: float
    #: Rule 7, straight along the course to the MAP after a go-around.
    straight_to_map: bool = True
    #: Rule 10, "go-around" only before the DA point.
    before_da: bool = False
    #: Rule 11, the entry height as the floor outside the region from a go-around until a join.
    entry_floor: bool = False
    #: Rule 13, in G the levels at or above the published missed approach altitude.
    missed_altitude: bool = False
    #: Rule 14, in G under the missed approach altitude the heading "unchanged" only.
    straight_climb: bool = False

    def values(self) -> dict[str, float | bool]:
        """The rules as the C++ masks read them (`GoAroundRules` in `procedure.hpp`)."""
        return {"horizon_s": self.horizon_s, "gate_beyond_faf_m": APPROACH_GATE_BEYOND_FAF_M,
                "gate_min_m": APPROACH_GATE_MIN_M, "outside_gate_m": INTERCEPT_OUTSIDE_GATE_M,
                "max_intercept_deg": MAX_INTERCEPT_DEG, "straight_to_map": self.straight_to_map,
                "before_da": self.before_da, "entry_floor": self.entry_floor,
                "missed_altitude": self.missed_altitude, "straight_climb": self.straight_climb}


@dataclass(frozen=True)
class InterceptRules:
    """Rule 9, the interception angle before the join (module docstring; the regulation in `procedure.cpp`
    `intercept_rule`): T of its test, s; the angle is `traffic_scene.final`'s."""

    horizon_s: float

    def values(self) -> dict[str, float]:
        """The rule as the C++ masks read it (`InterceptRules` in `procedure.hpp`)."""
        return {"horizon_s": self.horizon_s, "max_intercept_deg": MAX_INTERCEPT_DEG}


@dataclass(frozen=True)
class ProcedureRules:
    """The optional rules a speaking loop turns on (module docstring: the structure), built once when the loop is
    built; rules 1–3 are always on and not here. The default: every optional rule off."""

    #: Rules 4 and 5: T, the time a heading word is flown straight before another can act, s. None: off.
    lateral_horizon_s: float | None = None
    #: Rules 5 and 6, the legs before the FAF; on only with T.
    branches: bool = False
    #: Rules 7 and 8, the go-around and the approach after it. None: off.
    go_around: GoAroundRules | None = None
    #: Rule 9, the interception angle before the join. None: off.
    intercept: InterceptRules | None = None
    #: Rule 12, the level-off at the floor outside the region: T, the time before a word said at the next row acts
    #: (Δ + the angle lead), s. None: off.
    level_off_horizon_s: float | None = None

    def __post_init__(self) -> None:
        if self.branches and self.lateral_horizon_s is None:
            raise ValueError("the rules of the legs (5, 6) read T: they are on only with a lateral horizon")

    @staticmethod
    def of(name: str, interval_s: float, spec: VocabularySpec) -> ProcedureRules:
        """The rules ``name`` (`PROCEDURE_RULES`) of a loop of row interval Δ ``interval_s``, T = Δ + the heading lead
        (`VocabularySpec.heading_lead_s`): rule 4 with T under ``lpv-cone`` and ``full``, the legs under ``full``,
        rules 7 and 8 with T under ``final-go-around`` and ``final-intercept-go-around``, rule 9 with T under
        ``final-intercept-go-around``; ``final-intercept-da``: rules 8 and 9 with T and rules 10, 11 and 13,
        no rule 7; ``final-intercept-missed``: those and rule 14. Rule 12 under every set, with its own T = Δ + the angle lead (`VocabularySpec.angle_lead_s`)."""
        if name not in PROCEDURE_RULES:
            raise ValueError(f"procedure rules {name!r}: not one of {PROCEDURE_RULES}")
        horizon = interval_s + spec.heading_lead_s
        da = name in ("final-intercept-da", "final-intercept-missed")
        go_around = (GoAroundRules(horizon, straight_to_map=False, before_da=True, entry_floor=True,
                                   missed_altitude=True, straight_climb=name == "final-intercept-missed") if da
                     else GoAroundRules(horizon) if name in ("final-go-around", "final-intercept-go-around") else None)
        return ProcedureRules(horizon if name in ("lpv-cone", "full") else None, name == "full", go_around,
                              InterceptRules(horizon) if name in ("final-intercept-go-around", "final-intercept-da",
                                                                  "final-intercept-missed") else None, interval_s + spec.angle_lead_s)

    def go_around_values(self) -> dict[str, float | bool] | None:
        """Rules 7, 8, 10, 11, 13 and 14 as the C++ masks read them, None when off."""
        return None if self.go_around is None else self.go_around.values()

    def intercept_values(self) -> dict[str, float] | None:
        """Rule 9 as the C++ masks read it, None when off."""
        return None if self.intercept is None else self.intercept.values()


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
    #: the published missed approach altitude above E (the CIFP's MAHF altitude,
    #: `ProcedureSkeleton.missed_altitude_m`; rule 13)
    missed_m: float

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
        inside, floor = cpp.region(np.repeat(self.values()[None], e.size, axis=0), np.ascontiguousarray(e.ravel()),
                                   np.ascontiguousarray(n.ravel()))
        return inside.reshape(e.shape), floor.reshape(e.shape)

    def inside(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Inside the FAF and the LPV cone: where the floor binds and where an aircraft has joined the final."""
        return self._region(e, n)[0]

    def floor_m(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """The OCS floor above E (`ocs_m` at the distance before the threshold) at ``(e, n)``, NaN outside the
        region."""
        return self._region(e, n)[1]

def entry_low_m(final: Final, words: Words) -> float:
    """The entry height less the band of the level nearest it: below this, an aircraft passed under (rule 3)."""
    return final.entry_m - words.altitude_tolerance_m(words.altitude_index(final.entry_m))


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

    #: the columns the rules rule, always all three (an optional rule that is off removes no word of its column)
    columns = (HEADING, ALTITUDE, ANGLE)

    def __init__(self, finals: Sequence[Sequence[Final]], words: Words, rules: ProcedureRules = ProcedureRules()
                 ) -> None:
        self.finals, self.words, self.rules = [tuple(f) for f in finals], words, rules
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
        #: in its go-around, each aircraft has passed each final's threshold (rule 7)
        self.passed = np.zeros((len(self.finals), width), dtype=bool)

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
        out.passed = self.passed[indices].copy()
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
                     "passed"):
            setattr(out, name, rows(lambda masks, name=name: getattr(masks, name)))
        out.legs, out.following = leg_values(out.finals, out.values.shape[1])   # the parts' L may differ
        return out

    def keep(self, earlier: ProcedureMasks, aircraft: np.ndarray) -> None:
        """The state of the aircraft ``aircraft`` (``[B]`` bool) set back to ``earlier``'s (a copy of these masks, the
        same aircraft): a row that is not one of theirs takes nothing on (an aircraft that has not joined its loop)."""
        for name in ("joined", "dipped", "cleared", "on_legs", "reapproach", "passed"):
            value = getattr(self, name).copy()
            value[aircraft] = getattr(earlier, name)[aircraft]
            setattr(self, name, value)

    def track(self, e: np.ndarray, n: np.ndarray, height_m: np.ndarray, go_around: np.ndarray) -> None:
        """Each aircraft's joined and dipped taken on to its newest row at ``(e, n)``, ``height_m`` above E, with G
        ``go_around`` in force before the row (while G, nothing is kept: the stretch starts again after it)."""
        require_float64(e, n, height_m)
        self.cleared = np.asarray(go_around, dtype=bool).copy()
        self.reapproach = self.reapproach | self.cleared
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
        self.joined, self.dipped, self.on_legs, self.passed = cpp.take_on(self.arrays(), clear, take, e, n, height_m)
        self.reapproach = self.reapproach & ~self.joined.any(axis=1)

    def arrays(self) -> tuple[np.ndarray, ...]:
        """The finals and the state as the C++ masks read them: ``(values, joined, dipped, cleared, entry_low, legs,
        following, on_legs, reapproach, passed)``."""
        return (self.values, self.joined, self.dipped, self.cleared, self.entry_low, self.legs, self.following,
                self.on_legs, self.reapproach, self.passed)

    def permitted(self, column: int, runway: np.ndarray, go_around: np.ndarray, e: np.ndarray, n: np.ndarray,
                  height_m: np.ndarray, ground_speed_mps: np.ndarray, altitude_in_force: np.ndarray,
                  angle_in_force: np.ndarray) -> np.ndarray:
        """``[B, words]`` (`vocabulary.grammar.column_words` order) of ``column``: the words each aircraft may say at
        its newest row, under the runway ``runway`` and G ``go_around`` in force after this row's runway word, at
        ``(e, n)``, ``height_m`` above E, at the ground speed ``ground_speed_mps``, with the altitude and angle words
        ``altitude_in_force``, ``angle_in_force`` in force before the row (`UNCHANGED`: none). "Unchanged" is
        permitted but in the altitude column where the level-off is due (rule 12).
        Each aircraft's rules on its runway's final: the climb barred (rule 3) after it dipped under the entry height
        before joining, out of G; the levels and "no level-off" at or above the OCS floor inside the region (rule 1),
        the levels at or above the DA outside it (rule 2), each within its band; when ``rules`` turn it on, inside the
        region and out of G, the heading words whose straight run of T ends inside it (rule 4); when they turn the legs
        on, before the join, out of G and on the legs, the heading words whose run ends on a leg it may be on or one
        following them (rule 5) and the levels at or above their lowest floor (rule 6); when they turn the go-around
        on, in G before the threshold until it passes it the course alone (rule 7), and after a go-around until a join the heading words
        that intercept the course outside the approach gate + 2 NM at 30° at most (rule 8); when they turn rule 9 on,
        out of G before a join the heading words that reach the course within T at 30° at most; when they turn rule 11
        on, after a go-around until a join the entry height in place of the DA; when they turn rule 12 on, the
        level-off at the floor outside the region (module docstring)."""
        require_float64(e, n, height_m, ground_speed_mps)
        return cpp.procedure_permitted(vocabulary(self.words), column, self.arrays(),
                                       self.n_candidates, np.asarray(runway, dtype=np.int64),
                                       np.asarray(go_around, dtype=bool), e, n, height_m, ground_speed_mps,
                                       np.asarray(altitude_in_force, dtype=np.int64),
                                       np.asarray(angle_in_force, dtype=np.int64),
                                       self.rules.lateral_horizon_s, self.rules.branches,
                                       self.rules.go_around_values(), self.rules.intercept_values(),
                                       self.rules.level_off_horizon_s)
