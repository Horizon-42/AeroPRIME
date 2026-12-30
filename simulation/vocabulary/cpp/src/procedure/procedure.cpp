// The procedure masks' arithmetic (header: `masks/procedure/procedure.hpp`).
//
// C++ NOTES FOR THE READER
// - `const double* f` points at the first of one final's numbers; `f[FAF_M]` reads the number at that place, an
//   `enum` value converting to its integer.
// - `throw std::out_of_range(...)` stops the function and hands the error to the caller; pybind11 turns it into a
//   Python exception (here `IndexError`), with the message.
// - `std::isnan(x)` asks whether x is NaN; `x == NaN` would always be false.
// - `std::max(a, b)` (header `<algorithm>`) is the larger of a and b; `std::cos` takes radians.
// - `bits & (bits - 1)` clears the lowest set bit; `__builtin_ctzll(bits)` (GCC/Clang) is the index of the lowest set
//   bit: the loop `for (b = set; b; b &= b - 1) i = ctz(b)` visits every member of a set of legs.

#include "masks/procedure/procedure.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace masks {

Taken take_on(const Finals& finals, const Legs& legs, const ProcedureState& state, const bool* clear, const bool* take,
              const double* e_m, const double* n_m, const double* height_m) {
    Taken out{BoolMatrix(finals.aircraft, finals.width, false), BoolMatrix(finals.aircraft, finals.width, false),
              std::vector<std::uint64_t>(finals.aircraft * finals.width, 0)};
    for (std::size_t b = 0; b < finals.aircraft; ++b) {
        const bool keep = !(clear[b] || take[b]);  // neither cleared nor taken on: the state as it was
        for (std::size_t k = 0; k < finals.width; ++k) {
            const bool joined_was = state.joined(b, k), dipped_was = state.dipped(b, k);
            const std::uint64_t legs_was = state.on_legs(b, k);
            std::uint64_t& on_legs = out.on_legs[b * finals.width + k];
            if (take[b]) {
                const bool joined = joined_was || on_final(finals.at(b, k), e_m[b], n_m[b]).inside;
                out.joined(b, k) = joined;
                out.dipped(b, k) = dipped_was || (height_m[b] < state.entry_low(b, k) && !joined);
                // The legs matter until the aircraft joins the final; after that the final's rules rule.
                on_legs = joined ? 0 : legs_after(legs, b, k, legs_was, legs_holding(legs, b, k, e_m[b], n_m[b]));
            } else {
                out.joined(b, k) = joined_was && keep;
                out.dipped(b, k) = dipped_was && keep;
                on_legs = keep ? legs_was : 0;
            }
        }
    }
    return out;
}

namespace {

// Where one aircraft stands on the final of its runway at its newest row, under the rules a loop turned on: what
// every rule reads, computed once.
struct Standing {
    const double* final;   // the runway's final (`Finals`)
    std::size_t b, k;      // the aircraft and its runway (its legs: `Legs`)
    double e_m, n_m;       // the aircraft's position, ...
    double height_m;       // ... its height above E ...
    double speed_mps;      // ... and its ground speed
    bool air;              // an air-referenced vocabulary: a heading word is a heading (`ground_run`) ...
    double airspeed_mps;   // ... flown at this true airspeed ...
    double wind_e_mps, wind_n_mps;  // ... in this wind (east, north; the vector the air moves to)
    bool go_around;        // G in force after the row's runway word
    bool joined;           // joined the final (D64: on the row whose word ends G, inside it now)
    bool reapproach;       // in a go-around since it last joined a final (`ProcedureState.reapproach`)
    OnFinal on;            // inside the region, and the distance before the threshold
    std::uint64_t on_legs; // the legs it may be on (rules 5, 6 on, out of G, before joining; else none)
    double floor_m;        // the floor that binds: the OCS inside the region (rule 1), the lowest floor of `on_legs`
                           // on the legs (rule 6); elsewhere the entry height after a go-around until a join (rule
                           // 11), else the DA (rule 2); NaN: no floor (each of those rules off)
    bool outside;          // neither inside the final's region nor on the legs (geometry: with the procedure group
                           // off too)
    bool entry;            // the floor is rule 11's (the entry height after a go-around)
    bool barred;           // rule 3: the climb barred
    bool terrain = false;  // the floor is rule 15's (raised by the terrain ahead, `raise_to_terrain`)
};

Standing standing(const Finals& finals, const Legs& legs, const ProcedureState& state, const ProcedureRules& rules,
                  std::size_t b, std::size_t k, bool go_around, double e_m, double n_m, double height_m,
                  double speed_mps, const AirMotion& air) {
    const double* f = finals.at(b, k);
    const OnFinal on = on_final(f, e_m, n_m);
    // The row whose runway word ends G reads its own state (D64): joined if inside now, dipped if under the entry
    // height now and not joined, the legs holding it now. Otherwise the state kept up to the row before.
    const bool own = state.cleared[b] && !go_around;
    const bool joined = own ? on.inside : static_cast<bool>(state.joined(b, k));
    const bool dipped = own ? (height_m < state.entry_low(b, k) && !joined) : static_cast<bool>(state.dipped(b, k));
    // Rule 3: no climb after the aircraft dipped under the entry height before joining, out of G.
    const bool barred = rules.has(Rule::NO_CLIMB_BEFORE_JOIN) && dipped && !joined && !go_around;
    // Rules 5 and 6 read the legs before the final is joined, out of G, outside the region (the contract has both or
    // neither: `MaskContract`).
    std::uint64_t on_legs = 0;
    if (rules.has(Rule::LEGS) && !go_around && !joined && !on.inside)
        on_legs = own ? legs_holding(legs, b, k, e_m, n_m) : state.on_legs(b, k);
    const bool reapproach = state.reapproach[b] || go_around;
    // Rule 1 reads the OCS where the target is due: one Δ on along the final at the ground speed (past the threshold
    // the OCS is the threshold's elevation; the user, 2026-12-06).
    double floor = rules.has(Rule::OCS_FLOOR) && on.inside
                       ? ocs_m(f, on.before_threshold_m - speed_mps * rules.due_s) : NaN;
    for (std::uint64_t rest = on_legs; rest; rest &= rest - 1) {
        const double leg_floor = legs.at(b, k, static_cast<std::size_t>(__builtin_ctzll(rest)))[LEG_FLOOR_M];
        floor = std::isnan(floor) ? leg_floor : std::min(floor, leg_floor);  // the lowest: any leg it may be on
    }
    // Outside: neither in the final's region nor on a leg — read from the geometry, so with the procedure group off
    // (no OCS floor) the final is still not outside: the DA is a floor only before the final (14 CFR 91.175 (c):
    // below the DA the approach continues to the landing; user 2026-11-20).
    const bool outside = !on.inside && on_legs == 0;
    const bool entry = outside && rules.has(Rule::ENTRY_FLOOR_AFTER_GO_AROUND) && reapproach;
    // rule 11 after a go-around until a join, else rule 2 (else none)
    if (outside) floor = entry ? f[ENTRY_M] : rules.has(Rule::DA_FLOOR) ? f[DECISION_M] : NaN;
    return Standing{f,
                    b,
                    k,
                    e_m,
                    n_m,
                    height_m,
                    speed_mps,
                    air.air(),
                    air.air() ? air.airspeed_mps[b] : NaN,
                    air.air() ? air.wind_e_mps[b] : NaN,
                    air.air() ? air.wind_n_mps[b] : NaN,
                    go_around,
                    joined,
                    reapproach,
                    on,
                    on_legs,
                    floor,
                    outside,
                    entry,
                    barred};
}

// A heading word's straight run over the ground (design `docs/wind_air_referenced_words.md` W6): its track relative to
// the course and its speed. A ground-referenced word is the track itself, flown at the present ground speed (the
// numbers returned as given). An air-referenced word is a heading flown at the present true airspeed: its ground
// velocity is the air velocity + the wind, both held over the run (the field changes over 300 s and 100 m; a run is
// under a minute), in the course's axes (along it, to its right) as `relative_direction` reads a word.
struct Run {
    double relative_deg;
    double speed_mps;
};
Run ground_run(const Standing& s, double relative_deg) {
    if (!s.air) return Run{relative_deg, s.speed_mps};
    const Direction d = relative_direction(s.final, relative_deg);
    const double along_e = s.final[ALONG_E], along_n = s.final[ALONG_N];
    const double along = s.airspeed_mps * d.along + s.wind_e_mps * along_e + s.wind_n_mps * along_n;
    const double across = s.airspeed_mps * d.across + s.wind_e_mps * along_n - s.wind_n_mps * along_e;
    return Run{std::atan2(across, along) / DEG, std::hypot(along, across)};
}

// Rule 5's test of one heading word: the end of its straight run on a leg of `allowed` or, when `final_follows`,
// inside the final's region.
bool stays_on_legs(const Legs& legs, const Standing& s, std::uint64_t allowed, bool final_follows,
                   double relative_deg, double run_m) {
    const Direction t = relative_direction(s.final, relative_deg);
    const double end_e = s.e_m + run_m * t.e, end_n = s.n_m + run_m * t.n;
    for (std::uint64_t rest = allowed; rest; rest &= rest - 1)
        if (on_leg(legs.at(s.b, s.k, static_cast<std::size_t>(__builtin_ctzll(rest))), end_e, end_n)) return true;
    return final_follows && on_final(s.final, end_e, end_n).inside;
}

// The rules of each column on one aircraft's row of `out` (place 0, "unchanged", is never touched). Each rule is one
// function, on only where the loop's rules have it, and only removes words: a word stays permitted where every rule
// of its column permits it. What several rules read (where the aircraft stands, the floor that binds) is the
// `Standing`, computed once.

// HEADING.
//
// Rule 14, the straight climb under the missed approach altitude (`MaskContract` STRAIGHT_CLIMB): in G under M a
// go-around climbs straight — "unchanged" only (a mask never blocks it). Our reading of 7110.65BB 5-6-3 a (summarised
// in `docs/literature/go_around/`): an aircraft executing a missed approach is vectored below the minimum altitude only
// under facility rules, one of them with its climb uninterrupted; at or above M it is vectored like any other.
void straight_climb_rule(const Vocabulary& v, const Standing& s, const ProcedureRules& rules, BoolMatrix& out,
                         std::size_t b) {
    if (!rules.has(Rule::STRAIGHT_CLIMB) || !s.go_around || !under_level(v, s.final[MISSED_M], s.height_m)) return;
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) out(b, static_cast<std::size_t>(1 + k)) = false;
}

// Rule 8, the approach after a go-around, from the go-around until the aircraft joins a final again, wherever rule 14
// does not rule. 7110.65BB 5-9-1 VECTORS TO FINAL APPROACH COURSE: "vector arriving aircraft to intercept the final
// approach course: a. At least 2 miles outside the approach gate unless one of the following exists: …" — and its
// EXCEPTION: "Conditions 1 and 2 above do not apply to RNAV aircraft being vectored for a GPS or RNAV approach." P/CG
// APPROACH GATE: "An imaginary point used within ATC as a basis for vectoring aircraft to the final approach course.
// The gate will be established along the final approach course 1 mile from the final approach fix on the side away
// from the airport and will be no closer than 5 miles from the landing threshold." 7110.65BB 5-9-2 a: "Assign
// headings that will permit final approach course interception on a track that does not exceed the interception
// angles specified in TBL 5-9-1" — TBL 5-9-1: 2 miles or more from the interception point to the approach gate, 30
// degrees (less than 2 miles, 20 degrees: never reached here, 5-9-1 a leaves no interception there). 4-8-9 d: "After
// an aircraft commences a missed approach, it may be vectored at or above the MVA/MIA" (the MVA is not read).
// Our reading: the vectors after a go-around are such vectors, to the procedure's GPS approach; a heading word is one
// vector, and its track flown straight is the course it would intercept. A heading word whose
// straight line meets the final approach course (`meets_course`) is permitted only where it meets it at the gate
// (max(FAF + gate_beyond_faf_m, gate_min_m)) + outside_gate_m or farther before the threshold; and where it would
// reach the course within T (the next word cannot act before that, as rule 4 reads T), only at an angle of at most
// max_intercept_deg. A word that meets no course (away from the threshold, along the course) is permitted: the
// aircraft is still being vectored (5-9-3 lets a vector cross the final). "Unchanged" stays permitted (a mask never
// blocks it).
//
// In G the join of the approach before it no longer counts (a go-around clears it; the row that says "go-around" still
// reads the join of the rows before).
void reapproach_rule(const Vocabulary& v, const Standing& s, const ProcedureRules& rules, BoolMatrix& out,
                     std::size_t b) {
    if (!rules.has(Rule::REAPPROACH) || !s.reapproach || (s.joined && !s.go_around)) return;
    const double gate_m = std::max(s.final[FAF_M] + rules.gate_beyond_faf_m, rules.gate_min_m);
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) {
        const Run run = ground_run(s, v.heading_relative_deg[static_cast<std::size_t>(k)]);
        const double run_m = run.speed_mps * rules.heading_horizon_s;
        const std::optional<Meeting> m = meets_course(s.final, run.relative_deg, s.e_m, s.n_m);
        const bool ok = !m || (m->meet_m >= gate_m + rules.outside_gate_m &&
                               !steep_interception(m, run.relative_deg, run_m, rules.max_intercept_deg));
        out(b, static_cast<std::size_t>(1 + k)) = out(b, static_cast<std::size_t>(1 + k)) && ok;
    }
}

// Rule 9, the interception angle of every approach (INTERCEPT_ANGLE; the user, 2026-11-16, after a
// census of the labelled sentences: 4.6 % of the flights, 0.5 % of their heading words before the join, conflict).
// 7110.65BB 5-9-2 a FINAL APPROACH COURSE INTERCEPTION: "Assign headings that will permit final approach course
// interception on a track that does not exceed the interception angles specified in TBL 5-9-1." TBL 5-9-1 Approach
// Course Interception Angle: "Distance from interception point to approach gate: Less than 2 miles or triple
// simultaneous approaches in use — Maximum interception angle: 20 degrees; 2 miles or more — 30 degrees". Our reading:
// out of G, before the aircraft joins a final (and outside its region), a heading word whose straight line reaches the
// final approach course within T (`meets_course`; the next word cannot act before that, as rule 4 reads T) only at an
// angle of at most max_intercept_deg (30°: the table's limit 2 miles or more from the gate; the 20° within 2 miles is
// not read, the user's rule names 30°). The rule is for vectors; it rules every approach here, flown by the procedure
// or vectored, as the speaker's heading words are all vectors. Where rule 8 rules too (after a go-around, before a join), rule 8
// permits only words rule 9 permits (one angle, one T): the two together are rule 8. "Unchanged" stays permitted (a mask never blocks it).
void intercept_rule(const Vocabulary& v, const Standing& s, const ProcedureRules& rules, BoolMatrix& out,
                    std::size_t b) {
    if (!rules.has(Rule::INTERCEPT_ANGLE) || s.go_around || s.joined || s.on.inside) return;
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) {
        const Run run = ground_run(s, v.heading_relative_deg[static_cast<std::size_t>(k)]);
        if (steep_interception(meets_course(s.final, run.relative_deg, s.e_m, s.n_m), run.relative_deg,
                               run.speed_mps * rules.heading_horizon_s, rules.max_intercept_deg))
            out(b, static_cast<std::size_t>(1 + k)) = false;
    }
}

// Rule 4, the LPV cone: inside the region, out of G, a word only where its track flown straight for T at the ground
// speed ends inside the region (the region is convex: the end alone decides).
void lpv_cone_rule(const Vocabulary& v, const Standing& s, const ProcedureRules& rules, BoolMatrix& out,
                   std::size_t b) {
    if (!rules.has(Rule::LPV_CONE) || s.go_around || !s.on.inside) return;
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) {
        const Run run = ground_run(s, v.heading_relative_deg[static_cast<std::size_t>(k)]);
        out(b, static_cast<std::size_t>(1 + k)) =
            out(b, static_cast<std::size_t>(1 + k)) &&
            stays_inside(s.final, run.relative_deg, s.e_m, s.n_m, run.speed_mps * rules.heading_horizon_s);
    }
}

// Rule 5, the legs: on the legs (`on_legs`: rules 5 and 6 on, out of G, before the join, outside the region), a word
// only where its straight run of T ends on a leg it may be on or one that follows them, or inside the region when it
// follows.
void legs_rule(const Vocabulary& v, const Legs& legs, const Standing& s, const ProcedureRules& rules, BoolMatrix& out,
               std::size_t b) {
    if (!rules.has(Rule::LEGS) || !s.on_legs) return;
    const std::uint64_t allowed = s.on_legs | legs_following(legs, s.b, s.k, s.on_legs);
    const bool final_follows = into_final(legs, s.b, s.k, s.on_legs);
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) {
        const Run run = ground_run(s, v.heading_relative_deg[static_cast<std::size_t>(k)]);
        out(b, static_cast<std::size_t>(1 + k)) =
            out(b, static_cast<std::size_t>(1 + k)) &&
            stays_on_legs(legs, s, allowed, final_follows, run.relative_deg, run.speed_mps * rules.heading_horizon_s);
    }
}

void heading_rules(const Vocabulary& v, const Legs& legs, const Standing& s, const ProcedureRules& rules,
                   BoolMatrix& out, std::size_t b) {
    straight_climb_rule(v, s, rules, out, b);
    reapproach_rule(v, s, rules, out, b);
    intercept_rule(v, s, rules, out, b);
    lpv_cone_rule(v, s, rules, out, b);
    legs_rule(v, legs, s, rules, out, b);
}

// Rule 15, the terrain ahead (TERRAIN; `vocabulary.masks.terrain` module docstring; plan `flow_and_terrain_mask.zh.md`
// §2.4, the user 2026-11-21). Outside the final's region (inside it rule 1's OCS rules). Each heading word's look-ahead
// floor F(h): the highest grid floor along its straight run of T (`ground_run`, as rules 4, 5, 8, 9 read a word);
// "unchanged"'s along the present track at the ground speed. The masks of a row are computed before its heading is
// drawn, so the altitude column reads the floor of every heading the row may still say. `TerrainAhead` is
// in the header (`TerrainMemo` keeps it).
TerrainAhead terrain_ahead(const Vocabulary& v, const Standing& s, const Terrain& t, std::int64_t altitude_in_force) {
    const std::size_t count = static_cast<std::size_t>(v.class_counts[HEADING]);
    TerrainAhead out{std::vector<double>(1 + count), s.height_m, std::vector<double>(1 + count, 1.0)};
    const double track = t.track_deg[s.b] * DEG;
    out.floors[0] = t.ahead(s.b, s.e_m, s.n_m, std::sin(track), std::cos(track), s.speed_mps * t.horizon_s);
    for (std::size_t k = 0; k < count; ++k) {
        const Run run = ground_run(s, v.heading_relative_deg[k]);
        const Direction d = relative_direction(s.final, run.relative_deg);
        out.floors[1 + k] = t.ahead(s.b, s.e_m, s.n_m, d.e, d.n, run.speed_mps * t.horizon_s);
        out.toward[1 + k] = d.e * std::sin(track) + d.n * std::cos(track);
    }
    // the level of a level class in force is where the aircraft is going (none before the first row, none under an
    // angle class)
    if (altitude_in_force >= 0 && v.is_level(altitude_in_force))
        out.reach_m = std::max(s.height_m, v.level(altitude_in_force));
    return out;
}

// Aircraft s.b's terrain ahead on runway s.k, from `memo` or computed into it (it reads nothing else that changes
// within a row).
const TerrainAhead& terrain_ahead(TerrainMemo& memo, const Vocabulary& v, const Standing& s, const Terrain& t,
                                  std::int64_t altitude_in_force) {
    std::optional<TerrainAhead>& held = memo.ahead[s.b * memo.width + s.k];
    if (!held) held = terrain_ahead(v, s, t, altitude_in_force);
    return *held;
}

// The heading part: a heading word (not "unchanged", which a mask never blocks) only where its look-ahead floor is at
// or below the reach — no turn towards terrain above where the aircraft is and is going. Rule 14 over rule 15 (the
// user, 2026-11-21) needs no test here: under it "unchanged" is the only heading word, and this part removes none.
// The aircraft's first row (`first`) cannot say "unchanged" (grammar FIRST_INCOMPLETE): where this part removes every
// heading word the other heading rules permit, it keeps the one whose run is nearest the present track — the first
// row's straight flight, as "unchanged" is a later row's (the user, 2026-11-22: one aircraft of the stage C ocs
// campaign's round 10, a KSTL window B start moved down to 86 m above E 23 km out, had no permitted word).
void terrain_heading_rule(const TerrainAhead& ahead, bool first, BoolMatrix& out, std::size_t b) {
    std::size_t straight = 0;  // the nearest the present track of the words permitted before this part; 0: none
    bool left = false;
    for (std::size_t k = 1; k < ahead.floors.size(); ++k) {
        if (out(b, k) && (straight == 0 || ahead.toward[k] > ahead.toward[straight])) straight = k;
        if (ahead.floors[k] > ahead.reach_m) out(b, k) = false;
        left = left || out(b, k);
    }
    if (first && !left && straight != 0) out(b, straight) = true;
}

// The floor part: the floor that binds (rules 2, 6, 11) raised to the look-ahead floor of the row's heading word once it
// is drawn (the user, 2026-11-21: the heading first, then the altitude for it); before it is drawn (the
// heading draw's look-ahead at the later columns), the highest of the heading words the heading rules permit
// (`heading`, a row of the heading column's mask; "unchanged" always). The floor of the altitude bounds is then it, and
// rule 3 does not bar the climb back to it (`climbable_floor`): the bounds before and after the draw differ both ways
// (a higher floor raises the lower bound and frees the climb back to it).
double drawn_floor(const TerrainAhead& ahead, std::int64_t heading_word) {
    const std::int64_t place = heading_word + 1;  // "unchanged" (−1) at place 0, a heading word k at 1 + k
    if (place < 0 || place >= static_cast<std::int64_t>(ahead.floors.size()))
        throw std::out_of_range("a drawn heading word beyond the vocabulary's");
    return ahead.floors[static_cast<std::size_t>(place)];
}

void raise_to_terrain(double highest, Standing& s) {
    if (std::isfinite(highest) && (std::isnan(s.floor_m) || highest > s.floor_m)) {
        s.floor_m = highest;
        s.terrain = true;
    }
}

// Rule 6 over rule 3 (the user, 2026-11-14): on the legs, under their floor, the aircraft may climb back to the floor:
// rule 3's ceiling is then the floor. Rule 15's floor the same (terrain over rule 3, the user 2026-11-21). Rule 11's
// floor the same (an aircraft that ends its go-around under the entry height, dipped, would otherwise have no target to
// say at all).
bool climbable_floor(const Standing& s) {
    return (s.on_legs || s.entry || s.terrain) && s.height_m < s.floor_m;
}

// ALTITUDE — the heights a target may be said at (notes/two_tier4_offset_stage_b_handover.zh.md §2.4: the masks read
// the exact target, not a class's level): at or above the floor (rule 1 inside the region: the W OCS; rule 6 on the
// legs: their floor; rule 2 elsewhere: the DA, rule 11 after a go-around until a join: the entry height; rule 15 raises
// it to the terrain ahead); in G under the missed approach altitude M (rule 13) at or above the aircraft's height and at
// or below M — M is where the go-around's climb ends, not a target each step must reach (the user, 2026-12-06) —, at or
// above M once there; and at or below the aircraft's height where rule 3 bars the climb (at or below the floor where
// the aircraft may climb back to it, `climbable_floor`). NaN: no bound on that side. A floor one step cannot reach is
// the caller's to bound (`within_reach`).
Bounds altitude_bounds(const Standing& s, const ProcedureRules& rules) {
    Bounds out{s.floor_m, NaN};
    const double missed = s.final[MISSED_M];
    if (s.go_around && rules.has(Rule::MISSED_ALTITUDE)) {   // every final has its M (`Final` refuses one without)
        const bool under = s.height_m < missed;
        const double floor = under ? s.height_m : missed;
        if (!(floor <= out.floor_m)) out.floor_m = floor;
        if (under) out.ceiling_m = missed;
    }
    if (s.barred) out.ceiling_m = climbable_floor(s) ? s.floor_m : s.height_m;
    return out;
}

}  // namespace

Bounds within_reach(Bounds held, double lower_m, double upper_m) {
    if (held.floor_m > upper_m) held.floor_m = upper_m;      // NaN compares false: no bound, nothing changes
    if (held.ceiling_m < lower_m) held.ceiling_m = lower_m;
    if (held.floor_m > held.ceiling_m) held.ceiling_m = held.floor_m;
    return held;
}

namespace {

// One aircraft's `Standing` with rule 15's floor raised to the terrain ahead (outside the region), as the altitude
// column reads it: the floor of the row's drawn heading (`heading_said`), before it the highest of the heading words the
// heading rules permit.
Standing standing_with_terrain(const Vocabulary& v, const Finals& finals, const Legs& legs, const ProcedureState& state,
                               const ProcedureRules& rules, const Terrain& terrain, TerrainMemo* memo, std::size_t b,
                               std::size_t k, bool go_around, double e_m, double n_m, double height_m, double speed_mps,
                               const AirMotion& air, std::int64_t altitude_in_force, const std::int64_t* heading_said) {
    Standing s = standing(finals, legs, state, rules, b, k, go_around, e_m, n_m, height_m, speed_mps, air);
    if (!rules.has(Rule::TERRAIN) || s.on.inside) return s;  // rule 15 (inside: rule 1)
    const TerrainAhead& ahead = terrain_ahead(*memo, v, s, terrain, altitude_in_force);
    double highest = ahead.floors[0];
    if (heading_said) {
        highest = drawn_floor(ahead, heading_said[b]);
    } else {
        // the heading words this row may still say (every heading rule, rule 15's own included)
        BoolMatrix heading(finals.aircraft, static_cast<std::size_t>(column_width(v, HEADING, 0)), true);
        heading_rules(v, legs, s, rules, heading, b);
        terrain_heading_rule(ahead, altitude_in_force == UNCHANGED, heading, b);
        for (std::size_t j = 1; j < ahead.floors.size(); ++j)
            if (heading(b, j)) highest = std::max(highest, ahead.floors[j]);
    }
    raise_to_terrain(highest, s);
    return s;
}

void check_terrain(const ProcedureRules& rules, const Terrain& terrain) {
    if (rules.has(Rule::TERRAIN) && (!terrain.given() || terrain.track_deg == nullptr))
        throw std::invalid_argument("rule 15 reads the terrain grids and each aircraft's track: none given");
    if (rules.has(Rule::TERRAIN_TABLE) != (terrain.tables != nullptr) ||
        (rules.has(Rule::TERRAIN_TABLE) && !rules.has(Rule::TERRAIN)))
        throw std::invalid_argument("rule 16 reads rule 15's floor from the look-ahead tables: with rule 15, and the "
                                    "tables given exactly when it is on");
}

std::int64_t runway_of(const std::int64_t* runway, const std::int64_t* candidates, std::size_t b) {
    const std::int64_t k = runway[b];
    if (k < 0 || k >= candidates[b])
        // pybind11 turns std::out_of_range into Python's IndexError.
        throw std::out_of_range("a runway word beyond an aircraft's candidates: aircraft " + std::to_string(b) +
                                " runway " + std::to_string(k));
    return k;
}

}  // namespace

std::vector<Bounds> bounds(const Vocabulary& v, const Finals& finals, const Legs& legs, const ProcedureState& state,
                           const std::int64_t* candidates, const std::int64_t* runway, const bool* go_around,
                           const double* e_m, const double* n_m, const double* height_m,
                           const double* ground_speed_mps, const AirMotion& air, const std::int64_t* altitude_in_force,
                           const ProcedureRules& rules, const Terrain& terrain, const std::int64_t* heading_said,
                           TerrainMemo* memo, const bool* skip) {
    check_terrain(rules, terrain);
    std::optional<TerrainMemo> own;                 // this call's memo where the caller shares none (rule 15 on)
    if (!memo && rules.has(Rule::TERRAIN)) memo = &own.emplace(finals);
    std::vector<Bounds> out(finals.aircraft, Bounds{NaN, NaN});
    for (std::size_t b = 0; b < finals.aircraft; ++b) {
        if (skip && skip[b]) continue;              // no bound
        const std::size_t k = static_cast<std::size_t>(runway_of(runway, candidates, b));
        const Standing s = standing_with_terrain(v, finals, legs, state, rules, terrain, memo, b, k, go_around[b], e_m[b],
                                                 n_m[b], height_m[b], ground_speed_mps[b], air, altitude_in_force[b],
                                                 heading_said);
        out[b] = altitude_bounds(s, rules);
        // the top of the grid is a ceiling under every rule (`Vocabulary::top_m`)
        if (!(out[b].ceiling_m <= v.top_m())) out[b].ceiling_m = v.top_m();
    }
    return out;
}

BoolMatrix altitude_permitted(const Vocabulary& v, const std::vector<Bounds>& held,
                              const std::int64_t* altitude_in_force) {
    BoolMatrix out(held.size(), static_cast<std::size_t>(column_width(v, ALTITUDE, 0)), true);
    // a level class: its band meets the bounds; an angle class is ruled by its angles (`reach::angle_interval_deg`,
    // grammar rule 3), which read the bounds: the procedure leaves it permitted here
    for (std::size_t b = 0; b < held.size(); ++b) {
        for (std::int64_t level = ANGLE_CLASSES; level < v.class_counts[ALTITUDE]; ++level)
            out(b, static_cast<std::size_t>(1 + level)) = v.meets(level, held[b].floor_m, held[b].ceiling_m);
        if (altitude_in_force[b] >= 0 && v.is_level(altitude_in_force[b]))
            out(b, 0) = v.meets(altitude_in_force[b], held[b].floor_m, held[b].ceiling_m);
    }
    return out;
}

BoolMatrix permitted(const Vocabulary& v, int column, const Finals& finals, const Legs& legs,
                     const ProcedureState& state, const std::int64_t* candidates, const std::int64_t* runway,
                     const bool* go_around, const double* e_m, const double* n_m, const double* height_m,
                     const double* ground_speed_mps, const AirMotion& air, const std::int64_t* altitude_in_force,
                     const ProcedureRules& rules, const Terrain& terrain, const std::int64_t* heading_said,
                     TerrainMemo* memo, const bool* skip) {
    if (column != HEADING && column != ALTITUDE)
        throw std::invalid_argument("the procedure masks rule the heading and altitude columns, not column " +
                                    std::to_string(column));
    check_terrain(rules, terrain);
    std::optional<TerrainMemo> own;
    if (!memo && rules.has(Rule::TERRAIN)) memo = &own.emplace(finals);
    const std::size_t width = static_cast<std::size_t>(column_width(v, column, 0));
    BoolMatrix out(finals.aircraft, width, true);  // every word no rule removes stays permitted
    if (column == ALTITUDE)
        return altitude_permitted(v, bounds(v, finals, legs, state, candidates, runway, go_around, e_m, n_m, height_m,
                                            ground_speed_mps, air, altitude_in_force, rules, terrain, heading_said,
                                            memo, skip),
                                  altitude_in_force);
    for (std::size_t b = 0; b < finals.aircraft; ++b) {
        if (skip && skip[b]) continue;              // its row stays every word
        const std::size_t k = static_cast<std::size_t>(runway_of(runway, candidates, b));
        const Standing s = standing(finals, legs, state, rules, b, k, go_around[b], e_m[b], n_m[b], height_m[b],
                                    ground_speed_mps[b], air);
        heading_rules(v, legs, s, rules, out, b);
        if (rules.has(Rule::TERRAIN) && !s.on.inside)  // rule 15 (inside: rule 1)
            terrain_heading_rule(terrain_ahead(*memo, v, s, terrain, altitude_in_force[b]),
                                 altitude_in_force[b] == UNCHANGED, out, b);
    }
    return out;
}

}  // namespace masks
