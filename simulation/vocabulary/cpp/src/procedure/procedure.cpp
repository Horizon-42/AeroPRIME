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
              std::vector<std::uint64_t>(finals.aircraft * finals.width, 0),
              BoolMatrix(finals.aircraft, finals.width, false)};
    for (std::size_t b = 0; b < finals.aircraft; ++b) {
        const bool keep = !(clear[b] || take[b]);  // neither cleared nor taken on: the state as it was
        for (std::size_t k = 0; k < finals.width; ++k) {
            const bool joined_was = state.joined(b, k), dipped_was = state.dipped(b, k);
            const std::uint64_t legs_was = state.on_legs(b, k);
            std::uint64_t& on_legs = out.on_legs[b * finals.width + k];
            // In G (rule 7): passed once the aircraft is at or past the threshold; out of G nothing is passed.
            if (clear[b])
                out.passed(b, k) =
                    state.passed(b, k) || on_final(finals.at(b, k), e_m[b], n_m[b]).before_threshold_m <= 0.0;
            else
                out.passed(b, k) = keep && state.passed(b, k);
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
    bool go_around;        // G in force after the row's runway word
    bool joined;           // joined the final (D64: on the row whose word ends G, inside it now)
    bool reapproach;       // in a go-around since it last joined a final (`ProcedureState.reapproach`)
    bool passed;           // in its go-around, it has passed the threshold (`ProcedureState.passed`)
    OnFinal on;            // inside the region, and the distance before the threshold
    std::uint64_t on_legs; // the legs it may be on (rules 5, 6 on, out of G, before joining; else none)
    double floor_m;        // the floor that binds: the OCS inside the region (rule 1), the lowest floor of `on_legs`
                           // on the legs (rule 6); elsewhere the DA (rule 2), or the entry height after a go-around
                           // until a join (rule 11)
    bool outside;          // the floor is rule 2's or rule 11's (neither inside the region nor on the legs)
    bool entry;            // the floor is rule 11's (the entry height after a go-around)
    bool barred;           // rule 3: the climb barred
};

Standing standing(const Finals& finals, const Legs& legs, const ProcedureState& state, const ProcedureRules& rules,
                  std::size_t b, std::size_t k, bool go_around, double e_m, double n_m, double height_m,
                  double speed_mps) {
    const double* f = finals.at(b, k);
    const OnFinal on = on_final(f, e_m, n_m);
    // The row whose runway word ends G reads its own state (D64): joined if inside now, dipped if under the entry
    // height now and not joined, the legs holding it now. Otherwise the state kept up to the row before.
    const bool own = state.cleared[b] && !go_around;
    const bool joined = own ? on.inside : static_cast<bool>(state.joined(b, k));
    const bool dipped = own ? (height_m < state.entry_low(b, k) && !joined) : static_cast<bool>(state.dipped(b, k));
    // Rule 3: no climb after the aircraft dipped under the entry height before joining, out of G.
    const bool barred = dipped && !joined && !go_around;
    // Rules 5 and 6 read the legs before the final is joined, out of G, outside the region.
    std::uint64_t on_legs = 0;
    if (rules.branches && !go_around && !joined && !on.inside)
        on_legs = own ? legs_holding(legs, b, k, e_m, n_m) : state.on_legs(b, k);
    const bool reapproach = state.reapproach[b] || go_around;
    double floor = on.inside ? ocs_m(f, on.before_threshold_m) : NaN;
    for (std::uint64_t rest = on_legs; rest; rest &= rest - 1) {
        const double leg_floor = legs.at(b, k, static_cast<std::size_t>(__builtin_ctzll(rest)))[LEG_FLOOR_M];
        floor = std::isnan(floor) ? leg_floor : std::min(floor, leg_floor);  // the lowest: any leg it may be on
    }
    const bool outside = std::isnan(floor);
    const bool entry = outside && rules.go_around && rules.go_around->entry_floor && reapproach;
    if (outside) floor = entry ? f[ENTRY_M] : f[DECISION_M];  // rule 11 after a go-around until a join, else rule 2
    return Standing{f,  b,  k,       e_m,  n_m, height_m, speed_mps, go_around, joined, reapproach,
                    static_cast<bool>(state.passed(b, k)), on, on_legs, floor, outside, entry, barred};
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

// The rules of each column on one aircraft's row of `out` (place 0, "unchanged", is never touched). Each only removes
// words: a word stays permitted where every rule of its column permits it.

// HEADING — rules 7 and 8, the go-around (on with `ProcedureRules.go_around`).
//
// Rule 7, before the MAP. P/CG MISSED APPROACH a (FAA Order JO 7110.65BB, Change 3, Pilot/Controller Glossary): "A
// pilot executing a missed approach prior to the Missed Approach Point (MAP) must continue along the final approach to
// the MAP." The same: AIM 5-5-5 a.4, "If executing a missed approach prior to reaching the MAP, fly the lateral
// navigation path of the instrument procedure to the MAP"; 7110.65BB 4-8-9 NOTE 1, "In the event of a missed approach
// involving a turn, unless otherwise cleared, the pilot will proceed to the missed approach point before starting that
// turn." Our reading: the MAP of these RNAV (GPS) LPV procedures is the threshold (the CIFP codes the runway fix as
// the MAP); in G, before the threshold of the runway in force, until the aircraft has passed it in this go-around
// (`ProcedureState.passed`: one that turned back after it is before the threshold again, and past the MAP), the only
// heading word is the course itself (relative 0°). "Unchanged" stays permitted (a mask never blocks it): an aircraft that went around on another heading word
// keeps it until a word is said.
//
// Rule 7 is off under `final-intercept-da` (`GoAroundRules.straight_to_map`: a go-around is the signal of
// leaving the final — 7110.65BB 5-9-11 separates a go-around by "lateral separation via divergence", and 3-8-1 says
// "GO AROUND (additional instructions as necessary)"): the heading is then free from the go-around row on, under rule 8.
//
// Rule 8, the approach after a go-around, from the go-around until the aircraft joins a final again, wherever rule 7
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
// Returns whether rules 7 and 8 ruled the row (then rules 4 and 5 do not: they rule out of G and before a join, and
// rule 8 rules until the join).
bool go_around_rules(const Vocabulary& v, const Standing& s, const ProcedureRules& rules, BoolMatrix& out,
                     std::size_t b) {
    // In G the join of the approach before it no longer counts (a go-around clears it; the row that says "go-around"
    // still reads the join of the rows before).
    if (!rules.go_around || !s.reapproach || (s.joined && !s.go_around)) return false;
    const GoAroundRules& g = *rules.go_around;
    // Rule 14: under the missed approach altitude a go-around climbs straight — "unchanged"
    // only (a mask never blocks it). Our reading of 7110.65BB 5-6-3 a (summarised in `docs/literature/go_around/`):
    // an aircraft executing a missed approach is vectored below the minimum altitude only under facility rules, one
    // of them with its climb uninterrupted; at or above M it is vectored like any other.
    if (g.straight_climb && s.go_around && under_level(v, s.final[MISSED_M], s.height_m)) {
        for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) out(b, static_cast<std::size_t>(1 + k)) = false;
        return true;
    }
    if (g.straight_to_map && s.go_around && !s.passed && s.on.before_threshold_m > 0.0) {  // rule 7
        for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k)
            out(b, static_cast<std::size_t>(1 + k)) = v.heading_relative_deg[static_cast<std::size_t>(k)] == 0.0;
        return true;
    }
    const double gate_m = std::max(s.final[FAF_M] + g.gate_beyond_faf_m, g.gate_min_m);  // rule 8
    const double run_m = s.speed_mps * g.horizon_s;
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) {
        const double relative = v.heading_relative_deg[static_cast<std::size_t>(k)];
        const std::optional<Meeting> m = meets_course(s.final, relative, s.e_m, s.n_m);
        const bool ok =
            !m || (m->meet_m >= gate_m + g.outside_gate_m && !steep_interception(m, relative, run_m, g.max_intercept_deg));
        out(b, static_cast<std::size_t>(1 + k)) = ok;
    }
    return true;
}

// Rule 9, the interception angle of every approach (on with `ProcedureRules.intercept`; the user, 2026-11-16, after a
// census of the labelled sentences: 4.6 % of the flights, 0.5 % of their heading words before the join, conflict).
// 7110.65BB 5-9-2 a FINAL APPROACH COURSE INTERCEPTION: "Assign headings that will permit final approach course
// interception on a track that does not exceed the interception angles specified in TBL 5-9-1." TBL 5-9-1 Approach
// Course Interception Angle: "Distance from interception point to approach gate: Less than 2 miles or triple
// simultaneous approaches in use — Maximum interception angle: 20 degrees; 2 miles or more — 30 degrees". Our reading:
// out of G, before the aircraft joins a final (and outside its region), a heading word whose straight line reaches the
// final approach course within T (`meets_course`; the next word cannot act before that, as rule 4 reads T) only at an
// angle of at most max_intercept_deg (30°: the table's limit 2 miles or more from the gate; the 20° within 2 miles is
// not read, the user's rule names 30°). The rule is for vectors; it rules every approach here, flown by the procedure
// or vectored, as the speaker's heading words are all vectors. Where rule 8 rules (after a go-around), rule 9 does not:
// rule 8 holds the same angle test. "Unchanged" stays permitted (a mask never blocks it).
void intercept_rule(const Vocabulary& v, const Standing& s, const ProcedureRules& rules, BoolMatrix& out,
                    std::size_t b) {
    if (!rules.intercept || s.go_around || s.joined || s.on.inside) return;
    const InterceptRules& r = *rules.intercept;
    const double run_m = s.speed_mps * r.horizon_s;
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k) {
        const double relative = v.heading_relative_deg[static_cast<std::size_t>(k)];
        if (steep_interception(meets_course(s.final, relative, s.e_m, s.n_m), relative, run_m, r.max_intercept_deg))
            out(b, static_cast<std::size_t>(1 + k)) = false;
    }
}

// HEADING — rules 7 and 8 first (`go_around_rules`), then rule 9 (`intercept_rule`). Rule 4, the LPV cone: inside the
// region, out of G, a word only where its track flown straight for T at the ground speed ends inside the region. Rule 5, the legs: on the legs (`on_legs`), a word only where that run ends on a
// leg it may be on or one that follows them, or inside the region when it follows. Off: no word removed.
void heading_rules(const Vocabulary& v, const Legs& legs, const Standing& s, const ProcedureRules& rules,
                   BoolMatrix& out, std::size_t b) {
    if (go_around_rules(v, s, rules, out, b)) return;
    intercept_rule(v, s, rules, out, b);
    if (!rules.lateral_horizon_s || s.go_around) return;
    const double run_m = s.speed_mps * *rules.lateral_horizon_s;
    if (s.on.inside) {
        for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k)
            out(b, static_cast<std::size_t>(1 + k)) =
                stays_inside(s.final, v.heading_relative_deg[static_cast<std::size_t>(k)], s.e_m, s.n_m, run_m);
        return;
    }
    if (!s.on_legs) return;  // off the legs (or rules 5, 6 off: `standing` left the set empty)
    const std::uint64_t allowed = s.on_legs | legs_following(legs, s.b, s.k, s.on_legs);
    const bool final_follows = into_final(legs, s.b, s.k, s.on_legs);
    for (std::int64_t k = 0; k < v.class_counts[HEADING]; ++k)   // with rule 9's answer: each rule only removes
        out(b, static_cast<std::size_t>(1 + k)) = out(b, static_cast<std::size_t>(1 + k)) && stays_on_legs(
            legs, s, allowed, final_follows, v.heading_relative_deg[static_cast<std::size_t>(k)], run_m);
}

// Rule 6 over rule 3 (the user, 2026-11-14): on the legs, more than the band of "no level-off" below their floor (where
// that word is blocked), the aircraft may climb back to the floor: rule 3 bars only the levels more than their band
// above the floor, and not the climb class. Rule 11's floor the same (an aircraft that ends its go-around under the
// entry height, dipped, would otherwise have no level to say at all).
bool below_climbable_floor(const Vocabulary& v, const Standing& s) {
    return (s.on_legs || s.entry) && s.height_m < s.floor_m - v.bands[static_cast<std::size_t>(v.no_level_off)];
}

// Rule 12, the level-off at the floor outside the region (on with
// `ProcedureRules.level_off_horizon_s`). "No level-off" flies its descent class's angle with no level to stop at (the
// executor has no floor of its own), and a mask never makes the model say a word unless it blocks "unchanged": a
// "no level-off" said high outside the region (92 % of the recorded select sentences' "no level-off" words are said
// there, at a median 1,100 m above E) would fly on below the floor of rule 2 or 11, to the ground. So, out of G, outside the
// region, where "no level-off" is in force and the aircraft, flown straight for T at its ground speed down its descent
// class's nominal angle, would be less than the band of "no level-off" above the floor (T: a word said at the next row
// acts T after this row, Δ + the angle lead), the level-off is DUE: the altitude column permits only the levels at or
// above the floor (each within its band), not "unchanged" and not "no level-off" — rule 3's ceiling and the climb bar do
// not hold (the aircraft may climb back to the floor; a level at or above it always exists). Elsewhere outside the
// region, "no level-off" is not said where the aircraft is more than its band below the floor (as rule 1 inside it).
// An approximation, stated: the descent is read at its class's nominal angle and the present ground speed, straight;
// the executor's ramp to a new angle and its lead are not flown.
bool level_off_due(const Vocabulary& v, const Standing& s, std::int64_t altitude, std::int64_t angle,
                   const ProcedureRules& rules) {
    if (!rules.level_off_horizon_s || s.go_around || !s.outside || altitude != v.no_level_off) return false;
    if (angle < 1 || angle > v.n_descent)  // grammar rule 4: "no level-off" is in force only with a descent class
        throw std::invalid_argument("\"no level-off\" in force with angle class " + std::to_string(angle) +
                                    ", not a descent");
    const double drop = s.speed_mps * std::tan(v.angle_deg[static_cast<std::size_t>(angle)] * DEG) *
                        *rules.level_off_horizon_s;
    return s.height_m - drop < s.floor_m + v.bands[static_cast<std::size_t>(v.no_level_off)];
}

// ALTITUDE — rule 1 inside the region (at or above the OCS floor), rule 6 on the legs (at or above their floor), rule 2
// elsewhere (at or above the DA; rule 11 after a go-around until a join: the entry height), each within the level's
// band; rule 3 bars a level more than its band above the aircraft (above the legs' floor, below it:
// `below_climbable_floor`); rule 12 (`level_off_due`).
void altitude_rules(const Vocabulary& v, const Standing& s, bool due, std::int64_t altitude, const ProcedureRules& rules,
                    BoolMatrix& out, std::size_t b) {
    const double ceiling = below_climbable_floor(v, s) ? s.floor_m : s.height_m;  // rule 3's
    // Rule 13: in G, the published missed approach altitude M bounds the levels from below (NaN: no bound).
    const bool missed = s.go_around && rules.go_around && rules.go_around->missed_altitude;
    const double m = missed ? s.final[MISSED_M] : NaN;
    for (std::int64_t level = 0; level < v.no_level_off; ++level) {
        const double t = v.levels[static_cast<std::size_t>(level)], eps = v.bands[static_cast<std::size_t>(level)];
        const bool ok = t >= s.floor_m - eps && (due || !s.barred || t <= ceiling + eps) && !(t < m - eps);
        out(b, static_cast<std::size_t>(1 + level)) = ok;
    }
    // Rule 13: "unchanged" not where the level in force is under M by more than its band ("no level-off" and no
    // level count as under it: grammar rule 6 asks a level then anyway).
    if (missed && !(v.level(altitude) >= m - v.band(altitude))) out(b, 0) = false;
    // "No level-off": not where the aircraft is already more than its band below the floor (rules 1, 6; outside the
    // region with rule 12 on), not where the level-off is due (rule 12).
    const double eps = v.bands[static_cast<std::size_t>(v.no_level_off)];
    const bool reads_floor = !s.outside || rules.level_off_horizon_s.has_value();
    out(b, static_cast<std::size_t>(1 + v.no_level_off)) = !due && (!reads_floor || s.height_m >= s.floor_m - eps);
    if (due) out(b, 0) = false;  // rule 12: a level must be said
}

// ANGLE — rule 3: the climb class barred (not below the legs' floor, `below_climbable_floor`; not where the level-off is
// due, rule 12).
void angle_rules(const Vocabulary& v, const Standing& s, bool due, BoolMatrix& out, std::size_t b) {
    out(b, static_cast<std::size_t>(1 + v.angle_climb)) = !s.barred || below_climbable_floor(v, s) || due;
}

}  // namespace

BoolMatrix permitted(const Vocabulary& v, int column, const Finals& finals, const Legs& legs,
                     const ProcedureState& state, const std::int64_t* candidates, const std::int64_t* runway,
                     const bool* go_around, const double* e_m, const double* n_m, const double* height_m,
                     const double* ground_speed_mps, const std::int64_t* altitude_in_force,
                     const std::int64_t* angle_in_force, const ProcedureRules& rules) {
    if (column != HEADING && column != ALTITUDE && column != ANGLE)
        throw std::invalid_argument("the procedure masks rule the heading, altitude and angle columns, not column " +
                                    std::to_string(column));
    const std::size_t width = static_cast<std::size_t>(column_width(v, column, 0));
    BoolMatrix out(finals.aircraft, width, true);  // every word no rule removes stays permitted
    for (std::size_t b = 0; b < finals.aircraft; ++b) {
        const std::int64_t k = runway[b];
        if (k < 0 || k >= candidates[b])
            // pybind11 turns std::out_of_range into Python's IndexError.
            throw std::out_of_range("a runway word beyond an aircraft's candidates: aircraft " + std::to_string(b) +
                                    " runway " + std::to_string(k));
        const Standing s = standing(finals, legs, state, rules, b, static_cast<std::size_t>(k), go_around[b], e_m[b],
                                    n_m[b], height_m[b], ground_speed_mps[b]);
        if (column == HEADING) {
            heading_rules(v, legs, s, rules, out, b);
            continue;
        }
        const bool due = level_off_due(v, s, altitude_in_force[b], angle_in_force[b], rules);
        if (column == ALTITUDE) altitude_rules(v, s, due, altitude_in_force[b], rules, out, b);
        else angle_rules(v, s, due, out, b);
    }
    return out;
}

}  // namespace masks
