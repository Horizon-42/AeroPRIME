// The separation mask's prediction and judgement (training design §5; `simulation/vocabulary/masks/separation.py`).
//
// WHO HOLDS WHAT. Python (`vocabulary.masks.separation`) holds what the rules and the words are: which pair the rules
// judge and how (`traffic_scene.separation.pair_rule`, the judge's one definition, as tables by partner) and each
// word's target (a track from the course, a speed, a level). It gives them once per airport to a `Scene`, with
// the airport's runways, the grammar's vocabulary and the judged times. This file decides everything else: it predicts
// the other aircraft over the horizon (`Scene::predict`), and for each row of a commanded aircraft (`RowJudge`) it
// answers one question many times over — is the row (heading, altitude, speed) *lost*: does its predicted path
// break a separation it answers for at some predicted time? — and from those answers masks the row's columns: the
// order, the tier chosen by the heading column, the later columns kept to the tier (`masks.separation` module
// docstring), the lawful completions sought with the grammar (`column_mask`).
//
// SPLIT BY WHAT EACH PART READS. Which rule binds a pair, its minimum and whether the heights count depend only on
// the lateral path (heading, speed): where both aircraft are, who is ahead, whether each is established. The heights
// depend only on (altitude, speed). So a row is lost when, at some time k against some partner j,
//   the lateral path alone breaks a minimum whose heights do not count (in trail on one final, the wake minimum at a
//   leader's threshold crossing), or
//   the lateral path is closer than a minimum whose heights count AND the heights are closer than the vertical
//   minimum.
// The lateral answer of (heading, speed) and the vertical answer of (altitude, speed) are each computed once
// for the row, when first asked, and kept (`RowJudge` is the row's only state: the Python face makes one per row and
// drops it with the row). The "closer than" answers are kept as bits, one per (k, j) in time-major order, so that the
// AND of the two is a few machine words.
//
// C++ NOTES FOR THE READER
// - `class RowJudge` keeps data between calls (its caches) behind `private:`; only its public methods change them.
//   Everything else in this module is a pure function: arrays in, arrays out.
// - `std::vector<std::uint64_t>` as a set of bits: bit i of the set is bit (i % 64) of word i / 64. `a & b` on two
//   words keeps the bits set in both; a word that is not 0 has some bit set.
// - `std::optional<T>` holds a T or nothing; here: a path not computed yet. `has_value()` asks which.
// - `mutable` would let a `const` method change a member; it is not used: the methods that fill the caches are not
//   `const`, which says plainly that asking a question may compute and keep an answer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "masks/grammar/grammar.hpp"

namespace masks {

// The constants of the rules, given by Python where they are defined (one definition each): the established angle
// and outer limit and the share of the cone outside the FAF (`traffic_scene.final`), the vertical minimum
// (`runway_schedule.FAA_VERTICAL_FT`) and the distance from the runway inside which ATC assigns no speed
// (`vocabulary.spec.ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M`, 7110.65BB 5-7-1 b4; the cutoff on the final).
struct SeparationRules {
    double max_angle_deg = 0.0;   // ESTABLISHED_MAX_ANGLE_DEG
    double outer_m = 0.0;         // ESTABLISHED_OUTER_M
    double outside_scale = 0.0;   // OUTSIDE_SCALE
    double vertical_min_m = 0.0;  // the vertical minimum, m
    double speed_control_m = 0.0; // ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M
};

// The commanded aircraft at the start of its row, and the runway in force after the row's runway word.
struct Own {
    double e_m = 0.0, n_m = 0.0, height_m = 0.0;  // position (airport frame), MSL height
    double track_deg = 0.0, ground_speed_mps = 0.0;
    double accel_mps2 = 0.0;          // the speed change rate (`masks.motion.Motion`)
    double turn_rate_deg_s = 0.0;     // the largest turn rate at the present ground speed (`Motion.turn_rate_at_deg_s`)
    double elevation_m = 0.0;         // the airport elevation E
    double course_deg = 0.0;          // the course of the runway in force
    double threshold_clock_m = 0.0;   // its threshold on the approach clock
    bool go_around = false;           // G: never established
    // An air-referenced vocabulary (design `docs/wind_air_referenced_words.md` W6): the words are flown as a heading at
    // a true airspeed, in the wind held over the horizon; the ground velocity is the air velocity + the wind. Under a
    // ground-referenced one (`air` false) the words are flown as the track at the ground speed, no wind.
    bool air = false;
    double heading_deg = 0.0, airspeed_mps = 0.0;   // the present heading and horizontal true airspeed (air only)
    double wind_e_mps = 0.0, wind_n_mps = 0.0;      // the wind (east, north; the vector the air moves to; air only)
};

// An air-referenced vocabulary's commanded aircraft (`OwnRow::air`): the wind at it, and the true airspeed of an
// indicated one at its height (√(ρ₀/ρ)): a speed word is an indicated airspeed. Its air velocity is its ground velocity
// (`OwnRow::track_deg`, `ground_speed_mps`) less the wind: the heading and the airspeed from the one velocity.
struct OwnAir {
    double wind_e_mps = 0.0, wind_n_mps = 0.0;
    double tas_per_ias = 1.0;
};

// The other aircraft predicted at the K times (`masks.separation.predict_partners`), J of them, and the rule tables by
// partner: index 4·(own established) + 2·(its established) + (own ahead) of the eight cases; a departure's by time
// (`timed`: [J, K, 2], index (own established) at each judged time; design judge_rules.md §6).
struct Partners {
    std::size_t count = 0;  // J
    std::size_t times = 0;  // K
    // [J, K], row-major
    std::vector<double> e_m, n_m, height_m, along_m;
    std::vector<std::uint8_t> established, present, crossed;
    // [J]
    std::vector<double> threshold_m;      // its threshold on the approach clock (NaN: no runway)
    std::vector<double> wake_m;           // the wake minimum behind it when it leads on one runway (NaN: none)
    // [J, J]: partner m can stand between leader j and the commanded aircraft (m's runway separated as one with j's,
    // judge_rules.md §2.1): between[j·J + m]
    std::vector<std::uint8_t> between;
    // [J, 8]
    std::vector<double> required_m;       // the minimum (inf: the rules leave the pair alone)
    std::vector<std::uint8_t> heights_count, answered;
    // [J]: its rules are by time (a departure), read from the `timed_*` tables in place of the eight cases
    std::vector<std::uint8_t> timed;
    // [J, K, 2] by (judged time, own established): the minimum (inf: none), whether the heights count, whether the
    // commanded aircraft answers, and whether the minimum is on the commanded aircraft's distance before its threshold
    // (M3, 3-10-4 a) rather than the pair's distance (M1)
    std::vector<double> timed_required_m;
    std::vector<std::uint8_t> timed_heights, timed_answered, timed_before;
    // [J, K]: the threshold rules on the commanded aircraft (J14, J15) lose against it, were the commanded aircraft over
    // its threshold at that time (answered: the arrival answers with the departure)
    std::vector<std::uint8_t> over_lost;
    // rule 104 (the mask as judged): the commanded aircraft's pairs are judged only before the first time its path is
    // past its threshold — from there on it has landed and answers only for the threshold rules on it (judge_rules.md
    // §5.1); rule 102 judges them over the whole horizon
    bool as_judged = false;
    // The aircraft `index` of a prediction (places, in that order; before its rules are filled): a row's partners
    // taken from its whole window predicted once (each aircraft's prediction is its own alone).
    Partners take(const std::vector<std::size_t>& index) const;
    // The aircraft `index` of these, their rules kept with them (after the rules are filled): the partners a row keeps
    // within its reach (`RowJudge::of`).
    Partners kept(const std::vector<std::size_t>& index) const;
};

// The other aircraft now, J of them, as `predict_partners` reads them: position (airport frame, MSL height), track,
// ground and vertical speed, speed target (NaN: the present speed held), runway in force (index of the airport's
// candidates, −1: none) and G.
struct PartnersNow {
    std::size_t count = 0;
    std::vector<double> e_m, n_m, height_m, track_deg, ground_speed_mps, vertical_mps, target_mps;
    std::vector<double> accel_mps2;  // each one's speed change rate (`masks.motion.Motion`: its executor's)
    std::vector<std::int64_t> runway;
    std::vector<std::uint8_t> go_around;
};

// One candidate runway of the airport: its final (`FINAL_FIELD_COUNT` numbers, `Final.values`), its course and its
// threshold on the approach clock.
struct RunwayFrame {
    std::vector<double> final;
    double course_deg = 0.0;
    double threshold_clock_m = 0.0;
};

// The targets of the words, indexed by word + 1. In a `Scene` index 0 ("unchanged") is NaN, the heading column holds
// each class's angle from the course; in a `RowJudge` index 0 is the word in force (NaN for a speed only before the
// first row, which says one: rule 1), the heading column the compass track.
struct WordTargets {
    std::vector<double> track_deg;   // heading column
    std::vector<double> speed_mps;   // speed column: the ground speed aimed at
    std::vector<double> level_m;     // altitude column: the level above E, reached at the first judged time (one
                                     // step) and held
};

// The commanded aircraft of one row: where it is, the runway (candidate index) and G in force after the row's runway
// word, and the words in force before the row (the runway and G among them, as the grammar reads them).
struct OwnRow {
    std::int64_t runway = 0;
    double e_m = 0.0, n_m = 0.0, height_m = 0.0, track_deg = 0.0, ground_speed_mps = 0.0;
    bool go_around = false;
    std::int64_t in_force_runway = 0;
    bool in_force_go_around = false;
    std::int64_t heading = 0, speed = 0, altitude = 0;
    std::int64_t heading_runway = 0;  // the runway in force when the heading word was said (grammar rule 7)
    // the values an altitude word may say at the row (grammar rule 3, `compose.hpp`): a level class's levels above E
    // (the reach with the procedure's floors and ceilings) and an angle class's angles (deg); NaN: no bound on that
    // side. (The vertical prediction below reads a level class's level; the angle classes are stage C's to predict,
    // handover §2.4.)
    double reach_lower_m = NaN, reach_upper_m = NaN, reach_angle_lowest_deg = NaN, reach_angle_steepest_deg = NaN;
    // its own motion (`masks.motion.Motion`, the values of the executor that flies it: each flight's own)
    double accel_mps2 = 0.0;          // the speed change rate
    double turn_rate_deg_s = 0.0;     // the largest turn rate
    double bank_turn_deg_m_s2 = 0.0;  // g tan(the largest bank) in deg m/s², 0 = no bank limit
    // an air-referenced vocabulary's airspeed and wind (`OwnAir`); none: ground-referenced
    std::optional<OwnAir> air;
};

// The tier of a row (`masks.separation.TIERS`): how many groups of its order it frees (1..3), or one of these.
constexpr int TIER_NOT_ASKED = -2;   // the heading column not masked yet
// nothing judged, nothing counted: no other aircraft, or in a go-around under the missed approach altitude
constexpr int TIER_NOT_JUDGED = -1;
constexpr int TIER_NONE = 0;         // no tier: nothing masked (`FALLBACK`)

// What the runway column did to a row (`separation_runway`; `masks.separation` module docstring, THE FINAL).
constexpr std::uint8_t GO_AROUND_NOT_DUE = 0;      // nothing
constexpr std::uint8_t GO_AROUND_FORCED = 1;       // only "go-around" permitted
constexpr std::uint8_t GO_AROUND_NOT_PERMITTED = 2; // due, but the other masks forbid it: the row is not masked
constexpr std::uint8_t GO_AROUND_HELD = 3;          // a conflict a speed saves: only "unchanged" or "go-around"

// What every row at one airport shares (Python face `masks.separation.Context`, made once per airport).
struct Scene {
    Vocabulary vocabulary;           // what the grammar reads of the words (`grammar.vocabulary`)
    SeparationRules rules;
    std::vector<double> times_s;     // the judged times Δ, …, H, increasing
    double elevation_m = 0.0;        // the airport elevation E
    std::vector<RunwayFrame> runways;
    WordTargets words;               // as the vocabulary defines them (see `WordTargets`)

    // The other aircraft predicted at the judged times (`masks.separation.predict_partners`): the [J, K] and [J] fields
    // of `Partners` but the rules' (`required_m`, `heights_count`, `answered`, `wake_m`, `between`), which the row
    // fills.
    Partners predict(const PartnersNow& now) const;
    // Whether an aircraft at (e, n) on `track_deg` is established on candidate `runway`'s final.
    bool established(std::int64_t runway, double e_m, double n_m, double track_deg) const;
};

// `vocabulary.established.established_at` at one point, the runway in force being `final`'s (its numbers in the order
// `FinalField`) with the course `course_deg`: the track within the angle of the course, and inside the final's region
// or on the course outside it (`traffic_scene.final`). Python's stays the definition; the tests compare the two.
bool established_at(const double* final, double course_deg, const SeparationRules& rules, double e_m, double n_m,
                    double track_deg);

class RowJudge {
public:
    // `final` is the runway's final as the procedure masks read it (`FINAL_FIELD_COUNT` numbers, `Final.values`);
    // `times_s` the judged times Δ, …, H, increasing.
    RowJudge(SeparationRules rules, Own own, std::vector<double> final, std::vector<double> times_s, Partners partners,
             WordTargets words);
    // The judge of one row at `scene`'s airport: the words' targets resolved for `own` (module docstring of
    // `masks.separation`), `partners` predicted by `scene.predict` with their rules filled (none: nothing is judged),
    // the order of restriction (speed first when established now, out of a go-around).
    static RowJudge of(std::shared_ptr<const Scene> scene, const OwnRow& own, Partners partners);

    // ---- the masks of the row's columns (module docstring of `masks.separation`: the tiers and the later columns).
    // Each takes the words the other masks permit in its column (`permitted`, the column's `column_width` order) and
    // answers the words this mask permits, in the same order. `later_*`: the aircraft's other masks of a later column
    // (the lawful completions are sought among them, with the grammar); `runway_word` the row's runway word,
    // `height_m` the aircraft's height above E as the grammar reads it.
    // The heading column; chooses the row's tier.
    std::vector<std::uint8_t> heading_column(const bool* permitted, const bool* later_altitude,
                                             const bool* later_speed, std::int64_t runway_word, double height_m);
    std::vector<std::uint8_t> altitude_column(std::int64_t heading, const bool* permitted);
    std::vector<std::uint8_t> speed_column(std::int64_t heading, std::int64_t altitude, const bool* permitted);
    // The column's width (the words every column mask answers for).
    std::size_t width(int column) const;
    bool speed_first() const { return speed_first_; }
    int tier() const { return tier_; }
    // The row is held (established, out of a go-around, in a conflict): heading and height "unchanged", the
    // speed free (the tier "speed"). Chosen by the heading column.
    bool held() const { return held_; }
    // The partners the row judges: those that can come closer than a minimum the row answers for within the horizon,
    // or that the wake rule reads (`RowJudge::of`, the reach).
    std::size_t judged() const { return partners_.count; }

    // The commanded aircraft's predicted path under (heading, speed) at the judged times: east, north and track.
    struct Path {
        std::vector<double> e_m, n_m, track_deg;
    };
    Path path(std::int64_t heading, std::int64_t speed) const;

    // The go-around on the final (`masks.separation` module docstring, THE FINAL), for a judge made with the runway word
    // "unchanged": established on the final of its runway now, out of a go-around (the order speed first), and either
    // in a conflict closer to the threshold than the cutoff (the FAF or `rules.speed_control_m`, the closer to the
    // runway), or with no safe row: `heading_column` under the runway word "unchanged", with the later columns' masks
    // `later_*` under it and the height `height_m` above E, finds no tier (in a conflict: no lawful speed that saves
    // it). Runs the heading column's search, except for a conflict inside the cutoff.
    bool go_around_due(const bool* later_heading, const bool* later_altitude, const bool* later_speed,
                       double height_m);
    // Whether the row is lost. Words are word values (−1: unchanged).
    bool lost(std::int64_t heading, std::int64_t altitude, std::int64_t speed);
    // Whether the row is in a conflict: established on its final now, out of a go-around (the order speed first), and
    // the row with every word "unchanged" lost.
    bool conflict();
    // [H] for each heading of `headings`: some altitude of `altitudes` and some speed of `speeds` make the row not
    // lost. The speeds are tried in their order, each only for the headings not found safe yet; it stops when every
    // heading is.
    std::vector<std::uint8_t> some_safe(const std::vector<std::int64_t>& headings,
                                        const std::vector<std::int64_t>& altitudes,
                                        const std::vector<std::int64_t>& speeds);
    // [A] for each altitude of `altitudes`: some speed of `speeds` makes (heading, altitude, speed) not lost; the
    // speeds tried in their order, each only for the altitudes not found safe yet.
    std::vector<std::uint8_t> altitudes_safe(std::int64_t heading, const std::vector<std::int64_t>& altitudes,
                                             const std::vector<std::int64_t>& speeds);
    // [S] for each speed of `speeds`: (heading, altitude, speed) is not lost.
    std::vector<std::uint8_t> speeds_safe(std::int64_t heading, std::int64_t altitude,
                                          const std::vector<std::int64_t>& speeds);

private:
    // The lateral answer of one (heading, speed): lost whatever the heights, and the (k, j) bits where the heights
    // decide.
    struct Lateral {
        bool flat = false;
        std::vector<std::uint64_t> close;
    };

    const Lateral& lateral(std::int64_t heading, std::int64_t speed);
    // The speed words a later column's row may avoid the loss with: those of the heading column where the tier frees
    // the speed, else "unchanged".
    std::vector<std::int64_t> later_speeds() const;
    const std::vector<std::uint64_t>& vertical(std::int64_t altitude, std::int64_t speed);
    bool wake_lost(const std::vector<double>& along, const std::vector<std::uint8_t>& mine, std::size_t judged) const;
    // The first judged time the path is past the threshold, when the commanded aircraft is before it now and out of a
    // go-around; the number of judged times without one.
    std::size_t crossing(const std::vector<double>& along) const;
    // J14 and J15 (`Partners::over_lost`) at the judged time ``over`` (`crossing`; none at the number of times).
    bool over_lost(std::size_t over) const;

    SeparationRules rules_;
    Own own_;
    std::vector<double> final_;
    std::vector<double> times_s_;
    Partners partners_;
    WordTargets words_;
    std::size_t words_of_bits_;  // machine words in a set of K·J bits
    std::size_t speeds_;         // speed words + 1, the stride of the caches
    std::vector<std::optional<Lateral>> lateral_;                     // [headings + 1, speeds + 1]
    std::vector<std::optional<std::vector<std::uint64_t>>> vertical_;  // [altitudes + 1, speeds + 1]
    // the row's masks: the airport, the words in force as the grammar reads them, the order and the tier
    std::shared_ptr<const Scene> scene_;
    InForce grammar_;
    Reach reach_;  // the row's heights an altitude word may say (`OwnRow::reach_lower_m`, `reach_upper_m`)
    bool speed_first_ = false;
    int tier_ = TIER_NOT_ASKED;
    bool vertical_free_ = false, speed_free_ = false;
    bool held_ = false;
    bool any_partner_ = false;  // some other aircraft before the reach (none: nothing judged, no tier)
    std::vector<std::int64_t> heading_speeds_;  // the speed words the heading column's masks permitted
};

}  // namespace masks
