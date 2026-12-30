// The separation mask's prediction and judgement (header: `masks/separation/separation.hpp`).
//
// The rules are written in `vocabulary/masks/separation.py` (its module docstring); this file computes them: the
// prediction of the other aircraft (`Scene::predict`), the targets of the words for a row (`RowJudge::of`), the
// commanded aircraft's path as the exact integral of its velocity, piece by piece (`RowJudge::path`), the judgement of
// a row (`RowJudge::lost`) and the masks of the columns.
//
// C++ NOTES FOR THE READER
// - `std::size_t k` counts from 0.
// - A lambda `[&](double t) { ... }` is a small function written in place; `[&]` lets it read the variables around it.
// - `lateral_[i].emplace(...)` builds the value inside the optional in place; `*lateral_[i]` reads it.
// - `1ull << (i % 64)` is a 64-bit word with only bit (i % 64) set; `|=` sets that bit in a word.

#include "masks/separation/separation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "masks/primitives/course.hpp"
#include "masks/primitives/motion.hpp"
#include "masks/primitives/numeric.hpp"

namespace masks {

namespace {

std::size_t table_index(std::int64_t word, std::size_t size, const char* column) {
    // Word −1 ("unchanged") is index 0, word w is index w + 1.
    if (word < -1 || static_cast<std::size_t>(word + 1) >= size)
        throw std::out_of_range(std::string("a ") + column + " word out of the table: " + std::to_string(word));
    return static_cast<std::size_t>(word + 1);
}

}  // namespace

RowJudge::RowJudge(SeparationRules rules, Own own, std::vector<double> final, std::vector<double> times_s,
                   Partners partners, WordTargets words)
    : rules_(rules),
      own_(own),
      final_(std::move(final)),
      times_s_(std::move(times_s)),
      partners_(std::move(partners)),
      words_(std::move(words)),
      words_of_bits_((partners_.count * partners_.times + 63) / 64),
      speeds_(words_.speed_mps.size()),
      lateral_(words_.track_deg.size() * speeds_),
      vertical_(words_.level_m.size() * speeds_),
      any_partner_(partners_.count > 0) {}

// ---- `established_at` (`vocabulary/established.py`) at one point of the runway in force: the track within the angle
// of the course, and inside the final's region or on the course outside it (`traffic_scene.final`).
bool established_at(const double* f, double course_deg, const SeparationRules& rules, double e_m, double n_m,
                    double track_deg) {
    const bool lined = std::abs(wrap180(track_deg - course_deg)) <= rules.max_angle_deg;
    const CourseFrame p = course_frame(f, e_m, n_m);  // `relative_to_threshold`
    // `on_course_outside`: faf < before ≤ outer, |right| ≤ scale · the cone's half width (`course_halfwidth_m`)
    const bool outside = p.before_m > f[FAF_M] && p.before_m <= rules.outer_m &&
                         std::abs(p.right_m) <= rules.outside_scale * cone_half_width_m(f, p.before_m);
    return lined && (on_final(f, e_m, n_m).inside || outside);
}

// ---- `predict_partners`: the other aircraft over the judged times. Each holds its track and its vertical speed and
// moves toward its speed target at the constant rate (NaN target: its speed held); on its runway in force, its place on
// the approach clock and, out of a go-around, whether it is established; an aircraft still before its threshold leaves
// the scene once it crosses it (`present`), the time of the crossing marked (`crossed`).
Partners Scene::predict(const PartnersNow& now) const {
    const std::size_t count = now.count, times = times_s.size();
    Partners p;
    p.count = count;
    p.times = times;
    p.e_m.assign(count * times, 0.0);
    p.n_m.assign(count * times, 0.0);
    p.height_m.assign(count * times, 0.0);
    p.along_m.assign(count * times, NaN);
    p.established.assign(count * times, 0);
    p.present.assign(count * times, 1);
    p.crossed.assign(count * times, 0);
    p.threshold_m.assign(count, NaN);
    for (std::size_t j = 0; j < count; ++j) {
        const double speed0 = now.ground_speed_mps[j];
        const double target = std::isfinite(now.target_mps[j]) ? now.target_mps[j] : speed0;
        const double track = now.track_deg[j] * DEG;
        const std::int64_t r = now.runway[j];
        const RunwayFrame* frame = r >= 0 ? &runways.at(static_cast<std::size_t>(r)) : nullptr;
        if (frame) p.threshold_m[j] = frame->threshold_clock_m;
        // `relative_to_runway(...).before_threshold_m`
        auto before_at = [&](double e, double n) { return course_frame(frame->final.data(), e, n).before_m; };
        const bool leaves = frame && !now.go_around[j] && before_at(now.e_m[j], now.n_m[j]) > 0.0;
        bool present_before = true;
        for (std::size_t k = 0; k < times; ++k) {
            const std::size_t at = j * times + k;
            const double run = ramp_distance(times_s[k], speed0, target, now.accel_mps2[j]);
            p.e_m[at] = now.e_m[j] + run * std::sin(track);
            p.n_m[at] = now.n_m[j] + run * std::cos(track);
            p.height_m[at] = now.height_m[j] + now.vertical_mps[j] * times_s[k];
            if (!frame) continue;
            const double before = before_at(p.e_m[at], p.n_m[at]);
            p.along_m[at] = frame->threshold_clock_m - before;
            if (now.go_around[j]) continue;
            p.established[at] = established_at(frame->final.data(), frame->course_deg, rules, p.e_m[at], p.n_m[at],
                                               now.track_deg[j]);
            if (leaves) {
                p.present[at] = before > 0.0;
                p.crossed[at] = p.present[at] != present_before;
                present_before = p.present[at];
            }
        }
    }
    return p;
}

Partners Partners::take(const std::vector<std::size_t>& index) const {
    if (!required_m.empty() || !wake_m.empty() || !between.empty() || !timed.empty())
        throw std::logic_error("a prediction is taken before its rules are filled");
    Partners p;
    p.count = index.size();
    p.times = times;
    p.threshold_m.reserve(index.size());
    auto rows = [&](const auto& from, auto& to) {
        to.reserve(index.size() * times);
        for (const std::size_t j : index)
            to.insert(to.end(), from.begin() + static_cast<std::ptrdiff_t>(j * times),
                      from.begin() + static_cast<std::ptrdiff_t>((j + 1) * times));
    };
    for (const std::size_t j : index) {
        if (j >= count) throw std::out_of_range("aircraft " + std::to_string(j) + " of a prediction of " +
                                                std::to_string(count));
        p.threshold_m.push_back(threshold_m[j]);
    }
    rows(e_m, p.e_m);
    rows(n_m, p.n_m);
    rows(height_m, p.height_m);
    rows(along_m, p.along_m);
    rows(established, p.established);
    rows(present, p.present);
    rows(crossed, p.crossed);
    return p;
}

Partners Partners::kept(const std::vector<std::size_t>& index) const {
    if (required_m.size() != 8 * count || wake_m.size() != count || between.size() != count * count ||
        timed.size() != count || timed_required_m.size() != 2 * count * times || over_lost.size() != count * times)
        throw std::logic_error("partners are kept after their rules are filled");
    Partners p;
    p.count = index.size();
    p.times = times;
    auto rows = [&](const auto& from, auto& to, std::size_t width) {
        to.reserve(index.size() * width);
        for (const std::size_t j : index)
            to.insert(to.end(), from.begin() + static_cast<std::ptrdiff_t>(j * width),
                      from.begin() + static_cast<std::ptrdiff_t>((j + 1) * width));
    };
    rows(e_m, p.e_m, times);
    rows(n_m, p.n_m, times);
    rows(height_m, p.height_m, times);
    rows(along_m, p.along_m, times);
    rows(established, p.established, times);
    rows(present, p.present, times);
    rows(crossed, p.crossed, times);
    rows(threshold_m, p.threshold_m, 1);
    rows(wake_m, p.wake_m, 1);
    for (const std::size_t j : index)               // the leaders' rows and the partners' columns kept
        for (const std::size_t m : index) p.between.push_back(between[j * count + m]);
    rows(required_m, p.required_m, 8);
    rows(heights_count, p.heights_count, 8);
    rows(answered, p.answered, 8);
    rows(timed, p.timed, 1);
    rows(timed_required_m, p.timed_required_m, 2 * times);
    rows(timed_heights, p.timed_heights, 2 * times);
    rows(timed_answered, p.timed_answered, 2 * times);
    rows(timed_before, p.timed_before, 2 * times);
    rows(over_lost, p.over_lost, times);
    p.as_judged = as_judged;
    return p;
}

bool Scene::established(std::int64_t runway, double e_m, double n_m, double track_deg) const {
    const RunwayFrame& frame = runways.at(static_cast<std::size_t>(runway));
    return established_at(frame.final.data(), frame.course_deg, rules, e_m, n_m, track_deg);
}

// ---- one row's judge: the targets of the words for this aircraft. "Unchanged" (index 0) is the word in force; a
// heading class's track is the runway's course plus its angle; "unchanged" before the first row (no speed word in force
// yet: NaN; the first row says one, rule 1) is the present speed held.
RowJudge RowJudge::of(std::shared_ptr<const Scene> shared, const OwnRow& own, Partners partners) {
    const Scene& scene = *shared;
    const RunwayFrame& frame = scene.runways.at(static_cast<std::size_t>(own.runway));
    WordTargets words = scene.words;
    auto in_force = [](std::vector<double>& table, std::int64_t word, const char* column) {
        table[0] = table.at(table_index(word, table.size(), column));
    };
    for (double& track : words.track_deg) track = remainder_like_numpy(frame.course_deg + track, 360.0);
    in_force(words.track_deg, own.heading, "heading");
    // Under air a heading class is a compass heading (the same numbers) and a speed word an indicated airspeed: flown
    // as the true airspeed at the present height (`OwnAir::tas_per_ias`).
    if (own.air)
        for (std::size_t i = 1; i < words.speed_mps.size(); ++i) words.speed_mps[i] *= own.air->tas_per_ias;
    in_force(words.speed_mps, own.speed, "speed");
    // the velocity the words are flown from: the ground velocity, or under air the air velocity (the ground velocity
    // less the wind)
    const double track0 = own.track_deg * DEG;
    const double air_e = own.ground_speed_mps * std::sin(track0) - (own.air ? own.air->wind_e_mps : 0.0);
    const double air_n = own.ground_speed_mps * std::cos(track0) - (own.air ? own.air->wind_n_mps : 0.0);
    const double flown_mps = own.air ? std::hypot(air_e, air_n) : own.ground_speed_mps;
    for (double& speed : words.speed_mps)
        if (!std::isfinite(speed)) speed = flown_mps;
    in_force(words.level_m, own.altitude, "altitude");
    // The largest turn rate at the present speed (the ground speed; under air the true airspeed): the bank's limit,
    // g tan(phi_max) / V, where there is one.
    const double turn_rate = own.bank_turn_deg_m_s2 > 0.0
                                 ? minimum(own.turn_rate_deg_s, own.bank_turn_deg_m_s2 / flown_mps)
                                 : own.turn_rate_deg_s;
    Own o{own.e_m,           own.n_m,         own.height_m,           own.track_deg,
          own.ground_speed_mps, own.accel_mps2, turn_rate, scene.elevation_m,
          frame.course_deg,  frame.threshold_clock_m, own.go_around};
    if (own.air) {
        o.air = true;
        o.airspeed_mps = flown_mps;
        o.wind_e_mps = own.air->wind_e_mps;
        o.wind_n_mps = own.air->wind_n_mps;
        o.heading_deg = std::atan2(air_e, air_n) / DEG;   // the direction of the air velocity
    }
    // The reach: under any words the aircraft is at most v_max · t from where it is now at
    // time t (its ground speed never passes the larger of the present one and the words' targets). A partner that,
    // at every judged time it is present, is at least its largest answered minimum plus that distance (and 1 m)
    // away can lose no separation the row answers for under any words: it is left out. A partner the wake rule reads
    // (a wake minimum behind it, or one that can stand between) is kept. The masks are the same; the work less.
    const bool any_partner = partners.count > 0;
    // (under air: the larger of the present true airspeed and the targets, plus the wind's speed — the ground speed
    // never passes it)
    double fastest = flown_mps;
    for (const double speed : words.speed_mps) fastest = maximum(fastest, speed);
    if (own.air) fastest += std::hypot(o.wind_e_mps, o.wind_n_mps);
    std::vector<std::size_t> near;
    const std::size_t times = partners.times, count = partners.count;
    for (std::size_t j = 0; j < count; ++j) {
        double required = -1.0;
        for (std::size_t r = 0; r < 8; ++r)
            if (partners.answered[j * 8 + r]) required = maximum(required, partners.required_m[j * 8 + r]);
        // a leader with a wake minimum, a partner that can stand between such a leader and the commanded aircraft, and a
        // departure (its rules by time: a minimum on the commanded aircraft's place, the threshold rules) are kept
        bool keep = partners.timed[j] || !std::isnan(partners.wake_m[j]) || !std::isfinite(required);
        for (std::size_t l = 0; !keep && l < count; ++l)
            keep = !std::isnan(partners.wake_m[l]) && partners.between[l * count + j];
        for (std::size_t k = 0; !keep && required >= 0.0 && k < times; ++k) {
            const std::size_t at = j * times + k;
            if (!partners.present[at]) continue;
            const double distance = std::hypot(partners.e_m[at] - own.e_m, partners.n_m[at] - own.n_m);
            keep = !(distance >= required + fastest * scene.times_s[k] + 1.0);
        }
        if (keep) near.push_back(j);
    }
    RowJudge judge(scene.rules, o, frame.final, scene.times_s,
                   near.size() == partners.count ? std::move(partners) : partners.kept(near), std::move(words));
    judge.any_partner_ = any_partner;
    judge.grammar_ = InForce{false, own.in_force_runway, own.in_force_go_around, own.heading, own.altitude,
                             own.speed, own.heading_runway};
    judge.reach_ = Reach{own.reach_lower_m, own.reach_upper_m, own.reach_angle_lowest_deg, own.reach_angle_steepest_deg};
    // the order of restriction: speed first for an aircraft established on its final now, out of a go-around
    judge.speed_first_ = !own.go_around && scene.established(own.runway, own.e_m, own.n_m, own.track_deg);
    judge.scene_ = std::move(shared);
    return judge;
}

// ---- the commanded aircraft's path under (heading, speed) (module docstring of `masks.separation`, THE PREDICTION).
//
// The track turns from track₀ toward the word's, the shorter way, at the largest turn rate ω, and is held once there:
//   track(t) = track₀ + side · min(ω t, |turn|),  turn = wrap180(target − track₀), side = sign(turn).
// The ground speed moves from v₀ toward the word's at the constant rate a, and is held once there:
//   v(t) = v₀ + c t before t_ramp = |target − v₀| / a (c = sign(target − v₀) · a), then target.
// The position is the integral of the velocity (v sin θ, v cos θ), east and north, θ the track in radians. The turn
// ends at t_turn = |turn| / ω and the change of speed at t_ramp: between these times, and the judged times, every piece
// has a speed v + q u and a track θ + b u linear in the time u from the piece's start (q = c or 0, b = side · ω or 0),
// whose integral over a piece of length L has a closed form (integration by parts):
//   b ≠ 0:  ∫ (v + q u) sin(θ + b u) du = −[(v + qL) cos θ₁ − v cos θ] / b + q (sin θ₁ − sin θ) / b²
//           ∫ (v + q u) cos(θ + b u) du =  [(v + qL) sin θ₁ − v sin θ] / b + q (cos θ₁ − cos θ) / b²,  θ₁ = θ + bL
//   b = 0:  sin θ · (vL + qL²/2) and cos θ · (vL + qL²/2).
// b is 0 or ±ω (a few °/s: the turn rate, or the bank's at the speed), never small, so the division by b² loses nothing.
// Under an air-referenced vocabulary (`Own::air`) the same integral is the air's: the heading turns from heading₀ and
// the true airspeed moves from its present value, and the wind, held over the horizon, adds (w_e t, w_n t); the track
// at t is the ground velocity's direction.
RowJudge::Path RowJudge::path(std::int64_t heading, std::int64_t speed) const {
    const std::size_t h = table_index(heading, words_.track_deg.size(), "heading");
    const std::size_t s = table_index(speed, speeds_, "speed");
    const double rate = own_.turn_rate_deg_s;
    const double direction0 = own_.air ? own_.heading_deg : own_.track_deg;
    const double turn = wrap180(words_.track_deg[h] - direction0);
    const double side = sign(turn), size = std::abs(turn);
    const double turn_end_s = size / rate;
    const double target = words_.speed_mps[s], accel = own_.accel_mps2;
    const double speed0 = own_.air ? own_.airspeed_mps : own_.ground_speed_mps;
    const double ramp_end_s = std::abs(target - speed0) / accel;
    const double change = sign(target - speed0) * accel;
    auto track_at = [&](double t) { return direction0 + side * minimum(rate * t, size); };
    auto speed_at = [&](double t) { return t < ramp_end_s ? speed0 + change * t : target; };

    // Move the position from `from` to `to`, two times between which neither the turn nor the change of speed ends.
    double e = own_.e_m, n = own_.n_m;
    auto advance = [&](double from, double to) {
        const double length = to - from;
        if (!(length > 0.0)) return;
        const double v = speed_at(from), q = from < ramp_end_s ? change : 0.0;
        const double theta = track_at(from) * DEG, b = from < turn_end_s ? side * rate * DEG : 0.0;
        if (b == 0.0) {
            const double run = v * length + 0.5 * q * length * length;
            e += std::sin(theta) * run;
            n += std::cos(theta) * run;
        } else {
            const double theta1 = theta + b * length, v1 = v + q * length;
            e += -(v1 * std::cos(theta1) - v * std::cos(theta)) / b + q * (std::sin(theta1) - std::sin(theta)) / (b * b);
            n += (v1 * std::sin(theta1) - v * std::sin(theta)) / b + q * (std::cos(theta1) - std::cos(theta)) / (b * b);
        }
    };

    const double first = minimum(turn_end_s, ramp_end_s), second = maximum(turn_end_s, ramp_end_s);
    const double breaks[2] = {first, second};
    std::size_t next = 0;
    double at = 0.0;
    Path out;
    const std::size_t times = times_s_.size();
    out.e_m.resize(times);
    out.n_m.resize(times);
    out.track_deg.resize(times);
    for (std::size_t k = 0; k < times; ++k) {
        const double t = times_s_[k];
        for (; next < 2 && breaks[next] < t; ++next) {   // the ends of the turn and of the change before t
            if (breaks[next] > at) {
                advance(at, breaks[next]);
                at = breaks[next];
            }
        }
        advance(at, t);
        at = t;
        out.e_m[k] = e + own_.wind_e_mps * t;   // the wind is 0 under ground
        out.n_m[k] = n + own_.wind_n_mps * t;
        if (own_.air) {
            const double theta = track_at(t) * DEG, v = speed_at(t);
            out.track_deg[k] = std::atan2(v * std::sin(theta) + own_.wind_e_mps, v * std::cos(theta) + own_.wind_n_mps) / DEG;
        } else {
            out.track_deg[k] = track_at(t);
        }
    }
    return out;
}

// ---- `RowCheck._judge_lateral` for one (heading, speed): the commanded aircraft's path, then each partner at each
// judged time.
const RowJudge::Lateral& RowJudge::lateral(std::int64_t heading, std::int64_t speed) {
    const std::size_t h = table_index(heading, words_.track_deg.size(), "heading");
    const std::size_t s = table_index(speed, speeds_, "speed");
    std::optional<Lateral>& slot = lateral_[h * speeds_ + s];
    if (slot.has_value()) return *slot;
    if (partners_.count == 0) {            // every partner beyond the reach: nothing lost, no path needed
        slot.emplace(Lateral{});
        return *slot;
    }

    // At each judged time: the position, on the approach clock, and established.
    const Path way = path(heading, speed);
    const std::vector<double>& e = way.e_m;
    const std::vector<double>& n = way.n_m;
    const std::size_t times = times_s_.size(), count = partners_.count;
    std::vector<double> along(times);
    std::vector<std::uint8_t> mine(times);
    const double* f = final_.data();
    for (std::size_t k = 0; k < times; ++k) {
        along[k] = own_.threshold_clock_m - course_frame(f, e[k], n[k]).before_m;
        mine[k] = !own_.go_around && established_at(f, own_.course_deg, rules_, e[k], n[k], way.track_deg[k]);
    }

    // Each partner at each time: which rule binds — of its eight cases (own established, its established, own ahead;
    // a NaN position on the clock is not ahead), or a departure's by the time and own established — whether the pair
    // is closer than that rule's minimum (or, on M3, the commanded aircraft closer to its threshold) and answered for,
    // and whether the heights count there.
    // Under rule 104 only the times before the commanded aircraft's crossing (`Partners::as_judged`).
    const std::size_t over = crossing(along), judged = partners_.as_judged ? over : times;
    Lateral answer;
    answer.close.assign(words_of_bits_, 0);
    for (std::size_t k = 0; k < judged; ++k) {
        for (std::size_t j = 0; j < count; ++j) {
            const std::size_t at = j * times + k;
            if (!partners_.present[at]) continue;
            double required;
            bool heights;
            if (partners_.timed[j]) {
                const std::size_t rule = 2 * at + mine[k];
                if (!partners_.timed_answered[rule]) continue;
                required = partners_.timed_required_m[rule];
                if (partners_.timed_before[rule]) {         // M3: the commanded aircraft's distance before its threshold
                    if (own_.threshold_clock_m - along[k] < required) answer.flat = true;
                    continue;
                }
                heights = partners_.timed_heights[rule];
            } else {
                const std::size_t index = 4 * mine[k] + 2 * partners_.established[at] +
                                          (along[k] >= partners_.along_m[at]);
                const std::size_t rule = j * 8 + index;
                if (!partners_.answered[rule]) continue;
                required = partners_.required_m[rule];
                heights = partners_.heights_count[rule];
            }
            const double distance = std::hypot(partners_.e_m[at] - e[k], partners_.n_m[at] - n[k]);
            if (!(distance < required)) continue;
            if (heights) {
                const std::size_t bit = k * count + j;  // time major, as the vertical answer
                answer.close[bit / 64] |= 1ull << (bit % 64);
            } else {
                answer.flat = true;
            }
        }
    }
    answer.flat = answer.flat || wake_lost(along, mine, judged) || over_lost(over);
    slot.emplace(std::move(answer));
    return *slot;
}

// ---- The commanded aircraft's crossing: the first judged time its path is past its threshold (before it now, out of a
// go-around), the number of times without one.
std::size_t RowJudge::crossing(const std::vector<double>& along) const {
    const std::size_t times = partners_.times;
    if (own_.go_around || !(course_frame(final_.data(), own_.e_m, own_.n_m).before_m > 0.0)) return times;
    for (std::size_t k = 0; k < times; ++k)
        if (!(own_.threshold_clock_m - along[k] > 0.0)) return k;
    return times;
}

// ---- J14, J15 (`Partners::over_lost`): at the crossing ``over``, against each departure present then.
bool RowJudge::over_lost(std::size_t over) const {
    const std::size_t times = partners_.times, count = partners_.count;
    if (over >= times) return false;
    for (std::size_t j = 0; j < count; ++j)
        if (partners_.timed[j] && partners_.present[j * times + over] && partners_.over_lost[j * times + over])
            return true;
    return false;
}

// ---- J13 (`RowCheck._wake_lost`): at the first time after a partner crosses its threshold, the commanded aircraft,
// established on a runway separated as one with the partner's and with no established partner between (one on a
// runway separated as one with the LEADER's, judge_rules.md §2.1), is closer than the wake minimum behind that
// threshold on the approach clock.
bool RowJudge::wake_lost(const std::vector<double>& along, const std::vector<std::uint8_t>& mine,
                         std::size_t judged) const {
    const std::size_t times = partners_.times, count = partners_.count;
    for (std::size_t j = 0; j < count; ++j) {
        if (std::isnan(partners_.wake_m[j])) continue;   // no wake minimum behind it for this aircraft
        const double threshold = partners_.threshold_m[j];
        for (std::size_t k = 0; k < judged; ++k) {
            if (!partners_.crossed[j * times + k]) continue;
            bool short_ = mine[k] && along[k] < threshold && threshold - along[k] < partners_.wake_m[j];
            for (std::size_t m = 0; short_ && m < count; ++m) {
                const std::size_t at = m * times + k;
                if (m != j && partners_.present[at] && partners_.established[at] && partners_.between[j * count + m] &&
                    partners_.along_m[at] < threshold && along[k] < partners_.along_m[at])
                    short_ = false;                            // a partner between: not the next behind
            }
            if (short_) return true;
        }
    }
    return false;
}

// ---- `RowCheck._judge_vertical` for one (altitude, speed): the height at each judged time, closer than the vertical
// minimum to each partner. The level is reached at the first judged time (one step: the executor reaches an altitude
// target one step after it is said) and held.
const std::vector<std::uint64_t>& RowJudge::vertical(std::int64_t altitude, std::int64_t speed) {
    const std::size_t a = table_index(altitude, words_.level_m.size(), "altitude");
    const std::size_t s = table_index(speed, speeds_, "speed");
    std::optional<std::vector<std::uint64_t>>& slot = vertical_[a * speeds_ + s];
    if (slot.has_value()) return *slot;

    const double level = words_.level_m[a];
    const std::size_t times = times_s_.size(), count = partners_.count;
    std::vector<std::uint64_t> close(words_of_bits_, 0);
    for (std::size_t k = 0; k < times; ++k) {
        const double z = level;
        const double height = z + own_.elevation_m;
        for (std::size_t j = 0; j < count; ++j) {
            if (std::abs(height - partners_.height_m[j * times + k]) < rules_.vertical_min_m) {
                const std::size_t bit = k * count + j;
                close[bit / 64] |= 1ull << (bit % 64);
            }
        }
    }
    slot.emplace(std::move(close));
    return *slot;
}

// ---- the questions
bool RowJudge::conflict() {
    return speed_first_ && lost(UNCHANGED, UNCHANGED, UNCHANGED);
}

bool RowJudge::go_around_due(const bool* later_heading, const bool* later_altitude, const bool* later_speed,
                             double height_m) {
    if (!speed_first_) return false;
    const double* f = final_.data();
    const double before = course_frame(f, own_.e_m, own_.n_m).before_m;  // `relative_to_runway(...).before_threshold_m`
    // 7110.65BB 5-7-1 b4: "the final approach fix … or a point 5 miles from the runway, whichever is closer"
    const double cutoff = std::min(f[FAF_M], rules_.speed_control_m);
    if (before < cutoff && conflict()) return true;
    // Due wherever the heading column's search under the runway word "unchanged" finds no safe row: in a conflict
    // outside the cutoff no lawful speed that saves it (no hold possible), else no tier of the order speed first. The
    // search is run again at the heading column (the same answer).
    heading_column(later_heading, later_altitude, later_speed, UNCHANGED, height_m);
    return tier_ == TIER_NONE;
}

bool RowJudge::lost(std::int64_t heading, std::int64_t altitude, std::int64_t speed) {
    const Lateral& side = lateral(heading, speed);
    if (side.flat) return true;
    const std::vector<std::uint64_t>& up = vertical(altitude, speed);
    for (std::size_t w = 0; w < words_of_bits_; ++w)
        if (side.close[w] & up[w]) return true;
    return false;
}

std::vector<std::uint8_t> RowJudge::some_safe(const std::vector<std::int64_t>& headings,
                                              const std::vector<std::int64_t>& altitudes,
                                              const std::vector<std::int64_t>& speeds) {
    std::vector<std::uint8_t> safe(headings.size(), 0);
    std::size_t open = headings.size();
    for (std::size_t s = 0; s < speeds.size() && open > 0; ++s) {
        for (std::size_t h = 0; h < headings.size(); ++h) {
            if (safe[h]) continue;
            for (const std::int64_t altitude : altitudes) {
                if (!lost(headings[h], altitude, speeds[s])) {
                    safe[h] = 1;
                    --open;
                    break;
                }
            }
        }
    }
    return safe;
}

std::vector<std::uint8_t> RowJudge::altitudes_safe(std::int64_t heading, const std::vector<std::int64_t>& altitudes,
                                                   const std::vector<std::int64_t>& speeds) {
    std::vector<std::uint8_t> safe(altitudes.size(), 0);
    std::size_t open = altitudes.size();
    for (std::size_t s = 0; s < speeds.size() && open > 0; ++s) {
        for (std::size_t p = 0; p < altitudes.size(); ++p) {
            if (safe[p]) continue;
            if (!lost(heading, altitudes[p], speeds[s])) {
                safe[p] = 1;
                --open;
            }
        }
    }
    return safe;
}

std::vector<std::uint8_t> RowJudge::speeds_safe(std::int64_t heading, std::int64_t altitude,
                                                const std::vector<std::int64_t>& speeds) {
    std::vector<std::uint8_t> safe(speeds.size(), 0);
    for (std::size_t s = 0; s < speeds.size(); ++s) safe[s] = !lost(heading, altitude, speeds[s]);
    return safe;
}

}  // namespace masks

namespace masks {

// ---- the masks of the row's columns (`masks.separation` module docstring: THE TIERS and the later columns)

std::size_t RowJudge::width(int column) const {
    return static_cast<std::size_t>(
        column_width(scene_->vocabulary, column, static_cast<std::int64_t>(scene_->runways.size())));
}

std::vector<std::int64_t> RowJudge::later_speeds() const {
    return speed_free_ ? heading_speeds_ : std::vector<std::int64_t>{UNCHANGED};
}

std::vector<std::uint8_t> RowJudge::heading_column(const bool* permitted, const bool* later_altitude,
                                                   const bool* later_speed, std::int64_t runway_word, double height_m) {
    const std::size_t headings = width(HEADING);
    std::vector<std::uint8_t> out(headings, 1);
    held_ = false;
    // nothing judged without other aircraft, and in a go-around under the missed approach altitude (rule 14
    // holds the heading; the speed is not managed)
    if (!any_partner_ || (own_.go_around && under_level(scene_->vocabulary, final_[MISSED_M], height_m))) {
        tier_ = TIER_NOT_JUDGED;
        return out;
    }
    // The speed words the other masks permit, in the order a search tries them: "unchanged" first, then the slowest
    // (the column's order).
    heading_speeds_.clear();
    for (std::size_t j = 0; j < width(SPEED); ++j)
        if (later_speed[j]) heading_speeds_.push_back(column_word(SPEED, static_cast<std::int64_t>(j)));
    // The altitude words the grammar (within the row's reach) and the other masks permit after the runway word
    // ("unchanged" stands for the heading word: rule 7's heading part reads no other column, and the speaker's grammar
    // mask refuses the heading in force).
    const std::int64_t candidates = static_cast<std::int64_t>(scene_->runways.size());
    const std::uint8_t first = 0, go_around = grammar_.go_around ? 1 : 0;
    const InForceBatch in_force{reinterpret_cast<const bool*>(&first), &grammar_.runway,
                                reinterpret_cast<const bool*>(&go_around), &grammar_.heading, &grammar_.altitude,
                                &grammar_.speed, &grammar_.heading_runway, 1};
    const std::int64_t said[2] = {runway_word, UNCHANGED};
    ColumnMasks later;
    later[SPEED] = Matrix<const bool>{later_speed, 1, width(SPEED)};
    const BoolMatrix lawful = column_mask(scene_->vocabulary, in_force, Matrix<const std::int64_t>{said, 1, 2},
                                          ALTITUDE,
                                          ReachBatch{&reach_.lower, &reach_.upper, &reach_.angle_lowest,
                                                     &reach_.angle_steepest},
                                          &candidates, later);
    std::vector<std::int64_t> altitudes;
    for (std::size_t j = 0; j < width(ALTITUDE); ++j)
        if (lawful(0, j) && later_altitude[j]) altitudes.push_back(column_word(ALTITUDE, static_cast<std::int64_t>(j)));

    std::vector<std::int64_t> asked, unchanged_altitudes, unchanged_speeds;
    for (std::size_t j = 0; j < headings; ++j)
        if (permitted[j]) asked.push_back(column_word(HEADING, static_cast<std::int64_t>(j)));
    for (const std::int64_t a : altitudes)
        if (a == UNCHANGED) unchanged_altitudes.push_back(UNCHANGED);
    for (std::int64_t s : heading_speeds_)
        if (s == UNCHANGED) unchanged_speeds.push_back(s);
    if (conflict()) {
        // held — only the heading "unchanged", where some speed keeps the row of "unchanged" others (lawful)
        // from being lost; the tier "speed". No such speed: no tier (nothing masked).
        const bool safe = permitted[0] && !unchanged_altitudes.empty() &&
                          some_safe({UNCHANGED}, unchanged_altitudes, heading_speeds_)[0];
        std::fill(out.begin(), out.end(), 0);
        if (!safe) {
            tier_ = TIER_NONE;
            vertical_free_ = speed_free_ = false;
            std::fill(out.begin(), out.end(), 1);
            return out;
        }
        out[0] = 1;
        tier_ = 1;
        held_ = true;
        vertical_free_ = false;
        speed_free_ = true;
        return out;
    }
    // Tier k frees the first k groups of the order; freeing the heading too frees nothing more (it is free anyway).
    // The groups by their freedom (vertical, speed): heading first (F,F), (T,F), (T,T); speed first (F,T), (T,T).
    const bool frees[2][3][2] = {{{false, false}, {true, false}, {true, true}},
                                 {{false, true}, {true, true}, {true, true}}};
    bool tried[2][2] = {{false, false}, {false, false}};
    for (int k = 0; k < 3; ++k) {
        const bool vertical = frees[speed_first_][k][0], speed = frees[speed_first_][k][1];
        if (tried[vertical][speed]) continue;
        tried[vertical][speed] = true;
        const std::vector<std::uint8_t> safe =
            some_safe(asked, vertical ? altitudes : unchanged_altitudes, speed ? heading_speeds_ : unchanged_speeds);
        bool any = false;
        for (std::uint8_t s : safe) any = any || s;
        if (!any) continue;
        tier_ = k + 1;
        vertical_free_ = vertical;
        speed_free_ = speed;
        std::size_t i = 0;
        for (std::size_t j = 0; j < headings; ++j) out[j] = permitted[j] ? safe[i++] : 0;
        return out;
    }
    tier_ = TIER_NONE;
    vertical_free_ = speed_free_ = false;
    return out;
}

// A column's mask that permits only "unchanged" (place 0).
static std::vector<std::uint8_t> only_unchanged(std::size_t width) {
    std::vector<std::uint8_t> out(width, 0);
    out[0] = 1;
    return out;
}

// Raises unless the heading column chose the tier; true when the later columns mask nothing (no tier, or no judge).
static bool masks_nothing(int tier) {
    if (tier == TIER_NOT_ASKED) throw std::logic_error("a later column masked before the heading column");
    return tier == TIER_NONE || tier == TIER_NOT_JUDGED;
}

std::vector<std::uint8_t> RowJudge::altitude_column(std::int64_t heading, const bool* permitted) {
    const std::size_t altitudes = width(ALTITUDE);
    if (masks_nothing(tier_)) return std::vector<std::uint8_t>(altitudes, 1);
    if (held_) return only_unchanged(altitudes);   // the heading column found "unchanged" lawful and safe
    // An altitude word is permitted when it (and, where the tier frees it, some speed) keeps the row from being lost;
    // `permitted` holds the grammar's and the other masks' answer.
    std::vector<std::int64_t> asked;
    for (std::size_t j = 0; j < altitudes; ++j)
        if (permitted[j]) asked.push_back(column_word(ALTITUDE, static_cast<std::int64_t>(j)));
    const std::vector<std::uint8_t> safe = altitudes_safe(heading, asked, later_speeds());
    std::vector<std::uint8_t> out(altitudes, 0);
    for (std::size_t p = 0; p < safe.size(); ++p)
        if (safe[p]) out[static_cast<std::size_t>(asked[p] + 1)] = 1;
    return out;
}

std::vector<std::uint8_t> RowJudge::speed_column(std::int64_t heading, std::int64_t altitude, const bool* permitted) {
    const std::size_t speeds = width(SPEED);
    if (masks_nothing(tier_)) return std::vector<std::uint8_t>(speeds, 1);
    std::vector<std::int64_t> asked;
    for (std::size_t j = 0; j < speeds; ++j)
        if (permitted[j]) asked.push_back(column_word(SPEED, static_cast<std::int64_t>(j)));
    const std::vector<std::uint8_t> safe = speeds_safe(heading, altitude, asked);
    std::vector<std::uint8_t> out(speeds, 0);
    for (std::size_t s = 0; s < safe.size(); ++s) out[static_cast<std::size_t>(asked[s] + 1)] = safe[s];
    return out;
}

}  // namespace masks
