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
      angles_(words_.slope.size()),
      lateral_(words_.track_deg.size() * speeds_),
      vertical_(words_.level_m.size() * angles_ * speeds_),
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
            const double run = ramp_distance(times_s[k], speed0, target, accel_mps2);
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
    if (!required_m.empty() || !wake_m.empty() || !between.empty())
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
    if (required_m.size() != 8 * count || wake_m.size() != count || between.size() != count)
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
    rows(between, p.between, 1);
    rows(required_m, p.required_m, 8);
    rows(heights_count, p.heights_count, 8);
    rows(answered, p.answered, 8);
    return p;
}

bool Scene::established(std::int64_t runway, double e_m, double n_m, double track_deg) const {
    const RunwayFrame& frame = runways.at(static_cast<std::size_t>(runway));
    return established_at(frame.final.data(), frame.course_deg, rules, e_m, n_m, track_deg);
}

// ---- one row's judge: the targets of the words for this aircraft. "Unchanged" (index 0) is the word in force; a
// heading class's track is the runway's course plus its angle; a speed without a target (NaN: "unspecified" without a
// published speed) is the present ground speed held.
RowJudge RowJudge::of(std::shared_ptr<const Scene> shared, const OwnRow& own, Partners partners) {
    const Scene& scene = *shared;
    const RunwayFrame& frame = scene.runways.at(static_cast<std::size_t>(own.runway));
    WordTargets words = scene.words;
    auto in_force = [](std::vector<double>& table, std::int64_t word, const char* column) {
        table[0] = table.at(table_index(word, table.size(), column));
    };
    for (double& track : words.track_deg) track = remainder_like_numpy(frame.course_deg + track, 360.0);
    in_force(words.track_deg, own.heading, "heading");
    words.speed_mps.at(table_index(scene.speed_unspecified, words.speed_mps.size(), "speed")) = own.unspecified_mps;
    in_force(words.speed_mps, own.speed, "speed");
    for (double& speed : words.speed_mps)
        if (!std::isfinite(speed)) speed = own.ground_speed_mps;
    in_force(words.level_m, own.altitude, "altitude");
    in_force(words.slope, own.angle, "angle");
    const Own o{own.e_m,           own.n_m,         own.height_m,           own.track_deg,
                own.ground_speed_mps, scene.accel_mps2, scene.turn_rate_deg_s, scene.elevation_m,
                frame.course_deg,  frame.threshold_clock_m, own.go_around};
    // The reach: under any words the aircraft is at most v_max · t from where it is now at
    // time t (its ground speed never passes the larger of the present one and the words' targets). A partner that,
    // at every judged time it is present, is at least its largest answered minimum plus that distance (and 1 m)
    // away can lose no separation the row answers for under any words: it is left out. A partner the wake rule reads
    // (a wake minimum behind it, or one that can stand between) is kept. The masks are the same; the work less.
    const bool any_partner = partners.count > 0;
    double fastest = own.ground_speed_mps;
    for (const double speed : words.speed_mps) fastest = maximum(fastest, speed);
    std::vector<std::size_t> near;
    const std::size_t times = partners.times;
    for (std::size_t j = 0; j < partners.count; ++j) {
        double required = -1.0;
        for (std::size_t r = 0; r < 8; ++r)
            if (partners.answered[j * 8 + r]) required = maximum(required, partners.required_m[j * 8 + r]);
        bool keep = partners.between[j] || !std::isnan(partners.wake_m[j]) || !std::isfinite(required);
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
    judge.grammar_ = InForce{false, own.in_force_runway, own.in_force_go_around, own.altitude, own.angle};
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
// b is 0 or ±ω (3.5°/s for the formal spec), never small, so the division by b² loses nothing.
RowJudge::Path RowJudge::path(std::int64_t heading, std::int64_t speed) const {
    const std::size_t h = table_index(heading, words_.track_deg.size(), "heading");
    const std::size_t s = table_index(speed, speeds_, "speed");
    const double rate = own_.turn_rate_deg_s;
    const double turn = wrap180(words_.track_deg[h] - own_.track_deg);
    const double side = sign(turn), size = std::abs(turn);
    const double turn_end_s = size / rate;
    const double target = words_.speed_mps[s], speed0 = own_.ground_speed_mps, accel = own_.accel_mps2;
    const double ramp_end_s = std::abs(target - speed0) / accel;
    const double change = sign(target - speed0) * accel;
    auto track_at = [&](double t) { return own_.track_deg + side * minimum(rate * t, size); };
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
        out.e_m[k] = e;
        out.n_m[k] = n;
        out.track_deg[k] = track_at(t);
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

    // Each partner at each time: which of its eight rules binds (own established, its established, own ahead; a NaN
    // position on the clock is not ahead), whether the pair is closer than that rule's minimum and answered for, and
    // whether the heights count there.
    Lateral answer;
    answer.close.assign(words_of_bits_, 0);
    for (std::size_t k = 0; k < times; ++k) {
        for (std::size_t j = 0; j < count; ++j) {
            const std::size_t at = j * times + k;
            if (!partners_.present[at]) continue;
            const std::size_t index = 4 * mine[k] + 2 * partners_.established[at] + (along[k] >= partners_.along_m[at]);
            const std::size_t rule = j * 8 + index;
            if (!partners_.answered[rule]) continue;
            const double distance = std::hypot(partners_.e_m[at] - e[k], partners_.n_m[at] - n[k]);
            if (!(distance < partners_.required_m[rule])) continue;
            if (partners_.heights_count[rule]) {
                const std::size_t bit = k * count + j;  // time major, as the vertical answer
                answer.close[bit / 64] |= 1ull << (bit % 64);
            } else {
                answer.flat = true;
            }
        }
    }
    answer.flat = answer.flat || wake_lost(along, mine);
    slot.emplace(std::move(answer));
    return *slot;
}

// ---- `RowCheck._wake_lost`: at the first time after a partner crosses its threshold, the commanded aircraft,
// established on a runway separated as one and with no established partner between, is closer than the wake minimum
// behind that threshold on the approach clock.
bool RowJudge::wake_lost(const std::vector<double>& along, const std::vector<std::uint8_t>& mine) const {
    const std::size_t times = partners_.times, count = partners_.count;
    for (std::size_t j = 0; j < count; ++j) {
        if (std::isnan(partners_.wake_m[j])) continue;   // no wake minimum behind it for this aircraft
        const double threshold = partners_.threshold_m[j];
        for (std::size_t k = 0; k < times; ++k) {
            if (!partners_.crossed[j * times + k]) continue;
            bool short_ = mine[k] && along[k] < threshold && threshold - along[k] < partners_.wake_m[j];
            for (std::size_t m = 0; short_ && m < count; ++m) {
                const std::size_t at = m * times + k;
                if (m != j && partners_.present[at] && partners_.established[at] && partners_.between[m] &&
                    partners_.along_m[at] < threshold && along[k] < partners_.along_m[at])
                    short_ = false;                            // a partner between: not the next behind
            }
            if (short_) return true;
        }
    }
    return false;
}

// ---- `RowCheck._judge_vertical` for one (altitude, angle, speed): the height at each judged time, closer than the
// vertical minimum to each partner.
const std::vector<std::uint64_t>& RowJudge::vertical(std::int64_t altitude, std::int64_t angle, std::int64_t speed) {
    const std::size_t a = table_index(altitude, words_.level_m.size(), "altitude");
    const std::size_t f = table_index(angle, angles_, "angle");
    const std::size_t s = table_index(speed, speeds_, "speed");
    std::optional<std::vector<std::uint64_t>>& slot = vertical_[(a * angles_ + f) * speeds_ + s];
    if (slot.has_value()) return *slot;

    const double level = words_.level_m[a], slope = words_.slope[f];
    const double target = words_.speed_mps[s], speed0 = own_.ground_speed_mps, accel = own_.accel_mps2;
    const double z0 = own_.height_m - own_.elevation_m;
    const std::size_t times = times_s_.size(), count = partners_.count;
    std::vector<std::uint64_t> close(words_of_bits_, 0);
    for (std::size_t k = 0; k < times; ++k) {
        const double run = ramp_distance(times_s_[k], speed0, target, accel);
        // Down (or up) the angle until the level; no level-off: the angle only; the level angle: z0.
        const double free = z0 - run * slope;
        double z = std::isnan(level) ? free : z0;
        if (slope > 0.0 && z0 > level) z = maximum(free, level);
        else if (slope < 0.0 && z0 < level) z = minimum(free, level);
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
    return speed_first_ && lost(UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED);
}

bool RowJudge::go_around_due(const bool* later_heading, const bool* later_altitude, const bool* later_angle,
                             const bool* later_speed, double height_m) {
    if (!speed_first_) return false;
    const double* f = final_.data();
    const double before = course_frame(f, own_.e_m, own_.n_m).before_m;  // `relative_to_runway(...).before_threshold_m`
    // 7110.65BB 5-7-1 b4: "the final approach fix … or a point 5 miles from the runway, whichever is closer"
    const double cutoff = std::min(f[FAF_M], rules_.speed_control_m);
    if (before < cutoff && conflict()) return true;
    // Due wherever the heading column's search under the runway word "unchanged" finds no safe row: in a conflict
    // outside the cutoff no lawful speed that saves it (no hold possible), else no tier of the order speed first. The
    // search is run again at the heading column (the same answer).
    heading_column(later_heading, later_altitude, later_angle, later_speed, UNCHANGED, height_m);
    return tier_ == TIER_NONE;
}

bool RowJudge::lost(std::int64_t heading, std::int64_t altitude, std::int64_t angle, std::int64_t speed) {
    const Lateral& side = lateral(heading, speed);
    if (side.flat) return true;
    const std::vector<std::uint64_t>& up = vertical(altitude, angle, speed);
    for (std::size_t w = 0; w < words_of_bits_; ++w)
        if (side.close[w] & up[w]) return true;
    return false;
}

std::vector<std::uint8_t> RowJudge::some_safe(const std::vector<std::int64_t>& headings,
                                              const std::vector<std::int64_t>& pairs,
                                              const std::vector<std::int64_t>& speeds) {
    std::vector<std::uint8_t> safe(headings.size(), 0);
    const std::size_t count = pairs.size() / 2;
    std::size_t open = headings.size();
    for (std::size_t s = 0; s < speeds.size() && open > 0; ++s) {
        for (std::size_t h = 0; h < headings.size(); ++h) {
            if (safe[h]) continue;
            for (std::size_t p = 0; p < count; ++p) {
                if (!lost(headings[h], pairs[2 * p], pairs[2 * p + 1], speeds[s])) {
                    safe[h] = 1;
                    --open;
                    break;
                }
            }
        }
    }
    return safe;
}

std::vector<std::uint8_t> RowJudge::pairs_safe(std::int64_t heading, const std::vector<std::int64_t>& pairs,
                                               const std::vector<std::int64_t>& speeds) {
    const std::size_t count = pairs.size() / 2;
    std::vector<std::uint8_t> safe(count, 0);
    std::size_t open = count;
    for (std::size_t s = 0; s < speeds.size() && open > 0; ++s) {
        for (std::size_t p = 0; p < count; ++p) {
            if (safe[p]) continue;
            if (!lost(heading, pairs[2 * p], pairs[2 * p + 1], speeds[s])) {
                safe[p] = 1;
                --open;
            }
        }
    }
    return safe;
}

std::vector<std::uint8_t> RowJudge::speeds_safe(std::int64_t heading, std::int64_t altitude, std::int64_t angle,
                                                const std::vector<std::int64_t>& speeds) {
    std::vector<std::uint8_t> safe(speeds.size(), 0);
    for (std::size_t s = 0; s < speeds.size(); ++s) safe[s] = !lost(heading, altitude, angle, speeds[s]);
    return safe;
}

}  // namespace masks

namespace masks {

// ---- the masks of the row's columns (`masks.separation` module docstring: THE TIERS and the later columns)

std::size_t RowJudge::width(int column) const {
    return static_cast<std::size_t>(
        column_width(scene_->vocabulary, column, static_cast<std::int64_t>(scene_->runways.size())));
}

std::vector<std::int64_t> RowJudge::pairs_after(std::int64_t runway_word, std::int64_t heading,
                                                const std::vector<std::int64_t>& altitudes, const bool* later_angle,
                                                const bool* later_speed, double height_m) const {
    std::vector<std::int64_t> pairs;
    const std::size_t count = altitudes.size();
    if (count == 0) return pairs;
    // The grammar's mask of the angle column for one row per altitude word (`grammar.column_mask`): the aircraft's
    // words in force, its height and its airport's candidates in every row, the speed column among `later_speed`.
    const std::int64_t candidates = static_cast<std::int64_t>(scene_->runways.size());
    const std::vector<std::uint8_t> first(count, 0), go_around(count, grammar_.go_around ? 1 : 0);
    const std::vector<std::int64_t> runway(count, grammar_.runway), altitude(count, grammar_.altitude),
        angle(count, grammar_.angle), candidate_counts(count, candidates);
    const std::vector<double> height(count, height_m);
    const InForceBatch in_force{reinterpret_cast<const bool*>(first.data()), runway.data(),
                                reinterpret_cast<const bool*>(go_around.data()), altitude.data(), angle.data(), count};
    std::vector<std::int64_t> said(count * 3);
    for (std::size_t i = 0; i < count; ++i) {
        said[i * 3] = runway_word;
        said[i * 3 + 1] = heading;
        said[i * 3 + 2] = altitudes[i];
    }
    const std::size_t speeds = width(SPEED), angles = width(ANGLE);
    std::vector<std::uint8_t> speed_rows(count * speeds);
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < speeds; ++j) speed_rows[i * speeds + j] = later_speed[j] ? 1 : 0;
    ColumnMasks later;
    later[SPEED] = Matrix<const bool>{reinterpret_cast<const bool*>(speed_rows.data()), count, speeds};
    const BoolMatrix mask = column_mask(scene_->vocabulary, in_force, Matrix<const std::int64_t>{said.data(), count, 3},
                                        ANGLE, height.data(), candidate_counts.data(), later);
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < angles; ++j)
            if (mask(i, j) && later_angle[j]) {
                pairs.push_back(altitudes[i]);
                pairs.push_back(column_word(ANGLE, static_cast<std::int64_t>(j)));
            }
    return pairs;
}

std::vector<std::int64_t> RowJudge::later_speeds() const {
    return speed_free_ ? heading_speeds_ : std::vector<std::int64_t>{UNCHANGED};
}

std::vector<std::uint8_t> RowJudge::heading_column(const bool* permitted, const bool* later_altitude,
                                                   const bool* later_angle, const bool* later_speed,
                                                   std::int64_t runway_word, double height_m) {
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
    // The (altitude, angle) words the grammar and the other masks permit together after the runway word (the grammar
    // does not read the heading word: "unchanged" stands for it).
    const std::int64_t candidates = static_cast<std::int64_t>(scene_->runways.size());
    const std::uint8_t first = 0, go_around = grammar_.go_around ? 1 : 0;
    const InForceBatch in_force{reinterpret_cast<const bool*>(&first), &grammar_.runway,
                                reinterpret_cast<const bool*>(&go_around), &grammar_.altitude, &grammar_.angle, 1};
    const std::int64_t said[2] = {runway_word, UNCHANGED};
    ColumnMasks later;
    later[ANGLE] = Matrix<const bool>{later_angle, 1, width(ANGLE)};
    later[SPEED] = Matrix<const bool>{later_speed, 1, width(SPEED)};
    const BoolMatrix lawful = column_mask(scene_->vocabulary, in_force, Matrix<const std::int64_t>{said, 1, 2},
                                          ALTITUDE, &height_m, &candidates, later);
    std::vector<std::int64_t> altitudes;
    for (std::size_t j = 0; j < width(ALTITUDE); ++j)
        if (lawful(0, j) && later_altitude[j]) altitudes.push_back(column_word(ALTITUDE, static_cast<std::int64_t>(j)));
    const std::vector<std::int64_t> pairs =
        pairs_after(runway_word, UNCHANGED, altitudes, later_angle, later_speed, height_m);

    std::vector<std::int64_t> asked, unchanged_pairs, unchanged_speeds;
    for (std::size_t j = 0; j < headings; ++j)
        if (permitted[j]) asked.push_back(column_word(HEADING, static_cast<std::int64_t>(j)));
    for (std::size_t p = 0; p + 1 < pairs.size(); p += 2)
        if (pairs[p] == UNCHANGED && pairs[p + 1] == UNCHANGED) unchanged_pairs.insert(unchanged_pairs.end(), {UNCHANGED, UNCHANGED});
    for (std::int64_t s : heading_speeds_)
        if (s == UNCHANGED) unchanged_speeds.push_back(s);
    if (conflict()) {
        // held — only the heading "unchanged", where some speed keeps the row of "unchanged" others (lawful)
        // from being lost; the tier "speed". No such speed: no tier (nothing masked).
        const bool safe = permitted[0] && !unchanged_pairs.empty() &&
                          some_safe({UNCHANGED}, unchanged_pairs, heading_speeds_)[0];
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
            some_safe(asked, vertical ? pairs : unchanged_pairs, speed ? heading_speeds_ : unchanged_speeds);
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

std::vector<std::uint8_t> RowJudge::altitude_column(std::int64_t heading, const bool* permitted,
                                                    const bool* later_angle, const bool* later_speed,
                                                    std::int64_t runway_word, double height_m) {
    const std::size_t altitudes = width(ALTITUDE);
    if (masks_nothing(tier_)) return std::vector<std::uint8_t>(altitudes, 1);
    if (held_) return only_unchanged(altitudes);   // the heading column found (unchanged, unchanged) lawful and safe
    std::vector<std::int64_t> asked;
    for (std::size_t j = 0; j < altitudes; ++j)
        if (permitted[j]) asked.push_back(column_word(ALTITUDE, static_cast<std::int64_t>(j)));
    // An altitude word is permitted when some lawful angle after it (and, where the tier frees it, some speed) keeps
    // the row from being lost.
    const std::vector<std::int64_t> pairs = pairs_after(runway_word, heading, asked, later_angle, later_speed, height_m);
    const std::vector<std::uint8_t> safe = pairs_safe(heading, pairs, later_speeds());
    std::vector<std::uint8_t> out(altitudes, 0);
    for (std::size_t p = 0; p < safe.size(); ++p)
        if (safe[p]) out[static_cast<std::size_t>(pairs[2 * p] + 1)] = 1;
    return out;
}

std::vector<std::uint8_t> RowJudge::angle_column(std::int64_t heading, std::int64_t altitude, const bool* permitted) {
    const std::size_t angles = width(ANGLE);
    if (masks_nothing(tier_)) return std::vector<std::uint8_t>(angles, 1);
    if (held_) return only_unchanged(angles);
    std::vector<std::int64_t> pairs;
    for (std::size_t j = 0; j < angles; ++j)
        if (permitted[j]) pairs.insert(pairs.end(), {altitude, column_word(ANGLE, static_cast<std::int64_t>(j))});
    const std::vector<std::uint8_t> safe = pairs_safe(heading, pairs, later_speeds());
    std::vector<std::uint8_t> out(angles, 0);
    for (std::size_t p = 0; p < safe.size(); ++p) out[static_cast<std::size_t>(pairs[2 * p + 1] + 1)] = safe[p];
    return out;
}

std::vector<std::uint8_t> RowJudge::speed_column(std::int64_t heading, std::int64_t altitude, std::int64_t angle,
                                                 const bool* permitted) {
    const std::size_t speeds = width(SPEED);
    if (masks_nothing(tier_)) return std::vector<std::uint8_t>(speeds, 1);
    std::vector<std::int64_t> asked;
    for (std::size_t j = 0; j < speeds; ++j)
        if (permitted[j]) asked.push_back(column_word(SPEED, static_cast<std::int64_t>(j)));
    const std::vector<std::uint8_t> safe = speeds_safe(heading, altitude, angle, asked);
    std::vector<std::uint8_t> out(speeds, 0);
    for (std::size_t s = 0; s < safe.size(); ++s) out[static_cast<std::size_t>(asked[s] + 1)] = safe[s];
    return out;
}

}  // namespace masks
