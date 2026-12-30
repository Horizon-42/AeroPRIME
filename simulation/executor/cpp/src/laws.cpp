#include "autopilot/laws.hpp"

#include <cmath>
#include <stdexcept>

#include "autopilot/numeric.hpp"
#include "autopilot/plant.hpp"

namespace autopilot {

// ---- the lateral law

Lateral::Lateral(const Config& config) : heading_lead_s_(config.heading_lead_s), cycle_s_(config.cycle_s) {}

// Thesis: to_go is T_left, the remaining time to the target (design symbols.md).
double word_rate(double error_deg, double to_go_s, double cycle_s) { return error_deg / tclamp(to_go_s, cycle_s); }

double Lateral::word_error(const Kin& kin, double relative_deg, std::int64_t issued, double course_deg,
                           double time_s) {
    // The heading word is relative to the course of the runway in force; as a compass track it is:
    const double heard = tremainder(course_deg + relative_deg, 360.0);
    double word;
    if (!has_word_) {
        // The first cycle: anchor the unwrapped track at the track now, and turn the short way to the word.
        track_unwrapped_ = kin.track_deg;
        target_unwrapped_ = kin.track_deg + wrap180(heard - kin.track_deg);
        word = heard;
    } else {
        // Follow the track by its change since the last cycle (never more than half a turn in one cycle).
        track_unwrapped_ = track_unwrapped_ + wrap180(kin.track_deg - last_track_);
        // A word written at another step is a NEW word: its clock starts now, and the target moves by the short way
        // from the old word to the new one. The same word heard again changes nothing.
        const bool fresh = issued != word_step_;
        word = fresh ? heard : word_deg_;
        if (fresh) {
            heard_s_ = time_s;
            target_unwrapped_ = target_unwrapped_ + wrap180(word - word_deg_);
        }
    }
    has_word_ = true;
    word_deg_ = word;
    word_step_ = issued;
    last_track_ = kin.track_deg;
    return target_unwrapped_ - track_unwrapped_;
}

Lateral::Rate Lateral::rate(const Kin& kin, const WordsNow& words, const std::vector<Runway>& runways, double time_s) {
    // `std::vector::operator[]` does not check the index: `Flight::cycle` and `Flight::hold` have refused a runway
    // index that is not a row of the flight's table (`require_runway`) before the law runs.
    const double course = runways[static_cast<std::size_t>(words.runway)].course_deg;
    const double error = word_error(kin, words.heading_rel_deg, words.issued_step[COLUMN_HEADING], course, time_s);
    return Rate{word_rate(error, heard_s_ + heading_lead_s_ - time_s, cycle_s_), error};
}

// ---- the vertical law

double go_around_angle_rad(const Kin& kin, const Aero& aero, double max_thrust_n, double highest) {
    // The steady climb at the thrust ceiling and load factor 1: sin(gamma) = (T_max - D) / W, within the published
    // minimum gradient and 3 deg.
    const double drag = polar(1.0, kin.speed_mps, kin.mass_kg, isa_density(kin.height_m), aero).drag_n;
    const double sine = tclamp((highest * max_thrust_n - drag) / (kin.mass_kg * GRAVITY_MPS2), -1.0, 1.0);
    return tclamp(std::asin(sine), GO_AROUND_MIN_RAD, GO_AROUND_MAX_RAD);
}

double stop_angle(double left_m, double speed_mps, double gamma_rad, bool climbing, double bank_mean_rad,
                  double load_now, double ceiling, double tau_load_s, double cycle_s) {
    // To level off from a descent the aircraft pulls up: the most it can pull is the load ceiling, so the path angle
    // changes at most at g (n_max cos(bank) - level) / V. Levelling off from a climb pushes down to LOAD_FACTOR_MIN.
    // The load factor reaches that limit only after its actuator's lag, `delay`. Flying an arc from angle gamma to 0
    // at that rate, after that delay, covers a known height: the largest gamma whose height fits `left_m` is the stop
    // angle. The closed form below solves V delay sin(g) + (V / rate) (1 - cos(g)) = left for g.
    const double cos_bank = std::cos(bank_mean_rad);
    const double level = (climbing ? std::cos(gamma_rad) : 1.0) / cos_bank;
    const double limit = climbing ? LOAD_FACTOR_MIN : ceiling;
    const double reach = climbing ? level - limit : limit - level;
    if (reach <= 0.0) return 0.0;  // the limit cannot change the path angle that way
    const double rate = GRAVITY_MPS2 * reach * cos_bank / speed_mps;
    const double from_now = climbing ? load_now - limit : limit - load_now;
    const double delay = tclamp(tau_load_s * from_now / reach, 0.0) + cycle_s;
    const double a_term = speed_mps * delay, b_term = speed_mps / rate;
    const double radius = std::hypot(a_term, b_term);
    return std::atan2(b_term, a_term) + std::asin(tclamp((left_m - b_term) / radius, -INF, 1.0));
}

Vertical::Vertical(const Config& config)
    : cycle_s_(config.cycle_s),
      angle_lead_s_(config.angle_lead_s),
      tau_load_s_(config.time_constants_s[LOAD]),
      climb_rad_(radians(config.climb_angle_centre_deg)),
      angle_climb_(config.angle_climb),
      n_descent_(config.n_descent) {}

Vertical::Rate Vertical::rate(const Kin& kin, const WordsNow& words, double elevation_m, const Aero& aero,
                              double max_thrust_n, double highest, double time_s, double bank_mean_rad,
                              double load_now, double ceiling) {
    const bool no_level_off = words.no_level_off, go_around = words.go_around;
    const std::int64_t angle_class = words.angle_class;
    // The grammar never writes these; a caller that did would get a meaningless path, so the law refuses by name.
    if (no_level_off && !(ANGLE_LEVEL + 1 <= angle_class && angle_class <= n_descent_))
        throw std::invalid_argument("\"no level-off\" in force without a descent class (vocabulary §3.7, rule 4)");
    if (no_level_off && go_around)
        throw std::invalid_argument("\"no level-off\" in force while a go-around is (vocabulary §3.7, rules 5 and 6)");

    // A new altitude or angle word starts the ramp's clock again and releases a captured level.
    const std::array<std::int64_t, 2> issued = {words.issued_step[COLUMN_ALTITUDE], words.issued_step[COLUMN_ANGLE]};
    const bool new_word = issued != issued_;  // std::array compares element by element
    captured_ = captured_ && !new_word;
    if (new_word) heard_s_ = time_s;
    issued_ = issued;

    const double gamma = kin.gamma_rad, speed = kin.speed_mps;
    // The magnitude of the path angle the angle word asks for.
    double magnitude;
    if (angle_class == angle_climb_) {
        if (go_around) {
            magnitude = go_around_angle_rad(kin, aero, max_thrust_n, highest);
        } else {
            magnitude = climb_rad_;
        }
    } else {
        magnitude = std::fabs(radians(words.angle_deg));
    }
    const bool level_word = angle_class == ANGLE_LEVEL;
    // Toward the level: -1 descends, +1 climbs. "No level-off" always descends.
    const double above = kin.height_m - (words.level_m + elevation_m);
    const double toward = no_level_off ? -1.0 : -tsign(above);
    const double goal = level_word ? 0.0 : toward * magnitude;
    // Ramp the path angle to the goal over the lead.
    const double to_go = tclamp(heard_s_ + angle_lead_s_ - time_s, cycle_s_);
    const double ramp = gamma + (goal - gamma) * cycle_s_ / to_go;
    if (no_level_off) return Rate{(ramp - gamma) / cycle_s_, captured_};

    // The height left after this cycle, and the steepest angle that can still stop at the level.
    const double left = tclamp(std::fabs(above) + tsign(above) * speed * cycle_s_ * std::sin(gamma), 0.0);
    const double stop = stop_angle(left, speed, gamma, toward > 0.0, bank_mean_rad, load_now, ceiling,
                                   tau_load_s_, cycle_s_);
    const bool aimed = toward * ramp > 0.0;
    // The level is CAPTURED once the ramp would be steeper than the stop angle: from then on the path angle follows
    // the stop angle down to level flight at the target.
    const bool reached = !level_word && !captured_ && aimed && stop < std::fabs(ramp);
    captured_ = captured_ || reached || level_word;
    double target;
    if (level_word) {
        target = 0.0;
    } else if (captured_) {
        target = toward * tmin(magnitude, stop);
    } else {
        target = aimed ? toward * tmin(std::fabs(ramp), stop) : ramp;
    }
    return Rate{(target - gamma) / cycle_s_, captured_};
}

// ---- the speed law

double unspecified_ias_mps(double low_mps, double high_mps, double malw_kg, double mass_kg, double load) {
    // The published speeds scale with sqrt(mass / MALW); the lower edge also with sqrt(n) (the stall speed rises with
    // the load factor), the upper edge gets the gate's additive margin. The middle of the two is the pilot's own speed.
    const double scale = std::sqrt(mass_kg / malw_kg);
    const double lower = low_mps * scale * std::sqrt(tclamp(load, MIN_BOUND_LOAD_FACTOR));
    const double upper = high_mps * scale + SPEED_GATE_UPPER_ADDITIVE_MS;
    return (lower + upper) / 2.0;
}

Speed::Speed(const Config& config, const std::array<double, 3>& approach_speeds)
    : cycle_s_(config.cycle_s),
      speed_lead_s_(config.speed_lead_s),
      low_mps_(approach_speeds[0]),
      high_mps_(approach_speeds[1]),
      malw_kg_(approach_speeds[2]),
      held_mps_(NaN) {}

Speed::Rate Speed::rate(const Kin& kin, const WordsNow& words, double time_s, double load, const Aero& aero) {
    const bool go_around = words.go_around;
    if (words.unspecified && !go_around && (std::isnan(low_mps_) || std::isnan(high_mps_) || std::isnan(malw_kg_)))
        throw std::invalid_argument("\"unspecified\" in force for a flight whose type publishes no approach speed");
    const std::int64_t issued = words.issued_step[COLUMN_SPEED];
    if (issued != issued_) heard_s_ = time_s;
    issued_ = issued;
    const double speed = kin.speed_mps;
    const double density = isa_density(kin.height_m);
    // The stall speed at this load factor: V_s = sqrt(2 n W / (rho S Cl_max)).
    const double floor = std::sqrt(2.0 * load * kin.mass_kg * GRAVITY_MPS2 / (density * aero[0] * aero[1]));
    double wanted;
    if (words.unspecified) {
        // The pilot's own speed: the middle of the speed gate's band at this mass and load factor, as a true airspeed
        // (`speed.unspecified_ias_mps`); during a go-around, the speed held when it was heard.
        const double own = unspecified_ias_mps(low_mps_, high_mps_, malw_kg_, kin.mass_kg, load) *
                           std::sqrt(ISA_RHO0_KG_M3 / density);
        wanted = go_around ? held_mps_ : own;
    } else {
        // The speed word is a ground speed; the airspeed that gives it on this path angle (no wind):
        wanted = words.speed_mps / std::cos(kin.gamma_rad);
    }
    const double to_go = tclamp(heard_s_ + speed_lead_s_ - time_s, cycle_s_);
    return Rate{(tmax(wanted, floor) - speed) / to_go, (wanted - speed) / to_go, floor > wanted};
}

}  // namespace autopilot
