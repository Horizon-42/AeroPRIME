#include "autopilot/laws.hpp"

#include <cmath>
#include <stdexcept>

#include "autopilot/numeric.hpp"
#include "autopilot/plant.hpp"
#include "reach/reach.hpp"

namespace autopilot {

// ---- the lateral law

Lateral::Lateral(const Config& config) : step_s_(config.step_s), cycle_s_(config.cycle_s) {}

// Thesis: to_go is T_left, the remaining time to the target (design symbols.md).
double word_rate(double error_deg, double to_go_s, double cycle_s) { return error_deg / tclamp(to_go_s, cycle_s); }

double Lateral::word_error(const Kin& kin, double relative_deg, std::int64_t issued, double course_deg,
                           double time_s) {
    // The heading word is relative to the course of the runway in force; as a compass heading it is (a track with no
    // wind: `Kin::heading_deg` is the track then):
    const double heard = tremainder(course_deg + relative_deg, 360.0);
    double word;
    if (!has_word_) {
        // The first cycle: anchor the unwrapped heading at the heading now, and turn the short way to the word.
        track_unwrapped_ = kin.heading_deg;
        target_unwrapped_ = kin.heading_deg + wrap180(heard - kin.heading_deg);
        word = heard;
    } else {
        // Follow the heading by its change since the last cycle (never more than half a turn in one cycle).
        track_unwrapped_ = track_unwrapped_ + wrap180(kin.heading_deg - last_track_);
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
    last_track_ = kin.heading_deg;
    return target_unwrapped_ - track_unwrapped_;
}

Lateral::Rate Lateral::rate(const Kin& kin, const WordsNow& words, const std::vector<Runway>& runways, double time_s) {
    // `std::vector::operator[]` does not check the index: `Flight::cycle` and `Flight::hold` have refused a runway
    // index that is not a row of the flight's table (`require_runway`) before the law runs.
    const double course = runways[static_cast<std::size_t>(words.runway)].course_deg;
    const double error = word_error(kin, words.heading_rel_deg, words.issued_step[COLUMN_HEADING], course, time_s);
    return Rate{word_rate(error, heard_s_ + step_s_ - time_s, cycle_s_), error};
}

// ---- the vertical law

Vertical::Vertical(const Config& config)
    : cycle_s_(config.cycle_s),
      step_s_(config.step_s),
      normal_accel_max_mps2_(config.normal_accel_max_mps2),
      capture_accel_mps2_(config.capture_accel_mps2),
      descent_max_deg_(config.descent_angle_max_deg),
      climb_max_deg_(config.climb_angle_max_deg),
      air_frame_(config.air_frame),
      load_tau_s_(config.time_constants_s[LOAD]),
      load_decay_(std::exp(-config.cycle_s / config.time_constants_s[LOAD])) {}

Vertical::Rate Vertical::rate(const Kin& kin, const WordsNow& words, double elevation_m, double time_s,
                              double load_now, double bank_mean_rad) {
    // A new altitude word (its class or its position said at another step) starts the clock again (`Words`, THE TWO
    // KINDS).
    const std::int64_t issued = words.issued_step[COLUMN_ALTITUDE];
    const double ground_angle_deg = -kin.ground_gamma_rad / reach::DEG;  // descending positive
    if (issued != issued_) {
        heard_s_ = time_s;
        capture_tau_s_ = NaN;
    }
    issued_ = issued;
    const double left_s = heard_s_ + step_s_ - time_s;
    const double height_m = kin.height_m - elevation_m;
    if (std::isnan(words.angle_deg) && std::isnan(words.level_m))
        throw std::invalid_argument("a flight flown with no altitude word in force (neither an angle nor a level)");
    if (std::isnan(words.level_m)) {
        // THE ANGLE LAW (laws.hpp): the path angle rate that takes the path angle flown now to the angle said by the
        // end of the step, again each cycle (at least one cycle left: after the step, the angle said is closed on at
        // once and held). Asked straight from the path angle flown, so the load factor's lag is made up by the end of
        // the step (the signed angles' law of 2026-12-04, 3492bc5b9).
        angle_deg_ = tclamp(words.angle_deg, -climb_max_deg_, descent_max_deg_);
        const double said = -angle_deg_ * reach::DEG;                    // climbing positive
        const double aim = air_frame_ ? std::asin(tclamp(kin.ground_speed_mps * std::tan(said) / kin.speed_mps, -1.0,
                                                         1.0))
                                      : said;
        return Rate{(aim - kin.gamma_rad) / tmax(left_s, cycle_s_)};
    } else {
        // THE CAPTURE (laws.hpp)
        const double error_m = words.level_m - height_m;                  // climbing positive
        if (std::isnan(capture_tau_s_)) {
            // before the capture: the path angle that reaches T one step after the word is heard, aimed
            // VERTICAL_AIM_S ahead at least; the capture starts where the vertical speed asked toward T reaches
            // sqrt(a_c |T - h|)
            angle_deg_ = reach::solve_angle_deg(height_m, kin.ground_speed_mps, ground_angle_deg, words.level_m,
                                                tmax(left_s, VERTICAL_AIM_S), normal_accel_max_mps2_,
                                                -climb_max_deg_, descent_max_deg_);
            const double asked_mps = -kin.ground_speed_mps * std::tan(angle_deg_ * reach::DEG);   // climbing positive
            const double toward_mps = error_m < 0.0 ? -asked_mps : asked_mps;
            const double start_mps = std::sqrt(capture_accel_mps2_ * std::fabs(error_m));
            if (toward_mps >= start_mps && start_mps > 0.0)
                capture_tau_s_ = tmax(start_mps / capture_accel_mps2_, VERTICAL_AIM_S);
        }
        if (!std::isnan(capture_tau_s_)) {
            const double climb_deg = std::atan2(error_m / capture_tau_s_, kin.ground_speed_mps) / reach::DEG;
            angle_deg_ = tclamp(-climb_deg, -climb_max_deg_, descent_max_deg_);
        }
    }
    // The ground path angle as the air path angle that gives it at this ground speed and airspeed (climbing positive):
    // sin(gamma) = G tan(gamma_g) / V. With no wind the two are one.
    const double ground = -angle_deg_ * reach::DEG;
    const double goal = air_frame_ ? std::asin(tclamp(kin.ground_speed_mps * std::tan(ground) / kin.speed_mps, -1.0, 1.0))
                                   : ground;
    // The path angle flown to the goal through the load factor's lag (the executor's own: the reach model has none).
    // Linearised over one cycle, x1 = gamma - goal, x2 = n - n_eq (n_eq = cos(gamma) / cos(phi), the load factor that
    // holds the path angle), u the load factor commanded less n_eq, K = g cos(phi) / V, d = exp(-dt / tau):
    //   x2' = d x2 + (1 - d) u,   x1' = x1 + K (tau (1 - d) x2 + (dt - tau (1 - d)) u).
    // u = -(1 - p) / (K dt) (x1 + K tau x2) puts the two poles at d (the lag's own) and p = exp(-dt / VERTICAL_SETTLE_S):
    // the path angle closes on the goal without overshoot, the load factor already in the lag counted (x1 + K tau x2
    // is where the path angle goes if the load factor is brought back to n_eq). The rate returned is the one whose load
    // factor `load` (inverse.cpp) reaches at the end of the cycle: K (d x2 + (1 - d) u).
    const double cos_bank = std::cos(bank_mean_rad);
    const double gain = GRAVITY_MPS2 * cos_bank / kin.speed_mps;
    const double x1 = kin.gamma_rad - goal;
    const double x2 = load_now - std::cos(kin.gamma_rad) / cos_bank;
    const double closing = 1.0 - std::exp(-cycle_s_ / VERTICAL_SETTLE_S);
    const double u = -closing / (gain * cycle_s_) * (x1 + gain * load_tau_s_ * x2);
    return Rate{gain * (load_decay_ * x2 + (1.0 - load_decay_) * u)};
}

// ---- the speed law

Speed::Speed(const Config& config)
    : cycle_s_(config.cycle_s),
      step_s_(config.step_s),
      floor_ratio_(config.speed_floor_stall_ratio),
      accel_max_mps2_(config.longitudinal_accel_max_mps2),
      air_frame_(config.air_frame) {}

Speed::Rate Speed::rate(const Kin& kin, const WordsNow& words, double time_s, double load, const Aero& aero) {
    const std::int64_t issued = words.issued_step[COLUMN_SPEED];
    if (issued != issued_) heard_s_ = time_s;
    issued_ = issued;
    const double speed = kin.speed_mps;
    const double density = isa_density(kin.height_m);
    // The speed floor: the spec's ratio times the stall speed at this load factor, V_s = sqrt(2 n W / (rho S Cl_max)).
    const double floor = floor_ratio_ * std::sqrt(2.0 * load * kin.mass_kg * GRAVITY_MPS2 / (density * aero[0] * aero[1]));
    // The speed word in force (a go-around too flies it): an indicated airspeed, flown as the true airspeed at this
    // height; or a ground speed, flown as the airspeed that gives it on this path angle (no wind).
    const double wanted = air_frame_ ? words.speed_mps * std::sqrt(ISA_RHO0_KG_M3 / density)
                                     : words.speed_mps / std::cos(kin.gamma_rad);
    const double to_go = tclamp(heard_s_ + step_s_ - time_s, cycle_s_);
    const double accel = (tmax(wanted, floor) - speed) / to_go;
    // The largest longitudinal acceleration bounds the rate either way (0: none); the wanted rate is recorded before it.
    const double bounded = accel_max_mps2_ > 0.0 ? tclamp(accel, -accel_max_mps2_, accel_max_mps2_) : accel;
    return Rate{bounded, (wanted - speed) / to_go, floor > wanted};
}

}  // namespace autopilot
