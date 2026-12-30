// The three laws (`lateral.py`, `vertical.py`, `speed.py`): each turns the words in force into the RATE the aircraft
// should change at this cycle — a track rate, a path-angle rate, an airspeed rate. The inverse (`inverse.hpp`) then
// turns the rates into actuator commands.
//
// Every law reaches its word ONE LEAD after the word is heard: the rate is "what is left / the time left to the
// lead", recomputed each cycle. Near the end of the lead the time left is clamped to one cycle, so the law asks for
// the whole remaining change in one cycle (and the inverse's limits decide how much of it the aircraft can give).
//
// Each law holds the per-flight state that its torch version kept in `PER_FLIGHT` tensors. A copy of a law object is
// a copy of that state: that is all `Batch::take` needs.
//
// C++ NOTES FOR THE READER
// - `class X { public: ... private: ... };` — the private members can be read only by X's own functions. The law's
//   state is private: only `rate` may change it, so no caller can leave a law half-updated.
// - `explicit` on a one-argument constructor forbids the compiler from converting a Config into a law silently.
// - A function that returns a small struct (`Rate`) instead of writing into "out" parameters reads better and costs
//   nothing: the compiler builds the struct directly in the caller's memory ("return value optimisation").
#pragma once

#include <vector>

#include "autopilot/numeric.hpp"
#include "autopilot/types.hpp"

namespace autopilot {

// The track rate that turns `error_deg` in the `to_go_s` left of the heading lead, at least one cycle (§6.2).
double word_rate(double error_deg, double to_go_s, double cycle_s);

// The lateral law: the track rate that reaches the heading word one lead after it is heard.
class Lateral {
public:
    explicit Lateral(const Config& config);

    struct Rate {
        double track_rate_deg_s;  // what the law asks
        double error_deg;         // the target track minus the track, unwrapped
    };
    Rate rate(const Kin& kin, const WordsNow& words, const std::vector<Runway>& runways, double time_s);

    // The heading word in force as a compass track (NaN before the first word); the tests read it.
    double word_deg() const { return has_word_ ? word_deg_ : NaN; }

private:
    double word_error(const Kin& kin, double relative_deg, std::int64_t issued, double course_deg, double time_s);

    double heading_lead_s_;
    double cycle_s_;
    // Per-flight state. The track is "unwrapped": it keeps counting past 360 deg, so a turn of 270 deg to the left is
    // not mistaken for 90 deg to the right. `has_word_` false: no heading word heard yet (Python's `word_deg` None).
    bool has_word_ = false;
    double word_deg_ = 0.0;
    std::int64_t word_step_ = 0;
    double heard_s_ = 0.0;
    double track_unwrapped_ = 0.0;
    double target_unwrapped_ = 0.0;
    double last_track_ = 0.0;
};

// The steepest path angle from which the aircraft can still level off at the target, given how fast the load factor
// can change the path angle (`vertical.stop_angle_rad`). `left_m`: the height still to go; `climbing`: toward a level
// above; `bank_mean_rad`, `load_now`, `ceiling`, `tau_load_s`: what limits the pull-out.
double stop_angle(double left_m, double speed_mps, double gamma_rad, bool climbing, double bank_mean_rad,
                  double load_now, double ceiling, double tau_load_s, double cycle_s);

// The go-around's climb angle (D28): the steady climb at the thrust ceiling `highest` (a share of `max_thrust_n`) and
// load factor 1, sin(gamma) = (T_max - D) / W, within GO_AROUND_MIN_RAD (200 ft per NM) and GO_AROUND_MAX_RAD (3 deg).
double go_around_angle_rad(const Kin& kin, const Aero& aero, double max_thrust_n, double highest);

// The vertical law: the path-angle rate toward the angle word, captured at the altitude word's level.
class Vertical {
public:
    explicit Vertical(const Config& config);

    struct Rate {
        double gamma_rate_rad_s;
        bool level_captured;      // the mode after the law
    };
    // `highest`: the thrust's ceiling now (`thrust_range`), which sets the go-around's climb angle.
    // Throws std::invalid_argument for "no level-off" without a descent class, or with a go-around (vocabulary §3.7).
    Rate rate(const Kin& kin, const WordsNow& words, double elevation_m, const Aero& aero, double max_thrust_n,
              double highest, double time_s, double bank_mean_rad, double load_now, double ceiling);

    // The altitude word's level captured (the closed-loop reading asks, `closed_loop.read`).
    bool captured() const { return captured_; }

private:
    double cycle_s_;
    double angle_lead_s_;
    double tau_load_s_;
    double climb_rad_;
    std::int64_t angle_climb_;
    std::int64_t n_descent_;
    // per-flight state
    bool captured_ = false;
    std::array<std::int64_t, 2> issued_ = {-1, -1};   // (altitude step, angle step) of the words in force
    double heard_s_ = 0.0;
};

// "Unspecified" (the pilot's own speed, executor design §8.1): the middle of the evaluation's speed window
// (`judge.speed_gate.speed_gate_bounds`) at this mass and load factor, as an indicated airspeed. `low_mps`,
// `high_mps`, `malw_kg`: the type's published approach speeds and the mass they are published at.
double unspecified_ias_mps(double low_mps, double high_mps, double malw_kg, double mass_kg, double load);

// The speed law: the airspeed rate toward the speed word, never below the stall speed at the load factor.
class Speed {
public:
    // `approach_speeds`: (low m/s, high m/s, MALW kg), `FlightSetup.approach_speeds`.
    Speed(const Config& config, const std::array<double, 3>& approach_speeds);

    // Hold the airspeed of the moment a go-around is heard (the go-around flies at it).
    void hear_go_around(const Kin& kin) { held_mps_ = kin.speed_mps; }

    struct Rate {
        double accel_mps2;         // above the stall floor
        double accel_wanted_mps2;  // before the stall floor
        bool stall_floor;          // the floor bound
    };
    // Throws std::invalid_argument for "unspecified" on a type that publishes no approach speed.
    Rate rate(const Kin& kin, const WordsNow& words, double time_s, double load, const Aero& aero);

private:
    double cycle_s_;
    double speed_lead_s_;
    double low_mps_, high_mps_, malw_kg_;
    // per-flight state
    double held_mps_;                 // NaN until a go-around is heard
    std::int64_t issued_ = -1;
    double heard_s_ = 0.0;
};

}  // namespace autopilot
