// The three laws (`lateral.py`, `vertical.py`, `speed.py`): each turns the words in force into the RATE the aircraft
// should change at this cycle — a track rate, a path-angle rate, an airspeed rate. The inverse (`inverse.hpp`) then
// turns the rates into actuator commands.
//
// Every law reaches its word's target ONE STEP after the word is heard (step targets: a word says the value at the next
// step). The heading and the speed laws ask "what is left / the time left to the step", recomputed each cycle; near the
// end the time left is clamped to one cycle, so the law asks for the whole remaining change in one cycle (and the
// inverse's limits decide how much of it the aircraft can give). The altitude law solves each cycle for the path angle
// that reaches the target at that time, and after it holds the last angle solved (`vertical.py`).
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

// The track rate that turns `error_deg` in the `to_go_s` left of the step, at least one cycle (§6.2).
double word_rate(double error_deg, double to_go_s, double cycle_s);

// The lateral law: the track rate that reaches the heading word one step after it is heard.
class Lateral {
public:
    explicit Lateral(const Config& config);

    struct Rate {
        double track_rate_deg_s;  // what the law asks
        double error_deg;         // the target heading minus the heading, unwrapped (a track with no wind)
    };
    Rate rate(const Kin& kin, const WordsNow& words, const std::vector<Runway>& runways, double time_s);

    // The heading word in force as a compass heading (a track with no wind; NaN before the first word); the tests
    // read it.
    double word_deg() const { return has_word_ ? word_deg_ : NaN; }

private:
    double word_error(const Kin& kin, double relative_deg, std::int64_t issued, double course_deg, double time_s);

    double step_s_;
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

// The vertical law's settling time: the path angle closes on the angle solved as exp(-t / VERTICAL_SETTLE_S), beside
// the load factor's own lag (`Vertical::rate`; measured 2026-12-06 with `VERTICAL_AIM_S`: 1 s keeps the flight within
// 1e-11 m of itself on a moved chart and the load factor steady, 2 s lets the due errors grow).
inline constexpr double VERTICAL_SETTLE_S = 1.0;
// The shortest time the capture's approach to a level aims ahead (THE CAPTURE): a level due sooner is aimed at this
// far ahead. Aiming 1 s ahead made a slow oscillation on 2 s rows; 3 s none.
inline constexpr double VERTICAL_AIM_S = 3.0;

// The vertical law (`vertical.py`), flown through the load factor's lag. Under an angle class (`WordsNow.angle_deg`)
// THE ANGLE LAW (`reach.hpp`, handover §2.2, the user 2026-12-07): each cycle the path angle rate that takes the path
// angle flown now to the angle said by the end of the step (heard + one step; at least one cycle left), asked straight
// from the angle flown so the load factor's lag is made up within the step — the path angle goes about linearly from
// the angle at hearing to the angle said (the reach model's ramp, `reach::ramp_height_m`), then holds it. The law of
// the signed angles of 2026-12-04 (3492bc5b9). Under a level class THE CAPTURE.
//
// THE CAPTURE (a level class; notes/two_tier4_offset_stage_b_handover.zh.md §2.2, the user 2026-12-06: the aircraft is
// level when it gets to T, levelled off gradually and smoothly as an airliner's autopilot does). A level target has no
// due time. Until the capture starts the law flies the path angle that reaches T one step after the word is heard
// (solved again each cycle with the one model, `reach.hpp`; aimed at least `VERTICAL_AIM_S` ahead); the capture starts
// on the first
// cycle at which the vertical speed that law asks toward T reaches v = sqrt(a_c |T - h|) (a_c =
// `Config::capture_accel_mps2`), and from then on the law asks for the vertical speed (T - h) / tau, tau = v / a_c
// fixed at the start (at least `VERTICAL_AIM_S`): the speed asked goes on from v, the vertical acceleration starts at
// a_c and falls as the aircraft closes on T exponentially, and it holds T after (Sperry, US 4,609,988: "K defines the
// time constant", K = h_dot_0 / (Delta n g); a_c = 0.05 g, "the usual 0.05 g" of an Airbus capture, SESAR 04.08.02 D04
// REQ-TCAP.0019 p. 25; sources in docs/literature/altitude_capture/README.md). An aircraft already faster toward T than
// the capture's speed asks for more than a_c: the load factor's limits then level it as fast as they allow, and it
// passes T by no more than its stop point (`reach.hpp`). A new altitude word starts the capture again.
class Vertical {
public:
    explicit Vertical(const Config& config);

    struct Rate {
        double gamma_rate_rad_s;
    };
    // `load_now`: the load factor now (the actuator's state); `bank_mean_rad`: the cycle's mean bank.
    Rate rate(const Kin& kin, const WordsNow& words, double elevation_m, double time_s, double load_now,
              double bank_mean_rad);

private:
    double cycle_s_;
    double step_s_;
    double normal_accel_max_mps2_;
    double capture_accel_mps2_;       // Config::capture_accel_mps2 (THE CAPTURE)
    double descent_max_deg_, climb_max_deg_;
    bool air_frame_;                  // Config::air_frame: the angle is flown as the air path angle that gives it
    double load_tau_s_, load_decay_;  // the load factor's time constant and its decay over one cycle
    // per-flight state
    std::int64_t issued_ = -1;        // the step of the altitude word in force
    double heard_s_ = 0.0;
    double angle_deg_ = NaN;          // the ground path angle asked, descending positive
    double capture_tau_s_ = NaN;      // THE CAPTURE's time constant once it has started (NaN: not started)
};

// The speed law: the airspeed rate toward the speed word, never below the speed floor (the spec's ratio times the
// stall speed at the load factor).
class Speed {
public:
    explicit Speed(const Config& config);

    struct Rate {
        double accel_mps2;         // above the stall floor
        double accel_wanted_mps2;  // before the stall floor
        bool stall_floor;          // the floor bound
    };
    Rate rate(const Kin& kin, const WordsNow& words, double time_s, double load, const Aero& aero);

private:
    double cycle_s_;
    double step_s_;
    double floor_ratio_;
    double accel_max_mps2_;           // the largest |dV/dt| asked for; 0 = none
    bool air_frame_;                  // Config::air_frame: a speed word is an indicated airspeed
    // per-flight state
    std::int64_t issued_ = -1;
    double heard_s_ = 0.0;
};

}  // namespace autopilot
