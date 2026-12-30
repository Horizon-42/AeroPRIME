// The data the C++ executor takes and gives. Every unit is SI: m, m/s, rad, s, kg, N.
//
// The Python executor was the reference this code was translated from (`simulation/executor/single.py` before 2026-11-02, not in
// this repository): each struct below names the Python object it mirrors. The binding (`bindings/module.cpp`) fills these
// structs from numpy arrays and checks the shapes once, at the boundary. The core does not check them again.
//
// C++ NOTES FOR THE READER
// - `#pragma once` stops the compiler from reading this header twice when several files include it.
// - `std::array<double, N>` is a fixed-size array that lives inside the object (no heap allocation), knows its size,
//   and can be copied with `=`. We use it for every small fixed vector (a state row, three actuators).
// - `std::vector<T>` is a growable array on the heap. We use it where the length is known only at run time (the
//   runways of an airport, the rows of a record).
// - `using Name = Type;` gives a type a second name. It creates no new type: a `State` IS a `std::array<double, 7>`.
// - `std::int64_t` is a signed integer of exactly 64 bits: the same as numpy's int64 and torch's long.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "autopilot/constants.hpp"

namespace autopilot {

// A geodetic state row: (lat deg, lon deg, alt m MSL, V m/s airspeed, psi rad, gamma rad, mass kg).
// psi is the math heading: east 0, counter-clockwise positive. A positive bank turns left.
// The index of each field is STATE_LAT ... STATE_MASS (constants.hpp).
using State = std::array<double, STATE_SIZE>;

// The three actuators, in the order THRUST, BANK, LOAD: thrust fraction of the installed thrust, bank rad (the
// dynamics' sign), load factor. The same order holds for a command and for the actuators the plant reached.
using Actuators = std::array<double, 3>;

// The drag polar of one airframe: (S m², Cl_max, Cd0, k, stall_threshold, k_stall). This is the row
// `FlightInputs.aero_params[i]` (`flights.flight_inputs`). Under the airframe ``openap`` the row already holds the
// type's OpenAP Cl_max, Cd0 and k: the core never needs to know which airframe filled it.
using Aero = std::array<double, 6>;

// The chart the plant integrates in: (lat0 deg, lon0 deg, alt0 m, heading). This is `FlightInputs.frame_params[i]`.
// The plant reads only the first three. The origin is the airport reference at the airport elevation (D81).
using FrameParams = std::array<double, 4>;

// What the laws asked before the inverse's limits: (track rate deg/s, path-angle rate rad/s, speed rate m/s²).
using Wanted = std::array<double, 3>;

// The executor's parameters and the spec values its laws read. One Config serves every flight of an executor.
// The Python side fills it from `ExecutorParams` and from `Words` / `VocabularySpec`, after it has called
// `ExecutorParams.check(spec, step_s)`; the core does not check the values again.
//
// A `struct` in C++ is a class whose members are public by default: here, a plain bundle of values.
struct Config {
    double cycle_s;                          // ExecutorParams.cycle_s: the control period
    double bank_rate_deg_s;                  // ExecutorParams.bank_rate_deg_s: p, the largest roll rate
    std::array<double, 3> time_constants_s;  // ExecutorParams.time_constants_s: (tau_thrust, tau_bank, tau_load)
    double bank_error_gain;                  // ExecutorParams.bank_error_gain: bank limit <= gain x heading error
                                             // (deg per deg); 0 = no such limit
    double heading_lead_s;                   // VocabularySpec.heading_lead_s: L, the heading word's lead
    double angle_lead_s;                     // VocabularySpec.angle_lead_s: L_gamma, the angle word's lead
    double speed_lead_s;                     // VocabularySpec.speed_lead_s: L_v, the speed word's lead
    double climb_angle_centre_deg;           // VocabularySpec.climb_angle_centre_deg: the climb word's angle
    double lined_up_deg;                     // VocabularySpec.lined_up_deg: the lined-up angle of a crossing (`ends`)
    std::int64_t angle_climb;                // Words.angle_climb: the class index of the climb word
    std::int64_t n_descent;                  // Words.n_descent: the number of descent classes (classes 1..n_descent)
};

// The airport frame the words read positions in (`frame.AirportCharts`, one flight).
struct Chart {
    double lat0_deg;        // the frame's origin latitude
    double lon0_deg;        // the frame's origin longitude
    double m_per_deg_lon;   // metres east per degree of longitude at the origin
    double elevation_m;     // E, the airport elevation (MSL m); the level words are heights above it (D58)
};

// One candidate runway end (`lateral.Runways`, one row). Python pads a batch's runway table with NaN to its widest
// airport. A NaN row stays NaN here: every comparison with NaN is false, so a padded row never ends a flight.
struct Runway {
    double threshold_e_m;    // the threshold in the airport frame, east m
    double threshold_n_m;    // the threshold in the airport frame, north m
    double course_deg;       // the final approach course, compass deg
    double elevation_m;      // the threshold elevation, MSL m
    double landing_limit_m;  // the landing screen's lateral limit (`vocabulary.airport.landing_cross_limit_m`)
    double on_runway_m;      // the runway limit of a crossing of another candidate (`ends.runway_lateral_limit_m`)
};

// The column order of a runway row in the numpy table the binding takes ([B, C, 6] or [C, 6]).
inline constexpr std::int64_t RUNWAY_FIELDS = 6;

// Everything one flight needs at its start. A batch takes one per flight.
struct FlightSetup {
    State initial_state;                // FlightInputs.initial_state[i]: the start state (`flights.start_state`)
    Aero aero;                          // FlightInputs.aero_params[i]
    FrameParams frame;                  // FlightInputs.frame_params[i]
    double max_thrust_n;                // FlightInputs.max_thrust_n[i]: the installed (static) thrust, N
    double bypass_ratio;                // FlightInputs.bypass_ratio[i]: the engines' bypass ratio under the airframe
                                        // ``openap`` (the thrust ceiling falls with speed and height); NaN under
                                        // ``fleet`` (the ceiling is MAX_THRUST_FRACTION)
    Chart chart;                        // AirportCharts, row i
    std::vector<Runway> runways;        // Runways, row i: every candidate of the flight's airport, padding included
    std::array<double, 3> approach_speeds;  // (low m/s, high m/s, MALW kg): the published approach speed window
                                            // (`speed.approach_speeds`); NaN when the type publishes none
    double time_limit_s;                // the flight's time limit, from its own cycle 0
    std::int64_t start_cycle;           // the batch cycle at which the flight starts (0 in a single-aircraft batch)
};

// The words in force at one cycle for one flight (`sentence.WordsNow`, one row).
// The Python speaker decodes the words; the C++ executor takes the decoded values.
struct WordsNow {
    std::int64_t runway;           // R, the runway in force: an index into the flight's runways
    bool go_around;                // G, the go-around state
    double heading_rel_deg;        // the heading word's track relative to the course of R, (-180, 180]
    double level_m;                // T, the level above E; NaN where no_level_off
    bool no_level_off;             // the altitude word "no level-off"
    std::int64_t angle_class;      // the angle column's class: ANGLE_LEVEL, 1..n_descent, or angle_climb
    double angle_deg;              // the class's nominal path angle, descending positive (0 = level)
    double speed_mps;              // the ground-speed target; NaN where unspecified
    bool unspecified;              // the speed word "unspecified": the pilot's own speed
    std::array<std::int64_t, COLUMN_COUNT> issued_step;  // per column: the step its word in force was written at
                                                         // (index COLUMN_RUNWAY ... COLUMN_SPEED)
};

// What the laws read of a state (`frame.Kinematics`, one flight).
struct Kin {
    double e_m;               // east of the airport reference, m
    double n_m;               // north of the airport reference, m
    double height_m;          // geometric MSL height, m
    double speed_mps;         // airspeed, m/s
    double track_deg;         // compass track, [0, 360)
    double gamma_rad;         // path angle, climbing positive
    double ground_speed_mps;  // V cos(gamma) (no wind)
    double mass_kg;           // mass, kg
};

// The flags of one cycle, in the order of LIMIT_NAMES and MODE_NAMES (constants.hpp).
using Limits = std::array<bool, LIMIT_COUNT>;
using Modes = std::array<bool, MODE_COUNT>;

// One flight's record: one row per cycle the flight flew or was held in, from its own cycle 0.
// `states` and `actuators` have one row more: the first row is the start.
struct Record {
    std::vector<State> states;          // [T+1] geodetic, at each cycle boundary
    std::vector<Actuators> commands;    // [T] as sent: thrust fraction, bank, load factor
    std::vector<Actuators> actuators;   // [T+1] what the actuators had reached at each cycle start (after the first
                                        // cycle's thrust fill), then at the last cycle's end
    std::vector<Wanted> wanted;         // [T] what the laws asked before the limits
    std::vector<Limits> limits;         // [T]
    std::vector<Modes> modes;           // [T] after the cycle's law
    std::vector<std::int64_t> runway;   // [T] R during each cycle
    std::vector<double> sentence_s;     // [T] each cycle's sentence time
};

// The batch's record laid out as `executor.Flown`: each flight's rows from its own cycle 0; a later starter's last row
// repeats to the batch's length. Each vector is row-major, flight by flight. The binding turns it into numpy arrays
// with the shapes below and the names of the `Flown` fields.
struct Flown {
    std::int64_t flights = 0;                // B
    std::int64_t rows = 0;                   // T, the cycles recorded (not `Batch::cycles()`, the layout)
    std::vector<double> states;              // [B, T+1, 7]
    std::vector<double> commands;            // [B, T, 3]
    std::vector<double> actuators;           // [B, T+1, 3]
    std::vector<double> wanted;              // [B, T, 3]
    std::vector<std::uint8_t> limits;        // [LIMIT_COUNT, B, T] 0/1: one [B, T] plane per name
    std::vector<std::uint8_t> modes;         // [MODE_COUNT, B, T] 0/1
    std::vector<std::int64_t> runway;        // [B, T]
    std::vector<std::int64_t> done_cycle;    // [B]: the own cycle at whose end the flight was done (see the interface)
    std::vector<double> sentence_s;          // [B, T]
    double cycle_s = 0.0;
};

}  // namespace autopilot
