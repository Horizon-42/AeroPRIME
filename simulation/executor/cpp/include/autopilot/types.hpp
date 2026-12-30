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
#include <memory>
#include <vector>

#include "autopilot/constants.hpp"
#include "terrain/grid.hpp"

namespace autopilot {

// A geodetic state row: (lat deg, lon deg, alt m MSL, V m/s, psi rad, gamma rad, mass kg): the velocity OVER THE
// GROUND (speed, direction, path angle). With no wind (`Config::air_frame` false) it is the airspeed too; in the wind
// the air velocity is the ground velocity minus the wind (`read_state_in_wind`).
// psi is the math direction: east 0, counter-clockwise positive. A positive bank turns left.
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

// The executor's parameters and the spec values its laws read. Each flight holds its own (`executor.variation`: under a
// seed each flight's rates and time constants are its own draw); a batch's flights share the cycle period.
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
    double bank_max_deg;                     // ExecutorParams.bank_max_deg: the largest bank
    double normal_accel_max_mps2;            // ExecutorParams.normal_accel_max_mps2: the largest V |dgamma/dt|;
                                             // 0 = no such limit
    double speed_floor_stall_ratio;          // ExecutorParams.speed_floor_stall_ratio: speed floor / stall speed
    double turn_rate_max_deg_s;              // ExecutorParams.turn_rate_max_deg_s: the largest turn rate; 0 = none
    double longitudinal_accel_max_mps2;      // ExecutorParams.longitudinal_accel_max_mps2: the largest |dV/dt|;
                                             // 0 = none
    double thrust_up_time_constant_s;        // ExecutorParams.thrust_rising_s: the thrust's lag while it rises
    double go_around_bank_max_deg;           // ExecutorParams.go_around_bank_max_deg: the largest bank in a
                                             // go-around's climb; 0 = none
    double capture_accel_mps2;               // ExecutorParams.capture_accel_mps2: the vertical acceleration a level
                                             // class's capture starts at (THE CAPTURE, laws.hpp)
    double step_s;                           // Δ, the instruction step: each word's target is due one step after
                                             // the word is heard (step targets)
    double descent_angle_max_deg;            // VocabularySpec.descent_angle_max_deg: the steepest descent the
                                             // altitude law solves for, over the ground (positive)
    double climb_angle_max_deg;              // VocabularySpec.climb_angle_max_deg: the steepest climb (positive)
    double lined_up_deg;                     // VocabularySpec.lined_up_deg: the lined-up angle of a crossing (`ends`)
    bool air_frame;                          // ExecutorParams.words_frame == "air": the words are air-referenced (a
                                             // heading, an indicated airspeed) and the flight flies in its wind;
                                             // false: a track and a ground speed, no wind
};

// One airport's wind field (`wind.WindField`): the wind (east, north m/s, the direction the air moves TO) on a grid
// of `times` x `heights`, row-major [time][height], NaN where unknown. Read bilinearly; a point outside the grid or with
// an unknown corner throws std::domain_error ("no wind known"). Shared by the flights of the airport (never copied).
struct WindGrid {
    double t0_utc_s;            // the first node's UTC time, s
    double dt_s;                // the time step
    double h0_m;                // the first node's height, MSL m
    double dh_m;                // the height step
    std::int64_t times;
    std::int64_t heights;
    std::vector<double> east;   // [times * heights]
    std::vector<double> north;  // [times * heights]

    std::array<double, 2> at(double utc_s, double height_m) const;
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
    double missed_altitude_m;  // M, the missed approach altitude, MSL m: a go-around climbs under it (`go_around_climb`)
};

// The column order of a runway row in the numpy table the binding takes ([B, C, 7] or [C, 7]).
inline constexpr std::int64_t RUNWAY_FIELDS = 7;

// One airport's ground (`vocabulary.terrain`, the grid's `top_msl` layer, MSL; −inf: none), shared by its flights: it
// owns its values; `grid` reads them (`terrain::GridView`, the lookup procedure mask rule 15 reads too).
struct Ground {
    std::vector<double> values;
    terrain::GridView grid;

    Ground() = default;
    Ground(const Ground&) = delete;             // `grid` points into `values`: a copy would read the original's
    Ground& operator=(const Ground&) = delete;
};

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
    double time_limit_s;                // the flight's time limit, from its own cycle 0
    std::int64_t start_cycle;           // the batch cycle at which the flight starts (0 in a single-aircraft batch)
    double start_utc_s;                 // the UTC time of its own cycle 0 (read only under `Config::air_frame`)
    std::shared_ptr<const WindGrid> wind;  // its airport's wind field; null exactly when not `Config::air_frame`
    std::shared_ptr<const Ground> ground;  // its airport's ground (terrain contact, `ends.hpp`); never null
};

// The words in force at one cycle for one flight (`sentence.WordsNow`, one row).
// The Python speaker decodes the words; the C++ executor takes the decoded values.
struct WordsNow {
    std::int64_t runway;           // R, the runway in force: an index into the flight's runways
    bool go_around;                // G, the go-around state
    double heading_rel_deg;        // the heading word relative to the course of R, (-180, 180]: a track, or a heading
                                   // under `Config::air_frame`
    double angle_deg;              // an angle class's path angle (ground, descending positive); NaN under a level class
    double level_m;                // a level class's level T above E; NaN under an angle class (`laws.hpp`)
    double speed_mps;              // the speed target: a ground speed, or an indicated airspeed under
                                   // `Config::air_frame`
    std::array<std::int64_t, COLUMN_COUNT> issued_step;  // per column: the step its word in force was written at
                                                         // (index COLUMN_RUNWAY ... COLUMN_SPEED)
};

// What the laws read of a state (`frame.Kinematics`, one flight). With no wind the air and the ground fields are equal.
struct Kin {
    double e_m;               // east of the airport reference, m
    double n_m;               // north of the airport reference, m
    double height_m;          // geometric MSL height, m
    double speed_mps;         // the true airspeed, m/s
    double track_deg;         // compass track over the ground, [0, 360)
    double gamma_rad;         // path angle in the air, climbing positive
    double ground_speed_mps;  // the horizontal speed over the ground
    double mass_kg;           // mass, kg
    double heading_deg;       // compass heading (the air velocity's direction), [0, 360)
    double ground_gamma_rad;  // path angle over the ground, climbing positive
    double wind_east_mps;     // the wind the flight is in (0 with no wind)
    double wind_north_mps;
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
