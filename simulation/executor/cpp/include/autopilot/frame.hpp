// The dynamics' state read the way the words read a flight (`frame.read_state`, `lateral.relative`).
#pragma once

#include "autopilot/types.hpp"

namespace autopilot {

// A geodetic row read in the airport frame (`frame.read_state`): position east and north of the airport reference in
// metres, the compass track, the ground speed.
// The state read with no wind: the air fields equal the ground fields.
Kin read_state(const State& state, const Chart& chart);
// The state read in the wind (east, north m/s): the air velocity is the ground velocity minus the wind.
Kin read_state_in_wind(const State& state, const Chart& chart, double wind_east_mps, double wind_north_mps);

// A position relative to one runway (`lateral.relative`).
struct Relative {
    double before_m;        // how far before the threshold, along the course (negative: past it)
    double right_m;         // how far right of the centreline
    double off_course_deg;  // ground track minus course, wrapped to [-180, 180)
};
Relative relative(const Kin& kin, const Runway& runway);

}  // namespace autopilot
