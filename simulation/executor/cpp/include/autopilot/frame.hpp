// The dynamics' state read the way the words read a flight (`frame.read_state`, `lateral.relative`).
#pragma once

#include "autopilot/types.hpp"

namespace autopilot {

// A geodetic row read in the airport frame (`frame.read_state`): position east and north of the airport reference in
// metres, the compass track, the ground speed.
Kin read_state(const State& state, const Chart& chart);

// A position relative to one runway (`lateral.relative`).
struct Relative {
    double before_m;        // how far before the threshold, along the course (negative: past it)
    double right_m;         // how far right of the centreline
    double off_course_deg;  // track minus course, wrapped to [-180, 180)
};
Relative relative(const Kin& kin, const Runway& runway);

}  // namespace autopilot
