// Where a flight ends (`ends.py`, D79): the judge's own tests, one flight at a time. The judge reads the same tests on
// the recorded rows afterwards, so the executor stops a flight exactly where the judge will say it ended.
#pragma once

#include "autopilot/types.hpp"

namespace autopilot {

// A threshold plane crossed between a row `before_m` before it and the next row `past_m`.
inline bool plane_crossed(double before_m, double past_m) { return before_m > 0.0 && past_m <= 0.0; }

// A crossing `cross_m` right of the centreline, `off_course_deg` off the course at the row after it.
struct Crossing {
    bool approach;  // an approach crossing of R: G false, lined up, inside the landing limit
    bool other;     // a crossing of another candidate: G false, lined up, inside its runway limit
};
Crossing crossing_ends(double cross_m, double off_course_deg, bool go_around, bool runway_in_force,
                       const Runway& runway, double lined_up_deg);

// Below R's threshold elevation while before R's threshold.
inline bool ground_contact(double before_m, double height_above_threshold_m) {
    return before_m > 0.0 && height_above_threshold_m < 0.0;
}

// The dynamics left: a state not finite, no airspeed, or the stall cut-off.
inline bool dynamics_failure(bool finite, double speed_mps, bool stalled) {
    return !finite || speed_mps <= 0.0 || stalled;
}

}  // namespace autopilot
