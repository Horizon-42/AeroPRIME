#include "autopilot/ends.hpp"

#include <cmath>

namespace autopilot {

Crossing crossing_ends(double cross_m, double off_course_deg, bool go_around, bool runway_in_force,
                       const Runway& runway, double lined_up_deg) {
    // While a go-around is in force no crossing is an event (D33): the aircraft flies over the runway and on.
    const bool flying = !go_around && std::fabs(off_course_deg) <= lined_up_deg;
    return Crossing{runway_in_force && flying && std::fabs(cross_m) <= runway.landing_limit_m,
                    !runway_in_force && flying && std::fabs(cross_m) <= runway.on_runway_m};
}

}  // namespace autopilot
