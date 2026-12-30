#include "autopilot/frame.hpp"

#include <cmath>

#include "autopilot/numeric.hpp"

namespace autopilot {

Kin read_state(const State& state, const Chart& chart) {
    // Structured access by named index: state[STATE_LAT] reads better than state[0] and cannot drift from the Python
    // column order, because the index comes from the generated constants header.
    const double speed = state[STATE_SPEED];
    const double gamma = state[STATE_GAMMA];
    Kin k;
    k.e_m = (state[STATE_LON] - chart.lon0_deg) * chart.m_per_deg_lon;
    k.n_m = (state[STATE_LAT] - chart.lat0_deg) * METRES_PER_DEG_LAT;
    k.height_m = state[STATE_ALT];
    k.speed_mps = speed;
    // psi is the math heading (east 0, counter-clockwise); the compass track is north 0, clockwise: 90 - psi.
    k.track_deg = tremainder(90.0 - degrees(state[STATE_PSI]), 360.0);
    k.gamma_rad = gamma;
    k.ground_speed_mps = speed * std::cos(gamma);
    k.mass_kg = state[STATE_MASS];
    return k;
}

Relative relative(const Kin& kin, const Runway& runway) {
    // Rotate the offset from the threshold into the runway's axes. The course is a compass angle, so the unit vector
    // along it is (sin c, cos c) in (east, north), and the unit vector to its right is (cos c, -sin c).
    const double course = radians(runway.course_deg);
    const double de = kin.e_m - runway.threshold_e_m;
    const double dn = kin.n_m - runway.threshold_n_m;
    const double sin_c = std::sin(course), cos_c = std::cos(course);
    return Relative{-(de * sin_c + dn * cos_c), de * cos_c - dn * sin_c, wrap180(kin.track_deg - runway.course_deg)};
}

}  // namespace autopilot
