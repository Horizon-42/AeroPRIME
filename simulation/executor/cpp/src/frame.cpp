#include "autopilot/frame.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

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
    k.heading_deg = k.track_deg;
    k.ground_gamma_rad = gamma;
    k.wind_east_mps = 0.0;
    k.wind_north_mps = 0.0;
    return k;
}

Kin read_state_in_wind(const State& state, const Chart& chart, double wind_east_mps, double wind_north_mps) {
    Kin k = read_state(state, chart);
    const double speed = state[STATE_SPEED], gamma = state[STATE_GAMMA], psi = state[STATE_PSI];
    const double air_e = speed * std::cos(gamma) * std::cos(psi) - wind_east_mps;
    const double air_n = speed * std::cos(gamma) * std::sin(psi) - wind_north_mps;
    const double up = speed * std::sin(gamma);
    const double horizontal = std::sqrt(air_e * air_e + air_n * air_n);
    k.speed_mps = std::sqrt(horizontal * horizontal + up * up);
    k.gamma_rad = std::atan2(up, horizontal);
    k.heading_deg = tremainder(90.0 - degrees(std::atan2(air_n, air_e)), 360.0);
    k.wind_east_mps = wind_east_mps;
    k.wind_north_mps = wind_north_mps;
    return k;
}

std::array<double, 2> WindGrid::at(double utc_s, double height_m) const {
    // The same reading as `wind.WindField.at`: the cell's corners, weights a (time) and b (height).
    const double x = (utc_s - t0_utc_s) / dt_s, y = (height_m - h0_m) / dh_m;
    const bool inside = x >= 0.0 && x <= static_cast<double>(times - 1) && y >= 0.0 &&
                        y <= static_cast<double>(heights - 1);
    if (!inside) throw std::domain_error("no wind known: t = " + std::to_string(utc_s) + " s, h = " +
                                         std::to_string(height_m) + " m is outside the wind field");
    const auto i = static_cast<std::int64_t>(tclamp(std::floor(x), 0.0, static_cast<double>(times - 2)));
    const auto j = static_cast<std::int64_t>(tclamp(std::floor(y), 0.0, static_cast<double>(heights - 2)));
    const double a = x - static_cast<double>(i), b = y - static_cast<double>(j);
    std::array<double, 2> out{};
    const std::vector<double>* fields[2] = {&east, &north};
    for (int c = 0; c < 2; ++c) {
        const std::vector<double>& f = *fields[c];
        const double f00 = f[i * heights + j], f10 = f[(i + 1) * heights + j];
        const double f01 = f[i * heights + j + 1], f11 = f[(i + 1) * heights + j + 1];
        if (std::isnan(f00) || std::isnan(f10) || std::isnan(f01) || std::isnan(f11))
            throw std::domain_error("no wind known: t = " + std::to_string(utc_s) + " s, h = " +
                                    std::to_string(height_m) + " m has an unknown node");
        out[c] = (1 - a) * (1 - b) * f00 + a * (1 - b) * f10 + (1 - a) * b * f01 + a * b * f11;
    }
    return out;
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
