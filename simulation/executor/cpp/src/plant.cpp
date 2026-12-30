// The plant. Each formula is written in the same order of operations as the Python executor it was translated from,
// because floating-point arithmetic is not associative: (a * b) * c and a * (b * c) can differ in the last bit, and
// the conformance check compares tracks at 1e-6 m. C++ evaluates `a * b * c` left to right, as Python does, so a formula
// copied term by term keeps its rounding. The compiler is told not to fuse a multiply and an add (CMakeLists.txt).
#include "autopilot/plant.hpp"

#include <cmath>

#include "autopilot/numeric.hpp"

namespace autopilot {

double isa_density(double altitude_m) {
    const double temperature = ISA_T0_K - ISA_LAPSE_K_PER_M * altitude_m;
    return ISA_RHO0_KG_M3 * std::pow(temperature / ISA_T0_K, ISA_DENSITY_EXPONENT);
}

Polar polar(double load, double speed_mps, double mass_kg, double density, const Aero& aero) {
    // C++17 "structured bindings": unpack the six values of the array into named constants in one line.
    const auto [area, cl_max, cd0, induced_k, stall_threshold, k_stall] = aero;
    // The lift coefficient the load factor needs: lift = n W = q S C_L, with q = rho V² / 2.
    const double cl_required = load * mass_kg * GRAVITY_MPS2 / (0.5 * density * area * (speed_mps * speed_mps));
    const double ratio = cl_required / cl_max;
    const bool stalled = ratio > 1.0;
    const double cl = stalled ? cl_max : cl_required;
    // Past `stall_threshold` of Cl_max the drag rises smoothly (a smoothstep) toward `k_stall` at the stall.
    const double stall_fraction = tmin(ratio, 1.0);
    const double transition = tclamp((stall_fraction - stall_threshold) / (1.0 - stall_threshold), 0.0, 1.0);
    const double smooth = (transition * transition) * (3.0 - 2.0 * transition);
    const double stall_drag = ratio > stall_threshold ? smooth * k_stall : 0.0;
    // The parabolic polar: C_D = C_D0 + k C_L² (+ the stall's rise).
    const double cd = cd0 + induced_k * (cl * cl) + stall_drag;
    return Polar{0.5 * density * (speed_mps * speed_mps) * cd * area, stalled};
}

double max_thrust_share(double bypass_ratio, double tas_mps, double altitude_m) {
    // MIRROR of `aircraft.openap_performance.max_thrust_share` (Python, FLOAT_OPERATIONS): the formula's own numbers
    // cannot be imported, so they are copied; `tests/test_executor_cpp.py` checks this function against the Python one
    // on many inputs. `at_least(x, low)` is Python's max(x, low): x when it is NaN.
    auto at_least = [](double x, double low) { return low > x ? low : x; };  // a lambda: a small unnamed function
    const double temperature = at_least(OPENAP_T0 + OPENAP_BETA * altitude_m, 216.65);
    const double density = OPENAP_RHO0 * std::pow(temperature / OPENAP_T0, 4.256848030018761) *
                           std::exp(-at_least(altitude_m - 11000.0, 0.0) / 6341.552161);
    const double pressure_ratio = density * OPENAP_R * temperature / OPENAP_P0;
    const double mach = tas_mps / OPENAP_A0;
    const double g0 = 0.0606 * bypass_ratio + 0.6337;
    const double p2 = std::pow(pressure_ratio, 2.0), p3 = std::pow(pressure_ratio, 3.0);
    const double a = -0.4327 * p2 + 1.3855 * pressure_ratio + 0.0472;
    const double z = 0.9106 * p3 - 1.7736 * p2 + 1.8697 * pressure_ratio;
    const double x = 0.1377 * p3 - 0.4374 * p2 + 1.3003 * pressure_ratio;
    return (a - 0.377 * (1 + bypass_ratio) / std::sqrt((1 + 0.82 * bypass_ratio) * g0) * z * mach +
            (0.23 + 0.19 * std::sqrt(bypass_ratio)) * x * std::pow(mach, 2.0));
}

ThrustRange thrust_range(double bypass_ratio, double speed_mps, double altitude_m) {
    if (std::isnan(bypass_ratio)) return ThrustRange{MIN_THRUST_FRACTION, MAX_THRUST_FRACTION};
    return ThrustRange{MIN_THRUST_FRACTION, max_thrust_share(bypass_ratio, speed_mps, altitude_m)};
}

// A constructor's "member initializer list" (after the colon) builds each member before the body runs. Members are
// built in the order they are DECLARED in the class, not the order written here; keep both orders the same.
Plant::Plant(const Aero& aero, const FrameParams& frame, double max_thrust_n, const Actuators& time_constants_s,
             double thrust_up_time_constant_s)
    : aero_(aero),
      lat0_deg_(frame[0]),
      lon0_deg_(frame[1]),
      alt0_m_(frame[2]),
      lat0_rad_(radians(frame[0])),
      lon0_rad_(radians(frame[1])),
      max_thrust_n_(max_thrust_n),
      taus_(time_constants_s),
      thrust_up_tau_(thrust_up_time_constant_s) {}

Plant::Chart10 Plant::rhs(const Chart10& s, const Actuators& command, const std::array<double, 2>& wind) const {
    // Unscale the chart state. CHART_UNITS brings every value near 1, which suits the integrator; the physics works
    // in metres and seconds.
    const double north = s[1] * CHART_UNITS[1];
    const double up = s[2] * CHART_UNITS[2];
    const double ve = s[3] * CHART_UNITS[3];
    const double vn = s[4] * CHART_UNITS[4];
    const double vu = s[5] * CHART_UNITS[5];
    const double mass = s[6] * CHART_UNITS[6];
    const double fraction = s[7], bank = s[8], load = s[9];  // the actuators are not scaled
    const double thrust = fraction * max_thrust_n_;

    // The WGS-84 radii of curvature at this latitude: east-west (N, "prime vertical") and north-south (M, "meridian").
    const double lat_rad = lat0_rad_ + north / WGS84_A;
    const double altitude = alt0_m_ + up;
    const double sin_lat = std::sin(lat_rad);
    const double denominator = 1.0 - WGS84_E2 * (sin_lat * sin_lat);
    const double radius_n = WGS84_A / std::sqrt(denominator);
    const double radius_m = WGS84_A * (1.0 - WGS84_E2) / std::pow(denominator, 1.5);

    // Airspeed, path angle gamma and heading psi from the air velocity's components.
    const double horizontal = std::sqrt(ve * ve + vn * vn);
    const double speed = std::sqrt(horizontal * horizontal + vu * vu);
    const double cos_gamma = horizontal / speed, sin_gamma = vu / speed;
    const double cos_psi = ve / horizontal, sin_psi = vn / horizontal;

    // Forces per unit mass. A stalled wing gives only Cl_max's lift, whatever load factor is commanded.
    const double density = isa_density(altitude);
    const Polar p = polar(load, speed, mass, density, aero_);
    const double area = aero_[0], cl_max = aero_[1];
    const double realized = p.stalled ? (0.5 * density * (speed * speed) * cl_max * area / (mass * GRAVITY_MPS2)) : load;
    const double speed_rate = (thrust - p.drag_n) / mass - GRAVITY_MPS2 * sin_gamma;   // along the velocity
    const double lift_up = GRAVITY_MPS2 * (realized * std::cos(bank) - cos_gamma);       // up, normal to the velocity
    const double lift_side = GRAVITY_MPS2 * realized * std::sin(bank);                   // sideways (positive: left)
    // The three accelerations rotated into (east, north, up).
    const double force_e = speed_rate * (cos_gamma * cos_psi) + lift_up * (-sin_gamma * cos_psi) + lift_side * -sin_psi;
    const double force_n = speed_rate * (cos_gamma * sin_psi) + lift_up * (-sin_gamma * sin_psi) + lift_side * cos_psi;
    const double force_u = speed_rate * sin_gamma + lift_up * cos_gamma + lift_side * 0.0;

    // The local frame turns as the aircraft moves over the curved Earth: the transport rate omega (of the ground
    // velocity), and the apparent acceleration omega x v that a frame turning with the aircraft adds.
    const double ge = ve + wind[0], gn = vn + wind[1];
    const double o_e = -gn / (radius_m + altitude);
    const double o_n = ge / (radius_n + altitude);
    const double o_u = ge * std::tan(lat_rad) / (radius_n + altitude);
    const double cross_e = o_n * vu - o_u * vn;
    const double cross_n = o_u * ve - o_e * vu;
    const double cross_u = o_e * vn - o_n * ve;
    // Positions: the chart's east and north move at the ground speed scaled to the chart's origin latitude.
    const double east_rate = ge * (WGS84_A * std::cos(lat0_rad_) / ((radius_n + altitude) * std::cos(lat_rad)));
    const double north_rate = gn * WGS84_A / (radius_m + altitude);

    const std::array<double, 7> rate = {east_rate, north_rate, vu, force_e - cross_e, force_n - cross_n,
                                        force_u - cross_u, 0.0};
    Chart10 out;
    for (int i = 0; i < 7; ++i) out[i] = rate[i] / CHART_UNITS[i];
    // The actuators: first-order lags toward the command; the thrust's lag is the rising one while it rises.
    for (int i = 0; i < 3; ++i) out[7 + i] = (command[i] - s[7 + i]) / taus_[i];
    if (command[0] > s[7]) out[7] = (command[0] - s[7]) / thrust_up_tau_;
    return out;
}

Plant::Chart10 Plant::rk4(const Chart10& s, const Actuators& command, double dt,
                          const std::array<double, 2>& wind) const {
    // The classical fourth-order Runge-Kutta step: four slopes, at the start, twice at the middle and at the end,
    // weighted 1-2-2-1. Its error per step is of order dt⁵.
    const double half = 0.5 * dt;
    const Chart10 k1 = rhs(s, command, wind);
    Chart10 probe;
    for (int i = 0; i < 10; ++i) probe[i] = s[i] + half * k1[i];
    const Chart10 k2 = rhs(probe, command, wind);
    for (int i = 0; i < 10; ++i) probe[i] = s[i] + half * k2[i];
    const Chart10 k3 = rhs(probe, command, wind);
    for (int i = 0; i < 10; ++i) probe[i] = s[i] + dt * k3[i];
    const Chart10 k4 = rhs(probe, command, wind);
    const double sixth = dt / 6.0;
    Chart10 out;
    for (int i = 0; i < 10; ++i) out[i] = s[i] + sixth * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    return out;
}

Plant::Step Plant::step(const State& state, const Actuators& actuators, const Actuators& command,
                        double duration_s, const std::array<double, 2>& wind) const {
    const double lat = state[STATE_LAT], lon = state[STATE_LON], alt = state[STATE_ALT];
    const double speed = state[STATE_SPEED], psi = state[STATE_PSI], gamma = state[STATE_GAMMA];
    const double mass = state[STATE_MASS];

    // The geodetic row into the scaled chart; its velocity is the air's (the row's ground velocity minus the wind).
    const double cos_gamma = std::cos(gamma);
    const std::array<double, 7> chart = {(radians(lon) - lon0_rad_) * WGS84_A * std::cos(lat0_rad_),
                                         (radians(lat) - lat0_rad_) * WGS84_A,
                                         alt - alt0_m_,
                                         speed * cos_gamma * std::cos(psi) - wind[0],
                                         speed * cos_gamma * std::sin(psi) - wind[1],
                                         speed * std::sin(gamma),
                                         mass};
    Chart10 s;
    for (int i = 0; i < 7; ++i) s[i] = chart[i] / CHART_UNITS[i];
    for (int i = 0; i < 3; ++i) s[7 + i] = actuators[i];

    // ceil(duration / dt_cap) steps of min(the rest, dt_cap).
    const auto steps = static_cast<long>(std::ceil(duration_s / INTEGRATOR_DT_S));
    for (long local = 0; local < steps; ++local)
        s = rk4(s, command, tmin(tclamp(duration_s - local * INTEGRATOR_DT_S, 0.0), INTEGRATOR_DT_S), wind);

    // Back from the chart to a geodetic row, its velocity the ground's again.
    const double east = s[0] * CHART_UNITS[0], north = s[1] * CHART_UNITS[1], up = s[2] * CHART_UNITS[2];
    const double ve = s[3] * CHART_UNITS[3] + wind[0], vn = s[4] * CHART_UNITS[4] + wind[1];
    const double vu = s[5] * CHART_UNITS[5];
    const double horizontal = std::sqrt(ve * ve + vn * vn);
    Step out;
    out.state = {lat0_deg_ + degrees(north / WGS84_A),
                 lon0_deg_ + degrees(east / (WGS84_A * std::cos(lat0_rad_))),
                 alt0_m_ + up,
                 std::sqrt(horizontal * horizontal + vu * vu),
                 std::atan2(vn, ve),
                 std::atan2(vu, horizontal),
                 s[6] * CHART_UNITS[6]};
    out.actuators = {s[7], s[8], s[9]};
    // The dynamics left the real numbers (Python raised an arithmetic error there; torch wrote NaN): every value NaN
    // but the mass, whose rate is zero.
    if (!all_finite(out.state) || !all_finite(out.actuators)) {
        out.state = {NaN, NaN, NaN, NaN, NaN, NaN, mass};
        out.actuators = {NaN, NaN, NaN};
    }
    return out;
}

}  // namespace autopilot
