#include "autopilot/inverse.hpp"

#include <cmath>

#include "autopilot/numeric.hpp"
#include "autopilot/plant.hpp"

namespace autopilot {

Actuators decays(const Config& config) {
    Actuators out;
    for (int i = 0; i < 3; ++i) out[i] = std::exp(-config.cycle_s / config.time_constants_s[i]);
    return out;
}

// Thesis: n_up, the upper load-factor limit (design symbols.md).
double load_ceiling(const Kin& kin, double thrust_now, double density, const Aero& aero, double max_thrust_n,
                    double cycle_s) {
    const double speed = kin.speed_mps, mass = kin.mass_kg;
    double end_speed;
    if (std::isnan(thrust_now)) {
        end_speed = speed;
    } else {
        // The speed rate at the thrust now and the drag at the most the wing gives now.
        const double most =
            tmin(0.5 * density * (speed * speed) * aero[0] * aero[1] / (mass * GRAVITY_MPS2), LOAD_FACTOR_MAX);
        const double drag_now = polar(most, speed, mass, density, aero).drag_n;
        const double rate_now = (thrust_now * max_thrust_n - drag_now) / mass - GRAVITY_MPS2 * std::sin(kin.gamma_rad);
        end_speed = speed + rate_now * cycle_s;
    }
    return tmin(0.5 * density * (end_speed * end_speed) * aero[0] * aero[1] / (mass * GRAVITY_MPS2), LOAD_FACTOR_MAX);
}

double bank_limit_rad(double gamma_rad, double ceiling, double bank_max_rad) {
    return tclamp(std::acos(tclamp(std::cos(gamma_rad) / ceiling, -INF, 1.0)), -INF, bank_max_rad);
}

double bank_cap_rad(const Kin& kin, double ceiling, const Config& config, bool go_around_climb) {
    double cap = bank_limit_rad(kin.gamma_rad, ceiling, radians(config.bank_max_deg));
    // A coordinated turn at bank phi turns at g tan(phi) / V: the largest turn rate caps the bank at atan(V omega / g).
    if (config.turn_rate_max_deg_s > 0.0)
        cap = tmin(cap, std::atan(kin.speed_mps * radians(config.turn_rate_max_deg_s) / GRAVITY_MPS2));
    if (go_around_climb && config.go_around_bank_max_deg > 0.0) cap = tmin(cap, radians(config.go_around_bank_max_deg));
    return cap;
}

double stop_bank_rad(double error_deg, double bank_now, double speed_mps, const Config& config,
                     double decay_bank) {
    const double dt = config.cycle_s, tau = config.time_constants_s[BANK];
    const double roll = radians(config.bank_rate_deg_s);
    const double p_mean = roll * tau * (1.0 - decay_bank) / dt;  // the mean roll rate through the bank's lag
    const double error_rad = radians(std::fabs(error_deg));
    const double turning = GRAVITY_MPS2 * std::tan(std::fabs(bank_now)) / speed_mps * dt;  // turned this cycle anyway
    const bool toward = tsign(-error_deg) == tsign(bank_now);
    const double left = toward ? tclamp(error_rad - turning, 0.0) : error_rad + turning;
    // Rolled out from phi at the mean rate p, the track turns -g ln(cos phi) / (V p) further: the phi whose roll-out
    // turns exactly the error left.
    return std::acos(std::exp(-left * speed_mps * p_mean / GRAVITY_MPS2));
}

BankStep bank(const Kin& kin, double track_rate_deg_s, double error_deg, double bank_now, double limit_rad,
              const Config& config, double decay_bank) {
    const double dt = config.cycle_s, tau = config.time_constants_s[BANK];
    const double speed = kin.speed_mps;
    // The bank's error gain: near the heading word, no steeper bank than gain x the error left.
    if (config.bank_error_gain > 0.0) limit_rad = tmin(limit_rad, radians(config.bank_error_gain * std::fabs(error_deg)));
    // A coordinated turn: track rate = g tan(phi) / V, so phi = atan(V omega / g). The dynamics' bank is positive to
    // the LEFT while a positive compass track rate turns RIGHT, hence the minus.
    const double wanted = -std::atan(speed * radians(track_rate_deg_s) / GRAVITY_MPS2);
    const double capped = tmin(tmax(wanted, -limit_rad), limit_rad);
    const double roll = radians(config.bank_rate_deg_s);
    const double stop = stop_bank_rad(error_deg, bank_now, speed, config, decay_bank);
    const double target = tsign(capped) * tmin(std::fabs(capped), stop);
    // Roll toward the target at no more than p, steering through the bank's lag.
    const double rate = tclamp((target - bank_now) / dt, -roll, roll);
    const double rolled = bank_now + tau * rate;
    const double command = tmin(tmax(rolled, -limit_rad), limit_rad);
    const double bank_end = command + (bank_now - command) * decay_bank;
    return BankStep{command, 0.5 * (bank_now + bank_end), capped != wanted || command != rolled,
                    std::fabs(target - bank_now) > roll * dt};
}

// Thesis: bank_mean_rad is μ̄, the mean bank over the cycle (design symbols.md).
LoadStep load(const Kin& kin, double gamma_rate_rad_s, double bank_mean_rad, double load_now, double ceiling,
              double decay_load, double normal_accel_max_mps2) {
    // The largest normal acceleration a bounds the path-angle rate: V |dgamma/dt| <= a (0: no such bound).
    const bool bounded = normal_accel_max_mps2 > 0.0;
    const double most = bounded ? normal_accel_max_mps2 / kin.speed_mps : INF;
    const double rate = bounded ? tclamp(gamma_rate_rad_s, -most, most) : gamma_rate_rad_s;
    // The path-angle equation solved for n: V dgamma/dt = g (n cos(phi) - cos(gamma)).
    const double solved = (rate * kin.speed_mps / GRAVITY_MPS2 + std::cos(kin.gamma_rad)) / std::cos(bank_mean_rad);
    const double wanted = tmin(tclamp(solved, LOAD_FACTOR_MIN), ceiling);
    const double steered = steer(wanted, load_now, decay_load);
    const double command = tclamp(steered, LOAD_FACTOR_MIN, LOAD_FACTOR_MAX);
    return LoadStep{wanted, command, (bounded && rate != gamma_rate_rad_s) || wanted != solved || command != steered};
}

double thrust_fraction(const Kin& kin, double accel_mps2, double load, double density, const Aero& aero,
                       double max_thrust_n) {
    // The speed equation solved for T: m dV/dt = T - D - m g sin(gamma).
    const double drag = polar(load, kin.speed_mps, kin.mass_kg, density, aero).drag_n;
    return (kin.mass_kg * (accel_mps2 + GRAVITY_MPS2 * std::sin(kin.gamma_rad)) + drag) / max_thrust_n;
}

}  // namespace autopilot
