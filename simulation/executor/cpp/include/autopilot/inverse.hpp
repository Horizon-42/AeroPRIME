// The exact inverse (`inverse.py`): the laws' rates become bank, load-factor and thrust commands.
//
// WHY AN "INVERSE"
// The laws say how fast the track, the path angle and the speed should change. The point-mass equations say which
// bank, load factor and thrust give those rates — solving them backwards is the inverse. But the actuators lag: a
// command u moves the actuator a only as a -> u + (a - u) e^(-dt/tau) over one cycle. So the inverse asks for the
// command whose LAGGED value lands where it wants ("steering through the lag"), from where each actuator is now.
// The laws read the plant's actuators, as a real autopilot measures the bank and the load factor (vocabulary D293).
//
// THE LIMITS, applied in this order, each recorded when it binds (the `Limits` flags):
//   bank_cap    the bank the wing can hold (the load ceiling) and the spec's largest bank, and the bank's error gain
//   bank_rate   the roll rate p
//   load_factor [LOAD_FACTOR_MIN, LOAD_FACTOR_MAX], the spec's largest normal acceleration and the stall at the speed
//               the cycle ends at
//   thrust_max / thrust_min   the airframe's thrust range
#pragma once

#include "autopilot/types.hpp"

namespace autopilot {

// exp(-cycle / tau) for each actuator: the share of the gap to the command that is still open after one cycle.
Actuators decays(const Config& config);

// The largest load factor the wing gives at the speed the cycle ends at (`inverse.load_ceiling`): the stall load
// factor rho V² S Cl_max / (2 W), at most LOAD_FACTOR_MAX. The end speed is predicted from the thrust now; on
// the first cycle (no thrust set yet) the present speed stands for it.
double load_ceiling(const Kin& kin, double thrust_now, double density, const Aero& aero, double max_thrust_n,
                    double cycle_s);

// The bank limit at that ceiling: a coordinated turn at bank phi needs n = cos(gamma) / cos(phi), so the wing holds
// at most acos(cos(gamma) / ceiling), and never more than `bank_max_rad` (the spec's largest bank).
double bank_limit_rad(double gamma_rad, double ceiling, double bank_max_rad);

// The bank cap of a cycle (`plan`): the wing's and the spec's (`bank_limit_rad`), the bank of the largest turn rate
// atan(V omega_max / g) (Config.turn_rate_max_deg_s, 0 = none), and in a go-around's climb (`go_around_climb`)
// Config.go_around_bank_max_deg (0 = none).
double bank_cap_rad(const Kin& kin, double ceiling, const Config& config, bool go_around_climb);

// The stopping bank (executor design §6.3): the largest bank from which rolling out at the roll rate p, through the
// bank's lag, still ends the turn at the word. `error_deg`: the heading error left; `bank_now`: the
// bank now, whose turn this cycle counts as already flown.
double stop_bank_rad(double error_deg, double bank_now, double speed_mps, const Config& config, double decay_bank);

// The bank command for a track rate (`inverse.bank`).
struct BankStep {
    double command_rad;    // the command sent
    double mean_rad;       // the cycle's mean bank, which the vertical law and the load factor read
    bool bank_cap;
    bool bank_rate;
};
BankStep bank(const Kin& kin, double track_rate_deg_s, double error_deg, double bank_now, double limit_rad,
              const Config& config, double decay_bank);

// The load-factor command for a path-angle rate (`inverse.load`). `normal_accel_max_mps2` > 0 holds the path-angle
// rate within +-a / V first (the spec's largest normal acceleration); 0 is no such limit.
struct LoadStep {
    double wanted;         // the load factor the cycle should end at, within its limits (the speed law reads it)
    double command;
    bool load_factor;
};
LoadStep load(const Kin& kin, double gamma_rate_rad_s, double bank_mean_rad, double load_now, double ceiling,
              double decay_load, double normal_accel_max_mps2);

// The thrust fraction the speed rate needs at that load factor, before its limits (`inverse.thrust_fraction`).
double thrust_fraction(const Kin& kin, double accel_mps2, double load, double density, const Aero& aero,
                       double max_thrust_n);

// One command steered through its lag: the command whose value after one cycle is `wanted`, from `now`.
inline double steer(double wanted, double now, double decay) {
    return (wanted - now * decay) / (1.0 - decay);
}

}  // namespace autopilot
