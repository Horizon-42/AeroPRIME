// The dynamics the executor flies (`plant.py`): the control path's point-mass model on the scaled transport chart,
// with three first-order actuators, integrated by RK4 in steps of at most INTEGRATOR_DT_S.
//
// THE MODEL IN ONE PARAGRAPH
// The aircraft is a point with a mass. Three forces act on it: thrust along the velocity, drag against it, and lift
// perpendicular to it, tilted sideways by the bank angle. The load factor n says how large the lift is in units of the
// weight (n = 1: lift equals weight). The plant does not take thrust, bank and n directly: each is an ACTUATOR that
// moves toward its command with a first-order lag, da/dt = (u - a) / tau, so an engine needs about tau seconds to
// spool. The state is integrated in a local chart (east, north, up and their velocities, scaled to similar sizes so the
// integrator's steps are well conditioned), with the Earth's curvature terms of a WGS-84 ellipsoid.
#pragma once

#include "autopilot/types.hpp"

namespace autopilot {

// The ISA density at an altitude, kg/m³ (the troposphere's law; `torch_dynamics.isa_density`).
double isa_density(double altitude_m);

// The drag at a load factor, and whether the wing stalls (`torch_dynamics.aerodynamic_coefficients`, D = ½ρV²·C_D·S).
struct Polar {
    double drag_n;
    bool stalled;  // the lift coefficient the load factor needs is above Cl_max
};
Polar polar(double load, double speed_mps, double mass_kg, double density, const Aero& aero);

// The maximum thrust available at a true airspeed and an altitude, as a share of the static sea-level maximum
// (`aircraft.openap_performance.max_thrust_share`: OpenAP's turbofan model, Bartel & Young 2008).
double max_thrust_share(double bypass_ratio, double tas_mps, double altitude_m);

// The thrust's lowest and highest share of the static maximum (`inverse.thrust_range`). A NaN bypass ratio is the
// airframe ``fleet``: the fixed box [MIN_THRUST_FRACTION, MAX_THRUST_FRACTION]. A bypass ratio is the airframe
// ``openap``: the same floor and OpenAP's ceiling at this speed and height.
struct ThrustRange {
    double lowest;
    double highest;
};
ThrustRange thrust_range(double bypass_ratio, double speed_mps, double altitude_m);

// One airframe and its chart. The plant holds no flight state: `step` integrates from the state it is given, so one
// Plant can be shared by copies of a flight.
class Plant {
public:
    // `thrust_up_time_constant_s`: the thrust's lag while its command is above it (the engines spool up); the lag of
    // `time_constants_s` while it falls.
    Plant(const Aero& aero, const FrameParams& frame, double max_thrust_n, const Actuators& time_constants_s,
          double thrust_up_time_constant_s);

    struct Step {
        State state;          // the geodetic row at the end
        Actuators actuators;  // what the actuators reached at the end
    };

    // Integrate `duration_s` from `state` and `actuators` under `command` (`plant.Plant.step`). When the dynamics leave
    // the real numbers (a zero speed, a vertical path), the state is NaN except the mass, and the actuators are NaN:
    // what the torch rollout writes. The flight then ends as a dynamics failure.
    // `wind`: (east, north) m/s, held over the step. The state rows are ground velocities; the plant integrates the air
    // velocity (the ground velocity minus the wind) and moves the position at air velocity + wind. A zero wind adds and
    // subtracts exact zeros: the no-wind plant, bit for bit.
    Step step(const State& state, const Actuators& actuators, const Actuators& command, double duration_s,
              const std::array<double, 2>& wind) const;

private:
    // The integrator's state: the scaled chart state (7 values) and the actuators (3).
    using Chart10 = std::array<double, 10>;

    // The time derivative of `s` (its velocity the air velocity) and one classical Runge-Kutta step.
    Chart10 rhs(const Chart10& s, const Actuators& command, const std::array<double, 2>& wind) const;
    Chart10 rk4(const Chart10& s, const Actuators& command, double dt, const std::array<double, 2>& wind) const;

    // Members end in `_`: a common convention that tells a member from a local variable at a glance.
    Aero aero_;
    double lat0_deg_, lon0_deg_, alt0_m_;
    double lat0_rad_, lon0_rad_;
    double max_thrust_n_;
    Actuators taus_;
    double thrust_up_tau_;
};

}  // namespace autopilot
