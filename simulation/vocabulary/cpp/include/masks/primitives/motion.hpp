// An aircraft's speed along its path, changed toward a target at a constant rate and held once reached: how far it
// moves, its speed, how long it takes, and the least gap between two such aircraft. The separation mask predicts every
// aircraft with `ramp_distance` (`masks/separation/separation.hpp`); the speed masks predict the leader and the
// commanded aircraft with all four (`masks/separation/speed.hpp`). One definition for both.
#pragma once

namespace masks {

// How far an aircraft moves in `t` s from `speed` toward `target` at the rate `accel` (m/s²), the target held once
// reached: speed·during + ½·sign(target − speed)·accel·during² + target·max(t − ramp, 0), with ramp = |target −
// speed| / accel and during = min(t, ramp) (`masks.speed.ramp_distance_m` before 2026-11-16).
double ramp_distance(double t, double speed, double target, double accel);
// The speed at `t` of the same motion.
double ramp_speed(double t, double speed, double target, double accel);
// How long the same motion takes to cover `distance` m; both speeds must be positive (std::invalid_argument).
double ramp_time(double distance, double speed, double target, double accel);
// The least gap from 0 to `crossing` s (rule `least-gap`): `gap0` now, the leader from `leader_speed` toward
// `leader_target`, the other aircraft from `own_speed` toward `own_target`. The gap is a quadratic in each piece
// between 0, the two ramps' ends and `crossing`; its least value is at an end of a piece or where the two speeds are
// equal.
double least_gap(double gap0, double crossing, double leader_speed, double leader_target, double own_speed,
                 double own_target, double accel);

}  // namespace masks
