// An aircraft's speed along its path, changed toward a target at a constant rate and held once reached: how far it
// moves. The separation mask predicts every aircraft with it (`masks/separation/separation.hpp`).
#pragma once

namespace masks {

// How far an aircraft moves in `t` s from `speed` toward `target` at the rate `accel` (m/s²), the target held once
// reached: speed·during + ½·sign(target − speed)·accel·during² + target·max(t − ramp, 0), with ramp = |target −
// speed| / accel and during = min(t, ramp) (`masks.speed.ramp_distance_m` before 2026-11-16).
double ramp_distance(double t, double speed, double target, double accel);

}  // namespace masks
