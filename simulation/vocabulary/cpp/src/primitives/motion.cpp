// The motion primitives (header: `masks/primitives/motion.hpp`), written in numpy's order (left to right).

#include "masks/primitives/motion.hpp"

#include <cmath>

#include "masks/primitives/numeric.hpp"

namespace masks {

// `ramp_distance_m`: speed * during + 0.5 * sign(target − speed) * accel * during ** 2 + target * max(t − ramp, 0)
double ramp_distance(double t, double speed, double target, double accel) {
    const double ramp = std::abs(target - speed) / accel;
    const double during = minimum(t, ramp);
    return speed * during + 0.5 * sign(target - speed) * accel * (during * during) + target * maximum(t - ramp, 0.0);
}

}  // namespace masks
