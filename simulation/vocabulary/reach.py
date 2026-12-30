"""The vertical reach of one step: how a path angle turns and what height it reaches, the stop point, and the
angle law with the angles an angle class may say (notes/two_tier4_offset_stage_b_handover.zh.md §2.2–§2.4). The model has one
definition, in C++ (`simulation/vocabulary/cpp/include/reach/reach.hpp`): the masks (grammar rule 3's [L, U]) and the executor's altitude law include it; this module is its Python face, for the
closed-loop corrector and the labeller.

THE MODEL. From the path angle flown now, the path angle turns to the angle wanted at the largest rate the normal
acceleration allows, a / V (V the ground speed; a = 0: at once), then holds it; the height falls by the ground run times
the tangent of the path angle. Angles are degrees, descending positive (a climb negative), in the ground frame; heights
are metres on any one datum (the callers: above the airport elevation E).

Every function takes scalars or ``[N]`` arrays (broadcast together) and returns the same shape: a float for scalars.
"""

from __future__ import annotations

import numpy as np

from vocabulary.grammar import cpp


def _arrays(*values) -> tuple[bool, list[np.ndarray]]:
    """Whether every value is a scalar, and the values as float64 ``[N]`` arrays broadcast together."""
    scalar = all(np.ndim(v) == 0 for v in values)
    arrays = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in values))
    return scalar, [np.ascontiguousarray(a) for a in arrays]


def _out(scalar: bool, value: np.ndarray):
    return float(value[0]) if scalar else value


def reached_height_m(height_m, ground_speed_mps, path_angle_deg, angle_deg, seconds: float,
                     normal_accel_max_mps2: float):
    """The height after ``seconds`` of flying ``angle_deg`` from ``path_angle_deg`` at ``ground_speed_mps``, from
    ``height_m`` (THE MODEL)."""
    scalar, (h, v, g, a) = _arrays(height_m, ground_speed_mps, path_angle_deg, angle_deg)
    return _out(scalar, cpp.reached_height_m(h, v, g, a, float(seconds), float(normal_accel_max_mps2)))


def step_angles_deg(ground_speed_mps, path_angle_deg, seconds: float, normal_accel_max_mps2: float,
                    angles_deg: tuple[float, float]):
    """(lowest, steepest): the angles one step of ``seconds`` may end at — turned from ``path_angle_deg`` by at most what
    the normal acceleration turns in it, within ``angles_deg`` (lowest, steepest: `VocabularySpec.flyable_angles_deg`);
    the ends win where the two do not meet."""
    scalar, (v, g) = _arrays(ground_speed_mps, path_angle_deg)
    lowest, steepest = cpp.step_angles_deg(v, g, float(seconds), float(normal_accel_max_mps2), *map(float, angles_deg))
    return _out(scalar, lowest), _out(scalar, steepest)


def reach_m(height_m, ground_speed_mps, path_angle_deg, seconds: float, normal_accel_max_mps2: float,
            angles_deg: tuple[float, float]):
    """(L, U): the heights one step of ``seconds`` can reach — the steepest and the lowest of `step_angles_deg` flown
    from ``height_m`` (THE MODEL)."""
    scalar, (h, v, g) = _arrays(height_m, ground_speed_mps, path_angle_deg)
    lower, upper = cpp.reach_m(h, v, g, float(seconds), float(normal_accel_max_mps2), *map(float, angles_deg))
    return _out(scalar, lower), _out(scalar, upper)


def stop_height_m(height_m, ground_speed_mps, path_angle_deg, normal_accel_max_mps2: float):
    """THE STOP POINT (stage B handover §2.4): the height where each aircraft ends if it levels off now, its path angle
    turned to 0 at a / V (THE MODEL)."""
    scalar, (h, v, g) = _arrays(height_m, ground_speed_mps, path_angle_deg)
    return _out(scalar, cpp.stop_height_m(h, v, g, float(normal_accel_max_mps2)))


def ramp_height_m(height_m, ground_speed_mps, path_angle_deg, angle_deg, seconds: float):
    """THE ANGLE LAW (`reach.hpp`): the height after the ramp of ``seconds`` from ``path_angle_deg`` to ``angle_deg``
    at ``ground_speed_mps``, from ``height_m``."""
    scalar, (h, v, g, a) = _arrays(height_m, ground_speed_mps, path_angle_deg, angle_deg)
    return _out(scalar, cpp.ramp_height_m(h, v, g, a, float(seconds)))


def angle_interval_deg(height_m, ground_speed_mps, path_angle_deg, seconds: float, normal_accel_max_mps2: float,
                       angles_deg: tuple[float, float], bounds_m):
    """(lowest, steepest): the path angles an angle class may say — those of `step_angles_deg` whose ramp
    (`ramp_height_m`) and stop point after it stay within ``bounds_m`` (floor, ceiling; NaN: no bound). None:
    (+inf, -inf)."""
    scalar, (h, v, g, floor, ceiling) = _arrays(height_m, ground_speed_mps, path_angle_deg, *bounds_m)
    lowest, steepest = cpp.angle_interval_deg(h, v, g, float(seconds), float(normal_accel_max_mps2),
                                              *map(float, angles_deg), floor, ceiling)
    return _out(scalar, lowest), _out(scalar, steepest)
