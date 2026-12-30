"""Whether aircraft are established on the final of one candidate runway, from their positions and tracks: the rule of
`traffic_windows.established` (its module docstring: rules 2 and 3) on arrays, for any number of points. The separation
judge of a traffic window reads it through `traffic_windows.established`, and the separation mask
(`vocabulary.masks.separation`) on predicted points; the one definition of both.

Design: post_training.md §3 (D31, D92, D279); training.md §5 (the separation mask, D310).
"""

from __future__ import annotations

import numpy as np

from traffic_scene.final import ESTABLISHED_MAX_ANGLE_DEG, on_course_outside
from vocabulary.airport import RunwayCandidate, relative_to_runway
from vocabulary.masks.procedure import Final
from vocabulary.words import wrap180


def established_at(final: Final, candidate: RunwayCandidate, e_m, n_m, track_deg) -> np.ndarray:
    """Each point ``(e_m, n_m)`` (any shape, broadcast with ``track_deg``) established on ``final``, the final of
    ``candidate`` (the runway in force): its track within `ESTABLISHED_MAX_ANGLE_DEG` of the course, and inside the
    region of the final (`Final.inside`) or on the course outside it (`traffic_scene.final.on_course_outside`). G and a
    runway in force are the caller's."""
    e, n, track = np.broadcast_arrays(np.asarray(e_m, dtype=np.float64), np.asarray(n_m, dtype=np.float64),
                                      np.asarray(track_deg, dtype=np.float64))
    lined = np.abs(wrap180(track - candidate.course_deg)) <= ESTABLISHED_MAX_ANGLE_DEG
    relative = relative_to_runway(e, n, 0.0, 0.0, candidate)
    outside = on_course_outside(relative.before_threshold_m, relative.right_of_course_m, final.faf_m, final.cone)
    return lined & (final.inside(e, n) | outside)
