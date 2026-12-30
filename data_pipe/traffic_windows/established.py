"""Whether an aircraft is established on the final. It is a function of one row (one data sample), the same for every
aircraft of a traffic window, commanded or replayed from its record.

An aircraft is established on the final of its runway in force R at a row when:

1. G (the go-around flag) is false: after "go-around" it is not established until a runway word ends G;
2. it is inside the region of the final of R — inside the FAF and the LPV cone (`vocabulary.masks.procedure.Final.inside`), the
   region of the procedure masks and of the rows "on the final" of the prior — or on the course of R outside it:
   beyond the FAF, at most 10 NM before the threshold, within half the cone's full-scale half-width
   (`traffic_scene.final.on_course_outside`, D279);
3. its track is within `traffic_scene.final.ESTABLISHED_MAX_ANGLE_DEG` (20°) of the course of R: 7110.65BB 5-9-2, TBL
   5-9-1, the row for an interception less than 2 NM from the approach gate, which holds inside the FAF; the user kept
   it on the course outside the FAF too (D279) (the landing judge's lined-up angle, 30°, is the table's other row).

The track is the direction of the 2 s displacement before the row (`traffic_windows.motion.motion`), as for every motion of a
scene; an aircraft whose motion is unknown (its row 0) is not established. A row without R in force is not
established. Only the separation judge and the feasibility masks read it; it is not an executor law, and it reads no
later row (not the capture row of the vocabulary) and no executor state.

Design: post_training.md §3 (D31, D92, D279); prior.md §7 (D64, D72); vocabulary.md §6.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from vocabulary.airport import AirportGeometry
from vocabulary.established import established_at
from traffic_windows.recorded import AircraftAt
from traffic_windows.motion import motion
from vocabulary.masks.procedure import Final


def established(aircraft: AircraftAt, geometry: AirportGeometry, finals: Sequence[Final], step_s: float) -> np.ndarray:
    """``[N]`` bool: each aircraft of ``geometry``'s airport established on the final of its R at this row (module
    docstring), its G ``aircraft.go_around``; ``finals`` the airport's finals in the order of the candidate runways."""
    if len(finals) != len(geometry.candidates):
        raise ValueError(f"{geometry.code}: one final for each candidate, in their order")
    moving = motion(aircraft.at, aircraft.before, aircraft.known, step_s)
    out = np.zeros(len(aircraft), dtype=bool)
    judged = (aircraft.runway_index >= 0) & ~aircraft.go_around & moving.known
    for runway in np.unique(aircraft.runway_index[judged]).tolist():     # the aircraft of one runway at once
        k = np.flatnonzero(judged & (aircraft.runway_index == runway))
        out[k] = established_at(finals[runway], geometry.candidates[runway], aircraft.at[k, 0], aircraft.at[k, 1],
                                moving.track_deg[k])
    return out
