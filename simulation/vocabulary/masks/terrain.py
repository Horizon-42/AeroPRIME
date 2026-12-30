"""Procedure mask rule 15, the terrain floor (`contracts.Rule.TERRAIN`; plan `docs/learning/ts_transformer/two_tier/
notes/flow_and_terrain_mask.zh.md` §2.4, the user 2026-11-21): its numbers; the C++ rule reads each aircraft's airport's
``floor_msl`` layer, m above E (`vocabulary.terrain.grid_stack`). Torch-free.

THE RULE (C++ `procedure.cpp` `terrain_*`): a heading word's look-ahead floor F(h) is the highest cell along its straight
run of `HORIZON_S` (sampled every `SAMPLE_M`) from the aircraft; "unchanged"'s run is along its present track. Outside
the final's region, a heading word h is not said where F(h) is above both the aircraft's height and its level in force
(on the aircraft's first row, which cannot say "unchanged", the word nearest its present track is kept where this
removes every heading word the other rules permit; the user 2026-11-22); the floor that binds (`floor_m`: rules 2, 6, 11) is raised to F of the row's heading word once it is drawn (the
speaker draws the heading, then the altitude and angle masks for it; the user 2026-11-21); before the draw, to the
highest F(h) over the heading words every heading rule permits, "unchanged" included (the two masks differ both
ways: `procedure` module docstring, rule 15).

RULE 16 (`contracts.Rule.TERRAIN_TABLE`, only with 15; design note `docs/learning/ts_transformer/two_tier/notes/
terrain_lookahead_table.zh.md`, the user 2026-11-22): F(h) read from the airport's look-ahead table — the highest
floor over every straight run from any point of the aircraft's cell, in a direction of the run's sector of
`SECTOR_DEG`, no longer than the first of `TIERS_M` at or above the run's length (C++ `terrain/lookahead.hpp`). Each
such set holds the sampled run, so the table's F is at or above rule 15's: the heading column blocks every word rule 15
blocks (but a first row's kept word), and a drawn heading's floor is at or above rule 15's (before the draw the highest over the headings still
permitted may be lower: a heading rule 15 raised the floor for may be blocked now). A run longer than the last tier is
sampled as under rule 15. The table is built once for each airport when a loop's context is opened
(`with_lookahead`), before its speakers are forked: they share it.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING, Mapping

import numpy as np

from vocabulary import _masks_cpp as cpp
from vocabulary.terrain import CELL_M, LookaheadTable

if TYPE_CHECKING:
    from vocabulary.airport import AirportGeometry

#: The look-ahead T of a heading word's straight run, s (plan Q5).
HORIZON_S = 60.0
#: The step at which a run is sampled, m: half a cell.
SAMPLE_M = CELL_M / 2.0

#: Rule 16: the width of a sector of directions, deg (the user 2026-11-22: as the heading words').
SECTOR_DEG = 2.5
#: Rule 16: the length tiers, m (the user 2026-11-22, from the look-ahead lengths on select: 99 % at or under 9.5 km).
TIERS_M = (4_500.0, 6_000.0, 7_500.0, 9_500.0)


def lookahead_table(geometry: AirportGeometry) -> LookaheadTable:
    """Rule 16's table of ``geometry``'s airport, from its grid's ``floor_msl`` m above E (the values rule 15 reads),
    on every CPU of the process."""
    floor = np.ascontiguousarray(geometry.require_terrain().floor_msl - geometry.elevation_m)
    values = cpp.lookahead_table(floor, CELL_M, SECTOR_DEG, list(TIERS_M), len(os.sched_getaffinity(0)))
    return LookaheadTable(geometry.code, values, SECTOR_DEG, np.array(TIERS_M, dtype=np.float64))


def with_lookahead(geometries: Mapping[str, AirportGeometry]) -> dict[str, AirportGeometry]:
    """``geometries`` with rule 16's table of each (`AirportGeometry.lookahead`)."""
    return {code: replace(g, lookahead=g.require_lookahead()) for code, g in geometries.items()}
