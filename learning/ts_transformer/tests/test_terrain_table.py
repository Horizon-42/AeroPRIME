"""Rule 16, rule 15's floor ahead read from the look-ahead table (`vocabulary.masks.terrain`; C++
`terrain/lookahead.hpp`): the table at or above every sampled run; under the masks, every heading rule 15 blocks
blocked and a drawn heading's floor no lower; a run longer than the last tier sampled as under rule 15; the contract
and the geometry refused without what rule 16 reads."""
from __future__ import annotations

import dataclasses
from dataclasses import replace
import math

import numpy as np
import pytest

from vocabulary import terrain
from vocabulary.masks.contracts import MaskContract, Rule
from vocabulary.masks.procedure import ALWAYS_ON, ProcedureMasks, ProcedureRules
from vocabulary.masks.terrain import HORIZON_S, SAMPLE_M, SECTOR_DEG, TIERS_M, lookahead_table, with_lookahead
from vocabulary.words import ALTITUDE, HEADING, UNCHANGED, Words
from ts_transformer.tests.support import DUE_S, instruction_spec, parallel_airport
from ts_transformer.tests.test_terrain_mask import finals as rule_15_finals, ridge_grid

RULE_15 = ProcedureRules(ALWAYS_ON | {Rule.TERRAIN}, due_s=DUE_S)
RULE_16 = ProcedureRules(ALWAYS_ON | {Rule.TERRAIN, Rule.TERRAIN_TABLE}, due_s=DUE_S)


@pytest.fixture(scope="module")
def words():
    return Words(instruction_spec())


def rough_geometry():
    """The test airport over random rough terrain (a floor in most cells, none in some)."""
    geometry = parallel_airport()
    rng = np.random.default_rng(16)
    grid = ridge_grid(geometry)
    floor = geometry.elevation_m + rng.gamma(2.0, 150.0, grid.floor_msl.shape)
    floor[rng.random(floor.shape) < 0.05] = -np.inf
    grid = dataclasses.replace(grid, floor_msl=floor, top_msl=floor - terrain.MARGIN_M)
    return geometry.with_terrain(grid)


@pytest.fixture(scope="module")
def rough():
    geometry = rough_geometry()
    return with_lookahead({geometry.code: geometry})[geometry.code]


def finals(geometry):
    return tuple(replace(f, geometry=geometry) for f in rule_15_finals(geometry, geometry.terrain))


def test_the_table_is_at_or_above_every_sampled_run(rough):
    """Random runs from anywhere in the grid, any bearing (sector edges among them), any length up to the last tier
    (the tiers among them): the table's value is at or above the highest floor the run samples (rule 15's run)."""
    grid, table = rough.terrain, rough.require_lookahead()
    floor = grid.floor_msl - rough.elevation_m
    rows, cols = floor.shape
    rng = np.random.default_rng(1)
    n = 50_000
    e = grid.origin_e_m + rng.uniform(0, cols * terrain.CELL_M, n)
    north = grid.origin_n_m + rng.uniform(0, rows * terrain.CELL_M, n)
    bearing, length = rng.uniform(0, 360, n), rng.uniform(0, TIERS_M[-1], n)
    bearing[:2_000] = SECTOR_DEG * rng.integers(0, round(360 / SECTOR_DEG), 2_000)
    length[2_000:4_000] = rng.choice(TIERS_M, 2_000)
    de, dn = np.sin(np.radians(bearing)), np.cos(np.radians(bearing))
    d = np.minimum(SAMPLE_M * np.arange(math.ceil(TIERS_M[-1] / SAMPLE_M) + 1)[None, :], length[:, None])
    sampled = grid.at(floor, e[:, None] + d * de[:, None], north[:, None] + d * dn[:, None]).max(axis=1)
    i = np.floor((north - grid.origin_n_m) / terrain.CELL_M).astype(int)
    j = np.floor((e - grid.origin_e_m) / terrain.CELL_M).astype(int)
    sector = np.floor((np.degrees(np.arctan2(de, dn)) % 360.0) / SECTOR_DEG).astype(int) % table.values.shape[2]
    tier = np.searchsorted(np.array(TIERS_M), length, side="left")
    read = table.values[i, j, sector, tier]
    value = np.where(read == terrain.TABLE_NONE, -np.inf, read.astype(float))
    assert np.all(value >= sampled)


def permitted(m, column, e, n, height, track, speed, heading=None):
    b = len(e)
    return m.permitted(column, np.zeros(b, dtype=np.int64), np.zeros(b, dtype=bool), e, n, height,
                       np.full(b, speed), np.full(b, UNCHANGED), track_deg=track,
                       heading_said=None if heading is None else np.full(b, heading))


def bounds(m, e, n, height, track, speed, heading=None):
    b = len(e)
    return m.bounds(np.zeros(b, dtype=np.int64), np.zeros(b, dtype=bool), e, n, height, np.full(b, speed),
                    np.full(b, UNCHANGED), track_deg=track, heading_said=None if heading is None else np.full(b, heading))


def states(count=400, seed=3):
    """Aircraft outside the final's region, over the rough terrain, at heights about the terrain's."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(-28_000.0, 28_000.0, count), rng.uniform(-28_000.0, 28_000.0, count),
            rng.uniform(150.0, 900.0, count), rng.uniform(0.0, 360.0, count))


def test_rule_16_blocks_every_heading_rule_15_blocks_and_raises_a_drawn_heading_s_floor_no_lower(words, rough):
    """Under rule 16 the heading words permitted are among rule 15's, and once a heading is drawn the altitude words
    permitted are among rule 15's for it and its floor no lower; on rough terrain it blocks some more."""
    e, n, height, track = states()
    on_15, on_16 = (ProcedureMasks([finals(rough)] * len(e), words, rules) for rules in (RULE_15, RULE_16))
    h15, h16 = (permitted(m, HEADING, e, n, height, track, 70.0) for m in (on_15, on_16))
    # first rows (no altitude in force): where rule 16 removes every heading word it keeps the nearest the track,
    # which rule 15 may remove (`test_terrain_mask`): the subset is read on the rows left more than one word
    several = h16[:, 1:].sum(axis=1) > 1
    assert np.all(h16[several] <= h15[several]) and (h16 < h15).any()
    for heading in (UNCHANGED, 0, words.n_heading // 3, words.n_heading - 1):
        a15, a16 = (permitted(m, ALTITUDE, e, n, height, track, 70.0, heading) for m in (on_15, on_16))
        assert np.all(a16 <= a15), heading
        f15, f16 = (bounds(m, e, n, height, track, 70.0, heading)[0] for m in (on_15, on_16))
        assert np.all((f16 >= f15) | np.isnan(f15)), heading


def test_a_run_longer_than_the_last_tier_is_sampled_as_under_rule_15(words, rough):
    """At a ground speed whose 60 s run passes the last tier every floor ahead is sampled: the masks are rule 15's."""
    speed = 1.1 * TIERS_M[-1] / HORIZON_S
    e, n, height, track = states(count=200, seed=4)
    on_15, on_16 = (ProcedureMasks([finals(rough)] * len(e), words, rules) for rules in (RULE_15, RULE_16))
    for column in (HEADING, ALTITUDE):
        assert np.array_equal(permitted(on_15, column, e, n, height, track, speed),
                              permitted(on_16, column, e, n, height, track, speed)), column
    assert np.array_equal(bounds(on_15, e, n, height, track, speed)[0], bounds(on_16, e, n, height, track, speed)[0],
                          equal_nan=True)


def test_rule_16_is_refused_without_rule_15_and_builds_its_table_once(words, rough):
    """A contract with rule 16 and not 15 is refused; masks under rule 16 build a geometry's table when they first read
    it and keep it on the geometry (every later mask of the airport shares it); select and together keep each
    airport's table by its code, never copied."""
    with pytest.raises(ValueError, match="rule 16"):
        MaskContract("rule-16-alone", (Rule.TERRAIN_TABLE,))
    bare = rough_geometry()
    assert bare.lookahead is None
    first = ProcedureMasks([finals(bare)], words, RULE_16)
    table = bare.lookahead
    assert table is not None and first.tables["KXXX"] is table
    assert np.array_equal(table.values, rough.require_lookahead().values)
    assert ProcedureMasks([finals(bare)], words, RULE_16).tables["KXXX"] is table
    m = ProcedureMasks([finals(rough)] * 2, words, RULE_16)
    other = replace(rough, code="KYYY", lookahead=replace(rough.require_lookahead(), code="KYYY"))
    joined = ProcedureMasks.together([(m.select([1]), [0]), (ProcedureMasks([finals(other)], words, RULE_16), [0])])
    assert set(joined.tables) == {"KXXX", "KYYY"}
    assert joined.tables["KXXX"].values is rough.require_lookahead().values
    tables, sector, tiers = joined.terrain_inputs(np.zeros(2))["tables"]     # in the order of the grids
    assert joined.terrain.codes == ("KXXX", "KYYY") and tables[0] is rough.require_lookahead().values
    assert tables[1] is other.require_lookahead().values and sector == SECTOR_DEG and tuple(tiers) == TIERS_M


def test_a_table_is_built_from_the_floor_above_the_airport_s_elevation():
    """Over a level floor 300.4 m above E every value is 301 (above E, rounded up), at every cell, sector and tier."""
    geometry = parallel_airport()
    grid = ridge_grid(geometry)
    level = np.full(grid.floor_msl.shape, geometry.elevation_m + 300.4)
    table = lookahead_table(geometry.with_terrain(dataclasses.replace(grid, floor_msl=level, top_msl=level - 100.0)))
    assert table.values.shape == (*level.shape, round(360 / SECTOR_DEG), len(TIERS_M))
    assert np.all(table.values == 301)


def test_the_labels_bounds_read_the_terrain_ahead_of_the_rows_heading_word_as_the_speakers(words, rough):
    """The labels' corrector reads a row's altitude bounds (`closed_loop.row_bounds`) with the aircraft's track and the
    row's heading word, as the speaker's masks read them once the heading is drawn (rule 15's floor is the terrain
    ahead of that word; rules 15 and 16 in the default contract since 2026-12-06): the same floor and ceiling, and the
    floor depends on the word."""
    from ts_transformer.autopilot import closed_loop

    e, n, height, track = states(count=60)
    m = ProcedureMasks([finals(rough)], words, RULE_16)
    headings = (UNCHANGED, 0, words.n_heading // 4, words.n_heading // 2)
    differs = 0
    for k in range(len(e)):
        state = np.array([e[k], n[k], height[k] + rough.elevation_m, track[k], 70.0, 0.0])
        of = closed_loop.row_bounds(m, state, rough.elevation_m, None)
        floors = []
        for heading in headings:
            floor, ceiling = bounds(m, e[k:k + 1], n[k:k + 1], height[k:k + 1], track[k:k + 1], 70.0, heading)
            assert of(0, False, UNCHANGED, heading) == pytest.approx((float(floor[0]), float(ceiling[0])), nan_ok=True)
            floors.append(float(floor[0]))
        differs += len(set(np.round(floors, 6))) > 1
    assert differs > 0
