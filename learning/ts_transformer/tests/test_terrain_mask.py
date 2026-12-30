"""Rule 15, the terrain floor (`vocabulary.masks.terrain`; `procedure.cpp` `terrain_*`): the heading part, the raised
floor of the altitude column's bounds, the region left to rule 1, the inputs refused without the track; the grid's
record refused by name; the builder's disk maximum."""
from __future__ import annotations

import dataclasses
from dataclasses import replace
import math

import numpy as np
import pytest

from airport_data.terrain_floor_grid import disk_max
from final_approach.fas_geometry import fas_course_geometry
from vocabulary import terrain
from vocabulary.masks.terrain import HORIZON_S, SAMPLE_M
from vocabulary.masks.contracts import Rule
from vocabulary.masks.procedure import ALWAYS_ON, Final, ProcedureMasks, ProcedureRules
from vocabulary.words import ALTITUDE, ANGLE_CLASSES, HEADING, UNCHANGED, Words
from ts_transformer.tests.support import DUE_S, MISSED_M, instruction_spec, parallel_airport

FAF_M = 9_000.0
TERRAIN = ProcedureRules(ALWAYS_ON | {Rule.TERRAIN}, due_s=DUE_S)
#: The ridge: north of this (m, airport frame), west of the FAF, 1,000 m above E.
RIDGE_N_M, RIDGE_M = 2_000.0, 1_000.0


@pytest.fixture(scope="module")
def words():
    return Words(instruction_spec())


def finals(geometry=None, grid=None):
    """The test airport's finals, its geometry over the ridge (`ridge_grid`)."""
    geometry = geometry or parallel_airport()
    geometry = replace(geometry, terrain=grid or ridge_grid(geometry))
    return tuple(Final(geometry, k, FAF_M, fas_course_geometry(3000.0), (), MISSED_M) for k in range(2))


def ridge_grid(geometry=None):
    """A grid of the test airport: the ridge, no floor elsewhere."""
    geometry = geometry or parallel_airport()
    centres = terrain.cell_centres()
    east, north = np.meshgrid(centres, centres)
    floor = np.where((north > RIDGE_N_M) & (east < -FAF_M - 2_000.0), geometry.elevation_m + RIDGE_M, -np.inf)
    corner = float(centres[0] - terrain.CELL_M / 2.0)
    return terrain.TerrainGrid(geometry.code, geometry.frame.lat0, geometry.frame.lon0, corner, corner, floor,
                               np.where(np.isfinite(floor), floor - terrain.MARGIN_M, -np.inf))


def masks(words, rules=TERRAIN, count=1):
    return ProcedureMasks([finals()] * count, words, rules)


def permitted(m, column, *, e, n, height, track, speed=70.0, go_around=False, altitude=UNCHANGED):
    out = m.permitted(column, np.array([0]), np.array([go_around]), np.array([e]), np.array([n]), np.array([height]),
                      np.array([speed]), np.array([altitude]),
                      track_deg=None if m.terrain is None else np.array([float(track)]))
    return out[0]


def bounds(m, *, e, n, height, track, speed=70.0, go_around=False, altitude=UNCHANGED, heading=None):
    """(floor, ceiling) of one aircraft's altitude targets, m above E (`ProcedureMasks.bounds`)."""
    floor, ceiling = m.bounds(np.array([0]), np.array([go_around]), np.array([e]), np.array([n]), np.array([height]),
                              np.array([speed]), np.array([altitude]),
                              track_deg=None if m.terrain is None else np.array([float(track)]),
                              heading_said=None if heading is None else np.array([heading]))
    return float(floor[0]), float(ceiling[0])


def run_floor(grid, e, n, track_deg, length_m, elevation_m):
    """The highest floor (above E) along a straight run, sampled as the C++ rule samples it."""
    d = np.minimum(SAMPLE_M * np.arange(int(math.ceil(length_m / SAMPLE_M)) + 1), length_m)
    a = math.radians(track_deg)
    return float(grid.at(grid.floor_msl, e + d * math.sin(a), n + d * math.cos(a)).max()) - elevation_m


def test_a_heading_word_towards_terrain_above_the_aircraft_is_not_said(words):
    """Outside the region, a heading word whose 60 s run meets a floor above the aircraft is removed, every other
    heading word is as without the rule, "unchanged" is kept; a level in force above the ridge permits them again."""
    grid, course = ridge_grid(), 90.0
    on, off = masks(words), masks(words, ProcedureRules(due_s=DUE_S))
    where = dict(e=-20_000.0, n=0.0, track=90.0)
    low_on = permitted(on, HEADING, height=500.0, **where)
    low_off = permitted(off, HEADING, height=500.0, **where)
    towards = np.array([run_floor(grid, -20_000.0, 0.0, words.heading_track_deg(k, course), 70.0 * HORIZON_S,
                                  60.0) > 500.0 for k in range(words.n_heading)])
    assert towards.any() and not towards.all()
    assert low_on[0] and np.array_equal(low_on[1:], low_off[1:] & ~towards)
    level = words.level_class(words.altitude_index(1_260.0))
    assert np.array_equal(permitted(on, HEADING, height=500.0, altitude=level, **where), low_off)


def test_the_floor_is_the_highest_floor_ahead_of_every_heading_the_row_may_say(words):
    """Above the ridge every heading is permitted, so the floor of the altitude targets is the ridge's: the classes
    whose band lies under it are removed; one whose band meets it is kept. (The angle classes are left to grammar rule
    3's angle interval, which reads the floor.)"""
    on, off = masks(words), masks(words, ProcedureRules(due_s=DUE_S))
    where = dict(e=-20_000.0, n=0.0, height=1_100.0, track=90.0)
    a_on, a_off = permitted(on, ALTITUDE, **where), permitted(off, ALTITUDE, **where)
    assert np.all(a_on <= a_off)
    floor = bounds(on, **where)[0]
    assert floor >= RIDGE_M and floor > bounds(off, **where)[0]
    assert a_on[1: 1 + ANGLE_CLASSES].all()
    for i in range(ANGLE_CLASSES, words.n_altitude_classes):
        upper = float(words.lower[ALTITUDE][i] + words.width[ALTITUDE][i])
        if upper < floor:
            assert not a_on[1 + i], upper
        elif a_off[1 + i]:
            assert a_on[1 + i], upper


def test_once_the_heading_is_drawn_the_floor_is_that_heading_s(words):
    """The altitude mask for a drawn heading word: its own floor ahead ("unchanged": the present track) — a level under
    the ridge is permitted flying away from it and refused turning towards it; before the draw the floor is the highest
    of every permitted heading (here, above the ridge, it removes what any drawn heading's removes). A dipped aircraft
    under the floor ahead the other way: before the draw the climb back is free (the ceiling the floor), after a turn
    away from the ridge rule 3 bars it again (the ceiling the aircraft's height; the bounds differ both ways,
    `procedure` module docstring)."""
    on, off = masks(words), masks(words, ProcedureRules(due_s=DUE_S))
    e, n, h = np.array([-20_000.0]), np.array([0.0]), np.array([1_100.0])
    level = 1 + words.level_class(words.altitude_index(600.0))

    def altitude(m, heading=None):
        return m.permitted(ALTITUDE, np.array([0]), np.array([False]), e, n, h, np.array([70.0]), np.array([UNCHANGED]),
                           track_deg=np.array([90.0]) if m.terrain is not None else None,
                           heading_said=None if heading is None else np.array([heading]))[0]

    north = words.heading_index(-90.0)                         # course 090: relative −90° is north, at the ridge
    before = altitude(on)
    assert not before[level] and altitude(off)[level]
    assert altitude(on, UNCHANGED)[level] and not altitude(on, north)[level]
    for heading in [UNCHANGED, *range(words.n_heading)]:
        assert np.all(before <= altitude(on, heading))
    low = 150.0                                                # under the entry height before the join: rule 3
    on.track(e, n, np.array([low]), np.array([False]))
    on.after_row(e, n, np.array([low]), np.array([False]))
    south = words.heading_index(90.0)
    where = dict(e=-20_000.0, n=0.0, height=low, track=0.0)
    assert bounds(on, **where)[1] > low and bounds(on, heading=UNCHANGED, **where)[1] > low
    assert bounds(on, heading=south, **where)[1] == low


def test_under_the_floor_ahead_the_climb_is_permitted_and_a_level_under_it_is_not_kept(words):
    """Flying at the ridge under its floor: the climb, which rule 3 bars before the join, is permitted (terrain over
    rule 3: the ceiling is the floor ahead), and a class in force under the floor is not kept by "unchanged"."""
    on, off = masks(words), masks(words, ProcedureRules(due_s=DUE_S))
    where = dict(e=-20_000.0, n=0.0, height=300.0, track=0.0)
    for m in (on, off):                                        # below the entry height before the join: rule 3 rules
        args = np.array([-20_000.0]), np.array([0.0]), np.array([300.0]), np.array([False])
        m.track(*args)
        m.after_row(*args)
        assert m.dipped[0, 0]
    assert bounds(off, **where)[1] == 300.0 and bounds(on, **where)[1] > 300.0
    assert bounds(on, **where)[0] == bounds(on, **where)[1]    # the floor ahead: climb back to it
    under, over = (words.level_class(words.altitude_index(h)) for h in (300.0, 1_020.0))
    assert not permitted(on, ALTITUDE, altitude=under, **where)[0]          # a class in force under the floor
    assert permitted(on, ALTITUDE, altitude=over, **where)[0]               # a class in force at the floor
    assert permitted(off, ALTITUDE, altitude=under, **where)[0]
    away = dict(where, track=180.0)                            # flying away from the ridge, nothing above it ahead
    assert permitted(on, ALTITUDE, altitude=under, **away)[0] and bounds(on, **away)[1] == 300.0


def test_a_first_row_under_the_floor_everywhere_keeps_the_heading_nearest_its_track(words):
    """Under a floor in every direction every heading word is removed; the aircraft's first row, which cannot say
    "unchanged", keeps the one word nearest its present track (the user, 2026-11-22), and its altitude column then
    reads that word's floor. A later row keeps none."""
    geometry = parallel_airport()
    centres = terrain.cell_centres()
    floor = np.full((len(centres), len(centres)), geometry.elevation_m + RIDGE_M)
    corner = float(centres[0] - terrain.CELL_M / 2.0)
    grid = terrain.TerrainGrid(geometry.code, geometry.frame.lat0, geometry.frame.lon0, corner, corner, floor,
                               floor - terrain.MARGIN_M)
    m = ProcedureMasks([finals(grid=grid)], words, TERRAIN)
    where = dict(e=-20_000.0, n=0.0, height=300.0, track=37.0)
    first = permitted(m, HEADING, **where)
    off = lambda k: abs((words.heading_track_deg(k, 90.0) - 37.0 + 180.0) % 360.0 - 180.0)
    nearest = min(range(words.n_heading), key=off)
    assert first[0] and np.flatnonzero(first[1:]).tolist() == [nearest]
    a = permitted(m, ALTITUDE, **where)
    under = words.level_class(words.altitude_index(300.0))
    assert a[1 + ANGLE_CLASSES:].any() and not a[1 + under]
    later = permitted(m, HEADING, altitude=under, **where)
    assert later[0] and not later[1:].any()


def test_inside_the_region_rule_1_rules_alone(words):
    """Inside the final's region the masks are those without rule 15, the ridge whatever."""
    on, off = masks(words), masks(words, ProcedureRules(due_s=DUE_S))
    where = dict(e=-5_000.0, n=0.0, height=300.0, track=0.0)
    for column in (HEADING, ALTITUDE):
        assert np.array_equal(permitted(on, column, **where), permitted(off, column, **where)), column
    assert bounds(on, **where) == pytest.approx(bounds(off, **where), nan_ok=True)


def test_rule_15_reads_the_track_and_carries_its_grids_through_select_and_together(words):
    """Without the track rule 15 is refused; a speaker's copies and joins keep each aircraft's grid, each grid once."""
    m = masks(words, count=2)
    with pytest.raises(ValueError, match="track"):
        m.permitted(HEADING, np.array([0, 0]), np.array([False, False]), np.full(2, -20_000.0), np.zeros(2),
                    np.full(2, 500.0), np.full(2, 70.0), np.full(2, UNCHANGED))
    joined = ProcedureMasks.together([(m, [1]), (m.select([0, 1]), [0, 1])])
    assert joined.terrain.codes == ("KXXX",) and joined.terrain.values.shape[0] == 1
    assert np.array_equal(joined.terrain.airport, [0, 0, 0])
    assert ProcedureMasks([finals()], words, ProcedureRules(due_s=DUE_S)).terrain is None
    # a second airport (another code, its own floor): each aircraft keeps its own grid through select and together
    other = dataclasses.replace(parallel_airport(), code="KYYY")
    other_grid = dataclasses.replace(ridge_grid(other), floor_msl=np.full_like(ridge_grid().floor_msl, 7_000.0),
                                     top_msl=np.full_like(ridge_grid().floor_msl, 6_900.0))
    two = ProcedureMasks([finals(other, other_grid), finals()], words, TERRAIN)
    only = ProcedureMasks([finals(other, other_grid)], words, TERRAIN)      # its own codes: ("KYYY",), place 0
    mixed = ProcedureMasks.together([(m, [0]), (only, [0]), (two, [1, 0])])
    assert mixed.terrain.codes == ("KXXX", "KYYY")
    floors = mixed.terrain.values[mixed.terrain.airport, 0, 0]
    assert np.array_equal(floors, [-np.inf, 7_000.0 - 60.0, -np.inf, 7_000.0 - 60.0])
    with pytest.raises(ValueError, match="holds no terrain grid"):
        ProcedureMasks([tuple(dataclasses.replace(f, geometry=replace(f.geometry, terrain=None)) for f in finals())],
                       words, TERRAIN)


def test_a_grid_is_refused_unless_its_numbers_sources_and_reference_are_the_airport_s(tmp_path, monkeypatch):
    """`read_grid` refuses another b, m, cell or radius and a changed source; `AirportGeometry.with_terrain` another reference."""
    grid = ridge_grid()
    for name in terrain.SOURCES:
        (tmp_path / name).write_bytes(b"source " + name.encode())
    terrain.write_grid(tmp_path, grid)
    read = terrain.read_grid(tmp_path, "KXXX")
    assert np.array_equal(read.floor_msl, grid.floor_msl) and np.array_equal(read.top_msl, grid.top_msl)
    assert read.origin_e_m == grid.origin_e_m
    with pytest.raises(ValueError, match="not a"):
        terrain.read_grid(tmp_path, "KYYY")
    monkeypatch.setattr(terrain, "MARGIN_M", 50.0)
    with pytest.raises(ValueError, match="rebuild"):
        terrain.read_grid(tmp_path, "KXXX")
    monkeypatch.undo()
    (tmp_path / terrain.SOURCES[0]).write_bytes(b"another")
    with pytest.raises(ValueError, match="not the file"):
        terrain.read_grid(tmp_path, "KXXX")
    moved = dataclasses.replace(grid, lat0=grid.lat0 + 0.01)
    with pytest.raises(ValueError, match="reference"):
        parallel_airport().with_terrain(moved)


def test_an_artefact_s_airports_are_read_with_their_own_grids_and_refused_without_one(tmp_path, monkeypatch):
    """`labeller.artefact.load_candidates` hangs each airport's grid from ``<root>/<ICAO>/terrain-floor/`` on its
    geometry (both layers), and refuses an airport with no grid there."""
    from labeller import artefact
    from ts_transformer.tests import support

    monkeypatch.setattr(artefact, "airport_terrain", support.LIVE_AIRPORT_TERRAIN)
    artefact.terrain_grid.cache_clear()
    geometry = parallel_airport()
    grids = {"KXXX": ridge_grid(geometry), "KYYY": dataclasses.replace(ridge_grid(geometry), code="KYYY",
                                                                       top_msl=ridge_grid(geometry).top_msl + 7.0)}
    data, root = tmp_path / "artefact", tmp_path / "airports"
    data.mkdir()
    artefact.write_candidates(data, {code: replace(geometry, code=code) for code in grids})
    for code, grid in grids.items():
        place = root / code / "terrain-floor"
        place.mkdir(parents=True)
        for name in terrain.SOURCES:
            (place / name).write_bytes(b"source " + name.encode())
        terrain.write_grid(place, grid)
    read = artefact.load_candidates(data, terrain_root=root)
    for code, grid in grids.items():
        assert np.array_equal(read[code].terrain.top_msl, grid.top_msl)
        assert np.array_equal(read[code].terrain.floor_msl, grid.floor_msl)
    (root / "KYYY" / "terrain-floor" / terrain.GRID_NPZ).unlink()
    artefact.terrain_grid.cache_clear()
    with pytest.raises(FileNotFoundError):
        artefact.load_candidates(data, terrain_root=root)
    artefact.terrain_grid.cache_clear()


def test_the_disk_maximum_is_the_highest_value_within_the_radius():
    """`disk_max` against the plain maximum over every pixel within the radius."""
    rng = np.random.default_rng(15)
    top = rng.normal(size=(23, 31))
    top[3, 4] = -np.inf
    dy, dx, radius = 30.0, 24.0, 95.0
    out = disk_max(top, radius, dy, dx)
    i, j = np.indices(top.shape)
    for a in range(top.shape[0]):
        for b in range(top.shape[1]):
            near = np.hypot((i - a) * dy, (j - b) * dx) <= radius
            assert out[a, b] == top[near].max()


def test_the_bounds_under_air_words_and_rule_15_refuse_a_position_without_its_air_motion(words):
    """Rule 15's floor is the terrain ahead of the heading word's run, in the air under an air-referenced vocabulary:
    `ProcedureMasks.bounds` refuses such a position without its airspeed and wind by name (never read over the
    ground); without rule 15 the bounds read none of it."""
    air_words = Words(replace(words.spec, words_frame="air"))
    one = np.array([1.0])
    at = (np.array([0]), np.array([False]), one * -5_000.0, one * 0.0, one * 500.0, one * 70.0, np.array([UNCHANGED]))
    with pytest.raises(ValueError, match="air-referenced vocabulary's heading masks read each aircraft's airspeed"):
        masks(air_words).bounds(*at, track_deg=one * 90.0)
    masks(air_words).bounds(*at, air=(one * 70.0, one * 0.0, one * 0.0), track_deg=one * 90.0)
    masks(air_words, rules=ProcedureRules(due_s=DUE_S)).bounds(*at)
