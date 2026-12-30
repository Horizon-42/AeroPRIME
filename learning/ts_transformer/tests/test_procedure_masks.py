"""The procedure masks (`vocabulary.masks.procedure`; C++ `procedure.cpp`) rule by rule: the heading rules remove
heading words, the altitude rules bound the exact target an altitude word says ([floor, ceiling], `ProcedureMasks.bounds`)
and the altitude column permits the classes whose band meets them (notes/two_tier4_offset_stage_b_handover.zh.md §2.4).
Moved from `test_prior_speaker` (2026-12-06): the masks are the vocabulary's, the speaker only applies them."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from final_approach.fas_geometry import course_halfwidth_m, fas_course_geometry
from traffic_scene.final import inside_final, relative_to_threshold
from vocabulary.airport import AirportGeometry
from vocabulary.grammar import cpp
from vocabulary.words import ALTITUDE, ANGLE_CLASSES, HEADING, RUNWAY, UNCHANGED, Words
from vocabulary.masks.contracts import APPROACH_V9, MaskContract, Rule
from vocabulary.masks.procedure import (ALWAYS_ON, PFAF_TAPER_M, PRIMARY_HALF_WIDTH_M, THRESHOLD_TOLERANCE_M,
                                        WIDE_HALF_WIDTH_M, WIDE_TAPER_M, Final, ProcedureMasks, ProcedurePoint,
                                        ProcedureRules, build_legs, x_ocs_half_width_m)
from ts_transformer.tests.support import MISSED_M, PARALLEL_SPACING_M, parallel_airport
from ts_transformer.tests.support import DUE_S, instruction_spec

FAF_M = 9_000.0


def bounds(m, *, e, height, runway=0, go_around=False, n=0.0, speed=70.0, altitude=UNCHANGED):
    """(floor, ceiling) of one aircraft's altitude targets, m above E (`ProcedureMasks.bounds`; NaN: no bound)."""
    floor, ceiling = m.bounds(np.array([runway]), np.array([go_around]), np.array([e]), np.array([n]),
                              np.array([height]), np.array([speed]), np.array([altitude]))
    return float(floor[0]), float(ceiling[0])


def meets(words, floor, ceiling):
    """``[classes]`` whether each level class's band meets [floor, ceiling] (NaN: no bound); the angle classes always
    (the procedure masks leave them to grammar rule 3's angle interval, which reads the same bounds)."""
    upper = words.lower[ALTITUDE] + words.width[ALTITUDE]
    return np.array([k < ANGLE_CLASSES or (not (u < floor) and not (low > ceiling))
                     for k, (low, u) in enumerate(zip(words.lower[ALTITUDE], upper))])


def top_of(words) -> float:
    """The top of the grid (`Vocabulary::top_m`): the ceiling where no rule gives one."""
    return float(words.lower[ALTITUDE][-1] + words.width[ALTITUDE][-1])


@pytest.fixture(scope="module")
def words():
    """The vocabulary of the tests of the procedure masks alone (classes: they read no position)."""
    return Words(instruction_spec())


def finals():
    geometry = parallel_airport()
    return tuple(Final(geometry, k, FAF_M, fas_course_geometry(3000.0), (), MISSED_M) for k in range(2))


def masks(words, count=1):
    return ProcedureMasks([finals()] * count, words, ProcedureRules(due_s=DUE_S))


def level_of(words, height_m):
    """The level class of the level nearest ``height_m`` above E."""
    return words.level_class(words.altitude_index(height_m))


def level_words(words, heights):
    return [level_of(words, h) for h in heights]


def no_words(count):
    """No altitude class in force before the row, for ``count`` aircraft (`ProcedureMasks.permitted`)."""
    return (np.full(count, UNCHANGED, dtype=np.int64),)


def permitted(m, words, column, *, e, height, runway=0, go_around=False, n=0.0, speed=70.0, altitude=UNCHANGED):
    return m.permitted(column, np.array([runway]), np.array([go_around]), np.array([e]), np.array([n]),
                       np.array([height]), np.array([speed]), np.array([altitude]))[0]


def test_the_ocs_floor_binds_inside_the_faf_and_the_cone(words):
    """Rule 1: inside the region the floor is the W OCS where the target is due — one Δ on along the final at the
    ground speed (`ProcedureRules.due_s`; past the threshold, the threshold's elevation); the classes whose band meets
    it are permitted, "unchanged" where the class in force meets it."""
    final = finals()[0]
    m = masks(words)
    e = -5_000.0                                               # 5 km before "09"'s threshold, on its centreline
    edge = float(final.ocs_m(np.array(5_000.0 - 70.0 * DUE_S)))              # due one Δ on at 70 m/s
    assert edge < float(final.ocs_m(np.array(5_000.0)))
    m.track(np.array([e]), np.array([0.0]), np.array([edge + 200.0]), np.array([False]))
    floor, ceiling = bounds(m, e=e, height=edge + 200.0)
    assert floor == pytest.approx(edge) and ceiling == top_of(words)
    ok = permitted(m, words, ALTITUDE, e=e, height=edge + 200.0)
    assert ok[1:].tolist() == meets(words, edge, math.nan).tolist() and ok[0]
    under = level_of(words, edge - 200.0)
    assert not permitted(m, words, ALTITUDE, e=e, height=edge + 200.0, altitude=under)[0]
    # inside the region only the floor binds, not the DA: 50 m before the threshold (due past it: the floor is the
    # threshold's elevation) the floor is below the DA
    assert final.ocs_origin_m > 50.0
    near = float(final.ocs_m(np.array(50.0)))
    assert near == pytest.approx(final.threshold_m, abs=1e-6)
    m.track(np.array([-50.0]), np.array([0.0]), np.array([near + 30.0]), np.array([False]))
    floor = bounds(m, e=-50.0, height=near + 30.0)[0]
    assert floor == pytest.approx(near) and floor < final.decision_m


def test_a_level_below_the_da_is_blocked_after_the_join_when_the_aircraft_has_left_the_cone(words):
    """D64: the DA binds wherever the aircraft is not inside the region — also after the join, out of the LPV cone."""
    final = finals()[0]
    m = masks(words)
    e = -5_000.0
    edge = float(final.ocs_m(np.array(5_000.0)))
    m.track(np.array([e]), np.array([0.0]), np.array([edge + 100.0]), np.array([False]))
    assert m.joined[0, 0]
    floor, _ = bounds(m, e=e, n=-2_000.0, height=edge + 100.0)                       # 2 km right of the final
    assert floor == pytest.approx(final.decision_m)
    out = permitted(m, words, ALTITUDE, e=e, n=-2_000.0, height=edge + 100.0)
    assert out[1:].tolist() == meets(words, final.decision_m, math.nan).tolist()


def test_before_the_join_the_decision_altitude_binds(words):
    final = finals()[0]
    m = masks(words)
    e = -20_000.0                                              # beyond the FAF: never joined
    m.track(np.array([e]), np.array([0.0]), np.array([1_200.0]), np.array([False]))
    assert bounds(m, e=e, height=1_200.0) == (pytest.approx(final.decision_m), top_of(words))
    ok = permitted(m, words, ALTITUDE, e=e, height=1_200.0)
    assert ok[1:].tolist() == meets(words, final.decision_m, math.nan).tolist()
    assert not ok[1 + level_words(words, [0.0])[0]] and ok[1 + level_words(words, [600.0])[0]]


def test_no_climb_below_the_entry_height_before_the_join_and_none_of_it_while_g(words):
    """Rule 3: dipped under the entry height before the join, the ceiling is the aircraft's height; in G the rule does
    not apply, and its stretch starts again after the go-around."""
    final = finals()[0]
    m = masks(words)
    e, height = -20_000.0, final.entry_m - 100.0
    m.track(np.array([e]), np.array([0.0]), np.array([height]), np.array([False]))
    up = level_words(words, [height + 300.0])[0]
    assert not permitted(m, words, ALTITUDE, e=e, height=height)[1 + up]
    assert bounds(m, e=e, height=height)[1] == height
    # D14: while G is true the rule does not apply …
    assert permitted(m, words, ALTITUDE, e=e, height=height, go_around=True)[1 + up]
    assert bounds(m, e=e, height=height, go_around=True)[1] == top_of(words)
    # … and its stretch starts again after the go-around
    m.track(np.array([e]), np.array([0.0]), np.array([final.entry_m + 200.0]), np.array([True]))
    m.track(np.array([e]), np.array([0.0]), np.array([final.entry_m + 200.0]), np.array([False]))
    assert bounds(m, e=e, height=final.entry_m + 200.0)[1] == top_of(words)


def test_the_row_whose_runway_word_ends_g_starts_the_stretch_again(words):
    """D64: at the row whose runway word ends G (G false after it), the masks read the row's own state — below the
    entry height before the join, "no climb" binds at that row — and keep it after the row, not one row later; a row
    whose word keeps G keeps nothing."""
    final = finals()[0]
    e, low, high = -20_000.0, final.entry_m - 100.0, final.entry_m + 200.0
    up = 1 + level_words(words, [low + 300.0])[0]
    m = masks(words)
    m.track(np.array([e]), np.array([0.0]), np.array([low]), np.array([True]))         # a row under G
    assert bounds(m, e=e, height=low, go_around=True)[1] == top_of(words)            # its word keeps G
    assert bounds(m, e=e, height=low)[1] == low                                       # its word ends G: this row
    assert not permitted(m, words, ALTITUDE, e=e, height=low)[up]
    m.after_row(np.array([e]), np.array([0.0]), np.array([low]), np.array([False]))
    m.track(np.array([e]), np.array([0.0]), np.array([high]), np.array([False]))
    assert bounds(m, e=e, height=high)[1] == high                                     # kept: it passed below
    kept_g = masks(words)
    kept_g.track(np.array([e]), np.array([0.0]), np.array([low]), np.array([True]))
    kept_g.after_row(np.array([e]), np.array([0.0]), np.array([low]), np.array([True]))
    kept_g.track(np.array([e]), np.array([0.0]), np.array([high]), np.array([False]))
    assert bounds(kept_g, e=e, height=high)[1] == top_of(words)                     # nothing kept under G


def test_unchanged_is_permitted_where_the_class_in_force_meets_the_bounds(words):
    """Handover §2.4: "unchanged" keeps the class in force, so it is permitted where that class's band meets the
    bounds — a class under the OCS floor is not kept; no class in force (a first row): the grammar decides."""
    final = finals()[0]
    m = masks(words)
    e = -5_000.0
    edge = float(final.ocs_m(np.array(5_000.0)))
    m.track(np.array([e]), np.array([0.0]), np.array([edge + 200.0]), np.array([False]))
    for height in (edge - 200.0, edge + 200.0):
        assert permitted(m, words, ALTITUDE, e=e, height=height)[0]
        for index in (level_of(words, edge - 200.0), level_of(words, edge + 200.0)):
            kept = permitted(m, words, ALTITUDE, e=e, height=height, altitude=index)[0]
            assert kept == bool(meets(words, *bounds(m, e=e, height=height))[index]), (height, index)


@pytest.mark.parametrize("faf_m, segment_band_m", [(FAF_M, 40.0), (26_000.0, 70.0)])
def test_at_the_level_nearest_the_entry_height_the_aircraft_may_still_climb(words, faf_m, segment_band_m):
    """D64: "no climb" starts once the aircraft has been below the entry height by more than the band ε of the level
    nearest it — an aircraft held at that level, up to half a step below the entry height, has not passed under it. A
    FAF 26 km out puts the entry height in the 120 m segment (ε 70 m), not the 60 m one (ε 40 m)."""
    geometry = parallel_airport()
    final = Final(geometry, 0, faf_m, fas_course_geometry(3000.0), (), MISSED_M)
    nearest = level_of(words, final.entry_m)
    band = words.altitude_tolerance_m(nearest)
    assert band == segment_band_m
    e = -faf_m - 10_000.0
    for below, barred in ((band - 1.0, False), (band + 1.0, True)):
        m = ProcedureMasks([(final, Final(geometry, 1, faf_m, fas_course_geometry(3000.0), (), MISSED_M))], words, ProcedureRules(due_s=DUE_S))
        height = final.entry_m - below
        m.track(np.array([e]), np.array([0.0]), np.array([height]), np.array([False]))
        assert (bounds(m, e=e, height=height)[1] == height) == barred, below


def test_the_threshold_tolerance_mirrors_the_optimizers():
    """`procedure.THRESHOLD_TOLERANCE_M` is a mirror (the learning lane does not import the optimizer, its sibling), pinned here
    against the optimizer's value."""
    from optimization import scenario_solve

    assert THRESHOLD_TOLERANCE_M == scenario_solve.FRAME_ANCHOR_TOLERANCE_M


def test_a_change_of_runway_outside_a_go_around_keeps_each_candidate_s_join_and_passage(words):
    """D122: the masks keep, for each candidate, its join and its passage below its entry height before the join from
    row 0 or the last go-around, whatever runway was in force at those rows — a change of runway outside a go-around
    starts neither again (the new runway has the rows flown under the one before); a go-around does."""
    finals_b = finals()
    masks = ProcedureMasks([finals_b], words, ProcedureRules(due_s=DUE_S))
    far = np.array([-40_000.0]), np.array([0.0])
    low = np.array([masks.entry_low[0, 1] - 50.0])                   # under candidate 1's entry height, not joined
    masks.track(*far, low, np.array([False]))                       # a row flown under runway 0 in force
    masks.after_row(*far, low, np.array([False]))
    assert masks.dipped[0, 1] and not masks.joined[0, 1]
    # the runway changes to candidate 1 (no go-around): its passage, made under runway 0, bars the climb
    speed = np.array([70.0])
    assert masks.bounds(np.array([1]), np.array([False]), *far, low, speed, *no_words(1))[1][0] == low[0]
    assert ProcedureMasks([finals_b], words, ProcedureRules(due_s=DUE_S)).bounds(
        np.array([1]), np.array([False]), *far, low, speed, *no_words(1))[1][0] == top_of(words)
    grid = [(e, n) for e in np.arange(-20_000.0, 0.0, 250.0) for n in np.arange(-3_000.0, 3_000.0, 100.0)
            if finals_b[1].inside(np.array(e), np.array(n)) and not finals_b[0].inside(np.array(e), np.array(n))]
    e, n = (np.array([value]) for value in grid[0])                  # inside candidate 1's region alone
    masks.track(e, n, low, np.array([False]))
    masks.after_row(e, n, low, np.array([False]))
    assert masks.joined[0, 1] and not masks.joined[0, 0]             # joined under runway 0 in force: kept for 1
    masks.track(*far, low, np.array([True]))                        # a go-around starts both again
    assert not masks.joined.any() and not masks.dipped.any()


def _mixed_finals():
    """A 2-candidate and a 1-candidate airport's finals (a batch of both pads the second's arrays)."""
    import dataclasses

    one = dataclasses.replace(parallel_airport(), candidates=parallel_airport().candidates[:1])
    return finals(), (Final(one, 0, FAF_M, fas_course_geometry(3000.0), (), MISSED_M),)


def test_the_masks_open_today_s_set_only():
    """v7 (handover §2.4: exact targets, no angle column): a prior recorded under v5 or v6 speaks angle words, so only
    today's set opens."""
    from vocabulary.masks.procedure import EARLIER_MASKS, PROCEDURE_MASKS, opens_under_today

    assert (PROCEDURE_MASKS, EARLIER_MASKS) == ("procedure-masks-v7", ())
    assert opens_under_today("procedure-masks-v7")
    assert not any(opens_under_today(name) for name in ("procedure-masks-v5", "procedure-masks-v6", "", "another"))


def test_the_ocs_floor_is_the_w_ocs_of_faa_order_8260_58d():
    """The user, 2026-11-14: the masks' floor is the LPV minima's W OCS as FAA Order 8260.58D writes it — its origin on
    the order's example of Formula 3-4-2 (TCH 55 ft, 3.1°: 1154 − 55/tan 3.1° ≈ 138.45 ft, so 200 ft), its elevation on
    the example of Formula 3-4-6 (LTP 1125.4 ft, 5280 ft from the LTP: ≈ 1280.35 ft MSL; the order's examples keep two
    decimals, 1-2-2, so its 1.74° is atan(3.1/102) rounded), the threshold's elevation between the threshold and the
    origin, and below the glidepath everywhere inside the FAF, more so with distance (the plane rises at 1.68° for 3°)."""
    from geokit import FT_M


    data = parallel_airport().to_dict()
    data["candidates"][0]["elevation_m"] = 1125.4 * FT_M
    data["candidates"][0]["vertical_path"] = {**data["candidates"][0]["vertical_path"], "crossing_height_m": 55.0 * FT_M,
                                              "glidepath_deg": 3.1}
    geometry = AirportGeometry.from_dict(data)
    final = Final(geometry, 0, FAF_M, fas_course_geometry(3000.0), (), MISSED_M)
    assert final.ocs_origin_m == pytest.approx(200.0 * FT_M, abs=1e-9)
    assert np.degrees(final.ocs_angle_rad) == pytest.approx(1.74, abs=0.005)
    msl_ft = (float(final.ocs_m(np.array(5280.0 * FT_M))) + geometry.elevation_m) / FT_M
    assert msl_ft == pytest.approx(1280.35, abs=0.1)
    assert np.allclose(final.ocs_m(np.array([0.0, 30.0, 200.0 * FT_M])), final.threshold_m, rtol=0.0, atol=1e-6)
    d = np.linspace(500.0, FAF_M, 50)
    gap = final.glidepath_m(d) - final.ocs_m(d)
    assert (gap > 0.0).all() and (np.diff(gap) > 0.0).all()


def test_the_region_and_the_floor_are_the_procedures(words):
    """B14, D187: the masks read each aircraft's finals as numbers (`procedure.final_values`, read by the C++ masks); on
    points about each final — before and past the threshold and the FAF, on the course, inside and outside the cone's
    edge, and a sweep down its course — a point is inside the region (`Final.inside`, C++ `region`) where it lies between
    the threshold and the FAF and within the LPV cone's half width (`course_halfwidth_m`), and the OCS floor
    (`Final.floor_m`, C++) is the W OCS's definition in Python (`Final.ocs_m`) there and NaN elsewhere,
    for an airport of two candidates and one of one padded beside it; the entry heights less their band are
    `entry_low_m`'s."""
    import math

    from vocabulary.masks.procedure import entry_low_m, final_values

    two, one = _mixed_finals()
    values = final_values([two, one], 2)
    rows = 0
    for b, airport in enumerate((two, one)):
        for k, final in enumerate(airport):
            assert np.array_equal(values[b, k], final.values())
            candidate = final.geometry.candidates[k]
            course = math.radians(candidate.course_deg)
            points, wanted = [], []
            for d in (-300.0, -0.1, 0.1, final.faf_m / 2.0, final.faf_m - 0.1, final.faf_m + 0.1,
                      final.faf_m + 1_000.0, *np.linspace(-300.0, final.faf_m + 1_000.0, 81)):
                half = float(course_halfwidth_m(max(d, 0.0), final.cone))
                for across in (0.0, 0.5, 0.999, 1.001, 3.0, -0.999, -1.001):
                    off = across * half
                    points.append((candidate.threshold_e_m - d * math.sin(course) + off * math.cos(course),
                                   candidate.threshold_n_m - d * math.cos(course) - off * math.sin(course)))
                    wanted.append((0.0 <= d <= final.faf_m and abs(across) < 1.0, d))
            e, n = (np.array(v) for v in zip(*points))
            inside, floor = final.inside(e, n), final.floor_m(e, n)
            assert inside.tolist() == [w for w, _ in wanted], (b, k)
            # the optimizer's judge's region (`traffic_scene.final`, Python) is the same as the masks' (C++)
            before, right, _ = relative_to_threshold(e, n, 0.0, candidate.threshold_e_m, candidate.threshold_n_m,
                                                     candidate.course_deg)
            assert inside.tolist() == inside_final(before, right, final.faf_m, final.cone).tolist(), (b, k)
            d = np.array([d for _, d in wanted])
            assert np.isnan(floor[~inside]).all()
            assert np.allclose(floor[inside], final.ocs_m(d[inside]), rtol=0.0, atol=1e-6)
            assert inside.any() and not inside.all()
            assert final.inside(e[0], n[0]).shape == ()                # one point: its own shape
            rows += len(e)
    assert np.isnan(values[1, 1]).all()                              # the airport of one candidate: padded with NaN
    masks = ProcedureMasks([two, one], words, ProcedureRules(due_s=DUE_S))
    assert masks.entry_low[0].tolist() == [entry_low_m(f, words) for f in two]
    assert masks.entry_low[1, 0] == entry_low_m(one[0], words) and np.isnan(masks.entry_low[1, 1])
    assert rows > 1000


def test_an_aircrafts_procedure_masks_do_not_depend_on_the_other_aircraft_of_its_batch(words):
    """B14: the masks of a batch of 400 aircraft of two airports (one with fewer candidates: its arrays padded) are
    each aircraft's masks alone — random rows inside, outside and at the edge of each final's region (positions drawn
    about the FAF and the cone's edge), heights about the edge, the DA and the entry height, ground speeds of 50 to
    90 m/s, under G held, ended and none, every runway word, over 12 rows, each row's masks asked before its
    `after_row`, with rule 4 on (T 8 s); and a copy (`select`) keeps them. The rules themselves are the tests above, the
    arrays the finals' definition (the test before); positions not in float64 are refused."""
    two, one = _mixed_finals()
    count = 400
    airports = [two if b % 3 else one for b in range(count)]
    rules = ProcedureRules(ALWAYS_ON | {Rule.LPV_CONE}, 8.0, due_s=DUE_S)
    together = ProcedureMasks(airports, words, rules)
    alone = [ProcedureMasks([airport], words, rules) for airport in airports]
    rng = np.random.default_rng(14)
    final = two[0]
    for row in range(12):
        d = np.where(rng.random(count) < 0.7, rng.uniform(-500.0, FAF_M + 2_000.0, count),
                     FAF_M + rng.normal(0.0, 5.0, count))
        half = course_halfwidth_m(np.maximum(d, 0.0), final.cone)
        off = half * rng.choice([0.0, 0.5, 0.999, 1.0, 1.001, 2.0], count) * rng.choice([-1.0, 1.0], count)
        e, n = -d, off                     # the test airport's courses are 090° from thresholds at e = 0: d before it
        base = rng.choice([final.entry_m, final.decision_m, 200.0, 600.0], count)
        h = base + rng.normal(0.0, 30.0, count)
        v = rng.uniform(50.0, 90.0, count)
        before = rng.random(count) < 0.2
        after = before & (rng.random(count) < 0.5)
        together.track(e, n, h, before)
        for b, m in enumerate(alone):
            m.track(e[b: b + 1], n[b: b + 1], h[b: b + 1], before[b: b + 1])
        runway = np.array([rng.integers(len(a)) for a in airports])
        for go_around in (after, before):
            for column in ProcedureMasks.columns:
                batch = together.permitted(column, runway, go_around, e, n, h, v, *no_words(count))
                single = [m.permitted(column, runway[b: b + 1], go_around[b: b + 1], e[b: b + 1], n[b: b + 1],
                                      h[b: b + 1], v[b: b + 1], *no_words(1))[0] for b, m in enumerate(alone)]
                assert np.array_equal(batch, np.stack(single)), (row, column)
        together.after_row(e, n, h, after)
        for b, m in enumerate(alone):
            m.after_row(e[b: b + 1], n[b: b + 1], h[b: b + 1], after[b: b + 1])
        for b, m in enumerate(alone):
            width = len(airports[b])                                   # the batch pads an airport of fewer candidates
            for attribute in ("joined", "dipped"):
                state = getattr(together, attribute)[b]
                assert np.array_equal(state[:width], getattr(m, attribute)[0]) and not state[width:].any(), (row, b)
            assert together.cleared[b] == m.cleared[0], (row, b)
    assert together.joined.any() and together.dipped.any() and not together.joined.all()   # the rows reach every case
    picked = [3, 3, 0]
    copy = together.select(picked)                                     # a speaker's copy keeps each aircraft's state
    none, kept = np.zeros(len(picked), dtype=np.int64), np.zeros(len(picked), dtype=bool)
    for column in ProcedureMasks.columns:
        single = [alone[b].permitted(column, none[:1], kept[:1], e[b: b + 1], n[b: b + 1], h[b: b + 1],
                                     v[b: b + 1], *no_words(1))[0] for b in picked]
        assert np.array_equal(copy.permitted(column, none, kept, e[picked], n[picked], h[picked], v[picked],
                                             *no_words(len(picked))), np.stack(single))
    assert not together.permitted(HEADING, runway, after, e, n, h, v, *no_words(count))[:, 1:].all()   # rule 4
    with pytest.raises(TypeError, match="float64 positions"):
        masks(words).track(np.array([0.0], dtype=np.float32), np.array([0.0]), np.array([500.0]), np.array([False]))


#: Rule 4 on at Δ 4 s: T = Δ + the heading lead (the test spec's 4 s).
LATERAL = ProcedureRules(ALWAYS_ON | {Rule.LPV_CONE}, 8.0, due_s=DUE_S)


#: Rules 4–6 on at Δ 4 s.
FULL = ProcedureRules(ALWAYS_ON | {Rule.LPV_CONE, Rule.LEGS, Rule.LEGS_FLOOR}, 8.0, due_s=DUE_S)


def _turned_finals(course_deg):
    """`finals()` with both candidates' courses turned to ``course_deg`` (the thresholds kept)."""
    import dataclasses

    geometry = parallel_airport()
    turned = dataclasses.replace(geometry, candidates=type(geometry.candidates)(
        dataclasses.replace(c, course_deg=course_deg) for c in geometry.candidates))
    return tuple(Final(turned, k, FAF_M, fas_course_geometry(3000.0), (), MISSED_M) for k in range(2))


def test_the_rules_a_loop_builds_are_its_contract_s_with_t_from_its_interval(words):
    """The procedure rules a loop builds from its mask contract (`ProcedureRules.of`): the contract's procedure rules,
    T = 2Δ where rule 4, 5, 8 or 9 is on; as the C++ masks read them, the rules' numbers. A T given where no rule
    reads it or missing where one does, rule 5 without rule 6 and a rule of the loops are refused."""
    t = 8.0
    v9 = ProcedureRules.of(APPROACH_V9, 4.0)
    assert v9 == ProcedureRules(frozenset({Rule(r) for r in (1, 2, 3, 4, 8, 9, 10, 11, 13, 14, 15, 16)}), t, due_s=4.0)
    legs = MaskContract("legs", tuple(sorted({*APPROACH_V9.rules, Rule.LEGS, Rule.LEGS_FLOOR})))
    assert ProcedureRules.of(legs, 4.0).rules == v9.rules | {Rule.LEGS, Rule.LEGS_FLOOR}
    nothing = ProcedureRules.of(MaskContract("nothing", ()), 4.0)
    assert nothing == ProcedureRules(frozenset(), due_s=4.0)
    assert nothing.values()["rules"] == [] and v9.values()["rules"] == [1, 2, 3, 4, 8, 9, 10, 11, 13, 14, 15, 16]
    assert ProcedureRules(due_s=DUE_S).rules == ALWAYS_ON == {Rule.OCS_FLOOR, Rule.DA_FLOOR, Rule.NO_CLIMB_BEFORE_JOIN}
    for wrong, match in (((ALWAYS_ON | {Rule.LPV_CONE},), "T of rules 4"), ((ALWAYS_ON, t), "T of rules 4"),
                         ((frozenset({Rule.LEGS}), t), "rules 5 and 6"),
                         ((frozenset({Rule.SEPARATION}),), "act in the loops")):
        with pytest.raises(ValueError, match=match):
            ProcedureRules(*wrong, due_s=DUE_S)


def test_with_no_rule_the_procedure_masks_block_nothing(words):
    """A contract with no rule (the grammar alone): no rule of the procedure masks binds — 15 km out under the DA, the
    lowest class in force, every class stays sayable and no bound is given; 2 km out under the OCS floor too; and a
    go-around under the missed approach altitude may say every heading."""
    rules = ProcedureRules.of(MaskContract("nothing", ()), 4.0)
    final = finals()[0]
    for e, height in ((-15_000.0, final.decision_m - 100.0), (-2_000.0, float(final.ocs_m(np.array(2_000.0))) - 20.0)):
        m = ProcedureMasks([finals()], words, rules)
        assert permitted(m, words, ALTITUDE, e=e, height=height, altitude=0).all(), e
        floor, ceiling = bounds(m, e=e, height=height)
        assert math.isnan(floor) and ceiling == top_of(words)
    m = ProcedureMasks([finals()], words, rules)
    _row(m, e=-4_000.0, height=250.0)
    assert permitted(m, words, HEADING, e=-3_000.0, height=200.0, go_around=True).all()


def test_the_general_group_without_the_procedure_floors_at_the_da_only_before_the_final(words):
    """The procedure group off, the general group on: rule 2's DA is the floor outside the region only (14 CFR 91.175
    (c): below the DA the approach continues to the landing; the user 2026-11-20). Inside the region there is then no
    floor: 3 km before the threshold every level is sayable (under "final" none below the OCS floor there, which is
    above the DA); 30 km out the levels below the DA are not, under either. (v9 without its terrain floor: rules 15
    and 16 have their own tests.)"""
    final = finals()[0]
    ocs = float(final.ocs_m(np.array(3000.0)))
    below_ocs = np.flatnonzero(~meets(words, ocs, math.nan)).tolist()
    below_da = np.flatnonzero(~meets(words, final.decision_m, math.nan)).tolist()
    assert ocs > final.decision_m and below_da
    flat = MaskContract("v9-flat", tuple(r for r in APPROACH_V9.rules if r not in (Rule.TERRAIN, Rule.TERRAIN_TABLE)))
    no_final = MaskContract("no-final", tuple(r for r in flat.rules
                                              if r not in (Rule.OCS_FLOOR, Rule.NO_CLIMB_BEFORE_JOIN)))
    for groups in (no_final, flat):
        m = ProcedureMasks([finals()], words, ProcedureRules.of(groups, 4.0))
        m.track(np.array([-3000.0]), np.array([0.0]), np.array([ocs + 30.0]), np.array([False]))
        ok = permitted(m, words, ALTITUDE, e=-3000.0, height=ocs + 30.0)
        blocked = [v for v in range(words.n_altitude_classes) if not ok[1 + v]]
        assert blocked == ([] if groups is no_final else below_ocs), groups
        m = ProcedureMasks([finals()], words, ProcedureRules.of(groups, 4.0))
        m.track(np.array([-30_000.0]), np.array([0.0]), np.array([1500.0]), np.array([False]))
        ok = permitted(m, words, ALTITUDE, e=-30_000.0, height=1500.0)
        assert not any(ok[1 + v] for v in below_da), groups


def test_rule_4_blocks_the_heading_words_whose_straight_run_leaves_the_region(words):
    """Rule 4 on "09"'s final (course 090°): 5 km out on the centreline at 70 m/s (a run of 560 m), the course and the
    reverse stay inside, a right angle either way leaves. Near the FAF
    the reverse leaves (back beyond the FAF); 300 m before the threshold the course leaves (past it). "Unchanged"
    is never blocked; outside the region, under G and with the rule off nothing is. The region is the runway in force's
    (inside "09L"'s alone: blocked under "09L", not under "09"); a faster aircraft runs further."""
    final = finals()[0]
    on, off = ProcedureMasks([finals()], words, LATERAL), ProcedureMasks([finals()], words, ProcedureRules(due_s=DUE_S))
    relative = [words.heading_relative_deg(k) for k in range(words.n_heading)]
    course, back, across = relative.index(0.0), relative.index(180.0), relative.index(90.0)

    def heading(m, e, **kwargs):
        return permitted(m, words, HEADING, e=e, height=500.0, **kwargs)

    mid = heading(on, -5_000.0)
    assert mid[0] and mid[1 + course] and mid[1 + back] and not mid[1 + across]
    assert not mid[1 + relative.index(-90.0)]
    # clockwise from the course: 200 m right of the centreline (south of it), +45° runs further right and leaves,
    # -45° runs back toward it; 200 m left, the other way round
    right, left = heading(on, -5_000.0, n=-200.0), heading(on, -5_000.0, n=200.0)
    assert right[1 + relative.index(-45.0)] and not right[1 + relative.index(45.0)]
    assert left[1 + relative.index(45.0)] and not left[1 + relative.index(-45.0)]
    near_faf = heading(on, -(FAF_M - 300.0))
    assert near_faf[1 + course] and not near_faf[1 + back]
    near_threshold = heading(on, -300.0)
    assert near_threshold[0] and not near_threshold[1 + course] and near_threshold[1 + back]
    assert heading(on, -20_000.0).all() and heading(on, -5_000.0, go_around=True).all() and heading(off, -5_000.0).all()
    beside = PARALLEL_SPACING_M
    assert finals()[1].inside(np.array(-5_000.0), np.array(beside)) and not final.inside(np.array(-5_000.0),
                                                                                           np.array(beside))
    assert heading(on, -5_000.0, n=beside, runway=0).all() and not heading(on, -5_000.0, n=beside, runway=1)[1 + across]
    slow, fast = heading(on, -5_000.0, speed=50.0), heading(on, -5_000.0, speed=90.0)
    assert (fast <= slow).all() and (fast != slow).any()


def test_rule_4_off_blocks_no_heading_word_and_leaves_the_other_columns_as_they_are(words):
    """With the rule off every heading word is permitted everywhere; the altitude column and its bounds are the same with
    the rule on and off (rule 4 rules the heading column alone): random rows inside, outside and at the edge of the
    region, under G and not, both runways."""
    rng = np.random.default_rng(4)
    count = 300
    on, off = ProcedureMasks([finals()] * count, words, LATERAL), ProcedureMasks([finals()] * count, words, ProcedureRules(due_s=DUE_S))
    for _ in range(4):
        e, n = rng.uniform(-FAF_M - 1_000.0, 500.0, count), rng.uniform(-600.0, PARALLEL_SPACING_M + 600.0, count)
        h, v = rng.uniform(100.0, 1_200.0, count), rng.uniform(50.0, 90.0, count)
        go_around = rng.random(count) < 0.2
        runway = rng.integers(2, size=count)
        for m in (on, off):
            m.track(e, n, h, go_around)
        assert off.permitted(HEADING, runway, go_around, e, n, h, v, *no_words(count)).all()
        assert not on.permitted(HEADING, runway, go_around, e, n, h, v, *no_words(count)).all()
        assert np.array_equal(on.permitted(ALTITUDE, runway, go_around, e, n, h, v, *no_words(count)),
                              off.permitted(ALTITUDE, runway, go_around, e, n, h, v, *no_words(count)))
        assert np.array_equal(np.array(on.bounds(runway, go_around, e, n, h, v, *no_words(count))),
                              np.array(off.bounds(runway, go_around, e, n, h, v, *no_words(count))), equal_nan=True)
        for m in (on, off):
            m.after_row(e, n, h, go_around)


def test_rule_4_turns_with_the_course(words):
    """Rule 4 depends only on the position relative to the runway: on finals of courses 033° and 271.4°
    (`_turned_finals`), a point at the same distance before the threshold and the same distance right of the
    centreline as on 090°'s permits the same heading words, for points inside each final's region and about its edge,
    ground speeds of 40 to 95 m/s, T for Δ 2, 4 and 8 s, both runways; outside the region every word is permitted."""
    rng = np.random.default_rng(33)
    count = 120
    blocked = kept = 0
    for horizon in (4.0, 8.0, 16.0):
        runway = rng.integers(2, size=count)
        d = rng.uniform(-200.0, FAF_M + 200.0, count)
        right = course_halfwidth_m(np.maximum(d, 0.0), finals()[0].cone) * rng.uniform(-1.05, 1.05, count)
        v = rng.uniform(40.0, 95.0, count)
        answers = []
        for course in (90.0, 33.0, 271.4):
            two = _turned_finals(course)
            c = np.radians(course)
            threshold = np.array([[two[k].geometry.candidates[k].threshold_e_m,
                                   two[k].geometry.candidates[k].threshold_n_m] for k in runway])
            e = threshold[:, 0] - d * np.sin(c) + right * np.cos(c)
            n = threshold[:, 1] - d * np.cos(c) - right * np.sin(c)
            m = ProcedureMasks([two] * count, words, ProcedureRules(ALWAYS_ON | {Rule.LPV_CONE}, horizon, due_s=DUE_S))
            answers.append(m.permitted(HEADING, runway, np.zeros(count, bool), e, n, np.full(count, 500.0), v,
                                       *no_words(count)))
            outside = ~np.array([bool(two[k].inside(np.array(e[b]), np.array(n[b]))) for b, k in enumerate(runway)])
            assert answers[-1][outside].all()
        assert np.array_equal(answers[0], answers[1]) and np.array_equal(answers[0], answers[2]), horizon
        blocked, kept = blocked + int((~answers[0]).sum()), kept + int(answers[0][:, 1:].sum())
    assert blocked > 1000 and kept > 1000


#: The go-around group's rules.
GO_AROUND_RULES = frozenset({Rule.REAPPROACH, Rule.NO_GO_AROUND_PAST_DA, Rule.ENTRY_FLOOR_AFTER_GO_AROUND,
                             Rule.MISSED_ALTITUDE, Rule.STRAIGHT_CLIMB})


#: The go-around group at Δ 4 s (T = 8 s), rules 4–6 off.
GO_AROUND = ProcedureRules(ALWAYS_ON | GO_AROUND_RULES, 8.0, due_s=DUE_S)


#: The go-around group and rule 9 at Δ 4 s.
INTERCEPT = ProcedureRules(ALWAYS_ON | GO_AROUND_RULES | {Rule.INTERCEPT_ANGLE}, 8.0, due_s=DUE_S)


#: Rule 9 alone at Δ 4 s.
INTERCEPT_ONLY = ProcedureRules(ALWAYS_ON | {Rule.INTERCEPT_ANGLE}, 8.0, due_s=DUE_S)


def _heading_words(m, words, *, e, n=0.0, go_around=False, speed=70.0, height=500.0):
    """The heading words the masks ``m`` permit one aircraft at ``(e, n)`` ``height`` up under "09" and G
    ``go_around``, by relative heading (deg → permitted); "unchanged" under the key None."""
    row = permitted(m, words, HEADING, e=e, n=n, height=height, go_around=go_around, speed=speed)
    return {None: bool(row[0]), **{words.heading_relative_deg(k): bool(row[1 + k]) for k in range(words.n_heading)}}


def _row(m, *, e, n=0.0, before=False, after=False, height=500.0):
    """One row of one aircraft taken on as a speaking loop takes it: G ``before`` the row, ``after`` its runway word."""
    args = (np.array([e]), np.array([n]), np.array([height]))
    m.track(*args, np.array([before]))
    m.after_row(*args, np.array([after]))


def test_the_go_around_rules_read_the_regulations_numbers(words):
    """The numbers of rules 8 and 9 the C++ reads are the regulations' (`traffic_scene.final`)."""
    assert INTERCEPT.values() == {"rules": [1, 2, 3, 8, 9, 10, 11, 13, 14], "heading_horizon_s": 8.0, "due_s": DUE_S,
                                  "max_intercept_deg": 30.0, "gate_beyond_faf_m": 1852.0,
                                  "gate_min_m": 5 * 1852.0, "outside_gate_m": 2 * 1852.0}


def test_the_da_point_is_where_the_glidepath_reaches_the_da(words):
    """`Final.da_point_m`: the published glidepath there is at the DA (to the millimetre), a few hundred metres out."""
    final = finals()[0]
    assert 100.0 < final.da_point_m < 2_000.0
    assert abs(float(final.glidepath_m(np.array(final.da_point_m))) - final.decision_m) < 1e-3


def test_the_go_around_row_turns_under_rule_8(words):
    """The row that says "go-around" 3 km before "09"'s threshold, 50 m right of the centreline, above the missed
    approach altitude (rule 14 holds no heading there), is not held to the course — rule 8 rules it from that row: a
    turn away from the course (+90°, +45°) is permitted, one back across it inside the gate (-90°) is not."""
    height = MISSED_M + 100.0
    m = ProcedureMasks([finals()], words, INTERCEPT)
    _row(m, e=-4_000.0, height=height)                                  # joined, no go-around
    m.track(np.array([-3_000.0]), np.array([-50.0]), np.array([height]), np.array([False]))
    at = _heading_words(m, words, e=-3_000.0, n=-50.0, go_around=True, height=height)
    assert at[None] and at[0.0] and at[90.0] and at[45.0] and not at[-90.0]


def test_rule_11_floors_the_approach_after_a_go_around_at_the_entry_height(words):
    """Rule 11 (the user, 2026-11-17): an aircraft that went around on "09"'s final and ended its go-around 15 km out,
    outside the region, says no target under the entry height (the glidepath at the FAF); for an aircraft that never
    went around, and without the go-around group, the DA is the floor. One that ends its go-around under the entry
    height (dipped: rule 3 bars the climb) may climb back to it: the ceiling is the entry height. Inside the region,
    after the join, the OCS floor rules again."""
    final = finals()[0]
    floors = {}
    for name, rules in (("on", INTERCEPT), ("off", INTERCEPT_ONLY)):
        m = ProcedureMasks([finals()], words, rules)
        _row(m, e=-4_000.0, height=300.0)                                   # joined
        _row(m, e=-3_000.0, height=300.0, after=True)                       # "go-around"
        _row(m, e=-15_000.0, height=900.0, before=True)                     # its runway word ends G, outside
        assert not m.joined[0, 0]
        floors[name] = bounds(m, e=-15_000.0, height=900.0, altitude=level_of(words, 900.0))[0]
    assert floors == {"on": pytest.approx(final.entry_m), "off": pytest.approx(final.decision_m)}
    fresh = ProcedureMasks([finals()], words, INTERCEPT)
    assert bounds(fresh, e=-15_000.0, height=900.0)[0] == floors["off"]
    low = ProcedureMasks([finals()], words, INTERCEPT)
    _row(low, e=-4_000.0, height=300.0)
    _row(low, e=-3_000.0, height=250.0, after=True)
    _row(low, e=-15_000.0, height=250.0, before=True)                       # ends G 250 m up, under the entry height
    assert low.dipped[0, 0] and low.reapproach[0]
    assert bounds(low, e=-15_000.0, height=250.0) == (pytest.approx(final.entry_m), pytest.approx(final.entry_m))
    _row(low, e=-6_000.0, height=500.0)                                     # joins the final
    ocs = float(final.ocs_m(np.array(6_000.0 - 70.0 * DUE_S)))              # rule 1 where the target is due
    floor = bounds(low, e=-6_000.0, height=500.0)[0]
    assert floor == pytest.approx(ocs) and floor < final.entry_m


def test_rule_13_climbs_a_go_around_to_the_missed_approach_altitude_and_holds_it_there(words):
    """Rule 13 (the user, 2026-12-06: M is where the go-around's climb ends, not a target each step must reach): in G
    under the missed approach altitude M, the targets lie between the aircraft's height and M — the classes whose band
    meets [height, M], not "unchanged" with a class under the aircraft in force; at M and above, at or above M. Out of
    G, and without the go-around group, the classes under the aircraft stay and "unchanged" too. A go-around far under
    M is not refused: its floor is its own height."""
    final = finals()[0]
    on, off = GO_AROUND, ProcedureRules(due_s=DUE_S)

    def masks_of(rules):
        m = ProcedureMasks([finals()], words, rules)
        _row(m, e=-4_000.0, height=250.0)                                   # joined
        return m

    def altitude(rules, go_around, in_force, height=200.0):
        return permitted(masks_of(rules), words, ALTITUDE, e=-3_000.0, height=height, go_around=go_around,
                         altitude=in_force)

    below = level_of(words, 120.0)                                     # a class under the aircraft
    said = altitude(on, True, below)
    climb = meets(words, 200.0, final.missed_m)
    assert not said[0] and said[1:].tolist() == climb.tolist() and climb.any() and not climb.all()
    assert not said[1 + level_of(words, final.missed_m + 300.0)]       # no target above M under it
    assert bounds(masks_of(on), e=-3_000.0, height=200.0, go_around=True) == (200.0, pytest.approx(final.missed_m))
    assert altitude(on, True, level_of(words, 200.0))[0]               # "unchanged" at its own height
    above = final.missed_m + 50.0
    floor, ceiling = bounds(masks_of(on), e=-3_000.0, height=above, go_around=True)
    assert floor == pytest.approx(final.missed_m) and ceiling == top_of(words)   # no rule's ceiling: the grid's top
    assert altitude(on, True, level_of(words, final.missed_m), height=above)[0]
    for out in (altitude(on, False, below), altitude(off, True, below)):
        assert out[0] and out[1 + below]


def test_a_final_without_a_missed_approach_altitude_is_refused():
    """Every final has its M (rule 13 reads it): a final without one is refused by name."""
    with pytest.raises(ValueError, match="no missed approach altitude M"):
        Final(parallel_airport(), 0, FAF_M, fas_course_geometry(3000.0), (), math.nan)


def test_rule_14_holds_the_heading_of_a_go_around_under_the_missed_approach_altitude(words):
    """Rule 14: in G, under the missed approach altitude M by more than the band of the level
    nearest M, the only heading word is "unchanged"; at M (within that band) and above it, the headings rule 8 permits;
    out of G, or without the go-around group, the heading is not held."""
    final = finals()[0]
    band = words.altitude_tolerance_m(level_of(words, final.missed_m))
    on, off = GO_AROUND, ProcedureRules(due_s=DUE_S)

    def headings(rules, go_around, height):
        m = ProcedureMasks([finals()], words, rules)
        _row(m, e=-4_000.0, height=250.0)                                   # joined
        return permitted(m, words, HEADING, e=-3_000.0, height=height, go_around=go_around)

    under = headings(on, True, final.missed_m - band - 1.0)
    assert under[0] and not under[1:].any()
    for out in (headings(on, True, final.missed_m - band + 1.0), headings(on, True, final.missed_m + 300.0),
                headings(on, False, final.missed_m - band - 1.0), headings(off, True, final.missed_m - band - 1.0)):
        assert out[0] and out[1:].any()


def test_rule_8_keeps_the_interception_outside_the_approach_gate(words):
    """Rule 8 (7110.65BB 5-9-1 a, 5-9-2 a): after a go-around, before the aircraft joins a final again. "09"'s FAF is
    9 km out: the gate is max(9 km + 1 NM, 5 NM) = 10,852 m, an interception at least 2 NM outside it, 14,556 m. 3 km
    left of the centreline (north): 6 km out a word towards the course (+45°, +90°) meets it inside — blocked; along it
    (0°) or away from it (-90°) meets nothing — permitted. 20 km out +90° and +45° meet it beyond 14,556 m and far
    from the aircraft — permitted. 300 m from the centreline at 20 km, +45° reaches the course within T (560 m at 70
    m/s) at more than 30° — blocked; +30° is permitted. Once the aircraft joins a final the rule ends; with the rules off
    nothing is blocked."""
    on, off = ProcedureMasks([finals()], words, GO_AROUND), ProcedureMasks([finals()], words, ProcedureRules(due_s=DUE_S))
    for m in (on, off):
        _row(m, e=-3_000.0)                                             # joined
        _row(m, e=-2_000.0, after=True)                                 # "go-around"
        _row(m, e=2_000.0, before=True)                                 # past the threshold: a runway word ends G
    near = _heading_words(on, words, e=-6_000.0, n=3_000.0)
    assert near[None] and near[0.0] and near[-90.0] and not near[45.0] and not near[90.0]
    assert all(_heading_words(off, words, e=-6_000.0, n=3_000.0).values())
    far = _heading_words(on, words, e=-20_000.0, n=3_000.0)
    assert far[90.0] and far[45.0] and far[0.0]
    close = _heading_words(on, words, e=-20_000.0, n=300.0)
    assert not close[45.0] and not close[90.0] and close[30.0] and close[0.0]
    closer = _heading_words(on, words, e=-20_000.0, n=200.0)      # +30° reaches it within T (400 m): at 30°, permitted
    assert closer[30.0] and not closer[35.0] and not closer[45.0]
    for m in (on, off):
        _row(m, e=-20_000.0, n=300.0)
        _row(m, e=-8_000.0)                                             # inside the region: joined again
    assert all(_heading_words(on, words, e=-6_000.0, n=3_000.0).values())


def test_rule_4_and_rule_8_together_permit_a_heading_only_where_both_do(words):
    """`approach-v7` (the user, 2026-11-21): after a go-around, before the join, rule 4 (the LPV cone) and rule 8 (the
    interception outside the gate) both act on the heading column; a word is permitted only where each rule alone
    permits it, and over the rows asked each rule removes some word the other permits."""
    lpv = ProcedureRules(ALWAYS_ON | {Rule.LPV_CONE}, 8.0, due_s=DUE_S)
    both = ProcedureRules(ALWAYS_ON | GO_AROUND_RULES | {Rule.LPV_CONE}, 8.0, due_s=DUE_S)
    masks = [ProcedureMasks([finals()], words, rules) for rules in (lpv, GO_AROUND, both)]
    for m in masks:
        _row(m, e=-3_000.0)                                             # joined
        _row(m, e=-2_000.0, after=True)                                 # "go-around"
        _row(m, e=2_000.0, before=True)                                 # past the threshold: a runway word ends G
    only_4 = only_8 = 0
    for e in (-4_000.0, -6_000.0, -8_000.0, -12_000.0, -20_000.0):
        for n in (-3_000.0, -600.0, -150.0, 150.0, 600.0, 3_000.0):
            cone, gate, together = (_heading_words(m, words, e=e, n=n) for m in masks)
            assert together == {k: cone[k] and gate[k] for k in cone}, (e, n)
            only_4 += sum(gate[k] and not cone[k] for k in cone)
            only_8 += sum(cone[k] and not gate[k] for k in cone)
    assert only_4 and only_8


def test_rule_9_limits_the_interception_angle_before_the_join(words):
    """Rule 9 (7110.65BB 5-9-2 a, TBL 5-9-1), out of G, before the join: 200 m north of "09"'s centreline 20 km out
    at 70 m/s (T's run 560 m), +30° reaches the course after 400 m — permitted; +35°, +45° and +90° within T and
    steeper — blocked. 3 km north, every word reaches it beyond T — permitted. Unlike rule 8 it does not read where the
    course is met: 10 km out (beyond the FAF, inside the gate), 200 m north, +30° is permitted. Inside the region after
    the join, and with the rule off, it blocks nothing."""
    on, off = ProcedureMasks([finals()], words, INTERCEPT), ProcedureMasks([finals()], words, GO_AROUND)
    for m in (on, off):
        m.track(np.array([-20_000.0]), np.array([200.0]), np.array([800.0]), np.array([False]))
    close = _heading_words(on, words, e=-20_000.0, n=200.0)
    assert close[None] and close[0.0] and close[30.0] and not close[35.0] and not close[45.0] and not close[90.0]
    assert close[-90.0] and close[180.0]                                  # away from the course: meets nothing
    assert all(_heading_words(off, words, e=-20_000.0, n=200.0).values())
    assert all(_heading_words(on, words, e=-20_000.0, n=3_000.0).values())
    inside_gate = _heading_words(on, words, e=-10_000.0, n=200.0)         # beyond the FAF, inside the gate
    assert inside_gate[30.0] and not inside_gate[45.0]
    _row(on, e=-5_000.0)                                                   # joined
    assert all(_heading_words(on, words, e=-5_000.0, n=20.0).values())


def test_the_go_around_state_travels_with_its_aircraft(words):
    """`reapproach` is state like the join: a copy of some aircraft (`select`), copies together (`together`) and a
    state set back (`keep`) carry it with each aircraft."""
    m = ProcedureMasks([finals()] * 2, words, GO_AROUND)
    m.track(np.array([-3_000.0, -3_000.0]), np.zeros(2), np.full(2, 400.0), np.array([True, False]))
    assert m.reapproach.tolist() == [True, False]
    assert m.select([1, 0]).reapproach.tolist() == [False, True]
    assert ProcedureMasks.together([(m, [1]), (m, [0, 0])]).reapproach.tolist() == [False, True, True]
    earlier = m.select([0, 1])
    m.track(np.array([-3_000.0, -3_000.0]), np.zeros(2), np.full(2, 400.0), np.array([True, True]))
    m.keep(earlier, np.array([False, True]))
    assert m.reapproach.tolist() == [True, False]


#: A procedure for "09" (FAF 9 km west of its threshold, course 090°): the final branch IF → FAF, and three
#: transitions — WEST → NORTH → IF and NORTH → IF (sharing the leg NORTH → IF) and SOUTH → IF; 90° turns at NORTH and at the IF.
#: Floors above E: 600 m to the FAF, 900 m to the IF, 1500 m to NORTH.
IF_ = ProcedurePoint("IF", -20_000.0, 0.0, 900.0)


FAF_POINT = ProcedurePoint("FAF", -FAF_M, 0.0, 600.0)


NORTH = ProcedurePoint("NORTH", -20_000.0, 12_000.0, 1_500.0)


WEST = ProcedurePoint("WEST", -35_000.0, 12_000.0, None)


SOUTH = ProcedurePoint("SOUTH", -20_000.0, -12_000.0, None)


#: The legs of `procedure_legs`, by place.
TO_FAF, WEST_LEG, NORTH_LEG, SOUTH_LEG = range(4)


def procedure_legs():
    return build_legs([IF_, FAF_POINT], [[WEST, NORTH, IF_], [NORTH, IF_], [SOUTH, IF_]], FAF_M)


def branch_finals(legs=None):
    """`finals()` with the procedure's legs on "09" ("09L" has none)."""
    geometry = parallel_airport()
    return (Final(geometry, 0, FAF_M, fas_course_geometry(3000.0), procedure_legs() if legs is None else legs, MISSED_M),
            Final(geometry, 1, FAF_M, fas_course_geometry(3000.0), (), MISSED_M))


def as_set(bits):
    return frozenset(i for i in range(64) if int(bits) >> i & 1)


def at_row(m, e, n, height=1_500.0, go_around=False):
    """One aircraft's row taken on (`track`; G the same after the row)."""
    m.track(np.array([e]), np.array([n]), np.array([height]), np.array([go_around]))


def test_the_legs_are_built_from_the_branches():
    """`build_legs`: the shared leg once; each leg's floor its last fix's, the legs following it, the FAF leg into the
    final; a turn disk at a fix a turn follows, radius the half width there; the primary area 2 NM wide, narrowing from
    2 NM before the PFAF to the X OCS's boundary there."""
    legs = procedure_legs()
    assert len(legs) == 4
    assert [leg.floor_m for leg in legs] == [600.0, 1_500.0, 900.0, 900.0]
    assert [leg.following for leg in legs] == [(), (NORTH_LEG,), (TO_FAF,), (TO_FAF,)]
    assert [leg.into_final for leg in legs] == [True, False, False, False]
    assert np.isnan(legs[TO_FAF].turn_radius_m)
    assert all(legs[i].turn_radius_m == pytest.approx(PRIMARY_HALF_WIDTH_M) for i in (WEST_LEG, NORTH_LEG, SOUTH_LEG))
    to_faf = legs[TO_FAF]
    assert float(to_faf.half_width_at(np.array(to_faf.length_m - PFAF_TAPER_M - 1.0))) == PRIMARY_HALF_WIDTH_M
    assert float(to_faf.half_width_at(np.array(to_faf.length_m))) == pytest.approx(x_ocs_half_width_m(FAF_M))
    on_leg = cpp.legs_region(np.repeat(to_faf.values()[None], 3, axis=0), np.array([-FAF_M - 1.0] * 2 + [-FAF_M + 1.0]),
                             np.array([x_ocs_half_width_m(FAF_M) - 5.0, x_ocs_half_width_m(FAF_M) + 5.0, 0.0]))
    assert on_leg.tolist() == [True, False, False]                       # cut at the FAF: the final's region


def test_a_leg_from_beyond_30_nm_of_the_arp_is_wide_until_its_narrowing_ends():
    """8260.58D Table 1-2-1 note 2: 4 NM each side beyond 30 NM of the ARP (the frame's origin), narrowing at 30° to
    2 NM after it."""
    start = ProcedurePoint("FAR", -70_000.0, 0.0, None)
    legs = build_legs([start, ProcedurePoint("FAF", -FAF_M, 0.0, 600.0)], [], FAF_M)
    leg = legs[0]
    crossing = 70_000.0 - 30 * 1852.0
    assert leg.wide_until_m == pytest.approx(crossing)
    assert float(leg.half_width_at(np.array(crossing - 1.0))) == WIDE_HALF_WIDTH_M
    assert float(leg.half_width_at(np.array(crossing + WIDE_TAPER_M / 2))) == pytest.approx(
        (WIDE_HALF_WIDTH_M + PRIMARY_HALF_WIDTH_M) / 2)
    assert float(leg.half_width_at(np.array(crossing + WIDE_TAPER_M + 1.0))) == PRIMARY_HALF_WIDTH_M


def test_build_legs_refuses_what_the_masks_cannot_read():
    """Refused by name: a shared leg whose branches code other floors, no leg into the FAF, a fix two legs leave, a leg followed by none, a leg whose last fix codes no
    floor, a turn whose fly-by cut leaves the legs' areas (120°; 90° is built above), more than 64 legs."""
    with pytest.raises(ValueError, match="two branches code other floors"):
        build_legs([IF_, FAF_POINT], [[NORTH, IF_], [NORTH, ProcedurePoint("IF", -20_000.0, 0.0, 950.0)]], FAF_M)
    with pytest.raises(ValueError, match="no leg ends at the FAF"):
        build_legs([FAF_POINT], [[NORTH, IF_]], FAF_M)
    with pytest.raises(ValueError, match="fixes two legs leave"):
        build_legs([IF_, FAF_POINT], [[NORTH, IF_], [NORTH, ProcedurePoint("Y", -25_000.0, 0.0, 900.0)]], FAF_M)
    with pytest.raises(ValueError, match="no leg follows it"):
        build_legs([IF_, FAF_POINT], [[SOUTH, ProcedurePoint("Z", -25_000.0, -3_000.0, 900.0)]], FAF_M)
    with pytest.raises(ValueError, match="codes no lowest altitude"):
        build_legs([IF_, FAF_POINT], [[SOUTH, ProcedurePoint("IF", -20_000.0, 0.0, None)]], FAF_M)
    behind = ProcedurePoint("B", -20_000.0 + 10_000.0 * np.cos(np.radians(60.0)), 10_000.0 * np.sin(np.radians(60.0)),
                            None)
    with pytest.raises(ValueError, match="cuts .* inside the fix"):
        build_legs([IF_, FAF_POINT], [[behind, IF_]], FAF_M)
    chain = [ProcedurePoint(f"P{i}", -55_000.0 + 500.0 * i, 0.0, 900.0) for i in range(66)]
    with pytest.raises(ValueError, match="at most 64"):
        build_legs([*chain, FAF_POINT], [], FAF_M)


def test_a_legs_region_is_its_primary_area_and_its_turn_disk():
    """`cpp.legs_region` (the masks' `on_leg`): along each leg, within its half width there and not beyond it; not
    before its start or past its end, except inside the turn disk about its last fix where a turn follows."""
    for leg in procedure_legs():
        along, across = np.array([leg.along_e, leg.along_n]), np.array([leg.along_n, -leg.along_e])
        start = np.array([leg.start_e_m, leg.start_n_m])
        points, wanted = [], []
        for s in (0.25 * leg.length_m, 0.5 * leg.length_m, 0.75 * leg.length_m):
            w = float(leg.half_width_at(np.array(s)))
            for off, inside in ((0.0, True), (w - 5.0, True), (5.0 - w, True), (w + 5.0, False), (-w - 5.0, False)):
                points.append(start + s * along + off * across)
                wanted.append(inside)
        points.append(start - 50.0 * along)                     # before its start (no turn disk there)
        wanted.append(False)
        past = start + (leg.length_m + 0.5 * PRIMARY_HALF_WIDTH_M) * along
        points.append(past)                                      # past its end: inside the turn disk only
        wanted.append(not np.isnan(leg.turn_radius_m))
        if not np.isnan(leg.turn_radius_m):                      # just outside the turn disk
            points.append(start + (leg.length_m + 1.05 * leg.turn_radius_m) * along)
            wanted.append(False)
        points = np.array(points)
        got = cpp.legs_region(np.repeat(leg.values()[None], len(points), axis=0), points[:, 0], points[:, 1])
        assert got.tolist() == wanted, leg


def _walks(rng, count, rows):
    """``count`` aircraft wandering over the procedure's area for ``rows`` rows, 300–900 m a row."""
    e = np.empty((rows, count))
    n = np.empty((rows, count))
    e[0], n[0] = rng.uniform(-38_000.0, -6_000.0, count), rng.uniform(-15_000.0, 15_000.0, count)
    heading = rng.uniform(0.0, 2 * np.pi, count)
    for r in range(1, rows):
        heading = heading + rng.normal(0.0, 0.6, count)
        step = rng.uniform(300.0, 900.0, count)
        e[r], n[r] = e[r - 1] + step * np.sin(heading), n[r - 1] + step * np.cos(heading)
    return e, n


def test_an_aircraft_on_a_transition_converges_on_its_branch(words):
    """The legs it may be on: on the north transition, only its leg; at the IF, where the south transition's turn disk
    overlaps, the north leg and the leg to the FAF — never the south one, which a fresh aircraft there may be on; off
    every leg it may be on, every leg holding it again; a go-around clears them, and the row whose word ends G reads (and keeps) the legs
    holding it there; joining the final ends them."""
    m = ProcedureMasks([branch_finals()], words, FULL)
    at_row(m, -20_000.0, 6_000.0)
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG}
    at_row(m, -20_000.0, 1_000.0)
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG, TO_FAF}
    fresh = ProcedureMasks([branch_finals()], words, FULL)
    at_row(fresh, -20_000.0, 1_000.0)
    assert as_set(fresh.on_legs[0, 0]) == {NORTH_LEG, TO_FAF, SOUTH_LEG}
    at_row(m, -20_000.0, -5_000.0)                             # off both: on the south leg alone, as a fresh aircraft
    assert as_set(m.on_legs[0, 0]) == {SOUTH_LEG}
    at_row(m, -17_000.0, -4_000.0, go_around=True)
    assert m.on_legs[0, 0] == 0
    # the row whose runway word ends G reads the legs holding it there (rules 5 and 6 act on that row), and keeps them:
    # 3 km east of the south leg (the half width 2 NM), at 95 m/s for T 8 s (760 m) east runs off it, west, north and
    # south stay on it; the floor is the south leg's, 900 m
    own = frozenset({SOUTH_LEG})
    relative = [words.heading_relative_deg(k) for k in range(words.n_heading)]
    heading = permitted(m, words, HEADING, e=-17_000.0, n=-4_000.0, height=1_500.0, speed=95.0)
    assert not heading[1 + relative.index(0.0)]
    assert all(heading[1 + relative.index(r)] for r in (180.0, 90.0, -90.0))
    levels = permitted(m, words, ALTITUDE, e=-17_000.0, n=-4_000.0, height=1_500.0)
    floor = 900.0
    assert levels[1:].tolist() == meets(words, floor, math.nan).tolist()
    m.after_row(np.array([-17_000.0]), np.array([-4_000.0]), np.array([1_500.0]), np.array([False]))
    assert as_set(m.on_legs[0, 0]) == own
    at_row(m, -12_000.0, 0.0)
    assert as_set(m.on_legs[0, 0]) == {TO_FAF}
    at_row(m, -8_000.0, 0.0)                                   # joined
    assert m.on_legs[0, 0] == 0 and m.joined[0, 0]
    at_row(m, -12_000.0, 0.0)                                  # back on the leg after joining: the final rules
    assert m.on_legs[0, 0] == 0


def test_rule_5_blocks_the_heading_words_that_run_off_the_legs(words):
    """On the north transition 3 km east of its line (the half width 2 NM), at 95 m/s for T 8 s (760 m): east runs off
    it, west and south stay on it. The same row under "lpv-cone" or "final", under G, or under "09L" (no legs) blocks
    nothing."""
    relative = [words.heading_relative_deg(k) for k in range(words.n_heading)]
    east, west, south = relative.index(0.0), relative.index(180.0), relative.index(90.0)
    here = dict(e=-17_000.0, n=6_000.0, height=1_500.0, speed=95.0)
    m = ProcedureMasks([branch_finals()], words, FULL)
    at_row(m, here["e"], here["n"])
    ok = permitted(m, words, HEADING, **here)
    assert ok[0] and not ok[1 + east] and ok[1 + west] and ok[1 + south]
    # clockwise from the course: near the south leg's first fix, +90° (south) runs back past its start, -90° along it
    first = ProcedureMasks([branch_finals()], words, FULL)
    at_row(first, -20_000.0, -11_500.0)
    near = permitted(first, words, HEADING, e=-20_000.0, n=-11_500.0, height=1_500.0, speed=95.0)
    assert not near[1 + relative.index(90.0)] and near[1 + relative.index(-90.0)]
    for rules in (LATERAL, ProcedureRules(due_s=DUE_S)):
        other = ProcedureMasks([branch_finals()], words, rules)
        at_row(other, here["e"], here["n"])
        assert permitted(other, words, HEADING, **here).all()
    assert permitted(m, words, HEADING, **here, go_around=True).all()
    assert permitted(m, words, HEADING, **here, runway=1).all()


def test_rule_6_takes_the_lowest_floor_of_the_legs_an_aircraft_may_be_on(words):
    """On the legs the floor is the lowest floor of the legs it may be on, in place of the DA; the classes whose band
    meets it and above are sayable. WEST → NORTH alone: 1500 m; with NORTH → IF
    at the turn: 900 m; NORTH → IF and the leg to the FAF at the IF: 600 m. Off the legs, under G, and under the other
    rules the DA binds."""
    def floor_after(points, rules=FULL):
        m = ProcedureMasks([branch_finals()], words, rules)
        for e, n in points:
            at_row(m, e, n)
        return m

    def levels(m, e, n, go_around=False):
        return permitted(m, words, ALTITUDE, e=e, n=n, height=1_500.0, go_around=go_around)

    def expected(floor):
        return [True, *meets(words, floor, math.nan)]

    final = branch_finals()[0]
    assert [final.legs[i].floor_m for i in (WEST_LEG, NORTH_LEG, TO_FAF)] == [1_500.0, 900.0, 600.0]
    cases = [([(-27_000.0, 12_000.0)], 1_500.0, {WEST_LEG}),
             ([(-27_000.0, 12_000.0), (-19_800.0, 11_500.0)], 900.0, {WEST_LEG, NORTH_LEG}),
             ([(-20_000.0, 6_000.0), (-20_000.0, 1_000.0)], 600.0, {NORTH_LEG, TO_FAF})]
    for points, floor, on in cases:
        m = floor_after(points)
        assert as_set(m.on_legs[0, 0]) == on
        assert levels(m, *points[-1]).tolist() == expected(floor), floor
        assert bounds(m, e=points[-1][0], n=points[-1][1], height=1_500.0)[0] == floor
    da = final.decision_m
    off = floor_after([(-30_000.0, -14_000.0)])
    assert off.on_legs[0, 0] == 0 and levels(off, -30_000.0, -14_000.0).tolist() == expected(da)
    m = floor_after([(-20_000.0, 6_000.0)])
    assert levels(m, -20_000.0, 6_000.0, go_around=True).tolist() == expected(da)
    for rules in (LATERAL, ProcedureRules(due_s=DUE_S)):
        assert levels(floor_after([(-20_000.0, 6_000.0)], rules), -20_000.0, 6_000.0).tolist() == expected(da)


def test_without_the_legs_rules_the_legs_change_no_word(words):
    """Under "final" and "lpv-cone" a final's legs change no word of any column (random rows, both runways, G and
    not), and their state is still taken on (the same masks for a copy made under either)."""
    rng = np.random.default_rng(53)
    count, rows = 150, 12
    e, n = _walks(rng, count, rows)
    for rules in (ProcedureRules(due_s=DUE_S), LATERAL):
        with_legs = ProcedureMasks([branch_finals()] * count, words, rules)
        without = ProcedureMasks([finals()] * count, words, rules)
        for r in range(rows):
            h, v = rng.uniform(100.0, 1_800.0, count), rng.uniform(40.0, 95.0, count)
            go_around, runway = rng.random(count) < 0.1, rng.integers(2, size=count)
            for m in (with_legs, without):
                m.track(e[r], n[r], h, go_around)
            for column in ProcedureMasks.columns:
                assert np.array_equal(with_legs.permitted(column, runway, go_around, e[r], n[r], h, v, *no_words(count)),
                                      without.permitted(column, runway, go_around, e[r], n[r], h, v, *no_words(count))
                                      ), (rules, column)
            for m in (with_legs, without):
                m.after_row(e[r], n[r], h, go_around)


def test_copies_carry_the_legs_an_aircraft_may_be_on(words):
    """`select` and `together` keep each aircraft's legs, also with aircraft of finals without legs in one batch
    (their numbers of legs differ); `keep` sets them back."""
    m = ProcedureMasks([branch_finals(), finals()], words, FULL)
    m.track(np.array([-20_000.0, -20_000.0]), np.array([6_000.0, 6_000.0]), np.full(2, 1_500.0), np.zeros(2, bool))
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG} and m.on_legs[1, 0] == 0
    copy = m.select([1, 0, 0])
    assert copy.on_legs[:, 0].tolist() == [0, m.on_legs[0, 0], m.on_legs[0, 0]]
    joint = ProcedureMasks.together([(m.select([1]), [0]), (m.select([0]), [0])])
    assert joint.on_legs[:, 0].tolist() == [0, m.on_legs[0, 0]]
    where = (np.array([-17_000.0, -17_000.0]), np.array([6_000.0, 6_000.0]), np.full(2, 1_500.0), np.full(2, 95.0),
             *no_words(2))
    assert np.array_equal(joint.permitted(HEADING, np.zeros(2, np.int64), np.zeros(2, bool), *where),
                          m.select([1, 0]).permitted(HEADING, np.zeros(2, np.int64), np.zeros(2, bool), *where))
    earlier = m.select([0, 1])
    m.track(np.array([-20_000.0, -20_000.0]), np.array([-6_000.0, -6_000.0]), np.full(2, 1_500.0), np.zeros(2, bool))
    assert as_set(m.on_legs[0, 0]) == {SOUTH_LEG}
    m.keep(earlier, np.array([True, False]))
    assert as_set(m.on_legs[0, 0]) == {NORTH_LEG}


def test_below_a_leg_s_floor_rule_6_lets_an_aircraft_that_dipped_climb_back_to_it(words):
    """Rule 6 over rule 3 (the user, 2026-11-14): an aircraft on the leg to the FAF (floor 600 m) at 450 m, under the
    entry height before joining, under the floor: the ceiling is the floor (it may climb back to it, no higher); the
    classes whose band meets the floor are sayable. At or above the floor rule 3 bars the climb again (the ceiling the
    aircraft's height). Under "lpv-cone" the DA binds and the climb stays barred."""
    final = branch_finals()[0]
    floor = final.legs[TO_FAF].floor_m
    assert 450.0 < final.entry_m - words.altitude_tolerance_m(level_of(words, final.entry_m))
    m = ProcedureMasks([branch_finals()], words, FULL)
    for height in (450.0, floor - 5.0):
        at_row(m, -12_000.0, 0.0, height=height)
        assert m.dipped[0, 0] and bounds(m, e=-12_000.0, height=height) == (floor, floor)
        levels = permitted(m, words, ALTITUDE, e=-12_000.0, height=height)
        assert levels[1:].tolist() == meets(words, floor, floor).tolist() and levels[1:].any()
    at_row(m, -12_000.0, 0.0, height=floor + 20.0)
    assert bounds(m, e=-12_000.0, height=floor + 20.0) == (floor, floor + 20.0)
    cone = ProcedureMasks([branch_finals()], words, LATERAL)
    at_row(cone, -12_000.0, 0.0, height=450.0)
    assert bounds(cone, e=-12_000.0, height=450.0) == (pytest.approx(final.decision_m), 450.0)


def test_w6_an_air_referenced_heading_word_runs_at_the_airspeed_plus_the_wind(words):
    """W6: under an air-referenced vocabulary a heading word's straight run (rule 4) is the heading flown at the
    airspeed, plus the wind. In a calm at the ground speed the masks are the ground-referenced ones, bit for bit. 200 m
    right of the centreline, in a wind that turns the course heading at 70 m/s into the track 45° left of the course
    (toward the centreline) at 70 m/s over the ground, the course heading is judged as that track is under the ground
    reading (permitted); in the mirrored wind, as the track 45° right (blocked)."""
    import math
    from dataclasses import replace

    on = ProcedureMasks([finals()], words, LATERAL)
    on_air = ProcedureMasks([finals()], Words(replace(words.spec, words_frame="air")), LATERAL)
    relative = [words.heading_relative_deg(k) for k in range(words.n_heading)]
    course, left, right = relative.index(0.0), relative.index(-45.0), relative.index(45.0)

    def heading(e, n=0.0, air=None, speed=70.0):
        return (on if air is None else on_air).permitted(HEADING, np.array([0]), np.array([False]), np.array([e]),
                                                         np.array([n]), np.array([500.0]), np.array([speed]),
                                                         *no_words(1), air=air)[0]

    for e, n in ((-5_000.0, 0.0), (-5_000.0, -200.0), (-300.0, 0.0), (-(FAF_M - 300.0), 0.0), (-20_000.0, 0.0)):
        calm = (np.array([70.0]), np.array([0.0]), np.array([0.0]))
        np.testing.assert_array_equal(heading(e, n, air=calm), heading(e, n))
    ground = heading(-5_000.0, n=-200.0)                     # 200 m right (south) of the centreline of course 090°
    assert ground[1 + left] and not ground[1 + right]
    # course 090°: along the course is east, its right is south. The course heading at 70 m/s is (70, 0) in the
    # course's axes (along, right); the track 45° left at 70 m/s is (70 cos 45°, −70 sin 45°): the wind is their
    # difference, (70 cos 45° − 70, −70 sin 45°), i.e. east 70 cos 45° − 70 and north 70 sin 45°
    along, across = 70.0 * math.cos(math.radians(45.0)) - 70.0, -70.0 * math.sin(math.radians(45.0))
    toward = heading(-5_000.0, n=-200.0, air=(np.array([70.0]), np.array([along]), np.array([-across])))
    away = heading(-5_000.0, n=-200.0, air=(np.array([70.0]), np.array([along]), np.array([across])))
    assert toward[1 + course] == ground[1 + left] and away[1 + course] == ground[1 + right]
    assert toward[1 + course] and not away[1 + course]


def test_w6_the_masks_refuse_a_position_without_the_air_motion_its_vocabulary_reads(words):
    """W6: an air-referenced vocabulary's heading masks read each aircraft's airspeed and wind; a position without them
    is refused by name (and a ground-referenced one's with them), never read as the ground's; the altitude column reads
    none of it."""
    from dataclasses import replace

    one = np.array([1.0])
    blown = (one * 70.0, one * 0.0, one * 0.0)
    air_masks = ProcedureMasks([finals()], Words(replace(words.spec, words_frame="air")), ProcedureRules(due_s=DUE_S))
    at = (np.array([0]), np.array([False]), one * -5_000.0, one * 0.0, one * 500.0, one * 70.0, *no_words(1))
    with pytest.raises(ValueError, match="air-referenced vocabulary's heading masks read each aircraft's airspeed"):
        air_masks.permitted(HEADING, *at)
    with pytest.raises(ValueError, match="ground-referenced vocabulary's heading masks read no airspeed"):
        masks(words).permitted(ALTITUDE, *at, air=blown)
    air_masks.permitted(ALTITUDE, *at)
