"""Stage C, C2: the edge features (post-edges-v3) and the tokens of the traffic attention (post-training §3, §4 item 1,
§8 C2; D23, D31, D98)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from labeller.artefact import load_candidates
from traffic_scene.judge_rules import IFR_ARRIVALS, IFR_DEPARTURES_V2
from traffic_scene.separation import VERTICAL_MIN_M, judged_pair, judged_pairs
from ts_transformer.post.conformance import (
    EDGES_REFERENCE_SCHEMA, reference_steps, require_conforming_edges, write_edge_reference,
)
from ts_transformer.post.edges import (
    EDGES_SCHEMA, HEIGHT_SCALE_M, RELATIONS, SCALE_M, TOKEN_FEATURES, Pairs, each_tokens, tokens, window_tokens,
)
from traffic_windows.recorded import KINDS, Aircraft, AircraftAt
from traffic_windows.runways import airport_separation
from traffic_windows.scene import airport_scenes
from traffic_windows.judge import joined, scene_aircraft, scene_position_at, traffic
from traffic_windows.motion import motion
from ts_transformer.tests.post_support import (
    airport, at_step, categories, finals, scene_artefact, straight_in, train_noon, two_tier_windows,
)
from ts_transformer.tests.support import INSTRUCTION_STEP_S

DELTA = 4.0
F = {name: k for k, name in enumerate(TOKEN_FEATURES)}


def _stream():
    """Five train flights onto 09 and 09L (891 m apart: dependent parallels), some in the air together."""
    return {"train": [straight_in("KXXX:a", train_noon(0.0)), straight_in("KXXX:b", train_noon(100.0)),
                      straight_in("KXXX:c", train_noon(150.0), runway="09L", offset_n=891.0),
                      straight_in("KXXX:d", train_noon(210.0), typecode=None),
                      straight_in("KXXX:e", train_noon(260.0), speed_mps=65.0)]}


@pytest.fixture
def built(tmp_path):
    spec = scene_artefact(tmp_path / "art", _stream(), interval_s=DELTA)
    geometries = load_candidates(tmp_path / "art")
    scenes, signals = airport_scenes(tmp_path / "art", "train", spec, DELTA, geometries, categories)
    windows = two_tier_windows(tmp_path / "art", "train", spec, DELTA, scenes, signals)
    return geometries["KXXX"], airport_separation(geometries["KXXX"]), scenes["KXXX"], windows


def _tokens(own, others, geometry, separation, *, contract=IFR_DEPARTURES_V2, time_s=1.0e6, position_at=None):
    """The tokens of ``own`` and ``others`` on the judge's scene of the two (its releases from ``position_at``: none,
    where not given), and the scene."""
    scene = traffic(joined(own, others), geometry, separation, finals(geometry), 2.0, time_s=time_s,
                    position_at=position_at or (lambda key, at_s: None))
    return tokens(own, others, geometry, separation, scene, contract, 2.0), scene


def _own(window, time_s):
    return AircraftAt.of([window.commanded.at_step(time_s, DELTA)])


def _step_tokens(window, geometry, separation, time_s):
    own, others = _own(window, time_s), window.scene.others_at(time_s, window.commanded.key)
    scene = traffic(joined(own, others), geometry, separation, finals(geometry), INSTRUCTION_STEP_S, time_s=time_s,
                    position_at=scene_position_at(window.scene, window.commanded_all))
    return tokens(own, others, geometry, separation, scene, window.scene.judge, INSTRUCTION_STEP_S)


def test_no_feature_reads_a_later_row(built):
    geometry, separation, scene, windows = built
    window = windows[3]
    time_s = window.first_step_s + 40.0
    before = _step_tokens(window, geometry, separation, time_s)
    assert len(before) >= 2

    def later_changed(flight):
        row = flight.row_at(time_s) if flight.start_s <= time_s <= flight.end_s else -1
        keep = slice(0, row + 1) if row >= 0 else slice(0, 0)
        noise = np.arange(len(flight.e_m)) * 37.0
        noise[keep] = 0.0
        return replace(flight, e_m=flight.e_m + noise, n_m=flight.n_m - noise, height_m=flight.height_m + noise)

    changed = replace(window, commanded=later_changed(window.commanded),
                      scene=scene.with_flights([later_changed(f) for f in scene.flights]))
    assert np.array_equal(before, _step_tokens(changed, geometry, separation, time_s))


def test_a_runway_changes_nothing_up_to_its_first_predicted_step(built):
    """D23 in a scene: a change of one aircraft's runway (a recorded aircraft's record, the commanded aircraft's word)
    leaves every token at the steps up to its first predicted step the same, bit for bit."""
    geometry, separation, scene, windows = built
    window = windows[2]                                   # c, on 09L, in the air with a, b, d, e
    for target in ("KXXX:d", "KXXX:e"):                 # both enter after c's row 0
        # its R is its runway said, row by row (D271): every runway word of its record changed
        flights = [replace(f, runway_index=1 - f.runway_index, runway_said=1 - f.runway_said) if f.key == target else f
                   for f in scene.flights]
        changed = replace(window, scene=scene.with_flights(flights))
        limit = scene.flights[scene.index[target]].first_step_s
        compared, differ = 0, 0
        for step in range(400):
            time_s = window.step_s(step)
            if time_s > window.commanded.end_s:
                break
            same = np.array_equal(_step_tokens(window, geometry, separation, time_s),
                                  _step_tokens(changed, geometry, separation, time_s))
            if time_s <= limit:
                assert same, (target, step)
                compared += 1
            else:
                differ += not same
        assert compared and differ           # and the runway is read once it is in force
    swapped = replace(window, commanded=replace(window.commanded, runway_index=0))
    for step in range(5):          # rows 0 … 16 s: up to the commanded aircraft's first predicted step
        time_s = window.step_s(step)
        assert np.array_equal(_step_tokens(window, geometry, separation, time_s),
                              _step_tokens(swapped, geometry, separation, time_s))


def test_a_permutation_of_the_other_aircraft_permutes_their_tokens():
    geometry = airport()
    separation = airport_separation(geometry)
    rng = np.random.default_rng(3)
    own = at_step(rng, 1)
    others = at_step(rng, 7, runway=1)
    order = rng.permutation(7)
    permuted = others.take(order)
    assert np.array_equal(_tokens(own, others, geometry, separation)[0][order],
                          _tokens(own, permuted, geometry, separation)[0])


def test_each_own_aircraft_reads_the_tokens_it_reads_alone_bit_for_bit():
    """Multi-aircraft control S2. `each_tokens` gives each own aircraft the tokens of `tokens`, bit for bit, on the
    judge's scene of them all (a pair rule reads only its pair). The test uses several counts of aircraft, some motions
    unknown, some runways not in force, and no other aircraft."""
    geometry = airport()
    separation = airport_separation(geometry)
    rng = np.random.default_rng(5)
    releases = 0
    for owns_count, others_count in ((1, 1), (2, 7), (5, 3), (9, 17), (3, 0)):
        owns = at_step(rng, owns_count)
        known = rng.random(owns_count) > 0.2
        owns = replace(owns, known=known, runway_index=np.where(
            known, rng.integers(-1, 2, owns_count), -1).astype(owns.runway_index.dtype))
        others = at_step(rng, others_count, runway=1)
        if others_count:            # a departure within its minute, its release finite, and an other track
            others = AircraftAt.of([*(_one(others, k) for k in range(others_count)),
                                    _departure("dep", 1_500.0, 891.0, 60.0, "09L", 12.0),
                                    Aircraft("over", (-4_000.0, -4_000.0, 2_500.0), (-4_000.0, -4_160.0, 2_500.0),
                                             True, -1, None, False, False, kind="other")])
        aircraft = scene_aircraft(owns, others)
        roll = {key: (-9_000.0 - 300.0 * k, 0.0) for k, key in enumerate(owns.keys)}
        position_at = lambda key, at_s: roll.get(key)     # noqa: E731
        scene = traffic(aircraft, geometry, separation, finals(geometry), 2.0, time_s=1.0e6, position_at=position_at)
        found = each_tokens(aircraft, owns_count, geometry, Pairs(separation), scene, IFR_DEPARTURES_V2, 2.0)
        assert len(found) == owns_count
        releases += int(np.isfinite(scene.before_at_roll_m).sum())
        # the judge's own pairs, as the window loop keeps them after a row flown, give the same tokens
        judged = {(p.i, p.j): p for p in judged_pairs(scene, separation, IFR_DEPARTURES_V2)}
        held = window_tokens(aircraft, owns_count, geometry, Pairs(separation),
                             motion(aircraft.at, aircraft.before, aircraft.known, 2.0), scene, IFR_DEPARTURES_V2,
                             views=np.tile(np.arange(owns_count, len(aircraft)), (owns_count, 1)), judged=judged)
        for i, got in enumerate(found):
            alone, alone_scene = _tokens(owns.take([i]), others, geometry, separation, position_at=position_at)
            both = joined(owns.take([i]), others)       # the default view of `window_tokens`
            (viewed,) = window_tokens(both, 1, geometry, Pairs(separation),
                                      motion(both.at, both.before, both.known, 2.0), alone_scene, IFR_DEPARTURES_V2)
            assert got.dtype == np.float32 and np.array_equal(got, alone) and np.array_equal(got, viewed)
            assert np.array_equal(got, held[i])
    assert releases                                         # a release read


def _one(aircraft, k):
    """Aircraft ``k`` of ``aircraft`` as an `Aircraft`."""
    return Aircraft(aircraft.keys[k], tuple(aircraft.at[k]), tuple(aircraft.before[k]), bool(aircraft.known[k]),
                    int(aircraft.runway_index[k]), aircraft.category[k], False, False)


def test_a_kind_is_one_of_three_and_only_a_departure_has_a_departure_runway():
    own = _arrival("me", -6_000.0, 0.0, 330.0, 0)
    for wrong in (own._replace(kind="glider"), own._replace(kind="departure"),
                  own._replace(departure_runway="09", since_liftoff_s=10.0)):
        with pytest.raises(ValueError, match="each kind of an AircraftAt"):
            AircraftAt.of([wrong])


def test_an_unknown_motion_gives_the_flag_and_zeros():
    geometry = airport()
    separation = airport_separation(geometry)
    rng = np.random.default_rng(4)
    own, others = at_step(rng, 1), at_step(rng, 3)
    # an aircraft at its row 0 has no runway in force (R is in force only after its first predicted step)
    unknown = replace(others, known=np.array([False, True, True]), before=others.before * np.array([[0.0], [1], [1]]),
                      runway_index=np.array([-1, 0, 0]))
    got, _ = _tokens(own, unknown, geometry, separation)
    motion_features = ["direction_sin", "direction_cos"]
    assert got[0, F["motion_unknown"]] == 1.0 and (got[1:, F["motion_unknown"]] == 0.0).all()
    assert (got[0, [F[n] for n in motion_features]] == 0.0).all()
    assert (got[1:, F["ground_speed"]] > 0.0).all()
    blind, _ = _tokens(replace(own, known=np.array([False]), runway_index=np.array([-1])), others, geometry, separation)
    assert (blind[:, F["motion_unknown"]] == 1.0).all()
    assert (blind[:, [F[n] for n in ("front", "left", "direction_sin", "direction_cos")]] == 0.0).all()
    assert (blind[:, F["height"]] != 0.0).all()


def _arrival(key, e, n, height, runway, speed=75.0):
    return Aircraft(key, (e, n, height), (e - 2.0 * speed, n, height + 3.0), True, runway, "F", False, False)


def _departure(key, e, n, height, runway, since_liftoff_s, track_deg=90.0, speed=80.0):
    step = 2.0 * speed * np.array([np.sin(np.radians(track_deg)), np.cos(np.radians(track_deg))])
    return Aircraft(key, (e, n, height), (e - step[0], n - step[1], height - 10.0), True, -1, None, False, False,
                    departure_runway=runway, since_liftoff_s=since_liftoff_s, kind="departure")


def _separation_of(got, scene, contract, separation, k):
    """The four separation features that the judge's answer on the pair (0, k + 1) gives (module docstring of edges)."""
    judged = judged_pair(scene, separation, contract, 0, k + 1)
    assert judged is not None and np.isfinite(judged.distance_m)
    return (np.arcsinh(judged.distance_m / SCALE_M), np.arcsinh(judged.required_m / SCALE_M),
            judged.vertical_m / HEIGHT_SCALE_M, VERTICAL_MIN_M / HEIGHT_SCALE_M if judged.heights else 0.0)


def test_the_kind_runway_and_separation_features_read_the_judge():
    """The kind one-hot, the runway relation (an arrival's runway in force, a departure's departure runway) and the
    lateral and vertical separation with their minima: the judge's answer on each pair, as `judged_pair` gives it."""
    geometry = airport()
    separation = airport_separation(geometry)
    own = AircraftAt.of([_arrival("me", -6_000.0, 0.0, 330.0, 0)])
    others = AircraftAt.of([
        _arrival("ahead", -2_000.0, 0.0, 120.0, 0),                       # in trail on 09 (J1): no vertical
        _arrival("joining", -15_000.0, 891.0, 1_400.0, -1),               # no runway in force: radar (J4)
        _departure("off 09L", 1_500.0, 891.0, 60.0, "09L", 10.0),         # 09L, not diverging: the release (J7)
        Aircraft("over", (-4_000.0, -4_000.0, 2_500.0), (-4_000.0, -4_160.0, 2_500.0), True, -1, None, False, False,
                 kind="other")])
    roll = {"me": (-8_400.0, 0.0)}                    # where the commanded aircraft was at the departure's roll start
    got, scene = _tokens(own, others, geometry, separation, position_at=lambda key, at_s: roll.get(key))
    assert scene.established[0] and scene.established[1]
    kinds = got[:, [F[k] for k in KINDS]]
    assert kinds.tolist() == [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    relations = got[:, [F[r] for r in RELATIONS]]
    assert relations[0, RELATIONS.index("same")] == 1 and relations[2, RELATIONS.index("dependent")] == 1
    assert relations[0].sum() == 1 and relations[2].sum() == 1 and (relations[[1, 3]] == 0).all()
    features = [F[n] for n in ("lateral", "lateral_required", "vertical", "vertical_required")]
    for k in range(4):
        assert got[k, features] == pytest.approx(_separation_of(got, scene, IFR_DEPARTURES_V2, separation, k), abs=1e-6)
    assert got[0, F["vertical_required"]] == 0.0 and got[1, F["vertical_required"]] > 0.0
    # the release: the commanded aircraft's distance before its threshold at the roll start, against 2 NM
    assert got[2, F["lateral"]] == pytest.approx(np.arcsinh(8_400.0 / SCALE_M), abs=1e-6)
    assert got[2, F["lateral_required"]] == pytest.approx(np.arcsinh(2.0 / 3.0), abs=1e-6)
    assert got[3, F["lateral_required"]] == pytest.approx(np.arcsinh(1.0), abs=1e-6)          # radar 3 NM
    assert got[1, F["height"]] == pytest.approx(1.07, abs=1e-6) and got[1, F["vertical"]] == pytest.approx(1.07)
    # the commanded aircraft without a runway in force: no relation, the judge's answer as before
    unsaid, _ = _tokens(replace(own, runway_index=np.array([-1])), others, geometry, separation,
                        position_at=lambda key, at_s: roll.get(key))
    assert (unsaid[:, [F[r] for r in RELATIONS]] == 0).all()


def test_a_pair_the_judge_leaves_alone_reads_its_distance_and_no_minimum():
    """A departure off the dependent parallel whose track diverges at least 30° from the arrival's course (5-8-5 a,
    J6) and a departure whose release cannot bind (the arrival was not in the air at its roll start): the pair's
    distance, no lateral and no vertical minimum. Under the arrivals' contract a departure is judged by radar (J4)."""
    geometry = airport()
    separation = airport_separation(geometry)
    own = AircraftAt.of([_arrival("me", -6_000.0, 0.0, 330.0, 0)])
    others = AircraftAt.of([_departure("turning", 2_500.0, 1_500.0, 150.0, "09L", 20.0, track_deg=45.0),
                            _departure("unseen", 1_500.0, 0.0, 60.0, "09", 10.0)])
    got, scene = _tokens(own, others, geometry, separation)
    assert scene.established[0]
    distance = np.hypot(others.at[:, 0] + 6_000.0, others.at[:, 1])
    assert got[:, F["lateral"]] == pytest.approx(np.arcsinh(distance / SCALE_M), abs=1e-6)
    assert (got[:, [F["lateral_required"], F["vertical_required"]]] == 0.0).all()
    radar, _ = _tokens(own, others, geometry, separation, contract=IFR_ARRIVALS)
    assert radar[:, F["lateral_required"]] == pytest.approx(np.arcsinh(1.0), abs=1e-6)
    assert (radar[:, F["vertical_required"]] > 0.0).all()


def test_the_edge_reference_is_read_again_and_a_difference_refused(built, tmp_path):
    geometry, _, _, windows = built
    steps = reference_steps(windows, np.random.default_rng(1337), {"KXXX": finals(geometry)}, INSTRUCTION_STEP_S,
                            per_airport=3, every_s=40.0)
    assert len(steps) > 5 and any(len(s.others) for s in steps)
    path = tmp_path / "ref" / "edges.npz"
    write_edge_reference(path, steps, {"KXXX": geometry}, INSTRUCTION_STEP_S, IFR_ARRIVALS.name)
    checked = require_conforming_edges(path)
    assert checked.steps == len(steps) and checked.tokens == sum(len(s.others) for s in steps)
    assert checked.max_difference == 0.0
    with pytest.raises(FileExistsError):
        write_edge_reference(path, steps, {"KXXX": geometry}, INSTRUCTION_STEP_S, IFR_ARRIVALS.name)
    with np.load(path) as arrays:
        data = {name: arrays[name] for name in arrays.files}
    # the check reads the reference's own geometry: another artefact's candidates change nothing
    assert require_conforming_edges(path).max_difference == 0.0
    for name, change in (("bad", lambda d: d["tokens"] + np.float32(1e-3)),
                         ("nan", lambda d: np.full_like(d["tokens"], np.nan))):
        np.savez(tmp_path / f"{name}.npz", **{**data, "tokens": change(data)})
        with pytest.raises(ValueError, match="does not conform"):
            require_conforming_edges(tmp_path / f"{name}.npz")
    moved = json.loads(str(data["geometries"]))
    moved["KXXX"]["candidates"][0]["course_deg"] += 20.0
    np.savez(tmp_path / "geometry.npz", **{**data, "geometries": np.array(json.dumps(moved))})
    with pytest.raises(ValueError, match="does not conform"):
        require_conforming_edges(tmp_path / "geometry.npz")
    np.savez(tmp_path / "old.npz", **{**data, "schema": np.array("post-edges-reference-v0")})
    with pytest.raises(ValueError, match=EDGES_REFERENCE_SCHEMA):
        require_conforming_edges(tmp_path / "old.npz")


def test_since_liftoff_reads_a_departures_time_from_its_lift_off_and_a_holding_one_no_minimum():
    """post-edges-v3: ``since_liftoff`` is a departure's time since its lift-off over `LIFTOFF_SCALE_S`, at most 1,
    negative before it (holding or rolling, `ifr-departures-v3`), 0 for an arrival or ``other`` aircraft; under v3 a
    holding departure's pair is left alone (J17): its distance, no minimum."""
    from traffic_scene.judge_rules import IFR_DEPARTURES_V3
    from ts_transformer.post.edges import LIFTOFF_SCALE_S

    geometry = airport()
    separation = airport_separation(geometry)
    own = AircraftAt.of([_arrival("me", -6_000.0, 0.0, 330.0, 0)])
    others = AircraftAt.of([_departure("holding", 0.0, -80.0, 0.0, "09", -300.0, speed=0.0),
                            _departure("airborne", 1_500.0, 0.0, 60.0, "09", 10.0),
                            _departure("long gone", 9_000.0, 0.0, 2_000.0, "09", 3 * LIFTOFF_SCALE_S),
                            _arrival("ahead", -2_000.0, 0.0, 120.0, 0)])
    got, scene = _tokens(own, others, geometry, separation, contract=IFR_DEPARTURES_V3,
                         position_at=lambda key, at_s: (-8_400.0, 0.0))
    assert got[:, F["since_liftoff"]] == pytest.approx([-300.0 / LIFTOFF_SCALE_S, 10.0 / LIFTOFF_SCALE_S, 1.0, 0.0])
    assert got[0, F["lateral"]] == pytest.approx(np.arcsinh(np.hypot(6_000.0, 80.0) / SCALE_M), abs=1e-6)
    assert got[0, F["lateral_required"]] == 0.0 and got[0, F["vertical_required"]] == 0.0
    assert EDGES_SCHEMA == "post-edges-v3"
