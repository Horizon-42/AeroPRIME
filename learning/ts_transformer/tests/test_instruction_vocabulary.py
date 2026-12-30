"""The instruction vocabulary's parts: the spec, the words, the grammar, the candidate runways, the envelopes,
the piecewise fit, the measurements and the artefact (design: docs/learning/ts_transformer/two_tier/design/vocabulary.md §3, §4)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from aerodynamic_model.common import GeodeticState
from flight_series.channels import channels_from_states

from vocabulary import envelope
from labeller import measure
from vocabulary.airport import AirportGeometry, relative_to_runway
from labeller.airport import airport_geometry, vertical_path
from labeller.artefact import (
    CANDIDATES_SCHEMA,
    SENTENCES_SCHEMA,
    TEST_OPENING,
    artefact_splits,
    keep_spec,
    load_candidates,
    load_day_split,
    load_sentences,
    load_signals,
    load_spec,
    reference_artefact,
    signals_flights,
    opened_from,
    write_candidates,
    write_sentences,
    write_signals,
    write_spec,
)
from labeller.read import admit, read_flight
from vocabulary.records import Refused
from vocabulary.piecewise import fit_pieces, moving_average
from vocabulary.signals import FlightSignals
from labeller.signals import signals_from_series
from vocabulary.spec import SPEC_SCHEMA, VocabularySpec
from vocabulary.words import (
    ALTITUDE, ANGLE_CLASSES, CLIMB, COLUMNS, DESCENT, LEVEL_FLIGHT, Words, compass_from_math_rad, math_rad_from_compass,
    wrap180,
)
from scenes.day_split import SealedDay
from ts_transformer.tests.support import (
    TEST_HAE_MINUS_MSL_M, TEST_RUNWAY_WIDTH_M, fixture_days, fly_legs, instruction_airport, instruction_flight,
    instruction_spec, landing_on,
)


@pytest.fixture
def geometry() -> AirportGeometry:
    return instruction_airport()


spec = instruction_spec


# ---- spec
def test_the_sha_is_stable_and_moves_with_any_field():
    a, b = spec(), spec()
    assert a.sha256 == b.sha256
    assert spec(level_band_m=25.0).sha256 == a.sha256
    assert spec(altitude_segment_steps_m=(60.0, 120.0, 450.0)).sha256 == a.sha256
    assert spec(heading_tolerance_deg=5.0).sha256 != a.sha256


def test_the_final_descent_tolerance_is_at_most_the_vertical_tolerance():
    """D66: H_final, the closed loop's vertical tolerance while "no level-off" is in force, is the smaller one; equal to H
    is the reading before D66."""
    assert (instruction_spec(closed_loop_final_vertical_m=15.0).closed_loop_final_vertical_m
            == instruction_spec().closed_loop_vertical_m == 15.0)
    assert instruction_spec(closed_loop_final_vertical_m=5.0).closed_loop_final_vertical_m == 5.0
    with pytest.raises(ValueError, match="the final descent's tolerance is the smaller one"):
        instruction_spec(closed_loop_final_vertical_m=15.5)
    with pytest.raises(ValueError, match="closed_loop_final_vertical_m must be positive"):
        instruction_spec(closed_loop_final_vertical_m=0.0)


def test_the_final_descent_lateral_tolerance_is_at_most_the_lateral_tolerance():
    """Y_final (the user, 2026-10-12), the closed loop's lateral tolerance while "no level-off" is in force, is the
    smaller one; equal to Y is the reading before it."""
    assert (instruction_spec().closed_loop_final_lateral_m == instruction_spec().closed_loop_lateral_m == 30.0)
    assert instruction_spec(closed_loop_final_lateral_m=15.0).closed_loop_final_lateral_m == 15.0
    with pytest.raises(ValueError, match="closed_loop_final_lateral_m above closed_loop_lateral_m"):
        instruction_spec(closed_loop_final_lateral_m=30.5)
    with pytest.raises(ValueError, match="closed_loop_final_lateral_m must be positive"):
        instruction_spec(closed_loop_final_lateral_m=0.0)
    assert instruction_spec(closed_loop_final_lateral_m=15.0).sha256 != instruction_spec().sha256


def test_from_dict_refuses_a_missing_or_an_extra_key_and_another_reading_rule():
    data = spec().to_dict()
    with pytest.raises(ValueError, match="missing"):
        VocabularySpec.from_dict({k: v for k, v in data.items() if k != "step_s"})
    with pytest.raises(ValueError, match="unexpected"):
        VocabularySpec.from_dict({**data, "stray": 1})
    with pytest.raises(ValueError, match="reading rule"):
        VocabularySpec.from_dict({**data, "reading_rule": "instruction-v0"})


@pytest.mark.parametrize("changes, message", [
    ({"heading_tolerance_deg": 2.0}, "half a heading step"),
    ({"altitude_segment_steps_m": (80.0, 120.0, 450.0)}, "whole number of 80 m steps"),
    ({"altitude_segment_tops_m": (1260.0, 1200.0, 5400.0)}, "whole number"),
    ({"altitude_segment_steps_m": (60.0, 120.0)}, "one step per segment top"),
    ({"go_around_along_m": (3000.0, -10000.0)}, "increasing pair"),
    ({"heading_step_deg": 7.0}, "does not divide 360"),
    ({"descent_angle_max_deg": 0.5}, "level_angle_deg at or above the steepest descent"),
    ({"climb_angle_max_deg": 0.4}, "level_angle_deg at or above the steepest descent or climb"),
    ({"ability_share": 0.0}, "ability_share 0.0 outside"),
])
def test_the_spec_refuses_inconsistent_values(changes, message):
    with pytest.raises(ValueError, match=message):
        spec(**changes)


# ---- words
def test_the_columns_are_four_and_the_class_counts_are_the_designs():
    """Stage B handover §2.1: runway, heading, altitude, speed (no angle column); 72 headings, 3 angle classes and
    40 level classes, 47 speeds (each column's "unchanged" apart)."""
    assert COLUMNS == ("runway", "heading", "altitude", "speed")
    assert Words(spec()).class_counts() == {"heading": 72, "altitude": 43, "speed": 47}


@pytest.mark.parametrize("course", [90.0, 122.3, 242.7, 302.3, 358.0, 2.0])
def test_heading_classes_are_relative_to_the_course_both_ways(course):
    """D8: class k is the track course + 5k°; class 0 is the course itself (KSTL's 2.3°-off-grid courses included),
    class 36 the opposite direction, 18 and 54 the base legs; the conversion wraps 0°/360° both ways."""
    words = Words(spec())
    assert words.heading_class(course, course) == 0
    assert words.heading_track_deg(0, course) == pytest.approx(course % 360.0)
    assert words.heading_track_deg(36, course) == pytest.approx((course + 180.0) % 360.0)
    assert words.heading_track_deg(18, course) == pytest.approx((course + 90.0) % 360.0)
    assert words.heading_track_deg(54, course) == pytest.approx((course - 90.0) % 360.0)
    for k in range(words.n_heading):
        track = words.heading_track_deg(k, course)
        assert 0.0 <= track < 360.0 and words.heading_class(track, course) == k
        assert words.heading_class(track + 2.4, course) == k and words.heading_class(track - 2.4 + 360.0, course) == k


def test_relative_headings_lie_in_the_half_open_circle():
    words = Words(spec())
    assert words.heading_relative_deg(0) == 0.0 and words.heading_relative_deg(36) == 180.0
    assert words.heading_relative_deg(37) == -175.0 and words.heading_relative_deg(71) == -5.0
    assert words.heading_index(-5.0) == 71 and words.heading_index(-180.0) == 36 and words.heading_index(357.6) == 0


def test_altitude_words_are_the_40_levels_of_three_segments():
    """D22: 60 m steps 0–1,260 m, 120 m to 2,700 m, 450 m to 5,400 m; ε is half the larger gap to a level's neighbours
    + 10 m — half the segment's step, except at a segment's top level, which takes the next segment's half step. The
    lowest level's band reaches half a step below E; no band lies lower (a target never lies below the runway)."""
    words = Words(spec())
    levels = words.altitude_levels
    assert len(levels) == 40 == words.n_altitude_levels
    assert levels.tolist() == [*np.arange(0.0, 1261.0, 60.0), *np.arange(1380.0, 2701.0, 120.0),
                               *np.arange(3150.0, 5401.0, 450.0)]
    level = words.level_class
    assert [words.altitude_tolerance_m(level(i)) for i in (0, 20, 21, 22, 32, 33, 34, 39)] == [
        40.0, 40.0, 70.0, 70.0, 70.0, 235.0, 235.0, 235.0]
    assert words.altitude_level_m(level(words.altitude_index(914.0))) == 900.0
    assert words.altitude_level_m(level(words.altitude_index(630.0))) == 600.0   # a tie goes to the lower level
    assert words.altitude_level_m(level(words.altitude_index(1319.0))) == 1260.0
    assert words.altitude_level_m(level(words.altitude_index(1321.0))) == 1380.0
    assert words.altitude_level_m(level(words.altitude_index(5600.0))) == 5400.0
    assert words.altitude_index(-30.0) == 0 and words.lower[ALTITUDE][level(0)] == -30.0
    assert words.band_value(ALTITUDE, level(0), 1.0) == 30.0 == words.band_value(ALTITUDE, level(1), 0.0)   # tiled
    with pytest.raises(ValueError, match="an angle class"):
        words.altitude_level_m(DESCENT)
    for outside in (5626.0, -31.0):
        with pytest.raises(ValueError, match="outside"):
            words.altitude_index(outside)


def test_the_angle_classes_are_the_three_bands_of_12_04():
    """The user, 2026-12-07 (the 12-04 bands kept): climb [−15°, −0.5°], level flight [−0.5°, 0.5°], descent
    [0.5°, 10°] (descending positive) are the first `ANGLE_CLASSES` altitude classes; a boundary angle goes to the
    class nearer level; an angle beyond the steepest raises; an angle class says no level."""
    words = Words(spec())
    assert ANGLE_CLASSES == 3 and (CLIMB, LEVEL_FLIGHT, DESCENT) == (0, 1, 2)
    bands = [(words.band_value(ALTITUDE, c, 0.0), words.band_value(ALTITUDE, c, 1.0)) for c in range(ANGLE_CLASSES)]
    assert bands == [pytest.approx((-15.0, -0.5)), pytest.approx((-0.5, 0.5)), pytest.approx((0.5, 10.0))]
    assert [words.angle_word(a)[0] for a in (-15.0, -0.5, 0.0, 0.5, 3.0, 10.0)] == [
        CLIMB, LEVEL_FLIGHT, LEVEL_FLIGHT, LEVEL_FLIGHT, DESCENT, DESCENT]
    index, position = words.angle_word(3.0)
    assert words.band_value(ALTITUDE, index, position) == pytest.approx(3.0)
    for outside in (-15.01, 10.01):
        with pytest.raises(ValueError, match="outside"):
            words.angle_word(outside)
    assert not words.is_level_class(DESCENT) and words.is_level_class(ANGLE_CLASSES)


def test_speed_words_are_speeds_only():
    words = Words(spec())
    assert words.speed_mps(words.speed_index(101.0)) == 100.0
    assert words.speed_mps(words.n_speed_levels - 1) == 250.0
    with pytest.raises(ValueError):
        words.speed_mps(words.n_speed_levels)              # v29: no "unspecified" class after the speeds
    with pytest.raises(ValueError):
        words.speed_index(10.0)


def test_compass_and_math_headings_round_trip():
    for track in (0.0, 45.0, 90.0, 225.0, 315.0):
        assert compass_from_math_rad(math_rad_from_compass(track)) == pytest.approx(track % 360.0)
    assert math.degrees(float(math_rad_from_compass(315.0))) % 360.0 == pytest.approx(135.0)
    assert float(wrap180(190.0)) == pytest.approx(-170.0)


# ---- airport
def _guided(**fields):
    """A harvest `Runway` stand-in that publishes a vertical path (TCH 15 m, 3°, DA 60 m above the threshold), with the
    fields the evaluation's assessment context reads (`trajectory_data_process.harvest.assessment_context.assessment_for_runway`: LPV, 45.72 m wide)."""
    published = {"threshold_crossing_height_m": 15.0, "published_glidepath_deg": 3.0,
                 "decision_height_above_threshold_m": 60.0, "elevation_msl_m": 124.7,
                 "published_minima": SimpleNamespace(vertically_guided=True, note="LPV"),
                 "airport": "KRDU", "elevation_hae_m": 124.7 + TEST_HAE_MINUS_MSL_M, "hae_minus_msl_m": TEST_HAE_MINUS_MSL_M,
                 "width_m": TEST_RUNWAY_WIDTH_M, "lpv_course_width_m": 106.68, "baro_vnav_minima": False,
                 **{name: "test" for name in ("width_source", "runway_source_cycle", "procedure_source_cycle",
                                              "position_source", "vertical_source", "course_source", "tch_source")}}
    return SimpleNamespace(**{**published, **fields})


def test_the_candidates_are_the_ends_with_a_published_vertical_path_with_the_configured_length():
    """D78: the candidates are the runway ends that publish a vertical path, whatever landed where; an end without one
    is a runway end, no candidate."""
    unguided = SimpleNamespace(vertically_guided=False, note="LNAV only")
    ends = [_guided(ident="23R", lat=35.8937988, lon=-78.7779999, course_deg=225.3),
            _guided(ident="05L", lat=35.8753, lon=-78.7970, course_deg=45.3, published_minima=unguided)]
    geometry = airport_geometry("KRDU", ends)
    (candidate,) = geometry.candidates
    assert candidate.ident == "23R"
    assert candidate.course_deg == pytest.approx(225.3) and candidate.elevation_m == pytest.approx(124.7)
    assert candidate.length_m == pytest.approx(3048.0)
    assert (candidate.threshold_e_m, candidate.threshold_n_m) == pytest.approx((843.0, 1683.0), abs=15.0)
    assert [end.ident for end in geometry.runway_ends] == ["05L", "23R"]      # every runway end, not only candidates
    assert AirportGeometry.from_dict(geometry.to_dict()) == geometry
    with pytest.raises(KeyError):
        geometry.candidate_index("05L")
    both = airport_geometry("KRDU", [ends[0], _guided(ident="05L", lat=35.8753, lon=-78.7970, course_deg=45.3)])
    assert [c.ident for c in both.candidates] == ["05L", "23R"]


def test_a_flight_landed_on_no_candidate_is_refused_and_counted_by_runway(monkeypatch):
    """D78: the signals runner's chunk keeps the flights landed on a candidate; one landed on another end is refused,
    counted by its runway, and counted in no other number (its type, its dynamics)."""
    from flight_series import series as series_module
    from ts_transformer.experiments import instruction_signals
    from labeller import signals as signals_module

    def flight(key, runway, typecode, dynamics):
        source = {"runway": runway, "resolved_typecode": typecode, "no_dynamics_reason": "none in the index"}
        return SimpleNamespace(dataset_id=key, scenario=SimpleNamespace(source=source, has_dynamics=dynamics))

    built = [flight("a", "09", "A320", True), flight("b", "27", "B738", False), flight("c", "27", "B738", True),
             flight("d", "09", "E75L", False)]
    monkeypatch.setattr(series_module, "load_flight_dicts", lambda manifests, include_flight_keys, verbose: [])
    monkeypatch.setattr(series_module, "build_series", lambda flights, config, row_start: (
        built, SimpleNamespace(to_dict=lambda: {"skipped": {}})))
    monkeypatch.setattr(instruction_signals, "long_enough", lambda series, config: True)
    monkeypatch.setattr(signals_module, "signals_from_series", lambda item, geometry: item.dataset_id)
    signals, _, short, typecodes, without_dynamics, not_candidate = instruction_signals._build(
        instruction_airport().to_dict(), "manifest.json", ["a", "b", "c", "d"])
    assert signals == ["a", "d"] and short == 0 and not_candidate == {"27": 2}
    assert typecodes == {"A320": 1, "E75L": 1} and without_dynamics == {"none in the index": 1}


def test_the_signals_keep_a_flight_with_one_lookback_and_one_row_after_it():
    """The artefact's population: a built flight is kept when it has ``seq_len`` observed rows and one supervision row
    after them (`instruction_signals.long_enough`)."""
    from flight_series.series_settings import SeriesSettings
    from flight_series.series import FlightSeries
    from ts_transformer.experiments.instruction_signals import long_enough

    config = SeriesSettings()

    def series(observed: int, supervised: int) -> FlightSeries:
        times = np.arange(supervised) * config.dt_s
        values = np.zeros((supervised, 6))
        return FlightSeries("x", SimpleNamespace(), None, times[:observed], values[:observed], times, values,
                            np.ones((supervised, 6)))

    length = config.seq_len
    assert long_enough(series(length, length + 1), config)
    assert long_enough(series(length + 5, length + 5), config)          # the remainder is an observed row
    assert not long_enough(series(length, length), config)              # no row after the lookback
    assert not long_enough(series(length - 1, length + 10), config)     # the lookback is short


def test_a_flight_added_or_removed_on_any_day_changes_no_candidate(tmp_path):
    """D78: no flight decides a candidate — the candidates are the published ends whatever the arrivals; the listing for
    the user (`instruction_signals --list-candidates`) gives each candidate's arrivals by split and the ends with
    arrivals that are none (their flights refused), test days only counted, the runway idents upper-case as the
    geometry's."""
    from ts_transformer.experiments.instruction_signals import candidate_listing, eligible_arrivals

    ends = [_guided(ident="23R", lat=35.8937988, lon=-78.7779999, course_deg=225.3),
            _guided(ident="05L", lat=35.8753, lon=-78.7970, course_deg=45.3)]
    geometry = airport_geometry("KRDU", ends)
    days = fixture_days()
    records = [{"flight_key": key, "runway": runway, "landing_time_utc": landing_on(split)}
               for key, runway, split in (("a", "23r", "train"), ("b", "32", "val"), ("c", "23R", "test"))]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": records}), encoding="utf-8")
    provenance = {"manifests": [{"airport": "KRDU", "source_records": [{"flight_key": k} for k in ("a", "b", "c")]}]}
    arrivals = eligible_arrivals(provenance, {"KRDU": manifest}, days)
    assert arrivals == [("train", "KRDU", "a", "23R"), ("val", "KRDU", "b", "32"), ("test", "KRDU", "c", "23R")]
    arrivals += [("train", "KSJC", "d", "30L"), ("train", "KSJC", "e", "23R")]          # another airport's
    listed = candidate_listing({"KRDU": geometry}, arrivals)["KRDU"]
    zero = {"test": 0, "val": 0, "select": 0, "train": 0}
    assert listed["candidates"] == {"05L": zero, "23R": {**zero, "train": 1, "test": 1}}
    assert listed["not_candidates"] == {"32": {**zero, "val": 1}}
    assert candidate_listing({"KRDU": geometry}, [])["KRDU"] == {"candidates": {"05L": zero, "23R": zero},
                                                                 "not_candidates": {}}                     # D78


def test_each_candidate_carries_its_published_vertical_path_into_candidates_json(tmp_path):
    """D61: the first runner reads each candidate's TCH, glidepath angle and DA from the harvest's runway data with the
    geometry, refuses a candidate without them (§4.2), and `candidates.json` holds them; the old format is refused."""
    from vocabulary.airport import VerticalPath

    end = dict(ident="23R", lat=35.8937988, lon=-78.7779999, course_deg=225.3)
    geometry = airport_geometry("KRDU", [_guided(**end, threshold_crossing_height_m=16.5, published_glidepath_deg=3.1)])
    from flight_scenarios.procedure_final import procedure_skeleton

    missed = procedure_skeleton("KRDU", "23R").missed_altitude_m          # M from the CIFP (the user, 2026-12-06)
    assert geometry.candidates[0].vertical_path == VerticalPath(16.5, 3.1, 60.0, missed)
    write_candidates(tmp_path, {"KRDU": geometry})
    assert load_candidates(tmp_path)["KRDU"] == geometry
    record = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    assert record["airports"]["KRDU"]["candidates"][0]["vertical_path"] == {
        "crossing_height_m": 16.5, "glidepath_deg": 3.1, "decision_height_m": 60.0, "missed_altitude_m": missed}
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "candidates.json").write_text(json.dumps({**record, "schema": "ts-instruction-candidates-v2"}),
                                                      encoding="utf-8")
    with pytest.raises(ValueError, match=f"is not a {CANDIDATES_SCHEMA} file"):
        load_candidates(tmp_path / "old")
    unguided = _guided(**end, published_minima=SimpleNamespace(vertically_guided=False, note="LNAV only"))
    assert airport_geometry("KRDU", [unguided]).candidates == ()       # D78: no vertical path, no candidate
    with pytest.raises(ValueError, match="publishes no decision altitude"):
        vertical_path("KRDU", unguided)
    with pytest.raises(ValueError, match="publishes no threshold crossing height or glidepath"):
        vertical_path("KRDU", _guided(**end, threshold_crossing_height_m=None))


def test_relative_position_signs(geometry):
    candidate = geometry.candidates[0]                 # threshold at the origin, course 090
    rel = relative_to_runway(np.array([-3000.0, -3000.0, 500.0]), np.array([0.0, -200.0, 0.0]),
                             np.array([90.0, 80.0, 90.0]), np.array([300.0, 300.0, 100.0]), candidate)
    assert rel.before_threshold_m.tolist() == pytest.approx([3000.0, 3000.0, -500.0])
    assert rel.right_of_course_m.tolist() == pytest.approx([0.0, 200.0, 0.0])    # south of an eastbound course is right
    assert rel.track_minus_course_deg.tolist() == pytest.approx([0.0, -10.0, 0.0])
    assert rel.height_above_threshold_m.tolist() == pytest.approx([200.0, 200.0, 0.0])


def test_the_frame_reads_latlon_back_into_its_own_metres(geometry):
    frame = geometry.frame
    points = [(0.0, 0.0), (12345.0, -6789.0), (-40000.0, 25000.0)]
    latlon = [frame.latlon_from_horizontal(e, n) for e, n in points]
    e, n = frame.horizontal_from_latlon(np.array([p[0] for p in latlon]), np.array([p[1] for p in latlon]))
    assert np.allclose(e, [p[0] for p in points], atol=1e-6) and np.allclose(n, [p[1] for p in points], atol=1e-6)


def _series(geometry, target_psi: float):
    """A turn from compass 350 through north to 010 (math psi 100° → 80°), 2 s apart, 70 m/s
    along a 3° climb, as the ts data plane's FlightSeries carries it."""
    frame = geometry.frame
    samples, e, n = [], -20000.0, -500.0
    for row in range(11):
        compass = 350.0 + 2.0 * row
        lat, lon = frame.latlon_from_horizontal(e, n)
        samples.append((2.0 * row, GeodeticState(latitude=lat, longitude=lon, altitude=900.0 + row * 7.0, V=70.0,
                                                 psi=float(math_rad_from_compass(compass)), gamma=math.radians(3.0), m=6.0e4)))
        e += 2.0 * 70.0 * math.cos(math.radians(3.0)) * math.sin(math.radians(compass))
        n += 2.0 * 70.0 * math.cos(math.radians(3.0)) * math.cos(math.radians(compass))
    times, values = channels_from_states(samples, frame)
    lat0, lon0 = frame.latlon_from_horizontal(0.0, 0.0)
    target = GeodeticState(latitude=lat0, longitude=lon0, altitude=100.0, V=70.0, psi=target_psi, gamma=0.0, m=6.0e4)
    # A GLF4 is flown as its substitute CRJ9 (simulation/aircraft/performance_index.json).
    scenario = SimpleNamespace(source={"runway": "09", "resolved_typecode": "GLF4", "entry_time_utc": "2026-06-01T11:58:00.5Z",
                                       "landing_time_utc": "2026-06-01T12:00:00Z"}, target=target,
                               initial=samples[0][1], aircraft=SimpleNamespace(code="CRJ9"))
    return SimpleNamespace(airport="KXXX", dataset_id="KXXX:turn", scenario=scenario, times=times, values=values,
                           frame=frame), samples


def test_a_flight_without_dynamics_keeps_its_signals_and_names_no_type(geometry):
    # `all-flights` keeps a flight whose type has no dynamics (or no identity): no aircraft,
    # unknown mass. Its signals are kinematics only, and its type is None -- never an A320.
    series, _ = _series(geometry, float(math_rad_from_compass(90.0)))
    series.scenario.aircraft = None
    series.scenario.initial = replace(series.scenario.initial, m=math.nan)
    series.scenario.source["resolved_typecode"] = None
    flight = signals_from_series(series, geometry)
    assert flight.typecode is None
    assert flight.ground_speed_mps.tolist() == pytest.approx([70.0 * math.cos(math.radians(3.0))] * 11)


def test_signals_from_a_series_are_an_unwrapped_compass_track_in_the_airport_frame(geometry):
    series, samples = _series(geometry, float(math_rad_from_compass(90.0)))
    flight = signals_from_series(series, geometry)
    assert flight.runway == "09" and flight.typecode == "GLF4"     # its own type, not the flown one
    # its absolute clock: row 0 at the arrival slice's entry, and the landing that names its day
    assert (flight.entry_time_utc, flight.landing_time_utc) == ("2026-06-01T11:58:00.5Z", "2026-06-01T12:00:00Z")
    assert flight.track_deg.tolist() == pytest.approx([350.0 + 2.0 * row for row in range(11)], abs=1e-6)
    assert flight.ground_speed_mps.tolist() == pytest.approx([70.0 * math.cos(math.radians(3.0))] * 11)
    assert flight.vertical_rate_mps.tolist() == pytest.approx([70.0 * math.sin(math.radians(3.0))] * 11)
    assert flight.altitude_m.tolist() == pytest.approx([900.0 + row * 7.0 for row in range(11)])
    assert (flight.e_m[0], flight.n_m[0]) == pytest.approx((-20000.0, -500.0), abs=1e-6)
    # the flight's own target must be the candidate's threshold and course
    series, _ = _series(geometry, float(math_rad_from_compass(92.0)))
    with pytest.raises(ValueError, match="not candidate 09's threshold and course"):
        signals_from_series(series, geometry)


# ---- envelopes
def test_the_vertical_tube_holds_the_band_until_the_due_point_then_the_angle_said():
    """Stage B handover §2.2: up to the due point (one step on) the tube lies between the start height and the target;
    after it, the line through the target at the angle said (the angle held after its step; the user 2026-12-07: not
    the start-to-target slope, which under the ramp is the step's mean angle); a level class (no due point: the
    executor captures the target) between the start height and the target all along; each widened by the
    tolerance."""
    angle = math.degrees(math.atan(50.0 / 1000.0))             # 50 m a step of 1000 m
    distance = np.array([0.0, 500.0, 1000.0, 1500.0])
    low, high = envelope.vertical_tube(distance, 1200.0, 1150.0, 1000.0, 25.0, angle_deg=angle)
    assert low[:3] == pytest.approx([1125.0] * 3) and high[:3] == pytest.approx([1225.0] * 3)
    assert (low[3], high[3]) == pytest.approx((1125.0 - 25.0, 1125.0 + 25.0))      # 50 m a step: 25 m in 500 m
    low, high = envelope.vertical_tube(distance, 900.0, 950.0, 1000.0, 10.0, angle_deg=-angle)        # a climb
    assert (low[0], high[0]) == pytest.approx((890.0, 960.0))
    assert (low[3], high[3]) == pytest.approx((965.0, 985.0))
    low, high = envelope.vertical_tube(np.array([0.0]), 900.0, 880.0, 0.0, 10.0, angle_deg=3.0)   # said at the last row: no step on
    assert (low[0], high[0]) == pytest.approx((870.0, 910.0))
    low, high = envelope.vertical_tube(distance, 1200.0, 1150.0, 1000.0, 25.0, angle_deg=None)    # a level class
    assert low.tolist() == pytest.approx([1125.0] * 4) and high.tolist() == pytest.approx([1225.0] * 4)
    # a target the ramp leaves above the straight line: after it, the angle said, not the start-to-target slope
    low, high = envelope.vertical_tube(distance, 1200.0, 1170.0, 1000.0, 25.0, angle_deg=angle)
    assert (low[3], high[3]) == pytest.approx((1145.0 - 25.0, 1145.0 + 25.0))


def test_the_corridor_widens_with_distance():
    width = envelope.corridor_half_width_m(np.array([0.0, 10000.0, -50.0]), 20.0, 0.45)
    assert width.tolist() == pytest.approx([20.0, 20.0 + 10000.0 * math.tan(math.radians(0.45)), 20.0])
    inside = envelope.corridor(np.array([30.0, 30.0]), np.array([0.0, 3.0]), np.array([5000.0, 5000.0]), 20.0, 0.45, 2.0)
    assert inside.tolist() == [True, False]


def test_a_heading_word_is_judged_from_its_row_plus_the_lead_to_the_next_words():
    """§3.3: a word said at row r says where the track is a lead later — judged from r + lead to the next word's row +
    lead, never at or past the end; a word the lead carries past it has no rows."""
    assert envelope.heading_word_rows([0, 10, 25, 29], 2, 30) == [(2, 12), (12, 27), (27, 30), (31, 31)]
    track = np.concatenate((np.full(12, 90.0), np.full(10, 95.0), np.full(8, 101.0)))
    judged = envelope.heading_words_inside(track, [(0, 90.0), (10, 95.0), (20, 100.0)], 2, 30, 4.5)
    assert [(j["rows"], j["inside"]) for j in judged] == [(10, 10), (10, 10), (8, 8)]
    # the same words over a track that turned 6° past its word from row 25 on: those rows are outside
    late = track.copy()
    late[25:] = 106.0
    assert [j["inside"] for j in envelope.heading_words_inside(late, [(0, 90.0), (10, 95.0), (20, 100.0)], 2, 30, 4.5)] \
        == [10, 10, 3]
    # the circle: 358° against a word of 005 is 7° off, 002° is 3° off
    assert envelope.heading_words_inside(np.array([358.0, 2.0]), [(0, 5.0)], 0, 2, 4.5)[0]["inside"] == 1


def test_speed_transitions():
    assert envelope.speed_transition_ok(np.array([120.0, 110.0, 101.0]), 100.0, 5.0)
    assert not envelope.speed_transition_ok(np.array([120.0, 100.0, 112.0]), 100.0, 5.0)


# ---- piecewise
def test_fit_pieces_finds_the_breaks_within_the_tolerance():
    x = np.arange(0.0, 300.0)
    y = np.where(x < 100, 1000.0, np.where(x < 200, 1000.0 - (x - 100) * 5.0, 500.0))
    pieces = fit_pieces(x, y + np.sin(x) * 2.0, tolerance=5.0)
    assert [p.start for p in pieces] == [0] + [p.stop for p in pieces[:-1]]
    assert pieces[-1].stop == 300
    assert 3 <= len(pieces) <= 5
    for piece in pieces:
        rows = slice(piece.start, piece.stop)
        fitted = piece.slope * x[rows] + piece.intercept
        assert np.max(np.abs((y + np.sin(x) * 2.0)[rows] - fitted)) <= 5.0 + 1e-9 or piece.rows <= 2


def test_moving_average_keeps_length_and_pads_with_the_ends():
    values = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
    smoothed = moving_average(values, 3)
    assert smoothed.tolist() == pytest.approx([0.0, 10 / 3, 10 / 3, 10 / 3, 0.0])
    assert moving_average(values, 1).tolist() == values.tolist()


# ---- measurements
def test_the_corridor_contains_every_bins_p99():
    rng = np.random.default_rng(1)
    distance = rng.uniform(0.0, 29000.0, 200000)
    offset = np.abs(rng.normal(0.0, 5.0 + distance * 0.002))
    fit = measure.fit_corridor(offset, distance)
    for item in fit["bins"]:
        middle = (item["from_m"] + item["to_m"]) / 2
        assert fit["half_width_m"] + fit["slope"] * middle >= item["p99_m"] - 1e-9


def test_rounding_goes_outward_and_keeps_exact_steps():
    assert measure.round_up(4.1, 0.5) == 4.5 and measure.round_up(4.5, 0.5) == 4.5
    assert measure.round_up(1.62, 0.1) == 1.7 and measure.round_up(0.44, 0.05) == 0.45


def test_the_measurements_read_only_the_admitted_rows(geometry):
    one = spec()
    legs = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
            (120, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0))), (10, 0.0, 70.0, 0.0)]
    flight = admit(instruction_flight(*fly_legs(legs, 270.0, 1110.0, 1400.0, 0.0)), geometry, measure.provisional_spec())
    assert flight.cut_at_crossing and flight.relative.before_threshold_m.min() >= 0.0
    arrays = measure.measure_flight(flight, measure.provisional_spec(), geometry.elevation_m)
    assert {f"heading_wander_deg_band{h:g}" for h in measure.FREE_HOLD_HALF_RANGES_DEG} <= set(arrays)
    assert len(arrays["turn_mean_rate_deg_s"]) == 2                   # onto the base and onto the final
    assert arrays["move_angle_deg"] == pytest.approx([3.0], abs=0.05)
    first = measure.aligned_final_row(flight, 2.0)
    finals, rows = measure.measure_final(flight, one, 2.0, {5.0: 4.5})
    assert len(finals["aligned_offset_m"]) == flight.signals.n_rows - first
    # each 90° turn at 6° a row says 15 words on the 5° grid (the grid skips a cell every 30°)
    assert rows["5"][0] == 30.0


def test_the_level_offs_are_measured_above_the_airport_elevation(geometry):
    """D58: the level-offs the grid is fitted on are heights above E — the go-around flight's level after its climb,
    887 m MSL, is 827 m at the test airport (E = 60 m), and the same at the airport raised to E = 188 m with the flight
    128 m higher."""
    from ts_transformer.tests.support import raised_airport
    from ts_transformer.tests.test_instruction_labeller import GO_AROUND_LEGS

    provisional = measure.provisional_spec()
    e, n, altitude, track, speed = fly_legs(GO_AROUND_LEGS, 90.0, 900.0, -400.0, 0.0)
    heights = []
    for airport, rise in ((instruction_airport(), 0.0), (raised_airport(instruction_airport(), 188.0), 128.0)):
        flight = admit(instruction_flight(e, n, altitude + rise, track, speed), airport, provisional)
        heights.append(measure.measure_flight(flight, provisional, airport.elevation_m)["level_height_m"])
    assert heights[0] == pytest.approx(heights[1], abs=1e-6)
    assert len(heights[0]) >= 1 and heights[0][0] == pytest.approx(887.0 - 60.0, abs=2.0)


GLIDE = 70.0 * np.tan(np.radians(3.0))
#: Level eastbound at 840 m, a climb at 3 m/s (G false) to 900 m, then the labeller tests' go-around: a 3° descent on the
#: final of 09, a climb straight ahead at 8 m/s (G true, read as two pieces), a level-off (G ends there), a downwind with
#: a climb at 3 m/s in it (G false again), and a second approach. ``climb`` the downwind's climb: (rows, m/s).
def climb_then_go_around(climb=(15, 3.0)):
    return [(30, 0, 70, 0), (20, 0, 70, 3.0), (60, 0, 70, 0), (89, 0, 70, -GLIDE), (40, 0, 70, 8.0), (10, 0, 70, 0),
            (30, -6, 70, 0), (60, 0, 70, 0), (climb[0], 0, 70, climb[1]), (95, 0, 70, 0), (30, -6, 70, 0),
            (20, 0, 70, 0), (104, 0, 70, -GLIDE)]


#: Without a go-around: a climb at 40 m/s (past the steepest climb) and a downwind, a base and a final.
STEEP_CLIMB = [(30, 0, 70, 0), (6, 0, 70, 40.0), (60, 0, 70, 0), (30, -6, 70, 0), (100, 0, 70, 0), (30, -6, 70, 0),
               (20, 0, 70, 0), (104, 0, 70, -GLIDE)]


def test_the_climb_readout_lists_the_climbs_with_g_false_up_to_the_steepest_climb():
    """A33 (D54, D28, D19): each move piece says whether G is true at its first row, as the labeller reads the flight
    (from the go-around row to the runway word that ends it); the climb readout lists the climbs with G false and at
    most the steepest climb — a go-around's climb, a climb in a flight whose vertical reading is refused (G not known)
    and a climb past the steepest climb are left out and counted."""
    airport = instruction_airport()
    provisional = measure.provisional_spec()

    def measured(legs, altitude_m):
        flight = instruction_flight(*fly_legs(legs, 90.0, altitude_m, -400.0, 0.0))
        arrays = measure.measure_flight(admit(flight, airport, provisional), provisional, airport.elevation_m)
        climbing = arrays["move_angle_deg"] < measure.DESCENT_FLOOR_DEG
        counted = measure.climb_pieces(arrays["move_angle_deg"], arrays["move_length_m"], arrays["move_go_around"],
                                       provisional.climb_angle_max_deg)
        return flight, arrays["move_go_around"][climbing].tolist(), -arrays["move_angle_deg"][climbing], counted

    flight, go_around, angles, (climb, length, counts) = measured(climb_then_go_around(), 840.0)
    reading = read_flight(flight, airport, instruction_spec())
    assert len(reading.go_around_rows) == 1                                           # the labeller reads one go-around
    assert go_around == [0.0, 1.0, 1.0, 0.0]          # the first climb, the go-around's, the downwind's after G ends
    assert climb.tolist() == [angles[0], angles[3]] and all(2.0 < c < 2.6 for c in climb)     # 3 m/s at 70 m/s
    assert counts == {"climb_pieces": 4, "kept": 2,
                      "left_out": {"G true": 2, "vertical reading refused": 0, "above the steepest climb": 0}}
    # a climb past the steepest in a flight with a go-around: its angle words cannot say it, the labeller refuses the
    # flight by name (`labeller.vertical`, THE ANGLES); the readout leaves its climbs out, G unread
    flight, go_around, angles, (climb, _, counts) = measured(climb_then_go_around((6, 40.0)), 840.0)
    with pytest.raises(Refused, match="altitude angle out of range"):
        read_flight(flight, airport, instruction_spec())
    assert np.isnan(go_around).all() and (angles[3:] > 15.0).all() and len(climb) == 0     # G unread: all left out
    assert counts["left_out"] == {"G true": 0, "vertical reading refused": 5, "above the steepest climb": 0}
    # without a go-around G is false whatever the labeller says of the reading; the climb past the steepest is left out
    flight, go_around, angles, (climb, _, counts) = measured(STEEP_CLIMB, 700.0)
    assert go_around == [0.0, 0.0] and (angles > 15.0).all() and len(climb) == 0
    assert counts["left_out"] == {"G true": 0, "vertical reading refused": 0, "above the steepest climb": 2}

    angle = -np.array([1.0, 2.0, 3.0, 4.0, 16.0, 5.0, 6.0, 0.2])     # 0.2° climbs less than the descent floor: a descent
    lengths = np.array([1000.0, 1000.0, 3000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0])
    go_around = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, np.nan, 0.0])
    climb, length, counts = measure.climb_pieces(angle, lengths, go_around, 15.0)
    assert climb.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert counts == {"climb_pieces": 7, "kept": 4,
                      "left_out": {"G true": 1, "vertical reading refused": 1, "above the steepest climb": 1}}
    climbs = measure.climb_distribution(climb, length)
    assert climbs["pieces"] == 4 and climbs["length_weighted_deg"]["p50"] == 3.0   # 3° holds half the length


def test_the_grid_fit_finds_a_known_grid_in_synthetic_level_offs():
    """D58, vocabulary §3.4: level-offs held at every level of a 40-level grid of three uniform segments (45 m to 1,080 m,
    180 m to 2,700 m, 450 m to 5,400 m), a metre off at most, give that grid back; the grid of D22 is written beside it,
    each with the rounding error of the level words."""
    from vocabulary.words import grid_levels

    known = {"altitude_segment_steps_m": (45.0, 180.0, 450.0), "altitude_segment_tops_m": (1080.0, 2700.0, 5400.0)}
    levels = grid_levels(*known.values())
    assert len(levels) == measure.GRID_LEVELS == 40
    rng = np.random.default_rng(3)
    heights = np.repeat(levels, 5) + rng.uniform(-1.0, 1.0, 5 * len(levels))
    assert measure.fit_altitude_grid(heights) == known
    rows = measure.grid_candidates(heights)
    assert list(rows) == list(measure.GRID_NAMES)
    assert rows["fitted"]["levels"] == rows["d22"]["levels"] == 40
    assert rows["fitted"]["rounding_error_m"]["max"] <= 1.0 < rows["d22"]["rounding_error_m"]["max"]
    assert rows["d22"]["altitude_segment_steps_m"] == [60.0, 120.0, 450.0]
    assert measure.grid_values(rows, "fitted") == known
    with pytest.raises(ValueError, match="no grid 'd21'"):
        measure.grid_values(rows, "d21")
    with pytest.raises(ValueError, match="no level-off"):
        measure.fit_altitude_grid(np.zeros(0))


def test_the_grid_fit_is_the_least_squared_rounding_error_of_its_shapes():
    """The dynamic programme against a direct search over one family: every three-segment grid of steps 60 / 120 / 450 m
    and 40 levels that the fit could choose leaves at least the fitted grid's squared error."""
    from vocabulary.words import grid_levels

    rng = np.random.default_rng(5)
    heights = np.concatenate((rng.uniform(0.0, 1500.0, 400), rng.uniform(1500.0, 3200.0, 60)))
    fitted = measure.fit_altitude_grid(heights)
    best = float((measure.rounding_error_m(heights, grid_levels(*fitted.values())) ** 2).sum())
    assert len(grid_levels(*fitted.values())) == 40
    for first in np.arange(60.0, 2700.0, 60.0):
        for second in np.arange(first + 120.0, 5400.0, 120.0):
            grid = ((60.0, 120.0, 450.0), (first, second, 5400.0))
            if (5400.0 - second) % 450.0 or len(grid_levels(*grid)) != 40:
                continue
            assert best <= float((measure.rounding_error_m(heights, grid_levels(*grid)) ** 2).sum()) + 1e-6


# ---- artefact
def _signals(identifier: str, rows: int, split: str = "train") -> FlightSignals:
    t = np.arange(rows) * 2.0
    return FlightSignals(identifier, "KXXX", "09", "A320", "2026-06-01T11:00:00Z", landing_on(split), t, -t * 70.0,
                         np.zeros(rows), np.full(rows, 500.0), np.full(rows, 90.0), np.full(rows, 70.0), np.zeros(rows))


def test_the_artefact_round_trips_and_refuses_overwrites_and_other_specs(tmp_path, geometry):
    flights = {"train": [_signals("KXXX:a", 5), _signals("KXXX:b", 7)], "val": [_signals("KXXX:c", 4, "val")]}
    write_signals(tmp_path, flights, {"note": "test"}, fixture_days())
    back = load_signals(tmp_path, "train")
    assert [f.dataset_id for f in back] == ["KXXX:a", "KXXX:b"]
    assert back[1].e_m.tolist() == flights["train"][1].e_m.tolist()
    assert (back[1].entry_time_utc, back[1].landing_time_utc) == ("2026-06-01T11:00:00Z", landing_on("train"))
    assert load_day_split(tmp_path) == fixture_days()
    write_candidates(tmp_path, {"KXXX": geometry})
    assert load_candidates(tmp_path)["KXXX"] == geometry
    # a candidates file without this schema's name (the runway ends came with it) is refused by name
    (tmp_path / "unnamed").mkdir()
    (tmp_path / "unnamed" / "candidates.json").write_text(json.dumps({"airports": {"KXXX": geometry.to_dict()}}),
                                                          encoding="utf-8")
    with pytest.raises(ValueError, match=f"is not a {CANDIDATES_SCHEMA} file"):
        load_candidates(tmp_path / "unnamed")
    one = spec()
    source = {"git": {"head": "test", "dirty": False}}
    write_spec(tmp_path, one, {"n": 1}, source)
    assert load_spec(tmp_path) == one
    with pytest.raises(FileExistsError):
        write_spec(tmp_path, one, {"n": 1}, source)
    legs = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
            (120, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]
    reading = read_flight(instruction_flight(*fly_legs(legs, 270.0, 1110.0, -400.0, 0.0)), geometry, one)
    reading.go_around_rows, reading.runway_again_rows = [5], [9]          # the go-around columns, round-tripped
    write_sentences(tmp_path, "train", one, [reading, reading], [1, 0])
    with pytest.raises(ValueError, match="read with spec"):
        load_sentences(tmp_path, "train", spec(heading_tolerance_deg=5.0))
    sentences = load_sentences(tmp_path, "train", one)
    assert sentences["words"].tolist() == reading.words.tolist() * 2 and sentences["signal_index"].tolist() == [1, 0]
    assert sentences["words"].shape[1] == 4 and len(sentences["instruction_row"]) == 2 * len(reading.instructions)
    assert sentences["go_around_offsets"].tolist() == [0, 1, 2] and sentences["runway_again_row"].tolist() == [9, 9]
    assert "join_row" not in sentences and "labeller_code_sha256" not in sentences      # D73: no digest of code
    # a sentence file of another schema (an old artefact) is refused by its name
    with np.load(tmp_path / "sentences_train.npz") as arrays:
        old = {name: arrays[name] for name in arrays.files}
    (tmp_path / "v6").mkdir()
    np.savez_compressed(tmp_path / "v6" / "sentences_train.npz", **{**old, "schema": np.array("ts-instruction-sentences-v2")})
    with pytest.raises(ValueError, match=f"is not a {SENTENCES_SCHEMA} file"):
        load_sentences(tmp_path / "v6", "train", one)
    # a spec file of another schema is refused by name
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "spec.json").write_text(json.dumps({"schema": f"{SPEC_SCHEMA}-other", "sha256": one.sha256,
                                                            "spec": one.to_dict()}), encoding="utf-8")
    with pytest.raises(ValueError, match=f"is not a {SPEC_SCHEMA} file"):
        load_spec(tmp_path / "old")


def test_a_spec_is_kept_for_new_rows_byte_for_byte(tmp_path):
    """`keep_spec`: new rows under the same vocabulary keep the spec (the instruction_spec runner's ``--spec-from``)."""
    config = {"dt_s": 2.0, "seq_len": 60}
    for name in ("old", "new", "other_rows", "foreign"):
        (tmp_path / name).mkdir()
        write_signals(tmp_path / name, {"train": [_signals("KXXX:a", 5)]},
                      {"config": {**config, "dt_s": 1.0} if name == "other_rows" else config}, fixture_days())
    one = spec()
    source = {"git": {"head": "measured", "dirty": False}}
    write_spec(tmp_path / "old", one, {"n": 1}, source)
    assert keep_spec(tmp_path / "old", tmp_path / "new", {"spec_from": "old", "git": {"head": "kept"}}) == one
    for name in ("spec.json", "measurements.json"):
        assert (tmp_path / "new" / name).read_bytes() == (tmp_path / "old" / name).read_bytes()
    assert load_spec(tmp_path / "new") == one
    record = json.loads((tmp_path / "new" / "spec_from.json").read_text(encoding="utf-8"))
    assert (record["spec_from"], record["spec_sha256"], record["git"]["head"]) == ("old", one.sha256, "kept")
    with pytest.raises(FileExistsError):
        keep_spec(tmp_path / "old", tmp_path / "new", {})
    # signals built under another configuration are refused
    with pytest.raises(ValueError, match="built under"):
        keep_spec(tmp_path / "old", tmp_path / "other_rows", {})
    assert not (tmp_path / "other_rows" / "spec.json").exists()
    # C32 (A32): a source whose train days are not train days here — the same days dealt otherwise — is refused
    from scenes.day_split import split_days

    days = fixture_days()
    other = split_days(sorted(days.listed), 7)
    shared = sorted(set(days.days["train"]) & set(other.days["train"]))
    flight = replace(_signals("KXXX:a", 5), landing_time_utc=f"{shared[0]}T12:00:00Z")
    (tmp_path / "dealt_otherwise").mkdir()
    write_signals(tmp_path / "dealt_otherwise", {"train": [flight]}, {"config": config}, other)
    with pytest.raises(ValueError, match="measured on train days that are not train days here"):
        keep_spec(tmp_path / "old", tmp_path / "dealt_otherwise", {})
    assert not (tmp_path / "dealt_otherwise" / "spec.json").exists()


def test_the_artefact_holds_development_days_only_and_each_flight_on_its_own_split(tmp_path):
    # a flight landing on a sealed test day is refused on the way in, by name
    with pytest.raises(SealedDay, match="sealed test day"):
        write_signals(tmp_path / "a", {"train": [_signals("KXXX:a", 5, "test")]}, {"note": "test"}, fixture_days())
    # so is a flight filed under a split its day is not dealt to
    with pytest.raises(ValueError, match="lands on a val day, not a train day"):
        write_signals(tmp_path / "b", {"train": [_signals("KXXX:a", 5, "val")]}, {"note": "test"}, fixture_days())
    # and on the way out: a file edited to hold a test-day flight is refused when read
    (tmp_path / "c").mkdir()
    write_signals(tmp_path / "c", {"train": [_signals("KXXX:a", 5)]}, {"note": "test"}, fixture_days())
    record = json.loads((tmp_path / "c" / "signals.json").read_text(encoding="utf-8"))
    record["splits"]["train"]["flights"][0]["landing_time_utc"] = landing_on("test")
    (tmp_path / "c" / "signals.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SealedDay):
        load_signals(tmp_path / "c", "train")
    with pytest.raises(SealedDay):                    # A32: the flight records without the arrays too (C32)
        signals_flights(tmp_path / "c", "train")
    record["splits"]["train"]["flights"][0]["landing_time_utc"] = landing_on("val")
    (tmp_path / "c" / "signals.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="lands on a val day, not a train day"):
        signals_flights(tmp_path / "c", "train")
    with pytest.raises(ValueError, match="holds the splits"):
        load_signals(tmp_path / "c", "test")
    # every split is checked before the first file is written: nothing is left half-written
    (tmp_path / "d").mkdir()
    with pytest.raises(ValueError, match="holds the splits"):
        write_signals(tmp_path / "d", {"train": [_signals("KXXX:a", 5)], "test": []}, {"note": "test"}, fixture_days())
    with pytest.raises(ValueError, match="not a train day"):
        write_signals(tmp_path / "d", {"val": [_signals("KXXX:v", 5, "val")], "train": [_signals("KXXX:a", 5, "val")]},
                      {"note": "test"}, fixture_days())
    assert not any((tmp_path / "d").iterdir())


def test_a_test_artefact_holds_the_test_days_alone_and_keeps_its_sources_files(tmp_path, geometry):
    """A test artefact (`TEST_OPENING`): the test split alone, in and out; a development artefact never reads test; the
    test artefact's code checks read its source (`reference_artefact`), refused once a kept file differs."""
    from labeller import artefact as module

    source, test = tmp_path / "source", tmp_path / "test"
    for directory in (source, test):
        directory.mkdir()
    write_signals(source, {"train": [_signals("KXXX:a", 5)]}, {"note": "source"}, fixture_days())
    opening = {TEST_OPENING: {"source": source.name}}
    with pytest.raises(ValueError, match="holds the split test alone"):    # nothing beside the test split
        write_signals(test, {"test": [_signals("KXXX:t", 5, "test")], "train": [_signals("KXXX:a", 5)]}, opening,
                      fixture_days())
    with pytest.raises(ValueError, match="lands on a train day, not a test day"):
        write_signals(test, {"test": [_signals("KXXX:a", 5)]}, opening, fixture_days())
    write_signals(test, {"test": [_signals("KXXX:t", 5, "test")]}, opening, fixture_days())
    assert artefact_splits(test) == ("test",) and artefact_splits(source) == module.SPLITS
    assert [f.dataset_id for f in load_signals(test, "test")] == ["KXXX:t"]
    assert signals_flights(test, "test")[0]["dataset_id"] == "KXXX:t"
    with pytest.raises(ValueError, match="holds the splits"):
        load_signals(test, "train")
    with pytest.raises(ValueError, match="holds the splits"):
        load_signals(source, "test")
    one = spec()
    for directory in (source, test):
        write_candidates(directory, {"KXXX": geometry})
        write_spec(directory, one, {"n": 1}, {"git": {"head": "test"}})
    assert opened_from(test) == source and reference_artefact(test) == source
    assert opened_from(source) is None and reference_artefact(source) == source
    kept = (test / "measurements.json").read_bytes()
    (test / "measurements.json").write_text("{}", encoding="utf-8")       # a kept file that is not the source's
    with pytest.raises(ValueError, match="measurements.json"):
        reference_artefact(test)
    (test / "measurements.json").write_bytes(kept)
    record = json.loads((test / "signals.json").read_text(encoding="utf-8"))
    record["day_split"]["seed"] = "another deal"                          # another day split than the source's
    (test / "signals.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="day split"):
        opened_from(test)



def test_a_held_out_airports_test_artefact_holds_every_day_of_its_deal_and_keeps_its_sources_spec(tmp_path, geometry):
    """A held-out airport's test artefact (`HELD_OUT`, the user 2026-11-09): the test split alone, every flight of the
    airport on a day of its committed deal — another airport's flight or another day refused by name; it keeps its
    source's spec and day split but its own candidates; its flights rebuild from its own harvest root, and its test reads
    go to the airport's own ledger."""
    from labeller.test_reads import ledger_of
    from labeller.artefact import HELD_OUT, held_out_airport, recorded_harvest_root
    from scenes.held_out_split import deal_held_out

    source, held = tmp_path / "source", tmp_path / "held"
    for directory in (source, held):
        directory.mkdir()
    write_signals(source, {"train": [_signals("KXXX:a", 5)]}, {"note": "source"}, fixture_days())
    deal = deal_held_out("KHLD", ["2026-07-30", "2026-07-31", "2026-08-01"], 1337, 3)
    opening = {TEST_OPENING: {"source": source.name,
                              HELD_OUT: {"airport": "KHLD", "harvest_root": "held_root", "deal": deal.to_dict()}}}

    def flight(key: str, airport: str, day: str) -> FlightSignals:
        return replace(_signals(key, 5), airport=airport, landing_time_utc=f"{day}T12:00:00Z")

    with pytest.raises(ValueError, match="not of the held-out airport KHLD"):
        write_signals(held, {"test": [flight("KXXX:t", "KXXX", "2026-07-30")]}, opening, fixture_days())
    with pytest.raises(KeyError, match="2026-08-02 is not in KHLD's held-out split"):
        write_signals(held, {"test": [flight("KHLD:x", "KHLD", "2026-08-02")]}, opening, fixture_days())
    with pytest.raises(ValueError, match="holds the split test alone"):
        write_signals(held, {"train": [_signals("KXXX:a", 5)]}, opening, fixture_days())
    write_signals(held, {"test": [flight("KHLD:h", "KHLD", "2026-07-31")]}, opening, fixture_days())
    assert artefact_splits(held) == ("test",)
    assert [f.dataset_id for f in load_signals(held, "test")] == ["KHLD:h"]
    assert signals_flights(held, "test")[0]["airport"] == "KHLD"
    assert (held_out_airport(held), held_out_airport(source)) == ("KHLD", None)
    assert [recorded_harvest_root(json.loads((d / "signals.json").read_text(encoding="utf-8")))
            for d in (held, source)] == ["held_root", None]
    one = spec()
    write_candidates(source, {"KXXX": geometry})
    write_candidates(held, {"KHLD": geometry})                            # its own candidates, not the source's
    for directory in (source, held):
        write_spec(directory, one, {"n": 1}, {"git": {"head": "test"}})
    assert opened_from(held) == source and reference_artefact(held) == source
    assert ledger_of(held) == tmp_path / "source.KHLD.test_reads"
    (held / "spec.json").write_text("{}", encoding="utf-8")              # a kept file that is not the source's
    with pytest.raises(ValueError, match="spec.json"):
        opened_from(held)

# ---- the landing, as the harvest and the evaluator judge it
def test_a_landing_is_a_low_crossing_near_the_centreline():
    from vocabulary.airport import RunwayRelative
    from labeller.read import landing_passages

    def relative(right, height, before=(600.0, 100.0, -50.0, -400.0)):
        return RunwayRelative(before_threshold_m=np.array(before), right_of_course_m=np.full(4, right),
                              track_minus_course_deg=np.zeros(4),
                              height_above_threshold_m=np.array([height + 30.0, height + 5.0, height, height - 10.0]))
    one = spec()
    assert landing_passages(relative(20.0, 20.0), 1000.0, one) == [2]
    assert landing_passages(relative(20.0, 300.0), 1000.0, one) == []          # over the airfield, too high
    assert landing_passages(relative(20.0, -150.0), 1000.0, one) == []         # as far below: the harvest's |height|
    assert landing_passages(relative(1500.0, 20.0), 1000.0, one) == []         # abeam, too far off the line
    assert landing_passages(relative(150.0, 20.0), 106.7, one) == []           # nearer the parallel runway
    # a row exactly on the plane is the first one past it, as the harvest brackets (ahead < 0 <= past)
    assert landing_passages(relative(20.0, 20.0, before=(600.0, 100.0, 0.0, -400.0)), 1000.0, one) == [2]


def test_the_parallel_limit_in_the_airport_frame_agrees_with_the_harvest_s_in_its_runway_frame():
    """One rule (`final_approach.parallel_cross_limit_m`; the spec's landing constants are the harvest's, imported by
    `labeller.measure`), two projections of the other thresholds: the airport plane and the runway's HAE frame."""
    from data_roots import CIFP_FILE, RUNWAY_THRESHOLDS_CONFIG
    from final_approach.assign import LandingScreen
    from trajectory_data_process.harvest.airports import load_airport
    from trajectory_data_process.harvest.threshold_event import _runway_bracket_cross_limit
    from vocabulary.airport import landing_cross_limit_m

    one = spec()

    def guided(code, runways):
        """The runway ends that publish a vertical path: only they can be candidates (D61)."""
        out = []
        for runway in runways:
            try:
                vertical_path(code, runway)
            except ValueError:
                continue
            out.append(runway)
        return out

    for code in ("KMSY", "KRDU", "KSJC", "KSMF", "KSTL"):
        runways = tuple(load_airport(code, config_file=RUNWAY_THRESHOLDS_CONFIG, cifp_file=CIFP_FILE).runways)
        geometry = airport_geometry(code, runways)                                       # every end a parallel partner
        assert [c.ident for c in geometry.candidates] == sorted(r.ident.upper() for r in guided(code, runways))  # D78
        for runway in guided(code, runways):
            mine = landing_cross_limit_m(geometry, geometry.candidate_index(runway.ident), one.landing_cross_limit_m,
                                         one.parallel_course_delta_deg)
            theirs = _runway_bracket_cross_limit(runway, runways, fallback_m=LandingScreen().threshold_radius_m)
            assert mine == pytest.approx(theirs, abs=1.0), (code, runway.ident)
    # a runway whose parallel partner is not a candidate (no published target) is still capped by it
    runways = tuple(load_airport("KSJC", config_file=RUNWAY_THRESHOLDS_CONFIG, cifp_file=CIFP_FILE).runways)
    whole = airport_geometry("KSJC", runways)
    alone = replace(whole, candidates=tuple(c for c in whole.candidates if c.ident == "30L"))
    assert landing_cross_limit_m(alone, 0, one.landing_cross_limit_m, one.parallel_course_delta_deg) == pytest.approx(
        _runway_bracket_cross_limit(next(r for r in runways if r.ident == "30L"), runways, fallback_m=1000.0), abs=1.0)


def test_the_spec_runner_measures_only_with_a_grid_the_final_tolerances_and_the_choices_and_keeps_a_spec_only_without(
        tmp_path, capsys):
    """D56, D58, D66, Y_final: measuring needs the user's choices of the grid, Y_final, H_final, the class widths and
    the decoy share; --spec-from keeps a spec and takes none — refused before any file is read; a name that is no row
    is refused; a choice the spec's rules refuse is refused by them."""
    from ts_transformer.experiments import instruction_spec

    y_final, h_final = ["--closed-loop-final-lateral-m", "15"], ["--closed-loop-final-vertical-m", "10"]
    finals = [*y_final, *h_final]
    widths = ["--heading-step-deg", "2.5", "--speed-step-mps", "5", "--decoy-share", "0"]
    for argv in ([], ["--grid", "fitted"], ["--grid", "d22", *finals], finals, widths,
                 ["--grid", "d22", *h_final, *widths],             # Y_final missing
                 ["--grid", "d22", *y_final, *widths],             # H_final missing
                 ["--grid", "d22", *finals, *widths, "--spec-from", str(tmp_path / "other")],
                 [*finals, "--spec-from", str(tmp_path / "other")],
                 ["--decoy-share", "0.4", "--spec-from", str(tmp_path / "other")]):   # kept: the spec's own share
        with pytest.raises(SystemExit):
            instruction_spec.main(["--dir", str(tmp_path / "new"), *argv])
        assert ("measuring needs --grid, --closed-loop-final-lateral-m, --closed-loop-final-vertical-m, "
                "--heading-step-deg, --speed-step-mps and --decoy-share" in capsys.readouterr().err)
    with pytest.raises(SystemExit):                       # a kept spec keeps its words frame
        instruction_spec.main(["--dir", str(tmp_path / "new"), "--spec-from", str(tmp_path / "other"),
                               "--words-frame", "air"])
    assert "--spec-from keeps that spec's words frame" in capsys.readouterr().err
    for lateral, value, step, decoy in (("15", "15.5", "2.5", "0"), ("15", "0", "2.5", "0"), ("15", "nan", "2.5", "0"),
                                        ("30.5", "10", "2.5", "0"), ("0", "10", "2.5", "0"), ("15", "10", "7", "0"),
                                        ("15", "10", "2.5", "1.5")):          # the spec's rules
        with pytest.raises(SystemExit):
            instruction_spec.main(["--dir", str(tmp_path / "new"), "--grid", "d22",
                                   "--closed-loop-final-lateral-m", lateral, "--closed-loop-final-vertical-m", value,
                                   "--heading-step-deg", step, "--speed-step-mps", "5", "--decoy-share", decoy])
        assert "the user's choices:" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        instruction_spec.main(["--dir", str(tmp_path / "new"), "--grid", "d21", *finals, *widths])
    assert "invalid choice" in capsys.readouterr().err
    for gone in (["--candidate", "0.25"], ["--angle-lead-s", "0"], ["--positions", "exact"]):   # v29's choices: none now
        with pytest.raises(SystemExit):
            instruction_spec.main(["--dir", str(tmp_path / "new"), "--grid", "d22", *finals, *widths, *gone])
        assert "unrecognized arguments" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()
    from labeller import measure
    assert measure.heading_step_values(2.5) == {"heading_step_deg": 2.5, "heading_tolerance_deg": 3.25}


def test_a_spec_is_built_at_the_users_choices_and_the_values_fixed_by_choice():
    """`measure.build_spec` takes the heading class width (and the tolerance that follows it), the speed class width,
    the decoy share and the words frame among the user's choices; the steepest descent and climb and the labels'
    share of the executor's ability are the design's (`measure.SUGGESTED`)."""
    from dataclasses import replace

    from labeller import measure
    from ts_transformer.tests.support import instruction_spec

    measured = {name: getattr(instruction_spec(), name) for name in measure.MeasuredValues.__dataclass_fields__}
    choices = replace(measure.PROVISIONAL_CHOICES, heading_step_deg=2.5, decoy_share=0.4, words_frame="air")
    spec = measure.build_spec(measure.MeasuredValues(**measured), closed_loop_final_lateral_m=15.0,
                              closed_loop_final_vertical_m=7.5, choices=choices)
    assert (spec.heading_step_deg, spec.heading_tolerance_deg, spec.decoy_share, spec.words_frame) == (2.5, 3.25, 0.4,
                                                                                                    "air")
    assert (spec.descent_angle_max_deg, spec.climb_angle_max_deg, spec.ability_share) == (10.0, 15.0, 0.7)
    assert spec.flyable_angles_deg() == pytest.approx((-10.5, 7.0))
    assert spec.flyable_angles_deg(1.0) == pytest.approx((-15.0, 10.0))
