"""A flown track against its observed track and the landing gate of its runway in force (`campaign.track_end`), and the
readout's summary (`experiments.track_end_readout`)."""

import dataclasses
import json

import numpy as np
import pytest
from pyproj import Geod

from ts_transformer.campaign.track_end import (
    arc_errors, at_threshold, gate_offsets, gate_runway, horizon_errors, runway_in_force,
)
from ts_transformer.campaign.free_generation import FREE_GENERATION_SCHEMA
from ts_transformer.experiments import track_end_readout
from ts_transformer.experiments.track_end_readout import summary
from vocabulary.words import RUNWAY as RUNWAY_COLUMN, RUNWAY_GO_AROUND, UNCHANGED
from ts_transformer.tests.support import TEST_RUNWAY_WIDTH_M, TEST_TCH_M, equator_geodetic, instruction_airport

# runway 09: threshold at the frame's origin, course 090° true (right of the centreline is south), elevation 100 m MSL
AIRPORT = instruction_airport()
RUNWAY = AIRPORT.candidates[0]
GATE_CENTRE_M = 100.0 + TEST_TCH_M
HALF_WIDTH_M = TEST_RUNWAY_WIDTH_M / 2.0


def _final(before_m: np.ndarray, right_m: float = 0.0, above_m: float = 0.0) -> np.ndarray:
    """Points on runway 09's final: ``before_m`` before the threshold, ``right_m`` right of the centreline, ``above_m``
    above the gate's centre."""
    before_m = np.asarray(before_m, dtype=np.float64)
    return np.column_stack([-before_m, np.full_like(before_m, -right_m), np.full_like(before_m, GATE_CENTRE_M + above_m)])


def test_a_track_through_the_gates_centre_ends_on_the_plane_at_distance_zero():
    end = gate_offsets(_final(np.array([300.0, 150.0, -50.0])), RUNWAY)
    assert end["on_threshold_plane"] and end["gate_distance_m"] == pytest.approx(0.0)
    assert end["before_threshold_m"] == 0.0
    assert end["right_of_course_m"] == pytest.approx(0.0, abs=1e-9)
    assert end["above_gate_centre_m"] == pytest.approx(0.0, abs=1e-9)


def test_the_end_on_the_plane_is_interpolated_on_the_last_step():
    track = np.vstack([_final(np.array([100.0]), right_m=10.0, above_m=4.0),
                       _final(np.array([-300.0]), right_m=30.0, above_m=-4.0)])
    end = gate_offsets(track, RUNWAY)      # a quarter of the step reaches the plane
    assert end["on_threshold_plane"]
    assert end["right_of_course_m"] == pytest.approx(15.0)
    assert end["above_gate_centre_m"] == pytest.approx(2.0)
    assert end["gate_distance_m"] == pytest.approx(0.0)


def test_a_track_ending_short_gives_its_three_components_and_the_distance_to_the_gate_rectangle():
    end = gate_offsets(_final(np.array([6000.0, 5000.0]), right_m=300.0, above_m=400.0), RUNWAY)
    assert not end["on_threshold_plane"]
    assert end["before_threshold_m"] == pytest.approx(5000.0)
    assert end["right_of_course_m"] == pytest.approx(300.0)
    assert end["above_gate_centre_m"] == pytest.approx(400.0)
    assert end["gate_distance_m"] == pytest.approx(np.sqrt(5000.0 ** 2 + (300.0 - HALF_WIDTH_M) ** 2 + (400.0 - 22.0) ** 2))


def test_a_crossing_outside_the_gate_is_charged_its_excess_only():
    end = gate_offsets(_final(np.array([50.0, -50.0]), right_m=-200.0, above_m=-30.0), RUNWAY)
    assert end["on_threshold_plane"] and end["right_of_course_m"] == pytest.approx(-200.0)
    assert end["gate_distance_m"] == pytest.approx(np.hypot(200.0 - HALF_WIDTH_M, 30.0 - 22.0))


def test_a_track_past_the_plane_without_crossing_it_on_its_last_step_reads_a_negative_before():
    end = gate_offsets(_final(np.array([-800.0, -1000.0])), RUNWAY)
    assert not end["on_threshold_plane"]
    assert end["before_threshold_m"] == pytest.approx(-1000.0) and end["gate_distance_m"] == pytest.approx(1000.0)


def test_arc_errors_ignore_the_speed_and_read_the_last_points():
    """Geodetic paths (`support.equator_geodetic`); the 3D distance at 115 m is (R + h) / R longer than on the
    ellipsoid (2 · 10⁻⁵)."""
    path = equator_geodetic(_final(np.linspace(8000.0, 0.0, 41)))
    slower = equator_geodetic(_final(np.linspace(8000.0, 0.0, 161)))
    assert arc_errors(slower, path)["arc_ade_m"] == pytest.approx(0.0, abs=1e-6)
    short = equator_geodetic(_final(np.linspace(8000.0, 2000.0, 31)))
    errors = arc_errors(short, path)
    assert errors["arc_fde_m"] == pytest.approx(2000.0, rel=1e-4) and errors["arc_ade_m"] > 0.0


def _row(side, airport, stratum, outcome, gate, runway="09", crossed=None, ade=None):
    return {**{key: ade for key in track_end_readout.HORIZON_KEYS},"side": side, "airport": airport, "stratum": stratum, "outcome": outcome, "arc_ade_m": 100.0,
            "arc_fde_m": 50.0, "gate_distance_m": gate, "before_threshold_m": gate, "right_of_course_m": 0.0,
            "above_gate_centre_m": 0.0, "runway": crossed or runway, "observed_runway": runway, "crossed_runway": crossed}


def test_the_summary_counts_sides_outcomes_and_landings_on_another_runway():
    rows = [_row("inside", "KAAA", "straight-in", "landed", 0.0, crossed="09"),
            _row("inside", "KAAA", "vectored", "landed", 900.0, crossed="27"),
            _row("inside", "KBBB", "vectored", "ground_contact", 4000.0, ade=300.0),
            _row("outside_fault", "KBBB", "vectored", "timeout", 8000.0)]
    result = summary(rows)
    assert set(result) == {"all", "inside", "outside_fault"}
    inside = result["inside"]["all"]["all"]
    assert (inside["tracks"], inside["landed"], inside["landed_on_another_runway"]) == (3, 2, 1)
    assert inside["gate_distance_not_landed_m"]["tracks"] == 1
    assert inside["gate_distance_not_landed_m"]["median"] == 4000.0
    assert inside["h2min"]["tracks"] == 1 and inside["h2min"]["h2min_ade_m"]["mean"] == 300.0
    assert result["all"]["by_outcome"]["timeout"]["tracks"] == 1
    assert result["inside"]["KAAA"]["vectored"]["landed_on_another_runway"] == 1
    assert result["all"]["KBBB"]["all"]["outcomes"] == {"ground_contact": 1, "timeout": 1}


def test_a_val_free_generation_readout_that_the_priors_claim_does_not_name_is_refused(tmp_path, monkeypatch):
    """D85: a val readout is read only when the prior's written claim of its val read names it; refused before any
    artefact is opened (the instructions path does not exist)."""
    readout, prior = tmp_path / "free_generation", tmp_path / "prior"
    readout.mkdir()
    prior.mkdir()
    (readout / "config.json").write_text(json.dumps({
        "schema": FREE_GENERATION_SCHEMA, "split": "val", "selection": "landed", "smoke": False, "row_interval_s": 4.0,
        "instructions": str(tmp_path / "no_artefact"), "prior": str(prior)}))
    monkeypatch.setattr(track_end_readout, "git_state", lambda: {"head": "0" * 40, "dirty": False})
    with pytest.raises(SystemExit, match="D85"):
        track_end_readout.main(["--readout", str(readout), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_the_runway_in_force_is_the_last_runway_word_naming_a_candidate():
    said = np.full((5, 5), UNCHANGED)
    said[0, RUNWAY_COLUMN], said[2, RUNWAY_COLUMN], said[3, RUNWAY_COLUMN] = 1, 0, RUNWAY_GO_AROUND
    assert runway_in_force(said) == 0
    said[0, RUNWAY_COLUMN] = UNCHANGED
    with pytest.raises(ValueError, match="first step"):
        runway_in_force(said)


def test_an_approach_crossing_of_another_runway_than_the_one_in_force_is_refused():
    on_1 = {"runway_index": 1}
    for outcome in ("landed", "landing_failed"):
        with pytest.raises(ValueError, match="not on the runway in force"):
            gate_runway(outcome, on_1, 2)
        assert gate_runway(outcome, {"runway_index": 2}, 2) == 2
    assert gate_runway("crossed_other_runway", on_1, 2) == 2
    assert gate_runway("timeout", None, 2) == 2


def test_the_horizon_errors_are_time_aligned_and_need_the_whole_horizon():
    """Geodetic paths (`support.equator_geodetic`): east and north on the ellipsoid, the 3D distances at 115 m
    (R + h) / R longer (2 · 10⁻⁵)."""
    observed_m = _final(np.linspace(8000.0, 0.0, 41))
    flown_m = observed_m + np.array([3.0, -4.0, 0.0])
    flown_m[0] = observed_m[0]
    observed, flown = equator_geodetic(observed_m), equator_geodetic(flown_m)
    errors = horizon_errors(flown, observed, 10)
    assert errors["ade_m"] == pytest.approx(5.0, abs=1e-3) and errors["fde_m"] == pytest.approx(5.0, abs=1e-3)
    assert (errors["mae_east_m"], errors["mae_north_m"], errors["mae_height_m"]) == pytest.approx((3.0, 4.0, 0.0))
    slower = equator_geodetic(_final(np.linspace(8000.0, 4000.0, 41)))   # half the speed: time-aligned, it lags
    assert horizon_errors(slower, observed, 10)["fde_m"] == pytest.approx(1000.0, rel=1e-4)
    assert horizon_errors(flown[:11], observed[:11], 10)["fde_m"] == pytest.approx(5.0, abs=1e-3)  # rows + 1 rows
    assert set(horizon_errors(flown[:10], observed, 10).values()) == {None}
    assert set(horizon_errors(flown, observed[:10], 10).values()) == {None}


def test_the_end_is_measured_on_the_ground_along_the_courses_true_direction():
    """A runway on a 045° course, where the chart turns a direction most (0.13° at 35°): a track that ends on the true
    extended centreline 10 km and 3 km before the threshold reads 0 m right of it and its ground distance before it
    (the chart's projection read it 28 m right at 10 km)."""
    runway = dataclasses.replace(RUNWAY, course_deg=45.0)
    geod, lat0, lon0 = Geod(ellps="WGS84"), AIRPORT.frame.lat0, AIRPORT.frame.lon0
    ends = [geod.fwd(lon0, lat0, 225.0, before)[:2] for before in (10_000.0, 3_000.0)]
    east, north = AIRPORT.frame.horizontal_from_latlon(np.array([e[1] for e in ends]), np.array([e[0] for e in ends]))
    chart = np.column_stack([east, north, np.full(2, GATE_CENTRE_M + 300.0)])
    chart_right = (chart[:, 0] * np.cos(np.radians(45.0)) - chart[:, 1] * np.sin(np.radians(45.0)))
    assert abs(chart_right[0]) > 20.0
    for rows, before in ((chart, 3_000.0), (chart[:1].repeat(2, axis=0), 10_000.0)):
        end = gate_offsets(at_threshold(AIRPORT.frame, rows, runway), runway)
        assert end["right_of_course_m"] == pytest.approx(0.0, abs=0.05)
        assert end["before_threshold_m"] == pytest.approx(before, rel=1e-4)      # at 417 m: (R + h) / R longer
        assert end["above_gate_centre_m"] == pytest.approx(300.0)


def test_the_ground_plane_is_the_one_at_the_gate_runways_threshold_away_from_the_frames_origin():
    """A threshold 6 km east and 4 km south of the airport's reference point (every real runway is off the frame's
    origin): a point 2 km out on its true extended centreline and 100 m right of it reads before 2 km and right 100 m,
    and a reading about the frame's origin would be kilometres off."""
    lat, lon = AIRPORT.frame.latlon_from_horizontal(6000.0, -4000.0)
    runway = dataclasses.replace(RUNWAY, threshold_e_m=6000.0, threshold_n_m=-4000.0, course_deg=45.0,
                                 evaluation=dataclasses.replace(RUNWAY.evaluation, threshold_lat=lat, threshold_lon=lon))
    geod = Geod(ellps="WGS84")
    lon_c, lat_c, _ = geod.fwd(lon, lat, 225.0, 2000.0)          # on the centreline, 2 km before the threshold
    lon_p, lat_p, _ = geod.fwd(lon_c, lat_c, 135.0, 100.0)       # 100 m right of it (looking along the course)
    east, north = AIRPORT.frame.horizontal_from_latlon(np.array([lat_p, lat_p]), np.array([lon_p, lon_p]))
    chart = np.column_stack([east, north, np.full(2, GATE_CENTRE_M)])
    end = gate_offsets(at_threshold(AIRPORT.frame, chart, runway), runway)
    assert end["before_threshold_m"] == pytest.approx(2000.0, abs=0.1)
    assert end["right_of_course_m"] == pytest.approx(100.0, abs=0.05)
