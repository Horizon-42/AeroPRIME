"""The rosters of the recorded kinds: each track in one kind, sliced to the ring, manifest-only and verified on read."""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from geokit import METRES_PER_DEG_LAT, metres_per_deg_lon
from final_approach import Projected

from trajectory_data_process.arrival_segment import ring_runs
from trajectory_data_process.harvest.liftoff import CLIMB_BACK, GROUND_RUN
from trajectory_data_process.harvest.recorded_kinds import (
    DEPARTURES, NEVER_IN_RING, NO_LIFTOFF, OTHER, ROSTERED_ARRIVAL, SCHEMAS, classify_rows, load_recorded_flights,
)
from trajectory_data_process.harvest.tests.test_departures import AIRPORT, departure_track


def _at(east_km: float, north_km: float, alt_m: float, t: float) -> list[float]:
    return [t, AIRPORT.lon + east_km * 1000.0 / metres_per_deg_lon(AIRPORT.lat),
            AIRPORT.lat + north_km * 1000.0 / METRES_PER_DEG_LAT, alt_m]


def test_a_run_ends_only_after_enough_samples_outside_the_ring():
    km = [30, 20, 10, 26, 27, 10, 20, 26, 27, 28, 20, 30]           # jitter of 2 kept, 3 outside end the run
    samples = [_at(d, 0.0, 1000.0, float(i)) for i, d in enumerate(km)]
    assert ring_runs(samples, AIRPORT.lat, AIRPORT.lon) == [(1, 6), (10, 10)]


def _write(tmp_path, name: str, track: dict) -> dict:
    path = tmp_path / "tracks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(track))
    return {"flight_key": track["flight_key"], "file": name, "callsign": "ABC1", "icao24": "abc123"}


def _track(key: str, samples: list[list[float]]) -> dict:
    return {"flight_key": key, "start_time_utc": "2026-05-01T12:00:00.000Z", "samples": samples}


def test_each_track_is_in_one_kind_and_sliced_to_the_ring(tmp_path):
    departure = departure_track("18")
    departure["samples"] += [_at(0.0, 26.0 + i, 3000.0, 100.0 + i) for i in range(4)]
    overflight = [_at(-40.0 + 2.0 * i, 0.0, 3000.0 + 0.1 * i, float(i)) for i in range(41)]  # crosses the ring once
    far = [_at(50.0, 50.0 + i, 3000.0, float(i)) for i in range(10)]
    rows = [{**_write(tmp_path, "d.json", _track("D", departure["samples"])), "outcome": "not_landing"},
            {**_write(tmp_path, "o.json", _track("O", overflight)), "outcome": "not_landing"},
            {**_write(tmp_path, "a.json", _track("A", overflight)), "outcome": "assigned"},
            {**_write(tmp_path, "f.json", _track("F", far)), "outcome": "not_landing"},
            {**_write(tmp_path, "r.json", _track("R", overflight)), "outcome": "assigned"}]
    found = classify_rows(AIRPORT, tmp_path / "tracks", rows, {"A": "assigned:local_circuit", "R": ROSTERED_ARRIVAL})
    by = {(kind, row["track_key"]): row for kind, row in found}
    dep = by[(DEPARTURES, "D")]
    assert dep["runway"] == "18" and dep["first_sample_index"] == 0 and dep["last_sample_index"] == 79
    assert dep["straight_run_m"] > 500.0 and dep["first_time_utc"] == "2026-05-01T12:00:00.000Z"
    # 20 m up at its first sample, climbing 6.4 m/s: traced back, it lifted off 3.1 s before
    assert dep["liftoff_method"] == CLIMB_BACK and dep["liftoff_offset_s"] == pytest.approx(-20.0 / 6.4, abs=1e-3)
    other = by[(OTHER, "O")]
    assert other["why"] == "not_landing:not_departure"
    inside = [i for i, s in enumerate(overflight) if math.hypot(-40.0 + 2.0 * i, 0.0) <= 25.0]
    assert (other["first_sample_index"], other["last_sample_index"]) == (inside[0], inside[-1])
    assert by[(OTHER, "A")]["why"] == "assigned:local_circuit"
    assert by[("excluded", "F")]["outcome"] == NEVER_IN_RING
    # an arrival the roster lists is an other slice here, marked: its reader keeps it unless the artefact holds it
    assert by[(OTHER, "R")]["why"] == ROSTERED_ARRIVAL
    assert len(found) == 5


def test_a_departure_is_sliced_from_its_lift_off(tmp_path):
    rolling = departure_track("18", start_height_m=15.0)
    frame = AIRPORT.runway("18").frame("hae")
    first = rolling["samples"][0]
    # five samples on the runway, then the climb from 15 m: the slice starts at the last of them
    ground = [[float(k) - 5.0, first[1], first[2], frame.unproject(Projected(1500.0, 0.0, 0.0)).alt_m] for k in range(5)]
    samples = [[s[0] + 5.0, *s[1:]] for s in ground + rolling["samples"]]
    rows = [{**_write(tmp_path, "d.json", _track("D", samples)), "outcome": "not_landing"}]
    (kind, row), = classify_rows(AIRPORT, tmp_path / "tracks", rows, {})
    assert kind == DEPARTURES and row["liftoff_method"] == GROUND_RUN
    assert row["first_sample_index"] == 4 and row["liftoff_offset_s"] == 0.0
    assert row["first_time_utc"] == "2026-05-01T12:00:04.000Z"


def test_a_departure_without_a_lift_off_estimate_is_counted_out(tmp_path):
    track = departure_track("18")
    track["samples"] = [track["samples"][0]] + [[s[0] + 20.0, *s[1:]] for s in track["samples"][1:]]
    rows = [{**_write(tmp_path, "d.json", _track("D", track["samples"])), "outcome": "not_landing"}]
    assert classify_rows(AIRPORT, tmp_path / "tracks", rows, {}) == [("excluded", {"track_key": "D",
                                                                                   "outcome": NO_LIFTOFF})]


def test_an_assigned_track_neither_rostered_nor_excluded_is_refused(tmp_path):
    rows = [{**_write(tmp_path, "a.json", _track("A", departure_track("18")["samples"])), "outcome": "assigned"}]
    with pytest.raises(KeyError):
        classify_rows(AIRPORT, tmp_path / "tracks", rows, {})


def _roster(tmp_path, kind: str, rows: list[dict]) -> tuple:
    source = tmp_path / "tracks" / "manifest.json"
    source.write_text("{}")
    manifest = {"schema_version": SCHEMAS[kind], "airport": AIRPORT.code, "source_manifest": str(source),
                "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "altitude_source": "opensky_history_geoaltitude_m", "records": rows,
                "airport_hae_minus_msl_m": 30.0, "runway_targets": {"18": {"hae_minus_msl_m": 30.0}}}
    path = tmp_path / kind / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    return path


def test_a_slice_is_read_through_its_roster_and_its_bytes_are_checked(tmp_path):
    samples = [_at(-10.0 + 0.1 * i, 0.0, 3000.0, 2.0 * i) for i in range(20)]
    source = _write(tmp_path, "o.json", _track("O", samples))
    sha = hashlib.sha256((tmp_path / "tracks/o.json").read_bytes()).hexdigest()
    row = {"track_key": "O", "source_file": source["file"], "source_sha256": sha, "first_sample_index": 5,
           "last_sample_index": 9, "callsign": "ABC1", "icao24": "abc123", "first_time_utc": "2026-05-01T12:00:10.000Z",
           "why": "not_landing:not_departure"}
    path = _roster(tmp_path, OTHER, [row])
    flight, = load_recorded_flights(path, OTHER)
    assert [w[0] for w in flight["waypoints"]] == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert flight["airport_hae_minus_msl_m"] == 30.0 and flight["runway"] is None and flight["why"] == row["why"]
    assert load_recorded_flights(path, OTHER, include=set()) == []
    with pytest.raises(ValueError, match="does not roster"):
        load_recorded_flights(path, OTHER, include={("O", 4)})
    (tmp_path / "tracks/o.json").write_text(json.dumps(_track("O", samples[:-1])))
    with pytest.raises(ValueError, match="changed"):
        load_recorded_flights(path, OTHER)
