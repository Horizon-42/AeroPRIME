import json
from pathlib import Path

import pytest

from aeroviz_backend.http_errors import Refused

from aeroviz_backend import observed_trajectories
from aeroviz_backend.observed_trajectories import ObservedTrajectoryBackend
from final_approach.event_contract import EVENT_SCHEMA_VERSION
from flight_scenarios.identity import flight_key
from trajectory_data_process.harvest.approach_minima import no_vertical_minima
from trajectory_data_process.harvest.airports import (
    PATH_POINT_TCH_SOURCE,
    Airport,
    Runway,
    threshold_frame_fingerprint,
    threshold_frame_snapshot,
)
from trajectory_data_process.harvest.arrivals import write_arrival_records
from trajectory_data_process.harvest.store import (
    ALTITUDE_DATUM,
    ALTITUDE_SOURCE,
    TRACK_SCHEMA_VERSION,
    HarvestPaths,
)


#: The one aircraft of these tests a model cannot fly (`_flyable` is stood in for: the real rule resolves the type of a
#: live icao24, `flight_scenarios.scenario.airframe_refusal`).
UNFLYABLE_ICAO24 = "zzz999"


@pytest.fixture(autouse=True)
def _flyable_stand_in(monkeypatch):
    monkeypatch.setattr(observed_trajectories, "_flyable", lambda icao24: icao24 != UNFLYABLE_ICAO24)


def _write_harvest(root: Path) -> None:
    tracks = root / "KAAA" / "tracks"
    rows = []
    for index, runway in enumerate(("01", "01", "19", "19")):
        source = {
            "id": f"TEST{index}",
            "callsign": f"TEST{index}",
            "icao24": f"abc00{index}",
            "runway": runway,
            "landing_time_utc": f"2026-07-01T00:00:0{index}Z",
        }
        key = flight_key(source, index)
        relative = f"assigned/{runway}/{key}.json"
        record = {
            "flight_key": key,
            "icao24": source["icao24"],
            "callsign": source["callsign"],
            "outcome": "assigned",
            "runway": runway,
            "landing_time_utc": source["landing_time_utc"],
            "altitude_source": ALTITUDE_SOURCE,
            "altitude_datum": ALTITUDE_DATUM,
            "samples": [
                [0.0, -78.0 + index * 0.01, 35.0, 200.0],
                [1.0, -77.999 + index * 0.01, 35.0, 190.0],
            ],
        }
        path = tracks / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
        rows.append(
            {
                "flight_key": key,
                "file": relative,
                "outcome": "assigned",
                "runway": runway,
                "icao24": source["icao24"],
            }
        )
    tracks.joinpath("manifest.json").write_text(
        json.dumps({"airport": "KAAA", "records": rows}),
        encoding="utf-8",
    )


def _write_evaluation(root: Path, harvest_root: Path) -> list[str]:
    manifest = json.loads(
        (harvest_root / "KAAA" / "tracks" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    keys = [row["flight_key"] for row in manifest["records"]]
    report = {
        "subject": "observed",
        "total": 4,
        "verdict_counts": {"pass": 2, "fail": 1, "indeterminate": 1},
        "observed": {"event_estimated_rate": 0.75},
        "lateral_m": {"mean": 12.5},
        "vertical_m": {"mean_abs": 4.5},
        "trajectories": [
            {"flight_key": keys[0], "verdict": "pass"},
            {"flight_key": keys[1], "verdict": "pass"},
            {"flight_key": keys[2], "verdict": "fail"},
            {"flight_key": keys[3], "verdict": "indeterminate"},
        ],
    }
    path = root / "KAAA" / "comparison" / "observed" / "evaluation_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    return keys


# ── arrival-window fixture: a real harvest, so the real arrival writer produces the slice ──

# Three samples outside the 25 km terminal ring, then the final entry run to the threshold.
# The arrival window must therefore begin at index 3 (0.20 deg of longitude at the equator
# is ~22 km), and the full window at index 0.
_RING_ENTRY_INDEX = 3
_APPROACH_SAMPLES = [
    [0.0, 0.30, 0.0, 1000.0],
    [1.0, 0.29, 0.0, 950.0],
    [2.0, 0.28, 0.0, 900.0],
    [3.0, 0.20, 0.0, 700.0],
    [4.0, 0.10, 0.0, 400.0],
    [5.0, 0.01, 0.0, 100.0],
    [6.0, 0.00, 0.0, 25.0],
]


def _arrival_runway(ident: str = "18") -> Runway:
    return Runway(
        airport="KAAA",
        ident=ident,
        lat=0.0,
        lon=0.0,
        elevation_hae_m=10.0,
        elevation_msl_m=10.0,
        course_deg=90.0,
        hae_minus_msl_m=0.0,
        threshold_crossing_height_m=15.0,
        published_glidepath_deg=3.0,
        tch_source=PATH_POINT_TCH_SOURCE,
        width_m=45.72,
        lpv_course_width_m=106.75,
        runway_source_cycle="2026-08-06",
        procedure_source_cycle="2026-08-06",
        published_minima=no_vertical_minima("synthetic runway: this test does not exercise published minima"),
        position_source="faa_cifp_path_point",
        vertical_source="faa_cifp_path_point",
    )


def _write_harvest_with_arrivals(root: Path) -> tuple[HarvestPaths, str]:
    """A harvest whose single assigned track has both windows, and its arrival manifest."""
    paths = HarvestPaths(root, "KAAA")
    runway = _arrival_runway()
    landing_time = "1970-01-01T00:00:06Z"
    key = flight_key(
        {
            "id": "ARR1",
            "runway": runway.ident,
            "icao24": "aaa001",
            "landing_time_utc": landing_time,
        },
        0,
    )
    relative = f"assigned/{runway.ident}/{key}.json"
    track = {
        "flight_key": key,
        "icao24": "aaa001",
        "callsign": "ARR1",
        "outcome": "assigned",
        "runway": runway.ident,
        "landing_time_utc": landing_time,
        "landing_sample_index": 6,
        "start_time_utc": "1970-01-01T00:00:00Z",
        "duration_s": float(_APPROACH_SAMPLES[-1][0]),
        "max_sample_gap_s": 1.0,
        "altitude_source": ALTITUDE_SOURCE,
        "altitude_datum": ALTITUDE_DATUM,
        "assignment": {"outcome": "assigned", "runway": runway.ident},
        "observed_threshold_event": {
            "schema_version": EVENT_SCHEMA_VERSION,
            "runway": runway.ident,
            "threshold_frame_snapshot": threshold_frame_snapshot(runway),
            "threshold_frame_fingerprint": threshold_frame_fingerprint(runway),
            "status": "estimated",
            "method": "direct_linear_bracket",
            "observability": "within_observed_support",
            "event_time_s": 1.0,
            "threshold_crossing_lat": runway.lat,
            "threshold_crossing_lon": runway.lon,
            "threshold_crossing_altitude_m": runway.elevation_hae_m + 15.0,
            "altitude_datum": "hae",
            "signed_cross_track_m": 0.0,
            # The measured crossing brackets the landing sample (6), as classify writes it.
            "source_sample_range": [5, 6],
            "interpolation_fraction": 1.0,
            "extrapolation_distance_m": 0.0,
            "uncertainty": {"status": "uncalibrated"},
        },
        "samples": _APPROACH_SAMPLES,
    }
    path = paths.tracks / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(track), encoding="utf-8")
    paths.manifest.write_text(
        json.dumps(
            {
                "schema_version": TRACK_SCHEMA_VERSION,
                "airport": "KAAA",
                "altitude_source": ALTITUDE_SOURCE,
                "altitude_datum": ALTITUDE_DATUM,
                "counts": {
                    "assigned": 1,
                    "ambiguous": 0,
                    "unassignable": 0,
                    "not_landing": 0,
                },
                "total": 1,
                "source_integrity_complete": True,
                "records": [
                    {
                        "flight_key": key,
                        "file": relative,
                        "outcome": "assigned",
                        "runway": runway.ident,
                        "icao24": "aaa001",
                        "callsign": "ARR1",
                        "landing_time_utc": landing_time,
                        "landing_sample_index": 6,
                        "event_status": "estimated",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    airport = Airport(
        code="KAAA",
        lat=0.0,
        lon=0.0,
        elevation_msl_m=10.0,
        runways=(runway,),
    )
    write_arrival_records(airport, paths)
    return paths, key


def _samples_of(packet: dict) -> list[tuple[float, float, float, float]]:
    degrees = packet["position"]["cartographicDegrees"]
    return [tuple(degrees[i:i + 4]) for i in range(0, len(degrees), 4)]


def test_arrival_window_serves_the_model_slice_rebased_to_terminal_entry(tmp_path):
    """The comparison reference must share the modeling time origin, not the track's."""
    paths, key = _write_harvest_with_arrivals(tmp_path / "harvest")
    backend = ObservedTrajectoryBackend(harvest_roots=(paths.root,))

    full = backend.query("KAAA", flight_keys=[key])
    arrival = backend.query("KAAA", flight_keys=[key], window="arrival")

    assert full["trackWindow"] == "full"
    assert arrival["trackWindow"] == "arrival"

    full_samples = _samples_of(full["czml"][1])
    arrival_samples = _samples_of(arrival["czml"][1])

    # The full window starts at first reception; the arrival window at the ring entry,
    # rebased to t=0 — the same physical sample, a different time label. Rendering the
    # first against records built on the second is the whole misalignment.
    assert full_samples[0][0] == 0.0
    assert full_samples[0][1] == pytest.approx(_APPROACH_SAMPLES[0][1])
    assert arrival_samples[0][0] == 0.0
    assert arrival_samples[0][1] == pytest.approx(
        _APPROACH_SAMPLES[_RING_ENTRY_INDEX][1]
    )
    assert [sample[0] for sample in arrival_samples] == [
        row[0] - _APPROACH_SAMPLES[_RING_ENTRY_INDEX][0]
        for row in _APPROACH_SAMPLES[_RING_ENTRY_INDEX:]
    ]
    # Read-time slicing only: the stored track keeps every sample it was harvested with.
    stored = json.loads(
        (paths.tracks / f"assigned/18/{key}.json").read_text(encoding="utf-8")
    )
    assert stored["samples"] == _APPROACH_SAMPLES


def test_arrival_window_rosters_from_the_arrival_manifest_not_the_track_manifest(tmp_path):
    """A window's roster comes from the manifest that defines that window."""
    paths, key = _write_harvest_with_arrivals(tmp_path / "harvest")
    # An assigned track that is not on the arrival roster — the real harvest excludes such
    # tracks for a local circuit or a missing published TCH/glidepath; here it is simply
    # added after the arrival manifest was written. It must still be offered in the full
    # window, and must be refused (not silently mis-sliced) in the arrival window.
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    extra = dict(manifest["records"][0])
    extra["flight_key"] = "NOMODEL_18_aaa009_19700101T000006Z"
    extra["file"] = "assigned/18/NOMODEL.json"
    extra["callsign"] = "NOMODEL"
    extra["icao24"] = "aaa009"
    track = json.loads(
        (paths.tracks / manifest["records"][0]["file"]).read_text(encoding="utf-8")
    )
    track["flight_key"] = extra["flight_key"]
    track["callsign"] = "NOMODEL"
    track["icao24"] = "aaa009"
    (paths.tracks / extra["file"]).write_text(json.dumps(track), encoding="utf-8")
    manifest["records"].append(extra)
    manifest["counts"]["assigned"] = 2
    manifest["total"] = 2
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    backend = ObservedTrajectoryBackend(harvest_roots=(paths.root,))

    full_ids = [packet["id"] for packet in backend.query("KAAA", limit=0)["czml"][1:]]
    arrival_ids = [
        packet["id"]
        for packet in backend.query("KAAA", limit=0, window="arrival")["czml"][1:]
    ]

    assert set(full_ids) == {key, extra["flight_key"]}
    assert arrival_ids == [key]
    with pytest.raises(ValueError, match="not found"):
        backend.query("KAAA", flight_keys=[extra["flight_key"]], window="arrival")


def test_query_rejects_an_unknown_track_window(tmp_path):
    backend = ObservedTrajectoryBackend(harvest_roots=(tmp_path,))

    with pytest.raises(ValueError, match="window must be one of"):
        backend.query("KAAA", window="approach")


def test_query_filters_before_loading_and_returns_playable_czml(tmp_path):
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))

    response = backend.query("KAAA", runway="01", limit=1, seed=7)
    packets = response["czml"]

    assert response["schemaVersion"] == observed_trajectories.RESPONSE_SCHEMA_VERSION
    assert response["trackWindow"] == "full"
    assert packets[0]["id"] == "document"
    assert len(packets) == 2
    assert packets[1]["properties"]["runway"] == "01"
    assert packets[1]["id"].startswith("TEST")
    assert len(packets[1]["position"]["cartographicDegrees"]) == 8


def test_an_airport_only_in_the_held_out_root_is_served_and_one_in_two_roots_refused(tmp_path):
    """The view finds a held-out airport (KAUS, TD27) in the second root; an airport in both roots is refused by name."""
    live, held_out = tmp_path / "harvest", tmp_path / "harvest-heldout"
    live.mkdir()
    _write_harvest(held_out)
    backend = ObservedTrajectoryBackend(harvest_roots=(live, held_out))
    response = backend.query("KAAA", runway="01", limit=1, seed=7)
    assert response["czml"][1]["properties"]["runway"] == "01"

    _write_harvest(live)
    with pytest.raises(Refused, match="more than one root"):
        ObservedTrajectoryBackend(harvest_roots=(live, held_out)).query("KAAA", limit=1)


def test_query_sampling_is_stable_for_the_same_seed(tmp_path):
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))

    first = backend.query("KAAA", limit=2, seed=42)
    second = backend.query("KAAA", limit=2, seed=42)

    assert [packet["id"] for packet in first["czml"][1:]] == [
        packet["id"] for packet in second["czml"][1:]
    ]


def test_query_returns_exact_requested_flight_keys_in_request_order(tmp_path):
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    manifest = json.loads(
        (harvest_root / "KAAA" / "tracks" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    keys = [row["flight_key"] for row in manifest["records"]]
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))

    response = backend.query(
        "KAAA",
        flight_keys=[keys[3], keys[0]],
        # Exact selection is independent of the ordinary random-sample limit.
        limit=1,
        seed=999,
    )

    assert [packet["id"] for packet in response["czml"][1:]] == [
        keys[3],
        keys[0],
    ]


def test_query_rejects_missing_or_duplicate_exact_flight_keys(tmp_path):
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    manifest = json.loads(
        (harvest_root / "KAAA" / "tracks" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    key = manifest["records"][0]["flight_key"]
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))

    with pytest.raises(ValueError, match="not found"):
        backend.query("KAAA", flight_keys=[key, "missing-flight"])
    with pytest.raises(ValueError, match="duplicate"):
        backend.query("KAAA", flight_keys=[key, key])


def test_query_filters_by_verdict_before_sampling_and_returns_metadata(tmp_path):
    harvest_root = tmp_path / "harvest"
    evaluation_root = tmp_path / "airports"
    _write_harvest(harvest_root)
    keys = _write_evaluation(evaluation_root, harvest_root)
    backend = ObservedTrajectoryBackend(
        harvest_roots=(harvest_root,),
        evaluation_root=evaluation_root,
    )

    response = backend.query("KAAA", limit=2, verdict="fail", seed=0)

    # There is only one failed flight. A limit of two therefore returns that flight
    # instead of sampling two records globally and filtering the result afterwards.
    assert [packet["id"] for packet in response["czml"][1:]] == [keys[2]]
    assert response["verdicts"] == {
        "counts": {"pass": 2, "fail": 1, "undecided": 1},
        "byFlightId": {keys[2]: "fail"},
        "matched": 4,
        "total": 4,
    }
    assert response["evaluation"] == {
        "total": 4,
        "verdict_counts": {"pass": 2, "fail": 1, "indeterminate": 1},
        "observed": {"event_estimated_rate": 0.75},
        "lateral_m": {"mean": 12.5},
        "vertical_m": {"mean_abs": 4.5},
    }


def test_the_full_window_serves_only_flights_a_model_can_fly(tmp_path):
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    manifest_path = harvest_root / "KAAA" / "tracks" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    unflyable = dict(manifest["records"][0], flight_key="UNFLYABLE_01_zzz999_20260701T000009Z", icao24=UNFLYABLE_ICAO24)
    manifest["records"].append(unflyable)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))

    served = [packet["id"] for packet in backend.query("KAAA", limit=0)["czml"][1:]]

    assert len(served) == 4
    assert unflyable["flight_key"] not in served
    with pytest.raises(Refused, match="not found"):
        backend.query("KAAA", flight_keys=[unflyable["flight_key"]])


def test_a_verdict_filter_is_refused_at_an_airport_without_an_evaluation(tmp_path):
    """A3 (2026-11-04): the filter was ignored there, and the unfiltered sample read as the filtered one."""
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,), evaluation_root=tmp_path / "no-airports")
    assert len(backend.query("KAAA", limit=0)["czml"]) == 5               # without a filter: every flight
    with pytest.raises(ValueError, match="KAAA has no observed evaluation: a verdict filter cannot be applied"):
        backend.query("KAAA", limit=0, verdict="fail")


def test_zero_limit_returns_all_only_within_the_safe_response_cap(tmp_path):
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    backend = ObservedTrajectoryBackend(
        harvest_roots=(harvest_root,),
        max_trajectories=3,
    )

    runway_packets = backend.query("KAAA", runway="01", limit=0)["czml"]
    assert len(runway_packets) == 3

    with pytest.raises(ValueError, match="exceeds the safe response maximum"):
        backend.query("KAAA", limit=0)


def test_query_rejects_invalid_airport_and_excessive_positive_limit(tmp_path):
    backend = ObservedTrajectoryBackend(
        harvest_roots=(tmp_path,),
        max_trajectories=1000,
    )

    for airport in ("../KRDU", "krdu", " KRDU"):          # one rule for every endpoint, never normalised (D4)
        with pytest.raises(Refused, match="airport"):
            backend.query(airport, limit=200)
    with pytest.raises(ValueError, match="limit must be"):
        backend.query("KRDU", limit=1001)

    with pytest.raises(ValueError, match="verdict"):
        backend.query("KRDU", verdict="failed")


# ── what a request reads is kept for the next (module docstring) ──

def _counting_reads(monkeypatch) -> list[str]:
    """The flight keys `_window_flights` reads from the store, in order."""
    from aeroviz_backend import observed_trajectories

    read: list[str] = []
    real = observed_trajectories._window_flights

    def counting(paths, window, selected):
        read.extend(str(row["flight_key"]) for row in selected)
        return real(paths, window, selected)

    monkeypatch.setattr(observed_trajectories, "_window_flights", counting)
    return read


def test_a_flight_read_once_is_served_again_without_reading_the_store(tmp_path, monkeypatch):
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))
    read = _counting_reads(monkeypatch)

    first = backend.query("KAAA", runway="01", limit=0)
    assert len(read) == 2
    assert backend.query("KAAA", runway="01", limit=0) == first          # the same answer, nothing read
    assert len(read) == 2
    backend.query("KAAA", limit=0)                                       # all four: only runway 19's two are read
    assert len(read) == 4 and set(read[2:]).isdisjoint(read[:2])


def test_a_changed_manifest_reads_its_roster_and_flights_again(tmp_path, monkeypatch):
    import os

    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))
    read = _counting_reads(monkeypatch)
    backend.query("KAAA", runway="01", limit=0)
    manifest = harvest_root / "KAAA" / "tracks" / "manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    rows["records"] = [row for row in rows["records"] if row["runway"] == "01"][:1]
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    os.utime(manifest, ns=(manifest.stat().st_atime_ns, manifest.stat().st_mtime_ns + 1_000_000))

    response = backend.query("KAAA", runway="01", limit=0)
    assert len(response["czml"]) == 2                                    # the new roster: one flight
    assert len(read) == 3                                                # read again under the new manifest


def test_keeps_only_the_last_flights_read(tmp_path, monkeypatch):
    from aeroviz_backend import observed_trajectories

    monkeypatch.setattr(observed_trajectories, "FLIGHTS_KEPT", 2)
    harvest_root = tmp_path / "harvest"
    _write_harvest(harvest_root)
    backend = ObservedTrajectoryBackend(harvest_roots=(harvest_root,))
    read = _counting_reads(monkeypatch)
    backend.query("KAAA", runway="01", limit=0)
    backend.query("KAAA", runway="19", limit=0)                          # runway 01's two are dropped
    backend.query("KAAA", runway="01", limit=0)
    assert len(read) == 6


def test_a_kept_flight_draws_the_waypoints_read():
    from aeroviz_backend.observed_trajectories import _compact, _expanded

    flight = {"id": "T", "waypoints": [[0.0, -78.0, 35.0, 200.0], [1.5, -77.9, 35.1, 190.25]],
              "extrapolated_waypoints": [[2.0, -77.8, 35.2, 180.0]]}
    expanded = _expanded(_compact(flight))
    assert expanded["waypoints"] == [(0.0, -78.0, 35.0, 200.0), (1.5, -77.9, 35.1, 190.25)]
    assert expanded["extrapolated_waypoints"] == [(2.0, -77.8, 35.2, 180.0)]
    with pytest.raises(ValueError, match=r"is not \[t, lon, lat, height\]"):
        _compact({"id": "T", "icao24": "a", "waypoints": [[0.0, -78.0, 35.0]]})


def test_the_arrival_window_is_read_again_when_the_arrival_manifest_changes(tmp_path, monkeypatch):
    import os

    paths, key = _write_harvest_with_arrivals(tmp_path / "harvest")
    backend = ObservedTrajectoryBackend(harvest_roots=(paths.root,))
    read = _counting_reads(monkeypatch)

    def touch(path: Path) -> None:
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))

    first = backend.query("KAAA", limit=0, window="arrival")
    assert read == [key]
    touch(paths.manifest)                                                # not the arrival window's manifest
    assert backend.query("KAAA", limit=0, window="arrival") == first
    assert read == [key]
    touch(paths.airport / "arrivals" / "manifest.json")                  # a re-rostered arrivals/ (--evaluate-only)
    assert backend.query("KAAA", limit=0, window="arrival") == first
    assert read == [key, key]
