"""Observed records reject stale event geometry and report honest coverage."""

from __future__ import annotations

from dataclasses import replace

import pytest

from trajectory_data_process.harvest.approach_minima import no_vertical_minima
from trajectory_data_process.harvest.airports import (
    PATH_POINT_TCH_SOURCE,
    Runway,
    threshold_frame_fingerprint,
    threshold_frame_snapshot,
)
from trajectory_data_process.harvest.store import ALTITUDE_SOURCE
from trajectory_data_process.harvest.observed import (
    observed_record,
    source_event_availability,
)


def _runway() -> Runway:
    return Runway(
        airport="KAAA", ident="18", lat=35.0, lon=-78.0,
        elevation_hae_m=130.0, elevation_msl_m=100.0,
        course_deg=180.0, hae_minus_msl_m=30.0,
        threshold_crossing_height_m=15.0, published_glidepath_deg=3.0,
        tch_source=PATH_POINT_TCH_SOURCE,
        width_m=45.72, lpv_course_width_m=106.75,
        runway_source_cycle="2026-08-06",
        procedure_source_cycle="2026-08-06",
        published_minima=no_vertical_minima("synthetic runway: this test does not exercise published minima"),
    )


def test_observed_record_rejects_event_from_a_different_runway_cycle():
    runway = _runway()
    event = {
        "schema_version": "runway-threshold-event-v1",
        "status": "estimated",
        "method": "censored_robust_line",
        "observability": "right_censored",
        "runway": runway.ident,
        "threshold_frame_snapshot": threshold_frame_snapshot(runway),
        "threshold_frame_fingerprint": threshold_frame_fingerprint(runway),
    }
    track = {
        "flight_key": "TEST_18_abc123_20260812T000000Z",
        "altitude_source": ALTITUDE_SOURCE,
        "callsign": "TEST",
        "icao24": "abc123",
        "landing_time_utc": "2026-08-12T00:00:00Z",
        "observed_threshold_event": event,
        "samples": [[0.0, -78.0, 35.05, 500.0], [1.0, -78.0, 35.04, 450.0]],
    }
    newer = replace(runway, procedure_source_cycle="2026-09-03")

    with pytest.raises(ValueError, match="physical-frame fingerprint.*reclassify"):
        observed_record(track, newer)


def test_observed_record_preserves_a_current_unavailable_event_for_indeterminate_evaluation():
    runway = _runway()
    event = {
        "schema_version": "runway-threshold-event-v1",
        "status": "unavailable",
        "method": "none",
        "observability": "unavailable",
        "runway": runway.ident,
        "threshold_frame_snapshot": threshold_frame_snapshot(runway),
        "threshold_frame_fingerprint": threshold_frame_fingerprint(runway),
        "unavailable_reason": "selected final inbound pass has no fittable segment",
        "diagnostics": {"bracket_rejections": []},
    }
    track = {
        "flight_key": "TEST_18_abc123_20260812T000000Z",
        "altitude_source": ALTITUDE_SOURCE,
        "callsign": "TEST",
        "icao24": "abc123",
        "landing_time_utc": "2026-08-12T00:00:00Z",
        "observed_threshold_event": event,
        "samples": [[0.0, -78.0, 35.05, 500.0], [1.0, -78.0, 35.04, 450.0]],
    }

    record = observed_record(track, runway)

    assert record["source"]["observed_threshold_event"] == event
    # No crossing was estimable, so there is nothing to mark.
    assert "crossing_span" not in record["source"]


def _estimated_track_and_runway() -> tuple[dict, Runway]:
    """A censored (right-truncated) track with the fitted-tail event the harvest writes."""
    runway = _runway()
    event = {
        "schema_version": "runway-threshold-event-v1",
        "status": "estimated",
        "method": "censored_robust_line",
        "observability": "right_censored",
        "runway": runway.ident,
        "threshold_frame_snapshot": threshold_frame_snapshot(runway),
        "threshold_frame_fingerprint": threshold_frame_fingerprint(runway),
        "threshold_crossing_lat": 35.0,
        "threshold_crossing_lon": -78.0,
        "threshold_crossing_altitude_m": 145.0,
        "altitude_datum": "hae",
        "signed_cross_track_m": 2.0,
        "source_sample_range": [0, 1],
        "event_time_s": None,
        "interpolation_fraction": None,
        "extrapolation_distance_m": 300.0,
        "crossing_ground_speed_m_s": 70.0,
        "uncertainty": {"status": "uncalibrated"},
    }
    track = {
        "flight_key": "TEST_18_abc123_20260812T000000Z",
        "altitude_source": ALTITUDE_SOURCE,
        "callsign": "TEST",
        "icao24": "abc123",
        "landing_time_utc": "2026-08-12T00:00:00Z",
        "observed_threshold_event": event,
        "samples": [[0.0, -78.0, 35.05, 500.0], [60.0, -78.0, 35.04, 450.0]],
    }
    return track, runway


def test_estimated_censored_event_appends_the_crossing_row_behind_a_span():
    track, runway = _estimated_track_and_runway()

    record = observed_record(track, runway)

    span = record["source"]["crossing_span"]
    assert span["kind"] == "fitted_tail"
    assert span["start_index"] == 2
    assert len(record["states"]) == 3
    crossing = record["states"][-1]
    # Event HAE → the record's MSL datum, and the ground speed rides as V.
    assert crossing["alt"] == pytest.approx(145.0 - runway.hae_minus_msl_m)
    assert crossing["V"] == pytest.approx(70.0)
    # final_time_s and the target kinematics stay anchored to the MEASURED end.
    assert record["final_time_s"] == pytest.approx(60.0)
    assert record["target_state"]["V"] == pytest.approx(record["states"][1]["V"])


def test_event_availability_counts_ambiguous_and_unassignable_candidates():
    source = {
        "total": 4,
        "counts": {
            "assigned": 1,
            "ambiguous": 1,
            "unassignable": 1,
            "not_landing": 1,
        },
        "records": [
            {"outcome": "assigned", "event_status": "estimated"},
            {"outcome": "ambiguous", "event_status": "unavailable"},
            {"outcome": "unassignable", "event_status": "unavailable"},
            {"outcome": "not_landing", "event_status": "unavailable"},
        ],
        "provenance": {"radius_km": 30.0},
    }

    availability = source_event_availability(source)

    assert availability["denominator"] == "arrival_candidates_excluding_not_landing"
    assert availability["event_denominator"] == 3
    assert availability["event_estimated"] == 1
    assert availability["event_unavailable"] == 2
    assert availability["event_estimated_rate"] == pytest.approx(1 / 3)
    assert availability["excluded_not_landing"] == 1


def test_event_availability_counts_source_integrity_exclusions():
    source = {
        "total": 1,
        "counts": {
            "assigned": 1,
            "ambiguous": 0,
            "unassignable": 0,
            "not_landing": 0,
        },
        "records": [{"outcome": "assigned", "event_status": "estimated"}],
        "source_integrity": {
            "source_total": 3,
            "source_counts": {
                "assigned": 2,
                "ambiguous": 0,
                "unassignable": 0,
                "not_landing": 1,
            },
            "excluded": [
                {"source_flight_key": "LOST", "source_outcome": "assigned"},
                {"source_flight_key": "OVERFLIGHT", "source_outcome": "not_landing"},
            ],
        },
    }

    availability = source_event_availability(source)

    assert availability["event_denominator"] == 2
    assert availability["event_estimated"] == 1
    assert availability["event_unavailable"] == 1
    assert availability["excluded_not_landing"] == 1
    assert availability["source_integrity_excluded_candidates"] == 1
    assert availability["sources_without_integrity_audit"] == 0


def test_a_merged_roster_counts_each_sources_audit_and_names_the_unaudited():
    """After ``--merge-source`` the audits live in ``provenance.merge.sources``; the
    denominator keeps the audited exclusions and the report says one source had none."""
    audit = {"excluded": [
        {"source_flight_key": "LOST", "source_outcome": "assigned"},
        {"source_flight_key": "LOST2", "source_outcome": "unassignable"},
        {"source_flight_key": "OVERFLIGHT", "source_outcome": "not_landing"},
    ]}
    source = {
        "total": 1,
        "records": [{"outcome": "assigned", "event_status": "estimated"}],
        "provenance": {"merge": {"sources": [
            {"manifest": "old", "source_integrity_audits": [audit],
             "sources_without_integrity_audit": 0},
            {"manifest": "new", "source_integrity_audits": [],
             "sources_without_integrity_audit": 1},
        ]}},
    }

    availability = source_event_availability(source)

    assert availability["source_integrity_excluded_candidates"] == 2
    assert availability["event_denominator"] == 3
    assert availability["excluded_not_landing"] == 1
    assert availability["sources_without_integrity_audit"] == 1


def test_observed_record_names_the_resolved_airframe_type_and_omits_it_when_unresolved(monkeypatch):
    """The speed gate keys on ``source.aircraft_type`` (judge.speed_gate.TYPECODE_KEYS):
    a resolvable icao24 writes the identity's ICAO type and the resolved landing mass into
    the states; an unresolvable one writes no type and the nominal mass."""
    from trajectory_data_process.harvest import observed as observed_module

    track, runway = _estimated_track_and_runway()
    monkeypatch.setattr(
        observed_module, "resolve_airframe",
        lambda icao24, aircraft_provider: (64_500.0, "A320") if icao24 == track["icao24"] else None,
    )
    record = observed_record(track, runway)
    assert record["source"]["aircraft_type"] == "A320"
    # The A320 is a preset: its landing mass is the preset's, and the label says so.
    assert record["source"]["mass_source"] == "aircraft_preset"
    assert "landing_aero" not in record["source"]
    assert all(state["m"] == 64_500.0 for state in record["states"])

    # A type OpenAP does not model (most bizjets and GA, the A220, the CRJ7): the
    # identity still names it -- that is all the gate needs -- and the states carry
    # the nominal mass, said so.
    monkeypatch.setattr(observed_module, "resolve_airframe", lambda icao24, aircraft_provider: (None, "E55P"))
    record = observed_record(track, runway)
    assert record["source"]["aircraft_type"] == "E55P"
    assert record["source"]["mass_source"] == "nominal"
    assert all(state["m"] == observed_module.NOMINAL_MASS_KG for state in record["states"])

    monkeypatch.setattr(observed_module, "resolve_airframe", lambda icao24, aircraft_provider: None)
    record = observed_record(track, runway)
    assert "aircraft_type" not in record["source"]
    assert record["source"]["mass_source"] == "nominal"
    assert all(state["m"] == observed_module.NOMINAL_MASS_KG for state in record["states"])

    explicit = observed_record(track, runway, mass_kg=50_000.0)
    assert "aircraft_type" not in explicit["source"]
    assert explicit["source"]["mass_source"] == "explicit"


def test_the_flyable_baseline_leaves_out_an_airframe_no_model_flies(monkeypatch):
    """`flyable_refusal` reads the type the record names: a type a flight model flies is kept, a type without one
    and a record without a type (identity unresolved) are left out by the airframe rule's reasons."""
    from flight_scenarios.scenario import NO_FLIGHT_MODEL, NO_TYPE
    from judge.records import record_from_dict
    from trajectory_data_process.harvest import observed as observed_module

    track, runway = _estimated_track_and_runway()
    for resolved, reason in (((64_500.0, "A320"), None), ((None, "PC12"), NO_FLIGHT_MODEL), (None, NO_TYPE)):
        monkeypatch.setattr(observed_module, "resolve_airframe", lambda icao24, aircraft_provider: resolved)
        record = record_from_dict(observed_record(track, runway))
        assert observed_module.flyable_refusal(record) == reason


def test_the_observed_batch_writes_the_whole_report_and_the_flyable_one(tmp_path):
    """`evaluate_observed` + `write_observed_reports`: ``evaluation_report.json`` holds every record (no population);
    ``evaluation_report_flyable.json`` -- the report the harvest publishes -- only the flyable ones, and says what it
    left out."""
    import json

    from evaluation.tests.factories import assessment_context, observed_payload, write_batch
    from flight_scenarios.scenario import NO_TYPE
    from judge.metrics import OBSERVED_AVAILABILITY_DENOMINATOR
    from trajectory_data_process.harvest.observed import (
        FLYABLE_REPORT_NAME, REPORT_NAME, SUMMARY_NAME, evaluate_observed, write_observed_reports,
    )
    from trajectory_data_process.harvest.store import HarvestPaths

    paths = HarvestPaths(tmp_path, "KRDU")
    paths.approach.mkdir(parents=True)
    untyped = observed_payload()
    untyped["source"]["id"] = "TEST2"
    del untyped["source"]["aircraft_type"]                 # the identity did not resolve
    write_batch(paths.approach, [observed_payload(), untyped])
    summary = json.loads((paths.approach / SUMMARY_NAME).read_text(encoding="utf-8"))
    summary["event_availability"] = {
        "denominator": OBSERVED_AVAILABILITY_DENOMINATOR, "event_denominator": 2, "event_estimated": 2,
        "event_unavailable": 0, "event_estimated_rate": 1.0, "excluded_not_landing": 0,
        "source_integrity_excluded_candidates": 0,
    }
    (paths.approach / SUMMARY_NAME).write_text(json.dumps(summary), encoding="utf-8")

    whole, flyable = evaluate_observed(paths, contexts={("KRDU", "05L"): assessment_context()}, winds={})
    write_observed_reports(paths, whole, flyable)

    written = json.loads((paths.approach / REPORT_NAME).read_text(encoding="utf-8"))
    assert [row["id"] for row in written["trajectories"]] == ["TEST1", "TEST2"]
    assert "population" not in written
    published = json.loads((paths.approach / FLYABLE_REPORT_NAME).read_text(encoding="utf-8"))
    assert [row["id"] for row in published["trajectories"]] == ["TEST1"]
    assert published["population"]["excluded"] == {NO_TYPE: 1}
    assert (published["population"]["judged"], published["population"]["of"]) == (1, 2)


def test_a_failed_observed_rebuild_leaves_the_previous_records_and_summary(tmp_path, monkeypatch):
    """Records are built in a staging directory and swapped in only when all succeeded."""
    from trajectory_data_process.harvest import observed
    from trajectory_data_process.harvest.store import HarvestPaths

    paths = HarvestPaths(tmp_path, "KAAA")
    monkeypatch.setattr(observed, "read_manifest", lambda _paths: {})
    monkeypatch.setattr(observed, "require_source_timed_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(observed, "source_event_availability", lambda _source: {})
    monkeypatch.setattr(observed, "read_arrival_manifest", lambda _paths: {})

    def good_batch(_airport, _paths, _source, _arrivals, _availability, records_dir, *, mass_kg):
        (records_dir / "A_eval.json").write_text("{}", encoding="utf-8")
        return {"results": [{"eval_file": "records/A_eval.json"}]}

    def failing_batch(_airport, _paths, _source, _arrivals, _availability, records_dir, *, mass_kg):
        (records_dir / "B_eval.json").write_text("{}", encoding="utf-8")
        raise ValueError("stale event")

    monkeypatch.setattr(observed, "_write_observed_batch", good_batch)
    observed.write_observed_records(None, paths)
    summary_before = (paths.approach / observed.SUMMARY_NAME).read_bytes()

    monkeypatch.setattr(observed, "_write_observed_batch", failing_batch)
    with pytest.raises(ValueError, match="stale event"):
        observed.write_observed_records(None, paths)

    assert sorted(p.name for p in (paths.approach / "records").iterdir()) == ["A_eval.json"]
    assert (paths.approach / observed.SUMMARY_NAME).read_bytes() == summary_before
    assert sorted(p.name for p in paths.approach.iterdir()) == ["records", observed.SUMMARY_NAME]


def test_the_observed_record_s_id_is_the_one_its_flight_key_was_built_from(monkeypatch):
    """A callsign with blanks (the fleet holds such, e.g. ``'0  YP'``) is written as the flight_key's id, not raw."""
    from flight_scenarios.identity import flight_key
    from trajectory_data_process.harvest import observed as observed_module

    track, runway = _estimated_track_and_runway()
    track = {**track, "callsign": "0  YP", "flight_key": "0YP_18_abc123_20260812T000000Z"}
    monkeypatch.setattr(observed_module, "resolve_airframe", lambda icao24, aircraft_provider: None)
    source = observed_record(track, runway)["source"]
    assert source["id"] == "0YP"
    assert flight_key(source, 0) == track["flight_key"]


def _two_assigned_tracks_one_arrival(tmp_path, monkeypatch):
    """A harvest root with two assigned tracks of which the arrival roster keeps one.

    Returns ``(paths, observed module, flight keys the stubbed record builder saw)``.
    """
    import hashlib
    import json
    from types import SimpleNamespace

    from trajectory_data_process.harvest import observed
    from trajectory_data_process.harvest.arrivals import SCHEMA_VERSION, arrival_manifest_path
    from trajectory_data_process.harvest.store import HarvestPaths

    paths = HarvestPaths(tmp_path, "KAAA")
    keys = ["KEPT_18_aaaaaa_20260801T000000Z", "TAKEOFF_18_bbbbbb_20260801T000100Z"]
    rows = []
    for key in keys:
        relative = f"assigned/18/{key}.json"
        track_path = paths.tracks / relative
        track_path.parent.mkdir(parents=True, exist_ok=True)
        track_bytes = json.dumps(
            {"flight_key": key, "samples": [[0.0, 35.0, -78.0, 300.0], [2.0, 35.001, -78.0, 290.0]]}
        ).encode()
        track_path.write_bytes(track_bytes)
        rows.append({"flight_key": key, "file": relative, "outcome": "assigned",
                     "sha256": hashlib.sha256(track_bytes).hexdigest()})
    kept = rows[0]
    arrivals = {
        "schema_version": SCHEMA_VERSION,
        "counts": {"assigned": 2, "included": 1, "takeoff_in_segment": 1},
        "records": [{
            "flight_key": kept["flight_key"], "source_file": kept["file"],
            "source_sha256": kept["sha256"], "runway": "18", "icao24": "aaaaaa",
            "landing_time_utc": "2026-08-01T00:00:00Z",
        }],
    }
    arrival_manifest_path(paths).parent.mkdir(parents=True)
    arrival_manifest_path(paths).write_text(json.dumps(arrivals), encoding="utf-8")

    monkeypatch.setattr(observed, "read_manifest", lambda _paths: {"records": rows, "counts": {}, "total": 2})
    monkeypatch.setattr(observed, "require_source_timed_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(observed, "source_event_availability", lambda _source: {})
    seen: list[str] = []

    def stub_record(track, _runway, *, mass_kg):
        seen.append(track["flight_key"])
        return {"flight_key": track["flight_key"]}

    monkeypatch.setattr(observed, "observed_record", stub_record)
    airport = SimpleNamespace(code="KAAA", runway=lambda ident: SimpleNamespace(ident=ident))
    return paths, observed, airport, seen


def test_the_observed_batch_judges_exactly_the_arrival_roster(tmp_path, monkeypatch):
    """An assigned track the arrival roster excludes is not judged; the summary carries the roster's counts."""
    paths, observed, airport, seen = _two_assigned_tracks_one_arrival(tmp_path, monkeypatch)

    summary = observed.write_observed_records(airport, paths)

    assert seen == ["KEPT_18_aaaaaa_20260801T000000Z"]
    assert [row["flight_key"] for row in summary["results"]] == seen
    assert summary["total"] == 1
    assert summary["arrival_roster"]["counts"] == {"assigned": 2, "included": 1, "takeoff_in_segment": 1}
    assert sorted(p.name for p in (paths.approach / "records").iterdir()) == [
        "KEPT_18_aaaaaa_20260801T000000Z_eval.json"
    ]


def test_the_observed_batch_refuses_a_track_changed_since_the_arrival_roster(tmp_path, monkeypatch):
    """A stored track whose bytes no longer match the roster's SHA-256 stops the batch by name."""
    paths, observed, airport, _seen = _two_assigned_tracks_one_arrival(tmp_path, monkeypatch)
    track_path = paths.tracks / "assigned/18/KEPT_18_aaaaaa_20260801T000000Z.json"
    track_path.write_bytes(track_path.read_bytes() + b" ")

    with pytest.raises(ValueError, match="canonical source track for flight 'KEPT_18_aaaaaa"):
        observed.write_observed_records(airport, paths)


def test_the_observed_batch_refuses_an_arrival_roster_of_another_schema(tmp_path, monkeypatch):
    """An arrival roster at an older schema stops the batch before anything is staged."""
    import json

    from trajectory_data_process.harvest.arrivals import SCHEMA_VERSION, arrival_manifest_path

    paths, observed, airport, _seen = _two_assigned_tracks_one_arrival(tmp_path, monkeypatch)
    manifest_path = arrival_manifest_path(paths)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = SCHEMA_VERSION + "-old"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="rebuild it from its tracks with --evaluate-only"):
        observed.write_observed_records(airport, paths)
    assert not paths.approach.exists() or not any(paths.approach.iterdir())


def _direct_track(runway: Runway, *, final_samples: int) -> dict:
    """A straight 3° final to runway 18 (heading south) whose sample past the threshold repeats the stale height."""
    import math

    from geokit import METRES_PER_DEG_LAT

    slope = math.tan(math.radians(3.0))
    tch = runway.threshold_crossing_height_m
    befores_m = [150.0 + 70.0 * k for k in range(final_samples)][::-1]
    samples = [
        [float(k), runway.lon, runway.lat + d / METRES_PER_DEG_LAT, runway.elevation_hae_m + tch + slope * d]
        for k, d in enumerate(befores_m)
    ]
    before = len(samples) - 1
    samples.append([float(before + 2), runway.lon, runway.lat - 200.0 / METRES_PER_DEG_LAT, samples[before][3]])
    event = {
        "schema_version": "runway-threshold-event-v1",
        "status": "estimated",
        "method": "direct_linear_bracket",
        "observability": "within_observed_support",
        "runway": runway.ident,
        "threshold_frame_snapshot": threshold_frame_snapshot(runway),
        "threshold_frame_fingerprint": threshold_frame_fingerprint(runway),
        "threshold_crossing_lat": runway.lat,
        "threshold_crossing_lon": runway.lon,
        # The stale pair's interpolation, as the harvest serializes it.
        "threshold_crossing_altitude_m": samples[before][3],
        "altitude_datum": "hae",
        "signed_cross_track_m": 0.0,
        "source_sample_range": [before, before + 1],
        "event_time_s": before + 150.0 / 350.0 * 2.0,
        "interpolation_fraction": 150.0 / 350.0,
        "extrapolation_distance_m": 0.0,
        "crossing_ground_speed_m_s": 70.0,
        "uncertainty": {"status": "uncalibrated"},
    }
    return {
        "flight_key": "TEST_18_abc123_20260812T000000Z",
        "altitude_source": ALTITUDE_SOURCE,
        "callsign": "TEST",
        "icao24": "abc123",
        "landing_time_utc": "2026-08-12T00:00:00Z",
        "observed_threshold_event": event,
        "samples": samples,
    }


def test_a_direct_bracket_reads_its_height_from_the_short_final_line():
    runway = _runway()

    record = observed_record(_direct_track(runway, final_samples=40), runway, mass_kg=60_000.0)

    span = record["source"]["crossing_span"]
    assert span["kind"] == "short_line_bracket"
    # On the published path at the threshold (MSL), not the stale pair's 7.9 m higher reading.
    assert span["alt_msl_m"] == pytest.approx(runway.target_altitude("msl"), abs=0.05)


def test_a_direct_bracket_without_a_fittable_final_carries_no_altitude():
    runway = _runway()

    record = observed_record(_direct_track(runway, final_samples=4), runway, mass_kg=60_000.0)

    assert record["source"]["crossing_span"]["alt_msl_m"] is None
