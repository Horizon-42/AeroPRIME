"""
test_generate_czml.py
=====================
Unit tests for the CZML generator.

These tests verify the JSON structure of the generated CZML without loading
it into CesiumJS.  Structure bugs (wrong key names, wrong array layout)
are caught here, not in the browser.
"""

from datetime import datetime, timezone
import json
import sys

import pytest

from publishing.generate_czml import (
    build_document_packet,
    build_position_property,
    build_flight_packet,
    build_czml,
    default_output_path,
    main,
)

START_DT = datetime(2026, 4, 1, 8, 0, 0, tzinfo=timezone.utc)
SAMPLE_WAYPOINTS = [
    (0,    -119.38, 49.95, 4500),
    (120,  -119.40, 49.90, 3800),
    (240,  -119.42, 49.85, 3200),
]


# ─────────────────────────────────────────────────────────────────────────────
class TestBuildDocumentPacket:
    def test_id_is_document(self):
        doc = build_document_packet(START_DT, START_DT, 60)
        assert doc["id"] == "document"

    def test_clock_interval_format(self):
        from datetime import timedelta
        end_dt = START_DT + timedelta(hours=1)
        doc = build_document_packet(START_DT, end_dt, 60)
        assert doc["clock"]["interval"] == "2026-04-01T08:00:00Z/2026-04-01T09:00:00Z"


# ─────────────────────────────────────────────────────────────────────────────
class TestBuildPositionProperty:
    def test_cartographic_degrees_length(self):
        prop = build_position_property(START_DT, SAMPLE_WAYPOINTS)
        assert len(prop["cartographicDegrees"]) == 12

    def test_first_four_values_match_first_waypoint(self):
        prop = build_position_property(START_DT, SAMPLE_WAYPOINTS)
        arr = prop["cartographicDegrees"]
        assert arr[0] == 0
        assert arr[1] == -119.38
        assert arr[2] == 49.95
        assert arr[3] == 4500

    def test_epoch_is_iso_utc_string(self):
        prop = build_position_property(START_DT, SAMPLE_WAYPOINTS)
        assert prop["epoch"] == "2026-04-01T08:00:00Z"


# ─────────────────────────────────────────────────────────────────────────────
class TestBuildFlightPacket:
    def setup_method(self):
        self.packet = build_flight_packet(
            "UAL123", "United 123", "B738",
            SAMPLE_WAYPOINTS, START_DT, (255, 140, 0, 200)
        )

    def test_id(self):
        assert self.packet["id"] == "UAL123"

    def test_trail_color_in_path(self):
        assert self.packet["path"]["material"]["solidColor"]["color"]["rgba"] == [255, 140, 0, 200]


# ─────────────────────────────────────────────────────────────────────────────
# Test fixtures for build_czml (no mock data — use explicit inline flights)
TEST_FLIGHTS = [
    {
        "id": "TEST1", "callsign": "Test One", "type": "B738",
        "waypoints": [[0, -114.0, 51.0, 5000], [300, -114.01, 51.12, 1100]],
    },
    {
        "id": "TEST2", "callsign": "Test Two", "type": "A320",
        "waypoints": [[0, -113.5, 51.2, 6000], [600, -114.01, 51.12, 1100]],
    },
]


class TestBuildCzml:
    def test_first_element_is_document(self):
        czml = build_czml(TEST_FLIGHTS, START_DT)
        assert czml[0]["id"] == "document"

    def test_length_equals_flights_plus_one(self):
        czml = build_czml(TEST_FLIGHTS, START_DT)
        assert len(czml) == len(TEST_FLIGHTS) + 1

    def test_end_time_derived_from_max_offset(self):
        """Document packet end time should equal start + max offset."""
        czml = build_czml(TEST_FLIGHTS, START_DT)
        doc = czml[0]
        interval = doc["clock"]["interval"]
        assert interval.endswith("2026-04-01T08:10:00Z")


class TestBuildCzmlEntityIdentity:
    """Entity ids are flight_keys; callsigns are display names only."""

    @staticmethod
    def _landing(landing_time: str) -> dict:
        return {
            "id": "ASA677", "callsign": "ASA677", "type": "B738", "runway": "05R",
            "icao24": "a0b1c2", "landing_time_utc": landing_time,
            "waypoints": [[0, -114.0, 51.0, 5000], [300, -114.01, 51.12, 1100]],
        }

    def test_namesake_flights_get_distinct_flight_key_entity_ids(self):
        czml = build_czml(
            [self._landing("2026-06-18T21:37:36Z"), self._landing("2026-06-19T21:40:00Z")],
            START_DT,
        )
        assert [p["id"] for p in czml[1:]] == [
            "ASA677_05R_a0b1c2_20260618T213736Z",
            "ASA677_05R_a0b1c2_20260619T214000Z",
        ]
        assert [p["name"] for p in czml[1:]] == ["ASA677", "ASA677"]

    def test_duplicate_identity_raises_instead_of_merging_entities(self):
        import pytest

        with pytest.raises(ValueError, match="duplicate flight identity"):
            build_czml(
                [self._landing("2026-06-18T21:37:36Z"), self._landing("2026-06-18T21:37:36Z")],
                START_DT,
            )

    def test_plain_download_flights_fall_back_to_id_as_entity_id(self):
        # The non-landing path exports no runway/landing time; its (re-uniqued) id
        # plus icao24 is the whole identity.
        czml = build_czml(TEST_FLIGHTS, START_DT)
        assert [p["id"] for p in czml[1:]] == ["TEST1", "TEST2"]


# ─────────────────────────────────────────────────────────────────────────────
class TestDefaultPaths:
    def test_default_output_path_is_airport_scoped(self):
        output_path = default_output_path("krdu")
        assert output_path.as_posix().endswith("/data/airports/KRDU/trajectories.czml")


def test_streaming_failure_preserves_previous_canonical_output(tmp_path, monkeypatch):
    flight = {
        "id": "ASA677", "callsign": "ASA677", "type": "B738", "runway": "05R",
        "icao24": "a0b1c2", "landing_time_utc": "2026-06-18T21:37:36Z",
        "waypoints": [[0, -114.0, 51.0, 5000], [300, -114.01, 51.12, 1100]],
    }
    source = tmp_path / "flights.jsonl"
    source.write_text(
        "\n".join(json.dumps(flight) for _ in range(2)) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "trajectories.czml"
    output.write_text("previous-valid-canonical-file", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_czml.py", "--input-jsonl", str(source), "--output", str(output)],
    )

    with pytest.raises(ValueError, match="duplicate flight identity"):
        main()

    assert output.read_text(encoding="utf-8") == "previous-valid-canonical-file"
    assert list(tmp_path.glob(".trajectories.czml.*.tmp")) == []
