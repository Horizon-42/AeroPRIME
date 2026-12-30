"""The recorded-traffic artefact (`labeller.recorded_traffic`): rows on the even UTC seconds, one MSL conversion, the
day split of its instruction artefact with the test days sealed on write and read (C32), bound to that artefact."""

from __future__ import annotations

import json

import numpy as np
import pytest

from labeller.recorded_traffic import (
    RecordedTrack, load_recorded_traffic, recorded_track, rows_of, write_recorded_traffic,
)
from scenes.day_split import SealedDay
from ts_transformer.tests.support import fixture_days, instruction_airport, labelled_instruction_artefact


def _slice(kind="other", first="2026-06-01T12:00:01.300Z", **over):
    geometry = instruction_airport()
    lat0, lon0 = geometry.frame.lat0, geometry.frame.lon0
    waypoints = [[0.0, lon0, lat0, 1000.0], [3.4, lon0 + 0.001, lat0, 1010.0], [7.0, lon0 + 0.002, lat0, 1030.0]]
    base = {"kind": kind, "track_key": "T", "airport": "KXXX", "callsign": "ABC1", "icao24": "abc123",
            "runway": None, "first_time_utc": first, "waypoints": waypoints,
            "altitude_source": "opensky_history_geoaltitude_m", "airport_hae_minus_msl_m": -30.0,
            "why": "not_landing:not_departure"}
    return {**base, **over}


def test_rows_are_on_the_even_seconds_inside_the_slice_and_msl():
    track = recorded_track(_slice(), instruction_airport())
    assert track.row0_utc == "2026-06-01T12:00:02.000Z" and track.n_rows == 4       # 12:00:02, :04, :06, :08 (last sample 08.3)
    assert track.key == "ABC1_X_abc123_20260601T120001Z" and track.kind == "other"
    # 12:00:02 is 0.7 s after the first sample: 1000 + 10 · 0.7 / 3.4, plus 30 m (HAE − MSL = −30)
    assert track.altitude_m[0] == pytest.approx(1000.0 + 10.0 * 0.7 / 3.4 + 30.0)
    e, _ = instruction_airport().frame.horizontal_from_latlon(np.array([instruction_airport().frame.lat0]),
                                                              np.array([instruction_airport().frame.lon0 + 0.002]))
    assert track.e_m[-1] < e[0]


def test_a_departure_lifts_off_its_offset_before_its_first_sample():
    departure = _slice(kind="departure", runway="09", liftoff_offset_s=-4.25,
                       runway_target={"elevation_hae_m": 70.0, "elevation_msl_m": 100.0, "hae_minus_msl_m": -30.0,
                                      "position_source": "faa_cifp_path_point", "vertical_source": "faa_cifp_path_point"})
    track = recorded_track(departure, instruction_airport())
    assert track.row0_utc == "2026-06-01T12:00:02.000Z" and track.liftoff_utc == "2026-06-01T11:59:57.050Z"
    assert recorded_track(_slice(), instruction_airport()).liftoff_utc is None


def test_only_a_departure_lifts_off_and_never_after_its_row_0():
    fields = dict(key="K", airport="KXXX", day_time_utc="2026-06-01T12:00:00.000Z", e_m=np.zeros(2), n_m=np.zeros(2),
                  altitude_m=np.zeros(2))
    with pytest.raises(ValueError, match="only a departure"):
        RecordedTrack(kind="other", runway=None, row0_utc="2026-06-01T12:00:00.000Z",
                      liftoff_utc="2026-06-01T12:00:00.000Z", **fields)
    with pytest.raises(ValueError, match="only a departure"):
        RecordedTrack(kind="departure", runway="09", row0_utc="2026-06-01T12:00:00.000Z", liftoff_utc=None, **fields)
    with pytest.raises(ValueError, match="after its row 0"):
        RecordedTrack(kind="departure", runway="09", row0_utc="2026-06-01T12:00:00.000Z",
                      liftoff_utc="2026-06-01T12:00:00.500Z", **fields)


def test_a_slice_shorter_than_two_rows_is_counted_out():
    short = _slice(waypoints=_slice()["waypoints"][:2], first="2026-06-01T12:00:00.100Z")
    assert recorded_track(short, instruction_airport()) is None


def _track(day: str, key: str) -> RecordedTrack:
    return RecordedTrack(kind="departure", key=key, airport="KXXX", runway="09", row0_utc=f"{day}T12:00:00.000Z",
                         liftoff_utc=f"{day}T11:59:58.500Z", day_time_utc=f"{day}T12:00:00.000Z", e_m=np.zeros(3), n_m=np.ones(3),
                         altitude_m=np.full(3, 500.0))


def test_written_on_its_artefacts_days_and_read_back_bound_to_it(tmp_path):
    artefact = tmp_path / "instructions"
    labelled_instruction_artefact(artefact)
    days = fixture_days()
    train = days.days["train"][0]
    out = tmp_path / "recorded"
    write_recorded_traffic(out, artefact, {"train": [_track(train, "A_D09_abc123_1")]},
                           {"instruction_artefact": "instructions"})
    track, = load_recorded_traffic(out, artefact, "train", {"KXXX": instruction_airport()})
    assert track.key == "A_D09_abc123_1" and list(track.altitude_m) == [500.0] * 3
    assert track.liftoff_utc == f"{train}T11:59:58.500Z"
    with pytest.raises(ValueError, match="not 'val'"):
        load_recorded_traffic(out, artefact, "val", {"KXXX": instruction_airport()})
    with pytest.raises(ValueError, match="airport the scenes do not hold"):
        load_recorded_traffic(out, artefact, "train", {})
    (artefact / "signals.json").write_text((artefact / "signals.json").read_text() + " ")
    with pytest.raises(ValueError, match="another instruction artefact"):
        load_recorded_traffic(out, artefact, "train", {"KXXX": instruction_airport()})


def test_a_test_day_is_refused_on_write_and_on_read(tmp_path):
    artefact = tmp_path / "instructions"
    labelled_instruction_artefact(artefact)
    days = fixture_days()
    with pytest.raises(SealedDay):
        write_recorded_traffic(tmp_path / "a", artefact, {"train": [_track(days.days["test"][0], "K")]},
                               {"instruction_artefact": "instructions"})
    with pytest.raises(ValueError, match="another split"):
        write_recorded_traffic(tmp_path / "b", artefact, {"train": [_track(days.days["val"][0], "K")]},
                               {"instruction_artefact": "instructions"})
    with pytest.raises(ValueError, match="listed twice"):
        write_recorded_traffic(tmp_path / "c", artefact, {"train": [_track(days.days["train"][0], "K")] * 2},
                               {"instruction_artefact": "instructions"})
    out = tmp_path / "d"
    write_recorded_traffic(out, artefact, {"train": [_track(days.days["train"][0], "K")]},
                           {"instruction_artefact": "instructions"})
    record = json.loads((out / "recorded_traffic.json").read_text())
    record["splits"]["train"]["tracks"][0]["day_time_utc"] = f"{days.days['test'][0]}T12:00:00.000Z"
    (out / "recorded_traffic.json").write_text(json.dumps(record))
    with pytest.raises(SealedDay):
        load_recorded_traffic(out, artefact, "train", {"KXXX": instruction_airport()})


def test_rows_of_holds_no_row_outside_the_slice():
    _, e, _, _ = rows_of({**_slice(), "waypoints": [[0.0, -78.0, 35.0, 0.0], [1.0, -78.0, 35.0, 0.0]],
                          "first_time_utc": "2026-06-01T12:00:00.500Z"}, instruction_airport())
    assert len(e) == 0


def test_an_arrival_the_artefact_does_not_hold_is_other_traffic_and_its_own_arrival_never():
    """The design's kinds (§2): an arrival the arrival roster lists but the instruction artefact does not hold (refused by
    the labeller, or not labelled) is kept as an ``other`` slice; a slice of the artefact's own arrival is left out;
    any other slice of an artefact flight is refused by name."""
    from trajectory_data_process.harvest.recorded_kinds import DEPARTURES, OTHER, ROSTERED_ARRIVAL
    from ts_transformer.experiments.recorded_traffic import artefact_arrival

    held = {"CS1_09_abc123_20260601T1200Z"}
    rostered = {"track_key": "CS2_09_def456_20260601T1300Z", "why": ROSTERED_ARRIVAL}
    assert not artefact_arrival(OTHER, rostered, held)                              # refused or not labelled: kept
    assert artefact_arrival(OTHER, {**rostered, "track_key": "CS1_09_abc123_20260601T1200Z"}, held)
    with pytest.raises(SystemExit, match="never a other slice"):
        artefact_arrival(OTHER, {"track_key": "CS1_09_abc123_20260601T1200Z", "why": "assigned:local_circuit"}, held)
    with pytest.raises(SystemExit, match="never a departure"):
        artefact_arrival(DEPARTURES, {"track_key": "CS1_09_abc123_20260601T1200Z"}, held)


def test_a_rostered_arrival_landing_on_a_test_day_is_sealed_whatever_its_entry(tmp_path):
    """A rostered arrival kept as ``other`` takes its landing day (the arrival's own rule): one that enters the ring
    before the 09:00 UTC cut, on the day before a test day, and lands on the test day is sealed; a true ``other`` track
    of the same entry keeps its entry day."""
    from datetime import date, timedelta

    from trajectory_data_process.harvest.recorded_kinds import ROSTERED_ARRIVAL
    from labeller.recorded_traffic import day_time_utc

    artefact = tmp_path / "instructions"
    labelled_instruction_artefact(artefact)
    days = fixture_days()
    test = next(d for d in days.days["test"]
                if str(date.fromisoformat(d) - timedelta(days=1)) in days.days["train"])
    entry = f"{test}T08:50:00.000Z"                                   # operating day: the day before (UTC − 9 h)
    stamp = test.replace("-", "") + "T091000Z"                        # lands 09:10 UTC: the test day
    arrival = _slice(first=entry, track_key=f"ABC1_09_abc123_{stamp}", why=ROSTERED_ARRIVAL)
    assert day_time_utc("other", arrival) == f"{test}T09:10:00Z"
    with pytest.raises(SealedDay):
        write_recorded_traffic(tmp_path / "a", artefact, {"train": [recorded_track(arrival, instruction_airport())]},
                               {"instruction_artefact": "instructions"})
    overflight = _slice(first=entry, why="not_landing:not_departure")
    assert day_time_utc("other", overflight) == entry
    write_recorded_traffic(tmp_path / "b", artefact, {"train": [recorded_track(overflight, instruction_airport())]},
                           {"instruction_artefact": "instructions"})
