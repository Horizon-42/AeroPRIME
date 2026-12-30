"""The Training sets of an air-referenced artefact (the user 2026-11-21: the wind in the Training view): the words
judged and drawn in the air, the drawn rows in the air, and the wind switch's calm fields for the speaker and the start
(design `docs/wind_air_referenced_words.md` W8)."""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

from labeller.read import read_flight
from traffic_scene.grid import parse_utc
from ts_transformer.autopilot.start import Start
from ts_transformer.campaign import training_sets as export
from ts_transformer.campaign.training_attitude import ATTITUDE_FIELDS
from vocabulary.checks import smooth
from vocabulary.word_frame import air_rows
from vocabulary.words import HEADING, SPEED, Words
from ts_transformer.tests.support import WAITS_FOR_FRONTEND, fly_legs, instruction_airport, instruction_flight, uniform_wind
from ts_transformer.tests.support import instruction_spec as spec

DOWNWIND_BASE_FINAL = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
                       (60, 0.0, 75.0, -3.5)]
#: A north wind, blowing south at 12 m/s.
WIND = (0.0, -12.0)


def _flight():
    return instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, 1110.0, -400.0, 0.0))


@WAITS_FOR_FRONTEND
def test_an_air_set_judges_and_says_its_words_in_the_air():
    """The open-loop sentence of a flight in a crosswind, under air: every heading word's rows are inside its band on
    the HEADING (the band on the track would leave the drifted rows outside); a heading word says its compass heading
    (``headingDeg``), a speed word its indicated airspeed (``iasMps``); the vocabulary says the frame."""
    flight, geometry = _flight(), instruction_airport()
    air_spec = spec(words_frame="air")
    words = Words(air_spec)
    wind = uniform_wind(*WIND, flight.entry_time_utc)
    reading = read_flight(flight, geometry, air_spec, words, wind=wind)
    payload = export.open_loop_payload(flight, reading, geometry, air_spec, words, wind)
    bands = payload["envelopes"]["heading"]
    assert bands and all(all(band["inside"]) for band in bands)
    smoothed = smooth(flight, air_spec)
    on_track = export.envelopes(reading.instructions, smoothed.track_deg, smoothed.distance_m, smoothed.altitude_m,
                                smoothed.ground_speed_mps, geometry, air_spec, words, every=1, ramp=None)
    assert not all(all(band["inside"]) for band in on_track["heading"])     # the track drifts off the heading
    says = {event["column"]: event["says"] for event in payload["events"]}
    assert set(says[HEADING]) == {"relativeDeg", "headingDeg"} and set(says[SPEED]) == {"iasMps"}
    assert export.vocabulary_block(air_spec, words)["wordsFrame"] == "air"


@WAITS_FOR_FRONTEND
def test_a_ground_set_is_written_as_before():
    """Under ground nothing of the air is written: the heading word says its track, the speed word its ground speed,
    the vocabulary and the observed track carry no air, and the envelopes are the ones on the track."""
    flight, geometry = _flight(), instruction_airport()
    ground = spec()
    words = Words(ground)
    reading = read_flight(flight, geometry, ground, words)
    payload = export.open_loop_payload(flight, reading, geometry, ground, words)
    says = {event["column"]: event["says"] for event in payload["events"]}
    assert set(says[HEADING]) == {"relativeDeg", "trackDeg"} and set(says[SPEED]) == {"speedMps"}
    assert "wordsFrame" not in export.vocabulary_block(ground, words)
    attitude = {name: np.zeros(flight.n_rows) for name in ATTITUDE_FIELDS}
    assert "air" not in export.observed_payload(flight, geometry, attitude)


def test_the_drawn_rows_in_the_air_are_the_ground_velocity_less_the_wind():
    """An observed row in the air: the heading the ground velocity less the field's wind points at, the indicated
    airspeed of its true airspeed, and the wind there; in a calm field the heading is the track."""
    flight = _flight()
    wind = uniform_wind(*WIND, flight.entry_time_utc)
    attitude = {name: np.zeros(flight.n_rows) for name in ATTITUDE_FIELDS}
    air = export.observed_payload(flight, instruction_airport(), attitude, wind)["air"]
    utc = parse_utc(flight.entry_time_utc).timestamp() + flight.time_s
    rows = air_rows(utc, flight.altitude_m, flight.track_deg, flight.ground_speed_mps, flight.vertical_rate_mps, wind)
    np.testing.assert_allclose(air["headingDeg"], np.mod(rows.heading_deg, 360.0), atol=0.006)
    np.testing.assert_allclose(air["windNorthMps"], -12.0)
    np.testing.assert_allclose(air["windEastMps"], 0.0)
    # the downwind (track 270, 100 m/s): the nose 270 + atan(12 / 100) into the wind
    assert air["headingDeg"][0] == pytest.approx(270.0 + math.degrees(math.atan(0.12)), abs=0.02)
    calm = air_rows(utc, flight.altitude_m, flight.track_deg, flight.ground_speed_mps, flight.vertical_rate_mps,
                    wind.calm())
    np.testing.assert_allclose(calm.heading_deg, flight.track_deg, atol=1e-9)
    np.testing.assert_allclose(calm.wind_east_mps, 0.0)
    np.testing.assert_allclose(calm.wind_north_mps, 0.0)


def test_a_start_with_the_wind_off_gives_every_flight_a_calm_field():
    """`Start.flight_winds(calm=True)` (the Solve view's switch off): each flight's field of its airport made calm,
    once an airport, at the same start time; on, the artefact's field; a ground-referenced artefact gives none."""
    flight = _flight()
    wind = uniform_wind(*WIND, flight.entry_time_utc)
    starts = object.__new__(Start)
    starts.winds, starts._calm = types.SimpleNamespace(of=lambda airport: wind), {}
    on = starts.flight_winds([flight, flight], [0, 3])
    off = starts.flight_winds([flight, flight], [0, 3], calm=True)
    assert on.fields[0] is wind and np.array_equal(on.start_utc_s, off.start_utc_s)
    assert off.fields[0] is off.fields[1] and not off.fields[0].east_mps.any() and not off.fields[0].north_mps.any()
    starts.winds = types.SimpleNamespace(of=lambda airport: None)
    assert starts.flight_winds([flight], [0], calm=True) is None


def test_the_speaker_s_winds_with_the_wind_off_are_calm_and_still_checked(tmp_path):
    """`AirportWinds.calm` (the speaker's wind inputs with the switch off): every recorded field, read and sha-checked,
    made calm; a ground-referenced spec has none to switch off."""
    from labeller import air

    flight = _flight()
    root = tmp_path / "wind"
    root.mkdir()
    uniform_wind(*WIND, flight.entry_time_utc).save(root / "KXXX.npz")
    winds = air.AirportWinds(spec(words_frame="air"), air.field_identity(root), root)
    calm = winds.calm().of("KXXX")
    assert not calm.east_mps.any() and not calm.north_mps.any() and calm.airport == "KXXX"
    assert winds.of("KXXX").north_mps.min() == -12.0                       # the winds themselves unchanged
    with pytest.raises(ValueError, match="none to switch off"):
        air.AirportWinds(spec(), None, root).calm()
