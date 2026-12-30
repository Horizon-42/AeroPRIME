"""The heading and speed words in the air's frame (design `docs/wind_air_referenced_words.md` W4): the spec's
``words_frame``, the labeller's word frame (`labeller.air`) and a reading under it."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aerodynamic_model.isa import ias_from_tas_mps
from vocabulary.word_frame import word_frame
from labeller.read import VOCABULARY_REFUSALS, read_flight
from vocabulary.checks import smooth
from vocabulary.records import Refused
from vocabulary.spec import VocabularySpec
from vocabulary.words import HEADING, SPEED
from ts_transformer.tests.support import fly_legs, uniform_wind, instruction_airport, instruction_flight, instruction_spec as spec

DOWNWIND_BASE_FINAL = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
                       (60, 0.0, 75.0, -3.5)]


def _straight(rows: int = 60):
    """Level, track 090, ground speed 100 m/s, at 1,110 m."""
    return instruction_flight(*fly_legs([(rows, 0.0, 100.0, 0.0)], 90.0, 1110.0, -8000.0, 0.0))


def test_a_ground_spec_and_an_air_spec_are_two_specs():
    ground = spec()
    assert ground.to_dict()["words_frame"] == "ground"                   # always written (spec v13)
    assert VocabularySpec.from_dict(ground.to_dict()) == ground
    air = spec(words_frame="air")
    assert air.to_dict()["words_frame"] == "air" and air.sha256 != ground.sha256
    assert VocabularySpec.from_dict(air.to_dict()) == air
    with pytest.raises(ValueError, match="none of"):
        spec(words_frame="sky")


def test_under_ground_the_words_read_the_track_and_the_ground_speed_and_no_wind():
    flight = _straight()
    one = spec()
    smoothed = smooth(flight, one)
    frame = word_frame(flight, smoothed, one, None)
    assert frame.heading_deg is smoothed.track_deg and frame.word_speed_mps is smoothed.ground_speed_mps
    with pytest.raises(ValueError, match="reads no wind"):
        word_frame(flight, smoothed, one, uniform_wind(0.0, 0.0, flight.entry_time_utc))


def test_under_air_the_words_read_the_heading_and_the_indicated_airspeed():
    """Track 090 at 100 m/s over the ground in a wind from the north (blowing south at 10 m/s): the air moves at
    (100, +10) m/s east and north, the nose points at 090 − atan(10 / 100), the true airspeed is √(100² + 10²)."""
    flight = _straight()
    one = spec(words_frame="air")
    smoothed = smooth(flight, one)
    frame = word_frame(flight, smoothed, one, uniform_wind(0.0, -10.0, flight.entry_time_utc))
    np.testing.assert_allclose(frame.heading_deg, 90.0 - math.degrees(math.atan(0.1)), atol=1e-9)
    np.testing.assert_allclose(frame.airspeed_mps, math.hypot(100.0, 10.0), atol=1e-9)
    np.testing.assert_allclose(frame.word_speed_mps, ias_from_tas_mps(frame.airspeed_mps, smoothed.altitude_m),
                               atol=1e-12)
    assert (frame.word_speed_mps < frame.airspeed_mps).all()            # indicated below true at 1,110 m


def test_an_air_reading_needs_the_airport_s_field_and_a_known_wind():
    flight = _straight()
    one = spec(words_frame="air")
    smoothed = smooth(flight, one)
    with pytest.raises(ValueError, match="every flight in its airport's wind field"):
        word_frame(flight, smoothed, one, None)
    with pytest.raises(ValueError, match="the wind field is KYYY's"):
        word_frame(flight, smoothed, one, uniform_wind(0.0, 0.0, flight.entry_time_utc, airport="KYYY"))
    unknown = uniform_wind(0.0, 0.0, flight.entry_time_utc)
    unknown.east_mps[:, :] = np.nan
    with pytest.raises(Refused, match="no wind known"):
        word_frame(flight, smoothed, one, unknown)


def test_a_reading_in_a_crosswind_says_the_heading_and_the_airspeed():
    """The same flight read in both frames: under air in a north wind its heading words hold the drift and its speed
    words the indicated airspeed; the altitude and angle words read the same path."""
    flight = instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, 1110.0, -400.0, 0.0))
    geometry = instruction_airport()
    ground = read_flight(flight, geometry, spec())
    air = read_flight(flight, geometry, spec(words_frame="air"), wind=uniform_wind(0.0, -12.0, flight.entry_time_utc))
    assert all(item["inside"] == item["rows"] for item in air.checks["heading"])     # the heading inside every word
    assert not np.array_equal(air.words[:, HEADING], ground.words[:, HEADING])
    assert not np.array_equal(air.words[:, SPEED], ground.words[:, SPEED])
    first_heading = next(item for item in air.instructions if item.column == HEADING)
    first_ground = next(item for item in ground.instructions if item.column == HEADING)
    # the downwind (track 270): the nose 270 + atan(12 / 100) into the wind
    assert float(first_heading.info["target_deg"]) - float(first_ground.info["target_deg"]) == pytest.approx(
        math.degrees(math.atan(0.12)), abs=spec().heading_step_deg / 2 + 1e-9)


def test_an_airspeed_outside_the_speed_words_is_a_vocabulary_refusal_under_air():
    """The downwind (track 270, 100 m/s over the ground) in a 95 m/s wind blowing west: its airspeed falls below the
    speed words while its ground speed stays inside them, so the air reading refuses it by the airspeed's name and the
    ground reading reads it."""
    flight = instruction_flight(*fly_legs(DOWNWIND_BASE_FINAL, 270.0, 1110.0, -400.0, 0.0))
    geometry = instruction_airport()
    read_flight(flight, geometry, spec())
    with pytest.raises(Refused) as refused:
        read_flight(flight, geometry, spec(words_frame="air"), wind=uniform_wind(-95.0, 0.0, flight.entry_time_utc))
    assert refused.value.reason == "airspeed outside the speed words" and refused.value.reason in VOCABULARY_REFUSALS


def test_the_indicated_airspeed_is_the_inverse_of_what_the_executor_flies():
    """A speed word's IAS, flown by the executor's law as TAS = IAS · √(ρ0 / ρ(h)) (`tas_mps`, the C++
    law's own conversion), comes back to the same IAS at every height."""
    from executor.speed import tas_mps

    heights = np.array([0.0, 300.0, 1500.0, 3000.0, 5000.0])
    flown = np.array([tas_mps(70.0, float(h)) for h in heights])
    np.testing.assert_allclose(ias_from_tas_mps(flown, heights), 70.0, rtol=1e-12)
    assert flown[-1] > flown[0] * 1.2                         # the conversion is not the identity



def test_an_air_spec_records_its_wind_fields_and_its_readers_refuse_another(tmp_path, monkeypatch):
    """Under air the spec's record holds every field's SHA-256 (`write_spec`), and the winds read by it refuse a field
    rebuilt since, by name; a ground spec records none and reads no wind."""
    from labeller import air, artefact

    flight = _straight()
    root = tmp_path / "wind"
    root.mkdir()
    uniform_wind(0.0, -10.0, flight.entry_time_utc).save(root / "KXXX.npz")
    monkeypatch.setattr(artefact, "field_identity", lambda: air.field_identity(root))
    source = {"git": {"head": "test", "dirty": False}}
    artefact.write_spec(tmp_path / "air", spec(words_frame="air"), {"n": 1}, source)
    artefact.write_spec(tmp_path / "ground", spec(), {"n": 1}, source)
    assert artefact.load_winds(tmp_path / "ground", spec()).of("KXXX") is None
    recorded = artefact.load_winds(tmp_path / "air", spec(words_frame="air")).recorded
    assert recorded == air.field_identity(root) and set(recorded) == {"KXXX"}
    winds = air.AirportWinds(spec(words_frame="air"), recorded, root)
    assert winds.of("KXXX").airport == "KXXX"
    uniform_wind(0.0, -11.0, flight.entry_time_utc).save(root / "KXXX.npz")      # the field rebuilt
    with pytest.raises(ValueError, match="not the wind field recorded beside the spec"):
        air.AirportWinds(spec(words_frame="air"), recorded, root).of("KXXX")
    with pytest.raises(ValueError, match="exactly for an air-referenced spec"):
        air.AirportWinds(spec(), recorded, root)
