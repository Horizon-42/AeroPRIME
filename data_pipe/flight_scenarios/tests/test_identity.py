"""`identity.key_fields`: the exact inverse of `flight_key` for a key of all four fields."""

import pytest

from trajectory_data_process.identity import flight_key, key_fields


def test_the_fields_of_a_key_build_it_again_and_a_key_without_all_four_is_refused_by_name():
    flight = {"id": "EJA_969", "runway": "05R", "icao24": "ad7f04", "landing_time_utc": "2026-06-18T21:37:36Z"}
    key = flight_key(flight, 0)
    fields = key_fields(key)
    assert fields == {"id": "EJA_969", "runway": "05R", "icao24": "ad7f04", "landing_stamp": "20260618T213736Z"}
    assert flight_key({**fields, "landing_time_utc": "2026-06-18T21:37:36Z"}, 0) == key
    for bad in ("EJA969_05R_20260618T213736Z", "EJA969_05R_ad7f04_2026-06-18", "_05R_ad7f04_20260618T213736Z"):
        with pytest.raises(ValueError, match="no flight_key"):
            key_fields(bad)


def test_a_departure_and_an_other_key_never_collide_with_an_arrival_key_and_say_their_kind():
    from trajectory_data_process.identity import (
        ARRIVAL, DEPARTURE, OTHER, departure_key, key_kind, other_key, recorded_key, track_id,
    )
    arrival = flight_key({"id": "AAL1", "runway": "05L", "icao24": "ad7f04",
                          "landing_time_utc": "2026-06-18T21:37:36Z"}, 0)
    departure = departure_key("AAL1", "ad7f04", "05L", "2026-06-18T21:37:36.481Z")
    other = other_key(None, "ad7f04", "2026-06-18T21:37:36.000Z")
    assert departure == "AAL1_D05L_ad7f04_20260618T213736Z" and other == "ad7f04_X_ad7f04_20260618T213736Z"
    assert len({arrival, departure, other}) == 3
    assert [key_kind(k) for k in (arrival, departure, other)] == [ARRIVAL, DEPARTURE, OTHER]
    assert track_id("AB C 1", "ad7f04") == "ABC1"
    slice_ = {"kind": DEPARTURE, "callsign": "AAL1", "icao24": "ad7f04", "runway": "05L",
              "first_time_utc": "2026-06-18T21:37:36.481Z"}
    assert recorded_key(slice_) == departure
    with pytest.raises(ValueError, match="recorded slice"):
        recorded_key({**slice_, "kind": ARRIVAL})
    with pytest.raises(ValueError, match="ISO UTC"):
        other_key("AAL1", "ad7f04", "2026-06-18")
