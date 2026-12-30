"""`identity.key_fields`: the exact inverse of `flight_key` for a key of all four fields."""

import pytest

from flight_scenarios.identity import flight_key, key_fields


def test_the_fields_of_a_key_build_it_again_and_a_key_without_all_four_is_refused_by_name():
    flight = {"id": "EJA_969", "runway": "05R", "icao24": "ad7f04", "landing_time_utc": "2026-06-18T21:37:36Z"}
    key = flight_key(flight, 0)
    fields = key_fields(key)
    assert fields == {"id": "EJA_969", "runway": "05R", "icao24": "ad7f04", "landing_stamp": "20260618T213736Z"}
    assert flight_key({**fields, "landing_time_utc": "2026-06-18T21:37:36Z"}, 0) == key
    for bad in ("EJA969_05R_20260618T213736Z", "EJA969_05R_ad7f04_2026-06-18", "_05R_ad7f04_20260618T213736Z"):
        with pytest.raises(ValueError, match="no flight_key"):
            key_fields(bad)
