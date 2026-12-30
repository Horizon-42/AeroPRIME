"""The arrivals of a UTC day (`traffic_arrivals.py`): from the roster alone, typed by the resolver, refused by name.
Every read goes under tmp_path."""

import json
import time

import pytest

from aeroviz_backend.http_errors import NotFound, Refused
from aeroviz_backend.traffic_arrivals import TrafficArrivals
from trajectory_data_process.harvest.utc import iso_utc, iso_utc_ms

T0 = 1_800_000_000.0


def row(key, entry_s, runway="05L", icao24="a00001"):
    return {"flight_key": key, "callsign": key[:3], "icao24": icao24, "runway": runway,
            "entry_time_utc": iso_utc_ms(T0 + entry_s), "landing_time_utc": iso_utc(T0 + entry_s + 200.0),
            "arrival_duration_s": 200.0}


@pytest.fixture
def roster(tmp_path):
    """A harvest root with one KRDU roster; the arrivals over it, and the addresses the resolver was asked for."""
    manifest = tmp_path / "harvest" / "KRDU" / "arrivals" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"records": [row("AAA_05L", 0.0), row("BBB_05R", 300.0, "05R", icao24="b00002"),
                                                row("CCC_05L", 90000.0, icao24="c00003")]}))
    asked = []

    def typecode(icao24):
        asked.append(icao24)
        return "A320" if icao24 == "a00001" else None

    return TrafficArrivals(tmp_path / "harvest", typecode_of=typecode), asked, tmp_path


DAY = time.strftime("%Y-%m-%d", time.gmtime(T0))


def test_the_arrivals_of_a_utc_day_come_from_the_roster_alone(roster):
    arrivals, asked, tmp_path = roster
    listed = arrivals.arrivals("KRDU", DAY)

    assert listed["airport"] == "KRDU" and listed["date"] == DAY
    assert [a["flightKey"] for a in listed["arrivals"]] == ["AAA_05L", "BBB_05R"]      # CCC lands the next day
    assert listed["arrivals"][0] == {"flightKey": "AAA_05L", "callsign": "AAA", "runway": "05L", "type": "A320",
                                     "entryUtc": iso_utc_ms(T0), "landingUtc": iso_utc(T0 + 200.0)}
    assert listed["arrivals"][1]["type"] is None                         # an aircraft the resolver cannot type
    assert asked == ["a00001", "b00002"]                                 # asked only for the day's rows
    assert not list((tmp_path / "harvest").rglob("tracks*"))             # and no track exists to be read


def test_a_flight_without_a_callsign_is_listed_with_a_null_one(roster):
    arrivals, _asked, tmp_path = roster
    manifest = tmp_path / "harvest" / "KRDU" / "arrivals" / "manifest.json"
    records = json.loads(manifest.read_text())["records"]
    records[0]["callsign"] = None                           # the roster lacks the callsign of some flights
    manifest.write_text(json.dumps({"records": records}))
    listed = arrivals.arrivals("KRDU", DAY)["arrivals"]
    assert [a["callsign"] for a in listed] == [None, "BBB"] and listed[0]["flightKey"] == "AAA_05L"


def test_a_bad_date_or_airport_is_refused_and_a_missing_roster_is_not_found(roster):
    arrivals, *_ = roster
    with pytest.raises(Refused, match="YYYY-MM-DD"):            # a 400, never a backend fault
        arrivals.arrivals("KRDU", "21/05/2026")
    for airport in ("K", "krdu"):
        with pytest.raises(Refused, match="airport"):
            arrivals.arrivals(airport, "2026-05-21")
    with pytest.raises(NotFound):
        arrivals.arrivals("KSEA", "2026-05-21")
