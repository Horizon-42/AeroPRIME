"""The TNM client's airport lookup and payload errors (architecture review 4.7)."""

from pathlib import Path

import pytest

from usgs_tnm.client import Airport, load_airports, normalize_codes, tnm_payload_error

HEADER = "ident,icao_code,gps_code,local_code,iata_code,name,latitude_deg,longitude_deg\n"


def test_an_airport_is_found_by_any_code_once_and_in_the_order_asked(tmp_path: Path) -> None:
    csv_path = tmp_path / "airports.csv"
    csv_path.write_text(HEADER + "KRDU,KRDU,KRDU,RDU,RDU,Raleigh-Durham,35.88,-78.79\n"
                        ",,ZZB,ZZA,,No ident,1.0,2.0\n", encoding="utf-8")
    raleigh = Airport("KRDU", "Raleigh-Durham", 35.88, -78.79)
    assert load_airports(csv_path, ["RDU", "KRDU"]) == [raleigh]
    # a row with no ident takes the first of its matched codes in sorted order, whatever the set's order
    assert [a.code for a in load_airports(csv_path, ["ZZB", "ZZA"])] == ["ZZA"]
    with pytest.raises(ValueError, match="KXXX"):
        load_airports(csv_path, ["KXXX"])


def test_codes_split_on_commas_upper_case_first_kept() -> None:
    assert normalize_codes(["krdu,KSJC", " KRDU ", ""]) == ["KRDU", "KSJC"]


def test_a_payload_error_is_read_from_the_body() -> None:
    assert tnm_payload_error({"items": [], "total": 0}) == ""
    assert tnm_payload_error({"errors": []}) == ""
    assert tnm_payload_error({"errors": ["bad bbox"]}) == "['bad bbox']"
    assert tnm_payload_error({"message": "down"}) == "down"
