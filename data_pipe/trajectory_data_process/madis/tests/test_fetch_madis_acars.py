"""The MADIS fetcher: the days from the manifests, the reports kept near an airport, the files of a day."""

from __future__ import annotations

import csv
import gzip
import io
import json
from datetime import date

import numpy as np
import pytest
from scipy.io import netcdf_file

from trajectory_data_process.madis import fetch_madis_acars as fetcher


def _hour_file(reports: list[dict], units: dict[str, str] | None = None) -> bytes:
    """One served hour: a gzip netCDF holding ``reports`` (each the archive's variables)."""
    units = {**fetcher.UNITS, **(units or {})}
    buffer = io.BytesIO()
    nc = netcdf_file(buffer, "w")
    nc.createDimension("recNum", len(reports))
    for name in fetcher.VARIABLES:
        flag = name.endswith("DD")
        var = nc.createVariable(name, "c" if flag else ("d" if name == "timeObs" else "f"), ("recNum",))
        var[:] = [r[name] for r in reports]
        if name in units:
            var.units = units[name]
    nc.flush()
    raw = buffer.getvalue()
    nc.close()
    return gzip.compress(raw)


def _report(lat, lon, alt, speed=5.0, direction=270.0, t=1_778_784_000.0):
    return {"timeObs": t, "latitude": lat, "longitude": lon, "altitude": alt, "windDir": direction,
            "windSpeed": speed, "windDirDD": b"C", "windSpeedDD": b"S"}


def test_the_days_are_every_utc_day_a_manifest_key_names_in_any_root(tmp_path):
    for root, keys in (("live", ["A_05L_abc123_20260501T235900Z", "B_not_landing_abc124_20260502T000100Z"]),
                       ("heldout", ["C_not_landing_abc125_20260601T120000Z"])):
        manifest = tmp_path / root / "KAAA" / "tracks" / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"records": [{"flight_key": k} for k in keys]}), encoding="utf-8")
    days = fetcher.harvest_days("KAAA", [tmp_path / "live", tmp_path / "heldout", tmp_path / "none"])
    assert days == [date(2026, 5, 1), date(2026, 5, 2), date(2026, 6, 1)]
    with pytest.raises(ValueError, match="no tracks/manifest.json"):
        fetcher.harvest_days("KBBB", [tmp_path / "live"])


def test_the_fetched_days_are_the_harvest_days_and_their_neighbours():
    """The user 2026-12-01: a flight crosses midnight at the end of a run of harvest days."""
    days = [date(2026, 5, 1), date(2026, 5, 2), date(2026, 6, 1)]
    assert fetcher.days_with_neighbours(days) == [date(2026, 4, 30), date(2026, 5, 1), date(2026, 5, 2), date(2026, 5, 3),
                                         date(2026, 5, 31), date(2026, 6, 1), date(2026, 6, 2)]


def test_a_report_is_kept_within_60_km_below_6000_m_with_a_wind_value():
    lat, lon = 35.0, -79.0
    reports = [_report(lat + 0.5, lon, 1000.0),                  # 55.6 km north: kept
               _report(lat + 0.55, lon, 1000.0),                 # 61.2 km: not
               _report(lat, lon, 6100.0),                        # too high: not
               _report(lat, lon, 500.0, speed=fetcher.FILL),     # no wind: not
               _report(lat, lon, 500.0, direction=-9999.0),     # no direction: not
               _report(lat, lon + 0.6, 300.0)]                   # 54.7 km east: kept
    read = fetcher.read_reports(_hour_file(reports))
    assert fetcher.near(read, lat, lon).tolist() == [True, False, False, False, False, True]
    rows = fetcher.rows_of(read, fetcher.near(read, lat, lon))
    assert rows[0] == [1_778_784_000, "35.5", "-79.0", "1000.0", "270.0", "5.0", "C", "S"]
    read["latitude"][0] = np.float32(35.123457)              # a float32 is written as served: it reads back exactly
    text = fetcher.rows_of(read, fetcher.near(read, lat, lon))[0][1]
    assert text == "35.12346" and np.float32(text) == read["latitude"][0]


def test_a_file_stating_other_units_is_refused():
    with pytest.raises(ValueError, match="windSpeed: units 'knot'"):
        fetcher.read_reports(_hour_file([_report(35.0, -79.0, 100.0)], {"windSpeed": "knot"}))


def test_a_day_is_fetched_once_written_per_airport_with_its_provenance(tmp_path, monkeypatch):
    served = {h: _hour_file([_report(35.0, -79.0, 100.0 * (h + 1), t=1_778_716_800.0 + 3600 * h + 60)])
              for h in range(24) if h != 5}
    asked = []

    def fetch(url):
        asked.append(url)
        hour = int(url[-7:-5])
        return served.get(hour)

    monkeypatch.setattr(fetcher, "fetch_hour", fetch)
    kept = fetcher.fetch_day(date(2026, 5, 14), {"KAAA": (35.0, -79.0), "KBBB": (30.0, -90.0)}, tmp_path, workers=2)
    assert kept == {"KAAA": 23, "KBBB": 0} and len(asked) == 24
    assert asked[0].endswith("/2026/05/14/point/acars/netcdf/20260514_0000.gz")
    with (tmp_path / "KAAA" / "20260514.csv").open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == fetcher.COLUMNS and len(rows) == 24
    assert [int(r[0]) for r in rows[1:]] == sorted(int(r[0]) for r in rows[1:])
    provenance = json.loads((tmp_path / "KAAA" / "20260514.provenance.json").read_text(encoding="utf-8"))
    assert provenance["missing_hours"] == [5] and provenance["rows"] == 23 and len(provenance["hours"]) == 24
    assert provenance["hours"][0]["sha256"] is not None and provenance["hours"][5]["sha256"] is None
    assert (tmp_path / "KBBB" / "20260514.csv").exists()


def test_the_reference_point_is_the_harvests():
    assert fetcher.reference_point("KRDU") == pytest.approx((35.878659, -78.7873))


def test_a_day_with_no_hour_in_the_archive_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(fetcher, "fetch_hour", lambda url: None)
    with pytest.raises(ValueError, match="none of the 24 hours"):
        fetcher.fetch_day(date(2026, 5, 14), {"KAAA": (35.0, -79.0)}, tmp_path, workers=2)
    assert not (tmp_path / "KAAA").exists()


def test_a_day_already_written_for_an_airport_is_fetched_only_for_the_others(tmp_path, monkeypatch):
    for airport in ("KRDU", "KSJC"):
        manifest = tmp_path / "harvest" / airport / "tracks" / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"records": [{"flight_key": "A_not_landing_abc123_20260514T120000Z"}]}),
                            encoding="utf-8")
    written = tmp_path / "out" / "KRDU" / "20260514.provenance.json"
    written.parent.mkdir(parents=True)
    written.write_text("{}", encoding="utf-8")
    calls = []
    monkeypatch.setattr(fetcher, "fetch_day", lambda day, airports, out, workers: calls.append((day, set(airports)))
                        or {a: 0 for a in airports})
    fetcher.main(["--airport", "KRDU", "KSJC", "--harvest-root", str(tmp_path / "harvest"),
                  "--out", str(tmp_path / "out")])
    assert calls == [(date(2026, 5, 13), {"KRDU", "KSJC"}), (date(2026, 5, 14), {"KSJC"}),
                     (date(2026, 5, 15), {"KRDU", "KSJC"})] and written.read_text(encoding="utf-8") == "{}"
