"""Fetch the MADIS aircraft wind reports near each airport, for every day its harvests hold.

The MADIS public archive holds one gzip netCDF of every ACARS/AMDAR report an hour, for the whole country (anonymous;
about 40 MB a day). Each hour is fetched once and the reports near every airport asked for are kept: within
``RADIUS_M`` of the airport reference point (`runway_thresholds.json`'s, the centre of the 25 km arrival slice), below
``CEILING_M`` pressure altitude, with a wind value present (not the fill value, not out of range). The kept values are
the file's own (no conversion, no QC filter: the flags are kept beside them); the hourly source files are not kept.

    ./py -m trajectory_data_process.madis.fetch_madis_acars --airport KRDU KSJC
    ./py -m trajectory_data_process.madis.fetch_madis_acars --airport KAUS \\
        --harvest-root data/harvest-heldout data/harvest-heldout-winter

The days: every UTC day named by a record of the airport's ``tracks/manifest.json`` in any harvest root given (each
record's key ends in its UTC time), and the day before and the day after each (`days_with_neighbours`, the user 2026-12-01: a
flight flown longer than its record, or one entered before 00:00, crosses midnight, and the field must know the wind
there). Test days are fetched as well: these are weather reports, no flight is opened.
Output: ``data/madis/<ICAO>/<YYYYMMDD>.csv`` (``COLUMNS``) and ``<YYYYMMDD>.provenance.json`` (each hour's URL and the
SHA-256 of the bytes served, the hours the archive does not hold, the row count). A day already written is skipped,
never rewritten.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from data_roots import HARVEST_ROOT, HELD_OUT_HARVEST_ROOT, MADIS_ROOT, RUNWAY_THRESHOLDS_CONFIG, tracks_manifest_path
from trajectory_data_process.harvest.approach_minima import RUNWAY_THRESHOLDS_SCHEMA

DEFAULT_OUT = MADIS_ROOT
ARCHIVE_URL = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
SOURCE = "NOAA MADIS public archive, point/acars (ACARS/AMDAR aircraft reports)"
#: Reports kept: within this distance of the airport reference point ...
RADIUS_M = 60_000.0
#: ... and below this pressure altitude: the wind field's top node (`wind.field.HEIGHT_TOP_M`, which mirrors it).
CEILING_M = 6_000.0
#: The archive's variables read, and the names they are kept under.
VARIABLES = {
    "timeObs": "time_utc_s", "latitude": "lat_deg", "longitude": "lon_deg", "altitude": "pressure_altitude_m",
    "windDir": "wind_dir_deg_true", "windSpeed": "wind_speed_mps", "windDirDD": "wind_dir_dd",
    "windSpeedDD": "wind_speed_dd",
}
COLUMNS = tuple(VARIABLES.values())
#: The archive's fill value of the float variables.
FILL = 99999.0
#: The units the archive must state for the values kept (refused otherwise).
UNITS = {"timeObs": "seconds since 1970-1-1 00:00:00", "altitude": "meter (pressure altitude, msl)",
         "windDir": "degree_true", "windSpeed": "meter/sec", "latitude": "degree_N", "longitude": "degree_E"}
#: The mean earth radius of the distance test (a 60 km selection radius; the geodesy of the field is W2's).
EARTH_RADIUS_M = 6_371_008.8
_KEY_TIME = re.compile(r"_(\d{8})T\d{6}Z$")


def reference_point(airport: str, config_file: Path = RUNWAY_THRESHOLDS_CONFIG) -> tuple[float, float]:
    """The airport reference point (lat, lon in degrees) of ``runway_thresholds.json`` (the harvest's)."""
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if config["schema_version"] != RUNWAY_THRESHOLDS_SCHEMA:
        raise ValueError(f"{config_file} is {config['schema_version']}, expected {RUNWAY_THRESHOLDS_SCHEMA}")
    record = config["airports"][airport]
    return float(record["lat"]), float(record["lon"])


def harvest_days(airport: str, roots: list[Path]) -> list[date]:
    """Every UTC day named by a record key of the airport's tracks manifest in ``roots`` (a root without the airport
    adds none; an airport in none of them is refused)."""
    days: set[date] = set()
    found = False
    for root in roots:
        manifest = tracks_manifest_path(airport, root)
        if not manifest.exists():
            continue
        found = True
        for row in json.loads(manifest.read_text(encoding="utf-8"))["records"]:
            match = _KEY_TIME.search(row["flight_key"])
            if match is None:
                raise ValueError(f"{manifest}: record key {row['flight_key']!r} does not end in its UTC time")
            days.add(datetime.strptime(match.group(1), "%Y%m%d").date())
    if not found:
        raise ValueError(f"{airport}: no tracks/manifest.json under {[str(r) for r in roots]}")
    return sorted(days)


def days_with_neighbours(days: list[date]) -> list[date]:
    """The harvest days ``days`` and the day before and the day after each (module docstring)."""
    return sorted({d + timedelta(days=k) for d in days for k in (-1, 0, 1)})


def hour_url(day: date, hour: int) -> str:
    return f"{ARCHIVE_URL}/{day:%Y/%m/%d}/point/acars/netcdf/{day:%Y%m%d}_{hour:02d}00.gz"


def fetch_hour(url: str) -> bytes | None:
    """The bytes served at ``url``; None when the archive does not hold the hour (HTTP 404)."""
    try:
        with urllib.request.urlopen(url, timeout=300) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def read_reports(served: bytes) -> dict[str, np.ndarray]:
    """Every report of one hourly file: the ``VARIABLES`` as arrays (the units checked)."""
    with gzip.open(io.BytesIO(served)) as stream:
        nc = netcdf_file(io.BytesIO(stream.read()), mmap=False)
    try:
        for name, unit in UNITS.items():
            stated = nc.variables[name].units.decode()
            if stated != unit:
                raise ValueError(f"MADIS variable {name}: units {stated!r}, expected {unit!r}")
        return {name: nc.variables[name][:].copy() for name in VARIABLES}
    finally:
        nc.close()


def near(reports: dict[str, np.ndarray], lat_deg: float, lon_deg: float) -> np.ndarray:
    """The reports kept for one airport: a wind value present, below ``CEILING_M``, within ``RADIUS_M`` (great circle
    on the mean sphere)."""
    lat, lon = np.radians(reports["latitude"].astype(float)), np.radians(reports["longitude"].astype(float))
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    a = np.sin((lat - la) / 2) ** 2 + math.cos(la) * np.cos(lat) * np.sin((lon - lo) / 2) ** 2
    distance = 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    # absent: the fill value, or a value out of range (the archive also writes -9999)
    present = ((reports["windSpeed"] >= 0) & (reports["windSpeed"] < FILL) & (reports["windDir"] >= 0)
               & (reports["windDir"] <= 360) & (reports["altitude"] > -1000) & (reports["altitude"] < FILL)
               & (reports["latitude"] < FILL) & (reports["longitude"] < FILL) & (reports["timeObs"] > 0))
    return present & (reports["altitude"] < CEILING_M) & (distance < RADIUS_M)


def rows_of(reports: dict[str, np.ndarray], keep: np.ndarray) -> list[list]:
    """The kept reports as rows of ``COLUMNS``: the time in whole seconds (the archive's), each float as served (the
    shortest text of the file's float32, never rounded), each flag as its character."""
    out = []
    for i in np.flatnonzero(keep):
        row = []
        for name in VARIABLES:
            value = reports[name][i]
            row.append(value.decode() if isinstance(value, bytes) else
                       int(value) if name == "timeObs" else str(value))
        out.append(row)
    return out


def write_day(target: Path, day: date, rows: list[list], hours: list[dict]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: r[0])
    with (target / f"{day:%Y%m%d}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    (target / f"{day:%Y%m%d}.provenance.json").write_text(json.dumps({
        "source": SOURCE, "day_utc": day.isoformat(), "radius_m": RADIUS_M, "ceiling_m": CEILING_M,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": len(rows),
        "columns": list(COLUMNS), "hours": hours,
        "missing_hours": [h["hour"] for h in hours if h["sha256"] is None],
    }, indent=1) + "\n", encoding="utf-8")


def fetch_day(day: date, airports: dict[str, tuple[float, float]], out_root: Path, workers: int) -> dict[str, int]:
    """Fetch the 24 hours of ``day`` once and write each airport's file; the rows kept per airport."""
    urls = [hour_url(day, h) for h in range(24)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        served = list(pool.map(fetch_hour, urls))
    if all(b is None for b in served):     # an outage would otherwise be written as an empty day for good
        raise ValueError(f"{day}: the archive holds none of the 24 hours")
    hours = [{"hour": h, "url": u, "sha256": None if b is None else hashlib.sha256(b).hexdigest()}
             for h, (u, b) in enumerate(zip(urls, served))]
    rows: dict[str, list[list]] = {a: [] for a in airports}
    for blob in served:
        if blob is None:
            continue
        reports = read_reports(blob)
        for airport, (lat, lon) in airports.items():
            rows[airport].extend(rows_of(reports, near(reports, lat, lon)))
    for airport in airports:
        write_day(out_root / airport, day, rows[airport], hours)
    return {a: len(r) for a, r in rows.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--airport", required=True, nargs="+", metavar="ICAO")
    parser.add_argument("--harvest-root", type=Path, nargs="+", default=[HARVEST_ROOT, HELD_OUT_HARVEST_ROOT],
                        help="the harvest roots whose tracks manifests name the days")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=6, help="hours fetched at once")
    args = parser.parse_args(argv)
    wanted: dict[date, dict[str, tuple[float, float]]] = {}
    for airport in args.airport:
        point = reference_point(airport)
        for day in days_with_neighbours(harvest_days(airport, args.harvest_root)):
            if not (args.out / airport / f"{day:%Y%m%d}.provenance.json").exists():   # written once: skipped
                wanted.setdefault(day, {})[airport] = point
    print(f"{len(wanted)} days to fetch for {args.airport}", flush=True)
    for n, day in enumerate(sorted(wanted), 1):
        kept = fetch_day(day, wanted[day], args.out, args.workers)
        print(f"[{n}/{len(wanted)}] {day}: {kept}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
