"""The TNM products API client and the airport/bbox helpers of the two USGS downloaders
(`tnm_elevation_downloader`, `usgs_lidar_downloader`): one copy (architecture review 4.7; the two had drifted, and the
lidar copy chose an airport's code from a set, in no fixed order)."""

from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TNM_PRODUCTS_URL = "https://tnmaccess.nationalmap.gov/api/v1/products"
SAFE_COMPONENT_RE = re.compile(r"[^0-9A-Za-z._-]+")
#: The HTTP codes a request is tried again on; any other HTTP error ends it.
RETRIED_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class Airport:
    code: str
    name: str
    latitude: float
    longitude: float


def normalize_codes(raw_codes: Iterable[str]) -> list[str]:
    """The airport codes of the arguments (each may hold several, comma-separated), upper case, first occurrence kept."""
    codes: list[str] = []
    seen: set[str] = set()
    for item in raw_codes:
        for part in item.split(","):
            code = part.strip().upper()
            if code and code not in seen:
                codes.append(code)
                seen.add(code)
    return codes


def safe_path_component(value: str) -> str:
    cleaned = SAFE_COMPONENT_RE.sub("_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "unknown"


def bbox_center(bbox: list[float]) -> tuple[float, float]:
    """The (lat, lon) centre of a ``[min_lon, min_lat, max_lon, max_lat]`` box."""
    return ((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2)


def load_airports(csv_path: Path, codes: list[str]) -> list[Airport]:
    """The airports of ``codes`` in an OurAirports CSV, matched on any of its code columns, in the order of ``codes``
    (one entry per airport); a row with no ``ident`` takes the first matched code in sorted order. A code not found is
    refused."""
    if not codes:
        return []
    if not csv_path.exists():
        raise ValueError(f"Airport CSV not found: {csv_path}")

    wanted = set(codes)
    matched: dict[str, Airport] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            aliases = {
                (row.get("ident") or "").upper(),
                (row.get("icao_code") or "").upper(),
                (row.get("gps_code") or "").upper(),
                (row.get("local_code") or "").upper(),
                (row.get("iata_code") or "").upper(),
            }
            hits = wanted.intersection(alias for alias in aliases if alias)
            if not hits:
                continue

            lat = row.get("latitude_deg")
            lon = row.get("longitude_deg")
            if not lat or not lon:
                continue

            airport = Airport(
                code=(row.get("ident") or sorted(hits)[0]).upper(),
                name=row.get("name") or "",
                latitude=float(lat),
                longitude=float(lon),
            )
            for hit in hits:
                matched[hit] = airport

    missing = [code for code in codes if code not in matched]
    if missing:
        raise ValueError(f"Airport code(s) not found in {csv_path}: {', '.join(missing)}")

    airports: list[Airport] = []
    seen_airports: set[str] = set()
    for code in codes:
        airport = matched[code]
        key = f"{airport.code}:{airport.latitude}:{airport.longitude}"
        if key not in seen_airports:
            airports.append(airport)
            seen_airports.add(key)
    return airports


def tnm_payload_error(data: dict[str, Any]) -> str:
    """The error a TNM answer reports in its body (an HTTP 200 can carry one), or "" for none."""
    if data.get("error"):
        return str(data["error"])
    if data.get("errors"):
        return str(data["errors"])
    if data.get("message") and "items" not in data and "total" not in data:
        return str(data["message"])
    return ""


def http_json(url: str, params: dict[str, Any], *, timeout: int, retries: int, user_agent: str) -> dict[str, Any]:
    """GET ``url`` with ``params`` (None values left out) and return its JSON, tried up to ``retries`` times: again on
    a network error, a body that is not JSON or reports an error, or an HTTP code in `RETRIED_HTTP_CODES` (waiting
    2^attempt s, at most 10 s); any other HTTP error, or the last failure, is raised."""
    query = urlencode({key: value for key, value in params.items() if value is not None})
    req = Request(f"{url}?{query}", method="GET")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", user_agent)

    last_error = ""
    for attempt in range(1, max(1, retries) + 1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
            data = json.loads(body)
            payload_error = tnm_payload_error(data)
            if payload_error:
                raise RuntimeError(f"TNM error: {payload_error}")
            return data
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            last_error = f"TNM HTTP {exc.code}: {detail}"
            if exc.code not in RETRIED_HTTP_CODES:
                raise RuntimeError(last_error) from exc
        except json.JSONDecodeError as exc:
            last_error = f"TNM returned invalid JSON: {exc.doc[:500]}"
        except (URLError, RuntimeError) as exc:
            last_error = str(exc)
        if attempt < max(1, retries):
            time.sleep(min(2**attempt, 10))

    raise RuntimeError(last_error or "TNM request failed")
