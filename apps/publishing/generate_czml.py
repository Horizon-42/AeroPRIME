"""
generate_czml.py
================
Generates CZML trajectory files from 4D flight data produced by the
scheduling algorithm.

This script is the bridge between your Python optimisation code and the
CesiumJS frontend.  The frontend loads trajectories.czml as-is —
you never need to touch the React code to update the visualisation.

Usage:
  python generate_czml.py --input my_flights.json
  python generate_czml.py --input my_flights.json --output custom.czml

Input JSON format (when using --input):
  [
    { "id": "UAL123", "callsign": "United 123", "type": "B738",
      "waypoints": [[0, -119.38, 49.95, 4500], [120, -119.40, 49.90, 3800]] }
  ]
  Each waypoint is [offset_seconds, longitude, latitude, altitude_metres].

📖 Tutorial: see docs/02-czml-generation.md
"""

import json
import math
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TextIO

from airport_data.data_layout import airport_data_path
from trajectory_data_process.identity import flight_key

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_AIRPORT = "KRDU"

# Colour palette for trail polylines (RGBA 0-255)
TRAIL_COLORS = [
    (255, 140,   0, 200),   # orange
    (  0, 191, 255, 200),   # deep sky blue
    (124, 252,   0, 200),   # lawn green
    (255,  20, 147, 200),   # deep pink
    (138,  43, 226, 200),   # blue violet
]

# An inferred threshold crossing is not another measured path: it must remain identifiable
# when the frontend repaints the measured path white (comparison reference), green, red, or
# grey (observed evaluation). A translucent ice-blue volume is therefore attached to the SAME
# entity. The observed frontend may tint that independent material with the entity's verdict,
# while its volume geometry still preserves the measured-vs-inferred distinction.
EXTRAPOLATED_COLOR = (105, 205, 255, 105)
EXTRAPOLATED_OUTLINE_COLOR = (175, 230, 255, 190)
_EXTRAPOLATED_RADIUS_M = 3.0
_TRAIL_TIME_S = 300.0


def default_output_path(airport_code: str) -> Path:
    return airport_data_path(airport_code, "trajectories.czml")


# ── CZML packet builders ──────────────────────────────────────────────────────

def build_document_packet(
    start_dt: datetime,
    end_dt: datetime,
    multiplier: int = 60,
) -> dict[str, Any]:
    """
    Build the mandatory CZML "document" packet (always the first element).

    The document packet defines the simulation clock:
      - interval:    the full time range (start/end as ISO 8601)
      - currentTime: where playback begins (usually == start)
      - multiplier:  1 real second = `multiplier` simulation seconds
      - range:       LOOP_STOP = pause at end (vs CLAMPED = hold last value)
    """
    def iso(dt: datetime) -> str:
        """Convert datetime to ISO 8601 UTC string with Z suffix."""
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "id": "document",
        "name": "AeroViz-4D Trajectories",
        "version": "1.0",
        "clock": {
            "interval":    f"{iso(start_dt)}/{iso(end_dt)}",
            "currentTime": iso(start_dt),
            "multiplier":  multiplier,
            "range":       "LOOP_STOP",
            "step":        "SYSTEM_CLOCK_MULTIPLIER",
        },
    }


def build_position_property(
    epoch_dt: datetime,
    waypoints: list[tuple[float, float, float, float]],
) -> dict[str, Any]:
    """
    Build the CZML `position` property for one aircraft.

    Parameters
    ----------
    epoch_dt : datetime
        The reference epoch.  All time offsets in `waypoints` are SECONDS
        relative to this moment.

    waypoints : list of (offset_sec, lon, lat, alt_m)
        Sorted ascending by offset_sec.

    Returns
    -------
    A dict with key "cartographicDegrees" containing the flat array:
      [t0, lon0, lat0, alt0,  t1, lon1, lat1, alt1, ...]

    CZML interprets this with linear interpolation between samples to
    preserve the sampled geometry without polynomial overshoot.
    The `epoch` key is the ISO string of epoch_dt.
    """
    flat: list[float] = []
    for offset_sec, lon, lat, alt_m in waypoints:
        flat.extend([offset_sec, lon, lat, alt_m])

    return {
        "epoch": epoch_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cartographicDegrees": flat,
        "interpolationAlgorithm": "LINEAR",
        "forwardExtrapolationType": "HOLD",
    }


def build_extrapolated_tail_property(
    epoch_dt: datetime,
    waypoints: list[tuple[float, float, float, float]],
) -> dict[str, Any] | None:
    """A translucent 3-D overlay for the fitted, non-measured approach extension.

    ``polylineVolume`` is deliberate. It lets the observed-verdict hook tint this extension
    independently of the measured ``path`` while the distinct volume geometry continues to
    mark it as inferred. Keeping the overlay on the original entity also avoids a synthetic
    second "flight" in the loader, table, sampling, and comparison reference lookup.
    """
    if len(waypoints) < 2:
        return None

    positions: list[float] = []
    for _offset, lon, lat, alt_m in waypoints:
        positions.extend([lon, lat, alt_m])

    start_offset = float(waypoints[0][0])
    end_offset = float(waypoints[-1][0]) + _TRAIL_TIME_S

    def iso_at(offset_s: float) -> str:
        return (epoch_dt + timedelta(seconds=offset_s)).astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

    r = _EXTRAPOLATED_RADIUS_M
    d = r / math.sqrt(2.0)
    return {
        "show": [{"interval": f"{iso_at(start_offset)}/{iso_at(end_offset)}", "boolean": True}],
        "positions": {"cartographicDegrees": positions},
        "shape": {
            "cartesian2": [r, 0.0, d, d, 0.0, r, -d, d, -r, 0.0, -d, -d, 0.0, -r, d, -d]
        },
        "cornerType": "ROUNDED",
        "fill": True,
        "material": {
            "solidColor": {"color": {"rgba": list(EXTRAPOLATED_COLOR)}}
        },
        "outline": True,
        "outlineColor": {"rgba": list(EXTRAPOLATED_OUTLINE_COLOR)},
        "outlineWidth": 1,
    }


def build_flight_packet(
    flight_id: str,
    callsign: str,
    aircraft_type: str,
    waypoints: list[tuple[float, float, float, float]],
    epoch_dt: datetime,
    color_rgba: tuple[int, int, int, int],
    *,
    extrapolated_waypoints: list[tuple[float, float, float, float]] | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a complete CZML entity packet for one aircraft.

    Parameters
    ----------
    flight_id     : unique entity id — the flight_key ``id_runway_icao24_landingTime``
                    (e.g. "UAL123_05R_a1b2c3_20260618T213736Z"); bare callsigns repeat
                    and Cesium merges same-id packets
    callsign      : human-readable name, e.g. "United 123"
    aircraft_type : ICAO type code, e.g. "B738"
    waypoints     : list of (offset_sec, lon, lat, alt_m)
    epoch_dt      : simulation start time (all offsets relative to this)
    color_rgba    : (R, G, B, A) each 0–255 for the trail polyline
    """
    packet: dict[str, Any] = {
        "id": flight_id,
        "name": callsign,
        "description": f"<b>{callsign}</b><br/>Type: {aircraft_type}",
        "model": {
            "gltf": "/models/aircraft.glb",
            "scale": 3.0,
            "minimumPixelSize": 32,
            "maximumScale": 20000,
            "runAnimations": True,
        },
        "position": build_position_property(epoch_dt, waypoints),
        "path": {
            "show": True,
            "leadTime": 0,
            "trailTime": 300,
            "width": 2,
            "material": {
                "solidColor": {
                    "color": {"rgba": list(color_rgba)}
                }
            },
        },
        "label": {
            "text": callsign,
            "font": "12px sans-serif",
            "fillColor": {"rgba": [255, 255, 255, 255]},
            "outlineColor": {"rgba": [0, 0, 0, 255]},
            "outlineWidth": 2,
            "style": "FILL_AND_OUTLINE",
            "verticalOrigin": "BOTTOM",
            "pixelOffset": {"cartesian2": [0, -30]},
        },
    }
    extrapolated_tail = build_extrapolated_tail_property(
        epoch_dt, extrapolated_waypoints or []
    )
    if extrapolated_tail is not None:
        packet["polylineVolume"] = extrapolated_tail
    if properties:
        packet["properties"] = properties
    return packet


# ── Top-level assembler ───────────────────────────────────────────────────────

def build_czml(
    flights: list[dict[str, Any]],
    start_dt: datetime,
    multiplier: int = 60,
) -> list[dict[str, Any]]:
    """
    Assemble a complete CZML document from a list of flight dicts.

    Each dict in `flights` must have:
      id        : str
      callsign  : str
      type      : str
      waypoints : list of [offset_sec, lon, lat, alt_m]

    The entity id is ``flight_key(flight)`` (``id_runway_icao24_landingTime``), NOT the
    bare ``id``: ``id`` is the callsign and repeats across days, and Cesium silently
    merges same-id packets into one entity — two namesake flights' position samples
    interleaved into one garbled track. The callsign stays the display name/label.
    Duplicate keys (inputs missing the icao24/landing-time discriminators) are an input
    error and raise rather than render corrupted.

    Returns a CZML array: [document_packet, entity_packet, entity_packet, ...]
    """
    max_offset = max(
        (
            float(wp[0])
            for flight in flights
            for key in ("waypoints", "extrapolated_waypoints")
            for wp in flight.get(key, [])
        ),
        default=0.0,
    )
    end_dt = start_dt + timedelta(seconds=max_offset)
    doc = build_document_packet(start_dt, end_dt, multiplier)

    entity_packets: list[dict[str, Any]] = []
    entity_ids: dict[str, dict[str, Any]] = {}
    for i, flight in enumerate(flights):
        entity_id = flight_key(flight, i)
        if entity_id in entity_ids:
            raise ValueError(
                f"duplicate flight identity {entity_id!r}: "
                f"{entity_ids[entity_id].get('icao24')}@{entity_ids[entity_id].get('landing_time_utc')} vs "
                f"{flight.get('icao24')}@{flight.get('landing_time_utc')} — Cesium would merge both "
                "flights into one entity; the input lacks a per-flight discriminator"
            )
        entity_ids[entity_id] = flight
        color = TRAIL_COLORS[i % len(TRAIL_COLORS)]
        packet = build_flight_packet(
            entity_id,
            str(flight["callsign"]),
            str(flight["type"]),
            [tuple(wp) for wp in flight["waypoints"]],
            start_dt,
            color,
            extrapolated_waypoints=[
                tuple(wp) for wp in flight.get("extrapolated_waypoints", [])
            ],
            properties={"runway": flight["runway"]} if flight.get("runway") else None,
        )
        entity_packets.append(packet)

    return [doc, *entity_packets]


def _max_offset(flights: Iterable[dict[str, Any]]) -> float:
    return max(
        (
            float(wp[0])
            for flight in flights
            for key in ("waypoints", "extrapolated_waypoints")
            for wp in flight.get(key, [])
        ),
        default=0.0,
    )


def _jsonl_flights(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected one flight object")
            yield value


def write_czml_stream(
    output: TextIO,
    flights_factory: Callable[[], Iterable[dict[str, Any]]],
    *,
    start_dt: datetime,
    max_offset: float,
    multiplier: int = 60,
) -> int:
    """Write CZML one entity at a time without holding the document in memory."""
    document = build_document_packet(
        start_dt, start_dt + timedelta(seconds=max_offset), multiplier
    )
    output.write("[")
    json.dump(document, output, ensure_ascii=False, separators=(",", ":"))

    seen: dict[str, tuple[Any, Any]] = {}
    count = 0
    for index, flight in enumerate(flights_factory()):
        entity_id = flight_key(flight, index)
        identity = (flight.get("icao24"), flight.get("landing_time_utc"))
        if entity_id in seen:
            raise ValueError(
                f"duplicate flight identity {entity_id!r}: {seen[entity_id]} vs "
                f"{identity} — Cesium would merge both flights"
            )
        seen[entity_id] = identity
        packet = build_flight_packet(
            entity_id,
            str(flight["callsign"]),
            str(flight["type"]),
            [tuple(wp) for wp in flight["waypoints"]],
            start_dt,
            TRAIL_COLORS[index % len(TRAIL_COLORS)],
            extrapolated_waypoints=[
                tuple(wp) for wp in flight.get("extrapolated_waypoints", [])
            ],
            properties={"runway": flight["runway"]} if flight.get("runway") else None,
        )
        output.write(",")
        json.dump(packet, output, ensure_ascii=False, separators=(",", ":"))
        count += 1
    output.write("]\n")
    return count


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate CZML trajectory file")
    parser.add_argument("--airport", default=DEFAULT_AIRPORT, help="Airport ICAO for default output path")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--input",
        help="CZML-input JSON array with flight data",
    )
    inputs.add_argument(
        "--input-jsonl",
        help="streaming input with one flight object per line",
    )
    parser.add_argument("--output", default=None, help="Output CZML path")
    parser.add_argument("--multiplier", type=int, default=60, help="Clock speed multiplier")
    parser.add_argument(
        "--max-offset",
        type=float,
        default=None,
        help="known maximum waypoint offset in seconds (avoids a first JSONL scan)",
    )
    args = parser.parse_args()

    input_path = Path(args.input or args.input_jsonl)
    if not input_path.exists():
        print(f"✗ Input file not found: {input_path}")
        print("  Run data_pipe/trajectory_data_process/download_landings.py first, or pass an existing flight array.")
        raise SystemExit(1)

    start_dt = datetime(2026, 4, 1, 8, 0, 0, tzinfo=timezone.utc)
    output_path = Path(args.output) if args.output else default_output_path(args.airport)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.max_offset is not None and args.max_offset < 0:
        parser.error("--max-offset must be non-negative")
    if args.input_jsonl:
        max_offset = (
            args.max_offset
            if args.max_offset is not None
            else _max_offset(_jsonl_flights(input_path))
        )
        factory = lambda: _jsonl_flights(input_path)
    else:
        with input_path.open(encoding="utf-8") as source:
            flights = json.load(source)
        max_offset = _max_offset(flights)
        factory = lambda: iter(flights)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            flight_count = write_czml_stream(
                output,
                factory,
                start_dt=start_dt,
                max_offset=max_offset,
                multiplier=args.multiplier,
            )
        temporary_path.replace(output_path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    print(f"✓ Generated CZML for {flight_count} flight(s)")
    print(f"  Input:  {input_path}")
    print(f"  Output: {output_path}")


if __name__ == "__main__":
    main()
