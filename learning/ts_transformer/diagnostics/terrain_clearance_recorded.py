"""T0, recorded part, of the terrain mask plan (notes/flow_and_terrain_mask.zh.md
§2.6): how close the recorded arrivals of the train days come to the terrain and the obstacles, under three floors.

READ. Each airport's arrivals (`arrivals/manifest.json`, the roster) on the train days of the committed day split; each
track with the read-time altitude repair (`harvest.altitude_filter.filtered_track`), sliced to its arrival, its height
turned to MSL by its runway's HAE − MSL offset (the constant `datum.flight_to_msl` subtracts); only the points more than
`FAR_M` from the threshold (inside, the final's own floors bind). KAUS is the held-out test airport and is not read.

FLOORS, from `data/airports/<ICAO>/terrain-floor/` (`fetch_terrain_floor.sh`): the DEM at the point ("terrain"); the
highest DEM cell or obstacle top within 0.5 NM ("b0.5"); within 3 NM ("b3", the MVA buffer). The 3 NM floor is
computed on 4 × 4 blocks of cells with the disk grown by one block: never lower than the exact one (stated).

WRITES ``--out``/clearance.json: per airport, the share (%) of flights whose lowest clearance is under 0, 100 m, 500 ft
and 1000 ft for each floor, the lowest clearance, and the five flights lowest over the terrain.

    ./py -m ts_transformer.diagnostics.terrain_clearance_recorded --out <a new directory>
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from geokit import FT_M, METRES_PER_DEG_LAT, NM_M, metres_per_deg_lon
from scipy.ndimage import maximum_filter

from data_roots import HARVEST_ROOT, STATIC_AIRPORTS_ROOT, arrival_manifest_path
from scenes.day_split import landing_day, pinned_day_split
from trajectory_data_process.harvest.altitude_filter import filtered_track

AIRPORTS = ("KMSY", "KRDU", "KSJC", "KSMF", "KSTL")
#: Points nearer the threshold than this are not read.
FAR_M = 10_000.0
#: The buffers of the floors "b0.5" and "b3", NM.
BUFFERS_NM = (0.5, 3.0)
#: The clearances counted under, m.
THRESHOLDS_M = (0.0, 100.0, 500 * FT_M, 1000 * FT_M)
#: The block of the 3 NM floor (cells a side).
BLOCK = 4


def read_dem(airport: str, scratch: Path) -> tuple[np.ndarray, list[float]]:
    """The airport's DEM (m, NaN for no data) and its geotransform, by GDAL's command-line tools."""
    tif = STATIC_AIRPORTS_ROOT / airport / "terrain-floor" / "dem_1as_r35km.tif"
    raw = scratch / f"{airport}.bin"
    subprocess.run(["gdal_translate", "-q", "-of", "ENVI", str(tif), str(raw)], check=True)
    info = json.loads(subprocess.run(["gdalinfo", "-json", str(tif)], capture_output=True, text=True, check=True).stdout)
    width, height = info["size"]
    heights = np.fromfile(raw, "<f4").reshape(height, width).astype(np.float64)
    heights[heights < -1000.0] = np.nan
    return heights, info["geoTransform"]


def tops(airport: str, heights: np.ndarray, gt: list[float]) -> np.ndarray:
    """The DEM with each obstacle's top (m MSL) in its cell where higher; no data as -inf."""
    out = np.where(np.isnan(heights), -np.inf, heights)
    path = STATIC_AIRPORTS_ROOT / airport / "terrain-floor" / "obstacles_r35km.geojson"
    for feature in json.loads(path.read_text())["features"]:
        lon, lat, amsl = feature["geometry"]["coordinates"]
        i, j = int((lat - gt[3]) / gt[5]), int((lon - gt[0]) / gt[1])
        if 0 <= i < out.shape[0] and 0 <= j < out.shape[1]:
            out[i, j] = max(out[i, j], amsl)
    return out


def disk(radius_m: float, dy: float, dx: float) -> np.ndarray:
    ry, rx = int(math.ceil(radius_m / dy)), int(math.ceil(radius_m / dx))
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    return (yy * dy) ** 2 + (xx * dx) ** 2 <= radius_m ** 2


def buffered(top: np.ndarray, radius_m: float, dy: float, dx: float, block: int = 1) -> np.ndarray:
    """The highest top within ``radius_m`` of each cell; with ``block`` > 1 on blocks, the disk grown by one block."""
    if block == 1:
        return maximum_filter(top, footprint=disk(radius_m, dy, dx), mode="constant", cval=-np.inf)
    h, w = top.shape
    H, W = -(-h // block), -(-w // block)
    pad = np.full((H * block, W * block), -np.inf)
    pad[:h, :w] = top
    blocks = pad.reshape(H, block, W, block).max(axis=(1, 3))
    grown = radius_m + block * max(dy, dx)
    coarse = maximum_filter(blocks, footprint=disk(grown, dy * block, dx * block), mode="constant", cval=-np.inf)
    return np.repeat(np.repeat(coarse, block, 0), block, 1)[:h, :w]


def sample(grid: np.ndarray, gt: list[float], lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """The grid's cell under each point; NaN outside it or where it holds no data."""
    i = np.floor((lat - gt[3]) / gt[5]).astype(int)
    j = np.floor((lon - gt[0]) / gt[1]).astype(int)
    inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    out = np.full(lon.shape, np.nan)
    out[inside] = grid[i[inside], j[inside]]
    out[~np.isfinite(out)] = np.nan
    return out


def airport_clearance(airport: str, train: set[str], scratch: Path) -> dict:
    manifest = json.loads(arrival_manifest_path(airport).read_text())
    reference = json.loads((STATIC_AIRPORTS_ROOT / airport / "airport.json").read_text())
    heights, gt = read_dem(airport, scratch)
    dy = abs(gt[5]) * METRES_PER_DEG_LAT
    dx = gt[1] * metres_per_deg_lon(reference["lat"])
    top = tops(airport, heights, gt)
    floors = {"terrain": np.where(np.isfinite(heights), heights, -np.inf),
              "b0.5": buffered(top, BUFFERS_NM[0] * NM_M, dy, dx),
              "b3": buffered(top, BUFFERS_NM[1] * NM_M, dy, dx, block=BLOCK)}
    lowest = {name: [] for name in floors}
    worst = []
    covered = points = 0
    for record in manifest["records"]:
        if landing_day(record["landing_time_utc"]) not in train:
            continue
        track = filtered_track(json.loads((HARVEST_ROOT / airport / "tracks" / record["source_file"]).read_text()))
        rows = np.array(track["samples"], dtype=float)[record["first_sample_index"]: record["last_sample_index"] + 1]
        target = manifest["runway_targets"][record["runway"]]
        lon, lat = rows[:, 1], rows[:, 2]
        msl = rows[:, 3] - target["hae_minus_msl_m"]
        far = np.hypot((lon - target["lon"]) * metres_per_deg_lon(target["lat"]),
                       (lat - target["lat"]) * METRES_PER_DEG_LAT) > FAR_M
        if not far.any():
            continue
        lon, lat, msl = lon[far], lat[far], msl[far]
        clear = {name: msl - sample(grid, gt, lon, lat) for name, grid in floors.items()}
        points += len(msl)
        covered += int(np.isfinite(clear["terrain"]).sum())
        if not np.isfinite(clear["terrain"]).any():
            continue
        for name in floors:
            lowest[name].append(float(np.nanmin(clear[name])))
        k = int(np.nanargmin(clear["terrain"]))
        worst.append({"clearance_m": round(float(clear["terrain"][k]), 1), "flight_key": record["flight_key"],
                      "lon": round(float(lon[k]), 4), "lat": round(float(lat[k]), 4),
                      "msl_m": round(float(msl[k])), "terrain_m": round(float(msl[k] - clear["terrain"][k]))})
    out = {"flights": len(lowest["terrain"]), "dem_coverage_share": round(covered / points, 4), "floors": {}}
    for name, values in lowest.items():
        v = np.array(values)
        out["floors"][name] = {f"under_{t:.1f}m_pct": round(float((v < t).mean()) * 100, 3) for t in THRESHOLDS_M}
        out["floors"][name]["lowest_m"] = round(float(v.min()), 1)
    out["lowest_over_terrain"] = sorted(worst, key=lambda w: w["clearance_m"])[:5]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    train = set(pinned_day_split().days["train"])
    result = {"far_m": FAR_M, "buffers_nm": list(BUFFERS_NM), "airports": {}}
    with tempfile.TemporaryDirectory() as scratch:
        for airport in AIRPORTS:
            result["airports"][airport] = airport_clearance(airport, train, Path(scratch))
            print(airport, json.dumps(result["airports"][airport]["floors"]), flush=True)
    (args.out / "clearance.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
