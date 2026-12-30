"""Builds each airport's terrain grid (`vocabulary.terrain`, whose module docstring defines it and its two layers)
from ``data/airports/<ICAO>/terrain-floor/`` (the DEM and obstacles `learning/ts_transformer/diagnostics/
fetch_terrain_floor.sh` downloaded) and writes it there (``floor_grid.npz``, ``floor_grid.json``).

HOW. The DEM (1 arc-second, read with GDAL's command-line tools) with each obstacle's top in its pixel where higher; the
highest value within the radius r of each pixel (a disk in metres, as horizontal 1-D maxima over the disk's rows); each
cell's value that of the pixel under its centre (+ m for the floor). r = b + the cell's half diagonal
(`terrain.reach_m`; b = 0 for the ground) + twice the pixel's half diagonal (the pixel's centre is up to that far from
the cell's, and an obstacle up to that far from its pixel's): a layer is never lower than the highest point within b of
any point of the cell. A pixel's width east is
taken at the raster's northern edge (the narrowest), so the disk is never narrower than r. A grid whose disks leave the
raster is refused by name (the disk would read part of itself). The airport's reference is its ``airport.json``'s; the grid is
refused at reading unless it is the reference of the masks' airport geometry.

    ./py -m airport_data.terrain_floor_grid --airports KMSY KRDU KSJC KSMF KSTL KAUS
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference
from data_roots import STATIC_AIRPORTS_ROOT
from geokit import METRES_PER_DEG_LAT, NM_M, metres_per_deg_lon
from vocabulary import terrain


def read_dem(tif: Path, scratch: Path) -> tuple[np.ndarray, list[float]]:
    """The DEM (m; −inf where it holds no data) and its geotransform."""
    raw = scratch / "dem.bin"
    subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-ot", "Float32", str(tif), str(raw)], check=True)
    info = json.loads(subprocess.run(["gdalinfo", "-json", str(tif)], capture_output=True, text=True, check=True).stdout)
    width, height = info["size"]
    heights = np.fromfile(raw, "<f4").reshape(height, width).astype(np.float64)
    heights[~(heights > -1000.0)] = -np.inf
    return heights, info["geoTransform"]


def with_obstacles(heights: np.ndarray, gt: list[float], geojson: Path) -> np.ndarray:
    """``heights`` with each obstacle's top (m MSL) in its pixel where higher; an obstacle off the raster is left out
    (the raster covers the grid)."""
    out = heights.copy()
    for feature in json.loads(geojson.read_text(encoding="utf-8"))["features"]:
        lon, lat, top = feature["geometry"]["coordinates"]
        i, j = int(math.floor((lat - gt[3]) / gt[5])), int(math.floor((lon - gt[0]) / gt[1]))
        if 0 <= i < out.shape[0] and 0 <= j < out.shape[1]:
            out[i, j] = max(out[i, j], top)
    return out


def disk_max(top: np.ndarray, radius_m: float, dy_m: float, dx_m: float) -> np.ndarray:
    """The highest value within ``radius_m`` of each pixel (pixel centres; −inf off the raster)."""
    rows = int(math.ceil(radius_m / dy_m))
    out = np.full(top.shape, -np.inf)
    for k in range(-rows, rows + 1):
        if abs(k) * dy_m > radius_m:
            continue
        half = math.sqrt(radius_m ** 2 - (k * dy_m) ** 2)
        across = maximum_filter1d(top, size=2 * int(math.floor(half / dx_m)) + 1, axis=1, mode="constant",
                                  cval=-np.inf)
        if k >= 0:
            out[:top.shape[0] - k] = np.maximum(out[:top.shape[0] - k], across[k:])
        else:
            out[-k:] = np.maximum(out[-k:], across[:k])
    return out


def build(code: str, scratch: Path) -> terrain.TerrainGrid:
    directory = STATIC_AIRPORTS_ROOT / code / "terrain-floor"
    reference = json.loads((STATIC_AIRPORTS_ROOT / code / "airport.json").read_text(encoding="utf-8"))
    heights, gt = read_dem(directory / terrain.SOURCES[0], scratch)
    top = with_obstacles(heights, gt, directory / terrain.SOURCES[1])
    dy = abs(gt[5]) * METRES_PER_DEG_LAT
    dx = gt[1] * metres_per_deg_lon(gt[3])                      # the northern edge: the narrowest pixel
    pixel = math.hypot(dy, gt[1] * metres_per_deg_lon(gt[3] + gt[5] * top.shape[0]))   # twice the half diagonal
    radii = {"floor_msl": terrain.reach_m(terrain.BUFFER_NM * NM_M) + pixel, "top_msl": terrain.reach_m(0.0) + pixel}
    frame = AirportENUFrame.for_airport(AirportReference(code=code, lat=reference["lat"], lon=reference["lon"],
                                                         elevation_msl_m=0.0))
    north, south = gt[3], gt[3] + gt[5] * top.shape[0]
    west, east = gt[0], gt[0] + gt[1] * top.shape[1]
    corners_e, corners_n = frame.horizontal_from_latlon(np.array([north, north, south, south]),
                                                        np.array([west, east, west, east]))
    reach = terrain.RADIUS_M + max(radii.values())
    if not (max(corners_e[[0, 2]]) <= -reach and min(corners_e[[1, 3]]) >= reach
            and max(corners_n[[2, 3]]) <= -reach and min(corners_n[[0, 1]]) >= reach):
        raise ValueError(f"{code}: the sources cover the chart's e {corners_e.round()} n {corners_n.round()} m, the grid's "
                         f"disks reach ±{reach:.0f} m: fetch a wider raster or narrow the grid")
    centres = terrain.cell_centres()
    east, north = np.meshgrid(centres, centres)
    lat, lon = frame.latlon_from_horizontal(east, north)
    i = np.floor((lat - gt[3]) / gt[5]).astype(np.int64)
    j = np.floor((lon - gt[0]) / gt[1]).astype(np.int64)
    inside = (i >= 0) & (i < top.shape[0]) & (j >= 0) & (j < top.shape[1])
    margins = {"floor_msl": terrain.MARGIN_M, "top_msl": 0.0}
    layers = {}
    for name, radius in radii.items():
        highest = disk_max(top, radius, dy, dx)
        layers[name] = np.full(east.shape, -np.inf)
        layers[name][inside] = highest[i[inside], j[inside]] + margins[name]
    corner = float(centres[0] - terrain.CELL_M / 2.0)
    return terrain.TerrainGrid(code, reference["lat"], reference["lon"], corner, corner, **layers)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--airports", nargs="+", required=True)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as scratch:
        for code in args.airports:
            grid = build(code, Path(scratch))
            terrain.write_grid(STATIC_AIRPORTS_ROOT / code / "terrain-floor", grid)
            finite = {name: getattr(grid, name)[np.isfinite(getattr(grid, name))] for name in terrain.LAYERS}
            print(f"{code}: {grid.floor_msl.shape}, cells with data {finite['top_msl'].size / grid.top_msl.size:.1%}, "
                  + ", ".join(f"{name} {v.min():.0f}–{v.max():.0f} m MSL" for name, v in finite.items()), flush=True)


if __name__ == "__main__":
    main()
