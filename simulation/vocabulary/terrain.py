"""Each airport's terrain grid (plan `notes/flow_and_terrain_mask.zh.md`
§2.3, the user 2026-11-21): one file, two layers, one lookup. Torch-free.

THE GRID. In the airport frame (east, north from the airport reference, the frame of `vocabulary.airport.AirportGeometry`):
square cells of `CELL_M`, covering `RADIUS_M` each way; each value m MSL, −inf where the sources hold no data. Built once
from ``data/airports/<ICAO>/terrain-floor/`` (USGS 1 arc-second DEM, NAVD88 = MSL; FAA DOF obstacle tops) by
`airport_data.terrain_floor_grid`, written beside its sources (``floor_grid.npz``, ``floor_grid.json``: the numbers
below, the reference, the sources' SHA-256); read here, refused by name unless its numbers are this module's and its
sources' bytes those it was built from. `labeller.artefact.load_candidates` hangs it on each airport's geometry
(`AirportGeometry.terrain`); every reader takes it from there.

THE LAYERS (one builder, one disk maximum, two radii):
- ``top_msl``, the ground: the highest terrain or obstacle top under any point of the cell — the executor's and the
  judge's terrain contact (`executor.ends.terrain_contact`; the user 2026-11-21).
- ``floor_msl``, the floor of procedure mask rule 15 (`masks.terrain`): the highest terrain or obstacle top within
  `BUFFER_NM` of any point of the cell, plus `MARGIN_M`. The plan's numbers: b = 0.5 NM, m = 100 m (no regulation: the
  regulated altitudes have too many exceptions to be a mask).

A point outside the grid has neither (the scene's radius is 30 km; a 60 s run from its edge may leave the grid:
stated, nothing there).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np

from geokit import NM_M

if TYPE_CHECKING:
    from vocabulary.airport import AirportGeometry

#: The lateral buffer b of the floor (plan Q5, the user 2026-11-21).
BUFFER_NM = 0.5
#: The margin m of the floor above the highest terrain or obstacle in the buffer, m (plan Q5).
MARGIN_M = 100.0
#: The grid's cell, m.
CELL_M = 250.0
#: The grid's half width, m: the scene's radius is 30 km; a cell's disk (b + its half diagonal + a pixel's) stays
#: inside the 35 km the sources cover (`airport_data.terrain_floor_grid` refuses a grid it does not).
RADIUS_M = 33_500.0
#: The grid's files in ``terrain-floor/``.
GRID_NPZ, GRID_JSON = "floor_grid.npz", "floor_grid.json"
#: Its sources in ``terrain-floor/``.
SOURCES = ("dem_1as_r35km.tif", "obstacles_r35km.geojson")
#: The format of ``floor_grid.json``.
GRID_SCHEMA = "terrain-floor-grid-v1"
#: The layers, in the order of the file.
LAYERS = ("floor_msl", "top_msl")


def numbers() -> dict[str, float]:
    """The numbers a grid is built with (``floor_grid.json``)."""
    return {"buffer_nm": BUFFER_NM, "margin_m": MARGIN_M, "cell_m": CELL_M, "radius_m": RADIUS_M}


def cell_centres() -> np.ndarray:
    """``[cells]`` the cells' centres on one axis, m from the reference (west → east, south → north)."""
    count = int(round(2 * RADIUS_M / CELL_M))
    return -RADIUS_M + CELL_M * (np.arange(count) + 0.5)


def reach_m(buffer_m: float) -> float:
    """The radius around a cell's centre that covers ``buffer_m`` around every point of the cell (0: the cell)."""
    return buffer_m + CELL_M / np.sqrt(2.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class TerrainGrid:
    """One airport's grid (module docstring): ``floor_msl`` and ``top_msl`` ``[north, east]`` m MSL (−inf: none), its
    south-west corner ``origin_e_m``, ``origin_n_m`` in the frame of the reference ``lat0``, ``lon0``."""

    code: str
    lat0: float
    lon0: float
    origin_e_m: float
    origin_n_m: float
    floor_msl: np.ndarray
    top_msl: np.ndarray

    def __post_init__(self) -> None:
        for name in LAYERS:
            layer = getattr(self, name)
            if layer.ndim != 2 or layer.dtype != np.float64 or layer.shape != self.floor_msl.shape:
                raise ValueError(f"{self.code}: a terrain grid's layers are 2-D float64 arrays of one shape, got "
                                 f"{name} {layer.dtype} {layer.shape}")

    def at(self, layer: np.ndarray, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """``layer``'s value (m MSL) of the cell under each point; −inf outside the grid (the C++
        `terrain::GridView::at`'s twin; a point not finite, a failed flight's, is outside)."""
        e, n = np.asarray(e, dtype=np.float64), np.asarray(n, dtype=np.float64)
        finite = np.isfinite(e) & np.isfinite(n)
        i = np.floor((np.where(finite, n, self.origin_n_m) - self.origin_n_m) / CELL_M).astype(np.int64)
        j = np.floor((np.where(finite, e, self.origin_e_m) - self.origin_e_m) / CELL_M).astype(np.int64)
        rows, cols = layer.shape
        inside = finite & (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
        out = np.full(np.shape(e), -np.inf)
        out[inside] = layer[i[inside], j[inside]]
        return out


def write_grid(directory: Path, grid: TerrainGrid) -> None:
    """``floor_grid.npz`` and ``floor_grid.json`` of ``grid`` into ``directory`` (``terrain-floor/``), its sources'
    SHA-256 read there."""
    np.savez_compressed(directory / GRID_NPZ, **{name: getattr(grid, name) for name in LAYERS})
    record = {"schema": GRID_SCHEMA, "code": grid.code, **numbers(), "lat0": grid.lat0, "lon0": grid.lon0,
              "origin_e_m": grid.origin_e_m, "origin_n_m": grid.origin_n_m, "shape": list(grid.floor_msl.shape),
              "layers": list(LAYERS), "sources": {name: sha256(directory / name) for name in SOURCES}}
    (directory / GRID_JSON).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def read_grid(directory: Path, code: str) -> TerrainGrid:
    """The grid of ``code`` in ``directory`` (``terrain-floor/``), refused by name unless its numbers and layers are
    this module's and its sources' bytes those it was built from."""
    record = json.loads((directory / GRID_JSON).read_text(encoding="utf-8"))
    if record["schema"] != GRID_SCHEMA or record["code"] != code or record["layers"] != list(LAYERS):
        raise ValueError(f"{directory / GRID_JSON}: not a {GRID_SCHEMA} grid of {code} with the layers {LAYERS}")
    built = {key: record[key] for key in numbers()}
    if built != numbers():
        raise ValueError(f"{code}: the terrain grid was built with {built}, this code reads {numbers()}: rebuild it "
                         f"(airport_data.terrain_floor_grid)")
    for name, digest in record["sources"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"{code}: {name} is not the file the terrain grid was built from: rebuild it")
    arrays = np.load(directory / GRID_NPZ)
    layers = {name: arrays[name].astype(np.float64) for name in LAYERS}
    if any(list(layer.shape) != record["shape"] for layer in layers.values()):
        raise ValueError(f"{code}: the terrain grid's arrays are not the shape its record says, {record['shape']}")
    return TerrainGrid(code, record["lat0"], record["lon0"], record["origin_e_m"], record["origin_n_m"], **layers)


@dataclass(frozen=True)
class LookaheadTable:
    """Procedure mask rule 16's look-ahead table of one airport (`vocabulary.masks.terrain.lookahead_table`; C++
    `terrain/lookahead.hpp`): ``values`` ``[north, east, sectors, tiers]`` int16, m above E rounded up (`TABLE_NONE`:
    no cell under it), built from the ``floor_msl`` of its grid with ``sector_deg`` and ``tiers_m``."""

    code: str
    values: np.ndarray
    sector_deg: float
    tiers_m: np.ndarray

    def __post_init__(self) -> None:
        if self.values.ndim != 4 or self.values.dtype != np.int16 or not self.values.flags.c_contiguous:
            raise ValueError(f"{self.code}: a look-ahead table is a C-ordered [north, east, sectors, tiers] int16 array")
        if self.tiers_m.dtype != np.float64 or self.tiers_m.shape != (self.values.shape[3],):
            raise ValueError(f"{self.code}: a look-ahead table's tiers are float64, one for each of its last axis")


#: A look-ahead table's value with no cell under it (C++ `terrain::TABLE_NONE`).
TABLE_NONE = int(np.iinfo(np.int16).min)


@dataclass(frozen=True)
class GridStack:
    """One layer of the grids of a batch's airports, each once, and each aircraft's place among them: what the C++
    readers take (`terrain/grid.hpp` `terrain::Stack`; the procedure masks' rule 15, the executor's terrain contact).
    ``codes`` the airports, ``values`` ``[airports, north, east]``, ``origins`` ``[airports, 2]`` their south-west
    corners (east, north), ``airport`` ``[B]`` each aircraft's place in ``codes``."""

    codes: tuple[str, ...]
    values: np.ndarray
    origins: np.ndarray
    airport: np.ndarray

    def select(self, indices: Sequence[int]) -> GridStack:
        """The aircraft ``indices`` (repeats permitted), the grids shared."""
        return GridStack(self.codes, self.values, self.origins, self.airport[np.asarray(indices, dtype=np.int64)])

    @staticmethod
    def together(parts: Sequence[GridStack]) -> GridStack:
        """Several parts' aircraft as one batch, in that order, each airport's grid once."""
        codes = tuple(sorted({code for part in parts for code in part.codes}))
        place = {code: i for i, code in enumerate(codes)}
        first: dict[str, tuple[GridStack, int]] = {}
        for part in parts:
            for i, code in enumerate(part.codes):
                first.setdefault(code, (part, i))
        values = np.stack([first[code][0].values[first[code][1]] for code in codes])
        origins = np.stack([first[code][0].origins[first[code][1]] for code in codes])
        airport = np.concatenate([np.array([place[code] for code in part.codes], dtype=np.int64)[part.airport]
                                  for part in parts])
        return GridStack(codes, np.ascontiguousarray(values), np.ascontiguousarray(origins), airport)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """The tuple the C++ readers take: values, origins, each aircraft's place, the cell."""
        return self.values, self.origins, self.airport, CELL_M


def grid_stack(geometries: Sequence[AirportGeometry], layer: str, *, above_elevation: bool) -> GridStack:
    """``layer`` (`LAYERS`) of the grids of a batch whose aircraft fly at ``geometries`` (one for each aircraft; each
    holds its grid, `AirportGeometry.require_terrain`), m MSL or, ``above_elevation``, m above each airport's E."""
    if layer not in LAYERS:
        raise ValueError(f"a terrain grid's layers are {LAYERS}, not {layer!r}")
    grids, elevation = {}, {}
    for geometry in geometries:
        grids.setdefault(geometry.code, geometry.require_terrain())
        elevation.setdefault(geometry.code, geometry.elevation_m if above_elevation else 0.0)
    codes = tuple(sorted(grids))
    shapes = {getattr(grids[code], layer).shape for code in codes}
    if len(shapes) > 1:
        raise ValueError(f"the terrain grids of one batch have one shape, got {sorted(shapes)}")
    values = np.stack([getattr(grids[code], layer) - elevation[code] for code in codes])
    origins = np.array([[grids[code].origin_e_m, grids[code].origin_n_m] for code in codes], dtype=np.float64)
    place = {code: i for i, code in enumerate(codes)}
    return GridStack(codes, np.ascontiguousarray(values), origins,
                     np.array([place[geometry.code] for geometry in geometries], dtype=np.int64))
