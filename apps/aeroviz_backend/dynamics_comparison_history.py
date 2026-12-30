"""dynamics_comparison_history.py
================================
Persistence + averaging for Fly's Dynamics Comparison runs.

Each run is stored as one JSON file under ``HISTORY_DIR`` (a record = the run's meta + its chart series). The averaging
endpoint reads every stored record and returns a single averaged chart — ALL of the averaging math lives here on the
backend (the frontend only plots the result).

Runs have different horizons (so different distance grids and lengths), so to average them they are resampled onto
one common distance grid (0 .. the *shortest* run's max distance, the range every run covers) by linear interpolation,
then averaged per system per field. Final deviations are averaged from each run's own end-of-flight value.

The runs on the lag plant (2026-11-04, audit F) are kept in their own directory: a run of the earlier bare point mass
(``dynamics_comparison_history/run_*.json``, left as it is) answers another question and is never averaged with them.
A record without a system or a field the chart has is refused by name; a record is written whole or not at all.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from typing import Any

import numpy as np

from aeroviz_backend import paths  # noqa: F401  (puts the lanes on sys.path)
from data_roots import DYNAMICS_COMPARISON_HISTORY
from optimization.dynamics_comparison import ERROR_FIELDS, LAG_COMPARED_KEYS

#: The lag plant's runs, one JSON file a run (git-ignored, outside the tracked code).
HISTORY_DIR = DYNAMICS_COMPARISON_HISTORY / "lag_openap"
#: The systems a record charts against the reference B, and the fields of each (the comparison's own).
CHART_KEYS = LAG_COMPARED_KEYS
_AVERAGE_GRID_POINTS = 120

# Writes use unique filenames so the threading HTTP server never collides; the lock only serialises the clear-all.
_LOCK = threading.Lock()


def save_record(record: dict[str, Any], now_iso: str) -> int:
    """Persist one run record (written to a temporary name, then renamed: never half a file); return the new total
    record count."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    name = f"run_{uuid.uuid4().hex}"
    partial = HISTORY_DIR / f"{name}.json.partial"
    partial.write_text(json.dumps({"version": 2, "savedAtIso": now_iso, **record}))
    os.replace(partial, HISTORY_DIR / f"{name}.json")
    return _count()


def history_count() -> int:
    return _count()


def clear_history() -> int:
    with _LOCK:
        if HISTORY_DIR.exists():
            for path in HISTORY_DIR.glob("run_*"):       # a run, or one a failed write left half written
                path.unlink()
    return 0


def average_history() -> dict[str, Any] | None:
    """Average every stored run onto a common distance grid.

    Returns ``{"runCount", "chart"}`` (chart matching the run chart shape so the frontend reuses the same plot), or
    ``None`` when there is no history.
    """
    charts = [_chart(path) for path in sorted(HISTORY_DIR.glob("run_*.json"))] if HISTORY_DIR.exists() else []
    if not charts:
        return None

    common_max = min(chart["distanceKm"][-1] for chart in charts)
    grid = [0.0] if common_max <= 0.0 else [
        common_max * i / (_AVERAGE_GRID_POINTS - 1) for i in range(_AVERAGE_GRID_POINTS)]

    count = len(charts)
    series: dict[str, dict[str, list[float]]] = {}
    final: dict[str, dict[str, float]] = {}
    for key in CHART_KEYS:
        series[key] = {}
        final[key] = {}
        for field in ERROR_FIELDS:
            stacked = sum(np.interp(grid, chart["distanceKm"], chart["series"][key][field]) for chart in charts)
            series[key][field] = [round(float(v), 6) for v in (stacked / count)]
            final[key][field] = round(sum(chart["final"][key][field] for chart in charts) / count, 6)

    return {
        "runCount": count,
        "chart": {
            "distanceKm": [round(g, 5) for g in grid],
            "timeS": [],  # averaged over distance, not time
            "series": series,
            "final": final,
        },
    }


def _chart(path) -> dict[str, Any]:
    """A stored run's chart, every system and field present; anything less is refused by name."""
    record = json.loads(path.read_text())
    if "chart" not in record:
        raise ValueError(f"{path.name}: no chart (a record of another comparison)")
    chart = record["chart"]
    distance = chart["distanceKm"]
    if not distance:
        raise ValueError(f"{path.name}: a run without samples")
    for key in CHART_KEYS:
        for field in ERROR_FIELDS:
            if any(key not in part or field not in part[key] for part in (chart["series"], chart["final"])):
                raise ValueError(f"{path.name}: no {key}.{field} (a record of another comparison)")
            if len(chart["series"][key][field]) != len(distance):
                raise ValueError(f"{path.name}: {key}.{field} has {len(chart['series'][key][field])} values for "
                                 f"{len(distance)} distances")
    return chart


def _count() -> int:
    if not HISTORY_DIR.exists():
        return 0
    return sum(1 for _ in HISTORY_DIR.glob("run_*.json"))
