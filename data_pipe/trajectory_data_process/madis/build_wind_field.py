"""Build the wind field of each airport from its MADIS reports (design `docs/wind_air_referenced_words.md` W2).

    ./py -m trajectory_data_process.madis.build_wind_field --airport KRDU KSJC

The reports: every day of ``data/madis/<ICAO>/`` that the fetcher finished (its ``<YYYYMMDD>.provenance.json``, the
fetcher's last write; the CSV of the same day is read by the fetcher's column names). The field: `wind.WindField.build`.
Output: ``data/wind_field_v2/<ICAO>.npz`` (`data_roots.WIND_FIELD_ROOT`) (the grid) and ``<ICAO>.json`` (the schema,
each source CSV with its SHA-256, the grid, estimator and fill constants, the share of the report days' nodes known by
each window and filled along time and along height). A field already written is refused: it is written once (new reports
make a new field only on the user's word: the old one is deleted first).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from data_roots import MADIS_ROOT, WIND_FIELD_ROOT
from trajectory_data_process.madis.fetch_madis_acars import COLUMNS
from wind import field

PROVENANCE = ".provenance.json"


def report_days(madis_dir: Path) -> list[Path]:
    """The CSV of every day the fetcher finished, by day."""
    return [p.with_name(p.name[: -len(PROVENANCE)] + ".csv") for p in sorted(madis_dir.glob(f"*{PROVENANCE}"))]


def read_reports(paths: list[Path]) -> field.Reports:
    """The reports of the fetcher's CSV files (its `COLUMNS`, refused when another header is found)."""
    rows: list[list[str]] = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = tuple(next(reader))
            if header != COLUMNS:
                raise ValueError(f"{path}: columns {header}, the fetcher writes {COLUMNS}")
            rows.extend(reader)
    c = {name: [r[k] for r in rows] for k, name in enumerate(COLUMNS)}
    return field.Reports.of_columns(np.array(c["time_utc_s"], dtype=np.int64),
                                    np.array(c["pressure_altitude_m"], dtype=float),
                                    np.array(c["wind_dir_deg_true"], dtype=float),
                                    np.array(c["wind_speed_mps"], dtype=float),
                                    np.array(c["wind_dir_dd"]), np.array(c["wind_speed_dd"]))


def coverage(wind: field.WindField, days: list[Path]) -> dict:
    """On the report days' nodes: the share known, the share from each window, the share filled along time and along
    height, and the longest fill of each."""
    day_of = wind.times_s // 86_400
    report_day = np.isin(day_of, [np.datetime64(f"{p.stem[:4]}-{p.stem[4:6]}-{p.stem[6:]}").astype(np.int64)
                                  for p in days])
    level = wind.level[report_day]
    return {"nodes": int(level.size), "known": float(np.mean(level != field.UNKNOWN)),
            "by_window": [float(np.mean(level == k)) for k in range(len(field.WINDOWS))],
            "filled": float(np.mean(level == field.FILLED)), "longest_fill_s": int(wind.gap_s[report_day].max()),
            "filled_height": float(np.mean(level == field.FILLED_HEIGHT)),
            "longest_height_fill_m": float(field.height_gaps(level).max())}


def build(airport: str, madis_root: Path, out_root: Path) -> dict:
    target = field.path_for(out_root, airport)
    record = out_root / f"{airport}.json"
    if target.exists() or record.exists():
        raise FileExistsError(f"{airport}: a wind field is already written in {out_root} (written once)")
    days = report_days(madis_root / airport)
    if not days:
        raise ValueError(f"{airport}: no finished report day in {madis_root / airport}")
    reports = read_reports(days)
    wind = field.WindField.build(airport, reports)
    summary = {
        "schema": field.SCHEMA, "airport": airport, "reports_used": int(len(reports.t_s)),
        "sources": [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in days],
        "good_qc": list(field.GOOD_QC), "windows_s_m": [list(w) for w in field.WINDOWS],
        "min_reports": field.MIN_REPORTS, "fill_max_s": field.FILL_MAX_S, "time_step_s": field.TIME_STEP_S,
        "height_step_m": field.HEIGHT_STEP_M, "height_bottom_m": field.HEIGHT_BOTTOM_M,
        "height_top_m": field.HEIGHT_TOP_M, "coverage_on_report_days": coverage(wind, days),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    wind.save(target)
    record.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")   # last: the field is finished
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--airport", required=True, nargs="+", metavar="ICAO")
    parser.add_argument("--madis-root", type=Path, default=MADIS_ROOT)
    parser.add_argument("--out", type=Path, default=WIND_FIELD_ROOT)
    args = parser.parse_args(argv)
    for airport in args.airport:
        s = build(airport, args.madis_root, args.out)
        print(f"{airport}: {len(s['sources'])} days, {s['reports_used']} good reports, "
              f"{s['coverage_on_report_days']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
