"""The wind-field builder: the finished days only, the fetcher's columns, the record, written once."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from trajectory_data_process.madis import build_wind_field as builder
from trajectory_data_process.madis.fetch_madis_acars import COLUMNS
from wind import field

DAY = 1_778_716_800        # 2026-05-14 00:00 UTC


def _day(root, name, rows, header=COLUMNS, finished=True):
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    if finished:
        (root / f"{name}.provenance.json").write_text("{}", encoding="utf-8")


def _row(t, alt=1000.0, direction=270.0, speed=8.0):
    return [t, 35.9, -78.8, alt, direction, speed, "V", "V"]


def test_a_field_is_built_from_the_finished_days_and_written_once(tmp_path):
    madis, out = tmp_path / "madis", tmp_path / "wind_field"
    _day(madis / "KRDU", "20260514", [_row(DAY + 3600)] * 3)
    _day(madis / "KRDU", "20260515", [_row(DAY + 86_400 + 3600, speed=99.0)] * 3, finished=False)   # unfinished
    summary = builder.build("KRDU", madis, out)
    assert [s["file"] for s in summary["sources"]] == ["20260514.csv"]
    assert summary["schema"] == field.SCHEMA and summary["reports_used"] == 3
    assert json.loads((out / "KRDU.json").read_text()) == summary
    wind = field.WindField.load(out / "KRDU.npz")
    east, north = wind.at(DAY + 3600, 1000.0)
    assert east == pytest.approx(8.0) and north == pytest.approx(0.0, abs=1e-9)    # from the west: moves east
    assert wind.times_s[-1] < DAY + 86_400                                          # the unfinished day not read
    with pytest.raises(FileExistsError, match="written once"):
        builder.build("KRDU", madis, out)


def test_a_day_with_other_columns_is_refused(tmp_path):
    _day(tmp_path / "madis" / "KRDU", "20260514", [_row(DAY)], header=COLUMNS[::-1])
    with pytest.raises(ValueError, match="columns"):
        builder.build("KRDU", tmp_path / "madis", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_coverage_counts_only_the_report_days(tmp_path):
    madis = tmp_path / "madis"
    _day(madis / "KRDU", "20260514", [_row(DAY + 3600)] * 3)
    _day(madis / "KRDU", "20260516", [_row(DAY + 2 * 86_400 + 3600)] * 3)   # the 15th lies between, no file
    cover = builder.build("KRDU", madis, tmp_path / "out")["coverage_on_report_days"]
    per_day = 86_400 // field.TIME_STEP_S * len(np.arange(field.HEIGHT_BOTTOM_M, field.HEIGHT_TOP_M + 1, field.HEIGHT_STEP_M))
    assert cover["nodes"] == 2 * per_day
    assert cover["known"] == pytest.approx(sum(cover["by_window"]) + cover["filled"] + cover["filled_height"])
    assert 0 < cover["known"] < 1
    assert 0 < cover["filled"] and cover["longest_fill_s"] == field.FILL_MAX_S
    assert 0 < cover["filled_height"] and cover["longest_height_fill_m"] > 0
