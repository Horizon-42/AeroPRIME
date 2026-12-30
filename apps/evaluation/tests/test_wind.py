"""The wind of the speed gate: the observed ground-speed proxy becomes the indicated airspeed in the airport's wind
field where the field knows the wind (design W7), and says so either way; a computed record flown without wind is read
as a ground speed plus the METAR headwind on request (EV23)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from aircraft.reference_speeds import reference_speed
from judge import evaluate_batch, evaluate_record, record_from_dict, speed_gate_bounds
from judge.speed_gate import (
    COMPUTED_AIRSPEED_ESTIMATE_CRITERION_ID,
    COMPUTED_GROUND_SPEED_CRITERION_ID,
    OBSERVED_FIELD_AIRSPEED_CRITERION_ID,
    OBSERVED_SPEED_CRITERION_ID,
    SPEED_CRITERION_ID,
)
from evaluation.tests.factories import (
    AIRCRAFT_TYPE,
    TARGET,
    assessment_context,
    observed_track_payload,
    trajectory_payload,
)
from judge.wind import WIND_MAX_AGE_S, WindObservation, WindTable, load_wind_tables, wind_at_landing
from geokit import kt_to_ms
import numpy as np

from aerodynamic_model.isa import ias_from_tas_mps
from judge.field_wind import FIELD_SOURCE, load_wind_fields
from wind import field as wind_field

IEM_CSV = """station,valid,drct,sknt,gust
RDU,2026-08-11 23:00,0.00,0.00,M
RDU,2026-08-12 00:10,180.00,10.00,18.00
RDU,2026-08-12 00:51,M,4.00,M
RDU,2026-08-12 01:51,90.00,M,M
RDU,2026-08-12 02:51,45.00,12.00,M
"""
# The factory's landing time is 2026-08-12T00:00:00Z on runway 05L (course 0 deg in
# the fixture context): the nearest report, 00:10, is a 10 kt wind FROM 180 = a
# tailwind; the calm 23:00 report is an hour away and not the nearest.
LANDING = "2026-08-12T00:00:00Z"
# The observed window (the type's published mass range at 1 g), through the gate's
# own function: the tests place ground speeds relative to its lower edge.
_LOWER = speed_gate_bounds(
    reference_speed(AIRCRAFT_TYPE), load_factor=1.0, crossing_mass_kg=None
).lower_ms
_TAIL_MS = kt_to_ms(10.0)


def _field(east_mps: float, north_mps: float) -> wind_field.WindField:
    """KRDU's wind field of one wind everywhere (east, north: the vector the air moves to), from 2026-08-11 to the end
    of 2026-08-13 UTC, every height."""
    start = int(datetime(2026, 8, 11, tzinfo=timezone.utc).timestamp())
    times = np.arange(start, start + 3 * 86_400, wind_field.TIME_STEP_S, dtype=np.int64)
    heights = np.arange(0.0, wind_field.HEIGHT_TOP_M + 1.0, wind_field.HEIGHT_STEP_M)
    shape = (len(times), len(heights))
    zeros = np.zeros(shape, dtype=np.int32)
    return wind_field.WindField("KRDU", times, heights, np.full(shape, float(east_mps)), np.full(shape, float(north_mps)),
                                zeros, np.zeros(shape, dtype=np.int8), zeros)


def test_load_wind_fields_keys_by_airport(tmp_path):
    _field(1.0, 2.0).save(tmp_path / "KRDU.npz")
    loaded = load_wind_fields(tmp_path, ["KRDU", "KSJC"])           # KSJC: no file, no field
    assert list(loaded) == ["KRDU"] and float(loaded["KRDU"].north_mps[0, 0]) == 2.0
    assert load_wind_fields(tmp_path, ["KSJC"]) == {}


def test_the_report_records_each_wind_field_by_the_sha256_of_its_file(tmp_path):
    """v10 (EV28): the report names every field the batch read by its file's SHA-256, so a rebuilt field shows."""
    _field(0.0, _TAIL_MS).save(tmp_path / "KRDU.npz")
    fields = load_wind_fields(tmp_path, ["KRDU"])
    report = evaluate_batch([record_from_dict(observed_track_payload(ground_speed_m_s=72.0))],
                            contexts={("KRDU", "05L"): assessment_context()}, wind_fields=fields)
    sha = hashlib.sha256((tmp_path / "KRDU.npz").read_bytes()).hexdigest()
    assert report["wind_fields"] == {"KRDU": {"schema": FIELD_SOURCE, "sha256": sha}}
    assert evaluate_batch([], contexts={})["wind_fields"] == {}


def _table(tmp_path: Path) -> WindTable:
    path = tmp_path / "KRDU" / "asos_2026-08-11_2026-08-12.csv"
    path.parent.mkdir()
    path.write_text(IEM_CSV, encoding="utf-8")
    return WindTable.from_iem_csv([path])


def test_the_iem_csv_is_read_in_the_archive_units_and_missing_speed_rows_are_dropped(tmp_path):
    table = _table(tmp_path)
    assert table.station == "RDU"
    assert [o.valid_utc.strftime("%H:%M") for o in table.observations] == [
        "23:00", "00:10", "00:51", "02:51",
    ]                                       # 01:51 had no speed and says nothing
    tail = table.observations[1]
    assert tail.direction_deg == 180.0
    assert tail.speed_ms == pytest.approx(kt_to_ms(10.0))
    assert tail.gust_ms == pytest.approx(kt_to_ms(18.0))
    assert table.observations[2].direction_deg is None    # variable


def test_nearest_report_within_the_age_limit_else_none(tmp_path):
    table = _table(tmp_path)
    when = datetime(2026, 8, 12, 0, 0, tzinfo=timezone.utc)
    assert table.nearest(when).valid_utc.strftime("%H:%M") == "00:10"
    far = datetime(2026, 8, 12, 1, 40, tzinfo=timezone.utc)   # 49 min from 00:51 / 71 from 02:51
    assert table.nearest(far) is None
    assert table.nearest(far, max_age_s=WIND_MAX_AGE_S * 2) is not None


def test_the_headwind_component_follows_the_from_direction():
    ten_kt = kt_to_ms(10.0)
    on_the_nose = WindObservation(datetime.now(timezone.utc), 360.0, ten_kt, None)
    assert on_the_nose.headwind_ms(0.0) == pytest.approx(ten_kt)
    tail = WindObservation(datetime.now(timezone.utc), 180.0, ten_kt, None)
    assert tail.headwind_ms(0.0) == pytest.approx(-ten_kt)
    cross = WindObservation(datetime.now(timezone.utc), 90.0, ten_kt, None)
    assert cross.headwind_ms(0.0) == pytest.approx(0.0, abs=1e-12)
    quartering = WindObservation(datetime.now(timezone.utc), 45.0, ten_kt, None)
    assert quartering.headwind_ms(0.0) == pytest.approx(ten_kt * math.cos(math.radians(45)))
    assert WindObservation(datetime.now(timezone.utc), None, 0.0, None).headwind_ms(0.0) == 0.0
    assert WindObservation(datetime.now(timezone.utc), None, ten_kt, None).headwind_ms(0.0) is None


def test_wind_at_landing_reports_what_it_used_or_why_not(tmp_path):
    table = _table(tmp_path)
    headwind, block = wind_at_landing(table, LANDING, 0.0)
    assert headwind == pytest.approx(-kt_to_ms(10.0))
    assert block["status"] == "estimated" and block["age_s"] == 600.0
    assert block["direction_deg_true"] == 180.0 and block["station"] == "RDU"
    _, variable = wind_at_landing(table, "2026-08-12T00:50:00Z", 0.0)
    assert variable["status"] == "unavailable" and "variable" in variable["reason"]
    _, stale = wind_at_landing(table, "2026-08-12T01:40:00Z", 0.0)
    assert stale["status"] == "unavailable" and "no report within" in stale["reason"]


def test_load_wind_tables_keys_by_airport_and_tolerates_an_absent_root(tmp_path):
    _table(tmp_path)
    assert list(load_wind_tables(tmp_path)) == ["KRDU"]
    assert load_wind_tables(tmp_path / "nowhere") == {}


def test_a_tailwind_turns_a_passing_ground_speed_into_a_failing_airspeed_estimate():
    """Design W7 (the user, 2026-11-20): an observed crossing is judged on the indicated airspeed it flew in its
    airport's wind field. A ground speed 2 m/s above the window's floor with 10 kt (5.1 m/s) on the tail (the course is
    north) is 3.1 m/s of true air below it, converted at the threshold's 100 m MSL: the proxy passes, the estimate
    fails, and the row's margin is the signed distance to the floor."""
    context = assessment_context()
    ground = _LOWER + 2.0
    proxy = evaluate_record(
        record_from_dict(observed_track_payload(ground_speed_m_s=ground)), context=context
    )
    assert proxy.speed_result == "pass"
    assert proxy.speed_criterion == OBSERVED_SPEED_CRITERION_ID
    assert proxy.wind["status"] == "unavailable" and proxy.crossing_airspeed_estimate_ms is None
    assert proxy.speed_margin_ms == pytest.approx(2.0)

    corrected = evaluate_record(
        record_from_dict(observed_track_payload(ground_speed_m_s=ground)),
        context=context, observed_wind=_field(0.0, _TAIL_MS),
    )
    indicated = float(ias_from_tas_mps(ground - _TAIL_MS, 100.0))
    assert corrected.speed_criterion == OBSERVED_FIELD_AIRSPEED_CRITERION_ID
    assert corrected.crossing_airspeed_estimate_ms == pytest.approx(indicated)
    assert indicated < ground - _TAIL_MS                       # the indicated airspeed, not the true one
    assert corrected.speed_result == "fail"
    assert corrected.wind["headwind_ms"] == pytest.approx(-_TAIL_MS)
    assert corrected.wind["true_airspeed_ms"] == pytest.approx(ground - _TAIL_MS)
    assert corrected.wind["source"] == FIELD_SOURCE and corrected.wind["height_msl_m"] == 100.0
    assert corrected.speed_margin_ms == pytest.approx(indicated - _LOWER)
    # The same window frames both: the correction moves the judged value, not the bounds.
    assert corrected.speed_bounds.lower_ms == pytest.approx(proxy.speed_bounds.lower_ms)


def test_the_report_counts_estimated_and_proxy_rows():
    """A crossing the field knows the wind at is an estimate; one outside its days is judged on the proxy, and the
    row says why."""
    contexts = {("KRDU", "05L"): assessment_context()}
    outside = observed_track_payload(ground_speed_m_s=72.0)
    outside["source"]["landing_time_utc"] = "2026-08-20T00:00:00Z"     # past the field's last day
    report = evaluate_batch(
        [
            record_from_dict(observed_track_payload(ground_speed_m_s=72.0)),
            record_from_dict(outside),
        ],
        contexts=contexts,
        wind_fields={"KRDU": _field(0.0, _TAIL_MS)},
    )
    estimate = float(ias_from_tas_mps(72.0 - _TAIL_MS, 100.0))
    assert report["wind_counts"] == {"estimated": 1, "unavailable": 1}
    assert report["speed_indeterminate_reasons"] == {}
    assert report["speed_result_counts_by_criterion"] == {
        OBSERVED_FIELD_AIRSPEED_CRITERION_ID: {"pass": 1, "fail": 0, "indeterminate": 0},
        OBSERVED_SPEED_CRITERION_ID: {"pass": 1, "fail": 0, "indeterminate": 0},
    }
    rows = report["trajectories"]
    assert rows[0]["speed_margin_ms"] is not None and rows[1]["speed_margin_ms"] is not None
    assert rows[0]["bounds"]["speed_criterion"] == OBSERVED_FIELD_AIRSPEED_CRITERION_ID
    assert rows[0]["crossing_airspeed_estimate_ms"] == pytest.approx(estimate)
    assert rows[0]["wind"]["status"] == "estimated"
    assert rows[1]["bounds"]["speed_criterion"] == OBSERVED_SPEED_CRITERION_ID
    assert rows[1]["crossing_airspeed_estimate_ms"] is None
    assert rows[1]["wind"]["status"] == "unavailable" and "knows no wind" in rows[1]["wind"]["reason"]
    assert report["crossing_airspeed_estimate_ms"]["max"] == pytest.approx(estimate)
    methodology = report["methodology"]["terminal_speed"]["observed_wind_correction"]
    assert methodology["criterion"] == OBSERVED_FIELD_AIRSPEED_CRITERION_ID
    assert "limits" in methodology


def test_a_crosswind_adds_to_the_airspeed_and_calm_air_leaves_only_the_height():
    """The air velocity is the ground velocity along the course less the wind: a 6 m/s crosswind (from the west, the
    course north) raises the true airspeed to the hypotenuse; in calm air the true airspeed is the ground speed."""
    context = assessment_context()
    record = record_from_dict(observed_track_payload(ground_speed_m_s=70.0))
    cross = evaluate_record(record, context=context, observed_wind=_field(6.0, 0.0))
    assert cross.wind["true_airspeed_ms"] == pytest.approx(math.hypot(70.0, 6.0))
    assert cross.wind["headwind_ms"] == pytest.approx(0.0, abs=1e-12)
    assert cross.wind["crosswind_from_right_ms"] == pytest.approx(-6.0)        # from the left (west)
    east = evaluate_record(record, context=replace(context, runway_course_deg=90.0), observed_wind=_field(0.0, -4.0))
    assert east.wind["crosswind_from_right_ms"] == pytest.approx(-4.0)          # course east, air moving south: from the left
    assert east.wind["headwind_ms"] == pytest.approx(0.0, abs=1e-12)
    head = evaluate_record(record, context=replace(context, runway_course_deg=90.0), observed_wind=_field(-5.0, 0.0))
    assert head.wind["headwind_ms"] == pytest.approx(5.0) and head.wind["true_airspeed_ms"] == pytest.approx(75.0)
    calm = evaluate_record(record, context=context, observed_wind=_field(0.0, 0.0))
    assert calm.wind["true_airspeed_ms"] == pytest.approx(70.0)
    assert calm.crossing_airspeed_estimate_ms == pytest.approx(float(ias_from_tas_mps(70.0, 100.0)))


def test_several_csv_files_join_one_station_and_malformed_files_raise(tmp_path):
    first = tmp_path / "KRDU" / "asos_a.csv"
    first.parent.mkdir()
    first.write_text(IEM_CSV, encoding="utf-8")
    second = tmp_path / "KRDU" / "asos_b.csv"
    second.write_text("station,valid,drct,sknt,gust\nRDU,2026-08-13 00:51,270.00,6.00,M\n", encoding="utf-8")
    table = WindTable.from_iem_csv([first, second])
    assert len(table.observations) == 5 and table.observations[-1].direction_deg == 270.0

    bad_header = tmp_path / "KRDU" / "bad.csv"
    bad_header.write_text("station,valid,drct,sknt\nRDU,2026-08-13 00:51,270.00,6.00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected columns"):
        WindTable.from_iem_csv([bad_header])
    short_row = tmp_path / "KRDU" / "short.csv"
    short_row.write_text("station,valid,drct,sknt,gust\nRDU,2026-08-13 00:51,270.00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed row"):
        WindTable.from_iem_csv([short_row])
    mixed = tmp_path / "KRDU" / "mixed.csv"
    mixed.write_text("station,valid,drct,sknt,gust\nRDU,2026-08-13 00:51,270.00,6.00,M\nSJC,2026-08-13 00:51,270.00,6.00,M\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mixes stations"):
        WindTable.from_iem_csv([mixed])


def test_without_any_wind_field_the_batch_is_judged_on_the_proxy_and_says_so():
    report = evaluate_batch(
        [record_from_dict(observed_track_payload(ground_speed_m_s=72.0))],
        contexts={("KRDU", "05L"): assessment_context()},
    )
    assert report["wind_counts"] == {"estimated": 0, "unavailable": 1}
    assert report["trajectories"][0]["wind"]["status"] == "unavailable"
    assert report["trajectories"][0]["speed_result"] == "pass"


# ---- a computed record flown without wind: its crossing speed read as a ground speed, on request
_COMPUTED_LOWER = speed_gate_bounds(
    reference_speed(AIRCRAFT_TYPE), load_factor=1.0, crossing_mass_kg=TARGET["m"]
).lower_ms


def _computed(v_ms: float, landing_time_utc: str = LANDING) -> dict:
    value = trajectory_payload()
    value["states"][-1]["V"] = v_ms
    value["source"]["landing_time_utc"] = landing_time_utc
    return value


def test_a_computed_ground_speed_is_corrected_only_on_request(tmp_path):
    """The factory's computed record crosses 2 m/s above its window's floor with 10 kt on the tail: read as an
    airspeed (the default, a table given or not) it passes; read as a ground speed it is 3.1 m/s of air below."""
    table, context = _table(tmp_path), assessment_context()
    v = _COMPUTED_LOWER + 2.0
    default = evaluate_record(record_from_dict(_computed(v)), context=context)
    assert default.speed_result == "pass" and default.speed_criterion == SPEED_CRITERION_ID
    assert default.wind is None and default.crossing_airspeed_estimate_ms is None

    corrected = evaluate_record(record_from_dict(_computed(v)), context=context, ground_speed_wind=table)
    assert corrected.speed_criterion == COMPUTED_AIRSPEED_ESTIMATE_CRITERION_ID
    assert corrected.crossing_airspeed_estimate_ms == pytest.approx(v - _TAIL_MS)
    assert corrected.speed_result == "fail" and corrected.violations == ("speed",)
    assert corrected.wind["headwind_ms"] == pytest.approx(-_TAIL_MS)
    assert corrected.speed_margin_ms == pytest.approx(2.0 - _TAIL_MS)
    assert corrected.speed_bounds.lower_ms == pytest.approx(default.speed_bounds.lower_ms)


def test_a_computed_ground_speed_without_a_usable_report_is_judged_as_it_is_and_says_so(tmp_path):
    v = _COMPUTED_LOWER + 2.0
    graded = evaluate_record(record_from_dict(_computed(v, "2026-08-12T01:40:00Z")), context=assessment_context(),
                             ground_speed_wind=_table(tmp_path))
    assert graded.speed_criterion == COMPUTED_GROUND_SPEED_CRITERION_ID
    assert graded.speed_result == "pass" and graded.speed_margin_ms == pytest.approx(2.0)
    assert graded.wind["status"] == "unavailable" and graded.crossing_airspeed_estimate_ms is None


def test_an_observed_record_refuses_the_ground_speed_wind_and_a_computed_one_the_wind_field(tmp_path):
    table = _table(tmp_path)
    with pytest.raises(ValueError, match="an observed record takes observed_wind"):
        evaluate_record(record_from_dict(observed_track_payload(ground_speed_m_s=72.0)),
                        context=assessment_context(), ground_speed_wind=table)
    with pytest.raises(ValueError, match="observed_wind is an observed record's wind field"):
        evaluate_record(record_from_dict(_computed(70.0)), context=assessment_context(), observed_wind=_field(0, 0))
    observed = record_from_dict(observed_track_payload(ground_speed_m_s=72.0))
    with pytest.raises(ValueError, match="flown_airspeed_ms is a computed record's flown airspeed"):
        evaluate_record(observed, context=assessment_context(), flown_airspeed_ms=70.0)
    with pytest.raises(ValueError, match="flown_airspeed_ms is a computed record's flown airspeed"):
        evaluate_record(record_from_dict(_computed(70.0)), context=assessment_context(), flown_airspeed_ms=70.0,
                        ground_speed_wind=table)


def test_the_batch_corrects_computed_speeds_only_when_asked_and_refuses_an_airport_without_a_table(tmp_path):
    table = _table(tmp_path)
    contexts = {("KRDU", "05L"): assessment_context()}
    records = lambda: [record_from_dict(_computed(_COMPUTED_LOWER + 2.0))]        # noqa: E731
    off = evaluate_batch(records(), contexts=contexts, winds={"KRDU": table})
    assert off == evaluate_batch(records(), contexts=contexts)
    assert "computed_ground_speed_wind" not in off and off["wind_counts"] == {"estimated": 0, "unavailable": 0}

    on = evaluate_batch(records(), contexts=contexts, winds={"KRDU": table}, computed_speed_is_ground_speed=True)
    assert COMPUTED_AIRSPEED_ESTIMATE_CRITERION_ID in on["computed_ground_speed_wind"]
    assert on["wind_counts"] == {"estimated": 1, "unavailable": 0}
    assert on["speed_result_counts_by_criterion"] == {
        COMPUTED_AIRSPEED_ESTIMATE_CRITERION_ID: {"pass": 0, "fail": 1, "indeterminate": 0}}
    assert on["trajectories"][0]["wind"]["status"] == "estimated"

    with pytest.raises(ValueError, match="KRDU: no METAR table"):
        evaluate_batch(records(), contexts=contexts, computed_speed_is_ground_speed=True)

