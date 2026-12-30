"""The window record (`traffic_windows.record`); the row grid it is read on is tested beside the grid
(`simulation/traffic_scene/tests/test_grid.py`)."""

import hashlib
import json

import pytest

from traffic_scene.grid import OBSERVATION_S
from traffic_windows.record import (
    FIXED_WINDOWS_SCHEMA, SUMS, WindowRecord, checked_list, read_round_windows, scene_key, split_scene_key,
)


def _record(**change):
    """A real window of three aircraft as stage D writes it: the anchor, one taken over, one that joins."""
    record = {"anchor": "KSJC:A_30L_aaaaaa_20260527T060000Z", "row0_s": 1779860800.0, "span_s": 300.0,
              "commanded": ["KSJC:A_30L_aaaaaa_20260527T060000Z", "KSJC:B_30L_bbbbbb_20260527T055500Z",
                            "KSJC:C_30L_cccccc_20260527T060400Z"],
              "shifts_s": [0.0, 0.0, 0.0], "kind": "real", "given_rows": [0, 49, 0]}
    return {**record, **change}


def _compressed():
    """A compressed window as stage D writes it: its kind's fields come before ``given_rows``."""
    record = {k: v for k, v in _record(kind="compressed", shifts_s=[0.0, 0.0, -8.0]).items() if k != "given_rows"}
    return {**record, "moved": [], "start_move": {"turn_deg": 0.0}, "compression": 0.9, "given_rows": [0, 49, 0]}


def test_a_record_round_trips_as_stage_d_writes_it():
    for record in (_record(), {k: v for k, v in _record(given_rows=[0, 0, 0]).items() if k != "given_rows"},
                   _compressed()):
        assert WindowRecord.from_json(record).to_json() == record
        # the same bytes too: the key order is stage D's
        assert json.dumps(WindowRecord.from_json(record).to_json()) == json.dumps(record)


def test_a_window_without_given_rows_has_none_and_writes_none():
    record = {k: v for k, v in _record().items() if k != "given_rows"}
    window = WindowRecord.from_json(record)
    assert window.given_rows == (0, 0, 0) and "given_rows" not in window.to_json()


@pytest.mark.parametrize("change, message", [
    ({"commanded": ["KSJC:B_x", "KSJC:A_30L_aaaaaa_20260527T060000Z"]}, "the anchor is the first"),
    ({"kind": "visual"}, "kind is one of"),
    ({"span_s": 0.0}, "span is above 0"),                          # three commanded aircraft
    ({"span_s": -4.0, "commanded": ["KSJC:A_30L_aaaaaa_20260527T060000Z"], "shifts_s": [0.0], "given_rows": [0]},
     "span is above 0"),
    ({"span_s": 0.0, "kind": "compressed", "commanded": ["KSJC:A_30L_aaaaaa_20260527T060000Z"], "shifts_s": [0.0],
      "given_rows": [0]}, "span is above 0"),                     # L = 0 is a real window only
    ({"given_rows": [3, 0, 0]}, "the anchor has no given rows"),
    ({"shifts_s": [0.0]}, "one shift"),
    ({"moved": []}, "a real window has no kind fields"),
    ({"extra": 1}, "unknown"),
])
def test_a_record_that_breaks_the_format_is_refused_by_name(change, message):
    with pytest.raises(ValueError, match=message):
        WindowRecord.from_json(_record(**change))


def test_a_real_window_of_one_commanded_aircraft_has_span_0():
    """L = 0: stage C's window, which the Solve view's modes single and multiOne fly (architecture plan step 4.5e)."""
    record = _record(span_s=0.0, commanded=["KSJC:A_30L_aaaaaa_20260527T060000Z"], shifts_s=[0.0], given_rows=[0])
    window = WindowRecord.from_json(record)
    assert window.span_s == 0.0 and window.start_s(0, window.t0_s) == window.t0_s


def test_the_anchor_and_a_taken_over_aircraft_start_at_t0_and_a_joining_one_at_its_first_step():
    window = WindowRecord.from_json(_record())
    t0 = window.t0_s
    assert t0 == 1779860800.0 + OBSERVATION_S
    assert window.start_s(0, t0) == t0
    assert window.taken_over(1) and window.start_s(1, t0 - 49 * 4.0) == t0
    assert not window.taken_over(2) and window.start_s(2, t0 + 120.0) == t0 + 120.0
    with pytest.raises(ValueError, match="outside"):
        window.start_s(2, t0 + 300.0)                         # L later: outside [t0, t0 + L)
    with pytest.raises(ValueError, match="after t0"):
        window.start_s(1, t0 + 4.0)                           # taken over, yet its own first step is later


def test_a_moved_aircraft_starts_where_its_shift_puts_it():
    window = WindowRecord.from_json(_record(kind="compressed", shifts_s=[0.0, 0.0, -8.0], given_rows=[0, 0, 0]))
    assert window.start_s(2, window.t0_s + 120.0) == window.t0_s + 112.0


def test_scene_keys_split_into_airport_and_flight_key():
    assert split_scene_key(scene_key("KRDU", "EJA969_05R_ad7f04_20260618T213736Z")) == (
        "KRDU", "EJA969_05R_ad7f04_20260618T213736Z")
    with pytest.raises(ValueError, match="scene key"):
        split_scene_key("EJA969_05R_ad7f04_20260618T213736Z")


def test_a_round_is_read_in_its_order(tmp_path):
    path = tmp_path / "round.json"
    path.write_text(json.dumps({"round": 0, "windows": [_record(), _record(row0_s=1779861000.0)]}), encoding="utf-8")
    assert [w.row0_s for w in read_round_windows(path)] == [1779860800.0, 1779861000.0]


def test_a_kind_the_layer_does_not_know_is_refused_by_name():
    """`kinds.kind_window` draws only the kinds a window is recorded as (`kind_names.RECORDED_KINDS`)."""
    from traffic_windows.kinds import kind_window

    with pytest.raises(ValueError, match="kind is one of"):
        kind_window("E", None, None, None)


@pytest.mark.parametrize("split", ["val", "test"])
def test_a_list_of_the_test_days_is_opened_only_when_asked(tmp_path, split):
    """C32 (the user, 2026-11-16): a fixed list of the test days is refused without ``test``, any other list with it;
    the list asked is read as its set's checksum names it."""
    (tmp_path / "real.json").write_text(json.dumps({"schema": FIXED_WINDOWS_SCHEMA, "list": "real", "split": split,
                                                    "windows": [{"place": 0, "window": _record()}]}))
    digest = hashlib.sha256((tmp_path / "real.json").read_bytes()).hexdigest()
    (tmp_path / SUMS).write_text(f"{digest}  real.json\n")
    path, header = checked_list(tmp_path, "real", test=split == "test")
    assert path == tmp_path / "real.json" and header["split"] == split
    with pytest.raises(SystemExit, match="only with --test" if split == "test" else "--test reads only"):
        checked_list(tmp_path, "real", test=split != "test")
