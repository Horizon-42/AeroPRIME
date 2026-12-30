"""The scene's row grid and its clock (`traffic_scene.grid`)."""

import math
from datetime import datetime, timezone

import pytest

from traffic_scene.grid import OBSERVATION_S, first_interval_row, first_step_utc_s, parse_utc, row0_utc_s

#: 2026-05-27T05:51:05Z: an entry on an odd second, so the data rows start 1 s later.
ENTRY_S = 1779861065.0


def test_row0_is_the_first_multiple_of_the_interval_at_or_after_the_entry_and_agrees_with_the_data_rows():
    # the data rows start at the first 2 s multiple at or after the entry; their first Δ row is row 0
    for entry in (ENTRY_S, ENTRY_S + 0.4, ENTRY_S + 1.0, ENTRY_S + 3.0):
        data_row0 = math.ceil(entry / 2.0) * 2.0
        iso = datetime.fromtimestamp(data_row0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = first_interval_row(iso, 4.0, 2.0)
        assert row0_utc_s(entry, 4.0) == data_row0 + 2.0 * rows
        assert row0_utc_s(entry, 4.0) % 4.0 == 0.0 and entry <= row0_utc_s(entry, 4.0) < entry + 4.0
    assert first_step_utc_s(ENTRY_S, 4.0) == row0_utc_s(ENTRY_S, 4.0) + OBSERVATION_S == 1779861084.0


def test_a_utc_time_is_read_from_its_iso_text_in_utc():
    assert parse_utc("2026-05-27T05:51:05Z") == datetime(2026, 5, 27, 5, 51, 5, tzinfo=timezone.utc)
    assert parse_utc("2026-05-27T07:51:05+02:00") == parse_utc("2026-05-27T05:51:05Z")
    # a time with no zone is refused, never read on the machine's clock (architecture review 1.10)
    with pytest.raises(ValueError, match="no timezone"):
        parse_utc("2026-05-27T05:51:05")
    assert parse_utc("2026-05-27T05:51:05Z").timestamp() == ENTRY_S
