"""The wind field: the reports as vectors, the estimate's windows, the grid read bilinearly, the unknown refused."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from wind import field


def _reports(t, h, east, north):
    """Reports already as vectors (TO), sorted by time."""
    return field.Reports(np.asarray(t, dtype=np.int64), np.asarray(h, dtype=float), np.asarray(east, dtype=float),
                         np.asarray(north, dtype=float))


def test_a_report_is_the_vector_the_air_moves_to_and_bad_qc_is_dropped():
    r = field.Reports.of_columns(t_s=[20, 10, 30], h_m=[100, 200, 300], direction_deg=[0.0, 90.0, 0.0],
                                 speed_mps=[10.0, 4.0, 7.0], direction_qc=["V", "S", "Z"], speed_qc=["C", "V", "V"])
    assert list(r.t_s) == [10, 20]                                  # sorted; the report with a bad flag dropped
    np.testing.assert_allclose(r.east_mps, [-4.0, 0.0], atol=1e-12)  # from the east: moves west
    np.testing.assert_allclose(r.north_mps, [0.0, -10.0], atol=1e-12)  # from the north: moves south


def test_the_estimate_takes_the_first_window_with_enough_reports():
    dt1, dh1 = field.WINDOWS[0]
    dt2, dh2 = field.WINDOWS[1]
    near = [(0, 1000, 2.0, 0.0)] * field.MIN_REPORTS                 # inside the first window at h = 1000
    wide = [(int(dt1) + 60, 1000 + dh1 + 10, 0.0, 6.0)] * field.MIN_REPORTS   # only inside the second
    t, h, e, n = zip(*sorted(near + wide))
    east, north, count, level = field.estimate(_reports(t, h, e, n), 0.0, np.array([1000.0, 1000 + dh1 + 10, 9000.0]))
    assert list(level) == [0, 1, field.UNKNOWN]
    assert east[0] == 2.0 and north[0] == 0.0 and count[0] == field.MIN_REPORTS   # the wide reports not mixed in
    assert count[1] == 2 * field.MIN_REPORTS and north[1] == 3.0                    # second window: the mean of all six
    assert np.isnan(east[2]) and count[2] == 0
    assert dt2 > dt1 and dh2 > dh1


def test_too_few_reports_is_unknown():
    r = _reports([0] * (field.MIN_REPORTS - 1), [500] * (field.MIN_REPORTS - 1), [1.0] * 2, [1.0] * 2)
    _, _, count, level = field.estimate(r, 0.0, np.array([500.0]))
    assert level[0] == field.UNKNOWN and count[0] == 0


def _field(east, north=None):
    east = np.asarray(east, dtype=float)
    north = np.zeros_like(east) if north is None else np.asarray(north, dtype=float)
    times = np.arange(east.shape[0], dtype=np.int64) * field.TIME_STEP_S
    heights = np.arange(east.shape[1]) * field.HEIGHT_STEP_M
    level = np.where(np.isnan(east), field.UNKNOWN, 0).astype(np.int8)
    zeros = np.zeros(east.shape, dtype=np.int32)
    return field.WindField("KXXX", times, heights, east, north, zeros, level, zeros)


def test_the_field_is_read_bilinearly_in_time_and_height():
    f = _field([[0.0, 2.0], [4.0, 6.0]])
    east, north = f.at([field.TIME_STEP_S / 2, field.TIME_STEP_S / 4],
                       [field.HEIGHT_STEP_M / 2, field.HEIGHT_STEP_M])
    np.testing.assert_allclose(east, [3.0, 3.0])
    np.testing.assert_allclose(north, [0.0, 0.0])


def test_a_point_with_an_unknown_corner_or_outside_the_grid_is_refused():
    f = _field([[0.0, np.nan], [4.0, 6.0]])
    assert not f.known(10.0, 10.0)                                   # its upper-height corner is unknown
    assert not f.known(-1.0, 0.0) and not f.known(0.0, 2 * field.HEIGHT_STEP_M)
    with pytest.raises(field.NoWindKnown, match="KXXX"):
        f.at([field.TIME_STEP_S, 10.0], [0.0, 10.0])


def test_a_field_reads_back_as_written_and_another_schema_is_refused(tmp_path):
    f = _field([[0.0, 1.5], [np.nan, 6.0]], [[1.0, 2.0], [np.nan, 3.0]])
    path = tmp_path / "KXXX.npz"
    f.save(path)
    back = field.WindField.load(path)
    assert back.airport == "KXXX"
    np.testing.assert_array_equal(back.east_mps, f.east_mps)
    np.testing.assert_array_equal(back.level, f.level)
    assert f.sha256 is None and back.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()   # the file's identity
    with np.load(path) as z:
        np.savez(tmp_path / "old.npz", **{**dict(z), "schema": np.array("wind-field-v0")})
    with pytest.raises(ValueError, match="wind-field-v0"):
        field.WindField.load(tmp_path / "old.npz")


def test_the_built_grid_covers_the_report_days():
    day = 86_400
    r = _reports([day + 3600] * 3, [1000] * 3, [5.0] * 3, [0.0] * 3)
    f = field.WindField.build("KXXX", r)
    assert f.times_s[0] == day and f.times_s[-1] == 2 * day - field.TIME_STEP_S
    assert f.heights_m[0] == field.HEIGHT_BOTTOM_M and f.heights_m[-1] == field.HEIGHT_TOP_M
    east, _ = f.at(day + 3600, 1000.0)
    assert east == pytest.approx(5.0)


def test_a_gap_is_filled_along_time_at_its_height_and_a_far_one_stays_unknown():
    reach = field.FILL_MAX_S // field.TIME_STEP_S                      # steps the fill reaches
    t = 2 * reach + 6
    east = np.full((t, 2), np.nan)
    north = np.full((t, 2), np.nan)
    east[0, 0], east[4, 0], north[0, 0], north[4, 0] = 1.0, 5.0, 0.0, -4.0   # height 0: estimated at steps 0 and 4
    level = np.where(np.isnan(east), field.UNKNOWN, 0).astype(np.int8)
    e, n, lv, gap = field.fill(east, north, level)
    np.testing.assert_allclose(e[1:4, 0], [2.0, 3.0, 4.0])             # linear between the two
    np.testing.assert_allclose(n[1:4, 0], [-1.0, -2.0, -3.0])
    assert list(lv[1:4, 0]) == [field.FILLED] * 3 and list(gap[1:4, 0]) == [field.TIME_STEP_S * k for k in (1, 2, 1)]
    assert e[4 + reach, 0] == 5.0 and lv[4 + reach, 0] == field.FILLED     # the edge holds the last, up to the reach
    assert np.isnan(e[5 + reach, 0]) and lv[5 + reach, 0] == field.UNKNOWN
    assert lv[0, 0] == 0 and gap[0, 0] == 0                             # an estimated node is kept
    assert (lv[:, 1] == field.UNKNOWN).all()                            # a height with no estimate stays unknown
    assert np.isnan(east[1, 0])                                         # the input is not changed


def test_a_node_still_unknown_takes_the_nearest_known_node_at_its_time_and_a_time_with_none_stays_unknown():
    """The height fill (`fill_height`): after the fill along time, an unknown node takes the wind of the nearest node
    known at its time (estimated or filled along time), the lower one at a tie; never 0. A time with no known node
    stays unknown; the input is not changed."""
    nan = np.nan
    east = np.array([[nan, 1.0, nan, nan, 5.0, nan, nan],          # known at heights 1 (estimated) and 4 (along time)
                     [nan] * 7])                                    # a time with no known node
    north = np.where(np.isnan(east), nan, -east)
    level = np.array([[field.UNKNOWN, 0, field.UNKNOWN, field.UNKNOWN, field.FILLED, field.UNKNOWN, field.UNKNOWN],
                      [field.UNKNOWN] * 7], dtype=np.int8)
    e, n, lv = field.fill_height(east, north, level)
    np.testing.assert_array_equal(e[0], [1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0])   # each from the nearer of 1 and 4
    np.testing.assert_array_equal(n[0], -e[0])
    assert list(lv[0]) == [field.FILLED_HEIGHT, 0, field.FILLED_HEIGHT, field.FILLED_HEIGHT, field.FILLED,
                           field.FILLED_HEIGHT, field.FILLED_HEIGHT]
    assert list(field.height_gaps(lv)[0]) == [field.HEIGHT_STEP_M * k for k in (1, 0, 1, 1, 0, 1, 2)]
    assert np.isnan(e[1]).all() and (lv[1] == field.UNKNOWN).all() and not field.height_gaps(lv)[1].any()
    assert np.isnan(east[0, 0]) and level[0, 0] == field.UNKNOWN                 # the input is not changed


def test_at_a_tie_the_height_fill_takes_the_lower_node():
    east = np.array([[2.0, np.nan, 8.0]])
    level = np.array([[0, field.UNKNOWN, 0]], dtype=np.int8)
    e, _, lv = field.fill_height(east, np.zeros_like(east), level)
    assert e[0, 1] == 2.0 and lv[0, 1] == field.FILLED_HEIGHT


def test_a_built_field_knows_every_node_of_a_report_time_up_to_its_top():
    """Reports at one height only: every node of their times is known (estimated, filled along time or along height),
    the top node too; a time beyond the fill's reach stays unknown at every height."""
    day = 86_400
    r = _reports([day + 3600] * 3, [1000] * 3, [5.0] * 3, [0.0] * 3)
    f = field.WindField.build("KXXX", r)
    east, _ = f.at(day + 3600, field.HEIGHT_TOP_M)
    assert east == pytest.approx(5.0)
    assert f.level[12, -1] == field.FILLED_HEIGHT and f.level[12, 11] == 0      # 01:00 UTC; 1,000 m estimated
    assert (f.level[-1] == field.UNKNOWN).all()                                 # 23:55 UTC


def test_a_wind_from_its_direction_and_speed_and_back():
    """From the west at 10 m/s the air moves east; `wind_from` inverts `wind_vector`."""
    from wind.field import wind_from, wind_vector
    east, north = wind_vector(270.0, 10.0)
    assert (float(east), float(north)) == pytest.approx((10.0, 0.0), abs=1e-12)
    east, north = wind_vector(np.array([0.0, 135.0, 359.0]), np.array([5.0, 7.0, 3.0]))
    from_deg, speed = wind_from(east, north)
    assert from_deg == pytest.approx([0.0, 135.0, 359.0]) and speed == pytest.approx([5.0, 7.0, 3.0])


def test_the_calm_field_has_no_wind_at_every_point_of_the_same_grid():
    """The wind switch off (`WindField.calm`): the same airport and grid, 0 m/s at every node, an unknown one too; a
    point outside the grid is still refused; the field itself is unchanged."""
    f = _field([[1.0, np.nan], [4.0, 6.0]], [[2.0, 2.0], [2.0, 2.0]])
    calm = f.calm()
    assert calm.airport == f.airport and calm.sha256 is None
    np.testing.assert_array_equal(calm.times_s, f.times_s)
    np.testing.assert_array_equal(calm.heights_m, f.heights_m)
    east, north = calm.at([10.0, field.TIME_STEP_S], [10.0, field.HEIGHT_STEP_M])
    np.testing.assert_array_equal(east, 0.0)
    np.testing.assert_array_equal(north, 0.0)
    with pytest.raises(field.NoWindKnown):
        calm.at([-1.0], [0.0])
    assert f.east_mps[0, 0] == 1.0 and np.isnan(f.east_mps[0, 1])
