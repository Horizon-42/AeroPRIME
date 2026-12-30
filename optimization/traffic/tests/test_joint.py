"""M3's pieces that need no NLP (``traffic.joint``): the pair row on its frozen bracket, the map between two target
frames, the clusters, and MD10 (the losses at an aircraft's first instant). The joint solve itself runs on real windows
(``traffic_optimization.py windows --joint``)."""

import math
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest

from optimization.traffic import joint
from optimization.traffic.check import Conflict
from optimization.collocation.optimizer import AuxVariables
from optimization.traffic.rows import EITHER, HORIZONTAL, LANDING_AFTER, VERTICAL_M

R = 6_371_000.0


def _layout(lat_deg: float, lon_deg: float) -> dict:
    """A target frame as ``normalization_cb`` makes it: ``phys = z·c + b`` (radians; z in metres)."""
    lat = math.radians(lat_deg)
    return {"c": np.array([1.0 / R, 1.0 / (R * math.cos(lat)), 1, 1, 1, 1]),
            "b": np.array([lat, math.radians(lon_deg), 0, 0, 0, 0])}


def test_a_position_mapped_to_another_frame_and_back_is_the_same_and_its_physical_point_is_kept():
    a, b = _layout(35.0, -78.0), _layout(35.2, -78.3)
    n, e = joint._to_frame(1200.0, -3400.0, a["c"], a["b"], b["c"], b["b"])
    assert joint._to_frame(n, e, b["c"], b["b"], a["c"], a["b"]) == pytest.approx((1200.0, -3400.0))
    assert n * b["c"][0] + b["b"][0] == pytest.approx(1200.0 * a["c"][0] + a["b"][0], abs=1e-15)


def _member(key: str, start: float, dense_times) -> SimpleNamespace:
    return SimpleNamespace(key=key, start_utc_s=start, solve=SimpleNamespace(dense_times=list(dense_times)))


def _symbols(n_nodes: int, name: str):
    """``n_nodes`` symbolic 6-state nodes and their symbolic times (as ``_build`` gives them to ``extra_rows``)."""
    nodes = [ca.SX.sym(f"{name}{k}", 6) for k in range(n_nodes)]
    times = [ca.SX.sym(f"t{name}{k}") for k in range(n_nodes)]
    return nodes, times


def _evaluate(expr, symbols, values):
    return float(ca.Function("f", symbols, [expr])(*values))


def test_a_pair_row_interpolates_the_partner_on_its_bracket_of_the_last_solution():
    # a: nodes at 10, 20, 30 s after its start 1000; b: knots at its start 1005, then 1015, 1025, 1035
    a, b = _member("A", 1000.0, [10.0, 20.0, 30.0]), _member("B", 1005.0, [10.0, 20.0, 30.0])
    a_nodes, a_times = _symbols(3, "a")
    b_nodes, b_times = _symbols(3, "b")
    layout = _layout(35.0, -78.0)                                     # one frame: no map
    built = {"A": {"nodes": a_nodes, "times": a_times, "layout": layout},
             "B": {"nodes": b_nodes, "times": b_times, "layout": layout, "start": ca.DM([0.0, 0.0, 900.0])}}
    spec = joint.PairSpec(HORIZONTAL, 1020.0, "A", "B", 1000.0)
    rows = joint._pair_rows([spec], built, {"A": a, "B": b}, AuxVariables(), row_window_s=0.5)
    assert len(rows) == 1 and rows[0][1:] == (1000.0 ** 2, ca.inf)   # one node (a's node at 1020) gets one row
    expr = rows[0][0]
    # a's node 1 at 1020 s lies between b's knots 1015 (node 0) and 1025 (node 1): halfway
    symbols = [*a_nodes, *a_times, *b_nodes, *b_times]
    values = [np.zeros(6), [0, 0, 0, 0, 0, 0], np.zeros(6), 10.0, 20.0, 30.0,
              [0, 0, 0, 0, 0, 0], [0, 800.0, 0, 0, 0, 0], np.zeros(6), 10.0, 20.0, 30.0]
    # b's knots at 1015 (0, 0) and 1025 (0, 800): at 1020 b is at (0, 400); a's node is at (0, 0)
    assert _evaluate(expr, symbols, values) == pytest.approx(400.0 ** 2)
    # the bracket stays the same knots; the row follows their variables: b's knots now at 1015 and 1035, so at 1020
    # b is a quarter of the way
    values[-3:] = [10.0, 30.0, 40.0]
    assert _evaluate(expr, symbols, values) == pytest.approx((0.25 * 800.0) ** 2)


def test_an_either_pair_row_and_a_landing_row():
    a, b = _member("A", 1000.0, [10.0, 20.0]), _member("B", 1000.0, [10.0, 20.0])
    a_nodes, a_times = _symbols(2, "a")
    b_nodes, b_times = _symbols(2, "b")
    layout = _layout(35.0, -78.0)
    built = {"A": {"nodes": a_nodes, "times": a_times, "layout": layout},
             "B": {"nodes": b_nodes, "times": b_times, "layout": layout, "start": ca.DM([0.0, 0.0, 900.0])}}
    either = joint.PairSpec(EITHER, 1010.0, "A", "B", 5556.0, VERTICAL_M, 0.3)
    landing = joint.PairSpec(LANDING_AFTER, 1020.0, "A", "B", 90.0)
    aux = AuxVariables()
    rows = joint._pair_rows([either, landing], built, {"A": a, "B": b}, aux, row_window_s=0.5)
    assert aux.guess == [0.3]                                         # one λ, for the either row
    lam = aux.symbols[0]
    symbols = [*a_nodes, *a_times, *b_nodes, *b_times, lam]
    values = [[0, 0, 500.0, 0, 0, 0], np.zeros(6), 10.0, 20.0, [0, 0, 1000.0, 0, 0, 0], np.zeros(6), 10.0, 25.0]
    land_expr, = [r[0] for r in rows if r[1] == 90.0]
    either_expr, = [r[0] for r in rows if r[1] == 0.0]
    assert _evaluate(land_expr, symbols, [*values, 0.0]) == pytest.approx(20.0 - 25.0)   # a lands 5 s BEFORE b
    # a's node 0 at 1010 s: b's bracket is its knots at 1010 (node 0, 1000 m) and 1020: b 500 m above a, at the
    # same place. The vertical side (λ = 0) holds; the horizontal side (λ = 1) does not
    assert _evaluate(either_expr, symbols, [*values, 0.0]) == pytest.approx((500.0 / VERTICAL_M) ** 2 - 1.0)
    assert _evaluate(either_expr, symbols, [*values, 1.0]) == pytest.approx(-1.0)


def test_clusters_are_the_connected_aircraft():
    assert joint._clusters(["A", "B", "C", "D", "E"], {("A", "C"), ("D", "C")}) == [["A", "C", "D"], ["B"], ["E"]]


def test_an_aircraft_in_loss_at_its_first_instant_gets_rows_only_from_its_first_instant_without_one():
    window = SimpleNamespace(t0_utc_s=1000.0, recorded=[SimpleNamespace(flight_key="X"), SimpleNamespace(flight_key="Y")])

    def loss(t, other):
        return Conflict(t, other, kind="lateral", required_m=5556.0, distance_m=4000.0, vertical_m=0.0, above=False,
                        responsible=True, measure="pair_distance", heights=True)
    found = SimpleNamespace(times_s=np.arange(0.0, 20.0, 4.0), conflicts=(loss(0.0, 0), loss(4.0, 0), loss(12.0, 1)))
    assert joint.free_from(found, window) == {"X": 1008.0}            # Y starts later: no MD10


def test_no_pair_row_where_the_partner_is_not_in_the_air_in_the_last_solution():
    # b flies from 1005 to 1025 (its knots); a's nodes at 1000 (before b starts), 1020, 1030 (after b landed)
    a, b = _member("A", 990.0, [10.0, 30.0, 40.0]), _member("B", 1005.0, [10.0, 20.0])
    a_nodes, a_times = _symbols(3, "a")
    b_nodes, b_times = _symbols(2, "b")
    layout = _layout(35.0, -78.0)
    built = {"A": {"nodes": a_nodes, "times": a_times, "layout": layout},
             "B": {"nodes": b_nodes, "times": b_times, "layout": layout, "start": ca.DM([0.0, 0.0, 900.0])}}
    spec = joint.PairSpec(HORIZONTAL, 1020.0, "A", "B", 1000.0)
    rows = joint._pair_rows([spec], built, {"A": a, "B": b}, AuxVariables(), row_window_s=60.0)
    assert len(rows) == 1                                             # only the node at 1020 s


def test_a_loss_only_a_decided_release_leaves_no_row_and_a_flown_partner_always_does():
    """`_rowable` (the joint loop's decided-before-the-solve end, as M1's): a flown release whose roll start is before
    the window's start has no row; against a flown aircraft a loss always has its pair row."""
    from optimization.traffic import rules

    window = SimpleNamespace(recorded=[SimpleNamespace(liftoff_utc_s=10.0)], t0_utc_s=0.0)
    release = Conflict(5.0, 0, kind=rules.DEPARTURE_ARRIVAL, required_m=3704.0, distance_m=3000.0, vertical_m=0.0,
                       above=False, responsible=True, measure=rules.RELEASE, heights=False)
    assert joint._rowable({"A": [(release, None)]}, {"A": window}, margin=0.01) == {"A": False}
    assert joint._rowable({"A": [(release, None), (release, "B")]}, {"A": window}, margin=0.01) == {"A": True}
