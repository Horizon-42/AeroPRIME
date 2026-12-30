"""The arc-aligned ADE (`geometric_metrics.arc_aligned_ade_m`), the one time-free path metric live code reads
(`campaign/track_end.py`), and `reversal_share`, which tells a route from a saw-tooth
(`experiments/qualitative_cases.py`), on paths whose distances are known before any model runs. The paths are geodetic, drawn in
metres at the equator (`support.equator_geodetic`)."""

from __future__ import annotations

import numpy as np
import pytest

import ts_transformer.geometry.geometric_metrics as gm
from ts_transformer.tests.support import equator_geodetic


def _line(length_m: float, *, speed_mps: float = 100.0, n: int = 51):
    """An eastbound geodetic line ``(lat, lon, height, t)`` of ``length_m`` metres."""
    s = np.linspace(0.0, length_m, n)
    return equator_geodetic(np.stack([s, np.zeros(n), np.zeros(n), s / speed_mps], 1))


def test_the_arc_aligned_ade_compares_fractions_of_each_paths_own_length():
    """A prediction twice as long as the truth: at fraction f the prediction is at 2·f·L, the truth at f·L — the
    position error is f·L, whatever the speeds."""
    truth, pred = _line(10_000.0), _line(20_000.0, speed_mps=50.0)
    fractions = np.arange(1, gm.ARC_POINTS + 1) / gm.ARC_POINTS
    assert gm.arc_aligned_ade_m(pred, truth) == pytest.approx(10_000.0 * fractions.mean())
    assert gm.arc_aligned_ade_m(truth, truth) == pytest.approx(0.0, abs=1e-6)


def test_a_saw_tooth_polyline_is_not_a_route():
    """A polyline that reverses heading at every other node reads near 1; a straight line 0."""
    s = np.linspace(0.0, 10_000.0, 101)
    saw = np.stack([s, np.zeros_like(s)], 1)
    saw[1::2, 1] = 150.0                                  # every other node 150 m to the side
    assert gm.reversal_share(equator_geodetic(saw)) > 0.9 > gm.ARC_FAMILY_MAX_REVERSAL_SHARE
    assert gm.reversal_share(_line(10_000.0)) == 0.0


def test_reversal_share_ignores_repeated_nodes_and_wraps_at_180_degrees():
    # A repeated node is a zero-length step: arctan2(0, 0) would inject a due-east heading.
    repeated = equator_geodetic([[0.0, 0.0], [100.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]])
    assert gm.reversal_share(repeated) == 0.0
    # A near-straight westbound path: headings straddle ±180° and must not read as reversals.
    west = equator_geodetic([[0.0, 0.0], [-100.0, 0.5], [-200.0, -0.5], [-300.0, 0.5], [-400.0, -0.5]])
    assert gm.reversal_share(west) == 0.0
    assert gm.reversal_share(equator_geodetic([[0.0, 0.0], [100.0, 0.0]])) == 0.0
