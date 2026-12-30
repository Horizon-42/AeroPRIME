"""`experiments/waste_buffer_read`: the values of a model (the waste of the landed aircraft, the buffer entries) and
the least margin the loop keeps of each row."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ts_transformer.experiments.waste_buffer_read import MarginLoop, values
from ts_transformer.post.reward import LANDED, LOST_SEPARATION

BAND = 1.2


def row(outcome: str, waste: float | None, least: float | None) -> dict:
    return {"outcome": outcome, "waste_s": waste, "least_margin": least, "airport": "KXXX"}


def test_buffer_entries_count_a_least_margin_from_1_to_under_the_band():
    rows = [row(LANDED, 10.0, None),          # no pair under the band: no entry
            row(LANDED, 20.0, 1.0),           # at the minimum, not under it: an entry
            row(LANDED, 30.0, 1.19),          # an entry
            row(LANDED, 40.0, BAND),          # at the band: no entry
            row(LOST_SEPARATION, None, 0.7)]  # under the minimum: no entry
    got = values(rows, BAND)
    assert got["aircraft"] == 5
    assert got["landed"] == pytest.approx(4 / 5)
    assert got["lost"] == pytest.approx(1 / 5)
    assert got["buffer_entries"] == pytest.approx(2 / 5)     # every commanded aircraft is the denominator
    assert got["waste_mean_s"] == pytest.approx(25.0)         # of the landed aircraft only


def pair(i: int, j: int, margin: float) -> SimpleNamespace:
    return SimpleNamespace(i=i, j=j, margin=margin, loss=lambda: (i, j))


def test_the_least_margin_is_of_the_pairs_the_row_answers_for():
    loop = MarginLoop.__new__(MarginLoop)       # only what `step_shortfall` reads
    loop.least, loop.shortfall_margin, loop.loss_step = [None], BAND - 1.0, [None]
    loop.answering = lambda window, step, loss, judged, commanded: (0,) if loss == (0, 1) else (2,)
    window = SimpleNamespace(scene=SimpleNamespace(interval_s=4.0))
    near = [pair(0, 1, 1.1), pair(0, 2, 1.05), pair(1, 2, 0.9)]   # (0, 2): row 0 does not answer for it
    charged = loop.step_shortfall(0, 0, window, 3, near, None, 3)
    assert loop.least == [pytest.approx(1.1)]
    assert charged == pytest.approx(4.0 * (BAND - 1.1))         # the parent's shortfall, unchanged
    loop.step_shortfall(0, 0, window, 4, [pair(0, 1, 1.15)], None, 3)
    assert loop.least == [pytest.approx(1.1)]                     # the least over the steps
