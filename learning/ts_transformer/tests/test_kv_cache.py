"""The readout of `kv_cache` (R94, prior D304): how the words of the run with the cache and of the run without it are
compared, row by row and window by window, and how the two runs are summed."""

from __future__ import annotations

import numpy as np
import pytest

from ts_transformer.experiments.kv_cache import Spoken, first_difference, largest_difference, readout


def _words(rows):
    return np.array(rows, dtype=np.int64).reshape(-1, 5)


def test_the_first_different_step_and_a_shorter_run_that_differs_at_its_end():
    a = _words([[0] * 5, [1] * 5, [2] * 5])
    b = a.copy()
    b[1, 3] = 7
    assert first_difference(a, a.copy()) is None and first_difference(a, b) == 1 and first_difference(a, a[:2]) == 2


def test_the_largest_log_probability_difference_reads_the_steps_given_and_skips_given_rows():
    p = np.full((3, 5), 0.5)
    q = p.copy()
    q[1, 1] = 0.5 * np.exp(1e-6)
    q[2] = 0.1                                            # past the steps compared: not read
    p[0] = q[0] = np.nan                                  # a given row: nothing drawn
    assert largest_difference(p, q, 2) == pytest.approx(1e-6)
    assert largest_difference(p, q, 1) is None


def _spoken(keys, words, outcomes, loop_s, probability=None):
    probability = probability or [np.full((len(w), 5), 0.5) for w in words]
    return Spoken(keys, words, probability, outcomes, [loop_s / 2, loop_s / 2], [1, 2], loop_s)


def test_the_readout_sums_rows_and_times_and_refuses_runs_of_other_rows():
    keys = [{"flight": 3, "firstTick": 4}, {"flight": 8, "firstTick": 4}]
    words = [_words([[k] * 5]) for k in range(2)]
    spoken = {"cached": [_spoken(keys, words, ["landed", "landed"], 1.0)],
              "uncached": [_spoken(keys, words, ["landed", "landing_failed"], 3.0)]}
    summary, rows = readout(spoken)
    assert [r["flight"] for r in rows] == [3, 8] and all(r["sameWords"] for r in rows)
    comparison = summary["comparison"]
    assert comparison["sameOutcome"] == 1 and comparison["landed"] == {"cached": 2, "uncached": 1}
    assert summary["time"]["uncachedOverCached"] == pytest.approx(3.0)
    assert summary["time"]["cached"]["meanTickMsByRowsHeld"] == {"1-32": {"ticks": 2, "meanMs": 500.0}}
    spoken["uncached"] = [_spoken([keys[0], {"flight": 9, "firstTick": 4}], words, ["landed", "landed"], 3.0)]
    with pytest.raises(ValueError, match="other rows"):
        readout(spoken)


def test_a_rows_probabilities_are_compared_only_before_its_windows_first_other_word():
    """The review's S2: member 1 of window 7 says another word at its step 3 (tick 4 + 3 = 7); member 2, joined at tick
    6, says the same words, but its inputs moved from tick 8 on: its steps from tick 7 on (its step 1) are not compared.
    A window alone (place 9) is compared on all its steps."""
    same = _words([[0] * 5] * 6)
    other = same.copy()
    other[3, 0] = 4
    keys = [{"place": 7, "member": 0, "flight": 1, "firstTick": 4}, {"place": 7, "member": 1, "flight": 2, "firstTick": 6},
            {"place": 9, "member": 0, "flight": 3, "firstTick": 4}]
    moved = np.full((6, 5), 0.5)
    moved[1:] = 0.25                                       # member 2's probabilities after the window diverged
    cached = _spoken(keys, [same, same, same], ["landed"] * 3, 1.0)
    uncached = _spoken(keys, [other, same, same], ["landed"] * 3, 1.0,
                       [np.full((6, 5), 0.5), moved, np.full((6, 5), 0.5)])
    _, rows = readout({"cached": [cached], "uncached": [uncached]})
    assert [r["stepsCompared"] for r in rows] == [3, 1, 6]
    assert [r["sameWords"] for r in rows] == [False, True, True]
    assert rows[1]["largestLogProbabilityDifference"] == 0.0
