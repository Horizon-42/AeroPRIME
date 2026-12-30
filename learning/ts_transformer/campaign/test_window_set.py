"""The recipe of the fixed multi-aircraft test windows that a reader of them shares with the runner that draws them
(`experiments/fixed_windows`): the spans, the seed, and which flights each method cannot fly (`unflyable`).

WHICH METHOD CAN FLY A FLIGHT: the two-tier model flies a flight that may be commanded and holds a closed-loop sentence
at Δ; the optimizer flies every flight that may be commanded (rule 1 of the window rules holds its flight model, and its
runway is a candidate with a threshold), and refuses by name a flight it cannot build.

Moved out of the runner 2026-11-16 (the script audit): `apps/evaluation/windows` reads them, and no module imports a
runner (L33).
"""

from __future__ import annotations

from typing import Sequence

from traffic_windows.multi import SPANS_S
from traffic_windows.scene import Window

#: The spans T_w of stage D's windows (`traffic_windows.multi.SPANS_S`), min.
SPANS_MIN = tuple(span_s / 60.0 for span_s in SPANS_S)
#: The seed of the test windows (its own: no campaign's readout seed).
SEED = 20261109
#: The methods that read the set and why a flight that may be commanded is one a method cannot fly.
TWO_TIER, OPTIMIZER = "two_tier", "optimizer"
NO_SENTENCE = "no closed-loop sentence at Δ"


def unflyable(windows: Sequence[Window], sentenced: set[int]) -> dict[str, dict[str, str]]:
    """By method, the flights that may be commanded (the anchors ``windows``) that it cannot fly, by key, and why
    (module docstring): the two-tier model's without a closed-loop sentence (``sentenced``: their places in the
    signals); the optimizer's none."""
    return {TWO_TIER: {w.commanded.key: NO_SENTENCE for w in windows if w.signal_index not in sentenced},
            OPTIMIZER: {}}
