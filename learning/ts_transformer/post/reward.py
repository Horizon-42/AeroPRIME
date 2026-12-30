"""The reward of one run in the post-training. It comes only from the run's outcome, at its end.

| The outcome of the run (one commanded aircraft's instruction sequence) | Reward |
|---|---|
| ``landed``, no go-around | 1 |
| ``landed`` after n go-arounds | 0.9ⁿ |
| every other outcome; every loss of separation that the commanded aircraft is responsible for | 0 |

The runway of the landing does not change the reward: a landing on any candidate runway counts.

Design: post_training.md §2 (D30, D91, D207).
"""

from __future__ import annotations

#: The reward of a landing after n go-arounds is ``GO_AROUND_FACTOR ** n``.
GO_AROUND_FACTOR = 0.9
#: MIRROR of the judge's outcome of a landing (`landing_judge.OUTCOMES`; `post/` does not import `autopilot/`, the
#: architecture test): `tests/test_window_loop.py` pins the two.
LANDED = "landed"
#: The outcome of a window that ended because its commanded aircraft lost separation and was responsible (reward 0).
LOST_SEPARATION = "lost_separation"


def reward(outcome: str, go_arounds: int, lost_separation: bool) -> float:
    """The reward of a run (module docstring) from the judge's ``outcome``, the number of its go-arounds, and whether
    it ended in a loss of separation that the commanded aircraft is responsible for. Thesis: r_land; ``go_arounds`` is
    ξ (design symbols.md)."""
    if lost_separation or outcome != LANDED:
        return 0.0
    return GO_AROUND_FACTOR ** go_arounds
