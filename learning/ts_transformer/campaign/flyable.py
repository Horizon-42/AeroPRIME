"""The two-tier model's part of a traffic window: which of the window's commanded aircraft it flies.

A traffic window (`traffic_windows.multi`) commands every flight that may be commanded (rule 1,
`traffic_windows.commandable`: a rule of the data, decided before any method). The two-tier model flies a commanded
aircraft only when it holds a closed-loop sentence at Δ (its labelled instructions read in closed loop: the artefact's
`labeller.artefact.closed_loop_indices`) and, for an aircraft taken over at t0, when its start takes it over
(`autopilot.start.Start.not_taken_over`: no go-around in force at t0, not more go-arounds said than the most). Every
other commanded aircraft is replayed from its record, as the window's traffic: in training it earns no reward; in an
evaluation it is the model's failure, counted by its reason (the user, 2026-11-13). The anchor of a window the model
flies is always one it can fly (`flyable_anchors`).

With no flight refused by rule 1, a window of this module is the window of stage D's rule D232 as it was built before
architecture step 4 (the anchors and the commanded aircraft that hold a sentence, the taken-over ones that the start
takes over).

Design: multi_control.md §3.1, §6.5 (D146, D232); the architecture plan, step 4.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Callable, Collection, Sequence

from traffic_windows.multi import Anchors, aligned
from traffic_windows.scene import Window

#: Why a commanded aircraft of a traffic window is replayed from its record: it holds no closed-loop sentence at Δ.
#: The start's reasons not to take an aircraft over are `autopilot.start.NOT_TAKEN_OVER`.
NO_SENTENCE = "no_sentence"


def flyable_anchors(windows: Sequence[Window], sentenced: Collection[int]) -> list[Window]:
    """The real windows of ``windows`` whose anchor holds a closed-loop sentence (``sentenced``: the places in the
    split's signals of the flights that hold one), in their order: the windows the two-tier model draws and reads."""
    return [w for w in windows if w.signal_index in sentenced]


def flown(window: Window, sentenced: Collection[int], not_taken_over: Callable[[int, int], str | None]
          ) -> tuple[Window, Counter]:
    """``window`` as the two-tier model flies it (module docstring): its commanded aircraft other than the anchor that
    hold a closed-loop sentence (``sentenced``) and, when taken over K > 0 Δ rows after their first predicted step, whom
    the start takes over (``not_taken_over(index, K)`` None). Returned beside it, by reason: the aircraft in the air at
    t0 that it replays from their records instead (as stage D's census counts them; a joining aircraft without a
    sentence is replayed and not counted). The anchor must hold a sentence."""
    refused = dict(not_flown(window, sentenced, not_taken_over))
    given = window.given_rows()[1:]
    kept = tuple(item for place, item in enumerate(window.joined) if place not in refused)
    return replace(window, joined=kept), Counter(why for place, why in refused.items() if given[place] > 0)


def not_flown(window: Window, sentenced: Collection[int], not_taken_over: Callable[[int, int], str | None]
              ) -> list[tuple[int, str]]:
    """The commanded aircraft of ``window`` other than the anchor that the two-tier model does not fly (`flown`), each
    as its place in ``window.joined`` and why: `NO_SENTENCE`, or the start's reason not to take it over. The anchor must
    hold a sentence."""
    if window.signal_index not in sentenced:
        raise ValueError(f"{window.commanded.key}: the two-tier model flies only a window whose anchor holds a "
                         "closed-loop sentence")
    out = []
    for place, (item, given) in enumerate(zip(window.joined, window.given_rows()[1:])):
        why = (NO_SENTENCE if item.signal_index not in sentenced
               else not_taken_over(item.signal_index, int(given)) if given > 0 else None)
        if why is not None:
            out.append((place, why))
    return out


def flown_aligned(window: Window, span_s: float, anchors: Anchors, sentenced: Collection[int],
                  not_taken_over: Callable[[int, int], str | None]) -> tuple[Window, Counter]:
    """The traffic window of span ``span_s`` on the scene of ``window`` (`traffic_windows.multi.aligned`, the flights
    that may be commanded: ``anchors``) as the two-tier model flies it (`flown`); by reason, the aircraft in the air at
    t0 that stay recorded (`traffic_windows.multi.NOT_COMMANDABLE`) and the taken-over aircraft it replays
    (`NO_SENTENCE`, the start's reasons)."""
    shared, recorded = aligned(window, span_s, anchors.signal_of)
    own, replayed = flown(shared, sentenced, not_taken_over)
    return own, recorded + replayed
