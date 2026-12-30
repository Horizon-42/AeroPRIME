"""The losses of separation in a traffic window of the multi-aircraft post-training (stage D), and the aircraft
responsible for them (the answering aircraft).

The separation judge is that of the post-training with one commanded aircraft (`traffic_windows.judge.step_losses`, IFR): at a
step, every pair of the judged set, the window's commanded aircraft first. A surrounding aircraft replayed from its
record is a recorded aircraft. A loss that holds a commanded aircraft is of one pair (`classify`, `PAIRS`):

- ``commanded_commanded``: two commanded aircraft, each answering when the rules make it responsible;
- ``commanded_answers``: a commanded and a recorded aircraft, the commanded one responsible;
- ``records_kept``: a commanded and a recorded aircraft, only the recorded one responsible, and the two records kept
  their separation at that step (the same pair judged on the records, `losses_on_records`): the commanded one answers
  (the model made the loss, and the commanded aircraft is the only one that can be moved);
- ``recorded_only``: as the last, the records also losing it at that step: it earns nothing and costs nothing
  (under the setting ``recorded_losses`` ``by_rules``; under ``commanded`` the commanded one answers, below).

**Window B's anchor answers always**: in a window of kind B the anchor aircraft's start is moved, so it has no record
after its first predicted step (`has_record`). A loss with a recorded aircraft that only the recorded one is responsible
for is then ``records_kept``: the anchor answers, whatever the records did.

**On the records** (`on_records`): the commanded aircraft on their records (moved, in a compressed window) and the
recorded ones on theirs. A commanded aircraft is never "over its threshold" (`AircraftAt.last_step` false), as in the
loop, so the records and the loop are judged by the same rules.

**Every loss with a recorded aircraft** (`RECORDED_LOSSES`, a campaign's setting ``recorded_losses``; the user
2026-11-22: "d也改成不豁免 否则永远学不会避让recorded航迹", for stage C and stage D alike): ``by_rules`` (the default, every
campaign's before it) keeps the rule of the caller (stage C's `responsible`, stage D's `Answering`); ``commanded``
makes the commanded aircraft answer for every loss it has with a recorded aircraft, whatever the separation rules and
the records say (`every_recorded_loss`). A commanded aircraft over its threshold (``last_step``: one that landed,
judged once more) counts as a recorded one, except for a loss of a threshold rule judged on it that makes it
responsible (J14, J15: `traffic_scene.separation.answers_over_threshold`; the user 2026-11-23; `answers`). A loss of two
commanded aircraft keeps the caller's rule.

**Who answers in the loop** (`Answering`, the window loop's rule of who answers): of each loss, the commanded aircraft
that the rules make responsible, and the commanded one of a loss of ``records_kept``. The loop asks it only for the
aircraft that are said in that row and not silent: an aircraft in its observed rows answers for nothing, a silent one
(one that already answered for a loss: from then it says only "unchanged") never again.

Design: multi_control.md §2.4 (D144, D145, D272); post_training.md §9.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from traffic_scene.runway_schedule import Separation
from traffic_scene.separation import Loss, answers_over_threshold
from traffic_windows.recorded import Aircraft, AircraftAt
from traffic_windows.kind_names import MOVED_START
from traffic_windows.scene import Window
from traffic_windows.judge import scene_aircraft, scene_position_at, step_losses, traffic
from vocabulary.masks.procedure import Final

#: The pairs of a loss that holds a commanded aircraft (module docstring), in the order of the census.
PAIRS = ("commanded_commanded", "commanded_answers", "records_kept", "recorded_only")


@dataclass(frozen=True)
class Positions:
    """A caller's positions of a window's commanded aircraft: ``at(member, time_s)`` → the `Aircraft` of that
    aircraft at that step (`traffic_windows.recorded.Recorded.at_step`'s), or None when it is not in the air then; ``end_s`` the last
    time any of them is; ``records``: whether they are the records themselves; ``position_at(member, utc_s)`` → where it
    was at any time up to the step judged (east, north; before the positions begin, its record's), None when it was not
    in the air then (the release, `traffic_windows.judge.releases`)."""

    at: Callable[[int, float], Aircraft | None]
    end_s: float
    records: bool
    position_at: Callable[[int, float], "tuple[float, float] | None"]


def on_records(window: Window) -> Positions:
    """The commanded aircraft on their records (moved, in a compressed window), never over their thresholds (module
    docstring)."""
    records = window.commanded_all
    interval = window.scene.interval_s

    def at(member: int, time_s: float):
        record = records[member]
        if not record.start_s <= time_s <= record.end_s:
            return None
        return record.at_step(time_s, interval)._replace(last_step=False)

    return Positions(at, max(r.end_s for r in records), True, lambda member, time_s: records[member].position_at(time_s))


def has_record(window: Window, key: str) -> bool:
    """Whether ``window``'s commanded aircraft ``key`` flies on a record of its own after its first predicted step: every
    one but window B's anchor, whose start is moved (module docstring; a window has a moved start exactly when it
    is of `MOVED_START`, `traffic_windows.scene.Window`)."""
    return not (window.kind == MOVED_START and key == window.commanded.key)


def judged_step(window: Window, positions: Positions, step: int, separation: Separation, finals: Sequence[Final],
                step_s: float) -> tuple[AircraftAt, int, list[Loss]] | None:
    """The judged set of ``window``'s step ``step`` (its commanded aircraft at ``positions`` first, its recorded ones),
    the count of its commanded ones, and its losses; None when no commanded aircraft is in the air then."""
    time_s = window.step_s(step)
    present = [item for item in (positions.at(k, time_s) for k in range(len(window.commanded_all)))
               if item is not None]
    if not present:
        return None
    aircraft = scene_aircraft(AircraftAt.of(present), window.others_at(step))
    if len(aircraft) < 2:
        return aircraft, len(present), []
    members = {record.key: k for k, record in enumerate(window.commanded_all)}
    recorded = scene_position_at(window.scene)

    def position_at(key: str, time: float):                   # a commanded aircraft's None: not in the air then
        return positions.position_at(members[key], time) if key in members else recorded(key, time)

    scene = traffic(aircraft, window.scene.geometry, separation, finals, step_s, time_s=time_s, position_at=position_at)
    return aircraft, len(present), step_losses(scene, aircraft.last_step, separation, window.scene.judge)


def answers(loss: Loss, k: int, commanded: int, over: frozenset[int]) -> bool:
    """Whether aircraft ``k`` of a step's judged set (the first ``commanded`` commanded) is held to ``loss``: a
    commanded aircraft, and one in ``over`` — one that landed, judged once over its threshold
    (`window_loop.WindowLoop._judged`) — only for a threshold rule's loss on it (`answers_over_threshold`); for any
    other loss it counts as a recorded one (as an aircraft in its observed rows)."""
    return k < commanded and (k not in over or answers_over_threshold(loss, k))


def over_of(aircraft: AircraftAt, commanded: int) -> frozenset[int]:
    """The commanded aircraft of a step's judged set that are over their thresholds (landed: ``last_step``)."""
    return frozenset(k for k in range(commanded) if aircraft.last_step[k])


def classify(loss: Loss, commanded: int, over: frozenset[int] = frozenset()) -> str | None:
    """The pair of ``loss`` at a step (the first ``commanded`` of its judged set commanded, module docstring), before
    the records are read: ``recorded_only`` stands for both pairs of a loss that only the recorded aircraft is
    responsible for; None when the loss holds no commanded aircraft held to it (`answers`; ``over`` the commanded
    aircraft over their thresholds)."""
    def held(k: int) -> bool:
        return answers(loss, k, commanded, over)

    if held(loss.i) and held(loss.j):
        return "commanded_commanded"
    if not (held(loss.i) or held(loss.j)):
        return None
    return "commanded_answers" if any(held(k) for k in loss.responsible) else "recorded_only"


#: The values of the setting ``recorded_losses`` (module docstring): the caller's rule, or the commanded aircraft
#: answers for every loss with a recorded aircraft.
BY_RULES = "by_rules"
COMMANDED = "commanded"
RECORDED_LOSSES = (BY_RULES, COMMANDED)


def every_recorded_loss(rule: Callable[[Window, int, Loss, AircraftAt, int], tuple[int, ...]]
                        ) -> Callable[[Window, int, Loss, AircraftAt, int], tuple[int, ...]]:
    """The rule ``commanded`` of the setting ``recorded_losses`` (module docstring) over the caller's ``rule``: of a
    loss with one commanded aircraft held to it (`answers`), that aircraft; of a loss of two such aircraft, ``rule``'s
    answer; of a loss without one, none."""
    def answering(window: Window, step: int, loss: Loss, aircraft: AircraftAt, commanded: int) -> tuple[int, ...]:
        over = over_of(aircraft, commanded)
        held = tuple(k for k in (loss.i, loss.j) if answers(loss, k, commanded, over))
        return rule(window, step, loss, aircraft, commanded) if len(held) == 2 else held

    return answering


def recorded_losses_of(value: str) -> str:
    """The setting ``recorded_losses`` (`RECORDED_LOSSES`), refused by name when it is another value."""
    if value not in RECORDED_LOSSES:
        raise ValueError(f"recorded_losses {value!r}: one of {RECORDED_LOSSES}")
    return value


def losses_on_records(window: Window, step: int, separation: Separation, finals: Sequence[Final], step_s: float
                      ) -> frozenset[frozenset[str]]:
    """The pairs (by their keys) that lose separation at ``window``'s step ``step`` on the records (module
    docstring)."""
    judged = judged_step(window, on_records(window), step, separation, finals, step_s)
    if judged is None:
        return frozenset()
    aircraft, _, losses = judged
    return frozenset(frozenset((aircraft.keys[x.i], aircraft.keys[x.j])) for x in losses)


class Answering:
    """Thesis: "answers for" is "is responsible for" (design symbols.md).

    The multi-aircraft rule of who answers for a loss (module docstring), for the window loop: ``(window, step, loss,
    aircraft, commanded)`` → the places in ``aircraft`` (the judged set, its ``commanded`` commanded aircraft first) of
    the commanded aircraft that answer. ``separations`` and ``finals`` by airport; the losses on the records of a step
    are judged once (by the window and the step)."""

    def __init__(self, separations: Mapping[str, Separation], finals: Mapping[str, Sequence[Final]], step_s: float
                 ) -> None:
        self.separations, self.finals, self.step_s = separations, finals, step_s
        #: by (the window's id, the step): the window (so that its id is not taken again) and its losses on the records
        self._on_records: dict[tuple[int, int], tuple[Window, frozenset[frozenset[str]]]] = {}

    def __call__(self, window: Window, step: int, loss: Loss, aircraft: AircraftAt, commanded: int
                 ) -> tuple[int, ...]:
        # the pair as among commanded aircraft (a landed one too: a loss of a flown one with it is theirs, as before),
        # then only the aircraft held to it answer (`answers`: a landed one for the threshold rules on it)
        over = over_of(aircraft, commanded)
        pair = classify(loss, commanded)
        if pair != "recorded_only":
            return tuple(k for k in loss.responsible if answers(loss, k, commanded, over))
        mine = min(loss.i, loss.j)                          # the commanded one
        if not answers(loss, mine, commanded, over):
            return ()
        if (has_record(window, aircraft.keys[mine])
                and frozenset((aircraft.keys[loss.i], aircraft.keys[loss.j])) in self.records(window, step)):
            return ()
        return (mine,)                                      # the records kept their separation, or it has none

    def records(self, window: Window, step: int) -> frozenset[frozenset[str]]:
        """`losses_on_records` of ``window``'s step ``step``, judged once."""
        key = (id(window), step)
        if key not in self._on_records:
            code = window.scene.geometry.code
            self._on_records[key] = (window, losses_on_records(window, step, self.separations[code], self.finals[code],
                                                                self.step_s))
        return self._on_records[key][1]
