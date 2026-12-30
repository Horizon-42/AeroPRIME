"""The windows of a round of stage D with the failed windows of the round before flown again (D302; the user,
2026-11-11: "失败窗口重跑").

A ROUND'S WINDOWS (`with_replayed`, in stage D's `Stage.draw`): the round's own draw (`multi_draw.draw_windows` with the
round's numbers), then the replayed windows (`replayed_windows`). The own draw does not change with the replay: its
windows keep their places, so each keeps its random numbers (`post.branches.first_numbers`: by place).

THE REPLAYED WINDOWS of round r (r above 0; `MultiSettings.replay_windows` above 0): the candidates are the windows of
round r − 1's OWN draw (never its replayed ones: a window is flown again at most once) with a commanded aircraft that
did not land in one of its runs (the round's record, ``speaking.unlanded``: `grpo_round.SampledRound.unlanded`). At most
``replay_windows`` of them are chosen with numbers of the replay's own (`REPLAY_STREAM`), kept in the order of their
places. Each is rebuilt from its record in round r − 1's ``round.json`` (`traffic_windows.fixed_sets.rebuilt` on the
split as the draw chose its windows, `DrawnWindows`: refused by name when the rebuilt window's record is not the stored
one), always from the file: the campaign's process, a resumed campaign and every speaking worker build the same
windows. A replayed window flies with the round's model and with the numbers of its
new place, so its runs are new ones.

The draw's record holds the count (``replayed``) in a campaign with ``replay_windows`` above 0 only: a campaign without
it writes the record it wrote before.

Design: training.md §5; multi_control.md §3.1 (D302).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection

import numpy as np

from traffic_windows.fixed_sets import SplitWindows, rebuilt
from traffic_windows.multi import Anchors
from traffic_windows.scene import Window
from ts_transformer.campaign.flyable import flown_aligned
from ts_transformer.campaign.multi_draw import takeover_rule
from ts_transformer.campaign.multi_settings import MultiSettings
from ts_transformer.campaign.round_settings import Context

#: the last word of the key of the replay's random numbers ([seed, round, `REPLAY_STREAM`]); no window has this place
#: (`post.branches.first_numbers`: [seed, round, place])
REPLAY_STREAM = 1 << 29


@dataclass(frozen=True)
class DrawnWindows(SplitWindows):
    """The train split's windows as stage D's draw chose them, to rebuild them from their records. The anchors are the
    real windows the two-tier model flies (``train["windows"]``); a window's commanded aircraft are chosen among the
    flights that may be commanded (``joinable``) and kept where the two-tier model flies them (``sentenced``: the
    flights with a closed-loop sentence; ``not_taken_over``: the start's refusal of a takeover;
    `campaign.flyable.flown_aligned`). The layer's own choice keeps every aircraft that may be commanded."""

    joinable: Anchors
    sentenced: Collection[int]
    not_taken_over: Callable[[int, int], str | None]

    @classmethod
    def of(cls, context: Context) -> DrawnWindows:
        """The train split of ``context`` (`round_settings.split_data`) as stage D's draw reads it."""
        train = context.splits["train"]
        return cls(Anchors(train["windows"]), train["signals"], context.separations, context.finals,
                   context.words.spec.step_s, {}, Anchors(train["commandable"]), train["sentences"],
                   takeover_rule(train))

    def window_of(self, anchor: Window, span_s: float) -> Window:
        """``anchor``'s window of span ``span_s`` with the commanded aircraft the two-tier model flies."""
        return flown_aligned(anchor, span_s, self.joinable, self.sentenced, self.not_taken_over)[0]


def with_replayed(windows: list[Window], drawn: dict[str, Any], context: Context, settings: MultiSettings,
                  round_: int, campaign: Path | None) -> tuple[list[Window], dict[str, Any]]:
    """The windows of round ``round_`` and the draw's record (module docstring), from the round's own draw (``windows``
    and its record ``drawn``). ``campaign``: the campaign's directory, read only for the replayed windows."""
    if not settings.replay_windows:
        return windows, drawn
    again = replayed_windows(context, settings, round_, campaign) if round_ else []
    return [*windows, *again], {**drawn, "replayed": len(again)}


def replayed_windows(context: Context, settings: MultiSettings, round_: int, campaign: Path | None) -> list[Window]:
    """The windows of round ``round_ - 1`` that round ``round_`` flies again (module docstring). Refused by name: no
    campaign directory, and a record of round ``round_ - 1`` that a campaign without the replay wrote."""
    if campaign is None:
        raise ValueError(f"round {round_} of a campaign with replay_windows {settings.replay_windows} (D302) is drawn "
                         f"with its campaign's directory: its replayed windows come from round {round_ - 1}'s record")
    path = campaign / f"round_{round_ - 1}" / "round.json"
    previous = json.loads(path.read_text(encoding="utf-8"))
    if "unlanded" not in previous["speaking"] or "replayed" not in previous["draw"]:
        raise ValueError(f"{path}: no windows that did not land (speaking.unlanded) or no count of replayed windows "
                         f"(draw.replayed): a campaign with replay_windows (D302) did not write this round")
    own = len(previous["windows"]) - previous["draw"]["replayed"]
    failed = sorted({place for place in previous["speaking"]["unlanded"] if place < own})
    rng = np.random.default_rng([settings.seed, round_, REPLAY_STREAM])
    chosen = sorted(rng.choice(len(failed), size=min(settings.replay_windows, len(failed)), replace=False).tolist())
    split = DrawnWindows.of(context)
    return [rebuilt(split, previous["windows"][failed[i]]) for i in chosen]
