"""The reward of a traffic window and how it is credited to each aircraft: the multi-aircraft rules of standard GRPO
(`campaign.grpo_round.Rules`; `rules` returns them as its fields). A draw is one run of a group, and a group holds the
runs of one window.

- **Window reward** W (`window_reward`): the sum, not the mean, of the commanded aircraft's rewards in one run
  (`post.reward`). With one commanded aircraft, its own reward.
- **Random numbers**: each commanded aircraft has its own stream of the uniform numbers of the inverse-transform draw,
  seeded by the seed, the round, the window's place in the round, the aircraft's place in the window and the draw
  (`draw_numbers`; draw 0 uses the first sentence's stream, `first_numbers`).
- **Conflict credit** (`CONFLICT`; standard GRPO only): instead of W, each commanded aircraft's sentence in a draw gets
  its own reward plus the rewards of its conflict partners in that draw (`conflict_rewards`). Two commanded aircraft
  are conflict partners if they lost separation with each other in any draw of the group, whichever of them was
  responsible (`conflict_partners`). The partners are therefore the same in every draw of the group, including the
  draws where the two kept their separation. A recorded aircraft is never a partner, and it adds nothing to W either.
- **Value points in standard GRPO**: in a draw with a loss of separation, the points are the ticks a set of depths
  before each loss, after the first predicted step (`value_ticks`). At each point, every commanded aircraft of the
  window generates its continuations from numbers of its own (`value_numbers`).

Design: multi_control.md §2.2, §2.3, §3.3 (D141, D142, D221, D234, D236); post_training.md §2 (D30, D207).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

#: The credit of a sentence in standard GRPO (`MultiSettings.credit`): `WINDOW`, the window reward W (the default),
#: or `CONFLICT`, the aircraft's own reward plus its conflict partners' (module docstring).
WINDOW = "window"
CONFLICT = "conflict"
CREDITS = (WINDOW, CONFLICT)


def window_reward(rewards: Sequence[float]) -> float:
    """W: the sum of the window's commanded aircraft's rewards."""
    return float(sum(rewards))


def conflict_partners(keys: Sequence[str], others: Sequence[Sequence[str | None]]) -> list[frozenset[int]]:
    """Each commanded aircraft's conflict partners (module docstring), as indices into ``keys``.

    Thesis: P_a (design symbols.md).

    ``keys``: the window's commanded aircraft, in order. ``others[d][m]``: the key of the other aircraft in the loss of
    separation that aircraft m was responsible for in draw d (`WindowResult.other`; None: no loss). Each such pair is
    added both ways, so the aircraft that was not responsible gets the partner too. A key not in ``keys`` belongs to a
    recorded aircraft and adds no partner."""
    places = {key: m for m, key in enumerate(keys)}
    out: list[set[int]] = [set() for _ in keys]
    for draw in others:
        if len(draw) != len(keys):
            raise ValueError(f"a draw with {len(draw)} aircraft, not the window's {len(keys)}")
        for m, other in enumerate(draw):
            if other in places:
                out[m].add(places[other])
                out[places[other]].add(m)
    return [frozenset(partners) for partners in out]


def conflict_rewards(rewards: np.ndarray, partners: Sequence[frozenset[int]]) -> np.ndarray:
    """Each commanded aircraft's reward in each draw under the conflict credit.

    ``rewards`` [aircraft, draws]: each aircraft's own r (`post.reward`). The result has the same shape: each row is the
    aircraft's own r plus the r of its ``partners`` in the same draw (`conflict_partners`). Thesis: r̃_a (design
    symbols.md)."""
    if rewards.ndim != 2 or len(partners) != len(rewards):
        raise ValueError(f"rewards [aircraft, draws] with a partner set for each aircraft, not {rewards.shape} and "
                         f"{len(partners)}")
    return np.stack([rewards[m] + rewards[sorted(own)].sum(axis=0) for m, own in enumerate(partners)])


def value_ticks(losses: Sequence[int], depths: Sequence[int], start: int) -> list[int]:
    """The value points of a window's draw, in increasing order: for each loss tick in ``losses`` and each depth in
    ``depths``, the tick that many ticks before the loss, kept only if it is after the first predicted step ``start``
    (ticks of the window's grid). No loss, no point."""
    return sorted({loss - depth for loss in losses for depth in depths if loss - depth > start})


def value_numbers(seed: int, round_: int, place: int, member: int, draw: int, tick: int, k: int
                  ) -> np.random.Generator:
    """The numbers of commanded aircraft ``member``'s continuation ``k`` at the point ``tick`` of draw ``draw`` of the
    window at ``place``. The fifth seed element 2**31 keeps this stream apart from the draw streams, whose fifth
    element is 2**30 (`draw_numbers`)."""
    return np.random.default_rng([seed, round_, place, member, 1 << 31, draw, tick, k])


def first_numbers(seed: int, round_: int, place: int, member: int) -> np.random.Generator:
    """The numbers of commanded aircraft ``member``'s first sentence in the window at ``place`` of round ``round_``."""
    return np.random.default_rng([seed, round_, place, member])


def draw_numbers(seed: int, round_: int, place: int, member: int, draw: int) -> np.random.Generator:
    """The numbers of commanded aircraft ``member``'s sentence in draw ``draw`` of the window at ``place`` (standard
    GRPO). Draw 0 reuses the first sentence's stream (`first_numbers`); every other draw has a stream of its own,
    marked by the fifth seed element 2**30."""
    return (first_numbers(seed, round_, place, member) if draw == 0
            else np.random.default_rng([seed, round_, place, member, 1 << 30, draw]))


def rules(seed: int, round_: int) -> dict[str, Any]:
    """The multi-aircraft rules of standard GRPO (module docstring), as the fields of `campaign.grpo_round.Rules`."""
    return dict(reward=lambda results: window_reward([r.reward for r in results]),
                draw=lambda place, member, d: draw_numbers(seed, round_, place, member, d))
