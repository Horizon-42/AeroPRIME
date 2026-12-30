"""Loss of separation between arrivals at one instant (multi-aircraft design §3.2).

The rules are FAA JO 7110.65BB's, encoded once in `inference.runway_schedule`; this module applies them to a set of
aircraft at one time. What the rules need that is not geometry is handed in by the caller, already computed: each
aircraft's runway in force, its position on the approach clock (metres along its runway's landing direction from the
airport's common origin: the threshold's `Separation.along_nm` less the distance still before it), its track less that
runway's course and its distance right of the runway's extended centreline (both signed), whether it is established
on its final (the caller's, by its rule of one row: post-training D92), and its CWT category (None: the record has no
type). This package does not reach the instruction language (the architecture test), so the caller measures those.

One reading of the rules (the user, 2026-11-01): the order's instrument rules as written. No visual approach clearance
(7-4-4 c) and no visual separation (7-2-1) is assumed: separation is judged only on the flights the models' own words
fly (stages C and D, the optimizer's traffic loop), so the recorded traffic's visual practice is not a reason to relax
it. The recorded traffic breaks this reading on parallel and crossing runways every hour at four of the five airports
(readout `2026-09-27_parallel_runway_separation.md`).

For each pair, by the runways in force (`Separation.relation`) and who is established:

- **in trail on one final** — both established on the same runway, or a pair separated as one: the horizontal distance
  must be at least the one-runway radar minimum (`Separation.same_nm`) and the directly-behind wake minimum (TBL 5-5-1,
  5-5-4 g); the vertical distance does not count (the order gives only radar separation on the same final approach
  course, 5-9-6 a5). The aircraft behind on the approach clock is responsible (on a tie, the one listed later).
- **dependent parallels, both established**: the diagonal minimum (5-9-6 a2 / a3) unless vertically separated; the
  aircraft behind is responsible.
- **independent parallels, both established**: none (5-9-7).
- **everything else** — not both established, runways of other directions (both established or not), a runway not
  said: the terminal radar minimum (3 NM, 5-5-4 a/b) unless vertically separated (5-5-5, 4-5-1 a). Where exactly one of
  the two is established, the other one — joining — is responsible; otherwise both are.

Separately, when an aircraft is over its threshold, the established aircraft next behind it on the
same runway (or a pair separated as one) must be at least the on-approach wake minimum behind it on the approach clock
(TBL 5-5-2, 5-5-4 h); an aircraft not yet established is left out (its place on the approach clock is not its place in the queue).
A category is None when the record has no type: in trail, such a pair is judged on the radar minimum alone and says so
(``wake_known``); at the threshold it is not judged — the caller counts those aircraft. Distances are metres; the
vertical is between the two heights as given.

`Traffic` holds its own contract: an aircraft has a position on the approach clock, a track less its course (in
[−180°, 180°]) and a distance off its centreline exactly when a runway is in force, and an established aircraft has one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from geokit import FT_M, NM_M

from traffic_scene.runway_schedule import (
    CWT_DIRECTLY_BEHIND_NM,
    DEPENDENT,
    FAA_RADAR_NM,
    FAA_VERTICAL_FT,
    INDEPENDENT,
    Separation,
)

IN_TRAIL, DIAGONAL, RADAR_OR_VERTICAL, AT_THRESHOLD = "in_trail", "diagonal", "radar_or_vertical", "at_threshold"
#: The relation of a pair one of which has no runway in force yet (beside `runway_schedule`'s five).
NO_RUNWAY = "no_runway"


@dataclass(frozen=True)
class Traffic:
    """The aircraft in the scene at one instant (only those that count: present and not ended)."""

    e_m: np.ndarray                     # [N] airport frame
    n_m: np.ndarray                     # [N]
    height_m: np.ndarray                # [N]
    runway: tuple[str | None, ...]      # the runway in force; None before one is said
    along_m: np.ndarray                 # [N] position on the approach clock; NaN where no runway is in force
    track_minus_course_deg: np.ndarray  # [N] its track less its runway's course, −180–180° (+: turned right); NaN: no runway
    right_of_course_m: np.ndarray       # [N] its distance right of its runway's extended centreline; NaN: no runway
    established: np.ndarray             # [N] bool: established on the final of its runway in force
    category: tuple[str | None, ...]    # CWT category; None: the record has no type

    def __post_init__(self) -> None:
        count = len(self.e_m)
        if not all(len(field) == count for field in (self.n_m, self.height_m, self.runway, self.along_m,
                                                        self.track_minus_course_deg, self.right_of_course_m,
                                                        self.established, self.category)):
            raise ValueError("every field of a Traffic holds one value per aircraft")
        said = np.array([runway is not None for runway in self.runway], dtype=bool)
        if not all(np.array_equal(said, np.isfinite(field))
                   for field in (self.along_m, self.track_minus_course_deg, self.right_of_course_m)):
            raise ValueError("an aircraft is on the approach clock, and has a track and a distance off its runway's "
                             "course, exactly when a runway is in force")
        if np.any(np.abs(self.track_minus_course_deg[said]) > 180.0):
            raise ValueError("a track less its course lies in [-180, 180] degrees")
        if np.any(np.asarray(self.established, dtype=bool) & ~said):
            raise ValueError("an established aircraft has a runway in force")

    def take(self, index: Sequence[int]) -> Traffic:
        """The aircraft ``index`` (places, in that order): each one's values, computed for it alone (multi-aircraft
        control D189 (1): a scene seen from each of its aircraft is one scene reordered)."""
        i = np.asarray(index, dtype=np.int64)
        return Traffic(e_m=self.e_m[i], n_m=self.n_m[i], height_m=self.height_m[i],
                       runway=tuple(self.runway[k] for k in i), along_m=self.along_m[i],
                       track_minus_course_deg=self.track_minus_course_deg[i],
                       right_of_course_m=self.right_of_course_m[i], established=np.asarray(self.established)[i],
                       category=tuple(self.category[k] for k in i))

    @staticmethod
    def joined(parts: Sequence[Traffic]) -> Traffic:
        """Several scenes' aircraft as one scene, in order (D189 (1): a scene with aircraft added, computed for them
        alone)."""
        def joined(name: str) -> Any:
            if name in ("runway", "category"):
                return tuple(v for part in parts for v in getattr(part, name))
            return np.concatenate([np.asarray(getattr(part, name)) for part in parts])

        return Traffic(**{name: joined(name) for name in ("e_m", "n_m", "height_m", "runway", "along_m",
                                                          "track_minus_course_deg", "right_of_course_m", "established",
                                                          "category")})


@dataclass(frozen=True)
class Loss:
    """``i < j`` index the pair in `Traffic` order, except at the threshold, where ``i`` is the leader over it and ``j``
    its follower. ``wake_known`` is False only in trail with a category unknown (the other kinds need none)."""

    i: int
    j: int
    kind: str                           # IN_TRAIL, DIAGONAL, RADAR_OR_VERTICAL or AT_THRESHOLD
    relation: str                       # `runway_schedule`'s relation of the two runways in force, or NO_RUNWAY
    required_m: float                   # the horizontal (or, at the threshold, along-clock) minimum
    distance_m: float                   # the horizontal (or along-clock) distance found
    vertical_m: float
    responsible: tuple[int, ...]
    wake_known: bool


def _wake_m(table: dict[tuple[str, str], float], leader: str | None, follower: str | None) -> tuple[float, bool]:
    if leader is None or follower is None:
        return 0.0, False
    return table.get((leader, follower), 0.0) * NM_M, True     # a blank cell of the table sets no wake minimum


def in_trail_m(separation: Separation, ahead: str | None, behind: str | None) -> tuple[float, bool]:
    """In trail on one final (both established on one runway, or a pair separated as one): the horizontal minimum — the
    one-runway radar minimum or the directly-behind wake minimum (TBL 5-5-1, 5-5-4 g), whichever is larger — and whether
    both categories are known (unknown: the radar minimum alone)."""
    wake, known = _wake_m(CWT_DIRECTLY_BEHIND_NM, ahead, behind)
    return max(separation.same_nm * NM_M, wake), known


@dataclass(frozen=True)
class Judged:
    """One pair judged at an instant (`judged_pairs`), lost or not: `Loss`'s fields, whether the pair has lost
    separation (decided by the comparisons `losses` has always made) and its MARGIN — the larger of the horizontal
    distance over the horizontal minimum and, where vertical separation counts, the vertical distance over the vertical
    minimum: lost exactly when under 1, to rounding (multi-aircraft design §6.6 step 8 item 9, the go-around's reward)."""

    i: int
    j: int
    kind: str
    relation: str
    required_m: float
    distance_m: float
    vertical_m: float
    responsible: tuple[int, ...]
    wake_known: bool
    lost: bool
    margin: float

    def loss(self) -> Loss:
        return Loss(self.i, self.j, self.kind, self.relation, self.required_m, self.distance_m, self.vertical_m,
                    self.responsible, self.wake_known)


@dataclass(frozen=True)
class PairRule:
    """The rule that judges one pair (module docstring), by the two runways in force, who is established and who is
    ahead: its kind, the runways' relation, the horizontal (in trail: horizontal) minimum, whether vertical separation
    counts, the responsible ones (0: the first of the pair, 1: the second) and whether the wake categories are known."""

    kind: str
    relation: str
    required_m: float
    vertical: bool
    responsible: tuple[int, ...]
    wake_known: bool


def pair_rule(separation: Separation, runway_i: str | None, runway_j: str | None, established_i: bool,
              established_j: bool, i_ahead: bool, category_i: str | None, category_j: str | None) -> PairRule | None:
    """The rule of the pair (i, j) (module docstring); None where the rules leave it alone (independent parallels both
    established). ``i_ahead``: i is ahead of j on the approach clock (a tie: i ahead). The one definition the judge
    (`judged_pairs`) and the separation mask (`vocabulary.masks.separation`) read."""
    relation = separation.relation(runway_i, runway_j) if runway_i is not None and runway_j is not None else NO_RUNWAY
    both = bool(established_i and established_j)            # established: a runway is in force
    ahead, behind = (0, 1) if i_ahead else (1, 0)
    if both and separation.one_runway(runway_i, runway_j):
        categories = (category_i, category_j)
        required, known = in_trail_m(separation, categories[ahead], categories[behind])
        return PairRule(IN_TRAIL, relation, required, False, (behind,), known)
    if both and relation == INDEPENDENT:
        return None
    if both and relation == DEPENDENT:
        return PairRule(DIAGONAL, relation, separation.diagonal_nm[frozenset((runway_i, runway_j))] * NM_M, True,
                        (behind,), True)
    if established_i != established_j:
        responsible = (1,) if established_i else (0,)
    else:
        responsible = (0, 1)
    return PairRule(RADAR_OR_VERTICAL, relation, FAA_RADAR_NM * NM_M, True, responsible, True)


def judged_pairs(traffic: Traffic, separation: Separation) -> list[Judged]:
    """Every pair judged at this instant (module docstring), lost or not; a pair the rules leave alone (independent
    parallels both established) is not here."""
    vertical_min_m = FAA_VERTICAL_FT * FT_M
    out = []
    count = len(traffic.e_m)
    for i in range(count):
        for j in range(i + 1, count):
            rule = pair_rule(separation, traffic.runway[i], traffic.runway[j], bool(traffic.established[i]),
                             bool(traffic.established[j]), bool(traffic.along_m[i] >= traffic.along_m[j]),
                             traffic.category[i], traffic.category[j])
            if rule is None:
                continue
            horizontal = math.hypot(traffic.e_m[j] - traffic.e_m[i], traffic.n_m[j] - traffic.n_m[i])
            vertical = abs(float(traffic.height_m[j] - traffic.height_m[i]))
            if rule.vertical:
                lost = horizontal < rule.required_m and vertical < vertical_min_m
                margin = max(horizontal / rule.required_m, vertical / vertical_min_m)
            else:
                lost, margin = horizontal < rule.required_m, horizontal / rule.required_m
            out.append(Judged(i, j, rule.kind, rule.relation, rule.required_m, horizontal, vertical,
                              tuple((i, j)[k] for k in rule.responsible), rule.wake_known, lost, margin))
    return out


def losses(traffic: Traffic, separation: Separation) -> list[Loss]:
    """Every pair that has lost separation at this instant (module docstring)."""
    return [pair.loss() for pair in judged_pairs(traffic, separation) if pair.lost]


def margins(pairs: Sequence[Judged], count: int) -> np.ndarray:
    """``[count]``: each aircraft's tightest margin over the judged ``pairs`` it is in (`Judged.margin`), inf where it is
    in none."""
    out = np.full(count, math.inf)
    for pair in pairs:
        out[pair.i] = min(out[pair.i], pair.margin)
        out[pair.j] = min(out[pair.j], pair.margin)
    return out


def next_ahead(scene: Traffic, k: int, separation: Separation) -> int | None:
    """The aircraft next ahead of ``k`` on the approach clock, on its runway or one separated as one (a runway in force),
    established or not (the speed mask's leader, ts post-training D92; `next_behind` is the judge's follower)."""
    runway = scene.runway[k]
    ahead = [j for j in range(len(scene.e_m))
             if j != k and scene.runway[j] is not None and separation.one_runway(runway, scene.runway[j])
             and scene.along_m[j] > scene.along_m[k]]
    return min(ahead, key=lambda j: scene.along_m[j]) if ahead else None


def next_behind(traffic: Traffic, leader: int, separation: Separation) -> int | None:
    """The established aircraft next behind ``leader`` on the approach clock, on its runway or one separated as one."""
    runway = traffic.runway[leader]
    behind = [k for k in range(len(traffic.e_m))
              if k != leader and traffic.established[k] and separation.one_runway(runway, traffic.runway[k])
              and traffic.along_m[k] < traffic.along_m[leader]]
    return max(behind, key=lambda k: traffic.along_m[k]) if behind else None


def step_losses(traffic: Traffic, over_threshold: Iterable[int], separation: Separation) -> list[Loss]:
    """Every loss of separation at one instant, each with its two aircraft and the ones the rules make responsible: the
    pairs lost (`losses`), then, behind each aircraft over its threshold now (the indices ``over_threshold``), the
    on-approach wake minimum (`wake_at_threshold`). A caller applies its own rule of who answers."""
    return step_judged(traffic, over_threshold, separation)[1]


def step_judged(traffic: Traffic, over_threshold: Iterable[int], separation: Separation
                ) -> tuple[list[Judged], list[Loss]]:
    """Every pair judged at one instant (`judged_pairs`: lost or not, each with its margin) and the instant's losses
    (`step_losses`), the pairs judged once."""
    pairs = judged_pairs(traffic, separation)
    found = [pair.loss() for pair in pairs if pair.lost]
    for leader in over_threshold:
        loss = wake_at_threshold(traffic, int(leader), separation)
        if loss is not None:
            found.append(loss)
    return pairs, found


def wake_at_threshold(traffic: Traffic, leader: int, separation: Separation) -> Loss | None:
    """``leader`` is over its threshold now: the established aircraft next behind it on the same runway (or a pair
    separated as one) must be the on-approach wake minimum behind it on the approach clock (TBL 5-5-2, 5-5-4 h)."""
    follower = next_behind(traffic, leader, separation)
    if follower is None:
        return None
    runway = traffic.runway[leader]
    required, known = _wake_m(separation.wake_nm, traffic.category[leader], traffic.category[follower])
    gap = float(traffic.along_m[leader] - traffic.along_m[follower])
    if not known or gap >= required:
        return None
    vertical = abs(float(traffic.height_m[follower] - traffic.height_m[leader]))
    return Loss(leader, follower, AT_THRESHOLD, separation.relation(runway, traffic.runway[follower]), required, gap,
                vertical, (follower,), True)
