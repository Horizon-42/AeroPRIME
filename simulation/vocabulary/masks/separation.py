"""The separation mask: a feasibility mask of a caller on the heading, altitude, angle and speed columns of a commanded
aircraft, from the other aircraft of its scene. It replaces the speed mask in a campaign whose `masks.speed` setting
is `IFR_SEPARATION` (`vocabulary.masks.speed.SPEED_MASKS`), and is flown with the procedure rules
`final-intercept-missed` only (the window loop refuses another set).

THE RULE. For a commanded aircraft that draws a row (not its first predicted step), once the row's runway word is
drawn: each candidate row (heading h, altitude a, angle f, speed s) is predicted over the horizon (`Context.times_s`:
Δ, 2Δ, …, H) and judged against each other aircraft at each of those times by the separation rules
(`traffic_scene.separation.pair_rule`, the judge's one definition; the on-approach wake minimum at a leader's threshold
crossing too). A row is *lost* when some pair it answers for loses separation at some time.

THE ORDER. The three groups of columns — heading, vertical (altitude and angle), speed — are restricted in an order:
heading, vertical, speed (`HEADING_FIRST`); for an aircraft established on the final of its runway at the start of the
row and not in a go-around, speed, vertical, heading (`SPEED_FIRST`: in trail on one final the heights do not count,
and a controller spaces aircraft on the final by speed).

THE TIERS. Tier k frees the first k groups of the order to avoid the loss and holds the others "unchanged"; the heading
column, drawn first, is free in every tier. A heading word is permitted when some row under the tier's freedom (its
words among those the other masks and the grammar permit) is not lost; the tier is the first one under which some
permitted heading word remains (the tiers are named by their free groups, `TIERS`). Under `HEADING_FIRST`:

- tier "heading": h permitted ⇔ (h, unchanged, unchanged, unchanged) is not lost;
- tier "heading-vertical": ⇔ some (a, f) makes (h, a, f, unchanged) not lost;
- tier "heading-vertical-speed": ⇔ some (a, f, s) makes (h, a, f, s) not lost.

Under `SPEED_FIRST`: tier "speed": h permitted ⇔ some s makes (h, unchanged, unchanged, s) not lost; tier
"speed-vertical": ⇔ some (a, f, s) makes (h, a, f, s) not lost (freeing the heading too changes nothing more). No tier:
no word of the row is masked (`FALLBACK`, counted by the caller); on the final this is a go-around instead (THE FINAL).

The later columns are masked after the words drawn before them, the tier's freedom kept: a permitted ⇔ some f (and,
where speed is free, some s; else "unchanged") makes the row not lost; f likewise; s permitted ⇔ (h, a, f, s) is not
lost. "Some" is sought among the words the other masks and the grammar permit (the (a, f) pairs the grammar takes
after the row's runway word, among the aircraft's other masks of the later columns), so every permitted word has a
lawful completion that is not lost, and no column is left without a word.

WHO ANSWERS. A pair counts when the commanded aircraft is responsible for it by the rules; with a partner that
``Partners.either`` marks (a recorded aircraft under stage D's rule, `multi.separation.Answering`) also when only the
partner is responsible. Stage D's exception (no loss where the two records lost separation too) is not read: the mask
reads no future of a record. A pair with another commanded aircraft counts only where both are established
(`Partners.established_only`; the rules then make the one behind responsible: the in-trail and the diagonal minimum);
a pair with a recorded aircraft counts in every phase. An aircraft in a go-around (G true after the row's runway word)
answers for every pair, with a commanded partner as with a recorded one, also where only the partner is responsible
(the caller sets the flags). The judge and the reward are not changed.

THE PREDICTION (stated approximations: no wind, no turn onset, the angle at once, constant rates, the other aircraft
on straight lines, the other commanded aircraft toward their speed words before the row). The commanded aircraft: its
track turns from the present one toward the word's (relative to the course of the runway in force after the row's
runway word) at the executor's largest turn rate (`VocabularySpec.turn_rate_max_deg_s`), the shorter way; its ground
speed moves toward the word's at `speed_accel_max_mps2` ("unspecified": the caller's ``unspecified_mps``, the
executor's speed of it; NaN: the present speed held); its height moves at the angle class's nominal angle over the
ground speed until it reaches the level ("no level-off": no level). "Unchanged" is the word in force. Its position is
the exact integral of its velocity, piece by piece (the turn, the change of speed, the rest: `RowJudge::path`). Each
other aircraft (`predict_partners`): its track and vertical speed held, its ground speed moving toward its target
(NaN: held), its runway and G held; it leaves the scene once it crosses its threshold. Only the present state is read:
no record's future, and no aircraft that joins the scene later.

THE FINAL. JO 7110.65BB 5-7-1 b4 assigns no speed adjustment "Inside the final approach fix on final or a point 5 miles
from the runway, whichever is closer to the runway" (the cutoff); an altitude is assigned only until established
(4-8-1 b2); a spacing lost on the final is resolved by a go-around (3-8-1, 4-8-1, 5-9-3; the texts:
`docs/literature/final_approach_spacing/`). For an aircraft established on the final of its runway at the start of the
row and out of a go-around, the runway column runs the heading column's search under the runway word "unchanged"
(with the later columns' masks under it). A *conflict*: the row with every word "unchanged" loses a separation it
answers for.

- In a conflict inside the cutoff, the go-around is due.
- In a conflict outside the cutoff with a lawful speed that saves it, the row is held: the runway column permits only
  "unchanged" and "go-around" (`GO_AROUND_HELD`: no sidestep to another runway), and after "unchanged" the heading,
  altitude and angle columns only "unchanged", the speed column the speeds that keep the row from being lost (the tier
  "speed", `RowCheck.held`).
- Without a conflict, the tiers of `SPEED_FIRST`.
- Where none of these finds a safe row (no saving speed in a conflict, no tier without one), the go-around is due.

A due go-around: the runway column permits only "go-around" (`RowCheck.go_around_due`). Where the other masks and the
grammar do not permit it (the most go-arounds, past the DA point), the row is not masked at all, and counted.

THE GO-AROUND. From the row that says it, the heading, the vertical and the speed are free, the order `HEADING_FIRST`
(the go-around clears the approach: 4-8-1 "CANCEL APPROACH CLEARANCE (additional instructions as necessary)", 5-9-11
"lateral separation via divergence"). Under the missed approach altitude M (`masks.base` `under_level`, the reading the
procedure masks' rule 14 shares) a row in a go-around is not judged: the procedure masks permit only the heading
"unchanged" and the climb (rules 13, 14), and the speed is not managed (a straight climb may still lose a separation
ahead). At or above M: the tiers, heading first.

The prior's inputs are not changed: the mask is the caller's, and the prior does not know what it means.

WHERE IT IS COMPUTED. This module holds what the rules and the words are: the pair rules as tables by partner
(`pair_rule`, the judge's one definition, kept by `Context.partner_rules` for each pair of runways and categories) and
each word's target (the word tables of `Context`). Everything the mask decides is computed in C++
(`vocabulary._masks_cpp`, `cpp/src/separation/separation.cpp`): the airport's `Scene` (made once by `Context`) predicts
the other aircraft; a row's `RowJudge` resolves the words' targets for the aircraft, chooses the order, predicts its
path under the row's words, says whether a row is lost, and masks the columns — the lawful completions sought with the
grammar's C++ (`column_mask`), the tier chosen by the heading column (`column_masks`: one call per column for a batch).

Design: training.md §5; notes/separation_mask.zh.md; notes/go_around_height.zh.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from geokit import FT_M, NM_M

from traffic_scene.final import ESTABLISHED_MAX_ANGLE_DEG, ESTABLISHED_OUTER_M, OUTSIDE_SCALE
from traffic_scene.runway_schedule import FAA_VERTICAL_FT, Separation
from traffic_scene.separation import pair_rule
from vocabulary import _masks_cpp as cpp
from vocabulary.airport import AirportGeometry
from vocabulary.grammar import InForce, column_words, vocabulary
from vocabulary.masks.procedure import Final
from vocabulary.spec import ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M
from vocabulary.words import ALTITUDE, ANGLE, COLUMNS, HEADING, RUNWAY, SPEED, UNCHANGED, Words

#: The horizon H of the prediction (s; within 60–120 s): a whole number of
#: instruction steps for Δ = 2, 4 and 8 s. A constant, not a campaign setting: every reader of a campaign (the Solve
#: view's backend too) flies under it without being told.
HORIZON_S = 96.0
#: The groups of columns in the orders of restriction (module docstring).
HEADING_GROUP, VERTICAL_GROUP, SPEED_GROUP = "heading", "vertical", "speed"
HEADING_FIRST = (HEADING_GROUP, VERTICAL_GROUP, SPEED_GROUP)
SPEED_FIRST = (SPEED_GROUP, VERTICAL_GROUP, HEADING_GROUP)
#: The tiers by their free groups (module docstring), and the row with no tier (nothing masked); `TIERS` their order in
#: a count (`WindowResult.separation_tier_rows`).
FALLBACK = "none"
TIERS = ("heading", "heading-vertical", "heading-vertical-speed", "speed", "speed-vertical", FALLBACK)
_VERTICAL_MIN_M = FAA_VERTICAL_FT * FT_M
#: The constants of the rules as the C++ reads them (each defined where it is imported from).
_RULES = {"max_angle_deg": ESTABLISHED_MAX_ANGLE_DEG, "outer_m": ESTABLISHED_OUTER_M, "outside_scale": OUTSIDE_SCALE,
          "vertical_min_m": _VERTICAL_MIN_M, "speed_control_m": ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M}
#: What the runway column did to a row (`runway_masks`): not due, go-around forced, due but not permitted, held (a
#: conflict a speed saves: only "unchanged" or "go-around").
GO_AROUND_NOT_DUE, GO_AROUND_FORCED, GO_AROUND_NOT_PERMITTED, GO_AROUND_HELD = (
    cpp.GO_AROUND_NOT_DUE, cpp.GO_AROUND_FORCED, cpp.GO_AROUND_NOT_PERMITTED, cpp.GO_AROUND_HELD)


@dataclass(frozen=True)
class Context:
    """What predicting and judging reads, the same for every aircraft of a loop: the vocabulary ``words``, the airport's
    ``geometry``, ``finals`` (one for each candidate) and ``separation``, and the times of the judgement ``times_s``
    (Δ, 2Δ, …, H). Every candidate runway is on ``separation``'s approach clock (`traffic_windows.runways`
    `airport_separation` puts them all there)."""

    words: Words
    geometry: AirportGeometry
    finals: Sequence[Final]
    separation: Separation
    times_s: np.ndarray
    #: the airport's C++ scene (`__post_init__`)
    scene: cpp.Scene = field(init=False, repr=False, compare=False)
    #: the rules of a partner by (own runway, its runway, own category, its category, either, established_only)
    #: (`partner_rules`), kept as first asked
    _partner_rules: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    #: the rule tables of a row's partners by (own runway, own category, their runways, categories, either and
    #: established_only) (`rules_of`), kept as first asked
    _rules_of: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """The airport's C++ scene: the rules, the judged times, the executor's rates, each runway's final, course and
        threshold on the approach clock, and the word tables of the columns, indexed by word + 1 (index 0, "unchanged",
        resolved for each row by the row's judge): each heading class's angle from the course, each speed word's speed
        (NaN: "unspecified"), each altitude word's level (NaN: "no level-off"), each angle word's slope (tan,
        descending positive)."""
        words, candidates = self.words, self.geometry.candidates

        def table(column: int, value) -> np.ndarray:
            later = [int(w) for w in column_words(column, words, len(candidates)) if w != UNCHANGED]
            if later != list(range(len(later))):
                raise ValueError(f"column {column}'s words are not 0, 1, …")
            return np.array([np.nan] + [value(w) for w in later], dtype=np.float64)

        nan = lambda v: math.nan if v is None else v
        scene = cpp.Scene(
            vocabulary=vocabulary(words), rules=_RULES, times_s=self.times_s, accel_mps2=words.spec.speed_accel_max_mps2,
            turn_rate_deg_s=words.spec.turn_rate_max_deg_s, elevation_m=self.geometry.elevation_m,
            finals=np.array([final.values() for final in self.finals], dtype=np.float64),
            course_deg=np.array([c.course_deg for c in candidates], dtype=np.float64),
            threshold_clock_m=np.array([self.separation.threshold_clock_m(c.ident) for c in candidates]),
            words={"heading_relative_deg": table(HEADING, words.heading_relative_deg),
                   "speed_mps": table(SPEED, lambda w: nan(words.speed_mps(w))),
                   "level_m": table(ALTITUDE, lambda w: nan(words.altitude_level_m(w))),
                   "slope": np.tan(np.radians(table(ANGLE, words.angle_deg)))},
            speed_unspecified=words.speed_unspecified)
        object.__setattr__(self, "scene", scene)

    def partner_rules(self, own_runway: str, runway: str | None, own_category: str | None, category: str | None,
                      either: bool, established_only: bool
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        """The rules of a pair (the commanded aircraft on ``own_runway``, the other on ``runway``): ``[8]`` each by the
        case 4·(own established) + 2·(its established) + (own ahead) — the minimum (inf where the rules leave the pair
        alone), whether the heights count, whether the commanded aircraft answers for it (responsible, or ``either``
        and the other is; with ``established_only`` only where both are established; module docstring, WHO ANSWERS);
        the wake minimum
        behind the other when it leads on one runway (NaN: none); whether it can stand between (on a runway separated
        as one)."""
        key = (own_runway, runway, own_category, category, either, established_only)
        if key not in self._partner_rules:
            required, heights = np.full(8, np.inf), np.zeros(8, dtype=bool)
            answered = np.zeros(8, dtype=bool)
            for index in range(8):
                rule = pair_rule(self.separation, own_runway, runway, bool(index & 4), bool(index & 2),
                                 bool(index & 1), own_category, category)
                if rule is not None:
                    required[index], heights[index] = rule.required_m, rule.vertical
                    answered[index] = ((0 in rule.responsible or (either and 1 in rule.responsible))
                                       and not (established_only and (index & 6) != 6))
            between = runway is not None and self.separation.one_runway(own_runway, runway)
            wake = math.nan
            if between and category is not None and own_category is not None:
                wake = self.separation.wake_nm.get((category, own_category), 0.0) * NM_M
            self._partner_rules[key] = (required, heights, answered, wake, between)
        return self._partner_rules[key]

    def rules_of(self, own_runway: str, own_category: str | None, partners: Partners
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The rule tables of a row's ``partners`` (`partner_rules` of each, in their order), as `RowJudge` reads them:
        ``[J, 8]`` the minimum, whether the heights count and whether the commanded aircraft answers; ``[J]`` the wake
        minimum and whether it can stand between. The same partners recur row after row: kept as first asked."""
        key = (own_runway, own_category, partners.runway, partners.category, partners.either,
               partners.established_only)
        if key not in self._rules_of:
            rules = [self.partner_rules(own_runway, runway, own_category, category, either, established)
                     for runway, category, either, established in zip(
                         partners.runway, partners.category, partners.either, partners.established_only)]
            self._rules_of[key] = (np.array([r[0] for r in rules], dtype=np.float64).reshape(-1, 8),
                                   np.array([r[1] for r in rules], dtype=bool).reshape(-1, 8),
                                   np.array([r[2] for r in rules], dtype=bool).reshape(-1, 8),
                                   np.array([r[3] for r in rules], dtype=np.float64),
                                   np.array([r[4] for r in rules], bool))
        return self._rules_of[key]

    @staticmethod
    def times(interval_s: float, horizon_s: float) -> np.ndarray:
        """Δ, 2Δ, …, H; refused unless H is a whole number of steps of Δ."""
        steps = horizon_s / interval_s
        if not (horizon_s > 0.0 and abs(steps - round(steps)) < 1e-9):
            raise ValueError(f"separation horizon {horizon_s:g} s is not a whole number of {interval_s:g} s steps")
        return interval_s * np.arange(1, int(round(steps)) + 1, dtype=np.float64)


def _flags(values) -> tuple[bool, ...]:
    return tuple(bool(v) for v in np.asarray(values, dtype=bool))


@dataclass(frozen=True)
class Partners:
    """The other aircraft of one commanded aircraft's scene: ``predicted`` at the judged times (`predict_partners`,
    the C++ `PredictedPartners`: positions, positions on the approach clock, established, present, threshold crossings),
    and ``[J]`` runways, categories, ``either`` (the commanded aircraft answers for a loss with it when either is
    responsible) and ``established_only`` (it answers for a loss with it only where both are established)."""

    predicted: cpp.PredictedPartners
    runway: tuple[str | None, ...]
    category: tuple[str | None, ...]
    either: tuple[bool, ...]
    established_only: tuple[bool, ...]

    def __len__(self) -> int:
        return len(self.runway)

    def take(self, index: Sequence[int], either: np.ndarray, established_only: np.ndarray) -> Partners:
        """The aircraft ``index`` (places, in that order) of these, with their ``either`` and ``established_only`` (a
        row's partners taken from its whole window predicted once: each aircraft's prediction is its own alone)."""
        i = [int(j) for j in index]
        if any(len(_flags(f)) != len(i) for f in (either, established_only)):
            raise ValueError("either and established_only: one for each aircraft taken")
        return Partners(self.predicted.take(np.array(i, dtype=np.int64)), tuple(self.runway[j] for j in i),
                        tuple(self.category[j] for j in i), _flags(either), _flags(established_only))


def predict_partners(context: Context, at: np.ndarray, track_deg: np.ndarray, ground_speed_mps: np.ndarray,
                     vertical_mps: np.ndarray, target_mps: np.ndarray, runway_index: np.ndarray, go_around: np.ndarray,
                     category: Sequence[str | None], either: np.ndarray, established_only: np.ndarray
                     ) -> Partners:
    """The other aircraft ``at`` ``[J, 3]`` (e, n, MSL height) predicted (module docstring; `_masks_cpp.Scene.predict`):
    their present tracks, ground and vertical speeds, speed targets (NaN: the present speed held), runways (−1: none)
    and G, with their ``either`` and ``established_only`` (`Partners`)."""
    runway_index = np.asarray(runway_index, dtype=np.int64)
    predicted = context.scene.predict(
        at=np.asarray(at, dtype=np.float64).reshape(-1, 3), track_deg=np.asarray(track_deg, dtype=np.float64),
        ground_speed_mps=np.asarray(ground_speed_mps, dtype=np.float64),
        vertical_mps=np.asarray(vertical_mps, dtype=np.float64), target_mps=np.asarray(target_mps, dtype=np.float64),
        runway=runway_index, go_around=np.asarray(go_around, dtype=bool))
    candidates = context.geometry.candidates
    runways = tuple(candidates[r].ident if r >= 0 else None for r in runway_index.tolist())
    return Partners(predicted, runways, tuple(category), _flags(either), _flags(established_only))


@dataclass(frozen=True)
class Own:
    """The commanded aircraft at the start of its row: its position ``at`` (e, n, MSL height), its present track and
    ground speed, its category, the runway and G in force after the row's runway word, its words in force before the
    row, and its speed under "unspecified" (`unspecified_mps`, NaN: none published)."""

    at: np.ndarray
    track_deg: float
    ground_speed_mps: float
    category: str | None
    runway: int
    go_around: bool
    in_force: InForce
    unspecified_mps: float


@dataclass
class RowCheck:
    """The separation mask of one commanded aircraft's row (module docstring): its C++ judge (`_masks_cpp.RowJudge`),
    which holds the row's words in force, order and tier, computes each path when first asked and keeps it for the
    row, and masks the columns (`column_masks`); ``either``-marked partners answered for when either is responsible."""

    context: Context
    own: Own
    partners: Partners

    def __post_init__(self) -> None:
        own, context, partners = self.own, self.context, self.partners
        if own.runway < 0:
            raise ValueError("the separation mask needs a runway in force after the row's runway word")
        required_m, heights_count, answered, wake_m, between = context.rules_of(
            context.geometry.candidates[own.runway].ident, own.category, partners)
        in_force = own.in_force
        self._judge = cpp.RowJudge(
            scene=context.scene, partners=partners.predicted, runway=own.runway,
            at=np.asarray(own.at, dtype=np.float64), track_deg=own.track_deg, ground_speed_mps=own.ground_speed_mps,
            go_around=own.go_around,
            in_force=(in_force.runway, in_force.go_around, in_force.heading, in_force.speed, in_force.altitude,
                      in_force.angle),
            unspecified_mps=own.unspecified_mps,
            required_m=required_m, heights_count=heights_count, answered=answered, wake_m=wake_m, between=between)

    @property
    def order(self) -> tuple[str, str, str]:
        """The order of restriction of the row (module docstring)."""
        return SPEED_FIRST if self._judge.speed_first else HEADING_FIRST

    @property
    def tier(self) -> str | None:
        """The row's tier (`TIERS`), chosen by the heading column's mask; None before it, without other aircraft, or
        in a go-around under the missed approach altitude (nothing judged, nothing counted)."""
        freed = self._judge.tier
        if freed < 0:
            return None
        return "-".join(self.order[:freed]) if freed else FALLBACK

    def path(self, heading: int, speed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(e_m, n_m, track_deg)`` ``[K]``: the commanded aircraft's predicted path under (``heading``, ``speed``) at
        the judged times (`_masks_cpp.RowJudge.path`)."""
        return self._judge.path(heading, speed)

    def lost(self, heading: int, altitude: int, angle: int, speed: int) -> bool:
        """Whether the row (``heading``, ``altitude``, ``angle``, ``speed``) loses a separation it answers for."""
        return self._judge.lost(heading, altitude, angle, speed)

    def go_around_due(self, later: Mapping[int, np.ndarray], height_m: float) -> bool:
        """Whether the go-around is due (module docstring, THE FINAL), for a check made with the runway word
        "unchanged": ``later`` the other masks of the heading to speed columns under that word (each its column's
        words), ``height_m`` the height above E (`runway_masks` for this row alone, every runway word permitted). Runs
        the heading column's search."""
        width = len(column_words(RUNWAY, self.context.words, len(self.context.geometry.candidates)))
        _, states = runway_masks([self], [0], np.ones((1, width), dtype=bool),
                                 {c: np.asarray(m, dtype=bool)[None] for c, m in later.items()}, np.array([height_m]))
        return bool(states[0] == GO_AROUND_FORCED)

    @property
    def held(self) -> bool:
        """The row is held — heading and height "unchanged", the speed free (chosen by the heading column)."""
        return self._judge.held

    # ---- one row's masks (`column_masks` for a batch of one): ``permitted`` the column's words the other masks
    # permit, ``later`` the aircraft's other masks of the later columns, ``height_m`` its height above E
    def heading_mask(self, runway_word: int, height_m: float, permitted: np.ndarray, later: Mapping[int, np.ndarray]
                     ) -> np.ndarray:
        return self._column(HEADING, [runway_word], height_m, permitted, later)

    def altitude_mask(self, runway_word: int, heading: int, height_m: float, permitted: np.ndarray,
                      later: Mapping[int, np.ndarray]) -> np.ndarray:
        return self._column(ALTITUDE, [runway_word, heading], height_m, permitted, later)

    def angle_mask(self, heading: int, altitude: int, permitted: np.ndarray) -> np.ndarray:
        return self._column(ANGLE, [UNCHANGED, heading, altitude], math.nan, permitted, {})

    def speed_mask(self, heading: int, altitude: int, angle: int, permitted: np.ndarray) -> np.ndarray:
        return self._column(SPEED, [UNCHANGED, heading, altitude, angle], math.nan, permitted, {})

    def _column(self, column: int, said: list[int], height_m: float, permitted: np.ndarray,
                later: Mapping[int, np.ndarray]) -> np.ndarray:
        return column_masks([self], [0], column, np.array([said]), np.asarray(permitted, dtype=bool)[None],
                            {c: np.asarray(m, dtype=bool)[None] for c, m in later.items()}, np.array([height_m]))[0]


def runway_masks(checks: Sequence[RowCheck], rows: Sequence[int], permitted: np.ndarray,
                 later: Mapping[int, np.ndarray], height_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The runway column for a batch (module docstring, THE FINAL): ``[B, words]`` the mask (only "go-around" where it
    is due and ``permitted``; only "unchanged" and "go-around" in a conflict held; every word elsewhere) and ``[B]`` what it did (`GO_AROUND_NOT_DUE`,
    `GO_AROUND_FORCED`, `GO_AROUND_NOT_PERMITTED`, `GO_AROUND_HELD`): row ``rows[i]`` by ``checks[i]``, each made with
    the runway word "unchanged"; ``permitted`` ``[B, words]`` the runway words the other masks permit, ``later`` the
    other masks of the heading to speed columns under the runway word "unchanged" by column (``[B, words]`` each),
    ``height_m`` ``[B]`` above E (`_masks_cpp.separation_runway`)."""
    return cpp.separation_runway([check._judge for check in checks], np.asarray(rows, dtype=np.int64),
                                 np.asarray(permitted, dtype=bool),
                                 {c: np.asarray(later[c], dtype=bool) for c in (HEADING, ALTITUDE, ANGLE, SPEED)},
                                 np.asarray(height_m, dtype=np.float64))


def column_masks(checks: Sequence[RowCheck], rows: Sequence[int], column: int, said: np.ndarray, permitted: np.ndarray,
                 later: Mapping[int, np.ndarray], height_m: np.ndarray) -> np.ndarray:
    """``[B, words]`` the separation mask of ``column`` (heading to speed) for a batch: row ``rows[i]`` by
    ``checks[i]``, every word permitted in the other rows (`_masks_cpp.separation_column`). ``said`` ``[B, column]``
    the row's earlier words, ``permitted`` ``[B, words]`` the words the other masks permit, ``later`` the other masks
    of the later columns by column (``[B, words]`` each; the heading and altitude columns read them: a word is
    permitted when some completion the grammar and they permit is not lost), ``height_m`` ``[B]`` above E. The heading
    column chooses each row's tier."""
    return cpp.separation_column(
        [check._judge for check in checks], np.asarray(rows, dtype=np.int64), column,
        np.asarray(said, dtype=np.int64).reshape(len(permitted), column), np.asarray(permitted, dtype=bool),
        {c: np.asarray(later[c], dtype=bool) for c in range(column + 1, len(COLUMNS)) if c in later},
        np.asarray(height_m, dtype=np.float64))
