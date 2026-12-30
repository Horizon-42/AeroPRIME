"""Loss of separation between aircraft at one instant (multi-aircraft design §3.2; the judge as rules: design
`docs/simulation/traffic_scene/judge_rules.md`).

The rules are FAA JO 7110.65BB's; their minima are encoded once in `runway_schedule` and here, each rule is one function
of `judge_rules` (J1–J16), and a judge contract (`judge_rules.JudgeContract`, by name) says which rules judge: every
judge function here takes one. This module holds what the rules read and what the judge returns: the scene at one
instant (`Traffic`), the kinds and measures of a requirement, the constants of the departure rules, the runways'
flight-path geometry, a loss (`Loss`) and a judged pair (`Judged`), and the composition (`judged_pairs`,
`step_judged`, `step_losses`). What the rules need that is not geometry is handed in by the caller, already computed:
each aircraft's runway in force, its position on the approach clock (metres along its runway's landing direction from
the airport's common origin: the threshold's `Separation.along_nm` less the distance still before it), its track less
that runway's course and its distance right of the runway's extended centreline (both signed), whether it is
established on its final (the caller's, by its rule of one row: post-training D92), and its CWT category (None: the
record has no type). This package does not reach the instruction language (the architecture test), so the caller
measures those.

One reading of the rules (the user, 2026-11-01): the order's instrument rules as written. No visual approach clearance
(7-4-4 c) and no visual separation (7-2-1) is assumed: separation is judged only on the flights the models' own words
fly (stages C and D, the optimizer's traffic loop), so the recorded traffic's visual practice is not a reason to relax
it. The recorded traffic breaks this reading on parallel and crossing runways every hour at four of the five airports
(readout `2026-09-27_parallel_runway_separation.md`).

For each pair, by the runways in force (`Separation.relation`) and who is established:

- **in trail on one final** (J1) — both established on the same runway, or a pair separated as one: the horizontal
  distance must be at least the one-runway radar minimum (`Separation.same_nm`) and the directly-behind wake minimum
  (TBL 5-5-1, 5-5-4 g); the vertical distance does not count (the order gives only radar separation on the same final
  approach course, 5-9-6 a5). The aircraft behind on the approach clock is responsible (on a tie, the one listed later).
- **dependent parallels, both established** (J2): the diagonal minimum (5-9-6 a2 / a3) unless vertically separated; the
  aircraft behind is responsible.
- **independent parallels, both established** (J3): none (5-9-7).
- **everything else** (J4) — not both established, runways of other directions (both established or not), a runway not
  said: the terminal radar minimum (3 NM, 5-5-4 a/b) unless vertically separated (5-5-5, 4-5-1 a). Where exactly one of
  the two is established, the other one — joining — is responsible; otherwise both are.

Separately, when an aircraft is over its threshold (J13), the established aircraft next behind it on a runway separated
as one with ITS runway (`next_behind`) must be at least the on-approach wake minimum behind it on the approach clock
(TBL 5-5-2, 5-5-4 h); an aircraft not yet established is left out (its place on the approach clock is not its place in
the queue). A category is None when the record has no type: in trail, such a pair is judged on the radar minimum alone
and says so (``wake_known``); at the threshold it is not judged — the caller counts those aircraft. Distances are
metres; the vertical is between the two heights as given.

**A pair with a departure** (recorded-traffic design S9–S11, `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`;
the text: `docs/literature/arrival_separation/departure_rules.md`). From a departure's lift-off for `DEPARTURE_RULES_S`
(5-8-4's minute after take-off; a pair of two departures: from the later lift-off) the order's departure rules judge it,
where the contract holds them and they apply; everywhere else, and afterwards, the rules above (a departure has no
runway in force: the radar rule). The runways' relation is `Separation.relation` of the departure runway and the
arrival's runway in force (or of the two departure runways): one runway = the same end or a parallel separated as one
(< 2,500 ft); parallels ≥ 2,500 ft = dependent or independent; an opposite end, another direction or a runway that is
no candidate = none of these.

- **a departure and an arrival established on one runway** (5-8-4, J5): "separate a departing aircraft from an arriving
  aircraft on final approach by a minimum of 2 miles if separation will increase to a minimum of 3 miles … within
  1 minute after takeoff"; NOTE 1: "This separation is determined at the time the departing aircraft commences takeoff
  roll", as the arrival's distance "from the runway". So the judge checks the RELEASE: the arrival's distance before
  its threshold at the departure's roll start must be at least 2 NM, at every step of the minute (vertical separation
  does not count: the departure was on the runway then). The roll start is the lift-off less `DEPARTURE_ROLL_S` (one
  value for every departure, S10); the arrival's distance then is read from the position it flew then
  (`Traffic.before_at_roll_m`, the caller's history; the user 2026-11-23), so the verdict is one for the whole minute.
  The contract `ifr-departures-v1` (S10) estimates it instead (J16): its distance now plus its ground speed now times
  the time since the roll start. Within the minute no other minimum holds the pair; after it the radar rule, which is
  the text's 3 NM "within 1 minute after takeoff".
- **a departure and an arrival established on a parallel ≥ 2,500 ft** (5-8-5 a, J6): none while the departure's track
  diverges at least `DEPARTURE_ARRIVAL_DIVERGE_DEG` from the arrival runway's course (reading: the missed approach
  course is not in the data; the runway's course stands for it; the thresholds' stagger is not checked); otherwise
  (J7) 5-8-4's release as on one runway: 5-8-4 is not limited to one runway, it holds "Except as provided in paragraph
  5-8-5".
- **a departure and an arrival established on runways of other directions** (`Traffic.runway_lines`, the candidates):
  where the departure's flight path crosses the arrival's (`path_crossing`, `FLIGHT_PATH_M`), 3-10-4 a (J8): the
  arrival "does not cross the landing threshold or flight path of the other aircraft until … the preceding aircraft has
  departed and passed the intersection/flight path". Until the departure has passed the crossing, the arrival must stay
  before it (its distance before its threshold at least the crossing's); a crossing at or past its threshold is judged
  when the arrival is over its threshold (J15, its own kind; a commanded aircraft over its threshold answers for
  nothing, so the optimizer has no row for it). Once passed, no minimum (J9). The departure must PRECEDE: an arrival
  already past the crossing at the departure's roll start (its distance then flown, as for 5-8-4) crossed first, and
  the pair is the radar rule's (Claude's reading, S11). Reading: radar separation is one form the order allows, not the
  only one (5-5-1: "Radar separation may be applied between … an aircraft taking off and another radar identified
  aircraft"); the tower's runway rule stands for it here. "airborne and turning to avert any conflict" is not read (a
  departure that turns away before the crossing stays judged: stricter). Where the paths do not cross and the runways
  diverge at least `RUNWAYS_DIVERGE_DEG` (5-8-5 d, J10), none while the departure's track diverges at least
  `DEPARTURE_ARRIVAL_DIVERGE_DEG` from the arrival's course; otherwise (an opposite end, converging paths that meet
  farther out) the radar rule.
- **two departures off one runway** (5-8-3 a, J11): 1 NM, unless vertically separated, while their tracks diverge at
  least `DEPARTURES_DIVERGE_DEG`; **off parallels ≥ 2,500 ft** (5-8-3 b, J12): none while they diverge so.
- **an arrival over its threshold behind a departure off the same runway end** (3-10-3 a2, J14): the arrival "does not
  cross the landing threshold until … the other aircraft has departed and crossed the runway end" or "is airborne" and
  at the "minimum distance from the landing threshold" of "6,000 feet" ("when either is a category III aircraft").
  Checked at each step an arrival is over its threshold, for every departure off that end (the ident, never a parallel
  separated as one: the user 2026-11-23): past the runway's end (along its course, the runway's length past the
  threshold: KRDU 32 is 1,088 m), or at least `ARRIVAL_BEHIND_DEPARTURE_M` from the threshold (a straight distance).
  Reading: a departure has no type, so category III is taken for every pair; under `ifr-departures-v1` / `v2` a
  departure in the scene is airborne (it enters at its lift-off).
- **a departure before its lift-off** (contract `ifr-departures-v3`, the user 2026-11-24: it enters the scene
  `JudgeContract.departure_holding_s` before its roll start; `since_liftoff_s` is negative until its lift-off): at its
  holding point beside the runway (before its roll start) no rule judges it (J17: it is not on the runway); rolling on
  its runway, the release rules above (the release is fixed at its roll start), 3-10-3 a over the threshold with the
  rolling departure at the threshold (J19: it has not "departed", so the arrival may not cross) and 3-10-4 a (J20); no
  other minimum on the ground (J18: no radar separation, two departures from when both are airborne).
- **5-8-5's departure course read from the departure's first turn** (contract `ifr-departures-v4`, the user
  2026-11-25): 5-8-5 is decided at the release on the course the departure is cleared to fly, which "diverges
  immediately". The data hold no clearance, so the departure's own record stands for it: its track in its first
  `DEPARTURE_TURN_S` after its lift-off (`Traffic.departure_turn_deg`, from its record: `departure_turn`). On wide
  parallels (J21, J22, in place of J6, J7) the pair is exempt for its whole minute, the roll too, when that track
  diverges at least `DEPARTURE_ARRIVAL_DIVERGE_DEG` from the arrival runway's course; otherwise 5-8-4's release. Under
  v1–v3 the track at the step judged decides (on the roll it is the runway's, so the exemption never holds there).
  5-8-5 d (J10) is unchanged in v4.
- Both aircraft of such a pair are responsible (the tower separates the pair; a caller applies its own rule of who
  answers). Not judged (stated in the design): the wake intervals (3-9-6 e–k, timed from the leader's roll start), an
  RNAV SID's 10° (5-8-3 c), two departures off non-intersecting runways in other directions (5-8-3 d1: the radar rule
  judges them), an opposite-direction departure and arrival on one strip (the radar rule).
- **3-10-4 c's wake intervals are not judged** (2–3 min by the leader's CWT category, "the appropriate radar
  separation or the following intervals"): a departure has no type, so no category (S11).

`Traffic` holds its own contract: an aircraft has a position on the approach clock, a track less its course (in
[−180°, 180°]) and a distance off its centreline exactly when a runway is in force, and an established aircraft has one;
a departure has its departure runway and the time since its lift-off, and no runway in force; a departure off a
candidate runway also its distance past that runway's threshold (along its course and straight) and the runway's
length; an aircraft whose motion is known has its track and ground speed; the release (``before_at_roll_m``) is given
only for a departure and an aircraft with a runway in force; the first turn (``departure_turn_deg``) only for a
departure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np
from geokit import FT_M, wrap180_deg

from traffic_scene.runway_schedule import FAA_VERTICAL_FT, Separation

if TYPE_CHECKING:
    from traffic_scene.judge_rules import JudgeContract

IN_TRAIL, DIAGONAL, RADAR_OR_VERTICAL, AT_THRESHOLD = "in_trail", "diagonal", "radar_or_vertical", "at_threshold"
#: The kinds of a pair with a departure (module docstring): 5-8-4's release, 5-8-3 a, 3-10-3 a2, 3-10-4 a.
DEPARTURE_ARRIVAL, DIVERGING_DEPARTURES = "departure_arrival", "diverging_departures"
ARRIVAL_BEHIND_DEPARTURE = "arrival_behind_departure"
#: 3-10-4 a: an arrival crossing a departure's flight path before the departure has passed it (S11).
CROSSING_PATHS = "crossing_paths"
#: 3-10-4 a at an arrival's threshold: a crossing at or past it that a departure has not passed yet (S11).
CROSSING_AT_THRESHOLD = "crossing_at_threshold"
#: The relation of a pair one of which has no runway in force yet (beside `runway_schedule`'s five).
NO_RUNWAY = "no_runway"
#: The kinds of the threshold rules (J13–J15): each is judged on an aircraft over its threshold, ``Loss.i``.
THRESHOLD_KINDS = (AT_THRESHOLD, ARRIVAL_BEHIND_DEPARTURE, CROSSING_AT_THRESHOLD)

#: The measures a minimum is compared with (design judge_rules.md §4; `judge_rules.Requirement.measure`).
PAIR_DISTANCE = "pair_distance"               # M1: the pair's horizontal distance now
RELEASE = "release"                           # M2: the arrival's distance before its threshold at the roll start, flown
RELEASE_ESTIMATED = "release_estimated"       # M2e: M2 estimated from the present ground speed
BEFORE_THRESHOLD = "before_threshold"         # M3: the arrival's distance before its threshold now
CLOCK_GAP = "clock_gap"                       # M4: the follower's gap behind the leader on the approach clock
FROM_THRESHOLD = "from_threshold"             # M5: the departure's straight distance from the threshold
PAST_THRESHOLD = "past_threshold"             # M6: the departure's distance past its threshold along its course

#: How long after a departure's lift-off the departure rules judge its pairs (module docstring; reading: 5-8-4's
#: "within 1 minute after takeoff"), s.
DEPARTURE_RULES_S = 60.0
#: JO 7110.65BB 5-8-4: a departure and an arrival on final, NM: the arrival's distance from the runway at the
#: departure's roll start (NOTE 1).
DEPARTURE_ARRIVAL_NM = 2.0
#: A departure's take-off roll, from its roll start to its lift-off, s: one value for every departure (the user,
#: 2026-11-22; design S10): the median of the 27 nearly complete jet rolls in the stored tracks (10–90 %: 20–43 s;
#: `trajectory_data_process.liftoff_audit`, `data/recorded_traffic_kinds_20261122_r2/liftoff_audit.json`).
DEPARTURE_ROLL_S = 32.0
#: 3-10-3 a2 (c): an airborne departure's least distance from the landing threshold when either aircraft is category
#: III (6,000 ft), m, unless it has crossed the runway's end.
ARRIVAL_BEHIND_DEPARTURE_M = 6000.0 * FT_M
#: 5-8-3 a: successive departures whose courses diverge, NM, and by how much they diverge (5-8-3 a, b), degrees.
DIVERGING_DEPARTURES_NM = 1.0
DEPARTURES_DIVERGE_DEG = 15.0
#: 5-8-5: a departure's course from the missed approach course of an arrival on a parallel, degrees.
DEPARTURE_ARRIVAL_DIVERGE_DEG = 30.0
#: 5-8-5's "diverges immediately" under `ifr-departures-v4` (module docstring): how long after its lift-off a
#: departure's track counts as its cleared course, s (the user 2026-11-25: 40 s; on the records' wide-parallel release
#: pairs the turns of 30° come at 21–36 s or after 49 s, `release_check_records_20261125/j7.json`).
DEPARTURE_TURN_S = 40.0
#: The span of the track `departure_turn` reads at each record row, s (two 2 s rows).
DEPARTURE_TURN_SPAN_S = 4.0
#: 5-8-5 d: how far two nonintersecting runways diverge for a departure and an arrival to need no minimum, degrees.
RUNWAYS_DIVERGE_DEG = 15.0
#: 3-10-4 a, the length of a flight path (Claude's reading; the text names none, S11): an arrival's runs from this far
#: before its threshold to this far past its runway's end (its missed approach on the runway's course, as 5-8-5's
#: reading), a departure's from its threshold to this far past its runway's end, m. A departure covers about 5 km in
#: its minute.
FLIGHT_PATH_M = 10_000.0
#: Two runways whose courses are within this of parallel or reciprocal are no crossing pair (`parallel_relations`'s
#: 10° for parallels), degrees.
PARALLEL_COURSE_DEG = 10.0


@dataclass(frozen=True)
class RunwayLine:
    """A candidate runway in the airport frame: its threshold (m), its course (compass °) and its length (m)."""

    e_m: float
    n_m: float
    course_deg: float
    length_m: float


def _lines_meet(arrival: RunwayLine, departure: RunwayLine) -> tuple[float, float] | None:
    """Where the two runways' centrelines, extended both ways, meet: the distance along each one's course from its
    threshold (the arrival's first); None within `PARALLEL_COURSE_DEG` of parallel or reciprocal."""
    turn = abs(wrap180_deg(arrival.course_deg - departure.course_deg))
    if turn < PARALLEL_COURSE_DEG or turn > 180.0 - PARALLEL_COURSE_DEG:
        return None
    a, d = math.radians(arrival.course_deg), math.radians(departure.course_deg)
    ua, ud = (math.sin(a), math.cos(a)), (math.sin(d), math.cos(d))
    de, dn = departure.e_m - arrival.e_m, departure.n_m - arrival.n_m
    cross = ua[0] * ud[1] - ua[1] * ud[0]
    return (de * ud[1] - dn * ud[0]) / cross, (de * ua[1] - dn * ua[0]) / cross


def path_crossing(arrival: RunwayLine, departure: RunwayLine) -> tuple[float, float] | None:
    """3-10-4 a (module docstring): where a departure's flight path off ``departure`` crosses an arrival's flight path to
    ``arrival`` (`FLIGHT_PATH_M`), as the arrival's distance before its threshold there (negative: past it) and the
    departure's distance past its threshold there; None where they do not cross, or the runways are within
    `PARALLEL_COURSE_DEG` of parallel or reciprocal."""
    meet = _lines_meet(arrival, departure)
    if meet is None:
        return None
    along_arrival, along_departure = meet
    if not (-FLIGHT_PATH_M <= along_arrival <= arrival.length_m + FLIGHT_PATH_M
            and 0.0 <= along_departure <= departure.length_m + FLIGHT_PATH_M):
        return None
    return -along_arrival, along_departure


def runways_diverge(arrival: RunwayLine, departure: RunwayLine) -> bool:
    """5-8-5 d: the two runways diverge by at least `RUNWAYS_DIVERGE_DEG` and do not intersect: their centrelines meet
    behind both thresholds (the departure flies away from the meeting point, the arrival's runway and missed approach
    lead away from it too)."""
    meet = _lines_meet(arrival, departure)
    turn = abs(wrap180_deg(arrival.course_deg - departure.course_deg))
    return meet is not None and turn >= RUNWAYS_DIVERGE_DEG and meet[0] < 0.0 and meet[1] < 0.0


#: The per-aircraft fields of `Traffic`, in order (`take`, `joined`).
_PER_AIRCRAFT = ("e_m", "n_m", "height_m", "runway", "along_m", "track_minus_course_deg", "right_of_course_m",
                 "established", "category", "departure_runway", "since_liftoff_s", "past_threshold_m",
                 "from_threshold_m", "runway_length_m", "track_deg", "ground_speed_mps", "departure_turn_deg")
_TUPLES = ("runway", "category", "departure_runway")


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
    #: The departures (module docstring): each one's departure runway (None: not a departure), the time since its
    #: lift-off (s; NaN: not a departure), its distance along that runway's course past its threshold, its straight
    #: distance from that threshold and the runway's length (m; NaN: not a departure, or its runway is no candidate);
    #: every aircraft's track (compass °) and ground speed (m/s), NaN where its motion is not known. None (the
    #: default): a scene with no departure, every motion unknown. ``runway_lines``: the airport's candidate runways by
    #: ident (3-10-4 a, 5-8-5 d; S11); None (the default): none known, so no pair is judged by them.
    departure_runway: tuple[str | None, ...] | None = None
    since_liftoff_s: np.ndarray | None = None
    past_threshold_m: np.ndarray | None = None
    from_threshold_m: np.ndarray | None = None
    runway_length_m: np.ndarray | None = None
    track_deg: np.ndarray | None = None
    ground_speed_mps: np.ndarray | None = None
    runway_lines: Mapping[str, RunwayLine] | None = None
    #: ``[N, N]`` the release (5-8-4, M2): row a departure, column an aircraft with a runway in force — its distance
    #: before the threshold of that runway at the departure's roll start, from the position it flew then (+inf: not in
    #: the air then); NaN elsewhere, and where the caller gave none (None, the default: a judge contract that reads it
    #: refuses the pair).
    before_at_roll_m: np.ndarray | None = None
    #: ``[N, 2]`` a departure's first turn (`departure_turn`): the two tracks (compass °) furthest left and right of its
    #: track at lift-off in its first `DEPARTURE_TURN_S`; NaN for any other aircraft, for a departure with no track in
    #: that time, and where the caller gave none (None, the default): a first turn not known never diverges.
    departure_turn_deg: np.ndarray | None = None

    def __post_init__(self) -> None:
        count = len(self.e_m)
        if self.runway_lines is None:
            object.__setattr__(self, "runway_lines", {})
        if self.departure_runway is None:
            object.__setattr__(self, "departure_runway", (None,) * count)
        if self.since_liftoff_s is None:
            object.__setattr__(self, "since_liftoff_s", np.full(count, np.nan))
        for name in ("past_threshold_m", "from_threshold_m", "runway_length_m", "track_deg", "ground_speed_mps"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.full(count, np.nan))
        if self.before_at_roll_m is None:
            object.__setattr__(self, "before_at_roll_m", np.full((count, count), np.nan))
        if self.departure_turn_deg is None:
            object.__setattr__(self, "departure_turn_deg", np.full((count, 2), np.nan))
        if not all(len(getattr(self, name)) == count for name in _PER_AIRCRAFT):
            raise ValueError("every field of a Traffic holds one value per aircraft")
        departs = np.array([runway is not None for runway in self.departure_runway], dtype=bool)
        if not np.array_equal(departs, np.isfinite(self.since_liftoff_s)):
            raise ValueError("a departure, and only a departure, has a time since its lift-off (negative before it: a "
                             "scene of a contract with `departure_holding_s`)")
        placed = np.isfinite(self.past_threshold_m)
        if (not all(np.array_equal(placed, np.isfinite(v)) for v in (self.from_threshold_m, self.runway_length_m))
                or np.any(placed & ~departs)):
            raise ValueError("only a departure has a distance past its runway's threshold, and then its runway's length")
        if not np.array_equal(np.isfinite(self.track_deg), np.isfinite(self.ground_speed_mps)):
            raise ValueError("an aircraft has a track exactly when it has a ground speed: its motion is known")
        said = np.array([runway is not None for runway in self.runway], dtype=bool)
        if not all(np.array_equal(said, np.isfinite(field))
                   for field in (self.along_m, self.track_minus_course_deg, self.right_of_course_m)):
            raise ValueError("an aircraft is on the approach clock, and has a track and a distance off its runway's "
                             "course, exactly when a runway is in force")
        if np.any(np.abs(self.track_minus_course_deg[said]) > 180.0):
            raise ValueError("a track less its course lies in [-180, 180] degrees")
        if np.any(np.asarray(self.established, dtype=bool) & ~said):
            raise ValueError("an established aircraft has a runway in force")
        if np.any(departs & said):
            raise ValueError("a departure has no runway in force")
        if self.before_at_roll_m.shape != (count, count) or np.any(
                ~np.isnan(self.before_at_roll_m) & ~(departs[:, None] & said[None, :])):
            raise ValueError("a release is given for a departure and an aircraft with a runway in force, and only there")
        if self.departure_turn_deg.shape != (count, 2) or np.any(~np.isnan(self.departure_turn_deg) & ~departs[:, None]):
            raise ValueError("a first turn is two tracks, given for a departure only")

    def take(self, index: Sequence[int]) -> Traffic:
        """The aircraft ``index`` (places, in that order): each one's values, computed for it alone (multi-aircraft
        control D189 (1): a scene seen from each of its aircraft is one scene reordered)."""
        i = np.asarray(index, dtype=np.int64)
        values = {name: (tuple(getattr(self, name)[k] for k in i) if name in _TUPLES
                         else np.asarray(getattr(self, name))[i]) for name in _PER_AIRCRAFT}
        return Traffic(**values, runway_lines=self.runway_lines, before_at_roll_m=self.before_at_roll_m[np.ix_(i, i)])

    @staticmethod
    def joined(parts: Sequence[Traffic]) -> Traffic:
        """Several scenes' aircraft as one scene, in order (D189 (1): a scene with aircraft added, computed for them
        alone); the scenes' runways as one set (one airport: a runway the parts give twice is one). A release between
        two parts is not given (NaN): a caller that reads one gives it on the joined scene."""
        def joined(name: str) -> Any:
            if name in _TUPLES:
                return tuple(v for part in parts for v in getattr(part, name))
            return np.concatenate([np.asarray(getattr(part, name)) for part in parts])

        count = sum(len(part.e_m) for part in parts)
        release, at = np.full((count, count), np.nan), 0
        for part in parts:
            size = len(part.e_m)
            release[at: at + size, at: at + size] = part.before_at_roll_m
            at += size
        return Traffic(**{name: joined(name) for name in _PER_AIRCRAFT},
                       runway_lines={k: v for part in parts for k, v in part.runway_lines.items()},
                       before_at_roll_m=release)


@dataclass(frozen=True)
class Loss:
    """``i < j`` index the pair in `Traffic` order, except at the threshold, where ``i`` is the aircraft over it and ``j``
    its follower (J13) or the departure ahead of it (J14, J15). ``wake_known`` is False only in trail with a category
    unknown (the other kinds need none)."""

    i: int
    j: int
    kind: str                           # IN_TRAIL, DIAGONAL, RADAR_OR_VERTICAL, AT_THRESHOLD, DEPARTURE_ARRIVAL,
                                        # DIVERGING_DEPARTURES, ARRIVAL_BEHIND_DEPARTURE, CROSSING_PATHS or
                                        # CROSSING_AT_THRESHOLD
    relation: str                       # `runway_schedule`'s relation of the two runways in force, or NO_RUNWAY
    required_m: float                   # the minimum, compared with the requirement's measure
    distance_m: float                   # the measure found
    vertical_m: float
    responsible: tuple[int, ...]
    wake_known: bool
    measure: str                        # the requirement's measure (`judge_rules.Requirement.measure`: M1–M6)
    heights: bool                       # vertical separation counts (`judge_rules.Requirement.vertical`)


def answers_over_threshold(loss: Loss, k: int) -> bool:
    """Whether aircraft ``k``, over its threshold now (one that landed), answers for ``loss``. It answers only for a
    loss of a threshold rule judged on it that makes it responsible: J14 and J15, the arrival with the departure (J13
    makes the follower responsible). It answers for no other loss (the user, 2026-11-23; design judge_rules.md §5)."""
    return loss.i == k and loss.kind in THRESHOLD_KINDS and k in loss.responsible


@dataclass(frozen=True)
class Judged:
    """One pair judged at an instant (`judged_pairs`), lost or not: `Loss`'s fields, whether the pair has lost
    separation and its MARGIN — the larger of the measure over the minimum and, where vertical separation counts, the
    vertical distance over the vertical minimum: lost exactly when under 1, to rounding (multi-aircraft design §6.6
    step 8 item 9, the go-around's reward)."""

    i: int
    j: int
    kind: str
    relation: str
    required_m: float
    distance_m: float
    vertical_m: float
    responsible: tuple[int, ...]
    wake_known: bool
    measure: str
    heights: bool
    lost: bool
    margin: float

    def loss(self) -> Loss:
        return Loss(self.i, self.j, self.kind, self.relation, self.required_m, self.distance_m, self.vertical_m,
                    self.responsible, self.wake_known, self.measure, self.heights)


#: The vertical minimum where vertical separation counts (5-5-5, 4-5-1 a), m.
VERTICAL_MIN_M = FAA_VERTICAL_FT * FT_M


def judged_pairs(traffic: Traffic, separation: Separation, contract: JudgeContract) -> list[Judged]:
    """Every pair judged at this instant under ``contract`` (module docstring), lost or not; a pair the contract's
    rules leave alone (its first applicable rule `EXEMPT`) is not here."""
    count = len(traffic.e_m)
    found = (judged_pair(traffic, separation, contract, i, j) for i in range(count) for j in range(i + 1, count))
    return [pair for pair in found if pair is not None]


def judged_pair(traffic: Traffic, separation: Separation, contract: JudgeContract, i: int, j: int) -> Judged | None:
    """The pair ``(i, j)``, ``i < j``, judged at this instant under ``contract`` (`judged_pairs`' item); None where
    the contract's rules leave it alone. A pair rule reads only its own two aircraft, so a pair is judged the same in
    any scene that holds both."""
    if not i < j:
        raise ValueError(f"a pair is judged as (i, j) with i < j, not ({i}, {j})")
    rule = contract.pair(separation, traffic, i, j)
    if rule is None:
        return None
    horizontal = (math.hypot(traffic.e_m[j] - traffic.e_m[i], traffic.n_m[j] - traffic.n_m[i])
                  if rule.measure == PAIR_DISTANCE else rule.measured_m)
    vertical = abs(float(traffic.height_m[j] - traffic.height_m[i]))
    if rule.vertical:
        lost = horizontal < rule.required_m and vertical < VERTICAL_MIN_M
        margin = max(horizontal / rule.required_m, vertical / VERTICAL_MIN_M)
    else:
        lost, margin = horizontal < rule.required_m, horizontal / rule.required_m
    return Judged(i, j, rule.kind, rule.relation, rule.required_m, horizontal, vertical,
                  tuple((i, j)[k] for k in rule.responsible), rule.wake_known, rule.measure, rule.vertical,
                  lost, margin)


def losses(traffic: Traffic, separation: Separation, contract: JudgeContract) -> list[Loss]:
    """Every pair that has lost separation at this instant (module docstring)."""
    return [pair.loss() for pair in judged_pairs(traffic, separation, contract) if pair.lost]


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
    """The established aircraft next behind ``leader`` on the approach clock, on its runway or one separated as one
    (design judge_rules.md §2.1: "one runway" against the LEADER's runway)."""
    runway = traffic.runway[leader]
    behind = [k for k in range(len(traffic.e_m))
              if k != leader and traffic.established[k] and separation.one_runway(runway, traffic.runway[k])
              and traffic.along_m[k] < traffic.along_m[leader]]
    return max(behind, key=lambda k: traffic.along_m[k]) if behind else None


def step_losses(traffic: Traffic, over_threshold: Iterable[int], separation: Separation,
                contract: JudgeContract) -> list[Loss]:
    """Every loss of separation at one instant under ``contract``, each with its two aircraft and the ones the rules
    make responsible: the pairs lost (`losses`), then, for each aircraft over its threshold now (the indices
    ``over_threshold``), the losses of the contract's threshold rules on it, rule by rule. A caller applies its own rule
    of who answers."""
    return step_judged(traffic, over_threshold, separation, contract)[1]


def step_judged(traffic: Traffic, over_threshold: Iterable[int], separation: Separation, contract: JudgeContract
                ) -> tuple[list[Judged], list[Loss]]:
    """Every pair judged at one instant (`judged_pairs`: lost or not, each with its margin) and the instant's losses
    (`step_losses`), the pairs judged once."""
    pairs = judged_pairs(traffic, separation, contract)
    found = [pair.loss() for pair in pairs if pair.lost]
    for over in over_threshold:
        over = int(over)
        for other, rule in contract.at_threshold(separation, traffic, over):
            if rule.measured_m < rule.required_m:
                vertical = abs(float(traffic.height_m[other] - traffic.height_m[over]))
                found.append(Loss(over, other, rule.kind, rule.relation, rule.required_m, rule.measured_m, vertical,
                                  tuple((over, other)[k] for k in rule.responsible), rule.wake_known, rule.measure,
                                  rule.vertical))
    return pairs, found


def departure_turn(e_m: np.ndarray, n_m: np.ndarray, row0_s: float, step_s: float, liftoff_s: float
                   ) -> tuple[float, float]:
    """A departure's first turn (module docstring, `Traffic.departure_turn_deg`) from its rows (``row0_s`` the UTC time
    of row 0, ``step_s`` apart): at each row from its lift-off until `DEPARTURE_TURN_S` after it, its track over the
    next `DEPARTURE_TURN_SPAN_S` (to the row that far on, where its record holds it; a span of less than 1 m has no
    track); of those, the two furthest left and right of the first. (NaN, NaN): no track (no row in the air in that
    time, or none moving)."""
    span = int(round(DEPARTURE_TURN_SPAN_S / step_s))
    tracks = []
    for row in range(len(e_m) - span):
        since = row0_s + row * step_s - liftoff_s
        if since > DEPARTURE_TURN_S:
            break
        de, dn = e_m[row + span] - e_m[row], n_m[row + span] - n_m[row]
        if since >= 0.0 and math.hypot(de, dn) >= 1.0:
            tracks.append(math.degrees(math.atan2(de, dn)) % 360.0)
    if not tracks:
        return math.nan, math.nan
    turns = [wrap180_deg(t - tracks[0]) for t in tracks]
    return tracks[int(np.argmin(turns))], tracks[int(np.argmax(turns))]


def against_departure(separation: Separation, own_runway: str, own_course_deg: float, own_established: bool,
                      departure_runway: str, since_liftoff_s: np.ndarray, past_threshold_m: np.ndarray,
                      from_threshold_m: np.ndarray, runway_length_m: np.ndarray, track_deg: float, release_m: float,
                      runway_lines: Mapping[str, RunwayLine]) -> Traffic:
    """One aircraft (0) on ``own_runway`` at its threshold, established or not, and one departure off
    ``departure_runway`` at each of T instants (1..T): its ``[T]`` time since lift-off, distance past its threshold,
    straight distance from it and its runway's length (NaN where its runway is no candidate), on ``track_deg`` (NaN:
    not known); ``release_m`` the aircraft's distance before its threshold at the departure's roll start (M2, +inf:
    not in the air then). The scene on which a caller asks a contract's rules of that pair at T instants at once (the
    separation mask's tables, `vocabulary.masks.separation.departure_tables`; the optimizer's landing-time rows,
    `optimization.traffic.check.landing_clear_s`). The aircraft's own place is not read: a pair rule's measure on it
    (M1, M3) is the caller's, and the threshold rules read only its runway."""
    count = len(since_liftoff_s)
    nan, one = np.full(count, np.nan), np.zeros(1)
    known = math.isfinite(track_deg)
    at_roll = np.full((1 + count, 1 + count), np.nan)
    at_roll[1:, 0] = release_m
    return Traffic(
        e_m=np.zeros(1 + count), n_m=np.zeros(1 + count), height_m=np.zeros(1 + count),
        runway=(own_runway,) + (None,) * count,
        along_m=np.concatenate((one + separation.threshold_clock_m(own_runway), nan)),
        track_minus_course_deg=np.concatenate((one, nan)), right_of_course_m=np.concatenate((one, nan)),
        established=np.array([own_established] + [False] * count), category=(None,) * (1 + count),
        departure_runway=(None,) + (departure_runway,) * count,
        since_liftoff_s=np.concatenate(([np.nan], np.asarray(since_liftoff_s, dtype=np.float64))),
        past_threshold_m=np.concatenate(([np.nan], past_threshold_m)),
        from_threshold_m=np.concatenate(([np.nan], from_threshold_m)),
        runway_length_m=np.concatenate(([np.nan], runway_length_m)),
        track_deg=np.concatenate(([own_course_deg], np.full(count, track_deg))),
        ground_speed_mps=np.concatenate((one, np.full(count, 0.0 if known else np.nan))),
        runway_lines=runway_lines, before_at_roll_m=at_roll)
