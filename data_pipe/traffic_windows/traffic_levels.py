"""The setting ``recorded_traffic``: which kinds of recorded aircraft a scene holds (the user, 2026-11-20; design
`docs/data_pipe/traffic_windows/recorded_traffic_kinds.md` §2, "Windows").

The levels add the kinds step by step: `ARRIVALS` (the labelled arrivals of the instruction artefact: every scene
before 2026-11-20), `DEPARTURES` (+ the departures), `ALL` (+ the `other` tracks: overflights, landings the arrival
roster refused or could not assign, departures the screen could not assign). A level above `ARRIVALS` reads the
recorded-traffic artefact of the instruction artefact (`labeller.recorded_traffic`, ``ts-recorded-traffic-v2``) at
``artefact`` (a path as a record names it, `data_roots.repo_relative`). A leaf with no import of the scene, so that a
window set's header and a campaign's settings read it without the scene.

**The judge** (``judge``, design `docs/simulation/traffic_scene/judge_rules.md` §3): above `ARRIVALS` the name of the
judge contract (`traffic_scene.judge_rules`) that judges the scenes' pairs with a departure; at `ARRIVALS` none (the
arrivals' rules, `IFR_ARRIVALS`: no departure is in the scene). A departure enters the scenes only through this setting,
so the judge goes where it goes (`RecordedTraffic.contract`, the scene's `judge`).

A campaign's settings and a fixed window set's header hold the setting as a mapping (`RecordedTraffic.record`). The
default `ARRIVALS_ONLY` is the behaviour before the setting: a campaign record or a set header written before it holds
no such field and reads as it (the user's standing permission of 2026-10-07 for a new setting). Above `ARRIVALS` the
judge defaults to `JUDGE_BEFORE_THE_FIELD`, the judge every such record was made under: a record written before the
field holds none and reads as it (the same permission).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

from traffic_scene.judge_rules import (
    IFR_ARRIVALS, IFR_DEPARTURES_V1, IFR_DEPARTURES_V2, IFR_DEPARTURES_V3, IFR_DEPARTURES_V4, JudgeContract,
    contract,
)

#: The levels, in the order they add kinds (module docstring).
ARRIVALS, DEPARTURES, ALL = "arrivals", "departures", "all"
LEVELS = (ARRIVALS, DEPARTURES, ALL)
#: The key of the setting in a fixed window set's header and in a campaign's settings.
FIELD = "recorded_traffic"
#: The judge of a record above `ARRIVALS` written before the field ``judge`` (module docstring): S10's.
JUDGE_BEFORE_THE_FIELD = IFR_DEPARTURES_V1.name
#: The judges a level above `ARRIVALS` may name (a runner's ``--judge-contract``; default `JUDGE_BEFORE_THE_FIELD`).
JUDGES_ABOVE_ARRIVALS = (IFR_DEPARTURES_V1.name, IFR_DEPARTURES_V2.name, IFR_DEPARTURES_V3.name,
                         IFR_DEPARTURES_V4.name)
JUDGE_HELP = ("above arrivals only: the judge contract of a pair with a departure (traffic_scene.judge_rules): "
              "ifr-departures-v1 (default, S10's, every campaign's before it), ifr-departures-v2 (S11's with the "
              "flown release), ifr-departures-v3 (v2 with each departure in the scene 10 min before its roll start), "
              "ifr-departures-v4 (v3 with 5-8-5 on wide parallels read from the departure's first 40 s after lift-off)")


@dataclass(frozen=True)
class RecordedTraffic:
    """The level and, above `ARRIVALS`, the recorded-traffic artefact it reads and the judge contract of its pairs
    with a departure (module docstring; not given above `ARRIVALS`: `JUDGE_BEFORE_THE_FIELD`)."""

    level: str = ARRIVALS
    artefact: str | None = None
    judge: str | None = None

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"recorded_traffic {self.level!r} is none of {LEVELS}")
        if (self.artefact is None) != (self.level == ARRIVALS):
            raise ValueError(f"recorded_traffic {self.level!r}: a recorded-traffic artefact is given above "
                             f"{ARRIVALS!r} and only there, got {self.artefact!r}")
        if self.level == ARRIVALS:
            if self.judge is not None:
                raise ValueError(f"recorded_traffic {ARRIVALS!r} names no judge (its scenes are judged by "
                                 f"{IFR_ARRIVALS.name!r}), got {self.judge!r}")
        elif self.judge is None:
            object.__setattr__(self, "judge", JUDGE_BEFORE_THE_FIELD)     # the old judge (module docstring)
        elif self.judge not in JUDGES_ABOVE_ARRIVALS:
            raise ValueError(f"recorded_traffic {self.level!r}: the judge is one of {JUDGES_ABOVE_ARRIVALS}, got "
                             f"{self.judge!r}")

    @property
    def contract(self) -> JudgeContract:
        """The judge contract of the scenes (module docstring)."""
        return IFR_ARRIVALS if self.judge is None else contract(self.judge)

    @staticmethod
    def of(value: RecordedTraffic | Mapping[str, Any]) -> RecordedTraffic:
        """The setting a record holds (`record`): every field, no other key; a record without ``judge`` written before
        the field reads as the constructor's default (module docstring)."""
        if isinstance(value, RecordedTraffic):
            return value
        names = {f.name for f in fields(RecordedTraffic)}
        if not names - {"judge"} <= set(value) <= names:
            raise ValueError(f"recorded_traffic: the keys {sorted(names)}, not {sorted(value)}")
        return RecordedTraffic(**value)

    def record(self) -> dict[str, Any]:
        """The setting as a record writes it (every field, as a campaign's settings write it)."""
        return asdict(self)


#: The default: the arrivals alone (module docstring).
ARRIVALS_ONLY = RecordedTraffic()


def set_traffic(header: Mapping[str, Any]) -> RecordedTraffic:
    """The level of a fixed window set from its header (`record.read_fixed_windows`); a header written before the
    setting holds none and reads as `ARRIVALS_ONLY` (module docstring)."""
    return RecordedTraffic.of(header[FIELD]) if FIELD in header else ARRIVALS_ONLY


def refuse_above_arrivals(traffic: RecordedTraffic, reader: str) -> None:
    """Refuse by name a level above `ARRIVALS` in a reader that replays only arrivals (the evaluation's methods; the
    views, S8). The optimizer reads every level (S7)."""
    if traffic.level != ARRIVALS:
        raise SystemExit(f"{reader} replays recorded arrivals only; recorded_traffic {traffic.level!r} is not built "
                         f"for it (recorded_traffic_kinds.md S8)")
