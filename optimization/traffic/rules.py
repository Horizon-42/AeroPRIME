"""The separation rules: the optimizer's one adapter onto the shared package ``traffic_scene`` (design §6, MD3).

FAA JO 7110.65BB's arrival minima and the loss-of-separation judge are defined once, in
``simulation/traffic_scene/runway_schedule.py`` and ``simulation/traffic_scene/separation.py`` (pure numpy + geokit, no torch), the
package that the two-tier model reads too. This module imports them read-only and adds nothing to the
rules; ``tests/test_rules.py`` pins their results on fixed inputs, so a change of the shared rules fails a
test here. No module of the optimizer imports ``ts_transformer``.
"""

from __future__ import annotations

from traffic_scene.runway_schedule import (
    FAA_VERTICAL_FT,
    Arrival,
    Separation,
    Slot,
    earliest_time,
    faa_separation,
    fcfs_by_eta,
    wake_category,
)
from traffic_scene.judge_rules import JudgeContract, contract as judge_contract
from traffic_scene.separation import (
    ARRIVAL_BEHIND_DEPARTURE,
    AT_THRESHOLD,
    BEFORE_THRESHOLD,
    CLOCK_GAP,
    CROSSING_PATHS,
    DEPARTURE_ARRIVAL,
    DEPARTURE_ROLL_S,
    DIAGONAL,
    FROM_THRESHOLD,
    IN_TRAIL,
    PAIR_DISTANCE,
    PAST_THRESHOLD,
    RADAR_OR_VERTICAL,
    RELEASE,
    RELEASE_ESTIMATED,
    Loss,
    Traffic as Scene,
    against_departure,
    answers_over_threshold,
    step_losses,
)


__all__ = [
    "ARRIVAL_BEHIND_DEPARTURE", "AT_THRESHOLD", "CROSSING_PATHS", "DEPARTURE_ARRIVAL", "DEPARTURE_ROLL_S", "DIAGONAL", "FAA_VERTICAL_FT", "IN_TRAIL", "RADAR_OR_VERTICAL",
    "Arrival", "JudgeContract", "Loss", "Scene", "Separation", "Slot", "category", "earliest_time", "fcfs_by_eta", "judge_contract", "separation",
    "answers_over_threshold", "step_losses", "against_departure", "BEFORE_THRESHOLD", "CLOCK_GAP", "FROM_THRESHOLD",
    "PAIR_DISTANCE", "PAST_THRESHOLD", "RELEASE", "RELEASE_ESTIMATED",
]


def separation(runway_targets: dict, speed_mps: float) -> Separation:
    """The FAA minima for an airport's runways (the manifest's targets), distances turned into times
    at ``speed_mps``."""
    return faa_separation(
        {r: {"lat": t["lat"], "lon": t["lon"], "course_deg": t["course_deg"]} for r, t in runway_targets.items()},
        speed_mps=speed_mps,
    )


def category(typecode: str | None) -> str | None:
    """The CWT category of a type, or None for no type or a type the tables do not list (the
    caller records those types); the judge then applies the radar minimum alone (``wake_known``)."""
    if typecode is None:
        return None
    try:
        return wake_category(typecode)
    except KeyError:
        return None

