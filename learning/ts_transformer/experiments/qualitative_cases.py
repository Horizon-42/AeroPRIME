"""The qualitative cases of a stage D round (the thesis's qualitative evaluation; the user, 2026-11-15): chosen from a
Training export of the round's select windows (the pool), each case written as a set of the pool's windows, which
`aeroviz_backend.autopilot_segment.set_records` flies again (checked against the pool) and the publisher's
``--set-records`` puts into the Evaluate view. Nothing is flown or spoken here.

THE POOL. ``campaign_training_export --rounds <r> --split select --per-airport 300 --root <a root of its own>``: every
select window of the round (`multi_readout.selection_windows`, ``select_per_airport`` of each span), flown once by the
round's checkpoint as the export flies them, apart from the windows whose commanded flights today's executor flies
otherwise (the export's ``changedByExecutor``, D305). The pool holds one round (refused otherwise). Its windows are
built again here from the pool's campaign (the same selection, the same draw of all of them) and found in the pool by
their order and commanded flights; a window whose commanded flights differ refuses the run.

WHAT IS READ OF EACH COMMANDED AIRCRAFT. Its outcome (the sample's: the judge's for every aircraft the executor was done
with — a silent aircraft that answered for a loss flew on to an outcome of its own), whether it answered for a loss of
separation (``answering`` of a loss of its window), its go-arounds, its given rows (taken over), the instructions it was
said after them (heading and speed words, corrections excluded), and its path against its observed path from the row
it was flown from: arc ADE (`track_end.arc_errors`: the mean 3D distance at the same fractions of each path's own
horizontal arc length) and whether both paths are routes (`geometric_metrics.reversal_share` at most
``ARC_FAMILY_MAX_REVERSAL_SHARE``). An observed track with faults (`labeller.faults.faulty_flights`) is not a reference.

TWO JUDGEMENTS OF SEPARATION, BOTH THE CENSUS'S (`multi.census.judged_steps`, the one judge). The commanded aircraft's
flown positions are built from the pool (`multi.census.flown_positions`: the closed-loop sentence's states before the
row each aircraft was flown from, the pool's flown track after it, its words) and checked first: judged so, every
window gives the losses its pool entry holds, or it is not used. The rebuild is not exact at an aircraft's end: the loop's
states run to the end of its last Δ step, held at its last state, while the pool's track ends at its last 2 s row (a
loss 28 m inside its minimum at a landed aircraft's threshold, KMSY, appeared only in the loop's), and an aircraft the
loop ended at its loss is drawn past it. A window not reproduced gives no case of the judgement against the others as
flown; ``cases.json`` lists them (``notRebuilt``).

- On the records (`traffic_windows.answering.on_records`): the losses the recorded flights of the commanded aircraft had among
  themselves and with the recorded traffic.
- Against the others as flown: one commanded aircraft on its record, every other commanded aircraft at its flown
  positions; a loss of that aircraft with another commanded one is a conflict its recorded route would have had
  (the user's choice, 2026-11-15: "反事实：observed 会冲突").

THE KINDS (``CASES``; the user's order of 2026-11-15, with the answers of the same day). Taken in the order of
``CASES`` so that a flight is in one kind only (a kind that would take a flight another kind holds skips that case).
An aircraft that answered for a loss is a case of kind 4 only: it went silent at its loss and flew on unsaid, so its
outcome after it (KRDU's pool: 10 of its 11 ground contacts, 10 of its 31 timeouts) is not one the model said:

1. ``fail_touch_ground`` — 10 aircraft of outcome ground_contact; filled with landing_failed crossings whose speed broke
   the landing gate's upper bound (named ``overspeed``).
2. ``fail_out_of_time`` — 10 aircraft of outcome timeout. A taken-over aircraft is named: its time limit may be its
   record's left after the takeover (handover ``takeover_time_limit_handover.zh.md``, not fixed in the pool's code).
3. ``ood_generation`` — 5 aircraft that said go-around and landed, and 5 that landed with the largest arc ADE (both
   routes, the observed track without faults); none answered for a loss.
4. ``fail_loss_of_separation_<k>`` — 10 windows at KRDU first, each a set: a commanded aircraft answered for a loss
   (the case's ``protagonists``), every commanded aircraft of the window; a loss against a business jet
   (``BUSINESS_JET_PREFIXES``) or across a crossing runway (``CROSSING_RELATION``) first (the user, 2026-11-15).
5. ``avoid_observed_recorded_loss_<k>`` — 5 windows, each a set: a loss on the records that holds a commanded aircraft
   (those between two commanded aircraft first: the Evaluate view draws only commanded aircraft), and as flown every
   commanded aircraft landed with no loss in the window.
6. ``complex_interaction_<k>`` — 4 windows, each a set: two or more commanded aircraft, every one landed, no loss in
   the window, each said a heading and a speed instruction after its given rows; the most commanded aircraft first, then
   the most aircraft a minute of the window.
7. ``avoid_observed_detour_<k>`` — 5 windows, each a set: an aircraft that landed and whose recorded route conflicts
   with another commanded aircraft as flown, while no loss of the window holds it and no aircraft of the window answered
   for one; the largest arc ADE first (both routes, the observed track without faults).

A kind of aircraft is at one airport where it can be (the user: the Evaluate view draws one airport): the airport with
the most candidates, filled from the next ones only when it has fewer than asked. Inside an airport each pick takes a
new operating day and runway first, then a new day, then any. A kind with fewer cases than asked is written with what it
found, and ``cases.json`` says so. The window sets of a kind are each one window, all its commanded aircraft.

WRITES into ``--out`` (a new directory): ``airports/<ICAO>/training/`` — each case set (the stage D Training format, the
pool's sample with only the case's windows, the flights they command and, for a kind of aircraft, only the case's
aircraft commanded; ``index_multi_v3.json``; the airport's procedure file) — and ``cases.json`` (``CASES_SCHEMA``): the
pool, the kinds with each case's row and every count, and each aircraft's row of the pool — and
``recorded_losses.json`` (``RECORDED_LOSSES_SCHEMA``): for every case set, airport and window of the set's sample (in its
order), each commanded aircraft's first loss of separation ON ITS RECORD (the census on the records, with a commanded or a
recorded aircraft), in seconds on the window's clock, or null; `aeroviz_backend.autopilot_segment.set_records
--recorded-losses` puts it on each record, and Evaluate draws the observed track red from there (the user, 2026-11-16).

    python learning/run_ts.py qualitative_cases --pool <root> --pool-set <set id> --out <new dir>
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

from aircraft.identity import get_default_identity_resolver
from io_utils import utc_now, write_json_atomic
from labeller import training_files as stage_a_files
from ts_transformer.autopilot.closed_loop import open_closed_loop
from labeller.faults import faulty_flights
from scenes.day_split import operational_day
from trajectory_data_process.identity import landing_time
from ts_transformer.campaign.multi_readout import selection_windows
from ts_transformer.campaign.multi_settings import multi_settings_of
from ts_transformer.campaign.round_loop import inputs_here
from ts_transformer.campaign.round_settings import CampaignPaths, open_context
from ts_transformer.campaign.track_end import arc_errors
from ts_transformer.campaign.training_procedure import procedure_text, write_procedure
from ts_transformer.campaign.window_training_export import STAGE_FILES, index_entry
from ts_transformer.geometry.geometric_metrics import ARC_FAMILY_MAX_REVERSAL_SHARE, reversal_share
from ts_transformer.multi.census import flown_positions, judged_steps
from traffic_windows.answering import Positions, on_records
from ts_transformer.post.window_lists import identity_of
from ts_transformer.repo_layout import git_state, repo_relative, this_checkout
from traffic_windows.scene import Window
from vocabulary.masks.contracts import spoken_contract
from vocabulary.words import COLUMNS
from data_roots import repo_path

#: v1 (2026-11-15).
CASES_SCHEMA = "ts-qualitative-cases-v1"
#: ``recorded_losses.json`` (module docstring); MIRROR in `aeroviz_backend.autopilot_segment.set_records`.
RECORDED_LOSSES_SCHEMA = "ts-qualitative-recorded-losses-v1"
#: The stage of the pool's sets and of the case sets.
STAGE = "D"
FILES = STAGE_FILES[STAGE]
#: The vocabulary's columns the kinds read.
HEADING, SPEED = COLUMNS.index("heading"), COLUMNS.index("speed")
LANDED, TIMEOUT, GROUND_CONTACT, LANDING_FAILED = "landed", "timeout", "ground_contact", "landing_failed"
#: The relation of two runways of different directions (`traffic_scene.runway_schedule.UNRELATED`): at KRDU, 14/32
#: against 05/23 — a loss across them is the user's "crossing runway" (2026-11-15).
CROSSING_RELATION = "unrelated"
#: Business jets by their ICAO type designator (ICAO Doc 8643), for the user's "公务机" (2026-11-15): Cessna Citation,
#: Embraer Phenom / Praetor / Legacy, Bombardier Challenger / Global / Learjet, Gulfstream, Dassault Falcon, Hawker,
#: Beechjet, Honda, Pilatus PC-24. Matched by prefix.
BUSINESS_JET_PREFIXES = ("C25", "C50", "C51", "C52", "C55", "C56", "C65", "C68", "C700", "C750", "E50P", "E55P",
                         "E545", "E550", "E35L", "CL30", "CL35", "CL60", "GL5T", "GL6T", "GL7T", "GLEX", "GLF", "G150",
                         "G280", "GALX", "ASTR", "GA5C", "GA6C", "GA7C", "GA8C", "LJ", "FA", "F2TH", "F900", "H25",
                         "HA4T", "BE40", "PRM1", "HDJT", "PC24", "SF50", "EA50")


@dataclass(frozen=True)
class Case:
    """One case of a kind: its airport, its window places in the pool, the aircraft it holds (None: every commanded
    aircraft of its window), its flights, its day and runway (for the spread inside an airport), and its row."""

    airport: str
    window: int
    aircraft: tuple[str, ...] | None
    flights: frozenset[str]
    day: str
    runway: str
    row: dict[str, Any]


@dataclass(frozen=True)
class Kind:
    """A kind of case (module docstring): its set id (a window kind: the prefix of one set a window), its name in the
    Evaluate view, what it chose, and its groups — each (label, how many, the candidates of the pool in rank order); a
    group of None fills the kind to ``total``."""

    set_id: str
    name: str
    chose: str
    per_window: bool
    #: the airport taken first (the user's), else the one with the most candidates
    airport: str | None
    groups: tuple[tuple[str, int | None, Callable[["Pool"], list[Case]]], ...]
    total: int


# ---- the pool
def landing_day(flight_key: str) -> str:
    """The operating day a flight belongs to (`scenes.day_split.operational_day` of its landing time, the flight key's
    last field)."""
    return operational_day(landing_time(flight_key))


class Pool:
    """The pool of one airport (module docstring): its sample, the windows built again, each commanded aircraft's row
    and each window's judgements."""

    def __init__(self, sample: dict[str, Any], windows: Sequence[Window], context: Any, faulty: set[int]) -> None:
        self.sample, self.windows, self.context = sample, windows, context
        self.airport = sample["airport"]
        self.words = context.words
        self.every = int(round(context.interval_s / self.words.spec.step_s))
        self.flights = {f["datasetId"]: f for f in sample["flights"]}
        self.interval_key = f"{context.interval_s:g}"
        self.separation = context.separations[self.airport]
        self.finals = context.finals[self.airport]
        self.sentences = context.splits["select"]["sentences"]
        self.faulty = faulty
        self.rows: list[list[dict[str, Any]]] = []
        self.flown: list[Positions] = []
        #: the windows whose rebuilt flown positions do not give the pool's losses (module docstring)
        self.not_rebuilt: list[int] = []
        for w, (window, entry) in enumerate(zip(windows, sample["windows"], strict=True)):
            # the window's order (the anchor first), as the census reads it; the pool lists them in join order
            by_key = {aircraft["datasetId"]: aircraft["rounds"][0] for aircraft in entry["commanded"]}
            said = [by_key[record.key] for record in window.commanded_all]
            self.flown.append(self._flown_positions(window, said))
            if not self._same_losses(w, window, entry):
                self.not_rebuilt.append(w)
            self.rows.append([self._aircraft_row(w, window, entry, m, said[m]) for m in range(len(said))])

    def _flown_positions(self, window: Window, said: Sequence[dict[str, Any]]) -> Positions:
        """The commanded aircraft at the states they flew (module docstring), as the export handed them to the census:
        the closed-loop sentence's states before the row each was flown from, the pool's track from it."""
        several = len(said) > 1
        flown = []
        for index, item in zip(window.signal_indices, said, strict=True):
            track = item["track"]
            before = np.asarray(self.sentences[index].rows.states[: item["flownFromRow"], :3], dtype=np.float64)
            after = np.column_stack([track["eM"], track["nM"], track["heightMslM"]]).astype(np.float64)
            landed = (int(item["crossing"]["runwayIndex"]) if several and item["outcome"] == LANDED
                      and item["crossing"] is not None else None)
            flown.append((np.concatenate((before, after)), np.asarray(item["words"], dtype=np.int16),
                          np.asarray(item["positions"], dtype=np.float64), int(item["startRow"]), landed))
        return flown_positions(window, flown, self.words)

    def _losses(self, window: Window, positions: Positions) -> list[Any]:
        return list(judged_steps(window, positions, self.separation, self.finals, self.words.spec.step_s))

    def _same_losses(self, w: int, window: Window, entry: dict[str, Any]) -> bool:
        """Whether the census on the rebuilt flown positions gives the pool's losses of the window (module docstring):
        each loss no aircraft answered at the first step of its run, every answered one at a judged step."""
        answered = {(loss["step"], frozenset(loss["aircraft"])) for loss in entry["rounds"][0]["losses"]
                    if loss["answering"]}
        stored = sorted((loss["step"], tuple(sorted(loss["aircraft"]))) for loss in entry["rounds"][0]["losses"]
                        if not loss["answering"])
        judged, runs, last = set(), [], {}
        for step in self._losses(window, self.flown[w]):
            for item in step.losses:
                key = frozenset(item.keys)
                judged.add((step.step, key))
                run = last.get(key)
                if run is None or run[-1] != step.step - 1:
                    run = []
                    runs.append((key, run))
                    last[key] = run
                run.append(step.step)
        mine = sorted((run[0], tuple(sorted(key))) for key, run in runs
                      if not any((s, key) in answered for s in run))
        return mine == stored and answered <= judged

    def _aircraft_row(self, w: int, window: Window, entry: dict[str, Any], m: int, said: dict[str, Any]
                      ) -> dict[str, Any]:
        """Commanded aircraft ``m``'s row (module docstring; ``m`` its place in the window's order)."""
        key = window.commanded_all[m].key
        flight = self.flights[key]
        given, rest = divmod(said["flownFromRow"] - flight["closedLoop"][self.interval_key]["flownFromRow"], self.every)
        if given < 0 or rest:
            raise ValueError(f"{key}: flown from state row {said['flownFromRow']}, not a Δ row after its first step")
        losses = entry["rounds"][0]["losses"]
        drawn = [e for e in said["events"] if e["row"] >= given and not e["correction"]]
        observed, track = flight["observed"], said["track"]
        first = said["flownFromRow"]
        flown_xyz = np.column_stack([track["latDeg"], track["lonDeg"], track["heightMslM"]])
        observed_xyz = np.column_stack([observed["latDeg"], observed["lonDeg"], observed["altitudeMslM"]])[first:]
        reference = len(observed_xyz) >= 2 and window.signal_indices[m] not in self.faulty
        arc = arc_errors(flown_xyz, observed_xyz)["arc_ade_m"] if reference and len(flown_xyz) >= 2 else None
        routes = (reference and len(flown_xyz) >= 2
                  and max(reversal_share(flown_xyz), reversal_share(observed_xyz)) <= ARC_FAMILY_MAX_REVERSAL_SHARE)
        evaluation = said["crossing"]["evaluation"] if said["crossing"] is not None else None
        return {"airport": self.airport, "window": w, "identity": identity_of(STAGE, window), "member": m,
                "datasetId": key, "flightKey": flight["flightKey"], "day": landing_day(flight["flightKey"]),
                "observedRunway": flight["runway"], "commanded": len(entry["commanded"]),
                "traffic": len(entry["traffic"]), "spanS": window.span_s, "outcome": said["outcome"],
                "landed": said["outcome"] == LANDED, "answered": any(key in loss["answering"] for loss in losses),
                "inLoss": any(key in loss["aircraft"] for loss in losses), "goArounds": said["goArounds"],
                "givenRows": given, "headingWords": sum(e["column"] == HEADING for e in drawn),
                "speedWords": sum(e["column"] == SPEED for e in drawn), "arcAdeM": arc, "routes": bool(routes),
                "observedFaulty": window.signal_indices[m] in self.faulty,
                "crossingViolations": [] if evaluation is None else evaluation["violations"],
                "crossingSpeedMps": None if evaluation is None else evaluation["speedMps"],
                "crossingSpeedBoundsMps": None if evaluation is None else evaluation["speedBoundsMps"]}

    # ---- the judgements of a window
    def losses_on_records(self, w: int) -> Counter:
        """The steps with a loss on the records of window ``w`` that holds a commanded aircraft, by whether the other is
        commanded (``commanded``) or recorded traffic (``traffic``)."""
        window = self.windows[w]
        commanded = {record.key for record in window.commanded_all}
        out: Counter = Counter()
        for step in self._losses(window, on_records(window)):
            for other in {"commanded" if set(item.keys) <= commanded else "traffic" for item in step.losses}:
                out[other] += 1
        return out

    def recorded_loss_times_s(self, w: int) -> dict[str, float | None]:
        """Each commanded aircraft of window ``w``: its first loss of separation on the records (with a commanded or a
        recorded aircraft; `losses_on_records`' judgement), in seconds on the window's clock, or None."""
        window = self.windows[w]
        first: dict[str, float | None] = {record.key: None for record in window.commanded_all}
        for step in self._losses(window, on_records(window)):
            time_s = round(window.step_s(step.step) - window.step0_s, 3)
            for item in step.losses:
                for key in item.keys:
                    if key in first and first[key] is None:
                        first[key] = time_s
        return first

    def recorded_route_conflicts(self, w: int, m: int) -> list[str]:
        """The other commanded aircraft of window ``w`` with which aircraft ``m``, on its record, loses separation
        while they fly their flown positions (module docstring)."""
        window, flown, records = self.windows[w], self.flown[w], on_records(self.windows[w])
        record = window.commanded_all[m]
        mixed = Positions(lambda k, t: records.at(k, t) if k == m else flown.at(k, t),
                          max(flown.end_s, record.end_s), False,
                          lambda k, t: records.position_at(k, t) if k == m else flown.position_at(k, t))
        commanded = {r.key for r in window.commanded_all}
        return sorted({other for step in self._losses(window, mixed) for item in step.losses
                       if record.key in item.keys
                       for other in item.keys if other != record.key and other in commanded})


# ---- the candidates of each kind, in rank order
def aircraft_case(pool: Pool, row: dict[str, Any], **extra: Any) -> Case:
    return Case(pool.airport, row["window"], (row["datasetId"],), frozenset((row["flightKey"],)), row["day"],
                row["observedRunway"], {**row, **extra})


def window_case(pool: Pool, w: int, **extra: Any) -> Case:
    rows = pool.rows[w]
    anchor = rows[0]
    return Case(pool.airport, w, None, frozenset(r["flightKey"] for r in rows), anchor["day"], anchor["observedRunway"],
                {"airport": pool.airport, "window": w, "identity": anchor["identity"], "day": anchor["day"],
                 "spanS": anchor["spanS"], "commanded": anchor["commanded"], "traffic": anchor["traffic"],
                 "aircraft": rows, **extra})


def every_row(pool: Pool) -> Iterable[dict[str, Any]]:
    return (row for rows in pool.rows for row in rows)


def ground_contact(pool: Pool) -> list[Case]:
    return [aircraft_case(pool, r, failure="ground contact before landing") for r in every_row(pool)
            if r["outcome"] == GROUND_CONTACT and not r["answered"]]


def overspeed(pool: Pool) -> list[Case]:
    return [aircraft_case(pool, r, failure="threshold speed gate: overspeed") for r in every_row(pool)
            if r["outcome"] == LANDING_FAILED and not r["answered"] and "speed" in r["crossingViolations"]
            and r["crossingSpeedMps"] > r["crossingSpeedBoundsMps"][1]]


def timed_out(pool: Pool) -> list[Case]:
    rows = sorted((r for r in every_row(pool) if r["outcome"] == TIMEOUT and not r["answered"]), key=lambda r: r["givenRows"] > 0)
    return [aircraft_case(pool, r, failure="time limit, not landed",
                          takenOver=r["givenRows"] > 0) for r in rows]


def go_around_landed(pool: Pool) -> list[Case]:
    return [aircraft_case(pool, r) for r in every_row(pool)
            if r["goArounds"] > 0 and r["landed"] and not r["answered"]]


def largest_arc_landed(pool: Pool) -> list[Case]:
    rows = [r for r in every_row(pool) if r["landed"] and not r["answered"] and r["routes"]]
    return [aircraft_case(pool, r) for r in sorted(rows, key=lambda r: -r["arcAdeM"])]


def typecode(pool: Pool, key: str) -> str | None:
    """An aircraft's ICAO type: a commanded flight's as the pool holds it, a recorded one's by the identity resolver of
    its ICAO 24-bit address (the flight key's third field, `flight_scenarios.flight_key`)."""
    if key in pool.flights:
        return pool.flights[key]["typecode"]
    icao24 = key.split(":", 1)[1].split("_")[2]
    return get_default_identity_resolver().resolve(declared_type=None, icao24=icao24).typecode


def answered(pool: Pool) -> list[Case]:
    """The windows where a commanded aircraft answered for a loss, each loss with the other aircraft's type and the
    two runways' relation; those against a business jet or across a crossing runway first (the user, 2026-11-15)."""
    found = []
    for w, rows in enumerate(pool.rows):
        responsible = [r["datasetId"] for r in rows if r["answered"]]
        if not responsible:
            continue
        losses = []
        for loss in pool.sample["windows"][w]["rounds"][0]["losses"]:
            if not loss["answering"]:
                continue
            others = [k for k in loss["aircraft"] if k not in loss["answering"]] or loss["aircraft"]
            types = [typecode(pool, k) for k in others]
            losses.append({**loss, "otherTypecodes": types,
                           "businessJet": any(t is not None and t.startswith(BUSINESS_JET_PREFIXES) for t in types),
                           "crossingRunway": loss["relation"] == CROSSING_RELATION})
        found.append(window_case(pool, w, protagonists=responsible, failure="responsible for a loss of separation",
                                 losses=losses, againstBusinessJet=any(x["businessJet"] for x in losses),
                                 acrossCrossingRunway=any(x["crossingRunway"] for x in losses)))
    return sorted(found, key=lambda c: not (c.row["againstBusinessJet"] or c.row["acrossCrossingRunway"]))


def all_landed_no_loss(pool: Pool, w: int) -> bool:
    return (all(r["landed"] for r in pool.rows[w])
            and not pool.sample["windows"][w]["rounds"][0]["losses"])


def recorded_loss(pool: Pool) -> list[Case]:
    found = []
    for w in range(len(pool.windows)):
        if len(pool.rows[w]) < 2 or not all_landed_no_loss(pool, w):
            continue
        on_records = pool.losses_on_records(w)
        if on_records:
            found.append(window_case(pool, w, lossStepsOnRecords=dict(on_records)))
    return sorted(found, key=lambda c: (-c.row["lossStepsOnRecords"].get("commanded", 0),
                                        -sum(c.row["lossStepsOnRecords"].values())))


def complex_interaction(pool: Pool) -> list[Case]:
    found = []
    for w in range(len(pool.windows)):
        rows = pool.rows[w]
        if (len(rows) >= 2 and all_landed_no_loss(pool, w)
                and all(r["headingWords"] > 0 and r["speedWords"] > 0 for r in rows)):
            found.append(window_case(pool, w, aircraftPerMinute=(len(rows) + rows[0]["traffic"]) * 60.0
                                     / rows[0]["spanS"]))
    return sorted(found, key=lambda c: (-c.row["commanded"], -c.row["aircraftPerMinute"]))


def detour(pool: Pool) -> list[Case]:
    found = []
    for w in range(len(pool.windows)):
        # a window case holds every commanded aircraft: none may have answered for a loss (those are kind 4's)
        if w in pool.not_rebuilt or any(r["answered"] for r in pool.rows[w]):
            continue
        for r in pool.rows[w]:
            if r["commanded"] < 2 or not (r["landed"] and not r["inLoss"] and r["routes"]):
                continue
            conflicts = pool.recorded_route_conflicts(w, r["member"])
            if conflicts:
                found.append(window_case(pool, w, detouring=r["datasetId"], arcAdeM=r["arcAdeM"],
                                         recordedRouteConflictsWith=conflicts))
    return sorted(found, key=lambda c: -c.row["arcAdeM"])


#: The kinds in the order they are taken (module docstring).
CASES = (
    Kind("fail_touch_ground", "Failure: ground contact before landing",
         "ground contact before landing; filled with a landing_failed crossing above the speed gate", False, None,
         (("ground contact", 10, ground_contact), ("overspeed at the threshold", None, overspeed)), 10),
    Kind("fail_out_of_time", "Failure: out of time", "timeout", False, None,
         (("timeout", 10, timed_out),), 10),
    Kind("ood_generation", "Generation out of distribution",
         "landed after a go-around; landed with the largest arc ADE (routes, observed without faults)", False, None,
         (("go-around, then landed", 5, go_around_landed), ("largest arc ADE, landed", 5, largest_arc_landed)), 10),
    Kind("fail_loss_of_separation", "Failure: responsible for a loss of separation",
         "a commanded aircraft responsible for a loss of separation (against a business jet or across a crossing runway "
         "first); every commanded aircraft of its window", True, "KRDU",
         (("responsible for a loss", 10, answered),), 10),
    Kind("avoid_observed_recorded_loss", "Recorded traffic loses separation, flown keeps it",
         "a loss on the records with a commanded aircraft; flown: every commanded aircraft landed, no loss", True, None,
         (("records lose separation", 5, recorded_loss),), 5),
    Kind("complex_interaction", "Interaction in complicated traffic",
         "most commanded aircraft, then aircraft a minute; all landed, no loss, heading and speed words said", True, None,
         (("complicated traffic", 4, complex_interaction),), 4),
    Kind("avoid_observed_detour", "Detour around the traffic",
         "landed, in no loss; its recorded route conflicts with another commanded aircraft as flown; largest arc ADE",
         True, None, (("recorded route would conflict", 5, detour),), 5),
)


def spread(candidates: Sequence[Case], count: int, taken: set[str]) -> list[Case]:
    """``count`` of ``candidates`` (in rank order) whose flights no other pick holds (``taken``, which gets theirs): in
    passes over the candidates, a new day and runway first, then a new day, then any (module docstring)."""
    chosen: list[Case] = []
    for rule in ("day and runway", "day", "any"):
        for case in candidates:
            if len(chosen) == count:
                break
            if case.flights & taken:
                continue
            new_day = case.day not in {c.day for c in chosen}
            new_runway = case.runway not in {c.runway for c in chosen}
            if rule == "any" or (new_day and (rule == "day" or new_runway)):
                chosen.append(case)
                taken |= case.flights
    return sorted(chosen, key=candidates.index)


def choose(kind: Kind, pools: dict[str, Pool], taken: set[str]) -> tuple[list[tuple[str, Case]], dict[str, Any]]:
    """A kind's cases (module docstring): each group's candidates by airport, the airport with the most of them (summed
    over the groups, each up to its count) first, filled from the next airports."""
    by_airport = {code: [group(pool) for _, _, group in kind.groups] for code, pool in pools.items()}
    usable = {code: sum(min(kind.total if n is None else n, len([c for c in found if not c.flights & taken]))
                        for (_, n, _), found in zip(kind.groups, groups))
              for code, groups in by_airport.items()}
    order = sorted(usable, key=lambda code: (code != kind.airport, -usable[code]))
    picked: list[tuple[str, Case]] = []
    counts: dict[str, Any] = {"candidates": {label: {code: len(by_airport[code][g]) for code in order}
                                             for g, (label, _, _) in enumerate(kind.groups)}}
    short = {}
    for g, (label, count, _) in enumerate(kind.groups):
        count = kind.total - len(picked) if count is None else count
        got: list[Case] = []
        for code in order:
            got += spread(by_airport[code][g], count - len(got), taken)
            if len(got) == count:
                break
        picked += [(label, c) for c in got]
        if len(got) < count:
            short[label] = {"asked": count, "found": len(got)}
    counts["short"] = short
    return picked, counts


# ---- the case sets
def case_sample(pool: Pool, set_id: str, cases: Sequence[Case], chose: str) -> dict[str, Any]:
    """The pool's sample with only ``cases``' windows (in pool order, a window once), the commanded aircraft of each
    case (a window case: all), and the flights they command."""
    keep: dict[int, set[str] | None] = {}
    for case in cases:
        if case.aircraft is None:
            keep[case.window] = None
        elif keep.get(case.window, set()) is not None:
            keep.setdefault(case.window, set()).update(case.aircraft)
    windows = []
    for w in sorted(keep):
        entry = copy.deepcopy(pool.sample["windows"][w])
        if keep[w] is not None:
            entry["commanded"] = [a for a in entry["commanded"] if a["datasetId"] in keep[w]]
        windows.append(entry)
    commanded = {a["datasetId"] for entry in windows for a in entry["commanded"]}
    sample = {**pool.sample, "setId": set_id, "windows": windows,
              "flights": [f for f in pool.sample["flights"] if f["datasetId"] in commanded],
              "cohort": {**pool.sample["cohort"], "windows": len(windows),
                         "chosenFrom": {"set": pool.sample["setId"], "chose": chose,
                                        "windows": sorted(keep)}}}
    return sample


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--pool", type=Path, required=True, help="the pool's airports root (the export's --root)")
    parser.add_argument("--pool-set", required=True, help="the pool's set id")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--set-prefix", required=True,
                        help="the case sets' ids begin with it (a category key in Evaluate holds the set id)")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    pool_root, out = (repo_path(p) for p in (args.pool, args.out))
    if out.exists():
        parser.error(f"{out} exists; cases are written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; cases are written from a commit")
    airports = sorted(p.name for p in pool_root.iterdir() if (p / "training" / FILES.index_file).is_file())
    samples = {code: FILES.listed_set(pool_root / code / "training", code, args.pool_set)[1] for code in airports}
    model = {json.dumps(s["model"], sort_keys=True) for s in samples.values()}
    if len(model) != 1:
        parser.error("the pool's airports hold sets of different models")
    model = samples[airports[0]]["model"]
    if len(model["rounds"]) != 1 or model["rounds"][0] == "start":
        parser.error(f"the pool holds rounds {model['rounds']}: a pool is one trained round")
    # a set's name is shown in Evaluate: no campaign or decision id (viewer AV65), no round (the publisher adds it)
    campaign = this_checkout(model["campaign"])
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    paths = CampaignPaths.of(inputs_here(record["inputs"]))
    open_closed_loop(paths.instructions, paths.executor)
    settings = multi_settings_of(record)
    if spoken_contract(model) != settings.masks:
        parser.error(f"the pool spoke under the mask contract {spoken_contract(model).name}, the campaign under "
                     f"{settings.mask_contract}")
    context = open_context(paths, torch.device("cpu"), masks=settings.masks, variation=settings.executor_variation,
                           recorded_traffic=settings.recorded_traffic,
                           recorded_losses=settings.recorded_losses, formal=False, data=False, splits=("select",))
    faulty = set(faulty_flights(paths.instructions, "select"))
    every_window = selection_windows(context, settings, "select")
    pools = {}
    for code, sample in samples.items():
        cohort = sample["cohort"]
        windows = [w for w in every_window if w.scene.geometry.code == code]
        if cohort["form"] != "drawn" or cohort["perAirport"] < len(windows):
            parser.error(f"{code}: the pool is not every select window of the airport ({cohort['form']}, "
                         f"{cohort['perAirport']} of {len(windows)})")
        changed = {c["datasetId"] for c in cohort["changedByExecutor"]}
        kept = [w for w in windows if not changed & {r.key for r in w.commanded_all}]
        held = [sorted(a["datasetId"] for a in entry["commanded"]) for entry in sample["windows"]]
        if [sorted(r.key for r in w.commanded_all) for w in kept] != held:
            parser.error(f"{code}: the pool's windows are not the campaign's select windows in their order")
        pools[code] = Pool(sample, kept, context, faulty)
        print(f"{code}: {len(kept)} windows, {sum(len(r) for r in pools[code].rows)} commanded aircraft; "
              f"{len(pools[code].not_rebuilt)} windows' flown positions not rebuilt", flush=True)
    taken: set[str] = set()
    kinds, written = [], []
    recorded: dict[str, dict[str, list[dict[str, float | None]]]] = {}
    out.mkdir(parents=True)
    for kind in CASES:
        picked, counts = choose(kind, pools, taken)
        sets = []
        if kind.per_window:
            groups = [(f"{args.set_prefix}_{kind.set_id}_{k + 1}", f"{kind.name} · case {k + 1}",
                       [case]) for k, (_, case) in enumerate(picked)]
        else:
            groups = [(f"{args.set_prefix}_{kind.set_id}", f"{kind.name}",
                       [case for _, case in picked])]
        for set_id, name, cases in groups:
            for code in sorted({c.airport for c in cases}):
                mine = [c for c in cases if c.airport == code]
                sample = case_sample(pools[code], set_id, mine, kind.chose)
                times = [pools[code].recorded_loss_times_s(w) for w in sample["cohort"]["chosenFrom"]["windows"]]
                recorded.setdefault(set_id, {})[code] = [
                    {a["datasetId"]: t[a["datasetId"]] for a in entry["commanded"]}
                    for t, entry in zip(times, sample["windows"], strict=True)]
                training = out / "airports" / code / "training"
                existing = FILES.read_index(training, code, set_id)
                entry = index_entry(STAGE, set_id, name, sample)
                FILES.require_writable(training, code, entry, existing)
                write_procedure(training, procedure_text(context.finals[code]))
                written.append(str(FILES.write_set(training, code, entry, stage_a_files.serialise(sample), existing)))
            sets.append({"set": set_id, "airports": sorted({c.airport for c in cases})})
        kinds.append({"kind": kind.set_id, "name": kind.name, "chose": kind.chose, "perWindow": kind.per_window,
                      **counts, "sets": sets,
                      "cases": [{"group": label, **case.row} for label, case in picked]})
        print(f"{kind.set_id}: {len(picked)} cases at {sorted({c.airport for _, c in picked})}"
              f"{', short ' + str(counts['short']) if counts['short'] else ''}", flush=True)
    write_json_atomic(out / "cases.json", {
        "schema": CASES_SCHEMA, "written_utc": utc_now(), "git": git, "smoke": args.smoke,
        "pool": {"root": repo_relative(pool_root), "set": args.pool_set, "campaign": repo_relative(campaign),
                 "round": model["rounds"][0], "windows": {c: len(p.windows) for c, p in pools.items()},
                 "notRebuilt": {c: p.not_rebuilt for c, p in pools.items()},
                 "aircraft": {c: sum(len(r) for r in p.rows) for c, p in pools.items()}},
        "kinds": kinds,
        "rows": [row for pool in pools.values() for rows in pool.rows for row in rows]})
    write_json_atomic(out / "recorded_losses.json", {
        "schema": RECORDED_LOSSES_SCHEMA, "written_utc": utc_now(), "git": git, "smoke": args.smoke,
        "clock": "s on each window's clock (its step 0)", "sets": recorded})
    print(f"cases → {out} ({len(written)} sets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
