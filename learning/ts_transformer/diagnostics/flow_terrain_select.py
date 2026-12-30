"""F0 and T0's model part of the flow and terrain mask plan (docs/learning/ts_transformer/two_tier/notes/
flow_and_terrain_mask.zh.md §1.6, §2.6): a stage D campaign's model flies the select windows once, and three reads are
made of what it flew and of the select days' records.

THE FLIGHT: the model (``--model``: a round's number) flies every select window (`Stage.selection`, `Stage.batches`)
once, draw 0, as the selection readout flies it (`multi_readout.read_batch`), on the CPU in this process, under the
campaign's mask contract or ``--contract``.

ETA (plan §1.2, its stated approximations): an aircraft established on runway R's final (before the threshold, at most
`ESTABLISHED_CROSS_M` off the centreline, its track within `ESTABLISHED_TRACK_DEG` of the course) has the distance to
the threshold along the course at the approach speed (`Separation.speed_mps`) left; any other the straight distance to
the join point J (the FAF on the extended centreline, `Final.faf_m`) at its present ground speed, then `faf_m` at the
approach speed. The time is put on the approach clock (`Separation.approach_time_s`). The plan's §1.2 names
`Final.entry_m` for J: that is a height; the FAF's distance is meant.

EARLY (plan §1.3): of an aircraft A with a runway R in force, the aircraft ranked are those with a runway related to R
as `same`, `single` or `dependent` (departures and aircraft with no runway are not ranked); its leader L is the one
ranked just before it by ETA; its earliness u = ETA_L + gap_s(L, A) − ETA_A; it is early when u > `TAU_S`.

READ 1, F0 (1): each commanded aircraft that lost separation (its loop's verdict: it was responsible), at each step
from `LOOK_BACK_S` to `HORIZON_S` (the separation mask's) before its loss: was it early (not established), how early,
and was its leader at the last of these steps the aircraft it lost separation to. The base rate: every commanded
aircraft, every `CONTROL_EVERY` steps of its flight: the share of its steps (not established) that are early.

READ 2, F0 (2), on the records of the select days (the plan said the train days: the select days' scenes are already
open, and the question — is the ETA close enough — needs no train day): each recorded arrival every `RECORDED_EVERY_S`,
while early and not established, its ETA `HORIZON_S` later on its record against the ETA of its present velocity held
for `HORIZON_S` (a straight line: the all-unchanged row's motion, without its turn or wind): the share earlier than
held by more than each of `EPSILONS_S` — the records the weak rule would have refused. The same of its steps not early.
It reads the recorded motion, not the labelled words (a labelled row flown by the executor is not this motion).

READ 3, T0's model part: each commanded aircraft's states from its first predicted step (a taken-over aircraft's
given rows included), the points more than `FAR_M` from every candidate
threshold, against the three floors of `terrain_clearance_recorded` (the same shares and lowest clearance).

WRITES ``--out``/result.json.

    ./py -m ts_transformer.diagnostics.flow_terrain_select --campaign outputs/learning/POOLED/multi/<campaign> \\
        --model 7 --out <a new directory> [--contract approach-v6]
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from data_roots import repo_path
from traffic_scene.runway_schedule import DEPENDENT, SAME, SINGLE, Separation
from traffic_windows.judge import scene_aircraft
from traffic_windows.recorded import AircraftAt
from ts_transformer.campaign.multi_readout import read_batch
from ts_transformer.campaign.multi_round import round_model, stage_d
from ts_transformer.campaign.multi_settings import multi_settings_of
from ts_transformer.campaign.round_loop import inputs_here
from ts_transformer.campaign.round_settings import CampaignPaths, open_context
from ts_transformer.diagnostics.terrain_clearance_recorded import (
    BLOCK, BUFFERS_NM, FAR_M, THRESHOLDS_M, buffered, read_dem, sample, tops,
)
from ts_transformer.multi.census import loop_positions
from vocabulary.masks.contracts import CONTRACTS
from vocabulary.masks.separation import HORIZON_S
from geokit import METRES_PER_DEG_LAT, NM_M

SPLIT = "select"
LOST = "lost_separation"
#: The plan's suggested tolerance (§1.3, open item Q3), s.
TAU_S = 20.0
#: The look-back before a loss, s.
LOOK_BACK_S = 600.0
#: Established on the final (module docstring).
ESTABLISHED_CROSS_M = 500.0
ESTABLISHED_TRACK_DEG = 30.0
#: The relations ranked in one sequence (plan §1.3).
RANKED = (SAME, SINGLE, DEPENDENT)
#: The base rate's steps: every this many window steps.
CONTROL_EVERY = 6
#: READ 2's sampling of each record, s.
RECORDED_EVERY_S = 24.0
#: READ 2's tolerances ε, s.
EPSILONS_S = (0.0, 10.0, 20.0, 30.0)


def etas(at: np.ndarray, velocity: np.ndarray, time_s: float, runways: np.ndarray, finals, separation: Separation
         ) -> tuple[np.ndarray, np.ndarray]:
    """``[N]`` the ETAs on the approach clock of aircraft at ``at`` (e, n) moving at ``velocity`` (e, n m/s), each to
    its own candidate ``runways[i]``, and whether each is established on that final (module docstring)."""
    eta, established = np.empty(len(at)), np.empty(len(at), dtype=bool)
    for runway in np.unique(runways):
        rows = runways == runway
        final = finals[runway]
        candidate = final.geometry.candidates[runway]
        course = math.radians(candidate.course_deg)
        ue, un = math.sin(course), math.cos(course)
        de, dn = at[rows, 0] - candidate.threshold_e_m, at[rows, 1] - candidate.threshold_n_m
        before = -(de * ue + dn * un)
        cross = np.abs(de * un - dn * ue)
        speed = np.hypot(velocity[rows, 0], velocity[rows, 1])
        along = (velocity[rows, 0] * ue + velocity[rows, 1] * un) / speed
        on = (before > 0) & (cross <= ESTABLISHED_CROSS_M) & (along >= math.cos(math.radians(ESTABLISHED_TRACK_DEG)))
        je, jn = candidate.threshold_e_m - final.faf_m * ue, candidate.threshold_n_m - final.faf_m * un
        joining = np.hypot(at[rows, 0] - je, at[rows, 1] - jn) / speed + final.faf_m / separation.speed_mps
        left = np.where(on, before / separation.speed_mps, joining)
        eta[rows] = separation.approach_time_s(candidate.ident, time_s + left)
        established[rows] = on
    return eta, established


def early(aircraft: AircraftAt, k: int, time_s: float, step_s: float, finals, separation: Separation
          ) -> tuple[float, int, bool] | str:
    """Aircraft ``k``'s earliness u, its leader's index and whether it is established (module docstring); or why it has
    none: ``"no runway"`` (none in force, or no known motion), ``"no leader"``."""
    runway = int(aircraft.runway_index[k])
    if runway < 0 or not aircraft.known[k]:
        return "no runway"
    ident = finals[runway].geometry.candidates[runway].ident
    idents = [finals[r].geometry.candidates[r].ident if r >= 0 else None for r in aircraft.runway_index]
    ranked = [i for i in range(len(aircraft)) if aircraft.runway_index[i] >= 0 and aircraft.known[i]
              and aircraft.departure_runway[i] is None and separation.relation(idents[i], ident) in RANKED]
    velocity = (aircraft.at[ranked, :2] - aircraft.before[ranked, :2]) / step_s
    eta, established = etas(aircraft.at[ranked, :2], velocity, time_s, aircraft.runway_index[ranked], finals,
                            separation)
    mine = ranked.index(k)
    ahead = [p for p in range(len(ranked)) if eta[p] < eta[mine]]
    if not ahead:
        return "no leader"
    lead = max(ahead, key=lambda p: eta[p])
    leader = ranked[lead]
    gap = separation.gap_s(idents[leader], aircraft.category[leader], ident, aircraft.category[k])
    return float(eta[lead] + gap - eta[mine]), leader, bool(established[mine])


def step_aircraft(window, positions, step: int) -> AircraftAt | None:
    """The commanded aircraft (at ``positions``) and the recorded ones of ``window`` at ``step``, commanded first."""
    time_s = window.step_s(step)
    present = [a for a in (positions.at(k, time_s) for k in range(len(window.commanded_all))) if a is not None]
    if not present:
        return None
    return scene_aircraft(AircraftAt.of(present), window.others_at(step))


class FlowRead:
    """READ 1 (module docstring), window by window."""

    def __init__(self) -> None:
        self.losses = []
        self.control = defaultdict(lambda: [0, 0])     # outcome → [early steps, steps]

    def add(self, window, ends, start: int, context) -> None:
        code = window.scene.geometry.code
        finals, separation, step_s = context.finals[code], context.separations[code], context.words.spec.step_s
        positions = loop_positions(window, ends, start, context.words)
        interval = window.scene.interval_s
        keys = [r.key for r in window.commanded_all]
        for member, end in enumerate(ends):
            if end.outcome == LOST and end.loss_step is not None:
                self.losses.append(self._loss(window, positions, keys[member], end, interval, finals, separation,
                                              step_s, code))
        last = int(round((positions.end_s - window.step0_s) / interval))
        for step in range(0, last + 1, CONTROL_EVERY):
            aircraft = step_aircraft(window, positions, step)
            if aircraft is None:
                continue
            for member, end in enumerate(ends):
                if keys[member] not in aircraft.keys:
                    continue
                found = early(aircraft, aircraft.keys.index(keys[member]), window.step_s(step), step_s, finals,
                              separation)
                if isinstance(found, str) or found[2]:
                    continue
                count = self.control[end.outcome]
                count[0] += found[0] > TAU_S
                count[1] += 1

    @staticmethod
    def _loss(window, positions, key, end, interval, finals, separation, step_s, code) -> dict:
        last = end.loss_step - int(math.ceil(HORIZON_S / interval))
        first = end.loss_step - int(math.ceil(LOOK_BACK_S / interval))
        us, leader_at_last, why = [], None, defaultdict(int)
        for step in range(first, last + 1):
            aircraft = step_aircraft(window, positions, step)
            if aircraft is None or key not in aircraft.keys:
                why["not in the air"] += 1
                continue
            found = early(aircraft, aircraft.keys.index(key), window.step_s(step), step_s, finals, separation)
            if isinstance(found, str) or found[2]:
                why[found if isinstance(found, str) else "established"] += 1
                continue
            us.append(found[0])
            if step == last:
                leader_at_last = aircraft.keys[found[1]]
        at_loss = step_aircraft(window, positions, end.loss_step)
        runways = [int(at_loss.runway_index[at_loss.keys.index(k)]) for k in (key, end.other)]
        idents = [finals[r].geometry.candidates[r].ident if r >= 0 else None for r in runways]
        relation = separation.relation(*idents) if None not in idents else "no runway"
        return {"airport": code, "key": key, "other": end.other, "relation_at_loss": relation,
                "steps_read": len(us), "steps_not_read": dict(why),
                "max_u_s": round(max(us), 1) if us else None, "early_steps": sum(u > TAU_S for u in us),
                "u_at_horizon_s": round(us[-1], 1) if leader_at_last is not None else None,
                "leader_is_other": leader_at_last == end.other if leader_at_last is not None else None}

    def summary(self) -> dict:
        losses = self.losses
        read = [x for x in losses if x["steps_read"]]
        at_horizon = [x for x in read if x["u_at_horizon_s"] is not None]
        relations = defaultdict(int)
        for x in losses:
            relations[x["relation_at_loss"]] += 1
        not_read = defaultdict(int)
        for x in losses:
            for why, n in x["steps_not_read"].items():
                not_read[why] += n
        return {"tau_s": TAU_S, "look_back_s": [HORIZON_S, LOOK_BACK_S],
                "losses": len(losses), "pair_relation_at_loss": dict(relations),
                "steps_read": sum(x["steps_read"] for x in losses), "steps_not_read": dict(not_read),
                "losses_with_steps_read": len(read),
                "early_at_some_step": sum(x["early_steps"] > 0 for x in read),
                "early_at_horizon": sum(x["u_at_horizon_s"] > TAU_S for x in at_horizon),
                "read_at_horizon": len(at_horizon),
                "leader_at_horizon_is_the_other": sum(bool(x["leader_is_other"]) for x in at_horizon),
                "max_u_s_quantiles": quantiles([x["max_u_s"] for x in read]),
                "base_rate_early_share_of_steps": {o: {"early": c[0], "steps": c[1],
                                                       "share": round(c[0] / c[1], 4) if c[1] else None}
                                                   for o, c in sorted(self.control.items())},
                "per_loss": losses}


def quantiles(values) -> dict:
    v = np.asarray(values, dtype=float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), **{f"p{q}": round(float(np.percentile(v, q)), 1) for q in (10, 50, 90)},
            "max": round(float(v.max()), 1)}


def base_scene(scene):
    while hasattr(scene, "base"):
        scene = scene.base
    return scene


def recorded_read(windows, context) -> dict:
    """READ 2 (module docstring) on each select day's scene once."""
    scenes = {id(s): s for s in (base_scene(w.scene) for w in windows)}
    out = defaultdict(lambda: {"early": [], "not_early": [], "states": 0})
    for scene in scenes.values():
        code = scene.geometry.code
        finals, separation, interval = context.finals[code], context.separations[code], scene.interval_s
        for flight in scene.flights:
            if not flight.arrival:
                continue
            t = flight.first_step_s
            while t + HORIZON_S <= flight.end_s - interval:
                grid_t = round(t / interval) * interval
                aircraft = AircraftAt.of([f.at_step(grid_t, interval) for f in scene.in_air(grid_t)])
                k = aircraft.keys.index(flight.key)
                found = early(aircraft, k, grid_t, flight.step_s, finals, separation)
                t += RECORDED_EVERY_S
                if isinstance(found, str) or found[2]:
                    continue
                runway = int(aircraft.runway_index[k])
                velocity = ((aircraft.at[k, :2] - aircraft.before[k, :2]) / flight.step_s)[None]
                later = flight.row_at(grid_t + HORIZON_S)
                at_later = np.array([[flight.e_m[later], flight.n_m[later]]])
                v_later = (at_later - np.array([[flight.e_m[later - 1], flight.n_m[later - 1]]])) / flight.step_s
                recorded, _ = etas(at_later, v_later, grid_t + HORIZON_S, np.array([runway]), finals, separation)
                held, _ = etas(aircraft.at[k, :2][None] + HORIZON_S * velocity, velocity, grid_t + HORIZON_S,
                               np.array([runway]), finals, separation)
                out[code]["early" if found[0] > TAU_S else "not_early"].append(float(held[0] - recorded[0]))
                out[code]["states"] += 1
    result = {}
    for code, item in sorted(out.items()):
        result[code] = {"states": item["states"]}
        for name in ("early", "not_early"):
            d = np.asarray(item[name])
            result[code][name] = {"n": int(len(d)), **{f"earlier_than_held_by_{e:g}s": (
                round(float((d > e).mean()), 4) if len(d) else None) for e in EPSILONS_S}}
    return result


def terrain_read(flown: dict, context, scratch: Path) -> dict:
    """READ 3 (module docstring): ``flown`` each airport's commanded states ([rows, 3] e, n, MSL each)."""
    result = {}
    for code, tracks in sorted(flown.items()):
        geometry = context.geometries[code]
        heights, gt = read_dem(code, scratch)
        dy = abs(gt[5]) * METRES_PER_DEG_LAT
        dx = gt[1] * geometry.frame.m_per_deg_lon
        top = tops(code, heights, gt)
        floors = {"terrain": np.where(np.isfinite(heights), heights, -np.inf),
                  "b0.5": buffered(top, BUFFERS_NM[0] * NM_M, dy, dx),
                  "b3": buffered(top, BUFFERS_NM[1] * NM_M, dy, dx, block=BLOCK)}
        thresholds = np.array([[c.threshold_e_m, c.threshold_n_m] for c in geometry.candidates])
        lowest = {name: [] for name in floors}
        for states in tracks:
            far = np.min(np.hypot(states[:, None, 0] - thresholds[None, :, 0],
                                  states[:, None, 1] - thresholds[None, :, 1]), axis=1) > FAR_M
            if not far.any():
                continue
            lat, lon = geometry.frame.latlon_from_horizontal(states[far, 0], states[far, 1])
            clear = {name: states[far, 2] - sample(grid, gt, lon, lat) for name, grid in floors.items()}
            if not np.isfinite(clear["terrain"]).any():
                continue
            for name in floors:
                lowest[name].append(float(np.nanmin(clear[name])))
        result[code] = {"aircraft": len(lowest["terrain"]), "floors": {}}
        for name, values in lowest.items():
            v = np.array(values)
            result[code]["floors"][name] = {f"under_{t:.1f}m_pct": round(float((v < t).mean()) * 100, 3)
                                            for t in THRESHOLDS_M}
            result[code]["floors"][name]["lowest_m"] = round(float(v.min()), 1) if len(v) else None
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--model", type=int, required=True, help="a round's number")
    parser.add_argument("--contract", choices=sorted(CONTRACTS), help="default: the campaign's")
    parser.add_argument("--threads", type=int, default=4, help="torch threads")
    parser.add_argument("--batches", type=int, help="SMOKE: only the first N batches (stated in the result)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    campaign = repo_path(args.campaign)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    settings = multi_settings_of(record)
    if args.contract is not None:
        settings = replace(settings, mask_contract=args.contract)
    args.out.mkdir(parents=True, exist_ok=False)
    context = open_context(CampaignPaths.of(inputs_here(record["inputs"])), torch.device("cpu"), masks=settings.masks,
                           variation=settings.executor_variation, recorded_traffic=settings.recorded_traffic,
                           recorded_losses=settings.recorded_losses,
                           formal=True, data=False, splits=(SPLIT,))
    stage = stage_d()
    windows = stage.selection(context, settings, SPLIT)
    model = round_model(context, settings, campaign, args.model).eval()
    flow, flown, outcomes = FlowRead(), defaultdict(list), defaultdict(int)
    started = time.perf_counter()
    with torch.no_grad():
        for batch in stage.batches(windows, settings)[:args.batches]:
            parts = read_batch(model, context, windows, batch, settings, SPLIT, extra=lambda w, e, s: (s,))
            for place, (ends, _, _, _, start) in zip(batch, parts, strict=True):
                window = windows[place]
                flow.add(window, ends, start, context)
                for end in ends:
                    outcomes[end.outcome] += 1
                    every = int(round(window.scene.interval_s / context.words.spec.step_s))
                    flown[window.scene.geometry.code].append(
                        np.asarray(end.states[start * every:, :3], dtype=np.float64))
            print(f"{time.perf_counter() - started:7.0f} s  {sum(outcomes.values())} aircraft", flush=True)
    with tempfile.TemporaryDirectory() as scratch:
        terrain = terrain_read(flown, context, Path(scratch))
    result = {"campaign": str(campaign), "model": args.model, "contract": settings.masks.name, "batches": args.batches,
              "windows": len(windows), "outcomes": dict(outcomes),
              "flow_losses": flow.summary(), "flow_records": recorded_read(windows, context), "terrain_model": terrain}
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "flow_losses"}, indent=1))
    print(json.dumps({k: v for k, v in result["flow_losses"].items() if k != "per_loss"}, indent=1))


if __name__ == "__main__":
    main()
