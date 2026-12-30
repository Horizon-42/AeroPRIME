"""One optimizer solve of an edited Solve scene (`docs/apps/frontend/38-solve-view.md` §3.4): a process of its own, started
by `optimizer_jobs.OptimizerJobs`.

    ./py -m aeroviz_backend.solve.optimizer_job --spec <spec.json> --out <job dir>

``spec.json`` is `engine.Line.optimizer_scene`'s answer with the page's ``settings`` (`optimizer_settings.read_settings`:
the collocation defect, the mesh and IPOPT's cap — the keywords every solve of the job takes). Its ``window`` is the
edited scene as the optimizer flies it, made in the model line's worker by the batch's own code from the shared window
layer (`traffic.layer_window.OptimizerWindow`, architecture plan step 4.5e): each commanded aircraft's scenario, built
from its record's rows from the time it is commanded and flown to its pinned runway, and the scene's recorded traffic as
the page's entry shifts moved it, each flight with its runway in force and go-around flag. The job reads no roster. It
puts the page's start in place of each scenario's own (the position, heading, height, speed and path angle the page
draws; an aircraft taken over at t0 keeps the optimizer's start fitted on its record). Then the optimizer flies the
mode:

* `single` — the aircraft alone (`traffic.loop.fly_in_traffic`; its real window holds no other flight);
* `multiOne` — the aircraft in its real window's recorded traffic (`traffic.loop.fly_in_traffic`);
* `multiAll` — the scene's commanded aircraft scheduled and flown in slot order (`traffic.block.fly_block`); an
  aircraft whose solve fails flies its record.

Each flown aircraft's landing is the evaluation's verdict on its replay (`landing`, as the two-tier answer's), and it is
judged once more against all the others as they flew (`traffic.block.block_checks`, M2's last check): its first loss of
separation it answers for is its loss. No optimizer code is changed: only its library functions are called.

``progress.json`` says what the job is doing; ``state.json`` is the last write: ``{"state": "done", "answer"}`` or
``{"state": "failed", "error"}``. The answer has the two-tier answer's form (`engine.Line.solve`), with ``solver``
``"optimizer"`` and ``notFlown`` (the commanded aircraft that flew their records, and why).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# own, not `aeroviz_backend.paths`: importing that puts the lanes first on sys.path, before this job sets its own
REPO_ROOT = Path(__file__).resolve().parents[3]
OPTIMIZATION = REPO_ROOT / "optimization"
PROGRESS_FILE, STATE_FILE = "progress.json", "state.json"
STATE_DONE, STATE_FAILED = "done", "failed"
#: The answer's ``solver`` (`engine.SOLVER` is the two-tier model's; the page's `SolveSolver` mirrors both).
SOLVER = "optimizer"
#: The outcome of a flown aircraft by the evaluation's verdict on its replay's threshold crossing — the two-tier judge's
#: outcome names (`simulation/judge/landing.py`); the optimizer flies to the threshold by construction (no go-around, no other end).
OUTCOMES = {"pass": "landed", "fail": "landing_failed"}


def _paths() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import import_roots

    import_roots.install()
    if str(OPTIMIZATION) not in sys.path:
        sys.path.insert(0, str(OPTIMIZATION))


def landing(evaluation_record: dict[str, Any], contexts: dict) -> tuple[str, tuple[str, float] | None]:
    """``(outcome, (runway, crossing time s) or None)`` of a flown aircraft: the evaluation's verdict on its replay record
    (`ScenarioOptimization.evaluation`) on the runway's context from ``contexts`` (`trajectory_data_process.harvest.assessment_context.contexts_for_airport`), no
    wind — as the two-tier answer is graded (`judge.landing.landing_verdict`). A replay that does not reach the
    threshold plane fails without a crossing (None, as the two-tier answer's ``landing`` null). A verdict other than pass
    or fail is refused by name."""
    from judge.context import resolve_context
    from judge.metrics import evaluate_record
    from judge.records import record_from_dict

    record = record_from_dict(evaluation_record)
    graded = evaluate_record(record, context=resolve_context(record, contexts))
    if graded.verdict not in OUTCOMES:
        raise ValueError(f"{graded.record_id}: the evaluation reads the optimizer's crossing as {graded.event_status}, "
                         f"verdict {graded.verdict} ({graded.reason})")
    crossing = None if graded.deviation is None else (record.runway, graded.deviation.flight_time_s)
    return OUTCOMES[graded.verdict], crossing


def write_json(path: Path, record: dict[str, Any]) -> None:
    """Write ``record`` whole: to a temporary file, then renamed (a reader never sees half a file)."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class Progress:
    """``progress.json``: the phase, and how many of the aircraft are done."""

    def __init__(self, out: Path) -> None:
        self.path, self.phase_name, self.done, self.total = out / PROGRESS_FILE, "reading traffic", 0, None
        self._write()

    def _write(self) -> None:
        write_json(self.path, {"phase": self.phase_name, "done": self.done, "total": self.total})

    def phase(self, phase: str) -> None:
        self.phase_name = phase
        self._write()

    def finished(self, done: int, total: int, _flight_key: str | None = None) -> None:
        self.done, self.total = done, total
        self._write()


def aircraft_answer(a: Mapping[str, Any], scenario: Any, result: Any, *, callsign: str, t0_utc: float,
                    check: tuple[Any, Any] | None, key_of: Any, contexts: dict) -> dict[str, Any]:
    """One flown commanded aircraft of the answer: its scene entry ``a``, the scenario it flew (its airframe draws its
    attitude) and its ``result``; ``check`` its window and the separation found (`block_checks`; None in mode
    `single`)."""
    states = result.simulator_states
    loss = None
    if check is not None:
        window, found = check
        answered = [c for c in found.conflicts if c.responsible]
        if answered:
            c = min(answered, key=lambda c: c.t_s)
            loss = {"utc": t0_utc + c.t_s, "other": key_of(window.recorded[c.other].flight_key)}
    outcome, crossing = landing(result.evaluation, contexts)
    return {
        "key": a["key"], "callsign": callsign, "outcome": outcome, "goArounds": 0,
        "givenRows": 0, "startUtc": t0_utc, "saidRunway": None,
        "landing": None if crossing is None else {"runway": crossing[0], "utc": t0_utc + crossing[1]},
        "loss": loss,
        "trained": a["trained"], "free": a["free"], "times": [t0_utc + s.t for s in states],
        "latDeg": [round(s.lat, 7) for s in states], "lonDeg": [round(s.lon, 7) for s in states],
        "heightMslM": [round(s.alt, 2) for s in states],
        "attitude": drawn_attitude(states, result.evaluation["controls"], scenario.dynamics("the drawn attitude")[0])}


def drawn_attitude(states: Sequence[Any], controls: Sequence[Mapping[str, float]], aircraft: Any) -> dict[str, Any]:
    """A flown record's attitude as Learning draws the executor's (`training_attitude.attitude`, as a Training file
    writes it): each state (`StateSample`) with the bank and load factor the actuators had reached there (the record's
    ``controls``, one a state) and the airframe the optimizer flew (`openap_airframe` of ``aircraft``, the executor's
    `openap` row)."""
    _paths()
    import numpy as np

    from aircraft.openap_performance import openap_airframe
    from executor.inputs import AeroRow
    from ts_transformer.campaign.training_attitude import attitude, attitude_payload

    if len(controls) != len(states):
        raise ValueError(f"{len(controls)} controls for {len(states)} states")
    polar = openap_airframe(aircraft).aero
    return attitude_payload(attitude(
        np.array([[s.lat, s.lon, s.alt, s.V, s.psi, s.gamma, s.m] for s in states]),
        np.array([c["bank_rad"] for c in controls]), np.array([c["load_factor"] for c in controls]),
        np.array(AeroRow(polar.S, polar.Cl_max, polar.Cd0, polar.k, polar.stall_threshold, polar.k_stall))))


def run(spec: dict[str, Any], progress: Progress) -> dict[str, Any]:
    """The answer to ``spec`` (module docstring)."""
    _paths()
    import numpy as np

    from optimization_run_config import DEFAULT_MAX_DURATION_S, DEFAULT_ROLLOUT_DT_S
    from scenario_solve import DEFAULT_PROCEDURE_ROOT
    from traffic import rules
    from traffic.block import block_checks, fly_block
    from traffic.layer_window import OptimizerWindow
    from traffic.loop import BaselineFailed, LoopSettings, fly_in_traffic
    from aerodynamic_model.common import GeodeticState
    from evaluation.cli import DEFAULT_CIFP, DEFAULT_CONFIG
    from trajectory_data_process.harvest.assessment_context import contexts_for_airport
    from geokit import compass_bearing_to_math_enu_rad
    from trajectory_data_process.harvest.airports import load_airport

    started = time.perf_counter()
    airport, mode, commanded = spec["airport"], spec["mode"], spec["aircraft"]
    window = OptimizerWindow.from_json(spec["window"])
    if len(window.scenarios) != len(commanded):
        raise ValueError(f"{len(window.scenarios)} commanded scenarios for {len(commanded)} commanded aircraft")
    traffic = window.traffic
    settings = LoopSettings()
    # the page's settings (`optimizer_settings.read_settings`, read at the request): the library's solve keywords
    solve_options = {"verbose": False, **spec["settings"]}
    common = {"procedure_root": DEFAULT_PROCEDURE_ROOT, "max_duration": DEFAULT_MAX_DURATION_S,
              "rollout_dt_s": DEFAULT_ROLLOUT_DT_S, "solve_options": solve_options}

    def callsign(name: str) -> str:
        """A flight's callsign: the first part of the name the optimizer gives it (`identity.flight_key`)."""
        return name.partition("_")[0]

    # ---- the commanded scenarios: the window's, the page's start in place of the optimizer's own (an aircraft taken
    # over at t0 keeps its own start: the page has none for it)
    scenarios = []
    for a, scenario in zip(commanded, window.scenarios):
        if a["start"] is not None:
            s = a["start"]
            scenario = replace(scenario, initial=GeodeticState(
                latitude=s["latDeg"], longitude=s["lonDeg"], altitude=s["heightMslM"], V=s["speedMps"],
                psi=compass_bearing_to_math_enu_rad(math.radians(s["headingDeg"])),
                gamma=math.radians(s["pathAngleDeg"]), m=scenario.initial.m))
        scenarios.append((a, scenario))

    def name(scenario: Any) -> str:
        return scenario.source["flight_key"]

    # ---- the solve
    flown: dict[str, Any] = {}            # the optimizer's name of a flight → its record (ScenarioOptimization)
    errors: dict[str, str] = {}
    if mode in ("single", "multiOne"):
        # the controlled aircraft's real window: in `single` its traffic is its own record alone
        (_a, scenario), = scenarios
        progress.finished(0, 1)
        progress.phase("optimizing 1 of 1")
        try:
            result, _sidecar, _solve = fly_in_traffic(scenario, traffic, settings=settings, **common)
            flown[name(scenario)] = result
        except BaselineFailed as exc:
            errors[name(scenario)] = str(exc).partition("\n")[0]
        progress.finished(1, 1)
    else:
        progress.finished(0, len(scenarios))
        results, _summary = fly_block([s for _a, s in scenarios], traffic, settings=settings,
                                      on_progress=progress.finished, on_phase=progress.phase, **common)
        for item in results:
            if item.result is None:
                errors[name(item.scenario)] = item.error
            else:
                flown[name(item.scenario)] = item.result
    not_flown = [{"key": a["key"], "callsign": callsign(name(s)), "reason": f"no path found: {errors[name(s)]}"}
                 for a, s in scenarios if name(s) in errors]

    # ---- the answer: each flown aircraft judged against all the others as they flew
    progress.phase("judging separation")

    def key_of(flight: str) -> str:
        return window.scene_keys[flight]

    # graded as the two-tier answer is graded (`judge.landing.landing_verdict`): the evaluation on the runway's
    # context, no wind
    contexts = contexts_for_airport(load_airport(airport, config_file=DEFAULT_CONFIG, cifp_file=DEFAULT_CIFP))
    checks = {} if mode == "single" else block_checks(
        [(s, flown[name(s)]) for _a, s in scenarios if name(s) in flown], traffic,
        procedure_root=DEFAULT_PROCEDURE_ROOT, step_s=settings.step_s, max_duration=DEFAULT_MAX_DURATION_S)
    aircraft = [aircraft_answer(a, s, flown[name(s)], callsign=callsign(name(s)), t0_utc=a["startUtc"],
                                check=checks.get(name(s)), key_of=key_of, contexts=contexts)
                for a, s in scenarios if name(s) in flown]

    # the recorded traffic drawn: every aircraft not flown (the commanded ones that flew their records too), over the
    # scene's time; none in mode `single`
    end = max((item["times"][-1] for item in aircraft), default=spec["t0Utc"] + spec["spanS"])
    recorded = []
    if mode != "single":
        for f in traffic.airborne(spec["step0Utc"], end, exclude=""):
            if f.flight_key in flown:
                continue
            inside = (f.t_utc_s >= spec["step0Utc"]) & (f.t_utc_s <= end)
            recorded.append({"key": key_of(f.flight_key), "callsign": callsign(f.flight_key),
                             "category": rules.category(f.typecode), "runway": f.runway,
                             "times": f.t_utc_s[inside].tolist(), "latDeg": np.round(f.lat_deg[inside], 7).tolist(),
                             "lonDeg": np.round(f.lon_deg[inside], 7).tolist(),
                             "heightMslM": np.round(f.alt_m[inside], 2).tolist()})
    return {"airport": airport, "mode": mode, "solver": SOLVER, "anchor": spec["anchor"], "spanS": spec["spanS"],
            "t0Utc": spec["t0Utc"], "step0Utc": spec["step0Utc"], "computeS": round(time.perf_counter() - started, 1),
            "aircraft": aircraft, "recorded": recorded, "notFlown": not_flown}


def main(argv: list[str] | None = None, *, fly: Callable[[dict[str, Any], Progress], dict[str, Any]] = run) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--spec", required=True, help="the job's spec.json")
    parser.add_argument("--out", required=True, help="the job directory")
    args = parser.parse_args(argv)
    out = Path(args.out)
    try:
        answer = fly(json.loads(Path(args.spec).read_text(encoding="utf-8")), Progress(out))
    except Exception as exc:  # noqa: BLE001 — the job boundary: whatever stopped it is the reason in state.json
        traceback.print_exc()
        write_json(out / STATE_FILE, {"state": STATE_FAILED, "error": f"{type(exc).__name__}: {exc}"[:400]})
        return 1
    write_json(out / STATE_FILE, {"state": STATE_DONE, "answer": answer})
    return 0


if __name__ == "__main__":
    from aeroviz_backend.parent_watch import BACKEND_PID_ENV, exit_with_parent

    exit_with_parent(int(os.environ[BACKEND_PID_ENV]))          # a job of a killed backend stops (B2)
    os.nice(10)
    raise SystemExit(main())
