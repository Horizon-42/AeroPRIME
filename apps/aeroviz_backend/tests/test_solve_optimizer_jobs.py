"""The Solve view's optimizer jobs (`solve/optimizer_jobs.py`, `solve/optimizer_job.py`): one job at a time, its states,
a cancel that stops its process group, a job that stops without an answer, the newest jobs kept; the job process's
boundary and its heading convention. The optimizer itself is not run here (a job's command is a small script)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import pytest

from aeroviz_backend.solve import optimizer_job
from aeroviz_backend.solve.optimizer_jobs import CANCELLED, DONE, FAILED, KEPT_JOBS, RUNNING, JobBusy, OptimizerJobs, UnknownJob

#: A job that writes its progress, waits ``wait_s`` (the spec's), then answers with the spec (or exits 3 without one).
SCRIPT = """
import json, sys, time
from pathlib import Path
spec, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
(out / "progress.json").write_text(json.dumps({"phase": "optimizing 1 of 1", "done": 0, "total": 1}))
time.sleep(spec["wait_s"])
if spec.get("exit"):
    sys.exit(spec["exit"])
(out / "state.json").write_text(json.dumps({"state": "done", "answer": {"echo": spec["echo"]}}))
"""


@pytest.fixture
def jobs(tmp_path):
    script = tmp_path / "job.py"
    script.write_text(SCRIPT, encoding="utf-8")
    service = OptimizerJobs(tmp_path / "jobs", command=lambda spec, out: [sys.executable, str(script), str(spec), str(out)])
    yield service
    service.close()


def wait_end(jobs: OptimizerJobs, job_id: str, timeout_s: float = 20.0) -> dict:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        status = jobs.status(job_id)
        if status["state"] != RUNNING:
            return status
        time.sleep(0.05)
    raise AssertionError(f"{job_id} still runs")


def test_a_job_runs_then_answers_and_a_second_start_waits_for_it(jobs):
    job = jobs.start({"wait_s": 1.0, "echo": 7})["jobId"]
    assert jobs.status(job)["state"] == RUNNING
    with pytest.raises(JobBusy, match=job):
        jobs.start({"wait_s": 0.0, "echo": 8})
    status = wait_end(jobs, job)
    assert status["state"] == DONE and status["answer"] == {"echo": 7}
    assert status["progress"]["phase"] == "optimizing 1 of 1"
    assert jobs.start({"wait_s": 0.0, "echo": 9})["jobId"] != job          # free again


def test_a_cancel_stops_the_job_and_a_job_without_an_answer_fails_with_its_exit_code(jobs):
    job = jobs.start({"wait_s": 30.0, "echo": 1})["jobId"]
    started = time.monotonic()
    assert jobs.cancel(job)["state"] == CANCELLED
    assert time.monotonic() - started < 10.0 and jobs.jobs[job].process.poll() is not None
    failed = wait_end(jobs, jobs.start({"wait_s": 0.0, "echo": 2, "exit": 3})["jobId"])
    assert failed["state"] == FAILED and "exit code 3" in failed["error"]
    with pytest.raises(UnknownJob):
        jobs.status("job-99")


def test_the_newest_jobs_are_kept(jobs):
    ids = [wait_end(jobs, jobs.start({"wait_s": 0.0, "echo": n})["jobId"])["id"] for n in range(KEPT_JOBS + 2)]
    assert sorted(jobs.jobs, key=ids.index) == ids[-KEPT_JOBS:]
    assert not (jobs.root / ids[0]).exists() and (jobs.root / ids[-1]).exists()


def test_the_job_process_writes_its_failure(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")

    def broken(_spec, progress):
        progress.phase("judging separation")
        raise ValueError("no commanded aircraft can be flown")

    assert optimizer_job.main(["--spec", str(spec), "--out", str(tmp_path)], fly=broken) == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state == {"state": FAILED, "error": "ValueError: no commanded aircraft can be flown"}
    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))["phase"] == "judging separation"


def test_an_optimized_aircraft_lands_by_the_evaluations_verdict():
    """The outcome is the evaluation's verdict on the replay record, its crossing time the evaluation's: a crossing on
    the threshold lands; one 60 m beside it fails (the lateral gate is half the runway width); a replay that stops 50 m
    short fails without a crossing; a verdict the evaluation cannot give is refused by name."""
    from evaluation.tests.factories import assessment_context, trajectory_payload

    contexts = {("KRDU", "05L"): assessment_context()}

    def payload(**kwargs):
        record = trajectory_payload(**kwargs)
        record["source"]["target_source"] = "runway_threshold"
        return record

    assert optimizer_job.landing(payload(final_t=95.0), contexts) == ("landed", ("05L", pytest.approx(95.0)))
    outcome, (runway, _t) = optimizer_job.landing(payload(final_lon=-78.0 + 60.0 / 91_300.0), contexts)
    assert (outcome, runway) == ("landing_failed", "05L")
    assert optimizer_job.landing(payload(final_lat=35.0 - 50.0 / 111_000.0), contexts) == ("landing_failed", None)
    untyped = payload()
    untyped["source"]["dynamics_typecode"] = "ZZZZ"                 # no published speed: indeterminate
    with pytest.raises(ValueError, match="verdict indeterminate"):
        optimizer_job.landing(untyped, contexts)


def test_the_thread_pools_a_job_pins_are_the_batchs():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "optimization"))
    from scenario_batch import SOLVER_THREAD_ENV
    from aeroviz_backend.solve import optimizer_jobs

    assert optimizer_jobs.SOLVER_THREAD_ENV == SOLVER_THREAD_ENV


def _flown(monkeypatch, out, mode, starts, settings, *, scenarios=None):
    """The solves a job asks for, stopped where they are called (each one's scenario, traffic and solve options), and
    the scenarios' own start: a spec of ``mode`` whose commanded aircraft start where ``starts`` say (None: taken over)
    and whose window (`traffic.layer_window.OptimizerWindow`, its JSON form stubbed) has ``scenarios`` commanded
    scenarios (default: one an aircraft)."""
    import dataclasses
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "optimization"))
    import traffic.layer_window
    import traffic.loop
    from aerodynamic_model.common import GeodeticState

    @dataclasses.dataclass(frozen=True)
    class Scenario:
        source: dict
        initial: object

    own = GeodeticState(latitude=35.0, longitude=-78.0, altitude=900.0, V=80.0, psi=0.3, gamma=-0.05, m=60_000.0)
    count = len(starts) if scenarios is None else scenarios
    window = SimpleNamespace(scenarios=tuple(Scenario({"flight_key": f"A{k}_23R_a_20260508T121000Z"}, own)
                                             for k in range(count)), traffic="the window's traffic", scene_keys={})
    monkeypatch.setattr(traffic.layer_window.OptimizerWindow, "from_json", classmethod(lambda _cls, _data: window))
    asked = []

    class Stop(Exception):
        pass

    def fly_in_traffic(scenario, traffic_, *, solve_options, **_kw):
        asked.append((scenario, traffic_, solve_options))
        raise Stop

    monkeypatch.setattr(traffic.loop, "fly_in_traffic", fly_in_traffic)
    t0 = 1778241620.0                                              # 2026-05-08T12:00:20Z, a select day
    spec = {"airport": "KRDU", "mode": mode, "anchor": "KRDU:A0_23R_a_20260508T121000Z", "spanS": 600.0,
            "t0Utc": t0, "step0Utc": t0 - 16.0, "settings": settings, "window": {"stubbed": True},
            "aircraft": [{"key": f"KRDU:A{k}_23R_a_20260508T121000Z", "role": "anchor", "startUtc": t0, "start": start,
                          "runway": None, "trained": True, "free": False} for k, start in enumerate(starts)]}
    with pytest.raises(Stop):
        optimizer_job.run(spec, optimizer_job.Progress(out))
    return own, asked


def test_the_job_flies_the_layer_window_it_is_given_from_the_page_s_start_with_the_page_s_settings(tmp_path, monkeypatch):
    """Architecture plan step 4.5e: the job reads no roster; it flies the window the line's worker made from the shared
    window layer (its traffic as given), each commanded aircraft from the start the page draws (heading compass → math
    ENU, path angle in degrees; the mass the scenario's), with the page's settings (SV16)."""
    settings = {"fitting": "rk4", "n_seg_per_phase": 5, "state_substeps": 4, "max_iterations": 700}
    start = {"latDeg": 35.1, "lonDeg": -78.2, "heightMslM": 1200.0, "speedMps": 75.0, "headingDeg": 90.0,
             "pathAngleDeg": -3.0}
    own, asked = _flown(monkeypatch, tmp_path, "multiOne", [start], settings)
    (scenario, traffic_, options), = asked
    assert traffic_ == "the window's traffic" and options == {"verbose": False, **settings}
    s = scenario.initial
    assert (s.latitude, s.longitude, s.altitude, s.V, s.m) == (35.1, -78.2, 1200.0, 75.0, own.m)
    assert s.psi == pytest.approx(0.0, abs=1e-12) and s.gamma == pytest.approx(math.radians(-3.0))


def test_an_aircraft_taken_over_keeps_the_optimizer_s_start_and_a_window_must_match_its_aircraft(tmp_path, monkeypatch):
    """An aircraft taken over at t0 has no start of the page: it flies from the optimizer's own start, fitted on its
    record. A window with another count of commanded scenarios than the spec's aircraft is refused."""
    own, asked = _flown(monkeypatch, tmp_path, "single", [None], {"fitting": "hs"})
    assert asked[0][0].initial == own
    with pytest.raises(ValueError, match="2 commanded scenarios for 1 commanded aircraft"):
        _flown(monkeypatch, tmp_path, "single", [None], {}, scenarios=2)    # run refuses before any solve


def test_a_backend_that_runs_no_job_leaves_nothing_in_tmp(tmp_path, monkeypatch):
    """B1 (2026-11-04): every construction made a /tmp/aeroviz-solve-jobs-* directory (694 found), one at each import of
    the server, and a worker that imported it never closed it. The root is made at the first job."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    script = tmp_path / "job.py"
    script.write_text(SCRIPT, encoding="utf-8")
    jobs = OptimizerJobs(command=lambda spec, out: [sys.executable, str(script), str(spec), str(out)])
    assert jobs.root is None and list((tmp_path / "tmp").iterdir()) == []
    job = jobs.start({"wait_s": 0.0, "echo": 1})["jobId"]
    assert jobs.root.parent == tmp_path / "tmp" and (jobs.root / job).is_dir()
    wait_end(jobs, job)
    jobs.close()
    assert list((tmp_path / "tmp").iterdir()) == []


def test_the_jobs_main_imports_nothing_that_changes_its_own_sys_path():
    """Audit D4 (2026-11-04): the job sets its own ``sys.path`` (`optimizer_job._paths`); the imports
    of its ``__main__`` block, run before ``main()``, are of stdlib-only modules — never `aeroviz_backend.paths` (directly
    or through another module), which puts the lanes first."""
    import ast
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    tree = ast.parse(Path(optimizer_job.__file__).read_text(encoding="utf-8"))
    main = [node for node in tree.body if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)]
    imports = [ast.unparse(node) for node in ast.walk(main[0]) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert len(main) == 1 and imports
    probe = ("import sys; before = list(sys.path); import aeroviz_backend.solve.optimizer_job; "
             + "; ".join(imports) + "; assert sys.path == before, [p for p in sys.path if p not in before]")
    done = subprocess.run([sys.executable, "-c", probe], cwd=repo, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
