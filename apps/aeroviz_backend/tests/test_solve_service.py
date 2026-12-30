"""The Solve view's service (`apps/aeroviz_backend/solve/service.py`) with a stand-in worker, its HTTP routes, and the
edits' conversion (`engine.edit_of`, `Edit.trained`) on a stand-in frame. The engine itself flies real windows; it is
checked on the select days by the probe of `docs/apps/frontend/38-solve-view.md` §6."""

from __future__ import annotations

import json
import math
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from aeroviz_backend.http_server import AeroVizBackendApp
import import_roots  # noqa: E402  (on the path through `aeroviz_backend.paths`)
from aeroviz_backend.solve import service as solve_service
from aeroviz_backend.solve.registry import REGISTRY_SCHEMA
from aeroviz_backend.solve.service import LineNotReady, Refused, SolveService, UnknownLine, WorkerFailed

#: A stand-in worker: ready at once (or failing to open), then an answer per request.
WORKER = textwrap.dedent('''
    import json, sys
    line = sys.argv[1]
    if line == "broken":
        print(json.dumps({"ready": False, "error": "cannot open"}), flush=True)
        raise SystemExit(1)
    print(json.dumps({"ready": True, "line": line, "label": "L", "airports": ["KRDU"]}), flush=True)
    for raw in sys.stdin:
        request = json.loads(raw)
        if request["op"] == "refuse":
            print(json.dumps({"ok": False, "refused": True, "error": "no such scene"}), flush=True)
        elif request["op"] == "fail":
            print(json.dumps({"ok": False, "refused": False, "error": "boom"}), flush=True)
        else:
            print(json.dumps({"ok": True, "answer": {"echo": request, "line": line}}), flush=True)
''')


def _service(tmp_path: Path, **options) -> SolveService:
    registry = tmp_path / "models.json"
    registry.write_text(json.dumps({"schema": REGISTRY_SCHEMA, "lines": [
        {"id": "a", "label": "Line A"}, {"id": "broken", "label": "Broken"}]}), encoding="utf-8")
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    return SolveService(registry, command=lambda line: [sys.executable, str(script), line], **options)


@pytest.fixture
def service(tmp_path):
    out = _service(tmp_path)
    yield out
    out.close()


def _wait(service: SolveService, line: str, state: str) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if {item["id"]: item["state"] for item in service.lines()["lines"]}[line] == state:
            return
        time.sleep(0.05)
    raise AssertionError(f"line {line} never became {state}")


def test_a_line_opens_on_demand_and_answers_once_ready(service):
    states = {item["id"]: item["state"] for item in service.lines()["lines"]}
    assert states == {"a": "closed", "broken": "closed"}
    with pytest.raises(LineNotReady) as closed:
        service.ask("a", {"op": "scenes"})
    assert closed.value.state == "closed"
    service.open("a")
    _wait(service, "a", "ready")
    assert service.ask("a", {"op": "scenes", "x": 1}) == {"echo": {"op": "scenes", "x": 1}, "line": "a"}
    assert [item["airports"] for item in service.lines()["lines"]] == [["KRDU"], []]


def test_a_refusal_and_a_failure_are_told_apart_and_an_unknown_line_is_refused(service):
    service.open("a")
    _wait(service, "a", "ready")
    with pytest.raises(Refused, match="no such scene"):
        service.ask("a", {"op": "refuse"})
    with pytest.raises(WorkerFailed, match="boom"):
        service.ask("a", {"op": "fail"})
    with pytest.raises(UnknownLine):
        service.open("nope")


def test_a_line_that_cannot_open_says_why_and_opens_again_on_demand(service):
    service.open("broken")
    _wait(service, "broken", "failed")
    item = next(i for i in service.lines()["lines"] if i["id"] == "broken")
    assert item["error"] == "cannot open"
    with pytest.raises(LineNotReady, match="cannot open"):
        service.ask("broken", {"op": "scenes"})
    assert service.open("broken")["state"] == "opening"          # a failed line is started again


def test_a_worker_runs_on_the_repo_trees_then_the_backends_own_pythonpath(tmp_path, monkeypatch):
    # A worktree's stack gives the backend its own geokit on PYTHONPATH; the worker must keep it after the repo's trees.
    monkeypatch.setenv("PYTHONPATH", "/stack/geokit/src")
    registry = tmp_path / "models.json"
    registry.write_text(json.dumps({"schema": REGISTRY_SCHEMA, "lines": [{"id": "a", "label": "A"}]}),
                        encoding="utf-8")
    script = tmp_path / "worker.py"
    script.write_text('import json, os\nprint(json.dumps({"ready": False, "error": os.environ["PYTHONPATH"]}), flush=True)\n',
                      encoding="utf-8")
    service = SolveService(registry, command=lambda line: [sys.executable, str(script), line])
    try:
        service.open("a")
        _wait(service, "a", "failed")
        error = service.lines()["lines"][0]["error"]
    finally:
        service.close()
    root = solve_service.REPO_ROOT
    assert error.split(os.pathsep) == [str(root), *map(str, import_roots.LANES), "/stack/geokit/src"]


def test_an_idle_worker_is_closed_by_the_reaper_without_any_request(tmp_path):
    service = _service(tmp_path, idle_timeout_s=0.3)
    try:
        service.open("a")
        _wait(service, "a", "ready")
        process = service.workers["a"].process
        deadline = time.monotonic() + 10
        while "a" in service.workers and time.monotonic() < deadline:          # nobody asks /solve/lines
            time.sleep(0.05)
        assert "a" not in service.workers and process.poll() is not None
        with pytest.raises(LineNotReady):
            service.ask("a", {"op": "scenes"})
    finally:
        service.close()


def test_a_worker_that_stopped_is_failed_and_opens_again(service):
    service.open("a")
    _wait(service, "a", "ready")
    service.workers["a"].process.kill()
    service.workers["a"].process.wait()
    with pytest.raises(LineNotReady, match="exit code"):
        service.ask("a", {"op": "scenes"})
    assert next(i for i in service.lines()["lines"] if i["id"] == "a")["state"] == "failed"
    assert service.open("a")["state"] == "opening"
    _wait(service, "a", "ready")
    assert service.ask("a", {"op": "scenes"})["line"] == "a"


def test_the_routes_answer_with_the_services_codes(service):
    app = AeroVizBackendApp(simulation_backend=object(),
                            dynamics_comparison_backend=object(), observed_trajectory_backend=object(),
                            solve=service)
    assert app.handle_get("/solve/scenes?line=a&airport=KRDU&span=600")[0] == 503
    assert app.handle_post("/solve/open", {"line": "a"})[0] == 200
    _wait(service, "a", "ready")
    status, body = app.handle_get("/solve/scenes?line=a&airport=KRDU&span=600")
    assert status == 200 and body["echo"] == {"op": "scenes", "airport": "KRDU", "spanS": 600.0}
    status, body = app.handle_get("/solve/scene?line=a&anchor=KRDU:X_1_a_2&span=300")
    assert status == 200 and body["echo"] == {"op": "scene", "anchor": "KRDU:X_1_a_2", "spanS": 300.0}
    run = {"line": "a", "mode": "single", "anchor": "K", "spanS": 300, "model": "base", "controlled": None,
           "edits": {}, "seed": 1, "windOn": True}
    status, body, _ = app.handle_post("/solve/run", run)
    assert status == 200 and body["echo"] == {"op": "solve", **{k: v for k, v in run.items() if k != "line"}}
    assert app.handle_post("/solve/run", {k: v for k, v in run.items() if k != "seed"})[0] == 400   # every field
    assert app.handle_post("/solve/open", {"line": "nope"})[0] == 404
    assert app.handle_get("/solve/scenes?line=a&airport=KRDU")[0] == 400


class _Frame:
    """A flat frame: east and north metres from a reference, 111 km a degree."""

    def horizontal_from_latlon(self, lat, lon):
        return lon * 111_000.0, lat * 111_000.0


class _Geometry:
    frame = _Frame()


def test_a_free_edit_is_a_turn_to_its_heading_then_a_shift_to_its_position():
    from aeroviz_backend.solve.engine import TRAINED_RANGE, SolveRefused, edit_of

    start = {"latDeg": 0.01, "lonDeg": 0.0, "headingDeg": 180.0, "heightMslM": 1000.0, "speedMps": 100.0}
    edit = edit_of({"kind": "free", "latDeg": 0.02, "lonDeg": 0.01, "headingDeg": 210.0, "heightMslM": 1300.0,
                    "speedMps": 90.0, "entryShiftS": 8.0, "runway": "23R"}, start, _Geometry(), ["05L", "23R"])
    move = edit.move
    assert move.turn_deg == pytest.approx(30.0) and move.height_m == pytest.approx(300.0)
    assert move.speed_scale == pytest.approx(0.9) and edit.runway == 1 and edit.entry_shift_s == 8.0 and edit.free
    # the start turned 30° about the reference, then shifted: it lands on the asked point
    e0, n0, c, s = 0.0, 0.01 * 111_000.0, math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    e, n = e0 * c + n0 * s + move.shift_east_m, n0 * c - e0 * s + move.shift_north_m
    assert (e, n) == pytest.approx((0.01 * 111_000.0, 0.02 * 111_000.0))
    assert not edit.trained()
    trained = edit_of({"kind": "trained", "turnDeg": 10.0, "heightM": -200.0, "speedScale": 1.05, "entryShiftS": -40.0,
                       "runway": None}, start, _Geometry(), ["05L"])
    assert trained.trained() and not trained.free and trained.runway is None
    # a slider's end is inside the range (A2, 2026-11-04: ×1.1 read 1.1 − 1.0 = 0.10000000000000009 > 0.1 and was refused)
    for end in (1.0 + TRAINED_RANGE["speedScale"], 1.0 - TRAINED_RANGE["speedScale"]):
        at_end = edit_of({"kind": "trained", "turnDeg": -TRAINED_RANGE["turnDeg"], "heightM": TRAINED_RANGE["heightM"],
                          "speedScale": end, "entryShiftS": TRAINED_RANGE["entryShiftS"], "runway": None},
                         start, _Geometry(), ["05L"])
        assert at_end.trained()
    for wrong in ({"turnDeg": TRAINED_RANGE["turnDeg"] + 1}, {"entryShiftS": TRAINED_RANGE["entryShiftS"] + 4},
                  {"speedScale": 1.0 + TRAINED_RANGE["speedScale"] + 1e-6}):
        with pytest.raises(SolveRefused, match="trained edit"):
            edit_of({"kind": "trained", "turnDeg": 0.0, "heightM": 0.0, "speedScale": 1.0, "entryShiftS": 0.0,
                     "runway": None, **wrong}, start, _Geometry(), ["05L"])
    with pytest.raises(SolveRefused, match="not a candidate"):
        edit_of({"kind": "trained", "turnDeg": 0.0, "heightM": 0.0, "speedScale": 1.0, "entryShiftS": 0.0,
                 "runway": "99"}, start, _Geometry(), ["05L"])


def test_the_registry_names_a_stage_c_and_a_stage_d_campaign_of_each_line():
    from aeroviz_backend.solve.registry import read_registry

    from data_roots import this_checkout
    from ts_transformer.campaign.multi_round import of_stage_d

    lines = read_registry()
    assert lines and len({line["id"] for line in lines}) == len(lines)
    for line in lines:                                   # the stage by the campaign's own record, not by its place
        assert not of_stage_d(this_checkout(line["singleControl"]["campaign"]))
        assert of_stage_d(this_checkout(line["multiControl"]["campaign"]))


def test_the_worker_refuses_a_request_by_name_before_it_reaches_the_engine():
    from aeroviz_backend.solve.engine import SolveRefused
    from aeroviz_backend.solve.worker import answer_of

    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"the engine was reached ({name})")

    good = {"op": "solve", "anchor": "K", "spanS": 600, "mode": "single", "model": "base", "controlled": None,
            "edits": {}, "seed": 0, "windOn": True}
    for wrong, match in (({"seed": True}, "'seed' is a bool"), ({"spanS": "600"}, "'spanS' is a str"),
                         ({"edits": []}, "'edits' is a list"), ({"op": "fly"}, "no operation"),
                         ({"windOn": 1}, "'windOn' is a int")):
        with pytest.raises(SolveRefused, match=match):
            answer_of(Untouched(), {**good, **wrong}, {})
    with pytest.raises(SolveRefused, match="no field 'model'"):
        answer_of(Untouched(), {k: v for k, v in good.items() if k != "model"}, {})
    # the optimizer's scene takes the same fields but the model and the seed
    scene = {k: v for k, v in good.items() if k not in ("model", "seed", "windOn")} | {"op": "optimizerScene"}
    with pytest.raises(SolveRefused, match="'edits' is a list"):
        answer_of(Untouched(), {**scene, "edits": []}, {})
    with pytest.raises(SolveRefused, match="no field 'controlled'"):
        answer_of(Untouched(), {k: v for k, v in scene.items() if k != "controlled"}, {})
    from aeroviz_backend.solve.worker import edit_fields
    with pytest.raises(SolveRefused, match="no field"):
        edit_fields({"kind": "trained", "turnDeg": 1, "heightM": 0, "speedScale": 1, "entryShiftS": 0, "runway": None,
                     "latDeg": 3})
    assert edit_fields({"kind": "free", "latDeg": 1, "lonDeg": 2, "headingDeg": 3, "heightMslM": 4, "speedMps": 5,
                        "entryShiftS": 8, "runway": "23R"})["entryShiftS"] == 8.0


def test_a_line_whose_two_campaigns_fly_under_other_masks_is_refused(tmp_path, monkeypatch):
    """`engine.Line`: the stage C and the stage D campaign of a line read the same inputs; when their mask contracts
    differ in any rule but the separation mask (stage C flies alone) the line is refused by name, before anything is
    opened; the stage D campaign's contract reaches the context."""
    from types import SimpleNamespace

    from aeroviz_backend.solve import engine
    from vocabulary.masks.contracts import APPROACH_V6, APPROACH_V6_NO_SEPARATION, APPROACH_V7, contract

    def write(name, masks):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "campaign.json").write_text(json.dumps({"inputs": {}, "masks": masks.name}))

    write("c", APPROACH_V6_NO_SEPARATION)
    write("d", APPROACH_V7)
    inputs = dict.fromkeys(("prior", "instructions", "executor", "windows", "procedure_root"), "x")
    monkeypatch.setattr(engine, "this_checkout", Path)
    monkeypatch.setattr(engine.round_loop, "inputs_here", lambda given: inputs)
    settings = lambda r: SimpleNamespace(masks=contract(r["masks"]), mask_contract=r["masks"],  # noqa: E731
                                         executor_variation=None, recorded_losses="by_rules")
    monkeypatch.setattr(engine.round_loop, "settings_of", settings)
    monkeypatch.setattr(engine.multi_settings, "multi_settings_of", settings)
    opened = []
    monkeypatch.setattr(engine, "open_context", lambda *a, **k: opened.append(k) or (_ for _ in ()).throw(StopIteration))
    entry = {"id": "l", "label": "l", "singleControl": {"campaign": str(tmp_path / "c")},
             "multiControl": {"campaign": str(tmp_path / "d")}}
    with pytest.raises(ValueError, match="other masks"):
        engine.Line(entry)
    assert not opened
    write("d", APPROACH_V6)
    with pytest.raises(StopIteration):                                  # only the separation mask differs: opened
        engine.Line(entry)
    assert opened[0]["masks"] == APPROACH_V6
