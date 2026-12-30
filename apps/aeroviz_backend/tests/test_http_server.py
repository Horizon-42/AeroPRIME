import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from aeroviz_backend.http_server import AeroVizBackendApp, AeroVizRequestHandler
from aeroviz_backend.observed_trajectories import RESPONSE_SCHEMA_VERSION


class TestAeroVizBackendApp(unittest.TestCase):
    def test_one_map_of_every_route_an_http_error_is_its_status_and_anything_else_a_500(self):
        """Audit E1 (2026-11-04): `Refused` 400, `NotFound` 404, `Conflict` 409, `NotReady` 503 with its fields; a plain
        `ValueError` (a half-written file, a solver's failure) is the backend's own fault, never a 400."""
        from aeroviz_backend.http_errors import Conflict, NotFound, NotReady, Refused

        for raised, status in [(Refused("bad"), 400), (NotFound("none"), 404), (Conflict("newer"), 409),
                               (NotReady("opening", {"state": "opening"}), 503), (ValueError("half written"), 500),
                               (KeyError("x"), 500)]:
            class Raising:
                def history_count(self):
                    raise raised

            app = AeroVizBackendApp(simulation_backend=FakeSimulationBackend(), dynamics_comparison_backend=Raising())
            log = io.StringIO()
            with self.subTest(raised=raised), contextlib.redirect_stderr(log):
                answer = app.handle_get("/dynamics-comparison/history")
                self.assertEqual(answer[0], status)
                self.assertFalse(answer[1]["ok"])
                self.assertEqual("Traceback" in log.getvalue(), status == 500)   # a fault's traceback, only a fault's
        self.assertEqual(answer[1]["error"], "KeyError: 'x'")
        app = AeroVizBackendApp(simulation_backend=FakeSimulationBackend(), dynamics_comparison_backend=Raising())
        raised = NotReady("opening", {"state": "opening"})
        self.assertEqual(app.handle_get("/dynamics-comparison/history"),
                         (503, {"ok": False, "state": "opening", "error": "opening"}))

    def test_a_refusal_crosses_the_casadi_workers_process_boundary_as_itself(self):
        import pickle

        from aeroviz_backend.http_errors import NotReady, Refused

        for error in (Refused("dtS must be finite"), NotReady("opening", {"state": "opening"})):
            back = pickle.loads(pickle.dumps(error))
            self.assertEqual((type(back), str(back), back.fields), (type(error), str(error), error.fields))

    def test_aircraft_endpoint_uses_simulation_namespace(self):
        app = AeroVizBackendApp(
            simulation_backend=FakeSimulationBackend(),
        )

        status, payload = app.handle_get("/simulation/aircraft")

        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertIn("aircraft", payload)

    def test_trajectory_endpoint_parses_query_and_delegates(self):
        observed_backend = FakeObservedTrajectoryBackend()
        app = AeroVizBackendApp(
            simulation_backend=FakeSimulationBackend(),
            observed_trajectory_backend=observed_backend,
        )

        status, payload = app.handle_get(
            "/trajectories?airport=krdu&runway=23R&verdict=fail&limit=200&seed=42"
            "&flight_key=flight-b&flight_key=flight-a"
        )
        # The comparison overlay's reference request: the same route, the arrival window.
        window_status, window_payload = app.handle_get(
            "/trajectories?airport=krdu&window=arrival&flight_key=flight-b"
        )

        self.assertEqual(status, 200)
        self.assertEqual(payload["czml"][0]["id"], "document")
        self.assertEqual(window_status, 200)
        self.assertEqual(window_payload["trackWindow"], "arrival")
        self.assertEqual(
            observed_backend.calls,
            [
                ("krdu", "23R", "fail", 200, 42, ["flight-b", "flight-a"], None),
                ("krdu", None, None, 200, 0, ["flight-b"], "arrival"),
            ],
        )

    def test_trajectory_endpoint_reports_invalid_query(self):
        app = AeroVizBackendApp(
            simulation_backend=FakeSimulationBackend(),
            observed_trajectory_backend=FakeObservedTrajectoryBackend(),
        )

        status, payload = app.handle_get(
            "/trajectories?airport=KRDU&limit=not-a-number"
        )

        self.assertEqual(status, 400)
        self.assertIn("limit", payload["error"])

    def test_simulation_routes_delegate_to_simulation_backend(self):
        simulation_backend = FakeSimulationBackend()
        app = AeroVizBackendApp(
            simulation_backend=simulation_backend,
        )

        reset_status, reset_payload, reset_log = app.handle_post(
            "/simulation/reset",
            {"state": {"aircraftType": "A320"}},
        )
        step_status, step_payload, step_log = app.handle_post(
            "/simulation/step",
            {"dtS": 0.2},
        )

        self.assertEqual(reset_status, 200)
        self.assertEqual(reset_payload["route"], "reset")
        self.assertEqual(reset_log, "reset")
        self.assertEqual(step_status, 200)
        self.assertEqual(step_payload["route"], "step")
        self.assertIsNone(step_log)
        self.assertEqual(
            simulation_backend.calls,
            [
                ("reset", {"state": {"aircraftType": "A320"}}),
                ("step", {"dtS": 0.2}),
            ],
        )

    def test_dynamics_comparison_route_delegates_to_its_backend(self):
        dynamics_comparison_backend = FakeDynamicsComparisonBackend()
        app = AeroVizBackendApp(
            simulation_backend=FakeSimulationBackend(),
            dynamics_comparison_backend=dynamics_comparison_backend,
        )
        request_payload = {
            "initialState": {"aircraftType": "A320"},
            "command": {"thrustFraction": 0.6},
        }

        status, payload, log_event = app.handle_post(
            "/dynamics-comparison/run",
            request_payload,
        )

        self.assertEqual(status, 200)
        self.assertEqual(payload, {"ok": True, "route": "comparison"})
        self.assertIsNone(log_event)
        self.assertEqual(dynamics_comparison_backend.calls, [("run", request_payload)])

    def test_dynamics_comparison_history_routes_delegate(self):
        dynamics_comparison_backend = FakeDynamicsComparisonBackend()
        app = AeroVizBackendApp(
            simulation_backend=FakeSimulationBackend(),
            dynamics_comparison_backend=dynamics_comparison_backend,
        )

        get_status, get_payload = app.handle_get("/dynamics-comparison/history")
        avg_status, avg_payload, _ = app.handle_post("/dynamics-comparison/history/average", {})
        clear_status, clear_payload, _ = app.handle_post("/dynamics-comparison/history/clear", {})

        self.assertEqual(get_status, 200)
        self.assertEqual(get_payload, {"ok": True, "historyCount": 3})
        self.assertEqual(avg_status, 200)
        self.assertEqual(avg_payload, {"ok": True, "route": "average"})
        self.assertEqual(clear_status, 200)
        self.assertEqual(clear_payload, {"ok": True, "historyCount": 0})
        self.assertEqual(
            [name for name, _ in dynamics_comparison_backend.calls],
            ["history_count", "average", "clear"],
        )


class TestAeroVizRequestHandler(unittest.TestCase):
    def test_a_page_that_closed_the_connection_first_is_one_log_line_not_an_error(self):
        # the Training view aborts a live-executor request a newer click superseded: the 409 finds the socket closed
        for gone in (BrokenPipeError, ConnectionResetError):
            body = b'{"clientId": "page", "seq": 1}'
            handler = AeroVizRequestHandler.__new__(AeroVizRequestHandler)
            handler.app = SupersedingApp()
            handler.request_version, handler.command, handler.path = "HTTP/1.1", "POST", "/autopilot/segment"
            handler.requestline, handler.client_address = "POST /autopilot/segment HTTP/1.1", ("page", 0)
            handler.headers = {"Content-Length": str(len(body))}
            handler.rfile, handler.wfile = io.BytesIO(body), ClosedSocket(gone)
            log = io.StringIO()
            with contextlib.redirect_stderr(log):
                handler.do_POST()
            self.assertEqual(log.getvalue().splitlines(),
                             ["[aeroviz-backend] client gone status=409 method=POST path=/autopilot/segment"])


class TestUnreadableBody(unittest.TestCase):
    def test_a_body_that_is_not_utf8_json_is_a_400(self):
        for body in (b"\xff\xfe", b"[1]", b"{"):
            handler = AeroVizRequestHandler.__new__(AeroVizRequestHandler)
            handler.app = StatusApp(200)
            handler.request_version, handler.command, handler.path = "HTTP/1.1", "POST", "/x"
            handler.requestline, handler.client_address = "POST /x HTTP/1.1", ("page", 0)
            handler.headers = {"Content-Length": str(len(body))}
            handler.rfile, handler.wfile = io.BytesIO(body), OpenSocket()
            with contextlib.redirect_stderr(io.StringIO()):
                handler.do_POST()
            self.assertIn(b" 400 ", handler.wfile.getvalue().split(b"\r\n")[0], body)


class TestFailureLog(unittest.TestCase):
    def test_a_refusal_and_a_fault_are_logged_and_a_newer_request_or_a_line_opening_is_not(self):
        """Audit C (2026-11-04): a 409 and a 503 are the page's normal course, not errors."""
        logged = {}
        for status in (400, 404, 409, 500, 503):
            body = b"{}"
            handler = AeroVizRequestHandler.__new__(AeroVizRequestHandler)
            handler.app = StatusApp(status)
            handler.request_version, handler.command, handler.path = "HTTP/1.1", "POST", "/x"
            handler.requestline, handler.client_address = "POST /x HTTP/1.1", ("page", 0)
            handler.headers = {"Content-Length": str(len(body))}
            handler.rfile, handler.wfile = io.BytesIO(body), OpenSocket()
            log = io.StringIO()
            with contextlib.redirect_stderr(log):
                handler.do_POST()
            logged[status] = log.getvalue().split(" status=")[0].removeprefix("[aeroviz-backend] ")
        self.assertEqual(logged, {400: "refused", 404: "refused", 409: "", 500: "error", 503: ""})


class FakeTrafficArrivals:
    """The arrivals' interface, answering from a script (no roster)."""

    def arrivals(self, airport, day):
        from aeroviz_backend.http_errors import NotFound, Refused

        if airport == "KSEA":
            raise NotFound("no arrivals roster for KSEA")
        if day == "bad":
            raise Refused("date must be YYYY-MM-DD, got 'bad'")
        return {"airport": airport, "date": day, "arrivals": []}


class TestTrafficArrivalsRoute(unittest.TestCase):
    def test_arrivals_route_parses_the_query_and_maps_errors(self):
        app = AeroVizBackendApp(simulation_backend=FakeSimulationBackend(),
                                traffic_arrivals=FakeTrafficArrivals())
        status, payload = app.handle_get("/traffic/arrivals?airport=KRDU&date=2026-05-21")
        self.assertEqual((status, payload), (200, {"airport": "KRDU", "date": "2026-05-21", "arrivals": []}))
        self.assertEqual(app.handle_get("/traffic/arrivals?airport=KSEA&date=2026-05-21")[0], 404)
        self.assertEqual(app.handle_get("/traffic/arrivals?airport=KRDU&date=bad")[0], 400)
        self.assertEqual(app.handle_get("/traffic/arrivals?airport=KRDU")[0], 400)           # date is required
        self.assertEqual(app.handle_get("/traffic/arrivals?date=2026-05-21")[0], 400)        # so is the airport


class FakeOptimizerJobs:
    """The Solve view's optimizer jobs, answering from a script (no process)."""

    def __init__(self):
        self.closed = False

    def status(self, job_id):
        from aeroviz_backend.solve.optimizer_jobs import UnknownJob
        raise UnknownJob(f"no optimizer job {job_id!r}")

    def start(self, _spec):
        from aeroviz_backend.solve.optimizer_jobs import JobBusy
        raise JobBusy("the optimizer is busy with job job-1; cancel it or wait for it")

    def close(self):
        self.closed = True


class FakeSolve:
    def __init__(self):
        self.closed = False

    def ask(self, _line, _request):
        return {"airport": "KRDU"}

    def close(self):
        self.closed = True


class TestSolveOptimizerRoutes(unittest.TestCase):
    def setUp(self):
        self.jobs, self.solve = FakeOptimizerJobs(), FakeSolve()
        self.app = AeroVizBackendApp(simulation_backend=FakeSimulationBackend(),
                                     traffic_arrivals=FakeTrafficArrivals(), solve=self.solve, optimizer_jobs=self.jobs)

    def test_a_second_optimizer_job_is_a_409_and_an_unknown_one_a_404(self):
        request = {"line": "2026-11", "mode": "single", "anchor": "KRDU:A", "spanS": 600, "controlled": "KRDU:A", "edits": {},
                   "settings": {"fitting": "hs", "nSegPerPhase": 3, "stateSubsteps": None, "maxIterations": 3000}}
        status, payload, _log = self.app.handle_post("/solve/optimize", request)
        self.assertEqual(status, 409)
        self.assertIn("busy with job job-1", payload["error"])
        self.assertEqual(self.app.handle_get("/solve/optimize/job-9")[0], 404)

    def test_the_optimize_route_reads_the_settings_first_and_hands_them_to_the_job(self):
        asked, started = [], []
        self.solve.ask = lambda line, request: asked.append(request["op"]) or {"airport": "KRDU"}
        self.jobs.start = lambda spec: started.append(spec) or {"jobId": "job-2"}
        settings = {"fitting": "rk4", "nSegPerPhase": 4, "stateSubsteps": None, "maxIterations": 500}
        request = {"line": "2026-11", "mode": "single", "anchor": "KRDU:A", "spanS": 600, "controlled": "KRDU:A",
                   "edits": {}, "settings": settings}
        status, payload, _log = self.app.handle_post("/solve/optimize", {**request, "settings": {**settings,
                                                                                               "fitting": "radau"}})
        self.assertEqual(status, 400)
        self.assertIn("settings.fitting", payload["error"])
        self.assertEqual(asked, [])                                     # refused before the line is asked
        status, payload, _log = self.app.handle_post("/solve/optimize", request)
        self.assertEqual((status, payload["jobId"]), (200, "job-2"))
        self.assertEqual(started, [{"airport": "KRDU", "settings": {"fitting": "rk4", "n_seg_per_phase": 4,
                                                                    "state_substeps": None, "max_iterations": 500}}])

    def test_the_sigterm_handler_stops_the_solve_workers_and_the_optimizer_job_then_terminates(self):
        import signal

        from aeroviz_backend import http_server
        seen = []
        http_server.stop_solve_then_terminate(
            self.app, terminate=lambda signum: seen.append((signum, self.solve.closed, self.jobs.closed)))(signal.SIGTERM, None)
        self.assertEqual(seen, [(signal.SIGTERM, True, True)])          # stopped before the backend terminates


class StatusApp:
    def __init__(self, status: int) -> None:
        self.status = status

    def handle_post(self, path, payload):
        return self.status, {"ok": False, "error": "why"}, None


class OpenSocket(io.BytesIO):
    pass


class SupersedingApp:
    def handle_post(self, path, payload):
        return 409, {"ok": False, "error": "a newer request came in"}, None


class ClosedSocket:
    def __init__(self, error: type[OSError]) -> None:
        self.error = error

    def write(self, data: bytes) -> int:
        raise self.error()


class FakeSimulationBackend:
    def __init__(self):
        self.calls = []

    def reset(self, payload):
        self.calls.append(("reset", payload))
        return {"ok": True, "route": "reset"}

    def step(self, payload):
        self.calls.append(("step", payload))
        return {"ok": True, "route": "step"}


class FakeObservedTrajectoryBackend:
    def __init__(self):
        self.calls = []

    def query(
        self,
        airport,
        *,
        runway=None,
        verdict=None,
        limit=200,
        seed=0,
        flight_keys=None,
        window=None,
    ):
        self.calls.append(
            (airport, runway, verdict, limit, seed, flight_keys, window)
        )
        return {
            "schemaVersion": RESPONSE_SCHEMA_VERSION,
            "trackWindow": window or "full",
            "czml": [{"id": "document"}, {"id": "TEST"}],
            "verdicts": None,
            "evaluation": None,
        }


class FakeDynamicsComparisonBackend:
    def __init__(self):
        self.calls = []

    def run(self, payload):
        self.calls.append(("run", payload))
        return {"ok": True, "route": "comparison"}

    def history_count(self, payload=None):
        self.calls.append(("history_count", payload))
        return {"ok": True, "historyCount": 3}

    def average(self, payload=None):
        self.calls.append(("average", payload))
        return {"ok": True, "route": "average"}

    def clear(self, payload=None):
        self.calls.append(("clear", payload))
        return {"ok": True, "historyCount": 0}


BACKEND_STUB = """
import signal, sys
from pathlib import Path
marks = Path(sys.argv[1])
from aeroviz_backend import http_server

class Closing:
    def __init__(self, name):
        self.name = name
    def close(self):
        (marks / self.name).write_text("closed")

app = http_server.AeroVizBackendApp(simulation_backend=object(),
                                    dynamics_comparison_backend=Closing("comparison"), observed_trajectory_backend=object(),
                                    traffic_arrivals=object(), solve=Closing("solve"), optimizer_jobs=Closing("jobs"))
signal.signal(signal.SIGTERM, http_server.stop_solve_then_terminate(app))      # as main() installs it
print("ready", flush=True)
signal.pause()
"""


class TestSigterm(unittest.TestCase):
    def test_a_backend_stopped_with_sigterm_closes_the_solve_side_and_dies_of_the_signal(self):
        import signal
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as marks:
            backend = subprocess.Popen([sys.executable, "-c", BACKEND_STUB, marks], stdout=subprocess.PIPE, text=True,
                                       cwd=root)
            try:
                self.assertEqual(backend.stdout.readline().strip(), "ready")
                backend.send_signal(signal.SIGTERM)
                self.assertEqual(backend.wait(timeout=20), -signal.SIGTERM)    # the supervisor sees the signal
            finally:
                if backend.poll() is None:
                    backend.kill()
            self.assertEqual(sorted(p.name for p in Path(marks).iterdir()), ["comparison", "jobs", "solve"])


def test_importing_the_server_builds_no_app():
    """B1: a spawned casadi worker imports `http_server` as its main; an app built at import started a reaper thread and
    a solve registry read in every worker."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    probe = ("import threading, aeroviz_backend.http_server as h; "
             "print(sorted(t.name for t in threading.enumerate()), hasattr(h.AeroVizRequestHandler, 'app'))")
    out = subprocess.run([sys.executable, "-c", probe], cwd=root, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "['MainThread'] False"


if __name__ == "__main__":
    unittest.main()
