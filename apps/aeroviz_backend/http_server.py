from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
from collections.abc import Callable
import gzip
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import traceback
from typing import Any
from urllib.parse import parse_qs, urlsplit


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeroviz_backend.comparison_packets import ComparisonPackets, RawJson
from aeroviz_backend.http_errors import HttpError, NotFound, Refused
from aeroviz_backend.isolated_backend import IsolatedDynamicsComparisonBackend
from aeroviz_backend.observed_trajectories import ObservedTrajectoryBackend
from aeroviz_backend.fly_aircraft import aircraft_catalog
from aeroviz_backend.simulation_backend import SimulationBackend
from aeroviz_backend.wind_fields import read_utc_s, wind_days, wind_profile
from aeroviz_backend.solve.optimizer_jobs import OptimizerJobs
from aeroviz_backend.solve.optimizer_settings import read_settings
from aeroviz_backend.solve.service import SolveService

#: The Solve view's optimizer jobs: ``/solve/optimize/<id>`` (status) and ``.../cancel``.
_SOLVE_JOB_ROUTE = re.compile(r"^/solve/optimize/(?P<job>[^/]+)(?P<cancel>/cancel)?$")


def answer_of(route: Callable[[], Any]) -> tuple[int, Any]:
    """``route``'s answer as ``(status, payload)``: 200 its answer; an `HttpError` its status with its message and fields;
    any other exception the backend's own fault, a 500 with its reason (its traceback on stderr) — the one map of every
    endpoint (audit E1, 2026-11-04)."""
    try:
        return 200, route()
    except HttpError as exc:
        return exc.status, {"ok": False, **exc.fields, "error": str(exc)}
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return 500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def required(payload: dict[str, Any], name: str) -> Any:
    """``payload[name]``; a request without it is refused by name."""
    if name not in payload:
        raise Refused(f"the request has no field {name!r}")
    return payload[name]


class AeroVizBackendApp:
    def __init__(
        self,
        simulation_backend: SimulationBackend | None = None,
        dynamics_comparison_backend: IsolatedDynamicsComparisonBackend | None = None,
        observed_trajectory_backend: ObservedTrajectoryBackend | None = None,
        autopilot_segment_backend: Any = None,
        training_results: Any = None,
        solve: SolveService | None = None,
        optimizer_jobs: OptimizerJobs | None = None,
        comparison_packets: ComparisonPackets | None = None,
    ) -> None:
        # The live simulation runs in-process (high-frequency, casadi function evaluation only); the dynamics
        # comparison builds casadi functions, which can abort the whole process natively, so it runs in an isolated
        # worker subprocess (isolated_backend). Tests inject their own backends.
        self.simulation_backend = simulation_backend or SimulationBackend()
        self.dynamics_comparison_backend = (
            dynamics_comparison_backend or IsolatedDynamicsComparisonBackend()
        )
        self.observed_trajectory_backend = (
            observed_trajectory_backend or ObservedTrajectoryBackend()
        )
        # The Training view's live executor (`autopilot_segment`) is built when first
        # asked for: it imports torch and the ts_transformer package (~470 MB resident),
        # which no other endpoint needs. The server asks for it at start, to warm it up
        # (`warm_autopilot`); tests inject their own.
        self._autopilot_segment_backend = autopilot_segment_backend
        self._autopilot_segment_lock = threading.Lock()
        # the Training sets' results (`training_results.TrainingResults`), opened on first use like the live executor
        self._training_results = training_results
        self._training_results_lock = threading.Lock()
        # The Solve task's two-tier model: one worker process for each model line, opened on demand (solve/service.py).
        self.solve = solve or SolveService()
        # The Solve task's optimizer: one job at a time, a process of its own (solve/optimizer_jobs.py).
        self.optimizer_jobs = optimizer_jobs or OptimizerJobs()
        # The packets of a published comparison CZML the viewer draws (comparison_packets.py).
        self.comparison_packets = comparison_packets or ComparisonPackets()

    def autopilot_segment_backend(self) -> Any:
        with self._autopilot_segment_lock:
            if self._autopilot_segment_backend is None:
                from aeroviz_backend.autopilot_segment.backend import stage_a_service

                self._autopilot_segment_backend = stage_a_service()
            return self._autopilot_segment_backend

    def training_results(self) -> Any:
        with self._training_results_lock:
            if self._training_results is None:
                from aeroviz_backend.training_results import TrainingResults
                from data_roots import PUBLISHED_AIRPORTS_ROOT

                self._training_results = TrainingResults(PUBLISHED_AIRPORTS_ROOT)
            return self._training_results

    # ---- the routes: one table a method; a route answers or raises (`answer_of`)
    def get_routes(self) -> dict[str, Callable[[dict[str, list[str]]], Any]]:
        return {
            "/training/results": lambda q: self.training_results().answer(  # a Training set's results (§6.2 items 3, 4)
                *(_query_value(q, name, required=True) for name in ("stage", "airport", "set"))),
            "/simulation/aircraft": lambda q: aircraft_catalog(),
            # the recorded wind: the days an airport's field knows, its profile at a time (wind_fields)
            "/wind/days": lambda q: wind_days(_query_value(q, "airport", required=True)),
            "/wind/profile": lambda q: wind_profile(_query_value(q, "airport", required=True),
                                                    read_utc_s(_query_value(q, "utcS", required=True))),
            "/dynamics-comparison/history": lambda q: self.dynamics_comparison_backend.history_count(),
            "/trajectories": self.trajectories,
            "/solve/lines": lambda q: self.solve.lines(),
            "/solve/scenes": lambda q: self.solve.ask(_query_value(q, "line", required=True), {
                "op": "scenes", "airport": _query_value(q, "airport", required=True), "spanS": _query_span(q)}),
            "/solve/scene": lambda q: self.solve.ask(_query_value(q, "line", required=True), {
                "op": "scene", "anchor": _query_value(q, "anchor", required=True), "spanS": _query_span(q)}),
        }

    def post_routes(self) -> dict[str, Callable[[dict[str, Any]], Any]]:
        return {
            "/simulation/reset": lambda p: self.simulation_backend.reset(p),
            "/simulation/step": lambda p: self.simulation_backend.step(p),
            "/dynamics-comparison/run": lambda p: self.dynamics_comparison_backend.run(p),
            "/dynamics-comparison/history/average": lambda p: self.dynamics_comparison_backend.average(p),
            "/dynamics-comparison/history/clear": lambda p: self.dynamics_comparison_backend.clear(p),
            # the Training view's live executor: a word of stage A's closed loop, of a stage-B sentence, of a C/D window
            "/autopilot/segment": lambda p: self.autopilot_segment_backend().fly(p),
            "/autopilot/prior-segment": lambda p: self.autopilot_segment_backend().prior.fly(p),
            "/autopilot/window-segment": lambda p: self.autopilot_segment_backend().window.fly(p),
            "/comparison/packets": lambda p: self.comparison_packets.packets(   # a published file's drawn groups
                *(required(p, name) for name in ("airport", "category", "file", "ids"))),
            "/solve/open": lambda p: self.solve.open(str(required(p, "line"))),
            # the two-tier model flies an edited scene (one request at a time a line)
            "/solve/run": lambda p: self.solve.ask(str(required(p, "line")), {
                "op": "solve", **{k: required(p, k) for k in ("mode", "anchor", "spanS", "model", "controlled", "edits",
                                                              "seed", "windOn")}}),
            # the optimizer flies an edited scene: its line describes it, a job flies it with the page's settings
            "/solve/optimize": self.optimize,
        }

    def optimize(self, payload: dict[str, Any]) -> Any:
        """``POST /solve/optimize``: the settings read first (a refused one asks no line), the scene from its line, then
        a job of both."""
        settings = read_settings(required(payload, "settings"))
        scene = self.solve.ask(str(required(payload, "line")), {
            "op": "optimizerScene", **{k: required(payload, k) for k in ("mode", "anchor", "spanS", "controlled", "edits")}})
        return self.optimizer_jobs.start({**scene, "settings": settings})

    def trajectories(self, query: dict[str, list[str]]) -> Any:
        # Absent window = the complete recorded track (the Evaluation/Ground Truth window). The comparison overlay asks
        # for "arrival" so its reference shares the modeling time origin; see observed_trajectories for why that matters.
        return self.observed_trajectory_backend.query(
            _query_value(query, "airport", required=True),
            runway=_query_value(query, "runway"),
            verdict=_query_value(query, "verdict"),
            limit=_query_int(query, "limit", default=200),
            seed=_query_int(query, "seed", default=0),
            flight_keys=query.get("flight_key"),
            window=_query_value(query, "window"),
        )

    def route(self, method: str, path: str) -> Callable[[Any], Any]:
        """The route of ``method`` ``path``: the table's, or a Solve optimizer job's (``/solve/optimize/<id>`` its
        status, ``.../cancel`` its cancel); else `NotFound`."""
        table = self.get_routes() if method == "GET" else self.post_routes()
        if path in table:
            return table[path]
        job = _SOLVE_JOB_ROUTE.match(path)
        if job is not None and (job["cancel"] is None) == (method == "GET"):
            act = self.optimizer_jobs.status if method == "GET" else self.optimizer_jobs.cancel
            return lambda _: act(job["job"])
        raise NotFound(f"no route {method} {path}")

    def handle_get(self, path: str) -> tuple[int, Any]:
        parsed = urlsplit(path)
        return answer_of(lambda: self.route("GET", parsed.path)(parse_qs(parsed.query, keep_blank_values=True)))

    def handle_post(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | RawJson, str | None]:
        """The answer, and the event the server logs of a 200 (a Fly reset logs its snapshot)."""
        status, answer = answer_of(lambda: self.route("POST", path)(payload))
        return status, answer, ("reset" if path == "/simulation/reset" and status == 200 else None)


class AeroVizRequestHandler(BaseHTTPRequestHandler):
    # Bound by `make_request_handler` (never at import: a spawned casadi worker imports this module as its main, B1)
    app: AeroVizBackendApp
    server_version = "AeroVizBackendHTTP/0.1"

    def do_OPTIONS(self) -> None:
        self._send_empty(204)

    def do_GET(self) -> None:
        status, payload = self.app.handle_get(self.path)
        if self._send_json(payload, status=status):
            self._log_failure(status, payload)

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
        except Refused as exc:
            status, answer, log_event = exc.status, {"ok": False, "error": str(exc)}, None
        else:
            status, answer, log_event = self.app.handle_post(self.path, payload)
        if not self._send_json(answer, status=status):
            return
        if log_event:
            self._log_snapshot(log_event, answer)
        self._log_failure(status, answer)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _log_snapshot(self, event: str, snapshot: dict[str, Any]) -> None:
        state = snapshot["state"]
        command = snapshot["command"]
        aero = snapshot["aero"]
        # state['headingDeg'] holds psi (math-ENU: 0 = East, CCW). Log the true compass
        # bearing (0 = North, CW) as 'heading', keeping the raw psi alongside it.
        compass_heading = (90.0 - state["headingDeg"]) % 360.0
        sys.stderr.write(
            "[aeroviz-backend] "
            f"{event} "
            f"t={snapshot['elapsedS']:.3f}s "
            f"lat={state['lat']:.7f} "
            f"lon={state['lon']:.7f} "
            f"alt={state['altM']:.2f}m "
            f"speed={state['speedMps']:.2f}m/s "
            f"heading={compass_heading:.2f}deg "
            f"psi={state['headingDeg']:.2f}deg "
            f"fpa={state['flightPathDeg']:.2f}deg "
            f"mass={state['massKg']:.1f}kg "
            f"type={state['aircraftType']} "
            f"thrust={command['thrustFraction']:.3f} "
            f"bank={command['bankDeg']:.2f}deg "
            f"loadFactor={command['loadFactor']:.3f} "
            f"Cl={aero['liftCoefficient']:.4f} "
            f"Cd={aero['dragCoefficient']:.4f}\n"
        )
        sys.stderr.flush()

    def _log_failure(self, status: int, answer: Any) -> None:
        """A refused request (400, 404) and the backend's own fault (500) are logged; a 409 (a newer request, a job
        running) and a 503 (a line opening) are the page's normal course, not logged."""
        if status in (400, 404) or status >= 500 and status != 503:
            kind = "error" if status >= 500 else "refused"
            sys.stderr.write(f"[aeroviz-backend] {kind} status={status} method={self.command} path={self.path} "
                             f"message={answer['error']}\n")
            sys.stderr.flush()

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        try:
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Refused("request body must be JSON") from exc
        if not isinstance(parsed, dict):
            raise Refused("request body must be a JSON object")
        return parsed

    def _send_json(self, payload: Any, status: int = 200) -> bool:
        """Answer (a `RawJson` as its text), gzip-compressed when the page accepts it (JSON of coordinates shrinks about
        three times: KRDU's 200 observed tracks 3.7 → 1.3 MB); False when the page had closed the connection first (logged
        as that, on one line)."""
        text = payload.text if isinstance(payload, RawJson) else json.dumps(payload, separators=(",", ":"))
        body = text.encode("utf-8")
        compressed = "gzip" in self.headers.get("Accept-Encoding", "")
        if compressed:
            body = gzip.compress(body, compresslevel=1)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return True
        except (BrokenPipeError, ConnectionResetError):
            # The page closed the connection before the answer: it aborts a request it no longer waits for (the
            # Training view's live executor, on every newer click). Nobody is there to answer; not an error of ours.
            sys.stderr.write(f"[aeroviz-backend] client gone status={status} method={self.command} path={self.path}\n")
            sys.stderr.flush()
            return False

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self._send_cors_headers()
        self.end_headers()

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")


def _query_value(
    query: dict[str, list[str]],
    name: str,
    *,
    required: bool = False,
) -> str | None:
    values = query.get(name, [])
    if len(values) > 1:
        raise Refused(f"{name} must be provided once")
    value = values[0].strip() if values else ""
    if required and not value:
        raise Refused(f"{name} is required")
    return value or None


def _query_int(
    query: dict[str, list[str]],
    name: str,
    *,
    default: int,
) -> int:
    value = _query_value(query, name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise Refused(f"{name} must be an integer") from exc


def _query_span(query: dict[str, list[str]]) -> float:
    """A Solve scene's span (s), required."""
    value = _query_value(query, "span", required=True)
    try:
        return float(value)
    except ValueError as exc:
        raise Refused(f"span must be a number, got {value!r}") from exc


def make_request_handler(app: AeroVizBackendApp) -> type[AeroVizRequestHandler]:
    class BoundAeroVizRequestHandler(AeroVizRequestHandler):
        pass

    BoundAeroVizRequestHandler.app = app
    return BoundAeroVizRequestHandler


def warm_autopilot(app: AeroVizBackendApp) -> None:
    """The Training view's live executor built and every set it can fly opened, before its first request
    (`AutopilotSegmentBackend.warm_up`): run in a thread at start, so the first word flown does not wait 2–6 s."""
    app.autopilot_segment_backend().warm_up(log=lambda line: print(line, flush=True))


def die_of(signum: int) -> None:
    """Die of the signal ``signum`` as the process would have without a handler (the supervisor sees the signal)."""
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def stop_solve_then_terminate(
    app: AeroVizBackendApp, terminate: Callable[[int], None] = die_of,
) -> Callable[[int, Any], None]:
    """The SIGTERM handler: the supervisor ends the backend with SIGTERM, which skips ``finally``, and the Solve view's
    workers, its optimizer job and the comparison's casadi worker would run on, orphaned. Stop them, then
    ``terminate``."""
    def handler(signum: int, _frame: Any) -> None:
        app.solve.close()
        app.optimizer_jobs.close()
        app.dynamics_comparison_backend.close()
        terminate(signum)
    return handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AeroViz backend server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--training-airports-root", type=Path, default=None,
                        help="the airports root whose Training sets the live executor flies (a test stack's own; "
                             "default: the published airports, outputs/published/airports)")
    args = parser.parse_args()

    if args.training_airports_root is None:
        app = AeroVizBackendApp()
    else:
        from aeroviz_backend.autopilot_segment.backend import stage_a_service

        from aeroviz_backend.training_results import TrainingResults

        app = AeroVizBackendApp(autopilot_segment_backend=stage_a_service(args.training_airports_root),
                                training_results=TrainingResults(args.training_airports_root))
    http_server = ThreadingHTTPServer(
        (args.host, args.port),
        make_request_handler(app),
    )
    print(f"AeroViz backend listening on http://{args.host}:{args.port}", flush=True)

    signal.signal(signal.SIGTERM, stop_solve_then_terminate(app))
    threading.Thread(target=warm_autopilot, args=(app,), name="autopilot-warm-up", daemon=True).start()
    try:
        http_server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http_server.server_close()
        app.solve.close()                    # a worker and a job are sessions of their own: the server's end would not stop them
        app.optimizer_jobs.close()


if __name__ == "__main__":
    main()
