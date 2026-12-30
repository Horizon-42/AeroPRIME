"""A shared-layer window as the optimizer flies it (``traffic.layer_window``): who starts where, from which rows, with
which type, target and name; which recorded flights share the window; window B's moved start (no NLP; KRDU's real
runway data, an in-memory window of synthetic flights)."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from trajectory_data_process.identity import flight_key
from flight_scenarios.runway_target import airport_reference_point, find_threshold
from flight_scenarios.scenario import NoAircraftDynamics
from traffic_scene.judge_rules import IFR_ARRIVALS, IFR_DEPARTURES_V1
from optimization.traffic import check, layer_window
from optimization.traffic.tests import airport
from optimization.traffic.block import replay_as_traffic
from trajectory_data_process.harvest.utc import iso_utc_ms
from traffic_windows.motion import turned_about_reference
from traffic_windows.recorded import Recorded, StartMove
from traffic_windows.scene import Joined, Scene, Window

#: A Δ-grid epoch (a multiple of 4 s): the anchor's row 0.
T = 1_778_000_000.0
STEP = 4.0
OBSERVATION_S = 16.0


def _geometry():
    """KRDU's airport frame and two candidate ends (05L first; synthetic thresholds at the reference point)."""
    ref = airport_reference_point("KRDU")
    return airport.airport(ref["lat"], ref["lon"], {"05L": (ref["lat"], ref["lon"], 50.0),
                                                    "23R": (ref["lat"], ref["lon"], 230.0)}, "KRDU")


def _landing(name: str) -> str:
    """The landing time of flight ``name`` as the artefact writes it (no milliseconds)."""
    return iso_utc_ms(ROW0_S[name] + 600.0).replace(".000Z", "Z")


def _key(name: str) -> str:
    """Flight ``name``'s `flight_key` (callsign ``name``, icao24 ``abc123``, landed on 05L)."""
    return flight_key({"id": name, "runway": "05L", "icao24": "abc123", "landing_time_utc": _landing(name)}, 0)


#: Each flight's row 0: anchor A, C taken over (in the air 40 s before), B joining 40 s after, D in the air near them,
#: E long after the horizon.
ROW0_S = {"A": T, "B": T + 40.0, "C": T - 40.0, "D": T + 100.0, "E": T + 10_000.0}


def _recorded(name: str, rows: int = 300) -> Recorded:
    """Flight ``name`` of KRDU landing on 05L: 2 s rows from its row 0 flying north-east at 70 m/s, descending 3 m/s,
    its first predicted step `OBSERVATION_S` after its first row, landing 600 s after it."""
    t = 2.0 * np.arange(rows)
    row0_s = ROW0_S[name]
    return Recorded(key=f"KRDU:{_key(name)}", airport="KRDU", runway_index=0, category="M", typecode=None,
                    start_s=row0_s, step_s=2.0, first_step_s=row0_s + OBSERVATION_S, landing_s=row0_s + 2.0 * rows,
                    e_m=-20_000.0 + 49.5 * t, n_m=-20_000.0 + 49.5 * t, height_m=2_000.0 - 3.0 * t,
                    go_around=np.zeros(rows, dtype=bool), runway_said=np.zeros(rows, dtype=np.int64))


def _window(kind="real", start_move=StartMove()):
    """Anchor A with B joining and C taken over (`ROW0_S`); window B: A alone."""
    a, b, c, d, e = (_recorded(name) for name in "ABCDE")
    scene = Scene(_geometry(), "test", [a, b, c, d, e], STEP, IFR_ARRIVALS)
    joined = () if kind == "B" else (Joined(b, 1), Joined(c, 2))
    return Window(kind, a, 0, scene, start_move=start_move, joined=joined, span_s=300.0)


def _signals(typecode="A320"):
    """Each flight's signals, as far as the module reads them."""
    return {f"KRDU:{_key(n)}": SimpleNamespace(dataset_id=f"KRDU:{_key(n)}", landing_time_utc=_landing(n),
                                                typecode=typecode) for n in "ABCDE"}


def _fly(window, signals=None):
    geometry = window.scene.geometry
    return layer_window.optimizer_window(window, signals or _signals(), layer_window.runway_targets(geometry),
                                         step_s=STEP, horizon_s=2_000.0)


def test_the_anchor_and_a_taken_over_aircraft_start_at_t0_and_a_joining_one_at_its_first_step_on_its_rows():
    window = _window()
    flown = _fly(window)
    t0 = T + OBSERVATION_S
    starts = {s.source["flight_key"]: s.source["entry_time_utc"] for s in flown.scenarios}
    assert starts == {_key("A"): iso_utc_ms(t0), _key("B"): iso_utc_ms(T + 56.0),
                      _key("C"): iso_utc_ms(t0)}
    assert [s.source["flight_key"] for s in flown.scenarios] == [_key("A"), _key("B"), _key("C")]
    frame, c = window.scene.geometry.frame, window.joined[1].record
    row = c.row_at(t0)                                            # C's start: its own row at t0, no interpolation
    lat, lon = frame.latlon_from_horizontal(c.e_m[row], c.n_m[row])
    initial = flown.scenarios[2].initial
    assert (initial.latitude, initial.longitude, initial.altitude) == pytest.approx((lat, lon, c.height_m[row]))
    # the fit is physical (true tangent scales), the rows are the frame's flat chart metres: within 0.5 %
    assert initial.V == pytest.approx(70.0, rel=5e-3) and initial.gamma == pytest.approx(math.atan2(-3.0, 70.0), rel=5e-3)
    threshold = find_threshold("KRDU", "05L")
    target = flown.scenarios[0].target
    assert (target.latitude, target.longitude) == (threshold.lat, threshold.lon)
    assert {s.source["resolved_typecode"] for s in flown.scenarios} == {"A320"}
    assert flown.record.given_rows == (0, 0, 10) and flown.label == f"{_key('A')}_L300"


def test_the_traffic_is_the_scenes_flights_near_the_starts_on_their_rows_and_every_candidates_target():
    window = _window()
    flown = _fly(window)
    keys = [f.flight_key for f in flown.traffic.flights]
    assert keys[:3] == [_key("A"), _key("B"), _key("C")]       # the commanded, then the others
    assert set(keys) == {_key("A"), _key("B"), _key("C"), _key("D")}  # E: after the horizon
    d = flown.traffic.flight(_key("D"))
    source = window.scene.flights[3]
    assert np.array_equal(d.t_utc_s, source.start_s + 2.0 * np.arange(len(source.e_m)))
    e, n = window.scene.geometry.frame.horizontal_from_latlon(d.lat_deg, d.lon_deg)   # the frame's exact inverse
    assert np.allclose(e, source.e_m, atol=1e-6) and np.allclose(n, source.n_m, atol=1e-6)
    assert d.runway == "05L" and d.typecode == "A320"
    assert set(flown.traffic.runway_targets) == {"05L", "23R"}


def test_window_bs_start_is_fitted_on_the_rows_the_layer_moves_and_its_anchor_is_traffic_to_t0(monkeypatch):
    move = StartMove(turn_deg=20.0, height_m=100.0, speed_scale=0.9)
    t0 = T + OBSERVATION_S
    seen = []

    def judged(window, signals, step_s):                          # the layer's moved record: no row after t0
        seen.append((window.kind, step_s))
        a = window.commanded
        keep = a.row_at(t0) + 1
        return replace(window, commanded=replace(a, e_m=a.e_m[:keep], n_m=a.n_m[:keep], height_m=a.height_m[:keep],
                                                 go_around=a.go_around[:keep], runway_said=a.runway_said[:keep]))
    plain = _fly(_window()).scenarios[0]                          # the same anchor, not moved
    monkeypatch.setattr(layer_window, "judged_window", judged)
    moved = _fly(_window("B", move))
    assert seen == [("B", STEP)] and len(moved.scenarios) == 1
    assert moved.traffic.flight(_key("A")).end_utc_s == t0
    a, frame = _window().commanded, _geometry().frame
    row = a.row_at(t0)
    e, n = turned_about_reference(a.e_m[row], a.n_m[row], move.turn_deg)
    lat, lon = frame.latlon_from_horizontal(e, n)
    start = moved.scenarios[0].initial
    assert (start.latitude, start.longitude) == pytest.approx((lat, lon))
    assert start.altitude == pytest.approx(a.height_m[row] + 100.0)
    # the start is fitted on the moved chart rows (physical scales, which change with the heading): within 0.5 % of the
    # unmoved start scaled and turned (compass clockwise = math-ENU clockwise)
    assert start.V == pytest.approx(0.9 * plain.initial.V, rel=5e-3)
    assert start.psi == pytest.approx(plain.initial.psi - math.radians(20.0), abs=5e-3)
    assert start.gamma == pytest.approx(plain.initial.gamma, rel=5e-3)


def test_a_commanded_aircraft_without_a_flight_model_is_refused_by_name():
    with pytest.raises(NoAircraftDynamics):
        _fly(_window(), _signals(typecode="ZZZZ"))


def test_a_replay_keeps_the_aircrafts_record_before_its_start():
    a = _recorded("A")
    own = layer_window.flight_of_record(a, _geometry(), layer_window.identity_of(a, _geometry(), _signals()))
    start = T + 20.0
    samples = [SimpleNamespace(t=t, lat=35.0, lon=-78.0, alt=500.0) for t in (0.0, 10.0)]
    replay = replay_as_traffic(own, start, samples)
    assert np.all(np.diff(replay.t_utc_s) > 0) and replay.t_utc_s[0] == own.t_utc_s[0]
    assert list(replay.t_utc_s[-2:]) == [start, start + 10.0] and replay.alt_m[-1] == 500.0
    # an aircraft commanded from its first row has nothing before its start
    assert len(replay_as_traffic(own, T, samples).t_utc_s) == 2


def test_a_flown_window_is_named_as_every_optimizer_record_and_a_moved_copy_by_its_moved_landing():
    """The records of a layer window are named by `flight_key` (`scenario_batch.scenario_filename`) and give a summary
    row (`record_files.summary_row`, which needs the callsign and icao24); a copy the window moves in time keeps
    the callsign and lands later, a name of its own."""
    from judge.record_files import summary_row
    from optimization.scenario_batch import scenario_filename

    window = _window()
    scenario = _fly(window).scenarios[0]
    assert scenario_filename(scenario, 0).removesuffix("_states.json") == scenario.source["flight_key"] == _key("A")
    row = summary_row(scenario.source, status="solved", states_file="s", eval_file="e", final_time_s=1.0, reason=None)
    assert (row["id"], row["icao24"], row["landing_time_utc"]) == ("A", "abc123", _landing("A"))
    later = layer_window.identity_of(window.commanded.shifted(40.0, STEP), window.scene.geometry, _signals())
    assert later.callsign == "A" and later.landing_time_utc == iso_utc_ms(ROW0_S["A"] + 640.0).replace(".000Z", "Z")
    assert later.flight_key != _key("A")


def test_a_layer_flights_r_and_g_are_the_scenes_and_a_replay_flies_its_runway_without_g():
    """A layer flight's R at each row is the scene's (`Recorded.runway_in_force`: none up to its first predicted step,
    then the runway said at the row before) and its G the record's; a replay keeps them before its start and then flies
    its runway, never going around."""
    a = _recorded("A")
    said = np.full(len(a.e_m), 1, dtype=np.int16)
    said[20:] = 0                                                # 23R said first, 05L from row 20
    go = np.zeros(len(a.e_m), dtype=bool)
    go[30:35] = True
    a = replace(a, runway_said=said, go_around=go)
    flight = layer_window.flight_of_record(a, _geometry(), layer_window.identity_of(a, _geometry(), _signals()))
    first = int((a.first_step_s - a.start_s) / a.step_s)        # row 8: R in force only after it
    assert flight.runway_in_force[:first + 1] == (None,) * (first + 1)
    assert flight.runway_in_force[first + 1:21] == ("23R",) * (20 - first)
    assert flight.runway_in_force[21:] == ("05L",) * (len(a.e_m) - 21)
    assert np.array_equal(flight.go_around, go)
    assert all(flight.runway_in_force[row] == (None if a.runway_in_force(row) < 0 else
                                                ("05L", "23R")[a.runway_in_force(row)]) for row in range(len(a.e_m)))
    samples = [SimpleNamespace(t=t, lat=35.0, lon=-78.0, alt=500.0) for t in (0.0, 10.0)]
    replay = replay_as_traffic(flight, T + 100.0, samples)          # its start after row 49
    assert replay.runway_in_force[:50] == flight.runway_in_force[:50] and replay.runway_in_force[50:] == ("05L",) * 2
    assert np.array_equal(replay.go_around[:50], go[:50]) and not replay.go_around[50:].any()


def test_a_pinned_runway_is_flown_to_and_names_the_aircraft_and_its_record():
    """The Solve view's pin (architecture plan step 4.5e): B pinned to 23R flies to 23R's threshold, and its scenario and
    its record carry 23R and one name, the name of a flight landing there; the others keep their landed runway. A pin on
    a flight not commanded, or to a runway without a target, is refused by name."""
    window = _window()
    geometry = window.scene.geometry
    b = f"KRDU:{_key('B')}"
    flown = layer_window.optimizer_window(window, _signals(), layer_window.runway_targets(geometry), step_s=STEP,
                                          horizon_s=2_000.0, runways={b: "23R"})
    scenario = flown.scenarios[1]
    pinned = flight_key({"id": "B", "runway": "23R", "icao24": "abc123", "landing_time_utc": _landing("B")}, 0)
    threshold = find_threshold("KRDU", "23R")
    assert scenario.source["flight_key"] == pinned and scenario.source["runway"] == "23R"
    assert (scenario.target.latitude, scenario.target.longitude) == (threshold.lat, threshold.lon)
    assert flown.traffic.flight(pinned).runway == "23R" and flown.scene_keys[pinned] == b
    assert [s.source["runway"] for s in flown.scenarios] == ["05L", "23R", "05L"]
    targets = layer_window.runway_targets(geometry)
    with pytest.raises(ValueError, match="pinned runways"):
        layer_window.optimizer_window(window, _signals(), targets, step_s=STEP, horizon_s=2_000.0,
                                      runways={f"KRDU:{_key('D')}": "23R"})
    with pytest.raises(ValueError, match="pinned runways"):
        layer_window.optimizer_window(window, _signals(), targets, step_s=STEP, horizon_s=2_000.0, runways={b: "32"})


def test_a_window_crosses_a_process_as_json_unchanged(monkeypatch):
    """The Solve view's worker hands the job a window as JSON (`OptimizerWindow.to_json`): read back, every scenario,
    every flight's samples, R and G, the targets and the scene keys are the same values."""
    import json

    window = _window()
    d = _recorded("D")                          # a recorded flight: a go-around, and 23R said before 05L
    go = np.zeros(len(d.e_m), dtype=bool)
    go[40:60] = True
    said = np.zeros(len(d.e_m), dtype=np.int64)
    said[:20] = 1
    d = replace(d, go_around=go, runway_said=said)
    flights = [d if f.key == d.key else f for f in window.scene.flights]
    window = replace(window, scene=Scene(window.scene.geometry, "test", flights, STEP, IFR_DEPARTURES_V1))
    flown = _fly(window)
    back = layer_window.OptimizerWindow.from_json(json.loads(json.dumps(flown.to_json())))
    assert back.record == flown.record and back.scene_keys == flown.scene_keys
    assert [s.to_dict() for s in back.scenarios] == [s.to_dict() for s in flown.scenarios]
    assert back.traffic.airport == flown.traffic.airport and back.traffic.runway_targets == flown.traffic.runway_targets
    # the scene's judge contract, by name, to the check's window (judge_rules.md §3)
    assert back.traffic.judge == flown.traffic.judge == "ifr-departures-v1"
    monkeypatch.setattr(check, "_airport_finals", lambda geometry, root: ())      # no procedure data read here
    assert check.make_window(back.scenarios[0], back.traffic, procedure_root="root", horizon_s=600.0).judge is IFR_DEPARTURES_V1
    for mine, theirs in zip(flown.traffic.flights, back.traffic.flights, strict=True):
        assert (theirs.flight_key, theirs.runway, theirs.typecode, theirs.runway_in_force) == (
            mine.flight_key, mine.runway, mine.typecode, mine.runway_in_force)
        for field in ("t_utc_s", "lat_deg", "lon_deg", "alt_m", "go_around"):
            assert np.array_equal(getattr(theirs, field), getattr(mine, field))
            assert getattr(theirs, field).dtype == getattr(mine, field).dtype
    recorded = back.traffic.flight(_key("D"))
    assert None in recorded.runway_in_force and "23R" in recorded.runway_in_force and recorded.go_around.any()


def test_a_real_window_of_one_aircraft_is_flown_as_the_solve_view_s_single_and_multione_modes_fly_it():
    """L = 0 (architecture plan step 4.5e; the probe on the real artefact found the record refusing it): the anchor
    alone from t0, every flight of the scene near it as traffic."""
    whole = _window()
    window = Window("real", whole.commanded, 0, whole.scene, span_s=0.0)
    flown = _fly(window)
    assert flown.record.span_s == 0.0 and [s.source["flight_key"] for s in flown.scenarios] == [_key("A")]
    assert {f.flight_key for f in flown.traffic.flights} == {_key(n) for n in "ABCD"}


def test_a_recorded_flight_moved_by_an_entry_shift_has_a_name_of_its_own_that_maps_back_to_its_scene_key():
    """The Solve view's mode multiOne shifts a recorded aircraft's entry (`MovedScene`): its optimizer name moves with its
    landing, and `scene_keys` gives the page's key back, the one name that maps to it (the answer draws it under that
    key)."""
    from traffic_windows.scene import MovedScene

    whole = _window()
    d = f"KRDU:{_key('D')}"
    moved = MovedScene(whole.scene, replaced={d: whole.scene.flight(d).shifted(8.0, STEP)})
    flown = _fly(Window("real", whole.commanded, 0, moved, span_s=0.0))
    names = [name for name, key in flown.scene_keys.items() if key == d]
    assert len(names) == 1 and names[0] != _key("D")
    assert names[0] == flight_key({"id": "D", "runway": "05L", "icao24": "abc123",
                                   "landing_time_utc": iso_utc_ms(ROW0_S["D"] + 608.0).replace(".000Z", "Z")}, 0)
    assert flown.traffic.flight(names[0]).start_utc_s == ROW0_S["D"] + 8.0


def test_a_departure_of_the_scene_is_traffic_named_by_its_recorded_key_with_its_runway_and_no_landing():
    """Design recorded_traffic_kinds.md S7: a scene of level ``departures`` holds a departure track
    (`traffic_windows.recorded.traffic_track`); the optimizer's window carries it as a recorded flight of its kind, named
    by the scene key's flight part, no landed runway, R none, its departure runway; no signals are read for it."""
    window = _window()
    rows = 50
    t = 2.0 * np.arange(rows)
    departure = Recorded(key="KRDU:DAL1_abc999_05L_D_x", airport="KRDU", runway_index=-1, category=None, typecode=None,
                         start_s=T + 60.0, step_s=2.0, first_step_s=T + 60.0, landing_s=float("nan"),
                         e_m=-15_000.0 + 70.0 * t, n_m=-15_000.0 + 0.0 * t, height_m=150.0 + 6.0 * t,
                         go_around=np.zeros(rows, dtype=bool), runway_said=np.full(rows, -1, dtype=np.int16),
                         kind="departure", departure_runway="05L", liftoff_s=T + 57.0)
    window = replace(window, scene=Scene(window.scene.geometry, "test", [*window.scene.flights, departure], STEP, IFR_ARRIVALS))
    flown = _fly(window)                        # `_signals` holds no entry for the departure: none is read
    d = flown.traffic.flight("DAL1_abc999_05L_D_x")
    assert (d.kind, d.runway, d.departure_runway, d.typecode) == ("departure", None, "05L", None)
    assert d.runway_in_force == (None,) * rows and not d.go_around.any()
    assert np.array_equal(d.t_utc_s, T + 60.0 + t)
    e, n = window.scene.geometry.frame.horizontal_from_latlon(d.lat_deg, d.lon_deg)
    assert np.allclose(e, departure.e_m, atol=1e-6) and np.allclose(n, departure.n_m, atol=1e-6)
    assert flown.scene_keys["DAL1_abc999_05L_D_x"] == departure.key
    assert all(f.arrival for f in flown.traffic.flights if f.flight_key != d.flight_key)


def test_a_window_under_a_contract_holding_departures_before_lift_off_is_refused_by_name():
    """`ifr-departures-v3` (the user 2026-11-24): the optimizer does not yet fly departures before their lift-off; such
    a window is refused by name, never flown on the v2 scene."""
    from traffic_scene.judge_rules import IFR_DEPARTURES_V3

    a, b, c, d, e = (_recorded(name) for name in "ABCDE")
    window = Window("real", a, 0, Scene(_geometry(), "test", [a, b, c, d, e], STEP, IFR_DEPARTURES_V3), span_s=300.0)
    with pytest.raises(ValueError, match="before their lift-off yet"):
        _fly(window)
