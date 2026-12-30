import json
import shutil
import tempfile
import unittest
from pathlib import Path

from aeroviz_backend import dynamics_comparison_history as history
from aeroviz_backend.dynamics_comparison_backend import DynamicsComparisonBackend


def _payload(**overrides):
    payload = {
        "initialState": {
            "lat": 35.4092,
            "lon": -78.7346,
            "altM": 2300.0,
            "speedMps": 130.0,
            "headingDeg": 45.0,
            "flightPathDeg": -2.0,
            "aircraftType": "B38M",
        },
        "command": {"thrustFraction": 0.3, "bankDeg": 0.0, "loadFactor": 1.0},
        "durationS": 120.0,
        "dtS": 0.2,
    }
    payload.update(overrides)
    return payload


def _stepped_plant(payload, steps):
    """The live flight's plant flown ``steps`` steps of the payload's dt under its command (the reference for F)."""
    from aeroviz_backend.fly_aircraft import fly_aircraft
    from aeroviz_backend.simulation_backend import read_command, read_geodetic_state
    from aerodynamic_model.casadi_lag_dynamics import LagSimulator, LagState, start_actuators

    fly = fly_aircraft(payload["initialState"]["aircraftType"])
    command = read_command(payload["command"])
    state = LagState(read_geodetic_state(payload["initialState"], fly), start_actuators(command))
    simulator = LagSimulator(fly.airframe)
    for _ in range(steps):
        state = simulator.step(state, command, payload["dtS"])
    return state


class _TempHistory(unittest.TestCase):
    """Point the run-history dir at a temp dir so tests never touch the repo."""

    def setUp(self):
        self._orig_history_dir = history.HISTORY_DIR
        self._tmp = Path(tempfile.mkdtemp())
        history.HISTORY_DIR = self._tmp

    def tearDown(self):
        history.HISTORY_DIR = self._orig_history_dir
        shutil.rmtree(self._tmp, ignore_errors=True)


class TestDynamicsComparisonBackend(_TempHistory):
    def setUp(self):
        super().setUp()
        self.result = DynamicsComparisonBackend().run(_payload())

    def test_run_reports_five_systems_with_b_as_reference(self):
        systems = self.result["systems"]
        # A/B/C/D plus F (geodetic RHS, FULL/exact transport).
        self.assertEqual([s["key"] for s in systems], ["A", "B", "C", "D", "F"])
        reference = [s["key"] for s in systems if s["isReference"]]
        self.assertEqual(reference, ["B"])
        # every system carries a distinct rgba colour for the legend / path
        colours = {tuple(s["colorRgba"]) for s in systems}
        self.assertEqual(len(colours), 5)

    def test_czml_has_one_hideable_entity_per_system(self):
        czml = self.result["playback"]["czml"]
        self.assertEqual(czml[0]["id"], "document")
        ids = [packet["id"] for packet in czml[1:]]
        self.assertEqual(ids, ["dyncmp-A", "dyncmp-B", "dyncmp-C", "dyncmp-D", "dyncmp-F"])
        # each entity has a time-sampled position, a colored path, and a colored
        # aircraft model (its colour matches the path)
        for packet in czml[1:]:
            position = packet["position"]["cartographicDegrees"]
            self.assertGreater(len(position), 4)
            self.assertEqual(len(position) % 4, 0)
            self.assertIn("path", packet)
            path_color = packet["path"]["material"]["solidColor"]["color"]["rgba"]
            self.assertIn("model", packet)
            self.assertTrue(packet["model"]["gltf"].endswith(".glb"))
            self.assertEqual(packet["model"]["color"]["rgba"], path_color)

    def test_clock_multiplier_keeps_playback_short(self):
        # 120 s at the doc multiplier should land near the ~40 s wall-time target.
        multiplier = self.result["playback"]["multiplier"]
        self.assertGreaterEqual(multiplier, 1)
        wall_time = self.result["durationS"] / multiplier
        self.assertLessEqual(wall_time, 80.0)

    def test_chart_series_excludes_reference_and_aligns_with_distance(self):
        chart = self.result["chart"]
        self.assertEqual(set(chart["series"]), {"A", "C", "D", "F"})
        n = len(chart["distanceKm"])
        self.assertEqual(len(chart["timeS"]), n)
        for key in ("A", "C", "D", "F"):
            for field in ("horiz", "alt", "head", "speed", "fpa"):
                self.assertEqual(len(chart["series"][key][field]), n)
        # distance grows monotonically along the reference
        self.assertTrue(
            all(chart["distanceKm"][i] <= chart["distanceKm"][i + 1] for i in range(n - 1))
        )

    def test_geodetic_rhs_matches_reanchored_reference(self):
        # System C (geodetic RHS + transport) should track B to sub-metre, while
        # A (fixed tangent) drifts far more — this is the whole point of the study.
        final = self.result["chart"]["final"]
        self.assertLess(abs(final["C"]["horiz"]), 1.0)
        self.assertGreater(abs(final["A"]["horiz"]), abs(final["C"]["horiz"]) + 10.0)

    def test_full_transport_tracks_reference_like_approx(self):
        # System F (geodetic RHS, FULL/exact transport) also tracks B to
        # sub-metre, and differs from C (approx transport) only by the tiny psi
        # cross term — so its final error sits right next to C's.  (The cross
        # term's effect is sub-metre, below RK4 truncation at the run dt, so we
        # assert closeness, not a strict F<C ordering, which would be noisy.)
        final = self.result["chart"]["final"]
        self.assertLess(abs(final["F"]["horiz"]), 1.0)
        self.assertLess(abs(final["F"]["horiz"] - final["C"]["horiz"]), 0.5)

    def test_system_f_is_the_plant_the_live_flight_and_the_optimizer_fly(self):
        """2026-11-04 (audit F): F is the optimizer's lag plant on the type's openap airframe at its landing mass —
        the live flight's plant flown under the same command lands where F's last CZML position is."""
        payload = _payload()
        steps = round(payload["durationS"] / payload["dtS"])
        state = _stepped_plant(payload, steps)
        last = next(p for p in self.result["playback"]["czml"] if p["id"] == "dyncmp-F")["position"]["cartographicDegrees"][-4:]
        self.assertAlmostEqual(last[0], payload["durationS"], places=6)
        self.assertAlmostEqual(last[1], state.state.longitude, places=9)
        self.assertAlmostEqual(last[2], state.state.latitude, places=9)
        self.assertAlmostEqual(last[3], state.state.altitude, places=6)
        self.assertEqual(self.result["playback"]["samples"][0]["thrustFraction"], 0.3)
        # the actuators start where the executor's do (bank 0, load factor 1) and chase the command
        first, end = self.result["playback"]["samples"][0], self.result["playback"]["samples"][-1]
        self.assertEqual((first["bankDeg"], first["loadFactor"]), (0.0, 1.0))
        self.assertAlmostEqual(end["thrustFraction"], 0.3, places=9)

    def test_the_held_thrust_is_capped_at_the_engines_ceiling_at_the_start(self):
        from aeroviz_backend.fly_aircraft import fly_aircraft
        from aeroviz_backend.simulation_backend import read_geodetic_state, thrust_ceiling

        payload = _payload(command={"thrustFraction": 1.0, "bankDeg": 0.0, "loadFactor": 1.0}, durationS=5.0)
        result = DynamicsComparisonBackend().run(payload)
        fly = fly_aircraft("B38M")
        ceiling = thrust_ceiling(fly, read_geodetic_state(payload["initialState"], fly))
        self.assertLess(ceiling, 1.0)
        self.assertAlmostEqual(result["command"]["thrustFraction"], ceiling, places=12)

    def test_run_output_is_json_serialisable(self):
        # No numpy scalars leak through (would raise on json.dumps).
        json.dumps(self.result)

    def test_a_command_or_horizon_outside_its_box_is_refused_by_name(self):
        backend = DynamicsComparisonBackend()
        for name, payload in (
            ("thrustFraction", _payload(command={"thrustFraction": 1.5, "bankDeg": 0.0, "loadFactor": 1.0})),
            ("bankDeg", _payload(command={"thrustFraction": 0.3, "bankDeg": 60.0, "loadFactor": 1.0})),
            ("loadFactor", _payload(command={"thrustFraction": 0.3, "bankDeg": 0.0, "loadFactor": 3.0})),
            ("durationS", _payload(durationS=1.0)),
            ("dtS", _payload(dtS=0.0001)),
            ("aircraftType", _payload(initialState={**_payload()["initialState"], "aircraftType": "A320"})),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                backend.run(payload)


class TestDynamicsComparisonHistory(_TempHistory):
    def test_count_increments_and_average_spans_shortest_run(self):
        backend = DynamicsComparisonBackend()
        self.assertEqual(backend.history_count()["historyCount"], 0)

        r1 = backend.run(_payload(durationS=120.0, dtS=0.2))
        r2 = backend.run(_payload(durationS=200.0, dtS=0.2))
        self.assertEqual(r2["historyCount"], 2)

        averaged = backend.average()
        self.assertTrue(averaged["ok"])
        self.assertEqual(averaged["runCount"], 2)
        chart = averaged["chart"]
        # averaged onto one common grid; series excludes the reference B
        self.assertEqual(set(chart["series"]), {"A", "C", "D", "F"})
        n = len(chart["distanceKm"])
        self.assertGreater(n, 1)
        for key in ("A", "C", "D"):
            for field in ("horiz", "alt", "head", "speed", "fpa"):
                self.assertEqual(len(chart["series"][key][field]), n)
        # the common grid spans only as far as the shorter-range run (every run
        # covers it), and starts at 0
        self.assertEqual(chart["distanceKm"][0], 0.0)
        shortest = min(r1["chart"]["distanceKm"][-1], r2["chart"]["distanceKm"][-1])
        self.assertAlmostEqual(chart["distanceKm"][-1], shortest, places=3)
        json.dumps(averaged)  # serialisable (no numpy scalars)

    def test_an_average_without_history_is_not_found(self):
        from aeroviz_backend.http_errors import NotFound

        with self.assertRaisesRegex(NotFound, "No comparison history"):
            DynamicsComparisonBackend().average()

    def test_a_stored_run_of_another_comparison_is_refused_by_name(self):
        backend = DynamicsComparisonBackend()
        backend.run(_payload(durationS=10.0))
        stored = next(history.HISTORY_DIR.glob("run_*.json"))
        record = json.loads(stored.read_text())
        del record["chart"]["series"]["F"]
        stored.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "no F.horiz"):
            backend.average()

    def test_the_lag_runs_are_kept_apart_from_the_earlier_runs(self):
        self.assertEqual(self._orig_history_dir.name, "lag_openap")
        self.assertEqual(self._orig_history_dir.parent.name, "dynamics_comparison_history")

    def test_clear_empties_history(self):
        backend = DynamicsComparisonBackend()
        backend.run(_payload())
        self.assertEqual(backend.clear()["historyCount"], 0)
        self.assertEqual(backend.history_count()["historyCount"], 0)


if __name__ == "__main__":
    unittest.main()
