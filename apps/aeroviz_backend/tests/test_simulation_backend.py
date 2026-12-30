"""The Fly view's live flight (`simulation_backend`, audit F 2026-11-04): the executor's C++ plant on the type's
openap airframe at its landing mass, the pilot's commands flown under the optimizer's and the executor's limits; the
ten offered types (`fly_aircraft`)."""

import math
import unittest

from aeroviz_backend.fly_aircraft import DEFAULT_FLY_AIRCRAFT, FLY_AIRCRAFT, aircraft_catalog, fly_aircraft
from aeroviz_backend.simulation_backend import SimulationBackend, thrust_ceiling
from aerodynamic_model.actuators import LOAD_FACTOR_BAND, ROLL_RATE_DEG_S
from aerodynamic_model.casadi_lag_dynamics import Actuators, LagSimulator, LagState, start_actuators
from aerodynamic_model.common import GeodeticState
from aircraft.openap_performance import openap_airframe
from flight_scenarios.scenario import aircraft_for_code

START = {"lon": -78.79, "lat": 35.87, "altM": 1500.0, "speedMps": 120.0, "headingDeg": 30.0, "flightPathDeg": 0.0,
         "aircraftType": "B38M"}
LEVEL = {"thrustFraction": 0.3, "bankDeg": 0.0, "loadFactor": 1.0}
NO_WIND = {"kind": "none"}


def started(command=LEVEL, **state):
    backend = SimulationBackend()
    backend.reset({"state": {**START, **state}, "command": command, "wind": NO_WIND})
    return backend


class TestLiveFlight(unittest.TestCase):
    def test_the_flight_agrees_with_the_optimizers_plant_at_the_landing_mass(self):
        """Stepped through the page's requests, the flight (the executor's C++ plant) lands where the optimizer's plant
        (`LagSimulator`) on the type's openap airframe lands under the same command, in still air (1e-9 m apart after
        1 s, measured 2026-11-20)."""
        backend = started()
        snapshot = backend.reset({"state": START, "command": LEVEL, "wind": NO_WIND})
        aircraft = aircraft_for_code("B38M")
        self.assertEqual(snapshot["state"]["massKg"], aircraft.landing_mass)
        for _ in range(5):
            snapshot = backend.step({"command": LEVEL, "dtS": 0.2, "integratorDtS": 0.1})

        plant = LagSimulator(openap_airframe(aircraft))
        state = LagState(GeodeticState(35.87, -78.79, 1500.0, 120.0, math.radians(30.0), 0.0, aircraft.landing_mass),
                         start_actuators(Actuators(0.3, 0.0, 1.0)))
        for _ in range(10):
            state = plant.step(state, Actuators(0.3, 0.0, 1.0), 0.1)
        self.assertAlmostEqual(snapshot["elapsedS"], 1.0)
        self.assertAlmostEqual(snapshot["state"]["lat"], state.state.latitude, places=12)
        self.assertAlmostEqual(snapshot["state"]["lon"], state.state.longitude, places=12)
        self.assertAlmostEqual(snapshot["state"]["altM"], state.state.altitude, places=9)
        self.assertAlmostEqual(snapshot["actuators"]["thrustFraction"], 0.3, places=12)
        self.assertAlmostEqual(snapshot["thrustN"], 0.3 * openap_airframe(aircraft).max_thrust_n, places=6)

    def test_the_actuators_start_as_the_executors_and_chase_the_command(self):
        backend = started({"thrustFraction": 0.4, "bankDeg": 20.0, "loadFactor": 1.2})
        first = backend.snapshot()["actuators"]
        self.assertEqual((first["thrustFraction"], first["bankDeg"], first["loadFactor"]), (0.4, 0.0, 1.0))
        after = backend.step({"command": {"thrustFraction": 0.4, "bankDeg": 20.0, "loadFactor": 1.2}, "dtS": 0.5,
                              "integratorDtS": 0.1})["actuators"]
        self.assertGreater(after["bankDeg"], 0.0)
        self.assertLess(after["bankDeg"], 20.0)
        self.assertGreater(after["loadFactor"], 1.0)

    def test_the_bank_rolls_no_faster_than_the_executors_roll_rate(self):
        """The command stays within τ_φ·p of the actual bank, so the actual bank rolls at most p (15°/s)."""
        hard = {"thrustFraction": 0.3, "bankDeg": 45.0, "loadFactor": 1.0}
        backend = started(hard)
        before = 0.0
        for _ in range(20):
            bank = backend.step({"command": hard, "dtS": 0.1, "integratorDtS": 0.1})["actuators"]["bankDeg"]
            self.assertLessEqual(bank - before, ROLL_RATE_DEG_S * 0.1 + 1e-9)
            before = bank
        self.assertGreater(before, 20.0)                      # it does roll

    def test_the_thrust_is_capped_at_the_engines_ceiling_where_the_aircraft_is(self):
        full = {"thrustFraction": 1.0, "bankDeg": 0.0, "loadFactor": 1.0}
        backend = started(full, altM=3000.0)
        start_ceiling = backend.snapshot()["thrustCeilingFraction"]
        self.assertEqual(backend.snapshot()["actuators"]["thrustFraction"], start_ceiling)     # started at the ceiling
        snapshot = backend.step({"command": full, "dtS": 0.2, "integratorDtS": 0.1})
        ceiling = snapshot["thrustCeilingFraction"]
        self.assertLess(max(ceiling, start_ceiling), 0.6)
        # the actual thrust chases ceilings it never passes: it stays within the ceilings it met
        self.assertLessEqual(snapshot["actuators"]["thrustFraction"], max(ceiling, start_ceiling) + 1e-12)
        self.assertEqual(snapshot["command"]["thrustFraction"], 1.0)       # the pilot's command is shown as set
        fly = fly_aircraft("B38M")
        self.assertAlmostEqual(ceiling, thrust_ceiling(fly, backend.air))

    def test_a_refused_request_leaves_the_flight_as_it_was(self):
        """A4 (2026-11-04): every field is read before anything changes."""
        backend = started()
        before = backend.snapshot()
        for name, payload in (
            ("loadFactor", {"command": {**LEVEL, "loadFactor": LOAD_FACTOR_BAND[1] + 0.1}, "dtS": 0.2, "integratorDtS": 0.1}),
            ("thrustFraction", {"command": {**LEVEL, "thrustFraction": 1.2}, "dtS": 0.2, "integratorDtS": 0.1}),
            ("dtS", {"command": LEVEL, "dtS": 5.0, "integratorDtS": 0.1}),
            ("integratorDtS", {"command": LEVEL, "dtS": 0.2}),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                backend.step(payload)
        with self.assertRaisesRegex(ValueError, "not offered"):
            backend.reset({"state": {**START, "aircraftType": "C172"}, "command": LEVEL, "wind": NO_WIND})
        with self.assertRaisesRegex(ValueError, "speedMps"):
            backend.reset({"state": {**START, "speedMps": None}, "command": LEVEL, "wind": NO_WIND})
        self.assertEqual(backend.snapshot(), before)

    def test_a_step_before_a_reset_is_refused(self):
        with self.assertRaisesRegex(ValueError, "reset it first"):
            SimulationBackend().step({"command": LEVEL, "dtS": 0.2, "integratorDtS": 0.1})


class TestOfferedAircraft(unittest.TestCase):
    def test_ten_types_large_medium_small_each_with_the_numbers_it_is_flown_by(self):
        catalog = aircraft_catalog()
        codes = [item["code"] for item in catalog["aircraft"]]
        self.assertEqual(codes, [code for code, _ in FLY_AIRCRAFT])
        self.assertEqual(len(codes), 10)
        self.assertIn(DEFAULT_FLY_AIRCRAFT, codes)
        self.assertEqual(catalog["defaultAircraft"], DEFAULT_FLY_AIRCRAFT)
        self.assertEqual({item["sizeClass"] for item in catalog["aircraft"]}, {"large", "medium", "small"})
        for item in catalog["aircraft"]:
            aircraft = aircraft_for_code(item["code"])
            airframe = openap_airframe(aircraft)
            self.assertEqual(item["massKg"], aircraft.landing_mass)
            self.assertEqual((item["wingAreaM2"], item["clMax"], item["cd0"], item["k"], item["maxThrustN"],
                              item["bypassRatio"]),
                             (airframe.aero.S, airframe.aero.Cl_max, airframe.aero.Cd0, airframe.aero.k,
                              airframe.max_thrust_n, airframe.bypass_ratio))
            self.assertGreater(item["terminalSpeedKt"], 90.0)
        limits = catalog["limits"]
        self.assertEqual(limits["loadFactor"], list(LOAD_FACTOR_BAND))
        self.assertEqual(limits["rollRateDegS"], ROLL_RATE_DEG_S)


if __name__ == "__main__":
    unittest.main()
