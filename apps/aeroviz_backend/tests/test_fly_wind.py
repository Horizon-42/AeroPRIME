"""Fly in the wind (`simulation_backend.read_wind`, the user 2026-11-20) and the recorded wind the viewer reads
(`wind_fields`): the aircraft moves at air velocity + wind as the executor's plant moves it; the snapshot shows the wind
where the aircraft is; the field's profile and days come from `WindField` alone."""

import math

import numpy as np
import pytest

from aeroviz_backend import wind_fields
from aeroviz_backend.fly_aircraft import fly_aircraft
from aeroviz_backend.http_errors import NotFound, Refused
from aeroviz_backend.simulation_backend import SimulationBackend
from aerodynamic_model.actuators import BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S, THRUST_TIME_CONSTANT_S
from executor.airframe_plant import airframe_plant
from geokit import WGS84_A
from wind.field import HEIGHT_STEP_M, TIME_STEP_S, UNKNOWN, WindField, wind_vector

START = {"lon": -121.59, "lat": 38.69, "altM": 1500.0, "speedMps": 110.0, "headingDeg": 30.0, "flightPathDeg": -2.0,
         "aircraftType": "B38M"}
TURN = {"thrustFraction": 0.3, "bankDeg": 20.0, "loadFactor": 1.05}
DAY = 1_779_062_400          # 2026-05-18 00:00 UTC


def flown(wind, steps=150, dt=0.2, integrator=0.1):
    backend = SimulationBackend()
    backend.reset({"state": START, "command": TURN, "wind": wind})
    for _ in range(steps):
        snapshot = backend.step({"command": TURN, "dtS": dt, "integratorDtS": integrator})
    return snapshot


def small_field(east=5.0, north=-3.0, unknown_from_m=3000.0, shear_per_m=0.0):
    """One day at 0–5,000 m: a wind that grows with the time (and with the height by ``shear_per_m``); unknown from
    ``unknown_from_m`` up."""
    times = np.arange(DAY, DAY + 86_400, TIME_STEP_S, dtype=np.int64)
    heights = np.arange(0.0, 5000.0 + 1.0, HEIGHT_STEP_M)
    grow = 1.0 + (times - DAY)[:, None] / 86_400.0 + shear_per_m * heights[None, :]
    e, n = east * grow, north * grow
    e[:, heights >= unknown_from_m] = np.nan
    n[:, heights >= unknown_from_m] = np.nan
    level = np.where(np.isnan(e), UNKNOWN, 0).astype(np.int8)
    zeros = np.zeros(e.shape, dtype=np.int32)
    return WindField("KSMF", times, heights, e, n, zeros, level, zeros)


@pytest.fixture
def field_root(tmp_path, monkeypatch):
    small_field().save(tmp_path / "KSMF.npz")
    monkeypatch.setattr(wind_fields, "WIND_FIELD_ROOT", tmp_path)
    wind_fields.airport_field.cache_clear()
    yield tmp_path
    wind_fields.airport_field.cache_clear()


def test_no_wind_is_the_flight_without_wind():
    snapshot = flown({"kind": "none"}, steps=5)
    assert snapshot["wind"]["speedMps"] == 0.0 and snapshot["utcS"] is None
    assert snapshot["wind"]["groundSpeedMps"] == pytest.approx(
        snapshot["state"]["speedMps"] * math.cos(math.radians(snapshot["state"]["flightPathDeg"])))


def test_a_uniform_wind_moves_the_aircraft_as_the_executors_plant_does():
    """30 s of a descending turn in 20 m/s from 300°: Fly's track is the executor's C++ plant flown directly in the
    same wind (its row the ground velocity), and the airspeed shown is the row's ground velocity minus the wind."""
    wind = {"kind": "uniform", "fromDeg": 300.0, "speedMps": 20.0}
    ours = flown(wind)
    east, north = (float(v) for v in wind_vector(300.0, 20.0))

    fly = fly_aircraft("B38M")
    plant = airframe_plant(fly.airframe, START["lat"], START["lon"], START["altM"],
                           (THRUST_TIME_CONSTANT_S, BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S),
                           thrust_up_time_constant_s=THRUST_TIME_CONSTANT_S)
    psi, gamma, v = math.radians(START["headingDeg"]), math.radians(START["flightPathDeg"]), START["speedMps"]
    ve, vn, vu = v * math.cos(gamma) * math.cos(psi) + east, v * math.cos(gamma) * math.sin(psi) + north, \
        v * math.sin(gamma)
    horizontal = math.hypot(ve, vn)
    state = [START["lat"], START["lon"], START["altM"], math.hypot(horizontal, vu), math.atan2(vn, ve),
             math.atan2(vu, horizontal), fly.mass_kg]
    actuators = [TURN["thrustFraction"], 0.0, 1.0]
    command = [TURN["thrustFraction"], math.radians(TURN["bankDeg"]), TURN["loadFactor"]]
    for _ in range(300):
        state, actuators = plant.step(state=state, actuators=actuators, command=command, duration_s=0.1,
                                      wind=[east, north])
    lat, lon, alt, ground, psi_g, gamma_g, _ = state
    north_m = math.radians(ours["state"]["lat"] - lat) * WGS84_A
    east_m = math.radians(ours["state"]["lon"] - lon) * WGS84_A * math.cos(math.radians(lat))
    assert math.hypot(north_m, east_m) < 1e-6
    assert ours["state"]["altM"] == pytest.approx(alt, abs=1e-6)
    air_e = ground * math.cos(gamma_g) * math.cos(psi_g) - east
    air_n = ground * math.cos(gamma_g) * math.sin(psi_g) - north
    airspeed = math.sqrt(air_e ** 2 + air_n ** 2 + (ground * math.sin(gamma_g)) ** 2)
    assert ours["state"]["speedMps"] == pytest.approx(airspeed, abs=1e-9)
    assert ours["wind"]["groundSpeedMps"] == pytest.approx(ground * math.cos(gamma_g), abs=1e-9)
    # 30 s of a 20 m/s wind: the track is about 600 m from the one flown in still air
    still = flown({"kind": "none"})
    apart = math.hypot(math.radians(ours["state"]["lat"] - still["state"]["lat"]) * WGS84_A,
                       math.radians(ours["state"]["lon"] - still["state"]["lon"]) * WGS84_A * math.cos(math.radians(lat)))
    assert apart == pytest.approx(600.0, abs=5.0)


def test_the_snapshot_shows_a_headwind_on_the_heading():
    """A wind from where the nose points: all headwind, no crosswind, the ground speed short of the airspeed by it."""
    compass = (90.0 - START["headingDeg"]) % 360.0
    backend = SimulationBackend()
    snapshot = backend.reset({"state": {**START, "flightPathDeg": 0.0},
                              "command": {**TURN, "bankDeg": 0.0, "loadFactor": 1.0},
                              "wind": {"kind": "uniform", "fromDeg": compass, "speedMps": 12.0}})
    wind = snapshot["wind"]
    assert wind["fromDeg"] == pytest.approx(compass) and wind["speedMps"] == pytest.approx(12.0)
    assert wind["headwindMps"] == pytest.approx(12.0) and wind["crosswindMps"] == pytest.approx(0.0, abs=1e-9)
    assert wind["groundSpeedMps"] == pytest.approx(START["speedMps"] - 12.0)
    assert wind["trackDeg"] == pytest.approx(compass)


def test_the_recorded_field_is_read_at_the_flights_time_and_height(field_root):
    start = DAY + 6 * 3600
    snapshot = flown({"kind": "field", "airport": "KSMF", "startUtcS": start}, steps=10)
    assert snapshot["utcS"] == pytest.approx(start + 2.0)
    east, north = small_field().at(start + 2.0, snapshot["state"]["altM"])
    assert snapshot["wind"]["eastMps"] == pytest.approx(float(east))
    assert snapshot["wind"]["northMps"] == pytest.approx(float(north))


def test_a_changing_wind_is_read_at_each_steps_start_as_the_executor_reads_it(tmp_path, monkeypatch):
    """A recorded wind that changes with the time and the height (×3 over a 1,000 m descent): Fly's track is the
    executor's plant stepped by hand, each integrator step in the wind at its start's time and height, held over it."""
    field = small_field(east=15.0, north=-9.0, shear_per_m=2e-3)
    field.save(tmp_path / "KSMF.npz")
    monkeypatch.setattr(wind_fields, "WIND_FIELD_ROOT", tmp_path)
    wind_fields.airport_field.cache_clear()
    start_utc = DAY + 6 * 3600
    descent = {**TURN, "thrustFraction": 0.0, "loadFactor": 0.95}
    backend = SimulationBackend()
    backend.reset({"state": START, "command": descent,
                   "wind": {"kind": "field", "airport": "KSMF", "startUtcS": start_utc}})
    for _ in range(30):
        ours = backend.step({"command": descent, "dtS": 1.0, "integratorDtS": 0.5})
    wind_fields.airport_field.cache_clear()

    fly = fly_aircraft("B38M")
    plant = airframe_plant(fly.airframe, START["lat"], START["lon"], START["altM"],
                           (THRUST_TIME_CONSTANT_S, BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S),
                           thrust_up_time_constant_s=THRUST_TIME_CONSTANT_S)
    psi, gamma, v = math.radians(START["headingDeg"]), math.radians(START["flightPathDeg"]), START["speedMps"]
    east, north = (float(w) for w in field.at(start_utc, START["altM"]))
    ve, vn, vu = v * math.cos(gamma) * math.cos(psi) + east, v * math.cos(gamma) * math.sin(psi) + north, \
        v * math.sin(gamma)
    horizontal = math.hypot(ve, vn)
    state = [START["lat"], START["lon"], START["altM"], math.hypot(horizontal, vu), math.atan2(vn, ve),
             math.atan2(vu, horizontal), fly.mass_kg]
    actuators = [0.0, 0.0, 1.0]
    for k in range(60):
        east, north = (float(w) for w in field.at(start_utc + 0.5 * k, state[2]))
        # the command under the roll window: the bank chases at most τ_φ·p ahead of the actual bank
        window = math.radians(15.0) * 2.0
        command = [0.0, min(math.radians(TURN["bankDeg"]), actuators[1] + window), 0.95]
        state, actuators = plant.step(state=state, actuators=actuators, command=command, duration_s=0.5,
                                      wind=[east, north])
        state, actuators = list(state), list(actuators)
    assert state[2] < START["altM"] - 100.0                       # it descends through the shear
    north_m = math.radians(ours["state"]["lat"] - state[0]) * WGS84_A
    east_m = math.radians(ours["state"]["lon"] - state[1]) * WGS84_A * math.cos(math.radians(state[0]))
    assert math.hypot(north_m, east_m) < 1e-6
    assert ours["state"]["altM"] == pytest.approx(state[2], abs=1e-6)


def test_a_point_without_recorded_wind_is_refused_by_name(field_root):
    backend = SimulationBackend()
    with pytest.raises(Refused, match="no recorded wind"):
        backend.reset({"state": {**START, "altM": 3500.0}, "command": TURN,
                       "wind": {"kind": "field", "airport": "KSMF", "startUtcS": DAY + 3600}})
    with pytest.raises(NotFound, match="no recorded wind for KJFK"):
        backend.reset({"state": START, "command": TURN, "wind": {"kind": "field", "airport": "KJFK", "startUtcS": DAY}})


@pytest.mark.parametrize("wind, message", [
    (None, "wind must be an object"),
    ({"kind": "gusty"}, "wind.kind"),
    ({"kind": "uniform", "fromDeg": 90.0}, "speedMps"),
    ({"kind": "uniform", "fromDeg": 90.0, "speedMps": 80.0}, "speedMps"),
    ({"kind": "field", "airport": "ksmf", "startUtcS": DAY}, "airport"),
])
def test_a_bad_wind_is_refused(wind, message):
    with pytest.raises(Refused, match=message):
        SimulationBackend().reset({"state": START, "command": TURN, "wind": wind})


def test_the_profile_holds_every_grid_height_null_where_unknown(field_root):
    profile = wind_fields.wind_profile("KSMF", DAY + 12 * 3600 + 150)
    layers = profile["layers"]
    assert [layer["heightM"] for layer in layers] == list(np.arange(0.0, 5001.0, 100.0))
    known = [layer for layer in layers if layer["wind"] is not None]
    assert [layer["heightM"] for layer in known] == list(np.arange(0.0, 2801.0, 100.0))
    east, north = small_field().at(DAY + 12 * 3600 + 150, 1500.0)
    at_1500 = layers[15]["wind"]
    assert (at_1500["eastMps"], at_1500["northMps"]) == pytest.approx((float(east), float(north)))
    assert at_1500["speedMps"] == pytest.approx(math.hypot(east, north))
    assert at_1500["fromDeg"] == pytest.approx(math.degrees(math.atan2(-east, -north)) % 360.0)
    assert all(layer["wind"] is None for layer in wind_fields.wind_profile("KSMF", DAY - 3600)["layers"])


def test_the_days_are_those_the_field_knows(field_root):
    assert wind_fields.wind_days("KSMF")["days"] == [DAY]
    with pytest.raises(Refused):
        wind_fields.wind_days("../x")
