"""The flyability of a predicted track (`evaluation.flyability`): each limit fires on a track that breaks it and on
no other, and the command line counts a method's tracks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from aerodynamic_model.common import GRAVITY_MPS2
from aircraft.openap_performance import VREF_OVER_VSR
from aircraft.reference_speeds import reference_speed
from evaluation import flyability as fly
from geokit import FT_M, FT_MIN_MS, kt_to_ms, wgs84_curvature_radii

LAT0, LON0, THRESHOLD_M, TCH_M, TYPE, MASS = 35.0, -78.0, 130.0, 15.0, "B738", 60_000.0
DT = 2.0


def track(east, north, up, t=None, mass=MASS) -> fly.Track:
    """A track from east/north/up metres about (LAT0, LON0) on the 2 s rows."""
    east, north, up = (np.asarray(a, dtype=float) for a in (east, north, up))
    t = np.arange(len(east)) * DT if t is None else np.asarray(t, dtype=float)
    r_m, r_n = wgs84_curvature_radii(LAT0)
    lat = LAT0 + np.degrees(north / r_m)
    lon = LON0 + np.degrees(east / (r_n * math.cos(math.radians(LAT0))))
    return fly.Track(key="k", typecode=TYPE, t=t, lat=lat, lon=lon, alt=up, mass=np.full(len(t), mass),
                     threshold_m=THRESHOLD_M)


def straight(speed=75.0, angle_deg=-3.0, rows=60, start_m=1500.0):
    s = np.arange(rows) * DT * speed * math.cos(math.radians(angle_deg))
    return track(s, np.zeros(rows), start_m + np.tan(math.radians(angle_deg)) * s)


def turn(rate_deg_s, speed=75.0, rows=60, alt=1500.0):
    t = np.arange(rows) * DT
    radius = speed / math.radians(rate_deg_s)
    a = math.radians(rate_deg_s) * t
    return track(radius * np.sin(a), radius * (1 - np.cos(a)), np.full(rows, alt))


def kin(t: fly.Track) -> fly.Kinematics:
    """The kinematics with a short fit (4 s): the manoeuvres here are exact, so no noise is to be smoothed."""
    return fly.kinematics(t, 4.0)


def broken(t: fly.Track) -> set[str]:
    k = kin(t)
    return {name for name, check in fly.CHECKS.items() if check(k).any()}


def test_a_steady_three_degree_descent_breaks_nothing():
    assert broken(straight()) == set()


def test_the_fit_reads_25_ft_height_steps_as_no_manoeuvre():
    """An ADS-B height comes in 25 ft steps: over 4 s they read as a sink of 1,000 ft/min and more, over the 15 s
    window of the observed data's estimator not."""
    angle = math.radians(-3.0)
    s = np.arange(40) * DT * 75.0 * math.cos(angle)
    up = THRESHOLD_M + 250.0 + np.tan(angle) * s
    stepped = track(s, np.zeros(40), np.round(up / (25 * FT_M)) * 25 * FT_M)
    sink = fly.CHECKS["sink_over_1000_fpm_below_1000_ft"]
    assert sink(fly.kinematics(stepped, 4.0)).any()
    assert not sink(fly.kinematics(stepped)).any()


def test_a_turn_reads_the_bank_of_a_coordinated_turn():
    k = kin(turn(2.0))
    inner = slice(2, -2)
    assert np.allclose(np.degrees(np.abs(k.turn_rate[inner])), 2.0, atol=0.01)
    expected = math.degrees(math.atan(75.0 * math.radians(2.0) / GRAVITY_MPS2))
    assert np.allclose(np.degrees(np.abs(k.bank[inner])), expected, atol=0.05)
    assert broken(turn(2.0)) == set()


def test_a_fast_turn_breaks_the_bank_and_the_turn_rate():
    assert broken(turn(4.0)) == {"bank_over_25_deg", "turn_rate_over_3_deg_s"}
    assert broken(turn(8.0)) == {"bank_over_25_deg", "bank_over_30_deg", "turn_rate_over_3_deg_s"}


def test_below_the_stall_speed_of_the_landing_configuration():
    stall = kt_to_ms(reference_speed(TYPE).vref_kt(MASS, edge="low")) / VREF_OVER_VSR
    assert broken(straight(speed=stall * 0.95, start_m=0.0, angle_deg=0.0)) == {"below_stall"}
    assert broken(straight(speed=stall * 1.05, start_m=0.0, angle_deg=0.0)) == set()


def test_250_kt_holds_below_10000_ft_only():
    fast = kt_to_ms(255.0)
    assert broken(straight(speed=fast, angle_deg=0.0, start_m=0.0)) == {"over_250_kt"}
    assert broken(straight(speed=fast * 1.2, angle_deg=0.0, start_m=10_500 * FT_M)) == set()


def test_the_speed_limits_read_the_equivalent_airspeed():
    true = kt_to_ms(270.0)                                          # 270 kt true is about 238 kt equivalent at 8,000 ft
    assert broken(straight(speed=true, angle_deg=0.0, start_m=8_000 * FT_M)) == set()
    k = kin(straight(speed=true, angle_deg=0.0, start_m=8_000 * FT_M))
    assert np.allclose(k.equivalent_speed / k.speed, math.sqrt((1 - 0.0065 * 8_000 * FT_M / 288.15) ** 4.25588))


def test_a_steep_sink_breaks_the_stabilized_approach_only_under_1000_ft():
    angle = -math.degrees(math.asin(1_300 * FT_MIN_MS / 75.0))           # 1,300 ft/min at 75 m/s
    low = straight(angle_deg=angle, rows=20, start_m=THRESHOLD_M + 900 * FT_M)
    high = straight(angle_deg=angle, rows=20, start_m=THRESHOLD_M + 3_000 * FT_M)
    assert broken(low) == {"sink_over_1000_fpm_below_1000_ft"}
    assert broken(high) == set()


def test_a_push_over_below_minus_one_g_breaks_the_load_factor():
    speed, t = 200.0, np.arange(8) * DT
    radius = speed ** 2 / (2.5 * GRAVITY_MPS2)                      # n = 1 − V²/(R g) = −1.5 over the top
    a = speed * t / radius
    k = kin(track(radius * np.sin(a), np.zeros(8), 3000.0 - radius * (1 - np.cos(a))))
    assert (k.load_factor[2:5] < -1.0).all()
    assert np.allclose(k.bank[:5], 0.0)                             # a push-over is no bank
    assert fly.CHECKS["load_factor_outside"](k)[2:5].all()


def test_a_pull_up_above_2_5_g_breaks_the_load_factor():
    speed, t = 200.0, np.arange(8) * DT
    radius = speed ** 2 / (2.0 * GRAVITY_MPS2)                      # n = 1 + V²/(R g) = 3 at the bottom of a loop
    a = speed * t / radius
    k = kin(track(radius * np.sin(a), np.zeros(8), 3000.0 + radius * (1 - np.cos(a))))
    assert (k.load_factor[2:5] > 2.5).all()
    assert fly.CHECKS["load_factor_outside"](k)[2:5].all()


def rows_of(t: fly.Track, shift_s: float = 0.0) -> list[dict]:
    return [{"t": float(a) + shift_s, "lat": float(b), "lon": float(c), "alt": float(d), "m": float(m)}
            for a, b, c, d, m in zip(t.t, t.lat, t.lon, t.alt, t.mass)]


def write_record(directory: Path, key: str, t: fly.Track, observed: fly.Track | None = None) -> None:
    source = {"dynamics_typecode": TYPE, "threshold_crossing_height_m": TCH_M}
    seen = rows_of(observed if observed is not None else t)
    before = [dict(seen[0], t=-2.0 * i, lat=seen[0]["lat"] - 0.05 * i) for i in (2, 1)]   # jumps: never read
    record = {"source": source, "predicted_states": rows_of(t), "observed_states": before + seen}
    (directory / f"{key}_states.json").write_text(json.dumps(record))
    (directory / f"{key}_eval.json").write_text(json.dumps({"target_state": {"alt": THRESHOLD_M + TCH_M}}))


def test_the_command_line_counts_a_method_s_tracks_and_skips_the_references(tmp_path):
    records = tmp_path / "records"
    (records / "references").mkdir(parents=True)
    write_record(records, "A", straight(), observed=turn(8.0))
    write_record(records, "B", turn(4.0), observed=straight())
    write_record(records / "references", "A_reference", turn(8.0))
    out = tmp_path / "summary.json"
    assert fly.main(["--method", f"m={records}", "--out", str(out)]) == 0
    method = json.loads(out.read_text())["methods"]["m"]
    assert method["tracks"] == 2
    assert method["broken"]["bank_over_25_deg"]["tracks"] == 1
    assert method["broken"]["bank_over_30_deg"]["tracks"] == 0
    seen = tmp_path / "observed.json"
    assert fly.main(["--method", f"m={records}", "--observed", f"o={records}", "--out", str(seen)]) == 0
    observed = json.loads(seen.read_text())["methods"]["o"]
    assert (observed["rows"], observed["tracks"]) == ("observed_states", 2)
    assert observed["broken"]["bank_over_30_deg"]["tracks"] == 1
    assert observed["broken"]["turn_rate_over_3_deg_s"]["tracks"] == 1
    with pytest.raises(SystemExit, match="exists"):
        fly.main(["--method", f"m={records}", "--out", str(out)])
