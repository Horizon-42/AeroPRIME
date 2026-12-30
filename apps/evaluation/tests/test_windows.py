"""Traffic windows (`evaluation.windows`): a position-only baseline rolled from each commanded aircraft's own start in
its window's scene, its outcome decided while rolling as the whole track's judge decides it; the window tracks every
method writes; the one judge of them (landing, stage D's separation, an aircraft not flown, the sums); the optimizer's
read written as tracks."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest
import torch
import torch.nn as nn

from evaluation.windows.flights import Flyer, Landing, WindowFlight
from evaluation.windows.judge import LOST_SEPARATION, judged_line, landing_judged, recorded_judged, summed, window_losses
from evaluation.windows.rollout import Ends, outcome, roll_windows
from evaluation.windows.tracks import METAR, NO_WIND, AircraftTrack, TrackWindow, read_tracks, write_tracks
from judge.landing import CrossingWind
from judge.wind import WindObservation, WindTable
from traffic_scene.separation import IN_TRAIL
from traffic_windows.recorded import Recorded
from traffic_windows.runways import airport_separation
from traffic_windows.scene import Joined, Scene, Window
from ts_transformer.baselines.config import BaselineConfig
from ts_transformer.baselines.frame import POSITION_SCALE_M
from ts_transformer.campaign.baseline_judge import judge_track
from ts_transformer.multi.separation import Answering
from ts_transformer.tests.post_support import airport, finals
from ts_transformer.tests.support import TEST_TCH_M, instruction_spec
from ts_transformer.tests.test_autopilot import HAND_MASS_KG, HAND_TYPE, _parallels

ROW_S = 2.0
INTERVAL_S = 4.0
T0_S = 1_780_000_000.0
CALM = WindTable("XXX", [WindObservation(datetime.fromtimestamp(T0_S, tz=timezone.utc), 90.0, 0.0, None)])
RUNWAY = (0.0, 0.0, 90.0, 100.0)


def _speed_inside_the_window() -> float:
    from aircraft.reference_speeds import reference_speed
    from geokit import KT_MS

    published = reference_speed(HAND_TYPE)
    return published.approach_speed_kt * KT_MS * math.sqrt(HAND_MASS_KG / published.malw_kg) + 5.0


def _glide_in() -> tuple[np.ndarray, np.ndarray]:
    """On 09R's glidepath to the threshold and past it: 8 rows before the start, then the start and 80 rows."""
    gamma, speed = math.radians(3.0), _speed_inside_the_window()
    e = -6000.0 + np.arange(-8, 81) * ROW_S * speed * math.cos(gamma)
    height = 100.0 + TEST_TCH_M + np.maximum(-e, 0.0) * math.tan(gamma)
    rows = np.column_stack((e, np.full(len(e), -5.0), height))
    return rows[:8], rows[8:]


def test_the_outcome_decided_while_rolling_is_the_whole_tracks():
    """The track given 8 rows at a time: the row decided is the whole track's outcome row, before the last row given,
    and the judge of the track cut after it finds the same landing."""
    spec, (before, track) = instruction_spec(), _glide_in()
    landing = Landing(_parallels(), 0, HAND_MASS_KG, HAND_TYPE, before, CrossingWind(CALM, T0_S))
    whole = judge_track(before, track, landing.geometry, 0, HAND_MASS_KG, HAND_TYPE, spec, landing.wind)
    assert whole.outcome == "landed"
    ends, decided, rows = Ends([[landing]], spec), None, 1
    while decided is None:
        rows += 8
        decided = ends(0, 0, track[:rows])
    assert decided == whole.end_row and decided <= rows - 2 and ends.rows == [[decided]]
    cut = outcome(track[: decided + 2], landing, decided, spec)
    assert (cut.outcome, cut.end_row) == ("landed", whole.end_row)
    assert cut.crossing["evaluation"]["speed_mps"] == pytest.approx(whole.crossing["evaluation"]["speed_mps"])
    with pytest.raises(ValueError, match="missed"):
        outcome(track[: decided + 2], landing, None, spec)


# ── rolling ─────────────────────────────────────────────────────────────────

def _recorded(key: str, *, start_s: float, rows: int, e0: float, n: float = 0.0, height: float = 600.0,
              speed: float = 75.0, category: str = "F") -> Recorded:
    """A recorded flight going east at ``speed`` from ``e0``, first predicted step 16 s after its row 0."""
    return Recorded(key=key, airport=airport().code, runway_index=0, category=category, typecode=None, start_s=start_s,
                    step_s=ROW_S, first_step_s=start_s + 16.0, landing_s=start_s + rows * ROW_S,
                    e_m=e0 + speed * ROW_S * np.arange(rows), n_m=np.full(rows, n), height_m=np.full(rows, height),
                    go_around=np.zeros(rows, dtype=bool), runway_said=np.zeros(rows, dtype=np.int16))


def _window(anchor: Recorded, joined: Recorded, others: list[Recorded]) -> Window:
    scene = Scene(airport(), "select", [anchor, joined, *others], INTERVAL_S)
    return Window(kind="real", commanded=anchor, signal_index=0, scene=scene, joined=(Joined(joined, 1),),
                  span_s=600.0)


class _Still(nn.Module):
    """Predicts every row of a step 10 m east of the last row of history; counts the members of each scene."""

    def __init__(self, future_rows: int) -> None:
        super().__init__()
        self.future_rows, self.members = future_rows, []

    def forward(self, history: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self.members += mask.sum(dim=1).tolist()
        out = torch.zeros(*history.shape[:2], self.future_rows, 3, dtype=history.dtype)
        out[..., 0] = 10.0 / POSITION_SCALE_M
        return out


def test_each_commanded_aircraft_is_rolled_from_its_own_start_in_its_windows_scene():
    """The anchor starts at T0 (its row 0 16 s before), the joined aircraft 8 s later (2 Δ); a recorded aircraft is in
    the air throughout, one more lands before the anchor's start. A scene holds the aircraft in the air with 9 rows up
    to its time (at T0 the joined aircraft's record holds 5); the joined aircraft's first history is its record's; each
    aircraft is rolled 8 rows a step to its limit."""
    config = BaselineConfig(model="maiformer")
    anchor = _recorded("anchor", start_s=T0_S - 16.0, rows=60, e0=-20_000.0)
    joined = _recorded("joined", start_s=T0_S - 8.0, rows=60, e0=-30_000.0, n=3_000.0)
    others = [_recorded("other", start_s=T0_S - 100.0, rows=200, e0=-40_000.0, n=-3_000.0),
              _recorded("gone", start_s=T0_S - 100.0, rows=40, e0=-50_000.0, n=6_000.0)]
    window = _window(anchor, joined, others)
    flight = WindowFlight(window, (Flyer("anchor", anchor, T0_S, 16, RUNWAY), Flyer("joined", joined, T0_S + 8.0, 12,
                                                                                    RUNWAY)), {0: RUNWAY})
    model = _Still(config.future_rows)
    tracks = roll_windows(model, config, [flight], lambda w, k, track: None, interval_s=INTERVAL_S,
                          device=torch.device("cpu"))[0]
    assert [len(t) for t in tracks] == [17, 13]                   # its start and its limit's rows
    assert np.allclose(tracks[0][0], (anchor.e_m[8], 0.0, 600.0))
    assert np.allclose(tracks[0][1:9, 0], anchor.e_m[8] + 10.0) and np.allclose(tracks[0][9:, 0], anchor.e_m[8] + 20.0)
    assert np.allclose(tracks[1][0], (joined.e_m[8], 3_000.0, 600.0))      # its record at T0 + 8 s
    assert model.members == [2, 3, 3, 3]                          # T0: anchor + other; then all three


def test_an_aircraft_leaves_the_scene_after_its_outcome():
    """The anchor ends at its 5th row (``ended``): it is rolled no further; the joined aircraft's scene at T0 + 8 s holds
    it, its later scenes do not."""
    config = BaselineConfig(model="maiformer")
    anchor = _recorded("anchor", start_s=T0_S - 16.0, rows=60, e0=-20_000.0)
    joined = _recorded("joined", start_s=T0_S - 8.0, rows=60, e0=-30_000.0, n=3_000.0)
    window = _window(anchor, joined, [])
    flight = WindowFlight(window, (Flyer("anchor", anchor, T0_S, 40, RUNWAY), Flyer("joined", joined, T0_S + 8.0, 40,
                                                                                    RUNWAY)), {0: RUNWAY})
    model = _Still(config.future_rows)
    tracks = roll_windows(model, config, [flight], lambda w, k, track: 5 if k == 0 else None, interval_s=INTERVAL_S,
                          device=torch.device("cpu"))[0]
    assert len(tracks[0]) == 7 and len(tracks[1]) == 41           # the anchor to the row after its outcome's
    assert model.members[:2] == [1, 2] and set(model.members[2:]) == {1}


# ── separation ──────────────────────────────────────────────────────────────

def _track(e0: float, n: float, rows: int, height: float = 600.0) -> np.ndarray:
    return np.column_stack((e0 + 150.0 * np.arange(rows), np.full(rows, n), np.full(rows, height)))


class _Ended:
    def __init__(self, outcome: str, end_row: int) -> None:
        self.outcome, self.end_row = outcome, end_row


def test_a_commanded_aircraft_close_behind_another_answers_in_trail_and_only_after_its_start():
    """Two commanded aircraft on 09's final, the joined one 1.6 km behind the anchor once both fly their rolled rows: the
    joined one (behind) answers, at the first step after its own start; the anchor answers for nothing."""
    geometry = airport()
    anchor = _recorded("anchor", start_s=T0_S - 16.0, rows=60, e0=-9_000.0 - 8 * 150.0, height=500.0)
    joined = _recorded("joined", start_s=T0_S - 8.0, rows=60, e0=-40_000.0, category="M")
    window = _window(anchor, joined, [])
    flight = WindowFlight(window, (Flyer("anchor", anchor, T0_S, 40, RUNWAY), Flyer("joined", joined, T0_S + 8.0, 40,
                                                                                    RUNWAY)), {0: RUNWAY})
    tracks = [_track(-9_000.0, 0.0, 30, height=500.0), _track(-9_000.0 + 4 * 150.0 - 1_600.0, 0.0, 30)]
    judged = [_Ended("timeout", 29), _Ended("timeout", 29)]
    separation = airport_separation(geometry)
    answering = Answering({geometry.code: separation}, {geometry.code: finals(geometry)}, ROW_S)
    found = window_losses(flight, tracks, judged, answering, separation, finals(geometry), ROW_S)
    assert found[0] is None
    lost = found[1]
    assert lost["kind"] == IN_TRAIL and lost["other"] == "anchor" and lost["pair"] == "commanded_commanded"
    assert lost["time_s"] == INTERVAL_S and lost["distance_m"] < lost["required_m"]


def test_the_sums_read_a_lost_aircraft_as_lost_and_keep_its_landing_outcome():
    def line(airport_code, kind, outcomes):
        return {"airport": airport_code, "kind": kind, "span": "600", "aircraft": [
            {"outcome": LOST_SEPARATION if lost else o, "landing_outcome": o,
             "separation": {"pair": "commanded_answers", "kind": IN_TRAIL} if lost else None} for o, lost in outcomes]}
    out = summed([line("KAAA", "real", [("landed", False), ("landed", True)]),
                  line("KBBB", "inserted", [("landed", False)])])
    every = out["all"]["all"]["all"]
    assert every["windows"] == 2 and every["aircraft"] == 3 and every["windows_all_landed"] == 1
    assert every["outcomes"] == {"landed": 2, LOST_SEPARATION: 1} and every["landing_outcomes"] == {"landed": 3}
    assert every["landed_share"] == pytest.approx(2 / 3) and every["lost_separation_share"] == pytest.approx(1 / 3)
    assert every["landing_landed_share"] == 1.0 and every["loss_pairs"] == {"commanded_answers": 1}
    assert out["KAAA"]["600"]["real"]["lost_separation_share"] == 0.5 and out["all"]["all"]["inserted"]["windows"] == 1


def _pair(joined_e0: float, *, anchor_end: tuple[str, int] = ("timeout", 29)):
    """The anchor on 09's final from T0 (its rolled rows: 150 m a row east of −9,000 m, 500 m), the joined aircraft from
    T0 + 8 s on its record before and its rolled rows after (``joined_e0`` its rolled row 0), both rolled 30 rows."""
    geometry = airport()
    anchor = _recorded("anchor", start_s=T0_S - 16.0, rows=60, e0=-9_000.0 - 8 * 150.0, height=500.0, speed=75.0)
    joined = _recorded("joined", start_s=T0_S - 8.0, rows=60, e0=joined_e0 - 8 * 150.0, category="M")
    flight = WindowFlight(_window(anchor, joined, []),
                          (Flyer("anchor", anchor, T0_S, 40, RUNWAY), Flyer("joined", joined, T0_S + 8.0, 40, RUNWAY)),
                          {0: RUNWAY})
    tracks = [_track(-9_000.0, 0.0, 30, height=500.0), _track(joined_e0, 0.0, 30)]
    separation = airport_separation(geometry)
    answering = Answering({geometry.code: separation}, {geometry.code: finals(geometry)}, ROW_S)
    return flight, tracks, [_Ended(*anchor_end), _Ended("timeout", 29)], answering, separation, finals(geometry)


def test_an_aircraft_answers_nothing_before_its_start_and_one_loss_at_most():
    """The joined aircraft 1 km behind the anchor throughout, on its record before T0 + 8 s too: its loss is the first
    step after its own start (none at T0 + 4 s or T0 + 8 s, on its record), once, though it stays close behind."""
    flight, tracks, judged, answering, separation, final = _pair(-9_000.0 + 8 * 150.0 - 1_600.0)
    found = window_losses(flight, tracks, judged, answering, separation, final, ROW_S)
    assert found[0] is None and found[1]["time_s"] == INTERVAL_S and found[1]["step"] == 7  # T0 + 12 s: step 7
    assert found[1]["kind"] == IN_TRAIL


def test_a_landed_aircraft_is_judged_once_over_its_threshold_and_answers_nothing(monkeypatch):
    """The anchor lands at its row 6 (T0 + 12 s): it flies in the judged sets before, is judged over its threshold at
    the step T0 + 12 s (the joined aircraft 30 km behind: no loss), and is in no later judged set; it never answers."""
    import evaluation.windows.judge as judge_module

    seen, original = [], judge_module.scene_aircraft

    def recording(own, others):
        seen.append(dict(zip(own.keys, own.last_step.tolist())))
        return original(own, others)

    monkeypatch.setattr(judge_module, "scene_aircraft", recording)
    flight, tracks, judged, answering, separation, final = _pair(-40_000.0, anchor_end=("landed", 6))
    assert window_losses(flight, tracks, judged, answering, separation, final, ROW_S) == [None, None]
    anchor = [step["anchor"] for step in seen if "anchor" in step]
    assert anchor[-1] is True and not any(anchor[:-1]) and len(anchor) < len(seen)
    assert "anchor" not in seen[len(anchor)]                    # the steps after its landing do not hold it


def test_a_silent_aircraft_answers_nothing_but_stays_in_its_window():
    """The optimizer's aircraft without a solution (silent): 1 km behind the anchor it answers for nothing; 1.6 km ahead
    of it, the anchor behind answers for the loss with it, so it is still judged in the window."""
    flight, tracks, judged, answering, separation, final = _pair(-9_000.0 + 8 * 150.0 - 1_600.0)
    assert window_losses(flight, tracks, judged, answering, separation, final, ROW_S, silent=[False, True]) == [None,
                                                                                                                None]
    flight, tracks, judged, answering, separation, final = _pair(-9_000.0 + 600.0 + 1_600.0)
    found = window_losses(flight, tracks, judged, answering, separation, final, ROW_S, silent=[False, True])
    assert found[1] is None and found[0]["other"] == "joined" and found[0]["kind"] == IN_TRAIL
    with pytest.raises(ValueError, match="silent flags"):
        window_losses(flight, tracks, judged, answering, separation, final, ROW_S, silent=[True])


# ── the window tracks and their judge ───────────────────────────────────────

def _states_of(positions: np.ndarray, geometry) -> tuple[np.ndarray, np.ndarray]:
    from ts_transformer.campaign.baseline_judge import track_states

    before = positions[:1] - (positions[1] - positions[0]) * np.arange(2, 0, -1)[:, None]
    return track_states(before, positions, geometry, HAND_MASS_KG, ROW_S)


def test_tracks_are_read_back_as_written_and_refused_by_name(tmp_path):
    """A window of a flown and a not-flown aircraft written and read back unchanged; a flown track needs its start and
    a row after it; another format is refused by name."""
    geometry = airport()
    positions = _track(-9_000.0, 0.0, 5)
    states, load = _states_of(positions, geometry)
    window = TrackWindow(3, (AircraftTrack("a", True, positions, states, load, {"x": 1}),
                             AircraftTrack("b", False, extra={"x": 2})), {"wall": 4.0})
    config = {"method": "m", "selection": {}, "executor": "e", "metar_root": "r", "crossing_wind": METAR, "git": {},
              "source": {}}
    write_tracks(tmp_path / "t", config, [window])
    read_config, (back,) = read_tracks(tmp_path / "t")
    assert read_config["method"] == "m" and (back.place, back.extra) == (3, {"wall": 4.0})
    a, b = back.aircraft
    assert a.key == "a" and a.extra == {"x": 1} and np.array_equal(a.positions, positions)
    assert np.array_equal(a.states, states) and np.array_equal(a.load_factor, load)
    assert (b.key, b.flown, b.positions, b.extra) == ("b", False, None, {"x": 2})
    with pytest.raises(ValueError, match="start and a row after it"):
        AircraftTrack("a", True, positions[:1], states[:1], load[:1])
    with pytest.raises(ValueError, match="no rows"):
        AircraftTrack("b", False, positions)
    with pytest.raises(ValueError, match="crossing_wind"):
        write_tracks(tmp_path / "u", {**config, "crossing_wind": "headwind"}, [window])
    (tmp_path / "t" / "config.json").write_text('{"schema": "window-tracks-v0", "crossing_wind": "metar"}')
    with pytest.raises(SystemExit, match="not window-tracks-v1"):
        read_tracks(tmp_path / "t")


def test_a_flown_track_is_judged_as_the_position_only_judge_judges_it():
    """The glide to the threshold given as positions and the states derived from them: METAR wind, its landing and
    crossing are the position-only judge's; a track beyond its limit is refused."""
    spec, (before, track) = instruction_spec(), _glide_in()
    landing = Landing(_parallels(), 0, HAND_MASS_KG, HAND_TYPE, before, CrossingWind(CALM, T0_S))
    whole = judge_track(before, track, landing.geometry, 0, HAND_MASS_KG, HAND_TYPE, spec, landing.wind)
    from ts_transformer.campaign.baseline_judge import track_states

    states, load = track_states(before, track, landing.geometry, HAND_MASS_KG, spec.step_s)
    record = _recorded("one", start_s=T0_S - 16.0, rows=60, e0=-30_000.0)
    given = AircraftTrack("one", True, track, states, load)
    judged = landing_judged(given, Flyer("one", record, T0_S, len(track) - 1, RUNWAY), landing, spec, METAR)
    assert (judged.outcome, judged.end_row) == (whole.outcome, whole.end_row) == ("landed", whole.end_row)
    assert judged.crossing == whole.crossing
    with pytest.raises(SystemExit, match="beyond its limit"):
        landing_judged(given, Flyer("one", record, T0_S, len(track) - 2, RUNWAY), landing, spec, METAR)


# ── the optimizer's read as tracks ──────────────────────────────────────────

def _replay(seconds: float, geometry) -> tuple[np.ndarray, np.ndarray]:
    """A replay going east at 75 m/s, level at 900 m, 30 km west of the reference, ``seconds`` long, samples 0.5 s."""
    t = np.arange(0.0, seconds + 1e-9, 0.5)
    lat, lon = geometry.frame.latlon_from_horizontal(-30_000.0 + 75.0 * t, np.zeros(len(t)))
    samples = np.column_stack((t, lat, lon, np.full(len(t), 900.0), np.full(len(t), 75.0), np.zeros(len(t)),
                               np.zeros(len(t)), np.full(len(t), HAND_MASS_KG)))
    return samples, np.ones(len(t))


def _optimizer_read(directory, geometry, names, samples) -> dict:
    """The read's files of one window: ``names[0]`` solved (``samples`` its replay from T0), ``names[1]`` failed."""
    import json as json_module

    directory.mkdir(parents=True)
    keys = ("t", "lat", "lon", "alt", "V", "psi", "gamma", "m")
    (directory / f"{names[0]}_states.json").write_text(json_module.dumps(
        {"simulator_states": [dict(zip(keys, row.tolist())) for row in samples]}))
    start = datetime.fromtimestamp(T0_S, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    (directory / f"{names[0]}_eval.json").write_text(json_module.dumps(
        {"source": {"entry_time_utc": start}, "controls": [{"load_factor": 1.0}] * len(samples)}))
    return {"place": 0, "window": {"commanded": [f"XXX:{n}" for n in names]}, "slots": [{"flight_key": names[0],
                                                                                         "delay_s": 6.0}],
            "outcomes": {names[0]: "separated_at_baseline", names[1]: "ETA solve failed"},
            "joint": {"windowWallS": 12.5},
            "results": [{"eval_file": f"{names[1]}_eval.json", "status": "failed"},
                        {"eval_file": f"{names[0]}_eval.json", "status": "solved"}]}


def test_a_replay_is_written_on_the_rows_from_its_start_and_cut_at_its_limit(tmp_path):
    """A replay that ends 20 s after its start, short of the threshold: 11 rows (its start the first), judged
    replay_ended within a 40-row limit; with a 5-row limit it is cut to 6 rows, beyond its limit, judged a timeout."""
    from evaluation.windows.optimizer import window_tracks

    spec, geometry = instruction_spec(), airport()
    record = _recorded("ANC_09_aaaaaa_20260101T000000Z", start_s=T0_S - 16.0, rows=60, e0=-30_000.0)
    other = _recorded("JND_09_bbbbbb_20260101T000000Z", start_s=T0_S - 8.0, rows=60, e0=-40_000.0)
    names = (record.key, other.key)
    read = _optimizer_read(tmp_path / "0000", geometry, names, _replay(20.0, geometry)[0])
    landing = Landing(geometry, 0, HAND_MASS_KG, HAND_TYPE, np.column_stack((record.e_m, record.n_m,
                                                                             record.height_m))[:8],
                      CrossingWind(CALM, T0_S))
    for limit, rows, beyond, judged_as in ((40, 11, False, ("replay_ended", 10)), (5, 6, True, ("timeout", 5))):
        flyers = (Flyer(names[0], record, T0_S, limit, RUNWAY), Flyer(names[1], other, T0_S + 8.0, 40, RUNWAY))
        window = window_tracks(tmp_path, read, WindowFlight(_window(record, other, []), flyers, {0: RUNWAY}), spec)
        solved, failed = window.aircraft
        assert solved.flown and len(solved.positions) == rows and solved.extra["beyond_limit"] is beyond
        assert solved.positions[0] == pytest.approx([-30_000.0, 0.0, 900.0], abs=0.5)
        assert solved.extra["delay_s"] == 6.0 and not failed.flown and window.extra == {"window_wall_s": 12.5}
        judged = landing_judged(solved, flyers[0], landing, spec, NO_WIND)
        assert (judged.outcome, judged.end_row) == judged_as


def test_a_replay_needs_one_load_factor_a_sample():
    from evaluation.windows.optimizer import replay_of

    state = {"t": 0.0, "lat": 30.0, "lon": -90.0, "alt": 900.0, "V": 75.0, "psi": 0.0, "gamma": 0.0, "m": 6e4}
    samples, load = replay_of({"simulator_states": [state, {**state, "t": 0.5}]},
                              {"controls": [{"load_factor": 1.0}, {"load_factor": 1.1}]})
    assert samples.shape == (2, 8) and samples[1, 0] == 0.5 and load.tolist() == [1.0, 1.1]
    with pytest.raises(ValueError, match="controls"):
        replay_of({"simulator_states": [state]}, {"controls": []})


def test_a_moved_aircraft_is_found_under_the_name_the_optimizer_gives_it():
    """The optimizer names a moved aircraft by its landing time moved (window 20 of the augmented test read, 12 s):
    each commanded aircraft is found by its callsign, runway and icao24, exactly once."""
    from evaluation.windows.optimizer import read_names

    results = [{"eval_file": "FFT1371_29_a88737_20260520T210210Z_eval.json"},
               {"eval_file": "DAL3146_29_ab14d9_20260520T210327Z_eval.json"}]
    assert read_names(["DAL3146_29_ab14d9_20260520T210327Z", "FFT1371_29_a88737_20260520T210158Z"], results, 20) == \
        ["DAL3146_29_ab14d9_20260520T210327Z", "FFT1371_29_a88737_20260520T210210Z"]
    with pytest.raises(SystemExit, match="0 aircraft"):
        read_names(["UAL1493_29_aaf9ea_20260520T210709Z"], results, 20)
    twice = results + [{"eval_file": "FFT1371_29_a88737_20260520T210300Z_eval.json"}]
    with pytest.raises(SystemExit, match="2 aircraft"):
        read_names(["FFT1371_29_a88737_20260520T210158Z"], twice, 20)


# ── an aircraft not flown ───────────────────────────────────────────────────

def test_an_aircraft_not_flown_whose_record_ends_at_its_start_leaves_there():
    """A moved start's anchor (kind B) the method did not fly: its moved history ends at its start, so it leaves the
    scene there (the user, 2026-11-16): no_solution at row 0, its one row its start."""
    spec, geometry = instruction_spec(), airport()
    record = _recorded("anchor", start_s=T0_S - 16.0, rows=9, e0=-30_000.0)
    landing = Landing(geometry, 0, HAND_MASS_KG, HAND_TYPE, np.column_stack((record.e_m, record.n_m,
                                                                             record.height_m))[:8],
                      CrossingWind(CALM, T0_S))
    judged, track = recorded_judged(Flyer("anchor", record, T0_S, 40, RUNWAY), landing, spec)
    assert (judged.outcome, judged.end_row, judged.crossing) == ("no_solution", 0, None)
    assert track.shape == (1, 3) and track[0, 0] == pytest.approx(record.e_m[8])


def test_an_aircraft_not_flown_is_no_solution_on_its_record_and_answers_nothing(tmp_path):
    """A window whose anchor is flown (the optimizer's replay) and whose joined aircraft is not: the joined one is
    no_solution, not landed, though it flies its record 1 km behind the anchor in trail: it answers for nothing; the
    same rows flown answer."""
    from evaluation.windows.optimizer import window_tracks

    spec, geometry = instruction_spec(), airport()
    names = ("ANC_09_aaaaaa_20260101T000000Z", "JND_09_bbbbbb_20260101T000000Z")
    anchor = _recorded(names[0], start_s=T0_S - 16.0, rows=60, e0=-30_000.0 - 16 * 75.0, height=900.0)
    joined = _recorded(names[1], start_s=T0_S - 8.0, rows=60, e0=-31_600.0, height=800.0, category="M")
    flight = WindowFlight(_window(anchor, joined, []),
                          (Flyer(names[0], anchor, T0_S, 40, RUNWAY), Flyer(names[1], joined, T0_S + 8.0, 40, RUNWAY)),
                          {0: RUNWAY})
    wind = CrossingWind(CALM, T0_S)
    landings = [Landing(geometry, 0, HAND_MASS_KG, HAND_TYPE, np.column_stack((r.e_m, r.n_m, r.height_m))[s - 8: s],
                        wind) for r, s in ((anchor, 8), (joined, 8))]
    read = _optimizer_read(tmp_path / "0000", geometry, names, _replay(20.0, geometry)[0])
    given = window_tracks(tmp_path, read, flight, spec)
    separation = airport_separation(geometry)
    answering = Answering({geometry.code: separation}, {geometry.code: finals(geometry)}, ROW_S)
    line, tracks = judged_line(flight, landings, given, answering, separation, finals(geometry), spec, NO_WIND)
    solved, failed = line["aircraft"]
    assert solved["flown"] and solved["landing_outcome"] == "replay_ended" and len(tracks[0]) == 11
    assert solved["separation"]["other"] == names[1]      # the silent aircraft is still judged in its window
    assert solved["delay_s"] == 6.0 and line["window_wall_s"] == 12.5
    assert not failed["flown"] and failed["outcome"] == failed["landing_outcome"] == "no_solution"
    assert failed["separation"] is None and failed["crossing"] is None
    assert tracks[1][0] == pytest.approx([joined.e_m[8], 0.0, 800.0]) and len(tracks[1]) == 41
    found = window_losses(flight, tracks, [_Ended("timeout", 10), _Ended("timeout", 40)], answering, separation,
                          finals(geometry), ROW_S)
    assert found[1] is not None and found[1]["other"] == names[0]   # not silent, the same rows answer
    reordered = TrackWindow(0, given.aircraft[::-1])
    with pytest.raises(SystemExit, match="the tracks hold"):
        judged_line(flight, landings, reordered, answering, separation, finals(geometry), spec, NO_WIND)
    clashing = TrackWindow(0, (given.aircraft[0], AircraftTrack(names[1], False, extra={"outcome": "landed"})))
    with pytest.raises(SystemExit, match=r"fields \['outcome'\] are the judge's"):
        judged_line(flight, landings, clashing, answering, separation, finals(geometry), spec, NO_WIND)


def test_the_judge_rebuilds_the_windows_with_the_procedure_root_the_tracks_record(monkeypatch):
    """The finals and separation minima are the procedure root's the method built its windows with (recorded in its
    selection), not one of the judge's; a set changed since the read is refused."""
    import evaluation.windows.selection as selection_module
    from ts_transformer.repo_layout import REPO_ROOT

    seen = []

    def built(windows_dir, list_name, procedure_root, *, test):
        seen.append((procedure_root, test))
        return selection_module.Selection({"set": {"seed": 1, "split": "test"}}, None, "test", 4.0, None, [], [])

    monkeypatch.setattr(selection_module, "list_selection", built)
    record = {"windows": "outputs/w", "list": "real", "set": {"seed": 1, "split": "test"},
              "procedure_root": "data/procedures_x"}
    selection_module.selection_of(record)
    assert seen == [(REPO_ROOT / "data/procedures_x", True)]
    with pytest.raises(SystemExit, match="not the one the tracks were flown on"):
        selection_module.selection_of({**record, "set": {"seed": 2, "split": "test"}})
