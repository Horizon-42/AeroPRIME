"""The setting ``recorded_traffic`` in the scenes and windows (`traffic_windows.traffic_levels`; design
`docs/data_pipe/traffic_windows/recorded_traffic_kinds.md` S5): each level adds its kinds; a departure or ``other``
aircraft is recorded traffic with R none, G false, no landing, never over the threshold, never commanded, never the
anchor, never drawn by kinds A and D, and not moved by a compressed window."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from labeller.artefact import load_candidates
from labeller.artefact import load_signals_at
from labeller.recorded_traffic import RecordedTrack, load_recorded_traffic, write_recorded_traffic
from traffic_windows.kinds import inserted_window, next_ahead
from traffic_windows.multi import aligned
from traffic_windows.judge import scene_position_at
from traffic_windows.runways import airport_separation
from traffic_windows.scene import (
    CompressedScene, MovedScene, airport_scenes, commandable_windows, held_for, scenes_of,
)
from traffic_scene.judge_rules import IFR_ARRIVALS, IFR_DEPARTURES_V1, IFR_DEPARTURES_V2
from traffic_windows.traffic_levels import (
    ARRIVALS_ONLY, FIELD, JUDGE_BEFORE_THE_FIELD, RecordedTraffic, refuse_above_arrivals, set_traffic,
)
from ts_transformer.multi.timing import recorded_flights
from ts_transformer.tests.post_support import categories, scene_artefact, straight_in, train_noon
from ts_transformer.tests.support import PARALLEL_SPACING_M

DELTA = 4.0
DEPARTURE_KEY = "KXXX:DAL1_D09_abc123_20260601T120100Z"
OTHER_KEY = "KXXX:N1_X_def456_20260601T120000Z"


#: A departure in these scenes lifted off this long before its row 0 (its track starts in the air).
LIFTOFF_BEFORE_ROW0_S = 3.0


def _track(kind: str, key: str, start_s: float, rows: int, e0: float, height0: float, climb: float,
           n0: float = 0.0) -> RecordedTrack:
    row0 = train_noon(start_s)
    return RecordedTrack(kind=kind, key=key.partition(":")[2], airport="KXXX", runway="09" if kind == "departure" else None,
                         row0_utc=row0, liftoff_utc=train_noon(start_s - LIFTOFF_BEFORE_ROW0_S) if kind == "departure" else None,
                         day_time_utc=row0, e_m=e0 + 80.0 * np.arange(rows), n_m=np.full(rows, n0),
                         altitude_m=height0 + climb * np.arange(rows))


@pytest.fixture
def world(tmp_path):
    flights = {"train": [straight_in("KXXX:a", train_noon(0.0)), straight_in("KXXX:b", train_noon(120.0), runway="09L", offset_n=PARALLEL_SPACING_M),
                         straight_in("KXXX:far", train_noon(7_200.0))]}
    spec = scene_artefact(tmp_path / "art", flights, interval_s=DELTA)
    # a "departure" on the final of 09L ahead of b (were it an arrival, it would be the aircraft ahead of b; 09L is the
    # last candidate, which a runway index −1 would name), and
    # an overflight at 1,500 m
    tracks = [_track("departure", DEPARTURE_KEY, 200.0, 120, -15_000.0, 400.0, 0.0,
                     PARALLEL_SPACING_M),
              _track("other", OTHER_KEY, 0.0, 200, -12_000.0, 1_500.0, 0.0)]
    write_recorded_traffic(tmp_path / "recorded", tmp_path / "art", {"train": tracks}, {"instruction_artefact": "art"})
    return tmp_path / "art", spec, load_candidates(tmp_path / "art"), str(tmp_path / "recorded")


def _scene(world, level):
    directory, spec, geometries, recorded = world
    traffic = ARRIVALS_ONLY if level == "arrivals" else RecordedTraffic(level, recorded)
    scenes, signals = airport_scenes(directory, "train", spec, DELTA, geometries, categories, traffic)
    return scenes, dict(enumerate(signals))


def test_each_level_adds_its_kinds_after_the_arrivals(world):
    keys = {level: [f.key for f in _scene(world, level)[0]["KXXX"].flights] for level in ("arrivals", "departures", "all")}
    assert keys["arrivals"] == ["KXXX:a", "KXXX:b", "KXXX:far"]
    assert keys["departures"] == [*keys["arrivals"], DEPARTURE_KEY]
    assert keys["all"] == [*keys["arrivals"], DEPARTURE_KEY, OTHER_KEY]          # in the artefact's order


def test_a_held_scene_holds_the_flights_near_its_window_and_flies_it_as_the_whole_scene(world):
    """`held_for` (the case library's export, one window): the held scene of b holds a, b and the departure in the air
    near them, not ``far`` (two hours later) unless named; b's window sees at every step the aircraft that it sees in
    the whole scene, each at its place in the signals; a question outside the span, a compressed window and window A's
    drawing on it are refused by name."""
    directory, spec, geometries, recorded = world
    traffic = RecordedTraffic("departures", recorded)
    whole, signals = _scene(world, "departures")
    held = held_for(directory, "train", "KXXX:b")
    some = load_signals_at(directory, "train", held.places)
    scenes = scenes_of(some, directory, "train", spec, DELTA, geometries, categories, traffic, held)
    assert [f.key for f in scenes["KXXX"].flights] == ["KXXX:a", "KXXX:b", DEPARTURE_KEY]
    windows = commandable_windows(scenes, some, {})
    every = {w.signal_index: w for w in commandable_windows(whole, signals, {})}
    assert [w.commanded.key for w in windows] == ["KXXX:a", "KXXX:b"]
    b = windows[1]
    assert every[b.signal_index].commanded.key == "KXXX:b"
    for step in range(0, int((held.span_s[1] - b.step0_s) // DELTA)):
        assert b.others_at(step).keys == every[b.signal_index].others_at(step).keys
    with pytest.raises(ValueError, match="is asked who is in the air"):
        b.others_at(int((held.span_s[1] - b.step0_s) // DELTA) + 1)
    with pytest.raises(ValueError, match="held scene"):
        CompressedScene(scenes["KXXX"], b.first_step_s, 0.5)
    with pytest.raises(ValueError, match="held one"):
        inserted_window(b, np.random.default_rng(0), landing_shift_s=(-180.0, 180.0), apart_s=3_600.0)
    assert held_for(directory, "train", "KXXX:b", ("KXXX:far",)).places == held.places | {2}
    with pytest.raises(ValueError, match="not all airports"):
        load_recorded_traffic(recorded, directory, "train", geometries, ("KYYY",))


def test_a_held_scene_holds_a_departure_whose_ground_rows_begin_inside_its_span(world):
    """The span's edge (`held_for`, `load_recorded_traffic`'s ``span_s`` with the departures' lead): under a contract
    with a holding time, a departure that lifts off just after b's held span has its constructed ground rows inside it
    and is held; one that lifts off after the span and its lead is in the air nowhere in the span and is not read. At
    every step of the span's last minute b sees the aircraft that the whole scene shows it."""
    from traffic_windows.recorded import utc_s

    directory, spec, geometries, _ = world
    held = held_for(directory, "train", "KXXX:b")
    noon = utc_s(train_noon(0.0))
    after_s = held.span_s[1] - noon
    runway = next(c for c in geometries["KXXX"].candidates if c.ident == "09")
    ahead = np.array([np.sin(np.radians(runway.course_deg)), np.cos(np.radians(runway.course_deg))])

    def past(key, start_s, rows=60):              # a departure whose record begins past its threshold: grounded
        return replace(_track("departure", key, start_s, rows, 0.0, 120.0, 8.0),
                       e_m=runway.threshold_e_m + ahead[0] * (1000.0 + 80.0 * np.arange(rows)),
                       n_m=runway.threshold_n_m + ahead[1] * (1000.0 + 80.0 * np.arange(rows)))

    near, beyond = "KXXX:DAL2_D09_aaa111_20260601T140000Z", "KXXX:DAL3_D09_bbb222_20260601T150000Z"
    tracks = [past(near, after_s + 31.0 + LIFTOFF_BEFORE_ROW0_S),               # rows on the even UTC seconds
              past(beyond, after_s + 31.0 + 600.0 + 60.0 + LIFTOFF_BEFORE_ROW0_S)]
    write_recorded_traffic(directory.parent / "edge", directory, {"train": tracks}, {"instruction_artefact": "art"})
    traffic = RecordedTraffic("departures", str(directory.parent / "edge"), "ifr-departures-v3")
    whole = airport_scenes(directory, "train", spec, DELTA, geometries, categories, traffic)
    some = load_signals_at(directory, "train", held.places)
    scenes = scenes_of(some, directory, "train", spec, DELTA, geometries, categories, traffic, held)
    keys = [f.key for f in scenes["KXXX"].flights]
    assert near in keys and beyond not in keys
    assert scenes["KXXX"].flight(near).start_s < held.span_s[1] < scenes["KXXX"].flight(near).liftoff_s
    assert whole[0]["KXXX"].flight(beyond).start_s > held.span_s[1]
    b = commandable_windows(scenes, some, {})[1]
    every = commandable_windows(whole[0], dict(enumerate(whole[1])), {})[1]
    last = int((held.span_s[1] - b.step0_s) // DELTA)
    for step in range(last - 15, last + 1):
        assert b.others_at(step).keys == every.others_at(step).keys
    assert near in b.others_at(last).keys


def test_a_departure_has_no_runway_no_landing_and_never_crosses_a_threshold(world):
    scene = _scene(world, "all")[0]["KXXX"]
    departure = scene.flight(DEPARTURE_KEY)
    assert departure.kind == "departure" and not departure.arrival and np.isnan(departure.landing_s)
    assert departure.category is None and not departure.go_around.any()
    for row in (0, 1, len(departure.e_m) - 1):
        aircraft = departure.at_step(departure.start_s + row * departure.step_s, DELTA)
        assert aircraft.runway_index == -1 and not aircraft.go_around and not aircraft.last_step
    window = commandable_windows({"KXXX": scene}, _scene(world, "all")[1], {})[1]       # b's, the departure in the air
    others = window.others_at(int(round((departure.start_s + 8.0 - window.step0_s) / DELTA)))
    assert DEPARTURE_KEY in others.keys and OTHER_KEY in others.keys
    assert others.runway_index[others.keys.index(DEPARTURE_KEY)] == -1


def test_a_departure_carries_its_runway_and_time_since_lift_off_to_the_separation_judge(world):
    """S9: at each step a departure brings its departure runway and the time since its lift-off (3 s before its row 0)
    (and its known track) to the judge's `Traffic`; an arrival or ``other`` aircraft brings neither."""
    from traffic_windows.judge import traffic
    from ts_transformer.tests.post_support import finals

    directory, spec, geometries, _ = world
    scene = _scene(world, "all")[0]["KXXX"]
    departure = scene.flight(DEPARTURE_KEY)
    assert departure.departure_runway == "09" and scene.flight(OTHER_KEY).departure_runway is None
    window = commandable_windows({"KXXX": scene}, _scene(world, "all")[1], {})[1]
    step = int(round((departure.start_s + 8.0 - window.step0_s) / DELTA))
    others = window.others_at(step)
    k, other = others.keys.index(DEPARTURE_KEY), others.keys.index(OTHER_KEY)
    assert others.departure_runway[k] == "09" and others.since_liftoff_s[k] == pytest.approx(8.0 + LIFTOFF_BEFORE_ROW0_S)
    assert others.departure_runway[other] is None and np.isnan(others.since_liftoff_s[other])
    geometry = geometries["KXXX"]
    judged = traffic(others, geometry, airport_separation(geometry), finals(geometry), spec.step_s,
                     time_s=window.step_s(step), position_at=scene_position_at(window.scene, window.commanded_all))
    assert judged.departure_runway[k] == "09" and judged.since_liftoff_s[k] == pytest.approx(8.0 + LIFTOFF_BEFORE_ROW0_S)
    assert judged.runway[k] is None and judged.track_deg[k] == pytest.approx(90.0)
    # v4: its first turn (a straight track east: 90 deg either way) from its record to the judge; none for the others
    assert departure.departure_turn_deg == pytest.approx((90.0, 90.0))
    assert others.departure_turn_deg[k] == pytest.approx([90.0, 90.0])
    assert others.take([k]).departure_turn_deg[0] == pytest.approx([90.0, 90.0])
    assert judged.departure_turn_deg[k] == pytest.approx([90.0, 90.0])
    assert np.isnan(others.departure_turn_deg[other]).all() and np.isnan(judged.departure_turn_deg[other]).all()
    # S11: the airport's candidate runways, each at its threshold, course and length
    assert set(judged.runway_lines) == {c.ident for c in geometry.candidates}
    first = geometry.candidates[0]
    line = judged.runway_lines[first.ident]
    assert (line.e_m, line.n_m, line.course_deg, line.length_m) == (first.threshold_e_m, first.threshold_n_m,
                                                                    first.course_deg, first.length_m)


def test_a_departure_is_never_commanded_ahead_or_inserted(world):
    by_level = {}
    for level in ("arrivals", "all"):
        scenes, signals = _scene(world, level)
        windows = commandable_windows(scenes, signals, {})
        assert [w.commanded.key for w in windows] == ["KXXX:a", "KXXX:b", "KXXX:far"]      # never the anchor
        separation = airport_separation(scenes["KXXX"].geometry)
        b = windows[1]
        ahead = [next_ahead(b, separation, b.step_s(step)) for step in range(0, 30)]
        joined, counted = aligned(windows[0], 600.0, {w.commanded.key: k for k, w in enumerate(windows)})
        drawn = {inserted_window(windows[0], np.random.default_rng(seed), landing_shift_s=(-180.0, 180.0),
                                 apart_s=3_600.0).moved[0][0] for seed in range(20)}
        last_s = b.commanded.landing_s + 600.0
        by_level[level] = (ahead, [j.record.key for j in joined.joined], counted, drawn,
                           [f.key for f in recorded_flights(b, last_s)])
    assert by_level["all"] == by_level["arrivals"]
    assert all(key.startswith("KXXX:far") for key in by_level["all"][3])               # A draws an arrival only


def test_the_aircraft_ahead_is_never_a_departure_even_where_one_is_ahead(world):
    scenes, signals = _scene(world, "departures")
    scene = scenes["KXXX"]
    departure = scene.flight(DEPARTURE_KEY)
    # the same track as an arrival on 09 is the aircraft ahead of b at some step: as a departure it never is
    landing = replace(departure, kind="arrival", runway_index=1, runway_said=np.ones_like(departure.runway_said))
    as_arrival = scene.with_flights([landing if f.key == DEPARTURE_KEY else f for f in scene.flights])
    separation = airport_separation(scene.geometry)
    steps = range(0, 60)
    b = commandable_windows(scenes, signals, {})[1]
    b_arrival = replace(b, scene=as_arrival)
    assert DEPARTURE_KEY in {next_ahead(b_arrival, separation, b.step_s(step)) for step in steps}
    assert DEPARTURE_KEY not in {next_ahead(b, separation, b.step_s(step)) for step in steps}


def test_a_scene_carries_its_settings_judge_and_a_moved_or_compressed_one_its_bases(world):
    """The contract travels (judge_rules.md §3): the setting's judge is every scene's, an augmented scene's its base's."""
    directory, spec, geometries, recorded = world
    assert _scene(world, "arrivals")[0]["KXXX"].judge is IFR_ARRIVALS
    assert _scene(world, "all")[0]["KXXX"].judge is IFR_DEPARTURES_V1
    scenes, _ = airport_scenes(directory, "train", spec, DELTA, geometries, categories,
                               RecordedTraffic("departures", recorded, "ifr-departures-v2"))
    scene = scenes["KXXX"]
    assert scene.judge is IFR_DEPARTURES_V2
    assert CompressedScene(scene, scene.flight("KXXX:far").first_step_s, 0.5).judge is IFR_DEPARTURES_V2
    assert MovedScene(scene).judge is IFR_DEPARTURES_V2


def test_a_compressed_window_moves_the_arrivals_only(world):
    scene = _scene(world, "all")[0]["KXXX"]
    anchor = scene.flight("KXXX:far").first_step_s
    compressed = CompressedScene(scene, anchor, 0.5)
    assert compressed.flight("KXXX:a").start_s != scene.flight("KXXX:a").start_s
    for key in (DEPARTURE_KEY, OTHER_KEY):
        assert compressed.flight(key).start_s == scene.flight(key).start_s


def test_the_setting_reads_strictly_and_a_set_without_it_is_arrivals():
    """The judge (judge_rules.md §3): none at arrivals; above, a contract's name, by default S10's, which a record
    written before the field reads as."""
    assert RecordedTraffic.of({"level": "departures", "artefact": "x"}) == RecordedTraffic("departures", "x")
    assert RecordedTraffic("departures", "x").judge == "ifr-departures-v1" == JUDGE_BEFORE_THE_FIELD
    assert RecordedTraffic("all", "x", "ifr-departures-v2").contract is IFR_DEPARTURES_V2
    assert RecordedTraffic("all", "x", "ifr-departures-v3").contract.name == "ifr-departures-v3"
    assert ARRIVALS_ONLY.contract is IFR_ARRIVALS and ARRIVALS_ONLY.record() == {"level": "arrivals", "artefact": None,
                                                                                  "judge": None}
    assert RecordedTraffic.of(RecordedTraffic("all", "x", "ifr-departures-v2").record()).judge == "ifr-departures-v2"
    with pytest.raises(ValueError, match="names no judge"):
        RecordedTraffic("arrivals", None, "ifr-departures-v1")
    for wrong in ("ifr-departures-v9", "ifr-arrivals"):
        with pytest.raises(ValueError, match="the judge is one of"):
            RecordedTraffic("all", "x", wrong)
    with pytest.raises(ValueError, match="the keys"):
        RecordedTraffic.of({"level": "all", "artefact": "x", "judge": "ifr-departures-v1", "other": 1})
    with pytest.raises(ValueError, match="none of"):
        RecordedTraffic("landings", "x")
    with pytest.raises(ValueError, match="above 'arrivals' and only there"):
        RecordedTraffic("all")
    with pytest.raises(ValueError, match="above 'arrivals' and only there"):
        RecordedTraffic("arrivals", "x")
    with pytest.raises(ValueError, match="the keys"):
        RecordedTraffic.of({"level": "all"})
    assert set_traffic({"split": "val"}) == ARRIVALS_ONLY
    assert set_traffic({FIELD: {"level": "all", "artefact": "x"}}) == RecordedTraffic("all", "x")
    refuse_above_arrivals(ARRIVALS_ONLY, "a reader")
    with pytest.raises(SystemExit, match="the optimizer replays recorded arrivals only"):
        refuse_above_arrivals(RecordedTraffic("departures", "x"), "the optimizer")


def test_a_recorded_traffic_artefact_of_another_instruction_artefact_is_refused(world, tmp_path):
    directory, spec, geometries, recorded = world
    other = tmp_path / "other_art"
    scene_artefact(other, {"train": [straight_in("KXXX:z", train_noon(0.0))]}, interval_s=DELTA)
    with pytest.raises(ValueError, match="another instruction artefact"):
        airport_scenes(other, "train", spec, DELTA, load_candidates(other), categories,
                       RecordedTraffic("departures", recorded))


# ---- the census of the kinds (S6, `experiments.recorded_traffic_census`)
def _census_context(geometry):
    from types import SimpleNamespace
    from ts_transformer.tests.post_support import finals
    return SimpleNamespace(separations={geometry.code: airport_separation(geometry)},
                           finals={geometry.code: finals(geometry)},
                           words=SimpleNamespace(spec=SimpleNamespace(step_s=2.0)), recorded_losses="by_rules")


def test_the_runway_rule_reads_one_strip_either_end_and_the_pair_kinds_in_order():
    from ts_transformer.experiments.recorded_traffic_census import pair_kind, same_strip
    assert same_strip("17L", "17L") and same_strip("17L", "35R") and same_strip("36", "18") and same_strip("02", "20")
    assert not same_strip("17L", "17R") and not same_strip("17L", "35L") and not same_strip("09", "09L")
    assert [pair_kind(a, b) for a, b in (("other", "arrival"), ("departure", "arrival"), ("other", "departure"))] == \
        ["arr-other", "arr-dep", "dep-other"]


@pytest.mark.parametrize("runway, allowed", [("09L", True), ("27R", True), ("09", False), ("09R", False)])
def test_the_census_counts_a_departure_loss_by_kind_and_allows_it_on_the_arrivals_strip_only(world, runway, allowed):
    from ts_transformer.experiments.recorded_traffic_census import Kinds, model_census, records_census
    from traffic_windows.answering import on_records
    kinds = Kinds({DEPARTURE_KEY: ("departure", runway), OTHER_KEY: ("other", None)})
    by_level = {}
    for level in ("arrivals", "all"):
        scenes, signals = _scene(world, level)
        b = commandable_windows(scenes, signals, {})[1]          # b on 09L, the departure on its final ahead of it
        context = _census_context(scenes["KXXX"].geometry)
        by_level[level] = records_census(b, kinds, context), model_census(b, on_records(b), kinds, context)
    records, model = by_level["all"]
    assert records["arr-dep"]["losses"] > 0 and records["arr-dep"]["pairs"] == 1
    assert records["arr-dep"]["allowed"] == (records["arr-dep"]["losses"] if allowed else 0)
    assert records["arr-dep"]["pairs_allowed"] == int(allowed)
    assert all(records[kind]["losses"] == 0 for kind in ("arr-arr", "arr-other", "dep-dep", "dep-other", "other-other"))
    # on the records every loss of b is the records' own: excused, b (member 0) its commanded aircraft
    assert model["departure/excused"]["losses"] == records["arr-dep"]["losses"]
    assert model["departure/excused"]["aircraft"] == [0] and model["departure/charged"]["losses"] == 0
    assert model["departure/excused"]["allowed"] == records["arr-dep"]["allowed"]
    records, model = by_level["arrivals"]                       # no departure in the scene: nothing of the new kinds
    assert all(cell["losses"] == 0 for cell in records.values()) and all(c["losses"] == 0 for c in model.values())


def test_a_landed_commanded_aircraft_is_a_recorded_arrival_partner_and_a_records_kept_loss_is_charged(monkeypatch):
    """(b)'s bookkeeping on one judged step: commanded A landed (over its threshold), commanded B behind it, a departure
    D: B's loss with A is one with a recorded arrival (as `classify` reads it), B's loss with D (records kept) is
    charged; A takes none."""
    from types import SimpleNamespace
    from ts_transformer.experiments import recorded_traffic_census as census
    from ts_transformer.multi.census import JudgedStep, StepLoss
    loss = lambda i, j: SimpleNamespace(i=i, j=j, kind="radar_or_vertical", responsible=(j,))  # noqa: E731
    from traffic_windows.recorded import Aircraft, AircraftAt
    aircraft = AircraftAt.of([Aircraft(key, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), True, runway, None, over, False)
                              for key, runway, over in (("A", 0, True), ("B", 1, False), (DEPARTURE_KEY, -1, False))])
    judged = JudgedStep(5, aircraft, 2, (StepLoss("recorded_only", ("A", "B"), loss(0, 1)),
                                         StepLoss("recorded_only", ("B", DEPARTURE_KEY), loss(1, 2))))
    monkeypatch.setattr(census, "judged_steps", lambda *a: [judged])
    monkeypatch.setattr(census, "settled_losses",
                        lambda window, j, records, *a: list(zip(j.losses, ("recorded_only", "records_kept"))))
    geometry = SimpleNamespace(code="KXXX", candidates=(SimpleNamespace(ident="09"), SimpleNamespace(ident="09L")))
    window = SimpleNamespace(scene=SimpleNamespace(geometry=geometry),
                             commanded_all=(SimpleNamespace(key="A"), SimpleNamespace(key="B")))
    context = SimpleNamespace(separations={"KXXX": None}, finals={"KXXX": None},
                              words=SimpleNamespace(spec=SimpleNamespace(step_s=2.0)), recorded_losses="by_rules")
    out = census.model_census(window, SimpleNamespace(records=False),
                              census.Kinds({DEPARTURE_KEY: ("departure", "27R")}), context)
    assert out["arrival/excused"] == {"losses": 1, "allowed": 0, "aircraft": [1]}
    assert out["departure/charged"] == {"losses": 1, "allowed": 1, "aircraft": [1]}   # 27R: 09L's strip
    assert all(out[name]["losses"] == 0 for name in out if name not in ("arrival/excused", "departure/charged"))
    # under the setting recorded_losses "commanded" the loop charges the recorded_only loss: so does the census
    charged = census.model_census(window, SimpleNamespace(records=False),
                                  census.Kinds({DEPARTURE_KEY: ("departure", "27R")}),
                                  SimpleNamespace(**{**vars(context), "recorded_losses": "commanded"}))
    assert charged["arrival/charged"] == out["arrival/excused"] and charged["arrival/excused"]["losses"] == 0


def test_stage_c_reads_a_windows_loss_by_its_partners_kind_and_whether_the_records_lose_it_too(world):
    """Stage C's (b): window b's loss with the departure at a step where the records lose the same pair is
    ``records_too``; at a step where they do not, ``model_only``; a window without a loss counts nothing."""
    from types import SimpleNamespace
    from ts_transformer.experiments.recorded_traffic_census import Kinds, stage_c_census
    from traffic_windows.answering import judged_step, on_records
    kinds = Kinds({DEPARTURE_KEY: ("departure", "09L"), OTHER_KEY: ("other", None)})
    scenes, signals = _scene(world, "all")
    b = commandable_windows(scenes, signals, {})[1]
    context = _census_context(scenes["KXXX"].geometry)
    positions, step_s = on_records(b), context.words.spec.step_s

    def lost(step):
        judged = judged_step(b, positions, step, context.separations["KXXX"], context.finals["KXXX"], step_s)
        return judged is not None and any(DEPARTURE_KEY in (judged[0].keys[x.i], judged[0].keys[x.j]) for x in judged[2])

    steps = range(int(round((positions.end_s - b.step0_s) / b.scene.interval_s)) + 1)
    on, off = next(s for s in steps if lost(s)), next(s for s in steps if not lost(s))
    end = lambda step: SimpleNamespace(loss=object(), loss_step=step, other=DEPARTURE_KEY)     # noqa: E731
    for step, name in ((on, "departure/records_too"), (off, "departure/model_only")):
        out = stage_c_census(b, end(step), kinds, context)
        assert out[name] == {"losses": 1} and sum(c["losses"] for c in out.values()) == 1
    assert all(c["losses"] == 0 for c in stage_c_census(b, SimpleNamespace(loss=None), kinds, context).values())


def test_under_v3_a_departure_holds_beside_its_threshold_rolls_and_lifts_off_before_its_record(world):
    """Recorded-traffic design S12 (the user 2026-11-24): with the contract's holding time a departure's rows begin
    that long before its roll start (`DEPARTURE_ROLL_S` before its lift-off), on its record's grid: at its holding point
    (`HOLDING_OFFSET_M` right of its runway's threshold, at the threshold's elevation), then rolling from the threshold
    along the centreline, uniformly accelerated, to its lift-off point (its row 0's place along the course less its speed
    there times the seconds it was airborne before row 0), then straight to its row 0; its record's rows unchanged.
    Without a holding time, or a record beginning before the threshold, its record's rows alone; a runway that is no
    runway end of the airport is refused by name."""
    from traffic_scene.judge_rules import DEPARTURE_HOLDING_S
    from traffic_scene.separation import DEPARTURE_ROLL_S
    from traffic_windows.recorded import HOLDING_OFFSET_M, traffic_track, utc_s

    geometry = world[2]["KXXX"]
    runway = next(c for c in geometry.candidates if c.ident == "09")
    ahead = np.array([np.sin(np.radians(runway.course_deg)), np.cos(np.radians(runway.course_deg))])
    right = np.array([ahead[1], -ahead[0]])
    threshold = np.array([runway.threshold_e_m, runway.threshold_n_m])
    rows = 20
    track = replace(_track("departure", DEPARTURE_KEY, 200.0, rows, 0.0, 120.0, 8.0),
                    e_m=threshold[0] + ahead[0] * (1000.0 + 80.0 * np.arange(rows)),
                    n_m=threshold[1] + ahead[1] * (1000.0 + 80.0 * np.arange(rows)))
    row0, liftoff = utc_s(track.row0_utc), utc_s(track.liftoff_utc)
    plain = traffic_track(track, 2.0, geometry, None)
    assert plain.start_s == row0 and len(plain.e_m) == rows
    flight = traffic_track(track, 2.0, geometry, DEPARTURE_HOLDING_S)
    roll_start = liftoff - DEPARTURE_ROLL_S
    assert flight.start_s <= roll_start - DEPARTURE_HOLDING_S < flight.start_s + 2.0
    assert (row0 - flight.start_s) % 2.0 == 0.0 and flight.liftoff_s == liftoff and flight.first_step_s == flight.start_s
    built = len(flight.e_m) - rows
    np.testing.assert_array_equal(flight.e_m[built:], track.e_m)
    np.testing.assert_array_equal(flight.height_m[built:], track.altitude_m)
    times = flight.start_s + 2.0 * np.arange(built)
    where = np.stack((flight.e_m[:built], flight.n_m[:built]), axis=1)
    holding = times < roll_start
    np.testing.assert_allclose(where[holding], np.broadcast_to(threshold + HOLDING_OFFSET_M * right, where[holding].shape),
                               atol=1e-6)
    assert np.all(flight.height_m[:built][times <= liftoff] == runway.elevation_m)
    rolling = ~holding & (times <= liftoff)
    lifted_m = 1000.0 - 80.0 / 2.0 * (row0 - liftoff)                # 80 m a 2 s row: 40 m/s
    along = (where[rolling] - threshold) @ ahead
    np.testing.assert_allclose(along, lifted_m * ((times[rolling] - roll_start) / DEPARTURE_ROLL_S) ** 2, atol=1e-6)
    np.testing.assert_allclose((where[rolling] - threshold) @ right, 0.0, atol=1e-6)
    flying = times > liftoff
    assert flying.any() and np.all(flight.height_m[:built][flying] > runway.elevation_m)
    assert np.all((where[flying] - threshold) @ ahead > lifted_m)
    aircraft = flight.at_step(times[0], DELTA)
    assert aircraft.since_liftoff_s == pytest.approx(times[0] - liftoff) and aircraft.departure_runway == "09"
    # a record beginning before its runway's threshold: its rows alone (the scene's builder counts it)
    before = replace(track, e_m=track.e_m - ahead[0] * 3000.0, n_m=track.n_m - ahead[1] * 3000.0)
    assert traffic_track(before, 2.0, geometry, DEPARTURE_HOLDING_S).start_s == row0
    with pytest.raises(ValueError, match="none of KXXX's runway ends"):
        traffic_track(replace(track, runway="27X"), 2.0, geometry, DEPARTURE_HOLDING_S)


def test_a_departure_s_first_turn_is_read_from_its_rows_with_or_without_its_ground_rows(world):
    """v4 (the user 2026-11-25): a departure's first turn (`separation.departure_turn`) is read from the rows the scene
    replays — its record's alone, or with its constructed ground rows — and carried to its `Aircraft`; a departure
    turning right 3 deg a row after lift-off turns right, not left."""
    from traffic_scene.judge_rules import DEPARTURE_HOLDING_S
    from traffic_scene.separation import departure_turn
    from traffic_windows.recorded import AircraftAt, traffic_track

    geometry = world[2]["KXXX"]
    runway = next(c for c in geometry.candidates if c.ident == "09")
    course = runway.course_deg + 3.0 * np.minimum(np.arange(30), 15)          # turning right 3 deg a row, 15 rows
    steps = 80.0 * np.stack((np.sin(np.radians(course)), np.cos(np.radians(course))), axis=1)
    where = np.array([runway.threshold_e_m, runway.threshold_n_m]) + 1000.0 * steps[0] / 80.0 + np.cumsum(steps, axis=0)
    track = replace(_track("departure", DEPARTURE_KEY, 200.0, 30, 0.0, 120.0, 8.0), e_m=where[:, 0], n_m=where[:, 1])
    for holding_s in (None, DEPARTURE_HOLDING_S):
        flight = traffic_track(track, 2.0, geometry, holding_s)
        expected = departure_turn(flight.e_m, flight.n_m, flight.start_s, 2.0, flight.liftoff_s)
        assert flight.departure_turn_deg == pytest.approx(expected)
        low, high = flight.departure_turn_deg
        assert (high - runway.course_deg) % 360.0 > 20.0 and abs((low - runway.course_deg + 180.0) % 360.0 - 180.0) < 5.0
        aircraft = flight.at_step(flight.start_s + 40.0, DELTA)
        assert AircraftAt.of([aircraft]).departure_turn_deg[0] == pytest.approx(expected)


def test_under_v3_the_scene_holds_a_departure_from_its_entry_and_no_release_is_read_before_its_roll(world, tmp_path,
                                                                                                   capsys):
    """A v3 scene (`scenes_of` with the contract's holding time and the airport's geometry) holds a departure whose
    record begins past its threshold from its constructed row 0, `DEPARTURE_HOLDING_S` before its roll start, and one
    beginning before the threshold from its record's row 0 (counted and printed); a v2 scene holds both from their
    records. The judge's release (`traffic_windows.judge.releases`) is read only from the roll start on (before it, its
    roll start is still to come: NaN)."""
    from traffic_scene.judge_rules import DEPARTURE_HOLDING_S, IFR_DEPARTURES_V3
    from traffic_windows.judge import releases
    from traffic_windows.recorded import utc_s
    from traffic_scene.separation import DEPARTURE_ROLL_S

    directory, spec, geometries, recorded = world
    geometry = geometries["KXXX"]
    runway = next(c for c in geometry.candidates if c.ident == "09")
    ahead = np.array([np.sin(np.radians(runway.course_deg)), np.cos(np.radians(runway.course_deg))])
    rows, past_key = 20, "KXXX:SWA2_D09_aaa111_20260601T120300Z"
    past = replace(_track("departure", past_key, 300.0, rows, 0.0, 120.0, 8.0),
                   e_m=runway.threshold_e_m + ahead[0] * (1000.0 + 80.0 * np.arange(rows)),
                   n_m=runway.threshold_n_m + ahead[1] * (1000.0 + 80.0 * np.arange(rows)))
    before = _track("departure", DEPARTURE_KEY, 200.0, 120, -15_000.0, 400.0, 0.0, PARALLEL_SPACING_M)
    write_recorded_traffic(tmp_path / "recorded_v3", directory, {"train": [before, past]}, {"instruction_artefact": "art"})

    def scene_of(judge):
        traffic = RecordedTraffic("departures", str(tmp_path / "recorded_v3"), judge)
        return airport_scenes(directory, "train", spec, DELTA, geometries, categories, traffic)[0]["KXXX"]
    capsys.readouterr()
    v2, scene = scene_of("ifr-departures-v2"), scene_of("ifr-departures-v3")
    assert "train: 1 of 2 departures begin before their runway's threshold" in capsys.readouterr().out
    assert scene.judge is IFR_DEPARTURES_V3
    roll_start = utc_s(past.liftoff_utc) - DEPARTURE_ROLL_S
    assert v2.flight(past_key).start_s == utc_s(past.row0_utc)
    assert roll_start - DEPARTURE_HOLDING_S - 2.0 < scene.flight(past_key).start_s <= roll_start - DEPARTURE_HOLDING_S
    assert scene.flight(DEPARTURE_KEY).start_s == v2.flight(DEPARTURE_KEY).start_s     # begins before the threshold
    departure = scene.flight(past_key)
    from traffic_windows.recorded import AircraftAt

    arrival = scene.flight("KXXX:a")
    t = arrival.first_step_s + 40.0
    own = arrival.at_step(t, DELTA)._replace(runway_index=0)
    asked = []

    def position_at(key, time_s):
        asked.append(time_s)
        return own.at[:2]

    for since, wanted in ((-DEPARTURE_ROLL_S - 2.0, []), (-10.0, [t + 10.0 - DEPARTURE_ROLL_S])):
        asked.clear()
        pair = AircraftAt.of([own, departure.at_step(departure.start_s, DELTA)._replace(since_liftoff_s=since)])
        out = releases(pair, geometry, airport_separation(geometry), t, position_at)
        assert asked == pytest.approx(wanted) and np.isfinite(out[1, 0]) == bool(wanted)
