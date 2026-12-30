"""The fixtures the test files share (review §4.6, T4-24).

Until 2026-09-10 nine files carried a byte-identical fake data provenance and two the same terminal
assessment context (the control dynamics context is archived with the one-tier config, 2026-11-06:
the thesis repository). `tests/` is a
namespace package under `ts_transformer`, so a test imports these as
``from ts_transformer.tests.support import …``.
"""

from __future__ import annotations

import math

import pytest

import numpy as np

from vocabulary.words import ALTITUDE, COLUMNS, NUMBERED, UNCHANGED
from judge.thresholds import AssessmentContext
from geokit import WGS84_A, WGS84_E2
from flight_series.data_provenance import ARRIVAL_DATA_PROVENANCE_SCHEMA

AIRPORT, RUNWAY = "KRDU", "05L"


def fake_data_provenance(*airports: str) -> dict:
    """The arrival-data provenance a training fixture stamps: one manifest per airport
    (KRDU when none is named), with a placeholder digest and no source records."""
    return {
        "schema_version": ARRIVAL_DATA_PROVENANCE_SCHEMA,
        "manifests": [
            {"airport": airport, "arrival_manifest_sha256": "a" * 64, "source_records": []}
            for airport in (airports or (AIRPORT,))
        ],
    }


def terminal_contexts() -> dict[tuple[str, str], AssessmentContext]:
    """The one terminal assessment context the synthetic KRDU 05L fixtures are graded under.

    The synthetic fixtures build their approaches on the harvest's threshold
    (flight_scenarios.runway_target.find_threshold: the CIFP's), so the context's threshold,
    course and elevations are that threshold's; its TCH and widths are pinned.
    """
    from flight_scenarios.runway_target import find_threshold

    threshold = find_threshold(AIRPORT, RUNWAY)
    return {(AIRPORT, RUNWAY): AssessmentContext(
        benchmark="lpv", airport=AIRPORT, runway=RUNWAY,
        threshold_lat=threshold.lat, threshold_lon=threshold.lon,
        runway_course_deg=threshold.course_deg, runway_width_m=45.72,
        runway_source="faa_cifp_runway_record", runway_source_cycle="2026-08-06",
        procedure_source="faa_cifp_path_point", procedure_source_cycle="2026-08-06",
        threshold_elevation_hae_m=threshold.elevation_hae_m,
        threshold_elevation_msl_m=threshold.elevation_msl_m,
        threshold_crossing_height_m=15.0, lpv_course_width_m=106.75,
    )}


def no_terrain(geometry):
    """``geometry`` with a terrain grid that holds no terrain (every cell −inf): a test airport has no terrain, and the
    executor, the judge and procedure mask rule 15 read the grid of every airport (`AirportGeometry.terrain`)."""
    from vocabulary.terrain import TerrainGrid

    none = np.full((1, 1), -np.inf)
    return geometry.with_terrain(TerrainGrid(geometry.code, geometry.frame.lat0, geometry.frame.lon0, 0.0, 0.0, none,
                                             none.copy()))


#: `labeller.artefact.airport_terrain` itself, kept on import, before any copy of `test_airports_have_no_terrain` (each
#: conftest that imports it registers one) stands in for it: the test of the loading path puts it back
from labeller import artefact as _artefact  # noqa: E402

LIVE_AIRPORT_TERRAIN = _artefact.airport_terrain


from vocabulary.masks.contracts import APPROACH_V9 as _V9, Group as _Group, MaskContract as _Contract  # noqa: E402
from vocabulary.masks.contracts import Rule as _Rule, rules_of as _rules_of  # noqa: E402


def _variant(name, drop=(), add=()):
    return _Contract(name, tuple(sorted((set(_V9.rules) - set(drop)) | set(add))))


#: The variants of approach-v9 the tests of stages C and D speak under (stage C and D name their own when they are
#: built, `vocabulary.masks.contracts` APPROACH_V9): without the separation mask; without the speed ceiling; every
#: procedure rule but the go-around group, no separation; with the forced go-around (rule 103) or its mixed form (105).
#: `test_contracts_are_named` registers them for a test.
V9_NO_SEPARATION = _variant("test-v9-no-separation", drop=(_Rule.SEPARATION,))
V9_NO_CEILING = _variant("test-v9-no-ceiling", drop=(_Rule.SPEED_CEILING,))
V9_FULL_NO_GO_AROUND_NO_SEPARATION = _Contract(
    "test-v9-full-no-go-around-no-separation",
    _rules_of(_Group.FINAL, _Rule.LPV_CONE, _Group.LEGS, _Group.GENERAL, _Rule.SPEED_CEILING))
V9_FORCED_GO_AROUND = _variant("test-v9-forced-go-around", add=(_Rule.FORCED_GO_AROUND,))
V9_FORCED_GO_AROUND_NO_SEPARATION = _variant("test-v9-forced-go-around-no-separation", drop=(_Rule.SEPARATION,),
                                             add=(_Rule.FORCED_GO_AROUND,))
V9_FORCED_MIXED_NO_SEPARATION = _variant("test-v9-forced-mixed-no-separation", drop=(_Rule.SEPARATION,),
                                         add=(_Rule.FORCED_GO_AROUND_MIXED,))
TEST_CONTRACTS = (V9_NO_SEPARATION, V9_NO_CEILING, V9_FULL_NO_GO_AROUND_NO_SEPARATION, V9_FORCED_GO_AROUND,
                  V9_FORCED_GO_AROUND_NO_SEPARATION, V9_FORCED_MIXED_NO_SEPARATION)


@pytest.fixture(autouse=True)
def test_contracts_are_named(monkeypatch):
    """Every test reads the test contracts (`TEST_CONTRACTS`) back by name, as a record names them
    (`contracts.CONTRACTS`); imported by the conftest."""
    from vocabulary.masks import contracts

    for c in TEST_CONTRACTS:
        monkeypatch.setitem(contracts.CONTRACTS, c.name, c)


@pytest.fixture(autouse=True, scope="session")
def test_airports_have_no_terrain():
    """A test never reads the live airport data's terrain grids (`labeller.artefact.load_candidates` hangs one on
    every airport): an artefact a test writes holds test airports, which have no terrain (`no_terrain`). Imported by
    the conftests of the test directories that open such artefacts; a test of the grid itself passes its own."""
    from labeller import artefact

    with pytest.MonkeyPatch.context() as patch:     # the session's: module fixtures write artefacts before a test's
        patch.setattr(artefact, "airport_terrain", lambda geometry, root: no_terrain(geometry))
        yield


@pytest.fixture(autouse=True, scope="session")
def test_airports_have_synthetic_finals():
    """A test airport has no published procedure: the closed loop's speed ceiling (THE SPEED BOUNDS) reads its
    candidates' synthetic finals (`post_support.finals`, the FAF 9 km out) instead of `labeller.procedure.airport_finals`.
    Imported by every conftest that imports `test_airports_have_no_terrain` (ts, backend, evaluation); a test of live
    data puts the reader back."""
    from ts_transformer.autopilot import closed_loop
    from ts_transformer.tests.post_support import finals

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(closed_loop, "airport_finals", finals)
        yield


#: The live airports' finals, for a test of live data (`test_formal_conformance`).
from labeller.procedure import airport_finals as LIVE_AIRPORT_FINALS  # noqa: E402


def raised_airport(geometry, elevation_m: float):
    """``geometry`` with the airport elevation E at ``elevation_m`` and every threshold raised by as much: the same
    airport, higher (D58)."""
    from vocabulary.airport import AirportGeometry

    data = geometry.to_dict()
    rise = elevation_m - data["reference"]["elevation_m"]
    data["reference"]["elevation_m"] = elevation_m
    data["candidates"] = [{**c, "elevation_m": c["elevation_m"] + rise} for c in data["candidates"]]
    return AirportGeometry.from_dict(with_evaluation(data)).with_terrain(geometry.require_terrain())


#: The test airports' runways' published TCH, glidepath and decision altitude (the fleet's DAs above the threshold run
#: 61–129 m) and missed approach altitude M (MSL: `MISSED_M` above the test airport's elevation 60 m), each candidate's
#: vertical path in `candidates.json` (D61).
TEST_TCH_M, TEST_GLIDEPATH_DEG, TEST_DA_M, TEST_MISSED_ALTITUDE_M = 15.0, 3.0, 60.0, 760.0
TEST_VERTICAL_PATH = {"crossing_height_m": TEST_TCH_M, "glidepath_deg": TEST_GLIDEPATH_DEG, "decision_height_m": TEST_DA_M,
                      "missed_altitude_m": TEST_MISSED_ALTITUDE_M}


def with_vertical_path(geometry, path):
    """``geometry`` with every candidate's published vertical path ``path`` (an `vocabulary.airport.VerticalPath`),
    its evaluation context's TCH with it."""
    from dataclasses import asdict

    from vocabulary.airport import AirportGeometry

    data = geometry.to_dict()
    data["candidates"] = [{**c, "vertical_path": asdict(path)} for c in data["candidates"]]
    return AirportGeometry.from_dict(with_evaluation(data)).with_terrain(geometry.require_terrain())


#: The test airports' runways' width, m (150 ft): the evaluation's lateral bound is half of it.
TEST_RUNWAY_WIDTH_M = 45.72
#: A test runway's ellipsoid height above its MSL elevation, m (the US's −33 m geoid; no verdict of a computed record
#: reads it).
TEST_HAE_MINUS_MSL_M = -33.0


def synthetic_assessment(code, ident, lat, lon, course_deg, elevation_m, tch_m) -> AssessmentContext:
    """The evaluation's assessment context of a test runway end: LPV, `TEST_RUNWAY_WIDTH_M` wide, at the threshold
    ``lat`` / ``lon`` (deg), ``course_deg`` true, ``elevation_m`` MSL, the TCH ``tch_m``."""
    return AssessmentContext(
        benchmark="lpv", airport=code, runway=ident, threshold_lat=float(lat), threshold_lon=float(lon),
        runway_course_deg=float(course_deg), runway_width_m=TEST_RUNWAY_WIDTH_M, runway_source="test",
        runway_source_cycle="test", procedure_source="test", procedure_source_cycle="test",
        threshold_elevation_hae_m=float(elevation_m) + TEST_HAE_MINUS_MSL_M, threshold_elevation_msl_m=float(elevation_m),
        threshold_crossing_height_m=float(tch_m), lpv_course_width_m=106.68)


def with_evaluation(data: dict) -> dict:
    """A geometry dict (`AirportGeometry.to_dict`'s shape) whose every candidate carries the evaluation's assessment
    context of its test runway (`synthetic_assessment`): its threshold through the airport frame, its course, elevation
    and TCH."""
    from dataclasses import asdict

    from aerodynamic_model.coordinate_frames import AirportENUFrame, AirportReference

    reference = data["reference"]
    frame = AirportENUFrame.for_airport(AirportReference(code=data["code"], lat=reference["lat"], lon=reference["lon"],
                                                         elevation_msl_m=reference["elevation_m"]))

    def context(candidate: dict) -> dict:
        lat, lon = frame.latlon_from_horizontal(candidate["threshold_e_m"], candidate["threshold_n_m"])
        return asdict(synthetic_assessment(data["code"], candidate["ident"], lat, lon, candidate["course_deg"],
                                           candidate["elevation_m"], candidate["vertical_path"]["crossing_height_m"]))

    return {**data, "candidates": [{**c, "evaluation": context(c)} for c in data["candidates"]]}


#: `instruction_airport`'s field elevation E, MSL m.
INSTRUCTION_AIRPORT_ELEVATION_M = 60.0


def instruction_airport():
    """A synthetic airport for the instruction labeller: one candidate runway "09", threshold at
    the airport frame's origin, course 090° true, elevation 100 m MSL; the airport elevation E (the field's,
    `INSTRUCTION_AIRPORT_ELEVATION_M`) 40 m below it, so that the altitude words, heights above E (D58), differ from MSL
    by one 60 m step: a level of 1,080 m MSL is the word 1,020 m."""
    from vocabulary.airport import AirportGeometry

    return no_terrain(AirportGeometry.from_dict(with_evaluation({
        "code": "KXXX", "reference": {"lat": 35.0, "lon": -78.0, "elevation_m": INSTRUCTION_AIRPORT_ELEVATION_M},
        "candidates": [{"ident": "09", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 90.0,
                        "elevation_m": 100.0, "length_m": 3000.0, "vertical_path": TEST_VERTICAL_PATH}],
        "runway_ends": [{"ident": "09", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 90.0}],
    })))


def instruction_spec(**changes):
    """A vocabulary spec at the development set's measured values, with ``changes`` applied."""
    from labeller import measure
    from vocabulary.spec import VocabularySpec

    measured = measure.MeasuredValues(
        turn_rate_max_deg_s=3.5, turn_bank_max_deg=32.0,
        corridor_half_width_m=20.0, corridor_widening_deg=0.45, corridor_course_tolerance_deg=2.0,
        speed_accel_max_mps2=2.5, **measure.PROPOSED_ALTITUDE_GRID,
    )
    # Y_final = Y and H_final = H unless a test changes them (D66: at H_final = H the closed-loop reading is the one
    # before it; at Y_final = Y the one before 2026-10-12)
    data = measure.build_spec(measured, closed_loop_final_lateral_m=measure.SUGGESTED["closed_loop_lateral_m"],
                              closed_loop_final_vertical_m=measure.SUGGESTED["closed_loop_vertical_m"],
                              choices=measure.PROVISIONAL_CHOICES).to_dict()
    return VocabularySpec.from_dict({**data, **changes})


#: The position a test's speaker gives every class it says (`middle_positions`): the middle of its band.
MIDDLE = 0.5


def middle_positions(row, words):
    """``row``'s positions (``[..., 4]``) as a test's speaker says them: every class said at `MIDDLE`; NaN for
    "unchanged", the runway column and a class outside its column (a row a test has refused)."""
    row = np.asarray(row, dtype=np.int64)
    counts = words.class_counts()
    out = np.full(row.shape, np.nan)
    for column in NUMBERED:
        said = (row[..., column] != UNCHANGED) & (row[..., column] >= 0) & (row[..., column] < counts[COLUMNS[column]])
        out[..., column][said] = MIDDLE
    return out


def middle_each(grids, words):
    """Each sentence's positions as `middle_positions` says them."""
    return [middle_positions(grid, words) for grid in grids]


def middle_step(loop, row):
    """`Loop.step` on a row of classes, each at `MIDDLE`; a flight whose row says no altitude class under a continue
    class in force says that class's position alone, at `MIDDLE` (grammar rule 8)."""
    row = np.asarray(row, dtype=np.int64)
    positions = middle_positions(row, loop.words)
    for f, in_force in enumerate(loop.grammar):
        if (in_force is not None and row[f, ALTITUDE] == UNCHANGED
                and not loop.words.is_level_class(in_force.altitude)):
            positions[f, ALTITUDE] = MIDDLE
    return loop.step(row, positions)


def middle_say(spoken, row):
    """`Spoken.say` of a row of classes, each at `MIDDLE`."""
    return spoken.say(row, middle_positions(row, spoken.words))


INSTRUCTION_STEP_S = 2.0
#: The row interval Δ the procedure masks' tests read (`ProcedureRules.due_s`): an altitude target is due one Δ after
#: it is said, and rule 1 reads the OCS there.
DUE_S = 8.0
#: The path angle of a test aircraft 4 m lower each 140 m (deg, descending positive; `prior.speaker.Position`).
PATH_DEG = math.degrees(math.atan2(4.0, 140.0))


#: The logit `holding_altitude` adds to the altitude column's "unchanged": a probability ~1 against ~40 classes.
HOLD_BIAS = 20.0


def holding_altitude(model):
    """``model`` (an untrained `prior.model.Prior`) made to keep its altitude band, wherever the masks permit it
    (`HOLD_BIAS`): the altitude column says "unchanged" at every step, and where it must say a class (its first step),
    the level-flight angle class (half `HOLD_BIAS`; its angle within the row's angle interval); the heading and speed
    columns are the model's own. An untrained prior's random classes otherwise
    move each target to another band every step — and a level class may be said at any height within the bounds (up to
    the top of the grid, 2026-12-06: such flights climbed away and timed out) — and the loops' flights in the tests
    (their outcomes, lengths and the rows they compare) were set on aircraft that keep their band."""
    import torch

    from vocabulary.words import LEVEL_FLIGHT

    with torch.no_grad():                               # index 0 "unchanged", then the classes
        model.heads["altitude"].bias[0] += HOLD_BIAS
        model.heads["altitude"].bias[1 + LEVEL_FLIGHT] += HOLD_BIAS / 2
    return model


#: The tests of a Training-set export: the export refuses the four-column vocabulary until the frontend's step
#: (`campaign.training_sets.vocabulary_block`; notes/two_tier4_offset_stage_b_handover.zh.md §4 step 4), and these
#: tests are rewritten then, with the set's new format.
WAITS_FOR_FRONTEND = pytest.mark.skip(reason="a Training-set export waits for the frontend step (stage B handover §4 "
                                             "step 4): `training_sets.vocabulary_block` refuses until then")


#: The separation mask's tests on the final: an unchanged altitude class now holds a level (no angle column), which
#: the mask's prediction of the row reads differently; and an angle class has no height in the mask's prediction
#: (NaN: never close), so its tiers end where an angle word is safe. The mask's redesign is stage C's (docs/
#: two_tier4_offset_stage_b_handover.zh.md §2.4, §3).
SEPARATION_MASK_REDESIGN = pytest.mark.xfail(strict=True, reason="the separation mask's redesign is stage C's "
                                                                  "(stage B handover §2.4)")
#: D236's point values (`campaign.point_values._differed`): a window drawn again must fly the first drawing's states
#: within `STATE_BOUND_M` (1e-6 m); the positions drawn from the prior's float32 outputs differ in another batch by the
#: last bits (`POSITION_TOLERANCE`), the altitude targets after them by ~1e-5 m, and a window drawn again can differ
#: (on this CPU the copies of two of the three D236 tests come out bit-equal; another thread count or a GPU need not).
#: An open item of stage C/D.
POINT_VALUES_TOLERANCE = pytest.mark.xfail(strict=True, reason="D236's copy check compares states within 1e-6 m; "
                                                                "continuous positions differ by the batch's float bits "
                                                                "(open item, stage C/D)")


def step_reach(words, seconds=DUE_S):
    """`prior.speaker.Reach` of a step of ``seconds``: the executor's normal acceleration, the spec's flyable angles."""
    from executor.params import LATER_SETTINGS
    from ts_transformer.prior.speaker import Reach

    return Reach(seconds, LATER_SETTINGS["normal_accel_max_mps2"], words.spec.flyable_angles_deg())


def speaker_for(model, words, finals, *, rules=None, seconds=DUE_S, **options):
    """A `prior.speaker.Speaker` under ``rules`` (default: the rules always on, at Δ = `DUE_S`) with the reach of a step
    of ``seconds`` (`step_reach`); ``options`` its other keywords."""
    from ts_transformer.prior.speaker import Speaker
    from vocabulary.masks.procedure import ProcedureRules

    return Speaker(model, words, finals, rules=rules or ProcedureRules(due_s=DUE_S), reach=step_reach(words, seconds),
                   **options)


def fly_legs(legs, track0, altitude0, end_e, end_n):
    """Integrate legs of ``(rows, turn °/row, ground speed m/s, vertical rate m/s)`` from a
    track and an altitude, 2 s a row, then shift the path so its last row sits at
    ``(end_e, end_n)``. Returns ``(e, n, altitude, track, speed)``."""
    import numpy as np

    track, altitude, speed = [track0], [altitude0], []
    for rows, turn, v, climb in legs:
        for _ in range(rows):
            speed.append(v)
            track.append(track[-1] + turn)
            altitude.append(altitude[-1] + climb * INSTRUCTION_STEP_S)
    speed.append(speed[-1])
    track, altitude, speed = np.array(track), np.array(altitude), np.array(speed)
    heading = np.radians(track)
    e = np.concatenate(([0.0], np.cumsum(speed[:-1] * np.sin(heading[:-1]) * INSTRUCTION_STEP_S)))
    n = np.concatenate(([0.0], np.cumsum(speed[:-1] * np.cos(heading[:-1]) * INSTRUCTION_STEP_S)))
    return e - e[-1] + end_e, n - n[-1] + end_n, altitude, track, speed


def fixture_days():
    """The fixtures' day split (`data.day_split`): twenty June days, dealt with the real seed —
    3 test, 3 val, 2 select, 12 train."""
    from scenes.day_split import DAY_SPLIT_SEED, split_days

    return split_days([f"2026-06-{day:02d}" for day in range(1, 21)], DAY_SPLIT_SEED)


def landing_on(split: str) -> str:
    """A landing time (ISO UTC, midday) on the first `fixture_days` day of ``split``."""
    return f"{fixture_days().days[split][0]}T12:00:00Z"


def instruction_flight(e, n, altitude, track, speed, dataset_id="KXXX:test", split="train"):
    """`FlightSignals` for a synthetic flight onto `instruction_airport`'s runway 09, landing on a
    `fixture_days` day of ``split``."""
    import numpy as np

    from vocabulary.signals import FlightSignals

    t = np.arange(len(e)) * INSTRUCTION_STEP_S
    landing = landing_on(split)
    return FlightSignals(dataset_id, "KXXX", "09", "A320", landing.replace("T12:", "T11:"), landing, t, e, n,
                         altitude, track, speed, np.gradient(altitude, INSTRUCTION_STEP_S))


#: `parallel_airport`'s second runway, north of 09: how far, metres.
PARALLEL_SPACING_M = 891.0
#: A test final's missed approach altitude above E (`Final.missed_m`), m: a typical CIFP value (the median is 726 m).
MISSED_M = 700.0


def parallel_airport():
    """`instruction_airport` with a parallel runway "09L" `PARALLEL_SPACING_M` north of "09" (candidate 0), the same
    threshold position along the course and the same elevation."""
    from vocabulary.airport import AirportGeometry

    ends = [{"ident": "09", "threshold_e_m": 0.0, "threshold_n_m": 0.0, "course_deg": 90.0},
            {"ident": "09L", "threshold_e_m": 0.0, "threshold_n_m": PARALLEL_SPACING_M, "course_deg": 90.0}]
    return no_terrain(AirportGeometry.from_dict(with_evaluation({
        "code": "KXXX", "reference": {"lat": 35.0, "lon": -78.0, "elevation_m": INSTRUCTION_AIRPORT_ELEVATION_M},
        "candidates": [{**end, "elevation_m": 100.0, "length_m": 3000.0, "vertical_path": TEST_VERTICAL_PATH}
                       for end in ends], "runway_ends": ends,
    })))


def signal_attitudes(_directory, signals):
    """`training_attitude.observed_attitudes` for synthetic flights, which have no arrival manifest to rebuild a series
    from: each one's heading and path angle read off its signals, its bank and attack those of a flight with no airframe
    (null) — the shape the exporters write, not the inversion (tested on its own in `test_training_attitude`)."""
    import numpy as np

    return {flight.dataset_id: {"headingDeg": np.mod(flight.track_deg, 360.0),
                                "pathAngleDeg": np.degrees(np.arctan2(flight.vertical_rate_mps, flight.ground_speed_mps)),
                                "bankRightDeg": None, "attackDeg": None} for flight in signals}


def stand_in_checks(monkeypatch):
    """Stand in for the labeller's and the executor's checks that `replay.open_executor` runs (D73), for a test whose
    synthetic artefact and spec hold no reference: both pass with nothing flown. The checks themselves are tested in
    `test_instruction_conformance.py` and `test_executor_conformance.py`, and through a real reference in
    `test_start.py`."""
    from ts_transformer.autopilot import conformance, replay
    from labeller.conformance import Checked as LabellerChecked

    monkeypatch.setattr(replay, "CHECKED", {})
    monkeypatch.setattr(replay, "require_conforming_labeller", lambda directory: LabellerChecked(flights=0))
    monkeypatch.setattr(conformance, "require_conforming_executor", lambda executor_dir, instructions, **_: (
        conformance.Checked({mode: conformance.Difference(expected=0)
                             for mode in (*conformance.MODES, *conformance.PAIRED)})))


def every_flight_labelled(directory, spec, flights_by_split, refused=None) -> None:
    """The labels of a tmp artefact at ``directory`` (`labeller.artefact.write_labels`): every flight of
    ``flights_by_split`` (split → `FlightSignals`) labelled but those of ``refused`` (key → the labeller's reason) — so
    every other flight may be commanded unless its track or its type refuses it (`traffic_windows.commandable`)."""
    from labeller.artefact import refused_label, write_labels
    from vocabulary.records import Refused

    refused = refused or {}
    write_labels(directory, spec, {
        split: {"labelled": [{"dataset_id": f.dataset_id} for f in flights if f.dataset_id not in refused],
                "refused": [refused_label(f, Refused(refused[f.dataset_id])) for f in flights if f.dataset_id in refused]}
        for split, flights in flights_by_split.items()}, {"head": "test", "dirty": False})


def closed_loop_artefact(directory, batch, spec, *, copies=1, split="train"):
    """A tmp instruction artefact at ``directory`` (created) of a synthetic batch's first flight, ``copies`` times over (at
    signal indices 0 … copies − 1): signals, candidates, spec and sentences — what the reader of closed-loop sentences
    joins a closed-loop file with (`artefact.closed_loop_sentences`, D82); its ``closed_loop/`` directory, empty."""
    from labeller.artefact import CLOSED_LOOP_DIRECTORY, write_candidates, write_sentences, write_signals, write_spec

    directory.mkdir(parents=True)
    write_signals(directory, {split: [batch.observed[0]] * copies},
                  {"counts": {split: {"built_usable": copies}}, "test_days": {"flights_not_opened": 0},
                   "sources": [{"airport": "KXXX", "arrival_manifest_sha256": "0" * 64}]}, fixture_days())
    write_candidates(directory, {batch.geometries[0].code: batch.geometries[0]})
    write_spec(directory, spec, {"n": 1}, {"git": {"head": "test", "dirty": False}})
    write_sentences(directory, split, spec, [batch.readings[0]] * copies, list(range(copies)))
    every_flight_labelled(directory, spec, {split: [batch.observed[0]] * copies})
    (directory / CLOSED_LOOP_DIRECTORY).mkdir()
    return directory


def labelled_instruction_artefact(directory, split="train", **spec_changes):
    """A tmp instruction artefact at ``directory`` (created) holding one synthetic ``split`` flight onto
    `instruction_airport`'s runway 09 — a downwind, a base, a final on a 3° descent — labelled by the labeller:
    signals, candidates, spec (`instruction_spec` with ``spec_changes``: the prior's tests give positions), sentences.
    Returns the spec."""
    import numpy as np

    from labeller.artefact import write_candidates, write_sentences, write_signals, write_spec
    from labeller.read import read_flight

    legs = [(60, 0.0, 100.0, 0.0), (15, -6.0, 100.0, 0.0), (20, 0.0, 90.0, 0.0), (15, -6.0, 85.0, 0.0),
            (120, 0.0, 75.0, -75.0 * np.tan(np.radians(3.0)))]
    flight = instruction_flight(*fly_legs(legs, 270.0, 1110.0, -400.0, 0.0), dataset_id="KXXX:a", split=split)
    directory.mkdir(parents=True)
    # ``runway_ends_from``: the shape of `instruction_signals.runway_ends_from()` (a mirror: the real artefacts record the
    # runway configuration and the CIFP the candidates were read from; `training_sets.candidate_hae_minus_msl_m` reads it)
    write_signals(directory, {split: [flight]},
                  {"counts": {split: {"built_usable": 1}}, "test_days": {"flights_not_opened": 0},
                   "sources": [{"airport": "KXXX", "arrival_manifest_sha256": "0" * 64}],
                   "runway_ends_from": {"config": "fixture/runway_thresholds.json", "config_sha256": "0" * 64,
                                        "cifp": "fixture/FAACIFP18", "cifp_sha256": "0" * 64}}, fixture_days())
    write_candidates(directory, {"KXXX": instruction_airport()})
    spec = instruction_spec(**spec_changes)
    write_spec(directory, spec, {"n": 1}, {"git": {"head": "test", "dirty": False}})
    write_sentences(directory, split, spec, [read_flight(flight, instruction_airport(), spec)], [0])
    every_flight_labelled(directory, spec, {split: [flight]})
    return spec


#: The start rule of the tests' executor parameters (`test_autopilot._params` and the others): a formal rule (D77).
START_RULE = "trailing-fit-8s"


def executor_inputs(signals, geometry, row=0, mass_kg=62000.0, rule=START_RULE):
    """`executor.inputs.FlightInputs` of one A320 flown from ``signals``' 2 s row ``row`` (``signals`` from the flight's
    row 0; a synthetic flight has no data-plane series to rebuild): its start state there by the start rule
    (`flights.start_state`, D77), the airframe, the airport's chart (`flights.frame_params`, D81)."""
    import numpy as np
    import torch

    from aircraft.aero_params import aero_params_for_aircraft
    from flight_scenarios.scenario import aircraft_for_code
    from executor.inputs import FlightInputs
    from labeller.flights import frame_params, start_state

    aircraft = aircraft_for_code("A320")
    aero = aero_params_for_aircraft(aircraft)
    f64 = torch.float64
    return FlightInputs(
        initial_state=torch.tensor(np.array([start_state(signals, row, rule, geometry, mass_kg)]), dtype=f64),
        aero_params=torch.tensor([[aero.S, aero.Cl_max, aero.Cd0, aero.k, aero.stall_threshold, aero.k_stall]], dtype=f64),
        frame_params=torch.tensor(np.array([frame_params(geometry)]), dtype=f64),
        max_thrust_n=torch.tensor([aircraft.engine.max_thrust_total_n], dtype=f64),
        bypass_ratio=torch.tensor([float("nan")], dtype=f64))


#: Positions a speaker says to a flight in another batch: a position is a continuous function of the network's float32
#: outputs, which move with the batch (2e-7–9e-7 at a row); the states flown on them move, and with them the next
#: rows' inputs and positions (measured on `test_prior_join_ticks`' and `test_prior_given_rows`' flights, up to 1244
#: rows: at most 4.0e-5). The words drawn do not move.
POSITION_TOLERANCE = 1e-4
#: The states of such a flight (measured on the same flights: at most 0.084 m); the executor flies equal words and
#: positions within `autopilot.conformance.STATE_BOUND_M` (its conformance).
FLOWN_TOLERANCE_M = 0.5


def told_rows(part, start, said, positions, words):
    """``part`` (`RowTensors`) with the words ``said`` [B, n, 4] and the positions said ``positions`` [B, n, 4] (NaN:
    none) as its targets from row ``start``: teacher forcing on what a speaker said."""
    import torch

    from vocabulary.words import RUNWAY
    from ts_transformer.prior.batch import target_classes

    n = said.shape[1]
    targets, target_positions = part.targets.clone(), part.target_positions.clone()
    targets[:, start: start + n] = torch.as_tensor(target_classes(said))
    target_positions[:, start: start + n] = torch.as_tensor(positions[..., RUNWAY + 1:], dtype=target_positions.dtype)
    return part._replace(targets=targets, target_positions=target_positions)


def same_flight(a, b, i, j):
    """Whether flight ``i`` of loop ``a`` and flight ``j`` of loop ``b`` (`SpeakingLoop`), said in other batches, said
    the same words, positions within `POSITION_TOLERANCE` and flew states within `FLOWN_TOLERANCE_M`."""
    pa, pb = a.positions(i), b.positions(j)
    return (np.array_equal(a.said(i), b.said(j)) and np.array_equal(np.isnan(pa), np.isnan(pb))
            and np.allclose(pa, pb, rtol=0.0, atol=POSITION_TOLERANCE, equal_nan=True)
            and a.states(i).shape == b.states(j).shape
            and np.allclose(a.states(i), b.states(j), rtol=0.0, atol=FLOWN_TOLERANCE_M))


def prior_sentence(rng, words, *, candidates=3, rows=30, first_step=8, airport="KXXX", split="train",
                   variant="full", flight_key=None, interval_s=2.0):
    """A synthetic `prior.batch.SentenceRows` of ``words``' spec: random inputs, and words with a pattern a model can
    learn (row 0 without motion, D60) — at the first predicted step a word in every column (the runway: a candidate
    drawn at random); after it, a heading word where the first own-state input is positive (its class from the second),
    "unchanged" elsewhere, and now and then a word of another column; each class said says a random position, and now
    and then a position is said alone in a class in force (the altitude's about every other row). The words and
    positions in force follow what was said, from
    the row after the first predicted step (as `prior.inputs.Heard` keeps them)."""
    import numpy as np

    from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY, SPEED, UNCHANGED
    from ts_transformer.prior.batch import (
        CANDIDATE_FEATURES, CANDIDATE_MOTION_FEATURES, IN_FORCE_WORDS, OWN_FEATURES, OWN_MOTION_FEATURES,
        POSITION_COLUMNS, SentenceRows, variant_features,
    )

    counts = words.class_counts()
    width = len(variant_features(variant))
    own = rng.normal(size=(rows, len(OWN_FEATURES))).astype(np.float32)
    own[:, OWN_FEATURES.index("no_motion")] = 0.0
    own[0, [OWN_FEATURES.index(name) for name in OWN_MOTION_FEATURES]] = 0.0
    own[0, OWN_FEATURES.index("no_motion")] = 1.0
    targets = np.full((rows, len(COLUMNS)), UNCHANGED, dtype=np.int64)
    targets[first_step] = [rng.integers(candidates), rng.integers(counts["heading"]),
                           rng.integers(counts["altitude"]), rng.integers(counts["speed"])]
    for r in range(first_step + 1, rows):
        if own[r, 0] > 0.0:
            targets[r, HEADING] = int(abs(own[r, 1]) * 4) % counts["heading"]
        if rng.random() < 0.1:
            column = int(rng.choice([ALTITUDE, SPEED]))
            targets[r, column] = rng.integers(counts[COLUMNS[column]])
    # the positions: every class said says one, the altitude every other row or so; now and then one alone in another
    # class in force
    k = len(POSITION_COLUMNS)
    positions = np.full((rows, k), np.nan)
    for r in range(first_step, rows):
        share = np.where(np.arange(k) == POSITION_COLUMNS.index("altitude"), 0.5, 0.05)
        alone = (targets[r, 1:] == UNCHANGED) & (rng.random(k) < share) & (r > first_step)
        said = (targets[r, 1:] != UNCHANGED) | alone
        positions[r, said] = rng.random(int(said.sum()))
    runway_in_force = np.full(rows, -1, dtype=np.int64)
    heading_in_force = np.zeros((rows, 2), dtype=np.float32)
    words_in_force = np.full((rows, len(IN_FORCE_WORDS)), -1, dtype=np.int64)
    positions_in_force = np.zeros((rows, k), dtype=np.float32)
    since = np.zeros((rows, len(COLUMNS)), dtype=np.float32)
    said_at = np.full(len(COLUMNS), np.nan)
    heading = UNCHANGED
    for r in range(first_step + 1, rows):
        before = targets[r - 1]
        runway_in_force[r] = before[RUNWAY] if before[RUNWAY] != UNCHANGED else runway_in_force[r - 1]
        positions_in_force[r] = np.where(~np.isnan(positions[r - 1]), positions[r - 1], positions_in_force[r - 1])
        heading = before[HEADING] if before[HEADING] != UNCHANGED else heading
        angle = np.radians(words.band_value(HEADING, int(heading), float(positions_in_force[r, 0])))
        heading_in_force[r] = (np.sin(angle), np.cos(angle))
        words_in_force[r] = np.where(before[ALTITUDE:] != UNCHANGED, before[ALTITUDE:], words_in_force[r - 1])
        heard = (before != UNCHANGED) | np.concatenate(([False], ~np.isnan(positions[r - 1])))
        said_at = np.where(heard, (r - 1) * interval_s, said_at)
        since[r] = np.log1p((r * interval_s - said_at) / 2.0) / 5.0
    candidate_vectors = rng.normal(size=(rows, candidates, width)).astype(np.float32)
    candidate_vectors[0][:, [CANDIDATE_FEATURES.index(name) for name in CANDIDATE_MOTION_FEATURES]] = 0.0
    return SentenceRows(
        flight_key=flight_key or f"{airport}:{split}:{int(rng.integers(1 << 30))}", airport=airport, split=split,
        first_step=first_step, time_s=np.arange(rows, dtype=np.float32) * interval_s, own=own,
        candidates=candidate_vectors,
        runway_in_force=runway_in_force, go_around=np.zeros(rows, dtype=bool), heading_in_force=heading_in_force,
        words_in_force=words_in_force, since=since, positions_in_force=positions_in_force, targets=targets,
        target_positions=positions.astype(np.float32))


#: `prior_artefact`'s closed-loop sentences: the words said, rows from the first predicted step.
PRIOR_ARTEFACT_ROWS = 30


def prior_closed_loop_sentence(signals, words, *, interval_s, first_row=0, go_around=False, outcome="landed"):
    """A closed-loop sentence of ``signals`` (a straight-in onto `parallel_airport`'s "09", descending) at Δ =
    ``interval_s``, built by hand (`labeller.artefact.ClosedLoopSentence`): its states are the observed ones from its
    2 s row ``first_row`` (a stand-in for flown ones); its words a grammatical sentence, each class at the position of
    its value (`Words.word_of_value`) — at the first predicted step "09", the course, the airport elevation, the
    speed; a heading word and a speed word later; the altitude a 3° descent (an angle class); with ``go_around`` a
    go-around (a level class 300 m above) and "09" again to end it; its stored outcome
    (D74) ``outcome``, by the judge's name (not judged: the states are the observed ones)."""
    import numpy as np

    from labeller.artefact import ClosedLoopSentence, SentenceRows, Withheld
    from traffic_scene.grid import OBSERVATION_S, interval_rows
    from vocabulary.interval import on_interval_rows
    from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY_GO_AROUND, SPEED, UNCHANGED

    every = interval_rows(interval_s, words.spec.step_s)
    start, said = int(round(OBSERVATION_S / interval_s)), PRIOR_ARTEFACT_ROWS
    count = (start + said - 1) * every + 1
    rows = slice(first_row, first_row + count)
    states = np.stack([signals.e_m[rows], signals.n_m[rows], signals.altitude_m[rows], signals.track_deg[rows],
                       signals.ground_speed_mps[rows], signals.vertical_rate_mps[rows]], axis=1)
    grid = np.full((said, len(COLUMNS)), UNCHANGED, dtype=np.int16)
    positions = np.full((said, len(COLUMNS)), np.nan)

    def say(row, column, value):
        grid[row, column], positions[row, column] = words.word_of_value(column, value)

    grid[0, 0] = 0
    for column, value in ((HEADING, 0.0), (SPEED, 75.0)):
        say(0, column, value)
    grid[0, ALTITUDE], positions[0, ALTITUDE] = words.angle_word(3.0)
    say(5, HEADING, 5.0)
    say(9, SPEED, 70.0)
    if go_around:
        height = signals.altitude_m[first_row + (start + 12) * every] - INSTRUCTION_AIRPORT_ELEVATION_M
        grid[12, 0] = RUNWAY_GO_AROUND
        grid[12, ALTITUDE], positions[12, ALTITUDE] = words.level_word(height + 300.0)
        grid[20, 0] = 0
    return ClosedLoopSentence(
        rows=SentenceRows(first_row=first_row, start=start, grid=grid, positions=positions,
                          correction=np.zeros((said, len(COLUMNS)), dtype=bool), states=states,
                          on_interval=on_interval_rows(count, every)),
        withheld=Withheld(runway=signals.runway, runway_index=0, landing_time_utc=signals.landing_time_utc,
                          capture_row=-1, go_around_rows=np.zeros(0, dtype=np.int64), stratum="straight-in",
                          outcome=outcome, timed_out=False, lateral_m=np.zeros(said), vertical_m=np.zeros(said),
                          uncorrectable=np.zeros((said, 2), dtype=bool), levelled_off=np.zeros(said, dtype=bool),
                          observed_row=np.arange(said),
                          matched_row=np.arange(said) * 1.0, crossing_lateral_m=float("nan"),
                          crossing_vertical_m=float("nan"), ability_share=1.0))


def prior_artefact(directory, interval_s=2.0, airports=("KXXX",), outcomes=("landed", "landed")):
    """A tmp instruction artefact at ``directory`` (created) as the prior reads it (vocabulary §6 items 3, 4): at each of
    ``airports`` (`parallel_airport` under that code) two straight-in flights onto "09" on each development split (the
    second with a go-around), the spec, the candidates with their vertical paths, each split's sentence file (the
    labeller's reading, for the strata) and its closed-loop file at Δ = ``interval_s`` (`prior_closed_loop_sentence`;
    the first and second flight's stored outcomes ``outcomes``). Returns ``(words, roster records by airport)``: the tracks
    roster's records of the flights' landings."""
    from dataclasses import replace

    from vocabulary.airport import AirportGeometry
    from labeller.artefact import (
        SPLITS,
        closed_loop_path,
        write_candidates,
        write_closed_loop,
        write_sentences,
        write_signals,
        write_spec,
    )
    from labeller.read import read_flight
    from vocabulary.words import Words

    spec = instruction_spec()
    words = Words(spec)
    flights = {split: [] for split in SPLITS}
    records = {code: [] for code in airports}
    for code in airports:
        for split in SPLITS:
            for i in range(2):
                legs = [(160, 0.0, 75.0 - 2.0 * i, -1.5)]
                flight = instruction_flight(*fly_legs(legs, 90.0, 750.0 + 30.0 * i, -400.0, 0.0),
                                            dataset_id=f"{code}:F{split}{i}", split=split)
                flights[split].append(replace(flight, airport=code))
                records[code].append({"flight_key": f"F{split}{i}", "outcome": "assigned", "runway": "09",
                                      "landing_time_utc": flight.landing_time_utc})
    directory.mkdir(parents=True)
    write_signals(directory, flights, {"counts": {}, "test_days": {"flights_not_opened": 0}, "sources": []},
                  fixture_days())
    geometries = {code: AirportGeometry.from_dict({**parallel_airport().to_dict(), "code": code}) for code in airports}
    write_candidates(directory, geometries)
    write_spec(directory, spec, {"n": 1}, {"git": {"head": "test", "dirty": False}})
    for split in SPLITS:
        write_sentences(directory, split, spec, [read_flight(f, geometries[f.airport], spec) for f in flights[split]],
                        range(len(flights[split])))
    every_flight_labelled(directory, spec, flights)
    (directory / "closed_loop").mkdir()
    for split in SPLITS:
        sentences = {k: prior_closed_loop_sentence(flight, words, interval_s=interval_s, go_around=k % 2 == 1,
                                                   outcome=outcomes[k % 2])
                     for k, flight in enumerate(flights[split])}
        write_closed_loop(closed_loop_path(directory, split, interval_s), spec, executor_params_sha256="test",
                          row_interval_s=interval_s, start_row=sentences[0].rows.start, sentences=sentences)
    return words, records


#: The synthetic closed-loop flight's start height, m (`closed_loop_flight`).
CLOSED_LOOP_FLIGHT_ALTITUDE_M = 1540.0


def closed_loop_flight(interval_s: float = 2.0):
    """A synthetic flight on its closed-loop sentence at ``interval_s``, from its first predicted step as
    `closed_loop.replay_batch` sets it up — the core of `campaign.training_flights.closed_loop_batch`, whose drawing
    (`replay.batch_of`) needs a data-plane flight: the downwind, base and final of `test_closed_loop`, read in closed
    loop (`closed_loop.read`). Returns a namespace: ``batch``, the replay batch of
    one flight from its first predicted step — whose inputs are fixed, a synthetic flight having no data-plane series —
    ``inputs``, its executor inputs there, ``sentence``, its stored `ClosedLoopSentence`, ``params``, ``words``, and the
    observed flight as labelled: ``signals`` (from its first row), ``reading`` and ``geometry``."""
    import dataclasses
    from types import SimpleNamespace

    import torch

    from ts_transformer.autopilot import closed_loop
    from ts_transformer.autopilot import replay
    from ts_transformer.tests import test_closed_loop

    # From 1540 m, not `_batch`'s 1110 m: the flight must still end high at the DA (the frontend's fixture shows a failed
    # landing and its DA check). Since D203 the corrections bring the 1110 m flight on to the glidepath and it lands;
    # from 1540 m it fails the DA check 37 m above the glidepath and crosses 33 m high (1530 m is the first that fails).
    batch, inputs, words = test_closed_loop._batch(interval_s, altitude_m=CLOSED_LOOP_FLIGHT_ALTITUDE_M)
    params = test_closed_loop._params()
    (sentence,) = closed_loop.read(batch, inputs, params, words, device=torch.device("cpu"))
    replayed, missing = closed_loop.replay_batch(batch, {0: sentence}, words)
    assert not missing

    @dataclasses.dataclass
    class FixedInputs(replay.Batch):
        fixed: object = None

        def inputs(self, rule, device, airframe="fleet"):
            return self.fixed

    fixed = FixedInputs(**{f.name: getattr(replayed, f.name) for f in dataclasses.fields(replay.Batch)}, fixed=inputs)
    return SimpleNamespace(batch=fixed, inputs=inputs, sentence=sentence, params=params, words=words,
                           signals=batch.signals[0], reading=batch.readings[0], geometry=batch.geometries[0])


class InProcessSpeakers:
    """Stage D's speaking workers stood in for in this process (`multi_process.profiled_speakers`' workers): each batch
    read by the stage itself; ``log`` gets ``("read", devices)`` for each read and ``"closed"``."""

    def __init__(self, context, settings, stage, log: list):
        self.context, self.settings, self.stage, self.log = context, settings, stage, log

    def read(self, model, windows, places, split, draw, devices):
        self.log.append(("read", devices))
        return [self.stage.read_batch(model, self.context, windows, p, self.settings, split, draw) for p in places]

    def close(self):
        self.log.append("closed")


def profiled_in_process(log: list):
    """A stand-in for `multi_process.profiled_speakers` that forks nothing: ``log`` gets the workers, the profiles'
    names and the device, then the workers' reads (`InProcessSpeakers`); the fit has no CPU worker."""
    def profiled(context, settings, inputs, stage, workers, device, speak_device, profile, cpu_profile):
        log.append(("workers", workers, profile.name, None if cpu_profile is None else cpu_profile.name, device.type))
        return context, InProcessSpeakers(context, settings, stage, log), {"cpu_workers": 0, "draws_together": 1,
                                                                            "copy_rows": None}
    return profiled


def equator_geodetic(path) -> np.ndarray:
    """A path given in metres east and north of (0°, 0°) (its further columns kept: height, time) as geodetic rows
    (latitude °, longitude °, …). At the equator one degree of longitude is ``a · π/180`` metres on the ellipsoid and one
    of latitude ``a (1 − e²) · π/180``, so a distance between two rows over these tests' 10–20 km is the metres given,
    to ``(d / R)²`` of it (mm)."""
    path = np.array(path, dtype=np.float64)
    east, north = path[:, 0].copy(), path[:, 1].copy()
    path[:, 0] = np.degrees(north / (WGS84_A * (1.0 - WGS84_E2)))
    path[:, 1] = np.degrees(east / WGS84_A)
    return path


def uniform_wind(east_mps: float, north_mps: float, around_utc: str, airport: str = "KXXX"):
    """A wind field (`wind.WindField`) of one wind everywhere, a day either side of ``around_utc`` (ISO text)."""
    from traffic_scene.grid import parse_utc
    from wind import field

    start = (int(parse_utc(around_utc).timestamp()) // 86_400 - 1) * 86_400
    times = np.arange(start, start + 3 * 86_400, field.TIME_STEP_S, dtype=np.int64)
    heights = np.arange(0.0, field.HEIGHT_TOP_M + 1.0, field.HEIGHT_STEP_M)
    shape = (len(times), len(heights))
    zeros = np.zeros(shape, dtype=np.int32)
    return field.WindField(airport, times, heights, np.full(shape, east_mps), np.full(shape, north_mps), zeros,
                           np.zeros(shape, dtype=np.int8), zeros)
