"""Which flights may be commanded (`traffic_windows.commandable`, rule 1 of the window rules)."""

import re
from pathlib import Path

import numpy as np
import pytest

from labeller.read import TRACK_REFUSALS, VOCABULARY_REFUSALS
from vocabulary.positions import POSITION_REFUSAL
from vocabulary.grammar import BROKEN
from flight_scenarios.scenario import NO_FLIGHT_MODEL, NO_TYPE
from traffic_windows.commandable import IMPOSSIBLE_STEP, MAX_GROUND_SPEED_MPS, MAX_VERTICAL_RATE_MPS, impossible_step, not_commandable
from vocabulary.signals import FlightSignals

STEP_S = 2.0


def _flight(key: str = "KSJC:A_30L_aaaaaa_20260527T060000Z", typecode: str | None = "A320", *, rows: int = 80,
            speed_mps: float = 80.0, descent_mps: float = 4.0) -> FlightSignals:
    """A straight descending track on 2 s rows: ``speed_mps`` along north, ``descent_mps`` down."""
    t = np.arange(rows) * STEP_S
    zeros = np.zeros(rows)
    return FlightSignals(dataset_id=key, airport="KSJC", runway="30L", typecode=typecode,
                         entry_time_utc="2026-05-27T05:57:00Z", landing_time_utc="2026-05-27T06:00:00Z", time_s=t,
                         e_m=zeros.copy(), n_m=speed_mps * t, altitude_m=1500.0 - descent_mps * t,
                         track_deg=zeros.copy(), ground_speed_mps=np.full(rows, speed_mps),
                         vertical_rate_mps=np.full(rows, -descent_mps))


def test_a_track_refusal_is_not_commandable_and_a_vocabulary_refusal_is():
    track, vocabulary, read = _flight("K:track"), _flight("K:vocabulary"), _flight("K:read")
    reasons = not_commandable([track, vocabulary, read], {"K:track": "no final straight-in line",
                                                          "K:vocabulary": "altitude out of reach"})
    assert reasons == {"K:track": "no final straight-in line"}


def test_an_impossible_step_is_a_step_beyond_the_physical_rates():
    assert not impossible_step(_flight())
    fast = MAX_VERTICAL_RATE_MPS * STEP_S
    for height in (fast - 1.0, fast + 1.0):                 # a level track that jumps ``height`` up in one row
        flight = _flight(descent_mps=0.0)
        flight.altitude_m[30:] += height
        assert impossible_step(flight) == (height > fast)
    jump = _flight()
    jump.e_m[40:] += MAX_GROUND_SPEED_MPS * STEP_S + 1.0    # a position jump that stays
    assert impossible_step(jump)
    assert not_commandable([jump], {}) == {jump.dataset_id: IMPOSSIBLE_STEP}


def test_an_airframe_without_a_type_or_a_flight_model_is_not_commandable():
    flights = [_flight("K:untyped", None), _flight("K:unflown", "PC12"), _flight("K:flown", "A320")]
    assert not_commandable(flights, {}) == {"K:untyped": NO_TYPE, "K:unflown": NO_FLIGHT_MODEL}


def test_the_first_rule_that_holds_is_the_reason():
    flight = _flight(typecode=None)
    flight.altitude_m[30] += 500.0
    assert not_commandable([flight], {flight.dataset_id: "touch-and-go"}) == {flight.dataset_id: "touch-and-go"}
    assert not_commandable([flight], {}) == {flight.dataset_id: IMPOSSIBLE_STEP}


def test_a_refusal_of_a_flight_outside_the_signals_is_refused():
    with pytest.raises(ValueError, match="outside the signals"):
        not_commandable([_flight()], {"K:elsewhere": "too short"})


def test_a_labeller_refusal_of_neither_the_track_nor_the_vocabulary_is_refused():
    with pytest.raises(ValueError, match="neither the track nor the vocabulary"):
        not_commandable([_flight()], {_flight().dataset_id: "a reason nobody sorted"})


def test_every_reason_the_labeller_refuses_with_is_the_tracks_or_the_vocabularys():
    """The labeller's own refusals (its modules but the closed loop's, whose refusals are not labels), the sentence's,
    the words' frame's, the positions' and the grammar's: each in exactly one of the two sets."""
    lanes = Path(__file__).resolve().parents[3]
    sources = [p for p in (lanes / "data_pipe" / "labeller").glob("*.py") if p.name != "closed_loop.py"]
    sources += [lanes / "simulation" / "vocabulary" / name for name in ("sentence.py", "word_frame.py")]
    raised = {m for path in sources for m in re.findall(r'Refused\("([^"]+)"', path.read_text(encoding="utf-8"))}
    # a reason chosen by a condition: `Refused("a" if ... else "b", ...)`
    raised |= {m for path in sources
               for m in re.findall(r'Refused\("[^"]+" if [^"]*? else "([^"]+)"', path.read_text(encoding="utf-8"))}
    # `steps.step_words` refuses with the reason its caller gives
    raised |= {m for path in sources for m in re.findall(r'step_words\([^"]*?\bwords,\s*"([^"]+)"',
                                                         path.read_text(encoding="utf-8"))}
    raised |= {reason for reason, _ in BROKEN.values()}
    raised.add(POSITION_REFUSAL)                   # `vocabulary.positions` raises its one reason by name
    assert not TRACK_REFUSALS & VOCABULARY_REFUSALS
    assert raised == TRACK_REFUSALS | VOCABULARY_REFUSALS


def test_the_layer_imports_no_method_executor_or_model():
    """The traffic windows are built before any method, executor or model acts (the user, 2026-11-13)."""
    package = Path(__file__).resolve().parents[1]
    refused = ("ts_transformer", "executor", "dynamics", "judge", "torch", "traffic", "collocation", "evaluation")
    for path in package.glob("*.py"):
        names = re.findall(r"^\s*(?:from|import)\s+([\w.]+)", path.read_text(encoding="utf-8"), re.M)
        assert not [n for n in names if n.split(".")[0] in refused], path.name
