"""Post-training D214: how often a commanded aircraft's heading words and flown bank turn back (`post.turns.Turns`,
`heading_reversals`, `bank_reversals`, `turns_readout`), on built words and states and on the synthetic window of three
commanded aircraft of stage D's loop tests."""

from __future__ import annotations

import numpy as np
import pytest

from ts_transformer.campaign.window_result import turns_readout
from labeller.artefact import STATE_COLUMNS
from vocabulary.words import COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED
from ts_transformer.post.turns import BANK_FLOOR_DEG, Turns, bank_reversals, heading_reversals
from ts_transformer.tests.test_post_window_multi import JOINS, _multi, _numbers
from ts_transformer.tests.test_window_loop import _with_module, setup  # noqa: F401

N_HEADING = 72


def _words(*rows):
    """Said rows: each ``(runway, heading)``, the other columns unchanged."""
    out = np.full((len(rows), len(COLUMNS)), UNCHANGED, dtype=np.int64)
    for k, (runway, heading) in enumerate(rows):
        out[k, RUNWAY], out[k, HEADING] = runway, heading
    return out


@pytest.mark.parametrize("rows, expected", [
    (((0, 0), (UNCHANGED, 1), (UNCHANGED, 0), (UNCHANGED, 1)), 2),                    # left, right, left: two back
    (((0, 0), (UNCHANGED, 1), (UNCHANGED, 2), (UNCHANGED, 4)), 0),                    # one turn in steps
    (((0, 71), (UNCHANGED, 0), (UNCHANGED, 71)), 1),                                  # across the course: short way
    (((0, 0), (UNCHANGED, UNCHANGED), (UNCHANGED, 2), (UNCHANGED, UNCHANGED), (UNCHANGED, 1)), 1),
    (((0, 0), (UNCHANGED, 1), (1, 0), (UNCHANGED, 1)), 0),                             # a runway word starts again
    (((0, 0), (UNCHANGED, 1), (RUNWAY_GO_AROUND, UNCHANGED), (UNCHANGED, 0)), 0),     # so does a go-around
])
def test_a_heading_word_turning_back_is_counted_under_its_runway_word(rows, expected):
    assert heading_reversals(_words(*rows), N_HEADING) == expected


def _states(track_deg, speed_mps=70.0):
    states = np.zeros((len(track_deg), len(STATE_COLUMNS)))
    states[:, STATE_COLUMNS.index("track_deg")] = track_deg
    states[:, STATE_COLUMNS.index("ground_speed_mps")] = speed_mps
    return states


def test_the_bank_changes_side_only_above_its_floor():
    """A turn one way and then the other is one reversal (a 3 °/s turn at 70 m/s banks 20°); a straight track and a
    wiggle under `BANK_FLOOR_DEG` none; a turn across north is one turn."""
    s_turn = np.concatenate((np.arange(0, 30, 6.0), 30 - np.arange(6, 30, 6.0)))
    assert bank_reversals(_states(s_turn), 2.0) == 1
    assert bank_reversals(_states(np.full(10, 90.0)), 2.0) == 0
    wiggle = 90.0 + 0.4 * (np.arange(12) % 2)                          # 0.2 °/s: under 1.5° of bank
    assert bank_reversals(_states(wiggle), 2.0) == 0 and BANK_FLOOR_DEG > 1.5
    assert bank_reversals(_states(np.array([350.0, 356.0, 2.0, 8.0, 14.0])), 2.0) == 0
    assert bank_reversals(_states(np.array([350.0, 356.0, 2.0, 356.0, 350.0])), 2.0) == 1


def test_the_readout_sums_by_airport_and_over_all_and_reads_per_minute():
    one, two = Turns(3, 120.0, 2, 60.0), Turns(1, 60.0, 0, 0.0)
    out = turns_readout([("KAAA", _End(one)), ("KBBB", _End(two)), ("KAAA", _End(one))])
    assert out["KAAA"] == {"aircraft": 2, "heading_reversals": 6, "spoken_s": 240.0, "bank_reversals": 4,
                           "flown_s": 120.0, "heading_reversals_per_min": 1.5, "bank_reversals_per_min": 2.0}
    assert out["KBBB"]["bank_reversals_per_min"] is None and out["KBBB"]["heading_reversals_per_min"] == 1.0
    assert out["all"]["aircraft"] == 3 and out["all"]["heading_reversals_per_min"] == pytest.approx(60 * 7 / 300)


class _End:
    def __init__(self, turns):
        self.turns = turns


def test_each_commanded_aircraft_of_a_window_carries_the_turns_of_its_words_and_flown_track(setup):
    """The loop's end of each aircraft: the heading reversals of its words said, over the rows said times Δ;
    the bank reversals of its states from its first predicted step on, over the time flown."""
    s = setup
    _, loop_of = _multi(s)
    loop = loop_of(_with_module(s["base"]))
    ends = loop.run(_numbers(len(JOINS)))
    speaking = loop.speaking
    first, step_s = speaking.start * speaking.every, speaking.words.spec.step_s
    for end in ends:
        flown = end.states[first:]
        assert end.turns == Turns(heading_reversals(end.words, speaking.words.n_heading),
                                  len(end.words) * speaking.every * step_s, bank_reversals(flown, step_s),
                                  (len(flown) - 1) * step_s)
        assert end.turns.spoken_s > 0 and end.turns.flown_s > 0


def test_the_shortfall_readout_sums_each_aircraft_s_shortfall_by_airport_and_outcome_and_skips_none():
    """`shortfall_readout` (the user 2026-11-24): the margin shortfalls of the ends by airport and over all, and by
    outcome within each (the aircraft and the sum); an end without one is left out, so a readout with none is empty."""
    from types import SimpleNamespace

    from ts_transformer.campaign.window_result import shortfall_readout

    def end(outcome, shortfall):
        return SimpleNamespace(outcome=outcome, shortfall=shortfall)

    out = shortfall_readout([("KAAA", end("landed", 2.0)), ("KBBB", end("lost_separation", 30.0)),
                             ("KAAA", end("lost_separation", 10.0)), ("KAAA", end("landed", None))])
    assert list(out) == ["KAAA", "KBBB", "all"]
    assert out["KAAA"] == {"aircraft": 2, "sum": 12.0, "by_outcome": {"landed": {"aircraft": 1, "sum": 2.0},
                                                                       "lost_separation": {"aircraft": 1, "sum": 10.0}}}
    assert out["all"]["aircraft"] == 3 and out["all"]["sum"] == 42.0
    assert out["all"]["by_outcome"]["lost_separation"] == {"aircraft": 2, "sum": 40.0}
    assert shortfall_readout([("KAAA", end("landed", None))]) == {}


def test_both_stages_readouts_fly_with_the_campaigns_shortfall_margin(monkeypatch):
    """The select readout of stages C and D flies its loop with the campaign's ``shortfall_margin`` (the user
    2026-11-24: `shortfall_readout`), which only adds a count to each end (`window_loop`)."""
    from types import SimpleNamespace

    from ts_transformer.campaign import multi_readout, round_readout

    handed = []

    def loop(*args, **kwargs):
        handed.append(kwargs)
        raise StopIteration

    for module in (round_readout, multi_readout):
        monkeypatch.setattr(module, "batch_loop", loop)
    settings = SimpleNamespace(shortfall_margin=0.2, select_seed=1, readout_seed=1)
    context = SimpleNamespace(separations={}, finals={}, words=SimpleNamespace(spec=SimpleNamespace(step_s=2.0)))
    for read in (round_readout.read_batch, multi_readout.read_batch):
        try:
            read(None, context, [None], [0], settings, "select")
        except StopIteration:
            pass
    assert [kwargs["shortfall_margin"] for kwargs in handed] == [0.2, 0.2]
