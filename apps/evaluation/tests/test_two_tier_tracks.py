"""The two-tier model's window tracks (`evaluation.windows.two_tier`): the read of `campaign.multi_list_read` flown once and
written as window tracks beside its readout, claimed by its own reader; the window judge refuses them by name."""

from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation.windows import judged, two_tier
from evaluation.windows.tracks import TWO_TIER, read_tracks
from ts_transformer.tests.test_campaign_test import _argv, read  # noqa: F401
from ts_transformer.tests.test_campaign_validation_stage_d import campaign  # noqa: F401
from ts_transformer.tests.test_window_loop import setup  # noqa: F401


def test_every_commanded_aircraft_is_written_from_its_start_with_its_own_verdict(read, tmp_path,  # noqa: F811
                                                                                 monkeypatch):
    campaign_dir, windows, asked = read
    monkeypatch.setattr(two_tier, "spend_test_read", lambda claim: asked.append(("spent", claim)))
    # a synthetic flight has no flight scenario to rebuild (`tests.support`): the stand-in's mass
    monkeypatch.setattr(two_tier, "flight_masses", lambda start, indices: {i: 60_000.0 for i in indices})
    out = tmp_path / "tracks"
    assert two_tier.main(_argv(campaign_dir, out, windows, "--test")) == 0
    claims = [a for a in asked if a[0] in ("claim", "spent")]
    assert [a[0] for a in claims] == ["claim", "spent"] and claims[0][1] == "two_tier_windows_real"
    config, given = read_tracks(out)
    assert config["method"] == TWO_TIER and config["source"]["round"] == 0
    lines = [json.loads(line) for line in (out / "windows.jsonl").read_text().splitlines()]
    assert [w.place for w in given] == [line["place"] for line in lines]
    for window, line in zip(given, lines):
        assert [a.key for a in window.aircraft] == line["aircraft"]
        assert [a.extra["outcome"] for a in window.aircraft] == line["outcomes"]
        for aircraft in window.aircraft:
            assert aircraft.flown
            extra = aircraft.extra
            assert len(extra["runway_rows"]) == len(extra["go_around_rows"]) == len(extra["words"]) + 1
            assert len(aircraft.positions) >= 2
            assert np.allclose(aircraft.states[:, 2], aircraft.positions[:, 2])        # the height MSL, as flown
            assert extra["every"] * (len(extra["words"]) - 1) < len(aircraft.positions)
    readout = json.loads((out / "readout.json").read_text())
    assert readout["test"]["all"]["all"]["all"]["aircraft"] == sum(len(line["aircraft"]) for line in lines)
    with pytest.raises(SystemExit, match="judged by the method"):
        judged.main(["--tracks", str(out)])


def test_a_taken_over_aircraft_is_written_from_its_first_own_step(monkeypatch):
    """An aircraft taken over with K given rows: its positions are its states from the 2 s row (start + K)·every, its
    words those after the K given, its runway rows those before each of its own words and after the last; the rows
    before its start go to the derived states. An aircraft the model does not fly follows the flown ones, as the read's
    line orders them, not flown, with its reason."""
    from types import SimpleNamespace

    every, start, given, n_words = 2, int(round(two_tier.OBSERVATION_S / 4.0)), 2, 6
    states = np.arange((start + n_words) * every * 6, dtype=float).reshape(-1, 6)
    words = np.arange(n_words * 4).reshape(n_words, 4)
    end = SimpleNamespace(given=given, states=states, words=words, positions=np.full((n_words, 4), np.nan),
                          outcome="landed", reward=1.0, go_arounds=0,
                          loss=None, other=None, loss_step=None)
    window = SimpleNamespace(scene=SimpleNamespace(geometry="G"), commanded_all=(SimpleNamespace(key="k"),),
                             signal_indices=(7,))
    context = SimpleNamespace(splits={"test": {"start": None}}, interval_s=4.0,
                              words=SimpleNamespace(spec=SimpleNamespace(step_s=2.0)))
    read = SimpleNamespace(context=context, split_name="test", windows=[window], ends=[[end]],
                           refused=[[("r", "go_around_in_force")]],
                           lines=[{"place": 3, "airport": "KXXX", "aircraft": ["k", "r"],
                                   "outcomes": ["landed", "not_flown: go_around_in_force"]}])
    before_seen = []
    monkeypatch.setattr(two_tier, "flight_masses", lambda s, indices: {7: 60_000.0})
    monkeypatch.setattr(two_tier, "track_states", lambda before, flown, geometry, mass, step_s: (
        before_seen.append(before), np.zeros((len(flown), 7)), np.ones(len(flown)))[1:])
    monkeypatch.setattr(two_tier, "words_in_force", lambda w, p, first, voc, geometry: [
        (q, False) for q in range(first + len(w) + 1)])
    (written,) = two_tier.track_windows(read)
    aircraft, refused = written.aircraft
    assert (refused.key, refused.flown, refused.extra) == ("r", False, {"outcome": "not_flown: go_around_in_force"})
    assert [a.key for a in written.aircraft] == read.lines[0]["aircraft"]          # the not flown after the flown
    first = start + given
    assert np.array_equal(aircraft.positions, states[first * every:, :3])
    assert np.array_equal(before_seen[0], states[:first * every, :3])
    assert aircraft.extra["words"] == words[given:].tolist()
    assert aircraft.extra["runway_rows"] == list(range(first, start + n_words + 1))
    assert written.place == 3 and written.extra == {"airport": "KXXX"}
