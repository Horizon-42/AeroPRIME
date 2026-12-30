"""The fixed window sets of the shared window layer (`traffic_windows/fixed_sets.py`, runner `fixed_windows`;
multi-aircraft control D295; the architecture plan, step 4) — on the synthetic flights of stage C's scene tests."""

from __future__ import annotations

import json

import pytest

from labeller.artefact import load_candidates
from traffic_windows.commandable import split_not_commandable
from traffic_windows.fixed_sets import (
    AUGMENTED_KINDS, OPENS_INSIDE_LOSS, SplitWindows, augmented_list, real_list, rebuilt, rebuilt_as_drawn,
)
from traffic_windows.kind_names import FURTHER
from traffic_windows.kinds import compressed_by, inserted, leader_moved, moved_start
from traffic_windows.multi import Anchors
from traffic_windows.record import window_record
from traffic_windows.recorded import StartMove
from traffic_windows.runways import airport_separation
from traffic_windows.scene import airport_scenes, commandable_windows
from ts_transformer.tests.post_support import categories, finals, scene_artefact, straight_in, train_noon
from ts_transformer.tests.support import INSTRUCTION_STEP_S

DELTA = 4.0


def _split(tmp_path, unflyable=None) -> SplitWindows:
    """Three train flights onto 09 in a stream 120 s apart and one far later, as the windows of one split; by method
    the flights it cannot fly (``unflyable``, none by default)."""
    flights = {"train": [straight_in("KXXX:a", train_noon(0.0)), straight_in("KXXX:b", train_noon(120.0)),
                         straight_in("KXXX:c", train_noon(242.0)), straight_in("KXXX:far", train_noon(7_200.0))]}
    spec = scene_artefact(tmp_path / "art", flights, interval_s=DELTA)
    geometries = load_candidates(tmp_path / "art")
    scenes, signals = airport_scenes(tmp_path / "art", "train", spec, DELTA, geometries, categories)
    windows = commandable_windows(scenes, dict(enumerate(signals)), split_not_commandable(tmp_path / "art", "train", signals))
    geometry = geometries["KXXX"]
    return SplitWindows(Anchors(windows), {s.dataset_id: s for s in signals}, {"KXXX": airport_separation(geometry)},
                        {"KXXX": finals(geometry)}, INSTRUCTION_STEP_S, unflyable or {})


@pytest.fixture
def split(tmp_path):
    return _split(tmp_path)


def test_a_window_of_every_kind_is_rebuilt_from_its_record(split):
    """D295: a window's record (`window_record`) rebuilds the same window of each kind — real, A (the inserted flight and
    its shift), D (the moved leader and its shift), B (the start's move), compressed and compressed further (c) — with
    the same commanded aircraft, chosen again on the rebuilt scene; the record survives JSON."""
    c = split.anchor("KXXX:c")
    shaped = {"real": c, "A": inserted(c, "KXXX:far", -7_000.0), "D": leader_moved(c, "KXXX:b", -8.0),
              "B": moved_start(c, StartMove(5.0, 30.0, 1.05)), "compressed": compressed_by(c, 0.9),
              FURTHER: compressed_by(c, 0.7)}
    for kind, window in shaped.items():
        record = json.loads(json.dumps(window_record(split.window_of(window, 300.0))))
        assert record["kind"] == kind
        assert window_record(rebuilt(split, record)) == record


def test_a_record_the_code_does_not_build_again_is_refused_by_name(split):
    """D295: a record whose window the code builds otherwise (other commanded aircraft than its window's) or of an
    unknown kind or anchor is refused by name, never read as another window."""
    record = window_record(split.window_of(compressed_by(split.anchor("KXXX:c"), 0.9), 300.0))
    with pytest.raises(ValueError, match="differs in"):
        rebuilt(split, {**record, "commanded": record["commanded"][:1], "shifts_s": [0.0],
                        **({"given_rows": [0]} if "given_rows" in record else {})})
    with pytest.raises(ValueError, match="kind is real or one of"):
        rebuilt(split, {**record, "kind": "E"})
    with pytest.raises(KeyError, match="no anchor"):
        rebuilt(split, {**record, "anchor": "KXXX:none"})


def test_a_round_record_keeping_some_of_the_commanded_aircraft_is_rebuilt_as_drawn(split):
    """A stage D round's record keeps the aircraft the two-tier model flies (`campaign.flyable.flown`): rebuilt with
    the layer's commanded aircraft and only the record's kept (`rebuilt_as_drawn`), never by `rebuilt`, which refuses
    it; a record keeping a flight the layer would not command is refused by name."""
    from dataclasses import replace

    window = split.window_of(split.anchor("KXXX:a"), 300.0)
    assert [r.key for r in window.commanded_all] == ["KXXX:a", "KXXX:b", "KXXX:c"]
    kept = window_record(replace(window, joined=window.joined[1:]))               # b is not flown
    assert window_record(rebuilt_as_drawn(split, kept)) == kept
    with pytest.raises(ValueError, match="differs in"):
        rebuilt(split, kept)
    with pytest.raises(ValueError, match="differs in"):
        rebuilt_as_drawn(split, {**kept, "commanded": ["KXXX:a", "KXXX:far"]})


def test_the_lists_are_drawn_by_their_seed_and_augment_the_real_lists_windows(split):
    """D295: the real list is the readouts' rule (each airport and span N windows, none left out); the augmented
    list builds each kind from the real list's windows of its airport and span, at most one of a kind an anchor, and
    counts a kind that admits no window; the same seed draws the same records. ENOUGH (the user, 2026-11-15): a group
    with fewer than N windows is refused by name, never written short."""
    real, _ = real_list(split, seed=7, spans_s=[300.0], per_airport=4)
    assert len(real) == 4 and all(w.span_s == 300.0 for w in real)
    augmented, drawn = augmented_list(split, real, seed=7, per_airport=1)
    assert {kind for kind in drawn["KXXX"]["300"]} == set(AUGMENTED_KINDS)
    assert len(augmented) == len(AUGMENTED_KINDS)
    assert all(count["kept"] == 1 for count in drawn["KXXX"]["300"].values())
    with pytest.raises(ValueError, match="real list holds fewer than 5 windows"):
        real_list(split, seed=7, spans_s=[300.0], per_airport=5)
    with pytest.raises(ValueError, match="augmented list holds fewer than 5 windows"):   # one a kind an anchor
        augmented_list(split, real, seed=7, per_airport=5)
    for place, window in augmented:
        assert window.commanded.key == real[place].commanded.key and window.span_s == real[place].span_s
    pairs = [(place, window_record(w)["kind"]) for place, w in augmented]
    assert len(pairs) == len(set(pairs))
    again, _ = augmented_list(split, real_list(split, seed=7, spans_s=[300.0], per_airport=4)[0], seed=7,
                              per_airport=1)
    assert [window_record(w) for _, w in again] == [window_record(w) for _, w in augmented]
    with pytest.raises(ValueError, match="augmented kinds"):
        augmented_list(split, real, seed=7, kinds=["E"], per_airport=1)
    with pytest.raises(ValueError, match="at least one window"):
        augmented_list(split, real, seed=7, per_airport=0)


def test_a_window_with_an_aircraft_a_method_cannot_fly_is_left_out_and_counted_by_method(tmp_path):
    """The architecture plan, step 4 (requirement 8): a window is kept only when every method can fly every commanded
    aircraft of it; one that holds a flight a method cannot fly is left out, counted as ``"<method>: <reason>"``; the
    rule of a loss at the start is counted apart (`OPENS_INSIDE_LOSS`)."""
    split = _split(tmp_path, {"two_tier": {"KXXX:b": "no closed-loop sentence at Δ"}, "optimizer": {}})
    c = split.anchor("KXXX:c")
    with_b = split.window_of(c, 300.0)                                   # a and b taken over at c's t0
    assert "KXXX:b" in [r.key for r in with_b.commanded_all]
    assert "two_tier: no closed-loop sentence at Δ" in split.left_out_by(with_b)
    alone = split.window_of(split.anchor("KXXX:far"), 300.0)
    assert [r.key for r in alone.commanded_all] == ["KXXX:far"] and split.left_out_by(alone) == []
    real, _ = real_list(split, seed=7, spans_s=[300.0], per_airport=1)
    assert [w.commanded.key for w in real] == ["KXXX:far"]
    with pytest.raises(ValueError, match="'two_tier: no closed-loop sentence at Δ': 3"):    # every window drawn
        real_list(split, seed=7, spans_s=[300.0], per_airport=2)


def test_the_runner_draws_the_test_days_only_when_asked(tmp_path, monkeypatch, capsys):
    """C32 (the user, 2026-11-16): `fixed_windows` draws the val days by default; ``--test`` draws a test artefact's
    days and nothing else, and a test artefact is refused without it; a split the artefact lacks is refused."""
    from ts_transformer.experiments import fixed_windows

    scene_artefact(tmp_path / "art", {"train": [straight_in("KXXX:a", train_noon(0.0))]}, interval_s=DELTA)
    base = ["--instructions", str(tmp_path / "art"), "--interval-s", "4", "--out", str(tmp_path / "out")]
    for args, refusal in ((["--test"], "no test artefact"), (["--split", "nosuch"], "has no nosuch split")):
        with pytest.raises(SystemExit):
            fixed_windows.main([*base, *args])
        assert refusal in capsys.readouterr().err
    monkeypatch.setattr(fixed_windows, "opened_from", lambda instructions: tmp_path / "source")
    with pytest.raises(SystemExit):
        fixed_windows.main(base)
    assert "drawn only with --test" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_runner_names_the_flights_without_a_sentence_as_the_two_tier_models_and_none_as_the_optimizers(split):
    """`test_window_set.unflyable`: the two-tier model cannot fly a flight that may be commanded without a closed-loop
    sentence at Δ; the optimizer flies every flight that may be commanded (rule 1)."""
    from ts_transformer.campaign import test_window_set

    windows = [w for items in split.anchors.by_airport.values() for w in items]
    b = split.anchor("KXXX:b").signal_index
    got = test_window_set.unflyable(windows, {w.signal_index for w in windows} - {b})
    assert got == {"two_tier": {"KXXX:b": test_window_set.NO_SENTENCE}, "optimizer": {}}


@pytest.mark.parametrize("test", [False, True])
def test_the_runner_writes_the_real_list_alone_without_augmented_windows(split, tmp_path, monkeypatch, test):
    """The user, 2026-11-15 (KAUS: its real windows alone): ``--augmented-per-airport 0`` writes the real list and a
    checksum of it, and no augmented list; the list names the split it was drawn from (val by default, test with
    ``--test``). The artefact stood in for by the fixture's split."""
    from ts_transformer.experiments import fixed_windows

    anchors = [w for windows in split.anchors.by_airport.values() for w in windows]
    drawn = []
    monkeypatch.setattr(fixed_windows, "artefact_splits",
                        lambda instructions: ("test",) if test else ("train", "select", "val"))
    monkeypatch.setattr(fixed_windows, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(fixed_windows, "opened_from", lambda instructions: tmp_path / "source" if test else None)
    monkeypatch.setattr(fixed_windows, "drawn_split",
                        lambda _i, name, *a: drawn.append(name) or (split, anchors, {"two_tier": {}}, "sha"))
    out = tmp_path / "set"
    assert fixed_windows.main(["--instructions", str(tmp_path / "art"), "--interval-s", "4", "--out", str(out),
                               "--spans-min", "5", "--per-airport", "1", "--augmented-per-airport", "0",
                               *(["--test"] if test else [])]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["SHA256SUMS", "real.json"]
    assert [line.split()[1] for line in (out / "SHA256SUMS").read_text().splitlines()] == ["real.json"]
    written = json.loads((out / "real.json").read_text())
    assert len(written["windows"]) == 1 and written["split"] == drawn[0] == ("test" if test else "val")
    assert written["recorded_traffic"] == {"level": "arrivals", "artefact": None, "judge": None}      # every set's before the setting


def test_a_set_of_another_recorded_traffic_records_its_level_and_its_readers_fly_it(split, tmp_path, monkeypatch):
    """``--recorded-traffic`` (design recorded_traffic_kinds.md S5): the set is drawn on scenes of that level and its
    header records it; a reader replaying arrivals only (the evaluation's methods) refuses it."""
    from ts_transformer.experiments import fixed_windows
    from traffic_windows.traffic_levels import RecordedTraffic, refuse_above_arrivals, set_traffic

    anchors = [w for windows in split.anchors.by_airport.values() for w in windows]
    drawn = []
    monkeypatch.setattr(fixed_windows, "artefact_splits", lambda instructions: ("train", "select", "val"))
    monkeypatch.setattr(fixed_windows, "git_state", lambda: {"head": "x", "dirty": False})
    monkeypatch.setattr(fixed_windows, "opened_from", lambda instructions: None)
    monkeypatch.setattr(fixed_windows, "drawn_split",
                        lambda _i, name, *a: drawn.append(a[-1]) or (split, anchors, {"two_tier": {}}, "sha"))
    out, artefact = tmp_path / "set", tmp_path / "recorded"
    assert fixed_windows.main(["--instructions", str(tmp_path / "art"), "--interval-s", "4", "--out", str(out),
                               "--spans-min", "5", "--per-airport", "1", "--augmented-per-airport", "0",
                               "--recorded-traffic", "departures", "--recorded-traffic-artefact", str(artefact)]) == 0
    header = json.loads((out / "real.json").read_text())
    assert drawn == [RecordedTraffic("departures", str(artefact))] == [set_traffic(header)]
    with pytest.raises(SystemExit, match="replays recorded arrivals only"):
        refuse_above_arrivals(set_traffic(header), "evaluation.windows")
    with pytest.raises(ValueError, match="above 'arrivals' and only there"):
        fixed_windows.main(["--instructions", str(tmp_path / "art"), "--interval-s", "4", "--out", str(tmp_path / "x"),
                            "--recorded-traffic", "all"])
