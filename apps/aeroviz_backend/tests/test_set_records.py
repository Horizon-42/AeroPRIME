"""The set records runner (`autopilot_segment/set_records.py`): a flight a variant holds twice goes for its second time
into the variant's repeat variant, and a category's block counts every item (one not recorded does not pass) and reads
a flight graded again on the runway it crossed by that verdict. The flying itself is the live segments' (their tests)
and is checked against the set in every run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from landing_judge import Outcome

from aeroviz_backend.autopilot_segment.set_records import (
    NO_REFERENCE, NO_STATE, REPEATED, Item, block, unrecorded, with_repeats,
)


def _item(variant: str, dataset_id: str, split: str = "select") -> Item:
    return Item(variant, f"label {variant}", split, dataset_id, setup=lambda: None, detail={})


def test_a_flight_held_twice_in_a_variant_goes_into_its_repeat_variant():
    items = with_repeats([_item("round_1_real", "a"), _item("round_1_real", "b"), _item("round_1_real", "a"),
                          _item("round_start_real", "a"), _item("round_1_real", "a", split="train")])
    assert [(item.variant, item.dataset_id, item.split) for item in items] == [
        ("round_1_real", "a", "select"), ("round_1_real", "b", "select"), ("round_1_real" + REPEATED, "a", "select"),
        ("round_start_real", "a", "select"), ("round_1_real", "a", "train")]
    assert items[2].label == "label round_1_real · repeated flights"
    with pytest.raises(ValueError, match="three times"):
        with_repeats([_item("v", "a")] * 3)


def test_a_block_counts_every_item_and_reads_the_landed_runway_verdict():
    rows = [{"recorded": True, "stem": "a", "outcome": "landed", "ade_m": 100.0, "fde_m": 10.0},
            {"recorded": True, "stem": "b", "outcome": "landed", "ade_m": 300.0, "fde_m": 30.0},
            {"recorded": False, "unrecorded": NO_STATE, "stem": None, "outcome": "dynamics_failure", "ade_m": None,
             "fde_m": None},
            {"recorded": True, "stem": "c", "outcome": "lost_separation", "ade_m": 200.0, "fde_m": 20.0}]
    verdicts = {"a": "pass", "b": "fail", "c": "fail"}
    result = block(rows, verdicts, landed={"b": "pass"})
    assert (result["items"], result["recorded"], result["pass_rate"], result["pass_rate_landed_runway"]) == (
        4, 3, 0.25, 0.5)
    assert result["verdicts"] == {"fail": 2, "pass": 1}
    assert result["graded_again"] == {"items": 1, "verdicts": {"pass": 1}}
    assert result["outcomes"] == {"dynamics_failure": 1, "landed": 2, "lost_separation": 1}
    assert result["unrecorded"] == {NO_STATE: 1}
    assert (result["ade_m"]["median"], result["fde_m"]["count"]) == (200.0, 3)


def test_an_item_with_no_first_state_or_no_observed_row_after_its_start_is_not_recorded():
    landed = Outcome(outcome="landed", end_row=200, crossing=None, limits={})
    failed = Outcome(outcome="dynamics_failure", end_row=1, crossing=None, limits={})
    assert unrecorded(landed, anchor=100, observed_rows=150) is None
    assert unrecorded(failed, anchor=100, observed_rows=150) == NO_STATE
    # taken over at its last observed row: nothing after its start to compare with
    assert unrecorded(landed, anchor=149, observed_rows=150) == NO_REFERENCE
    assert unrecorded(landed, anchor=148, observed_rows=150) is None


def test_a_window_item_is_referenced_by_its_unmoved_observed_flight_and_flown_from_its_takeover(monkeypatch):
    """The record's reference is the set's observed flight, never the moved one (`moved_start`), and a taken-over
    aircraft's batch is `taken_over`'s for its K given Δ rows (the anchor its first row): the run's checks compare the
    flown track only, not these."""
    from aeroviz_backend.autopilot_segment import set_records

    observed = object()
    flown_set = SimpleNamespace(batch=SimpleNamespace(observed=[observed]), inputs="inputs", sentences=["sentence"],
                                position={"X": 0})
    service = SimpleNamespace(set_flown=lambda *args: flown_set)
    moved = SimpleNamespace(observed=["moved"], sentences=[SimpleNamespace(first_row=8)])
    over = SimpleNamespace(observed=["moved"], sentences=[SimpleNamespace(first_row=12)],
                           inputs=lambda *args: "over inputs")
    calls = []
    monkeypatch.setattr(set_records, "moved_start", lambda batch, j, move, params: (moved, "moved inputs"))
    monkeypatch.setattr(set_records, "on_words", lambda batch, j, sentence, grid, words: (batch, sentence))

    def taken(batch, j, sentence, grid, given, words):
        calls.append(given)
        return over, sentence

    monkeypatch.setattr(set_records, "taken_over", taken)
    still = {"turnDeg": 0.0, "heightM": 0.0, "speedScale": 1.0}
    turned = {"turnDeg": 20.0, "heightM": 0.0, "speedScale": 1.0}
    said = {"round": 1, "words": [[0, 0, 0, 0, 0]], "outcome": "landed", "track": {"lastCycle": 10}}
    sample = {"model": {"rowIntervalS": 4.0, "settings": {}},
              "flights": [{"datasetId": "X", "split": "select", "closedLoop": {"4": {"flownFromRow": 8}}}],
              "windows": [{"kind": "B", "rounds": [{"round": 1, "losses": []}],
                           "commanded": [{"datasetId": "X", "startMove": turned, "shiftS": None, "firstStepS": 16.0,
                                          "rounds": [{**said, "flownFromRow": 8}]}]},
                          {"kind": "real", "rounds": [{"round": 1, "losses": []}],
                           "commanded": [{"datasetId": "X", "startMove": still, "shiftS": None, "firstStepS": 16.0,
                                          "rounds": [{**said, "flownFromRow": 12}]}]}]}
    words = SimpleNamespace(spec=SimpleNamespace(step_s=2.0))
    params = SimpleNamespace(start_rule="rule", airframe="airframe")
    moved_item, over_item = set_records.window_items(sample, service, ("instructions", params, words))
    batch, inputs, _, _, stop, reference = moved_item.setup()
    assert (batch, inputs, stop, moved_item.detail["startMoved"]) == (moved, "moved inputs", None, True)
    assert reference is observed
    batch, inputs, _, _, _, reference = over_item.setup()
    # 12 − 8 state rows = 2 Δ rows of 4 s on 2 s rows
    assert (calls, batch, inputs, over_item.detail["takenOverRows"]) == ([2], over, "over inputs", 2)
    assert reference is observed


def test_an_aircraft_s_loss_is_on_its_record_s_clock_from_its_first_predicted_step():
    """A loss's ``timeS`` and ``firstStepS`` are on the window's clock; the record starts at the first predicted step, its
    given rows later when taken over. Only a loss the aircraft answered for counts (not one it was only in), of the round
    asked. ``firstStepS`` − ``joinS`` (18 s here) plays no part: the aircraft's row 0 need not be its series' row 0."""
    from aeroviz_backend.autopilot_segment.set_records import answered_on_record_s

    window = {"rounds": [{"round": 1, "losses": [{"timeS": 300.0, "aircraft": ["X", "Y"], "answering": ["Y"]},
                                                 {"timeS": 340.0, "aircraft": ["X", "Y"], "answering": ["X"]},
                                                 {"timeS": 320.0, "aircraft": ["X", "Z"], "answering": ["X", "Z"]}]},
                         {"round": 2, "losses": []}]}
    x, y = {"datasetId": "X", "joinS": 64.0, "firstStepS": 82.0}, {"datasetId": "Y", "joinS": 0.0, "firstStepS": 18.0}
    assert answered_on_record_s(window, x, 1, 0.0) == 238.0
    assert answered_on_record_s(window, x, 1, 16.0) == 222.0          # taken over: 2 Δ rows of 8 s given
    assert answered_on_record_s(window, y, 1, 0.0) == 282.0
    assert answered_on_record_s(window, x, 2, 0.0) is None
    with pytest.raises(ValueError, match="0 ends of round 3"):
        answered_on_record_s(window, x, 3, 0.0)


def test_a_loss_on_the_record_is_on_the_record_s_clock_and_the_file_must_name_the_sample_s_windows(tmp_path):
    """The qualitative cases' time is on the window's clock: less the aircraft's first predicted step and its given rows.
    A file of another set, airport or window list is refused by name."""
    import json

    from aeroviz_backend.autopilot_segment.set_records import (
        RECORDED_LOSSES_SCHEMA, Item, recorded_losses_of, recorded_on_record_s,
    )

    sample = {"windows": [{"commanded": [{"datasetId": "X", "firstStepS": 82.0}, {"datasetId": "Y", "firstStepS": 18.0}]}]}
    losses = [{"X": 300.0, "Y": None}]
    item = lambda key, rows: Item("v", "v", "select", key, lambda: None, {"window": 0, "takenOverRows": rows})  # noqa: E731
    assert recorded_on_record_s(sample, losses, item("X", 0), 8.0) == 218.0
    assert recorded_on_record_s(sample, losses, item("X", 2), 8.0) == 202.0
    assert recorded_on_record_s(sample, losses, item("Y", 0), 8.0) is None
    path = tmp_path / "recorded_losses.json"
    path.write_text(json.dumps({"schema": RECORDED_LOSSES_SCHEMA, "sets": {"s": {"KXXX": losses}}}))
    assert recorded_losses_of(path, "s", "KXXX", sample) == losses
    with pytest.raises(ValueError, match="no windows of set t at KXXX"):
        recorded_losses_of(path, "t", "KXXX", sample)
    with pytest.raises(ValueError, match="not the sample's windows"):
        recorded_losses_of(path, "s", "KXXX", {"windows": sample["windows"] * 2})
    path.write_text(json.dumps({"schema": "other", "sets": {}}))
    with pytest.raises(ValueError, match="schema 'other'"):
        recorded_losses_of(path, "s", "KXXX", sample)


def test_a_varied_set_s_window_item_flies_its_flight_at_its_campaign_s_draw(monkeypatch):
    """A window set of a campaign with an executor variation (`window.set_variation`): its items carry it and
    `fly_item` flies each flight at that flight's draw (`VariationSetting.flight` by its dataset id), as the export's
    loop flew it."""
    from aeroviz_backend.autopilot_segment import set_records
    from executor.variation import VariationSetting
    from ts_transformer.tests.test_autopilot import _params

    flown_set = SimpleNamespace(batch=SimpleNamespace(observed=["observed"]), inputs="inputs", sentences=["sentence"],
                                position={"X": 0})
    monkeypatch.setattr(set_records, "on_words", lambda batch, j, sentence, grid, words: (batch, sentence))
    still = {"turnDeg": 0.0, "heightM": 0.0, "speedScale": 1.0}
    said = {"round": 1, "words": [[0, 0, 0, 0, 0]], "outcome": "landed", "track": {"lastCycle": 10}}
    sample = {"model": {"rowIntervalS": 4.0, "settings": {"executor_variation": {"seed": 3, "floor": 0.7}}},
              "flights": [{"datasetId": "X", "split": "select", "closedLoop": {"4": {"flownFromRow": 8}}}],
              "windows": [{"kind": "real", "rounds": [{"round": 1, "losses": []}],
                           "commanded": [{"datasetId": "X", "startMove": still, "shiftS": None, "firstStepS": 16.0,
                                          "rounds": [{**said, "flownFromRow": 8}]}]}]}
    params = _params()
    (item,) = set_records.window_items(sample, SimpleNamespace(set_flown=lambda *args: flown_set),
                                       ("instructions", params, SimpleNamespace(spec=SimpleNamespace(step_s=2.0))))
    assert item.variation == VariationSetting(3, 0.7)
    flown_with = []

    def fly_single(batch, inputs, j, values, words, stop_cycle):
        flown_with.append(values)
        raise InterruptedError("enough")

    monkeypatch.setattr(set_records.training_flights, "fly_single", fly_single)
    with pytest.raises(InterruptedError):
        set_records.fly_item(item, params, None)
    assert flown_with == [VariationSetting(3, 0.7).flight(params, "X")] and flown_with[0] != params
