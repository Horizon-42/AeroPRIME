"""Free generation (prior design §12 B4; vocabulary §6 items 5, 6; D67, D68): the prior speaks, the executor flies
through the start of a closed loop, the judge decides — on a synthetic artefact of one flight (A26's test artefact)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from final_approach.fas_geometry import fas_course_geometry
from ts_transformer.prior import checkpoint as prior_checkpoint
from ts_transformer.autopilot.start import start_moved
from traffic_windows.motion import NO_MOVE
from ts_transformer.campaign.free_generation import speak_and_fly
from ts_transformer.campaign.speaking_loop import flight_numbers
from labeller.artefact import load_candidates, signals_flights
from vocabulary.grammar import apply
from vocabulary.words import COLUMNS, UNCHANGED
from traffic_windows.recorded import utc_s
from ts_transformer.prior.model import Prior, PriorConfig
from vocabulary.masks.procedure import Final
from ts_transformer.tests.support import MISSED_M
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from ts_transformer.tests import test_start

CPU = torch.device("cpu")


def real_key(record, runway, landing_time_utc):
    """``record`` with a flight key of the real format (`flight_scenarios.identity.flight_key`:
    ``<id>_<runway>_<icao24>_<landing time stamp>``) of ``runway`` and ``landing_time_utc``."""
    import re

    key = f"TST123_{runway}_a1b2c3_{re.sub(r'[^0-9TZ]', '', landing_time_utc)}"
    return {**record, "dataset_id": f"{record['airport']}:{key}", "runway": runway, "landing_time_utc": landing_time_utc}


def generate(tmp_path, monkeypatch, *, interval_s=4.0, seed=0, most=MOST_GO_AROUNDS, spy=None, speaking=False,
             procedure_rules="final"):
    """One flight of A26's synthetic artefact spoken and flown (`speak_and_fly`): ``(generated, stored, words,
    geometry)``; with ``speaking``, the `SpeakingLoop` flown to its end instead of the sentence ("start": at its first
    predicted step). Its record has a flight key of the real format (`real_key`). ``procedure_rules``: the procedure
    masks' rules (`PROCEDURE_RULES`)."""
    directory, words, batch, stored, _ = test_start._artefact(tmp_path, monkeypatch, interval_s)
    loop, order, observed = start_moved(directory, "train", interval_s, {0: stored}, tmp_path / "executor",
                                        {0: NO_MOVE}, most_go_arounds=most, device=CPU)
    geometries = load_candidates(directory)
    record = signals_flights(directory, "train")[0]
    geometry = geometries[record["airport"]]
    flights = {0: real_key(record, geometry.candidates[0].ident, record["landing_time_utc"])}
    if spy is not None:
        spy.update(flights=flights, geometry=geometry, stored=stored, words=words, batch=batch, directory=directory,
                   observed=observed)
    finals = {geometry.code: tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                                   for k, c in enumerate(geometry.candidates))}
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4, feedforward=64)).eval()
    if speaking:
        from ts_transformer.campaign.speaking_loop import SpeakingLoop

        loop_ = SpeakingLoop(model, loop, order, {0: stored}, observed, flights, geometries, finals, words,
                             interval_s=interval_s, variant="full", device=CPU, procedure_rules=procedure_rules)
        numbers = flight_numbers(seed, 0, 0)
        while loop_.observing:
            loop_.observe()
        if speaking == "start":                                   # at its first predicted step, for the caller
            return loop_, model
        while loop_.alive.any():
            loop_.step(numbers.random((1, len(COLUMNS))))
        return loop_, model
    (generated,) = speak_and_fly(model, loop, order, {0: stored}, observed, flights, geometries, finals, words,
                                 interval_s=interval_s, variant="full", numbers=[flight_numbers(seed, 0, 0)],
                                 device=CPU, procedure_rules=procedure_rules)
    return generated, stored, words, geometry


@pytest.mark.parametrize("interval_s", [2.0, 4.0])
def test_one_flight_spoken_and_flown_to_its_outcome(tmp_path, monkeypatch, interval_s):
    generated, stored, words, geometry = generate(tmp_path, monkeypatch, interval_s=interval_s)
    every = int(round(interval_s / words.spec.step_s))
    assert generated.outcome and len(generated.words) >= 1
    assert (generated.words[0] != UNCHANGED).all()                       # the first predicted step says every column
    state = None
    for row, words_row in enumerate(generated.words):                      # every row passes the grammar
        height = generated.states[(stored.rows.start + row) * every, 2] - geometry.elevation_m
        state = apply(state, words_row, float(height), words, len(geometry.candidates))
    # the observed rows, then the flown ones from the first predicted step; one row of states for each word row
    assert np.array_equal(generated.states[: stored.rows.start * every], stored.rows.states[: stored.rows.start * every])
    said_rows = (stored.rows.start + len(generated.words) - 1) * every + 1          # the states to the last row's start
    assert said_rows < len(generated.states) <= said_rows + every
    assert np.isfinite(generated.states[:said_rows]).all()
    assert generated.go_arounds <= MOST_GO_AROUNDS
    assert (len(generated.go_around_probability) == len(generated.words) == len(generated.on_final)
            == len(generated.go_around_permitted))
    assert generated.words.shape[1] == len(COLUMNS)


def test_the_same_seed_flies_the_same_sentence(tmp_path, monkeypatch):
    a, _, _, _ = generate(tmp_path / "a", monkeypatch, seed=3)
    b, _, _, _ = generate(tmp_path / "b", monkeypatch, seed=3)
    assert np.array_equal(a.words, b.words) and np.array_equal(a.states, b.states) and a.outcome == b.outcome


def test_a_loop_started_with_another_bound_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="D68"):
        generate(tmp_path, monkeypatch, most=1)


def test_the_readout_by_airport_and_stratum():
    from ts_transformer.campaign.free_generation import readout
    from ts_transformer.campaign.speaking_loop import Generated

    def sentence(index, outcome, words, go_arounds, probability, on_final):
        return Generated(index=index, given=0, words=np.array(words), word_probability=np.full(np.shape(words), 0.5),
                         states=np.zeros((1, 6)), outcome=outcome, crossing=None,
                         timed_out=outcome == "timeout", go_arounds=go_arounds,
                         go_around_probability=np.array(probability), go_around_permitted=np.ones(len(words), bool),
                         on_final=np.array(on_final), blocked={})

    u = UNCHANGED
    generated = [sentence(0, "landed", [[0, 1, 2, 1, 3], [u, 2, u, u, u]], 0, [0.0, 0.1], [False, True]),
                 sentence(0, "timeout", [[0, 1, 2, 1, 3], [-2, u, 4, 5, u]], 2, [0.0, 0.5], [False, False]),
                 sentence(1, "landed", [[1, 0, 2, 1, 3]], 0, [0.0], [True])]
    out = readout(generated, {0: "KXXX", 1: "KXXX"}, {0: "vectored", 1: "straight-in"},
                  {0: np.array([[0, 1, 2, 1, 3], [u, 3, u, u, u], [u, 4, u, u, u]]), 1: np.array([[1, 0, 2, 1, 3]])})
    vectored = out["KXXX"]["vectored"]
    assert vectored["sentences"] == 2 and vectored["outcomes"] == {"landed": 1, "timeout": 1}
    assert vectored["timed_out"] == 1 and vectored["go_arounds"] == 2 and vectored["at_the_bound"] == 1
    assert vectored["words_per_sentence"]["heading"] == 1.5 and vectored["labelled_words_per_sentence"]["heading"] == 3
    assert vectored["go_around_probability_on_final"] == {"rows": 1, "mean": pytest.approx(0.1)}
    assert out["KXXX"]["straight-in"]["go_around_probability_on_final"] == {"rows": 1, "mean": 0.0}


@pytest.mark.parametrize("interval_s", [2.0, 4.0, 8.0])
def test_the_loop_gives_the_speaker_the_rows_the_sentence_gives(tmp_path, monkeypatch, interval_s):
    """§7 item 2: every row the loop gives the speaker — observed and flown — is, bit for bit, the row `sentence_rows`
    gives the sentence it said, read back from the flight's words and states: the time, the motion from the 2 s row
    before, the words in force, the first predicted step."""
    from dataclasses import replace

    from vocabulary.interval import on_interval_rows
    from ts_transformer.prior.batch import collate
    from ts_transformer.prior.inputs import sentence_rows
    from ts_transformer.prior.speaker import Speaker

    rows = []
    observe, speak = Speaker.observe, Speaker.speak

    def observed(self, tensors, positions, extra=None):
        rows.append(tensors)
        return observe(self, tensors, positions, extra)

    def spoken(self, tensors, at, numbers, caller=None, extra=None, accept=None, column_masks=None):
        rows.append(tensors)
        return speak(self, tensors, at, numbers, caller, extra, accept, column_masks=column_masks)

    monkeypatch.setattr(Speaker, "observe", observed)
    monkeypatch.setattr(Speaker, "speak", spoken)
    spy = {}
    generated, stored, words, geometry = generate(tmp_path, monkeypatch, interval_s=interval_s, spy=spy)
    every = int(round(interval_s / words.spec.step_s))
    count = (stored.rows.start + len(generated.words) - 1) * every + 1
    sentence = replace(stored.rows, grid=generated.words.astype(np.int16), states=generated.states[:count],
                       on_interval=on_interval_rows(count, every))
    expected = collate([sentence_rows(sentence, spy["flights"][0], geometry, words, interval_s=interval_s,
                                      split="train", variant="full")], CPU)
    assert len(rows) == stored.rows.start + len(generated.words)
    for r, row in enumerate(rows):
        for name in row._fields:
            if name != "targets":
                assert torch.equal(getattr(row, name), getattr(expected.between(r, r + 1), name)), (r, name)


class FakeLoop:
    """A loop of flights that each fly on in a straight line and are done after ``ends[b]`` rows; once done, a flight's
    states are not a number (as an executor's can be, which flies a done flight on)."""

    def __init__(self, starts, ends, every, most):
        self.state = np.array(starts, dtype=np.float64)
        self.ends, self.every, self.most_go_arounds, self.row_cycles = np.array(ends), every, most, 2
        self.steps, self.halted = 0, np.zeros(len(starts), dtype=bool)
        self.join_ticks = np.zeros(len(starts), dtype=np.int64)        # every flight from the first tick (D150)
        self.given = np.zeros(len(starts), dtype=np.int64)             # no flight taken over (D232)
        cycles = 2 * every * self.ends - 1
        self.executor = type("E", (), {"time_limit_s": torch.tensor([600.0] * len(starts)),
                                       "done_cycle": torch.as_tensor(cycles)})()

    def rows(self):
        return self.state.copy()

    def step(self, words_row):
        flown = []
        for _ in range(self.every):
            self.state[:, 0] += 100.0
            self.state[self.steps >= self.ends] = np.nan
            flown.append(self.state.copy())
        self.steps += 1
        return np.stack(flown, axis=1), self.steps >= self.ends

    def halt(self, flights):
        self.halted |= flights

    def timed_out(self):
        return np.zeros(len(self.ends), dtype=bool)

    def outcome(self, b):
        return type("O", (), {"outcome": "crossed", "crossing": None})()


def test_flights_done_at_different_rows_end_apart_and_never_feed_a_state_that_is_not_a_number(tmp_path, monkeypatch):
    directory, words, _, stored, _ = test_start._artefact(tmp_path, monkeypatch, 4.0)
    record = signals_flights(directory, "train")[0]
    flights = {0: record, 1: {**record, "dataset_id": record["dataset_id"] + "B"}}
    geometries = load_candidates(directory)
    geometry = geometries[record["airport"]]
    finals = {geometry.code: tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                                   for k, c in enumerate(geometry.candidates))}
    first = stored.rows.states[stored.rows.start * 2]
    loop = FakeLoop([first, first], [3, 6], 2, MOST_GO_AROUNDS)
    from ts_transformer.campaign import speaking_loop as speaking
    from vocabulary.words import RUNWAY, RUNWAY_GO_AROUND

    class LateGoAround(speaking.Speaker):
        """Says "go-around" for flight 0 once it is done (row 3 on), after the executor has flown the row (`accept`):
        words the executor never hears."""

        def speak(self, row, at, numbers, caller=None, extra=None, accept=None, column_masks=None):
            made.append(self)
            said = super().speak(row, at, numbers, caller, extra, accept, column_masks=column_masks)
            if len(self.go_around_probability) > 3 and self.go_arounds[0] < MOST_GO_AROUNDS:
                said[0, RUNWAY] = RUNWAY_GO_AROUND
                self._go_arounds[0] += 1
            return said

    made = []
    monkeypatch.setattr(speaking, "Speaker", LateGoAround)
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4, feedforward=64)).eval()
    observed = stored.rows.states[: stored.rows.start * 2]
    a, b = speak_and_fly(model, loop, [0, 1], {0: stored, 1: stored}, {0: observed, 1: observed}, flights, geometries,
                         finals, words, interval_s=4.0, variant="full",
                         numbers=[flight_numbers(1, 0, i) for i in (0, 1)], device=CPU)
    assert (len(a.words), len(b.words)) == (3, 6)
    # its own words' go-arounds, none of those said after it was done
    assert a.go_arounds == int((a.words[:, RUNWAY] == RUNWAY_GO_AROUND).sum()) < made[0].go_arounds[0]
    assert loop.halted.all()
    assert np.isfinite(a.states).all() and np.isfinite(b.states).all()   # trimmed to the row each was done in
    assert len(a.states) == (stored.rows.start + 3) * 2 + 1 and len(b.states) == (stored.rows.start + 6) * 2 + 1


def test_the_runner_writes_its_sentences_and_readout(tmp_path, monkeypatch, capsys):
    """`main` on A26's synthetic artefact: every live root replaced (the CIFP finals and digests, the closed-loop
    check), a prior written as `prior_train` writes one; two samples of the one flight, the files read back. The
    flight's stored outcome is set to a landing and its generated ones are not: the readout puts it inside the prior's
    selection by the stored outcome (D75)."""
    import dataclasses
    import json

    from ts_transformer.experiments import prior_free_generation as runner
    from ts_transformer.campaign import free_generation
    from io_utils import file_sha256
    from ts_transformer.prior import checkpoint as opening
    from ts_transformer.prior.checkpoint import CHECKPOINT_SCHEMA, save_checkpoint
    from vocabulary.masks.procedure import PROCEDURE_MASKS
    from ts_transformer.prior.source import opening_identity

    directory, words, _, stored, _ = test_start._artefact(tmp_path, monkeypatch, 4.0)
    flight = signals_flights(directory, "train")[0]
    geometry = load_candidates(directory)[flight["airport"]]
    # a one-split artefact: the identity a checkpoint opens on, and no sentence file's sha256 or count (D63)
    identity = {**opening_identity(directory, 4.0, "landed"), "selection": {"rule": "landed", "counts": {}}}
    digests = {geometry.code: {c.ident: "0" * 64 for c in geometry.candidates}}
    checked = []
    # the prior opens through `checkpoint.open_prior`: its live roots replaced there
    monkeypatch.setattr(runner, "open_closed_loop", lambda *given: checked.append(given) or (None, {}, None))
    monkeypatch.setattr(opening, "procedure_digests", lambda geometries, root: digests)
    read = runner.closed_loop_sentences
    monkeypatch.setattr(runner, "closed_loop_sentences", lambda *given: {
        index: dataclasses.replace(sentence, withheld=dataclasses.replace(sentence.withheld, outcome="landed"))
        for index, sentence in read(*given).items()})
    monkeypatch.setattr(runner, "airport_finals", lambda g: tuple(Final(g, k, 9_000.0, fas_course_geometry(c.length_m),
                                                                        (), MISSED_M) for k, c in enumerate(g.candidates)))
    prior = tmp_path / "prior"
    prior.mkdir()
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4, feedforward=64))
    save_checkpoint(prior / "checkpoint.pt", model, model.state_dict(), identity=identity,
                    run={"airports": [geometry.code], "held_out": None, "sample": None}, train_config={})
    (prior / "config.json").write_text(json.dumps({"schema": CHECKPOINT_SCHEMA, "identity": identity}))
    (prior / "procedure_masks.json").write_text(json.dumps({
        "set": PROCEDURE_MASKS, "checkpoint_sha256": file_sha256(prior / "checkpoint.pt"), "procedure_data": digests}))
    out = tmp_path / "readout"
    argv = ["--prior", str(prior), "--instructions", str(directory), "--executor", str(tmp_path / "executor"),
            "--split", "train", "--per-airport", "1", "--samples", "2", "--device", "cpu", "--out", str(out), "--smoke"]
    assert runner.main(argv) == 0
    assert checked == [(directory, tmp_path / "executor")]
    # a step started early (`--gate`): its checks first, then its turn, before the prior run is read; at its turn it
    # gives what a step started at its turn gives
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with pytest.raises(SystemExit, match="stopped before this step's turn"):
        runner.main(["--prior", str(tmp_path / "none"), *argv[2:-3], "--out", str(tmp_path / "early"), "--smoke", "--gate"])
    assert len(checked) == 2 and not (tmp_path / "early").exists()
    monkeypatch.setattr("sys.stdin", io.StringIO("go\n"))
    assert runner.main([*argv[:-3], "--out", str(tmp_path / "early"), "--smoke", "--gate"]) == 0
    with np.load(out / "sentences.npz") as now, np.load(tmp_path / "early" / "sentences.npz") as early:
        assert all(np.array_equal(now[key], early[key]) for key in now.files)
    # D119: the options are checked before the val read is claimed — an airport not of the artefact claims nothing
    monkeypatch.setattr(runner, "git_state", lambda: {"head": "test", "dirty": False})
    (tmp_path / "stopped").mkdir()                       # what a run stopped while writing leaves (D119)
    with pytest.raises(ValueError, match="a run that stopped"):
        runner.main([*argv[:-3], "--out", str(tmp_path / "stopped"), "--smoke"])
    for wrong in (["--airports", "KZZZ"], ["--chunk", "0"], ["--samples", "0"], ["--per-airport", "0"], ["--seed", "-1"],
                  ["--airports", geometry.code, geometry.code]):
        with pytest.raises(SystemExit):
            runner.main([*argv[:6], "--split", "val", *wrong, "--device", "cpu", "--out", str(tmp_path / "val")])
    assert not list(prior.glob("val_read_*"))
    rows = [json.loads(line) for line in (out / "sentences.jsonl").read_text().splitlines()]
    assert [r["sample"] for r in rows] == [0, 1] and {r["index"] for r in rows} == {0}
    with np.load(out / "sentences.npz") as arrays:
        assert arrays["offsets"][-1] == len(arrays["words"]) == sum(r["rows"] for r in rows)
    # B6: read back by the format's reader, each sentence with the words the procedure masks blocked at each of its rows
    from vocabulary.grammar import column_words
    from vocabulary.masks.procedure import ProcedureMasks

    _, read_back = free_generation.read_sentences(out)
    assert [(s.index, s.sample) for s in read_back] == [(0, 0), (0, 1)] and [s.row for s in read_back] == rows
    for s in read_back:
        assert len(s.words) == s.row["rows"] and set(s.blocked) == set(ProcedureMasks.columns)
        assert s.word_probability.shape == s.words.shape and ((s.word_probability > 0.0) & (s.word_probability <= 1.0)).all()
        for column, mask in s.blocked.items():
            classes = list(column_words(column, words, len(geometry.candidates)))
            assert mask.shape == (len(s.words), len(classes))
            assert not any(mask[r, classes.index(int(s.words[r, column]))] for r in range(len(s.words)))
    config = json.loads((out / "config.json").read_text())
    assert "checks" not in config and config["chunk"] == 400 and config["identity"] == identity
    assert config["selection"] == "landed"                             # the prior's own rule (D75)
    assert config["procedure_rules"] == "final"                        # rules 1–3 unless --procedure-rules
    assert config["checkpoint_sha256"] == file_sha256(prior / "checkpoint.pt")
    readout = json.loads((out / "readout.json").read_text())
    # the draw takes only flights inside the prior's selection (`draw_inside`); the readout keeps the outside sides,
    # empty; the stored outcome decides, not the generated one (D75)
    assert all(r["outcome"] != "landed" for r in rows)
    assert readout["selection"] == "landed" and readout["outside_outcome"] == readout["outside_fault"] == {}
    (stratum,) = readout["inside"][geometry.code]
    assert readout["inside"][geometry.code][stratum]["sentences"] == 2
    # D111: a flight marked as having a faulty track is outside the selection, so it is never drawn — with no other
    # flight inside, the run is refused and writes nothing
    monkeypatch.setattr(runner, "faulty_flights", lambda d, split: {0: ("a fault",)})
    with pytest.raises(SystemExit):
        runner.main([*argv[:-2], str(tmp_path / "marked"), "--smoke"])
    assert not (tmp_path / "marked").exists()
    monkeypatch.setattr(runner, "faulty_flights", lambda d, split: {})
    with pytest.raises(ValueError, match="never overwritten"):
        runner.main(argv)                                              # never over an existing readout
    smoke_on_val = [*argv[:-1]]
    smoke_on_val[smoke_on_val.index("train")] = "val"
    smoke_on_val[smoke_on_val.index(str(out))] = str(tmp_path / "val")
    with pytest.raises(SystemExit):                                    # a smoke never reads the val days (D85)
        runner.main([*smoke_on_val, "--smoke"])
    assert not list(prior.glob("val_read_*"))
    # D85, D119: nothing of val is read before the claim (this artefact has no val days: the run stops at the first read)
    from ts_transformer.tests.test_prior_validation import val_reads_after_the_claim

    reads = val_reads_after_the_claim(monkeypatch, runner)
    with pytest.raises(Exception):
        runner.main([*argv[:6], "--split", "val", "--per-airport", "1", "--device", "cpu", "--out", str(tmp_path / "val")])
    assert reads and all(after for _, after in reads), reads
    for airports in (["KZZZ"], [geometry.code, "KZZZ"]):
        with pytest.raises(SystemExit):                                # an airport not the artefact's
            runner.main([*argv[:-3], "--airports", *airports, "--out", str(tmp_path / "unknown"), "--smoke"])
    # D119, D128: the val branch to its end — the artefact's train flight read as the val days' (it has none). The read
    # claimed above stopped at its first read of val: a rerun with other options is refused, with the same ones it runs
    claim = prior / "val_read_prior_free_generation.json"
    for name in ("closed_loop_sentences", "signals_flights", "faulty_flights", "start_moved"):
        monkeypatch.setattr(runner, name, lambda directory, split, *given, _real=getattr(runner, name), **named:
                            _real(directory, "train" if split == "val" else split, *given, **named))
    recounts = []
    monkeypatch.setattr(runner, "require_selection_of", lambda *given: recounts.append((given[-1], claim.exists())))
    val = [*argv[:6], "--split", "val", "--per-airport", "1", "--device", "cpu", "--out", str(tmp_path / "val")]
    assert json.loads(claim.read_text())["options"] == {
        "airports": [geometry.code], "per_airport": 1, "samples": 2, "seed": 1337, "chunk": 400, "device": "cpu",
        "temperature": free_generation.TEMPERATURE, "most_go_arounds": MOST_GO_AROUNDS,
        "procedure_rules": "final"}
    capsys.readouterr()
    with pytest.raises(ValueError, match=r"other \['samples'\]"):
        runner.main([*val, "--samples", "1"])
    spend = prior_checkpoint.spend_validation_claim

    def killed(*given):
        raise KeyboardInterrupt("killed between the readout and the spent mark")

    monkeypatch.setattr(prior_checkpoint, "spend_validation_claim", killed)
    with pytest.raises(KeyboardInterrupt):
        runner.main(val)
    assert (tmp_path / "val" / "readout.json").exists() and "spent_utc" not in json.loads(claim.read_text())
    assert recounts == [("val", True)]                                 # the recount after the claim
    monkeypatch.setattr(prior_checkpoint, "spend_validation_claim", spend)
    with pytest.raises(ValueError, match="never overwritten"):     # the readout found written: marked spent first
        runner.main(val)
    assert "spent_utc" in json.loads(claim.read_text())
    (tmp_path / "val").rename(tmp_path / "val_archived")               # moved away: the read stays spent
    with pytest.raises(ValueError, match="read by prior_free_generation already"):
        runner.main(val)
    # C32 (the user, 2026-11-07): the test days are read from a test artefact only, never by a smoke, once a model:
    # claimed before the read, spent once the readout is written
    from labeller import test_reads

    test = [*argv[:6], "--split", "test", "--per-airport", "1", "--device", "cpu", "--out", str(tmp_path / "test")]
    with pytest.raises(SystemExit):
        runner.main([*test, "--smoke"])
    with pytest.raises(ValueError, match="not a test artefact"):          # the development artefact: nothing written
        runner.main(test)
    assert not (tmp_path / "test").exists() and not list(tmp_path.glob("*.test_reads"))
    monkeypatch.setattr(test_reads, "opened_from", lambda directory: tmp_path / "source")    # read as a test artefact
    for name in ("closed_loop_sentences", "signals_flights", "faulty_flights", "start_moved"):
        monkeypatch.setattr(runner, name, lambda directory, split, *given, _real=getattr(runner, name), **named:
                            _real(directory, "train" if split == "test" else split, *given, **named))
    assert runner.main(test) == 0
    (ledger,) = (tmp_path / "source.test_reads").iterdir()
    assert "spent_utc" in json.loads(ledger.read_text()) and (tmp_path / "test" / "readout.json").exists()
    with pytest.raises(ValueError, match="read on the test days by prior_free_generation already"):
        runner.main([*test[:-1], str(tmp_path / "test_again")])
    # the user, 2026-11-16: a round of stage D speaks to the same flights instead of the base; its test read is its
    # checkpoint's, by its own reader, under the campaign's rules unless others are named (`campaign_round` stood in for)
    import shutil
    campaign = tmp_path / "campaign"
    (campaign / "round_3").mkdir(parents=True)
    round_file = campaign / "round_3" / "checkpoint.pt"
    shutil.copy(prior / "checkpoint.pt", round_file)
    with open(round_file, "ab") as handle:
        handle.write(b"round")                                           # another model file than the base's
    asked_rounds = []

    def a_round(campaign_dir, round_, instructions, executor, rules, parser):
        asked_rounds.append((campaign_dir.name, round_, rules))
        return runner.CampaignRound(campaign=campaign_dir, round=round_, checkpoint=round_file, prior_dir=prior,
                                    rules=rules or "final", reader="campaign_free_generation" + (f"_{rules}" if rules else ""),
                                    instructions=instructions, executor=executor, inputs={}, settings=None)
    monkeypatch.setattr(runner, "campaign_round", a_round)
    monkeypatch.setattr(runner.CampaignRound, "model", lambda self, device, smoke: model.eval())
    by_round = ["--campaign", str(campaign), "--round", "3", *test[2:6], "--split", "test", "--per-airport", "1",
                "--device", "cpu"]
    with pytest.raises(SystemExit):
        runner.main([*by_round[:4], "--prior", str(prior), *by_round[4:], "--out", str(tmp_path / "both")])
    assert runner.main([*by_round, "--out", str(tmp_path / "round_test")]) == 0
    assert runner.main([*by_round, "--procedure-rules", "full", "--out", str(tmp_path / "round_full")]) == 0
    assert asked_rounds == [("campaign", 3, None), ("campaign", 3, "full")]
    round_sha = file_sha256(round_file)
    assert sorted(p.name for p in (tmp_path / "source.test_reads").iterdir() if round_sha in p.name) == [
        f"campaign_free_generation_{round_sha}.json", f"campaign_free_generation_full_{round_sha}.json"]
    config = json.loads((tmp_path / "round_full" / "config.json").read_text())
    assert (config["campaign"], config["round"], config["checkpoint_sha256"], config["procedure_rules"]) == (
        str(campaign), 3, round_sha, "full")
    with pytest.raises(SystemExit):                                    # a round's val days are campaign_validation's
        runner.main([*by_round[:10], "val", *by_round[11:], "--out", str(tmp_path / "round_val")])
    config_text = (out / "config.json").read_text()
    (out / "config.json").write_text(config_text.replace(free_generation.FREE_GENERATION_SCHEMA, "ts-prior-free-generation-v0"))
    with pytest.raises(ValueError, match=free_generation.FREE_GENERATION_SCHEMA):                 # another format, by name
        free_generation.read_sentences(out)
    (out / "config.json").write_text(config_text)
    lines = (out / "sentences.jsonl").read_text()
    (out / "sentences.jsonl").write_text(lines.splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="holds 1 sentences"):                          # a sentence missing
        free_generation.read_sentences(out)
    (out / "sentences.jsonl").write_text(lines)
    (prior / "config.json").write_text(json.dumps({"schema": "ts-prior-checkpoint-v6", "identity": identity}))
    with pytest.raises(ValueError, match="ts-prior-checkpoint-v6"):                # a prior of another format, by name
        runner.main([*argv[:-3], "--out", str(tmp_path / "older"), "--smoke"])
    (prior / "config.json").write_text(json.dumps({"schema": CHECKPOINT_SCHEMA, "identity": identity}))
    # the user, 2026-11-14: a prior recorded under the masks before the OCS floor opens under today's; another set, or
    # today's on another checkpoint or other procedure data, does not
    sha = file_sha256(prior / "checkpoint.pt")
    for recorded in ("procedure-masks-v5", PROCEDURE_MASKS):
        (prior / "procedure_masks.json").write_text(json.dumps({"set": recorded, "checkpoint_sha256": sha,
                                                                "procedure_data": digests}))
        assert opening.open_prior(prior, directory).interval_s == 4.0
    for refused in ({"set": "procedure-masks-v4", "checkpoint_sha256": sha, "procedure_data": digests},
                    {"set": PROCEDURE_MASKS, "checkpoint_sha256": "0" * 64, "procedure_data": digests},
                    {"set": PROCEDURE_MASKS, "checkpoint_sha256": sha, "procedure_data": {}}):
        (prior / "procedure_masks.json").write_text(json.dumps(refused))
        with pytest.raises(ValueError, match="procedure masks do not open under procedure-masks-v6"):
            opening.open_prior(prior, directory)
    (prior / "procedure_masks.json").write_text(json.dumps({"set": "another", "checkpoint_sha256": "", "procedure_data": {}}))
    with pytest.raises(ValueError, match="procedure masks"):
        runner.main([*argv[:-3], "--out", str(tmp_path / "other"), "--smoke"])


def test_the_rows_a_loop_said_and_its_records_give_the_probabilities_the_speaker_drew(tmp_path, monkeypatch):
    """D106 items 3, 4: a loop's sentences (`SpeakingLoop.sentences`: its rows, its words as targets) under the
    speaker's records give, teacher-forced (`train.masked_log_probability`), the probability each word was drawn with;
    two loops' sentences collated in one batch and their records joined (`Permitted.join`, padded to the longer) give
    each its own."""
    import dataclasses

    from ts_transformer.prior.batch import collate
    from ts_transformer.prior.speaker import Permitted
    from ts_transformer.prior.train import masked_log_probability

    loops = [generate(tmp_path / str(seed), monkeypatch, seed=seed, speaking=True) for seed in (0, 5)]
    model = loops[0][1]
    lengths = [len(loop.speaker.drawn_probability) for loop, _ in loops]
    assert lengths[0] != lengths[1]                       # the join pads a shorter record
    start = loops[0][0].start
    with torch.no_grad():
        for loop, _ in loops:
            (sentence,) = loop.sentences("train")
            assert sentence.rows == start + len(loop.speaker.drawn_probability)
            log_p = masked_log_probability(model, collate([sentence], CPU), loop.permitted([0])[0])
            drawn = torch.as_tensor(np.stack(loop.speaker.drawn_probability, axis=1), dtype=torch.float32)
            torch.testing.assert_close(log_p[:, start:].exp(), drawn, rtol=1e-4, atol=1e-6)
        batch = collate([loop.sentences("train")[0] for loop, _ in loops], CPU)
        joined = Permitted.join([loop.permitted([0])[0] for loop, _ in loops])
        assert joined.time_s.shape == (2, max(lengths)) and np.isnan(joined.time_s[np.argmin(lengths), -1])
        log_p = masked_log_probability(model, batch, joined)
        for b, (loop, _) in enumerate(loops):
            drawn = torch.as_tensor(np.stack(loop.speaker.drawn_probability, axis=1)[0], dtype=torch.float32)
            torch.testing.assert_close(log_p[b, start: start + lengths[b]].exp(), drawn, rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError, match="temperatures"):
        Permitted.join([loops[0][0].permitted([0])[0], dataclasses.replace(loops[1][0].permitted([0])[0], temperature=0.5)])


def test_a_loop_keeps_the_probability_of_each_word_it_said(tmp_path, monkeypatch):
    """Each word a flight was said, row by row as `said` gives the words, has the probability the speaker drew it with
    (`Speaker.drawn_probability`, "unchanged" too); its sentence (`generated`) carries the same."""
    loop, _ = generate(tmp_path, monkeypatch, speaking=True)
    said, probability = loop.said(0), loop.word_probability(0)
    assert probability.shape == said.shape and len(said) > 1
    assert np.array_equal(probability, np.stack(loop.speaker.drawn_probability, axis=1)[0])
    assert ((probability > 0.0) & (probability <= 1.0)).all()
    assert np.array_equal(loop.generated()[0].word_probability, probability)
    assert np.array_equal(loop.copy([0]).word_probability(0), probability)


# ---- what free generation must not read (vocabulary D90, D82; prior D23, D63)

def spoken_rows(monkeypatch):
    """Every row the speaker is given (`Speaker.observe`, `Speaker.speak`), in order, into the list returned."""
    from ts_transformer.prior.speaker import Speaker

    rows = []
    observe, speak = Speaker.observe, Speaker.speak

    def observed(self, tensors, positions, extra=None):
        rows.append(tensors)
        return observe(self, tensors, positions, extra)

    def spoken(self, tensors, at, numbers, caller=None, extra=None, accept=None, column_masks=None):
        rows.append(tensors)
        return speak(self, tensors, at, numbers, caller, extra, accept, column_masks=column_masks)

    monkeypatch.setattr(Speaker, "observe", observed)
    monkeypatch.setattr(Speaker, "speak", spoken)
    return rows


def fly_changed(tmp_path, monkeypatch, interval_s, *, signals_after=False, limit_factor=1.0, seed=0):
    """`generate`'s flight, its stored signals after the first predicted step changed by up to 300 m (every field the
    start reads) or its time limit scaled: the rows the speaker is given and the sentence (the start reads the changed
    signals, as `test_start._artefact` would not)."""
    from dataclasses import replace

    from ts_transformer.autopilot import start as start_module
    from labeller.artefact import load_signals
    from ts_transformer.tests.support import executor_inputs

    real, loop_class = load_signals, start_module.Loop
    anchor = {}

    def signals(directory, split):
        out = real(directory, split)
        if not signals_after:
            return out
        flight = out[0]
        rng = np.random.default_rng(5)
        cut = anchor["row"] + 1
        changed = {}
        for name in ("e_m", "n_m", "altitude_m", "track_deg", "ground_speed_mps", "vertical_rate_mps"):
            values = getattr(flight, name).copy()
            values[cut:] += rng.normal(size=len(values) - cut) * 300.0
            changed[name] = values
        return [replace(flight, **changed)]

    rows = spoken_rows(monkeypatch)
    spy = {}
    original = test_start._artefact

    def artefact(*given):
        out = original(*given)
        anchor["row"] = out[4]
        directory = out[0]
        geometry = load_candidates(directory)[signals_flights(directory, "train")[0]["airport"]]
        monkeypatch.setattr(start_module, "load_signals", signals)
        monkeypatch.setattr(start_module, "flight_inputs", lambda series, flights, anchors, airports, rule, device, airframe="fleet":
                            executor_inputs(flights[0], geometry, anchors[0], rule=rule))
        monkeypatch.setattr(start_module, "Loop", lambda inputs, geometries, ias, typecodes, limits, *a, **k:
                            loop_class(inputs, geometries, ias, typecodes, [x * limit_factor for x in limits], *a, **k))
        return out

    monkeypatch.setattr(test_start, "_artefact", artefact)
    generated, *_ = generate(tmp_path, monkeypatch, interval_s=interval_s, seed=seed, spy=spy)
    monkeypatch.undo()
    return rows, generated


@pytest.mark.parametrize("interval_s", [2.0, 4.0, 8.0])
def test_the_observed_samples_after_the_first_predicted_step_and_the_time_limit_change_no_input(
        tmp_path, monkeypatch, interval_s):
    """Vocabulary D90: the stored signals after the first predicted step (every field the start reads, moved by up to
    300 m) change no row the speaker is given and no word; the time limit (here 0.35 of its own) only ends the flight
    sooner: every row both runs give is the same, bit for bit."""
    a, ga = fly_changed(tmp_path / "a", monkeypatch, interval_s)
    b, gb = fly_changed(tmp_path / "b", monkeypatch, interval_s, signals_after=True)
    assert len(a) == len(b) > 6 and np.array_equal(ga.words, gb.words)
    for r, (x, y) in enumerate(zip(a, b)):
        for name in x._fields:
            assert torch.equal(getattr(x, name), getattr(y, name)), (r, name)
    c, gc = fly_changed(tmp_path / "c", monkeypatch, interval_s, limit_factor=0.35)
    assert 0 < len(c) <= len(a)
    for r, (x, y) in enumerate(zip(a, c)):
        for name in x._fields:
            assert torch.equal(getattr(x, name), getattr(y, name)), (r, name)
    assert np.array_equal(gc.words, ga.words[: len(gc.words)])


@pytest.mark.parametrize("interval_s", [2.0, 4.0])
@pytest.mark.parametrize("seed", [0, 3])
def test_free_generation_reads_none_of_the_fields_it_must_not(tmp_path, monkeypatch, interval_s, seed):
    """D82, D23: the stored flown states after the first predicted step (moved by 5 km), the words and the correction
    marks, every withheld field (vocabulary D82) — given to the start too —, and the flight record's landing time
    (600 s earlier) and runway with its key of the real format change no word, state, outcome or record of free
    generation."""
    import dataclasses

    spy = {}
    a, stored, words, geometry = generate(tmp_path / "a", monkeypatch, interval_s=interval_s, seed=seed, spy=spy)
    every = int(round(interval_s / words.spec.step_s))
    cut = stored.rows.start * every
    rng = np.random.default_rng(99)
    states = stored.rows.states.copy()
    states[cut:] += rng.normal(0.0, 5_000.0, states[cut:].shape)
    rows = dataclasses.replace(stored.rows, states=states, grid=rng.integers(-1, 3, stored.rows.grid.shape).astype(
        stored.rows.grid.dtype), correction=~stored.rows.correction)
    w = stored.withheld
    withheld = dataclasses.replace(
        w, runway="XX", runway_index=w.runway_index + 7, landing_time_utc="2001-01-01T00:00:00Z", capture_row=0,
        go_around_rows=np.array([1, 2, 3]), stratum="other", outcome="crashed", timed_out=not w.timed_out,
        lateral_m=w.lateral_m + 1e3, vertical_m=w.vertical_m - 1e3, uncorrectable=~w.uncorrectable,
        observed_row=w.observed_row * 0, matched_row=w.matched_row * 0)
    perturbed = dataclasses.replace(stored, rows=rows, withheld=withheld)
    own = spy["flights"][0]["dataset_id"].split(":", 1)[1]
    landing_s = utc_s(spy["flights"][0]["landing_time_utc"])
    # its runway and landing time changed with its key (which holds both)
    record = real_key(spy["flights"][0], "XX", f"{np.datetime64(int(landing_s - 600.0), 's')}Z")
    assert record["dataset_id"].split(":", 1)[1] != own
    loop, order, observed = start_moved(spy["directory"], "train", interval_s, {0: perturbed},
                                        tmp_path / "a" / "executor", {0: NO_MOVE}, most_go_arounds=MOST_GO_AROUNDS,
                                        device=CPU)
    finals = {geometry.code: tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                                   for k, c in enumerate(geometry.candidates))}
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4, feedforward=64)).eval()
    (b,) = speak_and_fly(model, loop, order, {0: perturbed}, observed, {0: record}, load_candidates(spy["directory"]),
                         finals, words, interval_s=interval_s, variant="full",
                         numbers=[flight_numbers(seed, 0, 0)], device=CPU)
    for name in ("words", "states", "go_around_probability", "go_around_permitted", "on_final"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert (a.outcome, a.timed_out, a.go_arounds) == (b.outcome, b.timed_out, b.go_arounds)


def two_candidate_loop(tmp_path, monkeypatch, starts, ends):
    """A `SpeakingLoop` of ``len(starts)`` flights of a two-candidate airport (`support.parallel_airport`) on a
    `FakeLoop` (each flight from its start state, done after ``ends[b]`` rows), the observed rows A26's synthetic
    flight's; its words, airport and finals."""
    from ts_transformer.campaign.speaking_loop import SpeakingLoop
    from ts_transformer.tests.support import parallel_airport

    directory, words, _, stored, _ = test_start._artefact(tmp_path, monkeypatch, 4.0)
    record = signals_flights(directory, "train")[0]
    geometry = parallel_airport()
    flights = {i: {**record, "airport": geometry.code, "dataset_id": f"{geometry.code}:F{i}"} for i in range(len(starts))}
    finals = {geometry.code: tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                                   for k, c in enumerate(geometry.candidates))}
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4, feedforward=64)).eval()
    loop = SpeakingLoop(model, FakeLoop(starts, ends, 2, MOST_GO_AROUNDS), list(flights), {i: stored for i in flights},
                        {i: stored.rows.states[: stored.rows.start * 2] for i in flights}, flights,
                        {geometry.code: geometry}, finals, words, interval_s=4.0,
                        variant="full", device=CPU)
    while loop.observing:
        loop.observe()
    return loop, words, geometry, finals[geometry.code], stored


def test_on_the_final_is_read_under_the_runway_in_force_before_the_row(tmp_path, monkeypatch):
    """D72: a row is "on the final" inside the region of the runway in force before it — the runway under which the
    speaker drew its runway word — not of the runway the row says: at the row that changes the runway from a candidate
    whose region holds the aircraft to one whose does not, the row is on the final, the next one not; the first
    predicted step has no runway before it."""
    from ts_transformer.campaign.training_procedure import runway_point
    from vocabulary.grammar import column_words
    from vocabulary.words import RUNWAY
    from ts_transformer.tests.support import parallel_airport

    geometry = parallel_airport()
    e, n = runway_point(geometry.candidates[0], np.array([6_000.0]), np.array([0.0]))
    start_state = np.array([e[0], n[0], geometry.elevation_m + 350.0, 90.0, 70.0, -3.0])
    loop, words, geometry, finals, _ = two_candidate_loop(tmp_path, monkeypatch, [start_state], [4])
    for at_e in e[0] + 100.0 * np.arange(9):                # the rows flown: inside candidate 0's region only
        assert finals[0].inside(np.array([at_e]), n)[0] and not finals[1].inside(np.array([at_e]), n)[0]
    runway_words = column_words(RUNWAY, words, len(geometry.candidates))
    numbers = flight_numbers(0, 0, 0)
    for said in (0, UNCHANGED, 1, UNCHANGED):                     # candidate 0, then a change to candidate 1
        loop.step(numbers.random((1, len(COLUMNS))), {RUNWAY: (runway_words == said)[None]})
    (generated,) = loop.generated()
    assert generated.words[:, RUNWAY].tolist() == [0, UNCHANGED, 1, UNCHANGED]
    assert generated.on_final.tolist() == [False, True, True, False]


def test_a_flight_the_caller_ends_is_halted_and_keeps_its_sentence_to_the_row_it_ended_in(tmp_path, monkeypatch):
    """D106 item 1 (post-training D93): the caller ends a flight after a row; it is halted, said no more of its own
    rows, its words and states run to the row it ended in, the others fly on; `generated` refuses it by name (its outcome
    is the caller's)."""
    start = np.array([0.0, 0.0, 600.0, 90.0, 70.0, -3.0])
    loop, words, *_ = two_candidate_loop(tmp_path, monkeypatch, [start, start], [6, 6])
    numbers = [flight_numbers(0, 0, i) for i in (0, 1)]
    for _ in range(2):
        loop.step(np.stack([n.random(len(COLUMNS)) for n in numbers]))
    loop.end(np.array([False, True]))
    assert loop.alive.tolist() == [True, False] and loop.ended.tolist() == [False, True]
    assert loop.loop.halted.tolist() == [False, True]
    while loop.alive.any():
        loop.step(np.stack([n.random(len(COLUMNS)) for n in numbers]))
    assert len(loop.said(0)) == 6 and len(loop.said(1)) == 2
    assert len(loop.states(1)) == len(loop.observed[1]) + 1 + 2 * 2
    assert [s.rows for s in loop.sentences("train")] == [loop.start + 6, loop.start + 2]
    with pytest.raises(ValueError, match=r"flights \[1\] are still flown or were ended by the caller"):
        loop.generated()
    (done,) = loop.generated([0])                                       # the others' records, the judge's outcome
    assert np.array_equal(done.words, loop.said(0)) and np.array_equal(done.states, loop.states(0))


def test_a_copy_of_the_loop_says_and_flies_what_its_original_does(tmp_path, monkeypatch):
    """D106 item 1 (post-training D94, on vocabulary D97's `Loop.copy`): copies of a flight taken after three rows — one
    flown first with other numbers (it shares nothing with the original: the original then flies as a loop never copied
    does), one flown after the original with its numbers (it says the original's words and flies its states within the
    executor's bound, vocabulary D97 (3), to the same outcome) — and a copy taken before the first predicted step."""
    from ts_transformer.autopilot.conformance import STATE_BOUND_M

    numbers = np.random.default_rng(7).random((2000, len(COLUMNS)))
    other = np.random.default_rng(8).random((2000, len(COLUMNS)))

    def fly(loop, draws, start=0):
        k = start
        while loop.alive.any():
            loop.step(np.repeat(draws[k][None], len(loop.order), axis=0))
            k += 1
        return loop

    def same(a, b):
        assert np.array_equal(a.said(0), b.said(0)) and a.states(0).shape == b.states(0).shape
        assert np.allclose(a.states(0), b.states(0), rtol=0.0, atol=STATE_BOUND_M, equal_nan=True)
        assert a.generated()[0].outcome == b.generated()[0].outcome

    plain = fly(generate(tmp_path / "plain", monkeypatch, interval_s=4.0, speaking="start")[0], numbers)
    original = generate(tmp_path / "copied", monkeypatch, interval_s=4.0, speaking="start")[0]
    for k in range(3):
        original.step(numbers[k][None])
    diverged, twin = original.copy([0, 0]), original.copy([0])
    fly(diverged, other, 3)                                    # another sentence, flown before the original goes on
    assert not np.array_equal(diverged.said(0), plain.said(0))
    fly(original, numbers, 3)
    assert np.array_equal(original.said(0), plain.said(0)) and np.array_equal(original.states(0), plain.states(0))
    same(fly(twin, numbers, 3), original)
    observing = generate(tmp_path / "observing", monkeypatch, interval_s=4.0, speaking="start")[0]
    early = observing.copy([0])                                # (here at the first predicted step: `observe` is done)
    same(fly(early, numbers), plain)


def test_a_moved_start_s_rows_reach_the_inputs_of_the_first_predicted_step(tmp_path, monkeypatch):
    """B12 (§7 item 7, vocabulary D97 (4)): the loop reads the observed rows the start gives back. Of a moved start (10°
    turned, 30 m higher, 10 % faster) every observed row the speaker encodes is the moved one, and the first predicted
    step's motion is the start state less the last moved row: an aircraft's 2 s displacement at its speed (not two
    places 10° apart, kilometres a second). `NO_MOVE` gives the stored sentence's rows bit for bit."""
    from traffic_windows.motion import Move
    from ts_transformer.campaign.speaking_loop import SpeakingLoop
    from ts_transformer.prior.batch import OWN_FEATURES
    from ts_transformer.prior.inputs import SPEED_SCALE_MPS

    rows = spoken_rows(monkeypatch)
    spy = {}
    generate(tmp_path / "a", monkeypatch, spy=spy)
    stored, words, geometry = spy["stored"], spy["words"], spy["geometry"]
    cut = stored.rows.start * 2
    assert np.array_equal(spy["observed"][0], stored.rows.states[:cut])                  # NO_MOVE: bit for bit
    rows.clear()
    # the start's physical context from the flights it is given, the moved ones (`test_start._moved_artefact`)
    from ts_transformer.autopilot import start as start_module
    from ts_transformer.tests.support import executor_inputs

    monkeypatch.setattr(start_module, "flight_inputs", lambda series, flights, anchors, airports, rule, device, airframe="fleet":
                        executor_inputs(flights[0], spy["batch"].geometries[0], anchors[0], rule=rule))
    move = Move(turn_deg=10.0, height_m=30.0, speed_scale=1.1)
    loop, order, observed = start_moved(spy["directory"], "train", 4.0, {0: stored}, tmp_path / "a" / "executor",
                                        {0: move}, most_go_arounds=MOST_GO_AROUNDS, device=CPU)
    assert np.abs(observed[0][:, :3] - stored.rows.states[:cut, :3]).max() > 100.0          # moved by far
    finals = {geometry.code: tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                                   for k, c in enumerate(geometry.candidates))}
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", d_model=32, layers=1, heads=4, feedforward=64)).eval()
    speaking = SpeakingLoop(model, loop, order, {0: stored}, observed, spy["flights"], {geometry.code: geometry},
                            finals, words, interval_s=4.0, variant="full", device=CPU)
    with pytest.raises(ValueError, match="observed rows of shape"):
        SpeakingLoop(model, loop, order, {0: stored}, {0: observed[0][:-1]}, spy["flights"], {geometry.code: geometry},
                     finals, words, interval_s=4.0, variant="full", device=CPU)
    while speaking.observing:
        speaking.observe()
    assert np.array_equal(speaking.observed[0], observed[0]) and np.array_equal(speaking.before[0], observed[0][-1])
    speaking.step(flight_numbers(0, 0, 0).random((1, len(COLUMNS))))
    first = rows[stored.rows.start]
    assert bool(first.first[0, 0])
    speed = float(first.own[0, 0, OWN_FEATURES.index("ground_speed")]) * SPEED_SCALE_MPS
    # the start state (the row the loop read first) less the last observed (moved) row, over its 2 s
    expected = float(np.hypot(*(speaking._flown[0][0][:2] - observed[0][-1, :2]))) / 2.0
    assert 40.0 < speed < 200.0 and speed == pytest.approx(expected, rel=1e-5)


def test_a_row_the_executor_refuses_leaves_the_loop_as_it_was(tmp_path, monkeypatch):
    """B12 (§7 item 7, vocabulary D80): a row the executor refuses is refused whole — the speaker (its rows said, its
    records), the loop's row, words, states, inputs and flights alive are as they were — and the loop said on with the
    same numbers says and flies what a loop never refused does."""
    from ts_transformer.autopilot.start import RowRefused

    start = np.array([0.0, 0.0, 600.0, 90.0, 70.0, -3.0])

    def state(loop):
        return (len(loop.speaker.permitted_rows), len(loop.speaker.drawn_probability), loop.t, len(loop._inputs),
                [len(x) for x in loop._said], [len(x) for x in loop._flown], loop.alive.tolist(),
                loop.speaker.go_arounds.tolist(), [f is None for f in loop.speaker.in_force])

    def flown(name, refuse_at):
        loop, *_ = two_candidate_loop(tmp_path / name, monkeypatch, [start, start], [6, 6])
        step, calls = loop.loop.step, []

        def refusing(words_row):
            calls.append(words_row)
            if len(calls) == refuse_at:
                raise RowRefused("flight 0: a stand-in's refusal", "stand-in")
            return step(words_row)

        loop.loop.step = refusing
        numbers = [flight_numbers(0, 0, i) for i in (0, 1)]
        rows = [np.stack([n.random(len(COLUMNS)) for n in numbers]) for _ in range(6)]
        for row in rows:
            if len(calls) + 1 == refuse_at:
                before = state(loop)
                with pytest.raises(RowRefused, match="stand-in"):
                    loop.step(row)
                assert state(loop) == before
            loop.step(row)
        return [loop.said(b) for b in (0, 1)], [loop.states(b) for b in (0, 1)], np.stack(loop.speaker.drawn_probability)

    never, refused = flown("never", 0), flown("refused", 3)
    for a, b in zip(never, refused):
        assert all(np.array_equal(x, y) for x, y in zip(a, b)) if isinstance(a, list) else np.array_equal(a, b)


def test_the_procedure_rules_reach_the_speaker_of_free_generation(tmp_path, monkeypatch):
    """The rules of free generation (`speak_and_fly`'s ``procedure_rules``, `SpeakingLoop`): under "full" the loop's
    speaker holds rules 4–6 with T = Δ + the heading lead, and the flight's record holds the heading column's blocked
    words, none of them the word said there, never "unchanged"; under "final" (the default) the speaker holds no
    optional rule and blocks no heading word. (The test
    model does not reach the final: the rule acting while speaking is `test_prior_speaker`'s.)"""
    from vocabulary.grammar import column_words
    from vocabulary.masks.procedure import ProcedureRules
    from vocabulary.words import HEADING

    loop, _ = generate(tmp_path, monkeypatch, speaking=True, procedure_rules="full")
    assert loop.speaker.procedure.rules == ProcedureRules.of("full", 4.0, loop.words.spec) == ProcedureRules(
        4.0 + loop.words.spec.heading_lead_s, True, level_off_horizon_s=4.0 + loop.words.spec.angle_lead_s)
    (g,) = loop.generated()
    classes = list(column_words(HEADING, loop.words, len(loop.geometries[0].candidates)))
    blocked = g.blocked[HEADING]
    assert blocked.shape == (len(g.words), len(classes)) and not blocked[:, 0].any()
    assert not any(blocked[r, classes.index(int(g.words[r, HEADING]))] for r in range(len(g.words)))
    off, _ = generate(tmp_path / "off", monkeypatch, speaking=True)
    assert off.speaker.procedure.rules == ProcedureRules.of("final", 4.0, off.words.spec)
    assert not off.generated()[0].blocked[HEADING].any()


def test_the_draw_takes_per_airport_flights_inside_the_selection_only():
    """`draw_inside` (the user, 2026-11-15): ``per_airport`` flights of each airport, every one inside the selection;
    an airport with fewer inside is refused, never drawn short."""
    from ts_transformer.campaign.free_generation import draw_inside

    flights = [{"airport": "KAAA" if i < 10 else "KBBB"} for i in range(20)]
    sentences = dict.fromkeys(range(20))
    sides = {i: "outside_fault" if i in (1, 3) else "outside_outcome" if i in (5, 12) else "inside" for i in range(20)}
    drawn = draw_inside(sentences, sides, flights, ["KAAA", "KBBB"], 7, 1337)
    assert len(drawn) == 14 and all(sides[i] == "inside" for i in drawn)
    assert sum(flights[i]["airport"] == "KAAA" for i in drawn) == 7
    with pytest.raises(ValueError, match="KAAA"):
        draw_inside(sentences, sides, flights, ["KAAA", "KBBB"], 8, 1337)


def test_a_held_out_airports_test_artefact_opens_the_prior_of_its_source_on_its_own_candidates(tmp_path, monkeypatch):
    """D296 (the user, 2026-11-15: the prior reads an airport only through its candidates): on a held-out airport's test
    artefact the checkpoint and the procedure masks are checked against the artefact's source and the prior flies on the
    held-out artefact's own candidates; a held-out airport that is one of the source's is refused by name. A development
    artefact opens on its own identity and candidates, as before. The artefacts stood in for."""
    import json

    from io_utils import file_sha256
    from ts_transformer.prior import checkpoint as opening
    from vocabulary.masks.procedure import PROCEDURE_MASKS

    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "config.json").write_text(json.dumps({"schema": opening.CHECKPOINT_SCHEMA,
                                                   "identity": {"row_interval_s": 4.0, "selection": {"rule": "landed"}}}))
    (prior / "checkpoint.pt").write_bytes(b"weights")
    (prior / "procedure_masks.json").write_text(json.dumps({
        "set": PROCEDURE_MASKS, "checkpoint_sha256": file_sha256(prior / "checkpoint.pt"),
        "procedure_data": {"KXXX": "today"}}))
    source, kaus = tmp_path / "source", tmp_path / "kaus"
    candidates = {source: {"KXXX": "its candidates"}, kaus: {"KAUS": "its own candidates"}}
    opened = []
    monkeypatch.setattr(opening, "held_out_airport", lambda d: "KAUS" if d == kaus else None)
    monkeypatch.setattr(opening, "opened_from", lambda d: source if d == kaus else None)
    monkeypatch.setattr(opening, "load_candidates", lambda d: candidates[d])
    monkeypatch.setattr(opening, "opening_identity", lambda d, interval_s, selection: ("identity of", d))
    monkeypatch.setattr(opening, "load_checkpoint", lambda path, identity: opened.append(identity) or "checkpoint")
    monkeypatch.setattr(opening, "procedure_digests", lambda geometries, root: {code: "today" for code in geometries})
    held_out = opening.open_prior(prior, kaus)
    assert opened == [("identity of", source)] and held_out.geometries == {"KAUS": "its own candidates"}
    assert opening.open_prior(prior, source).geometries == {"KXXX": "its candidates"}
    assert opened[-1] == ("identity of", source)
    candidates[source] = {"KXXX": "its candidates", "KAUS": "trained on"}
    with pytest.raises(ValueError, match="the held-out airport KAUS is an airport of its source"):
        opening.open_prior(prior, kaus)


def test_a_round_speaks_only_from_a_formal_stage_d_campaign_on_its_artefact_and_executor(tmp_path, monkeypatch):
    """The user, 2026-11-16 (`campaign_round`): a round is refused by name unless its campaign is of stage D, formal and
    holds the round, the artefact is the campaign's or a test artefact opened from it and the executor spec the
    campaign's; the campaign's own rules are not named; without rules it speaks under the campaign's, reader
    ``campaign_free_generation``, other rules give their own reader."""
    import argparse
    import json
    from types import SimpleNamespace

    from ts_transformer.campaign import multi_round, multi_settings, round_loop
    from ts_transformer.experiments import prior_free_generation as runner

    campaign, development, executor = tmp_path / "campaign", tmp_path / "artefact", tmp_path / "executor"
    campaign.mkdir()
    (campaign / "campaign.json").write_text(json.dumps({"inputs": {"smoke": False}}))
    stage_d = [True]
    monkeypatch.setattr(multi_round, "of_stage_d", lambda c: stage_d[0])
    monkeypatch.setattr(multi_settings, "multi_settings_of", lambda r: SimpleNamespace(procedure_rules="final"))
    monkeypatch.setattr(round_loop, "round_done", lambda c, r: 0 <= r < 4)       # rounds 0–3 hold their checkpoint
    monkeypatch.setattr(round_loop, "inputs_here", lambda inputs: {"instructions": str(development),
                                                                   "executor": str(executor), "prior": "base"})
    monkeypatch.setattr(runner, "opened_from", lambda d: development if d.name == "test_artefact" else None)
    parser = argparse.ArgumentParser()

    def opened(round_=3, instructions=development, executor_dir=executor, rules=None):
        return runner.campaign_round(campaign, round_, instructions, executor_dir, rules, parser)

    own = opened(instructions=tmp_path / "test_artefact")
    assert (own.rules, own.reader, own.checkpoint) == ("final", "campaign_free_generation",
                                                       campaign / "round_3" / "checkpoint.pt")
    full = opened(rules="full")
    assert (full.rules, full.reader) == ("full", "campaign_free_generation_full")
    for refused in (dict(round_=4), dict(instructions=tmp_path / "another"), dict(executor_dir=tmp_path / "other"),
                    dict(rules="final")):
        with pytest.raises(SystemExit):
            opened(**refused)
    (campaign / "campaign.json").write_text(json.dumps({"inputs": {"smoke": True}}))
    with pytest.raises(SystemExit):
        opened()
    stage_d[0] = False
    with pytest.raises(SystemExit):
        opened()
