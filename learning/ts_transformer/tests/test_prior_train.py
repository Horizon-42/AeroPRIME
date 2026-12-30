"""Training the prior (prior design §5; milestone B3's loop, on synthetic sentences): the loss, the batches, the stop on
the select days, and a fold that never reads its held-out airport in training."""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest
import torch
from torch import nn

from vocabulary.words import COLUMNS, Words
from ts_transformer.prior import train as training
from ts_transformer.prior.batch import POSITION_COLUMNS, SentenceRows, collate
from ts_transformer.prior.model import Outputs, Prior, PriorConfig
from ts_transformer.prior.runs import Run, RunData, held_out_sentences, run_data
from ts_transformer.prior.train import TrainConfig, column_nll, evaluate, length_groups, train
from ts_transformer.tests.support import instruction_spec, prior_sentence

CPU = torch.device("cpu")
SMALL = {"d_model": 32, "layers": 1, "heads": 4, "feedforward": 64, "dropout": 0.0}
AIRPORTS = ("KAAA", "KBBB", "KCCC")


@pytest.fixture(scope="module")
def words():
    return Words(instruction_spec())


class RecordingSource:
    """A `runs.SentenceSource` of synthetic sentences that records every split and airport it is asked for."""

    def __init__(self, words, per_airport=4):
        self.words, self.per_airport, self.asked = words, per_airport, []

    def sentences(self, split, airport):
        self.asked.append((split, airport))
        rng = np.random.default_rng(zlib.crc32(f"{split}:{airport}".encode()))
        return [prior_sentence(rng, self.words, airport=airport, split=split, rows=int(rng.integers(15, 40)))
                for _ in range(self.per_airport)]


def test_a_run_names_its_training_airports():
    assert Run(AIRPORTS).training_airports == AIRPORTS
    assert Run(AIRPORTS, "KBBB").training_airports == ("KAAA", "KCCC")
    with pytest.raises(ValueError, match="not one of"):
        Run(AIRPORTS, "KZZZ")
    with pytest.raises(ValueError, match="training airport"):
        Run(("KAAA",), "KAAA")


def test_a_fold_reads_only_the_train_and_select_days_of_its_training_airports(words):
    source = RecordingSource(words)
    run = Run(AIRPORTS, held_out="KBBB")
    data = run_data(source, run)
    assert sorted(source.asked) == [("select", "KAAA"), ("select", "KCCC"), ("train", "KAAA"), ("train", "KCCC")]
    assert {s.airport for s in data.train + data.select} == {"KAAA", "KCCC"}
    source.asked.clear()
    held_out = held_out_sentences(source, run)
    assert source.asked == [("select", "KBBB")] and {s.airport for s in held_out} == {"KBBB"}
    with pytest.raises(ValueError, match="no held-out airport"):
        held_out_sentences(source, Run(AIRPORTS))


def test_the_run_data_refuses_a_sentence_of_another_airport_or_split(words):
    source = RecordingSource(words)
    run = Run(AIRPORTS, held_out="KBBB")
    train_days, select_days = source.sentences("train", "KAAA"), source.sentences("select", "KAAA")
    with pytest.raises(ValueError, match="train sentences are not"):
        RunData(run, train_days + source.sentences("train", "KBBB"), select_days)
    with pytest.raises(ValueError, match="select sentences are not"):
        RunData(run, train_days, select_days + source.sentences("val", "KAAA"))
    with pytest.raises(ValueError, match="no select sentence"):
        RunData(run, train_days, [])


def test_the_batches_hold_every_sentence_once_within_the_padded_rows():
    lengths = [5, 30, 12, 12, 7, 100, 3]
    groups = length_groups(lengths, 40, np.random.default_rng(0))
    assert sorted(i for group in groups for i in group) == list(range(len(lengths)))
    for group in groups:
        assert len(group) == 1 or max(lengths[i] for i in group) * len(group) <= 40
    assert length_groups(lengths, 40, None) == length_groups(lengths, 40, None)
    # each epoch draws new groups: sentences of one length are not always grouped with the same others
    same = [6] * 12
    rng = np.random.default_rng(1)
    draws = {tuple(sorted(tuple(sorted(g)) for g in length_groups(same, 18, rng))) for _ in range(5)}
    assert len(draws) > 1


def test_batches_by_length_and_candidates_hold_one_count_of_candidates_and_by_length_mix_them(words):
    """`TrainConfig.batches_by` (the user 2026-11-28): `BY_LENGTH` by default (a run recorded without it reads so),
    whose batches mix counts of candidates; `BY_LENGTH_AND_CANDIDATES` keeps every sentence once
    within the padded rows and each batch of one count of candidates; another name is refused by name."""
    from ts_transformer.prior.train import BY_LENGTH, BY_LENGTH_AND_CANDIDATES, train_kinds

    rng = np.random.default_rng(3)
    sentences = [prior_sentence(rng, words, candidates=k, rows=r)
                 for k, r in [(2, 20), (4, 20), (2, 24), (4, 22), (2, 22), (4, 26)] * 3]
    lengths = [s.rows for s in sentences]
    assert TrainConfig().batches_by == BY_LENGTH and train_kinds(sentences, TrainConfig()) is None
    kinds = train_kinds(sentences, TrainConfig(batches_by=BY_LENGTH_AND_CANDIDATES))
    assert kinds == [s.candidates.shape[1] for s in sentences]
    for draw in (None, np.random.default_rng(0)):
        groups = length_groups(lengths, 70, draw, kinds)
        assert sorted(i for g in groups for i in g) == list(range(len(sentences)))
        assert all(len({kinds[i] for i in g}) == 1 for g in groups)
        assert all(len(g) == 1 or max(lengths[i] for i in g) * len(g) <= 70 for g in groups)
    mixed = length_groups(lengths, 70, None)                        # by length: counts of candidates mixed
    assert any(len({kinds[i] for i in g}) > 1 for g in mixed)
    with pytest.raises(ValueError, match="batches_by 'airport'"):
        TrainConfig(batches_by="airport")


def test_the_loss_counts_only_the_asked_rows(words):
    """The loss's 10 terms (`LOSS_TERMS`) at the asked rows only: each column's class; each position column's "said" at
    the rows whose class is unchanged; its position's negative log density (the truncated Gaussians' mixture,
    written out with scipy) at the rows that say one, a position at the band's edge read as it is."""
    from scipy.special import expit, logsumexp
    from scipy.stats import truncnorm

    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL)).eval()
    rng = np.random.default_rng(3)
    group = [prior_sentence(rng, words, rows=n) for n in (12, 30)]
    said = group[1].target_positions.copy()
    said[group[1].first_step, 0] = 0.0                       # at the band's edge: read as it is (no clip)
    group[1] = SentenceRows(**{**group[1].__dict__, "target_positions": said})
    rows = collate(group, CPU)
    with torch.no_grad():
        outputs = model(rows)
        nll = column_nll(outputs, rows)
    expected = np.zeros(len(training.LOSS_TERMS))
    count, held_rows = len(COLUMNS), 0
    for b, sentence in enumerate(group):
        for r in range(sentence.first_step, sentence.rows):
            for c, logit in enumerate(outputs.classes):
                expected[c] -= float(torch.log_softmax(logit[b, r], -1)[rows.targets[b, r, c]])
            for k, out in enumerate(outputs.positions):
                position = sentence.target_positions[r, k]
                if sentence.targets[r, 1 + k] == -1:
                    p = expit(float(out.said[b, r]))
                    expected[count + k] -= np.log(p) if not np.isnan(position) else np.log(1.0 - p)
                    held_rows += POSITION_COLUMNS[k] == "altitude" and np.isnan(position)
                if not np.isnan(position):
                    m, s = out.centre[b, r].double().numpy(), out.spread[b, r].double().numpy()
                    density = truncnorm.pdf(float(position), -m / s, (1.0 - m) / s, loc=m, scale=s)
                    expected[count + len(POSITION_COLUMNS) + k] -= logsumexp(out.weights[b, r].double().numpy()
                                                                              + np.log(density))
    np.testing.assert_allclose(nll.double().numpy(), expected, rtol=1e-4, atol=1e-3)
    assert held_rows > 0                                     # an altitude value held: the altitude's term read
    # the per-step loss does not depend on the batches it is summed over
    small, large = evaluate(model, group, 30, CPU), evaluate(model, group, 10_000, CPU)
    assert small["steps"] == large["steps"] == sum(s.rows - s.first_step for s in group)
    assert small["loss_per_step"] == pytest.approx(large["loss_per_step"], rel=1e-6)


def test_the_loop_learns_and_keeps_the_best_select_epoch(words):
    data = run_data(RecordingSource(words, per_airport=6), Run(AIRPORTS))
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL))
    config = TrainConfig(tokens_per_batch=200, learning_rate=3e-3, warmup_steps=5, max_epochs=6, patience=6)
    lines = []
    result = train(model, data, config, CPU, lines.append)
    history = result.history
    assert len(history) == 6 and len(lines) == 6
    assert history[-1]["train_loss_per_step"] < 0.8 * history[0]["train_loss_per_step"]
    losses = [row["select_loss_per_step"] for row in history]
    assert result.best_epoch == 1 + int(np.argmin(losses))
    model.load_state_dict(result.state)
    assert evaluate(model, data.select, 10_000, CPU)["loss_per_step"] == pytest.approx(min(losses), rel=1e-6)


def test_the_stop_reads_only_the_select_days_and_waits_patience_epochs(words, monkeypatch):
    data = run_data(RecordingSource(words), Run(AIRPORTS, held_out="KCCC"))
    read = []
    real = training.evaluate

    def recording(model, sentences, tokens, device):
        read.append([s.flight_key for s in sentences])
        return real(model, sentences, tokens, device)

    monkeypatch.setattr(training, "evaluate", recording)
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL))
    # no learning: the select loss never improves after the first epoch
    config = TrainConfig(tokens_per_batch=400, learning_rate=0.0, warmup_steps=1, max_epochs=30, patience=3)
    result = train(model, data, config, CPU, lambda line: None)
    assert len(result.history) == 1 + 3 and result.best_epoch == 1
    assert read == [[s.flight_key for s in data.select]] * 4


def test_the_state_kept_is_the_best_select_epochs_not_the_last(words, monkeypatch):
    """The select losses scripted: epoch 2 is the best, epochs 3–5 worse; the state returned is the weights after epoch
    2, not those the model ends with."""
    data = run_data(RecordingSource(words), Run(AIRPORTS))
    scripted = iter([5.0, 3.0, 4.0, 4.5, 6.0])
    weights = []

    def scripted_evaluate(model, sentences, tokens, device):
        weights.append({name: value.clone() for name, value in model.state_dict().items()})
        return {"loss_per_step": next(scripted), "per_column": {}, "steps": 1}

    monkeypatch.setattr(training, "evaluate", scripted_evaluate)
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL))
    config = TrainConfig(tokens_per_batch=400, learning_rate=1e-2, warmup_steps=1, max_epochs=30, patience=3)
    result = train(model, data, config, CPU, lambda line: None)
    assert result.best_epoch == 2 and len(result.history) == 5
    final = model.state_dict()
    assert any(not torch.equal(result.state[name], final[name]) for name in final)
    assert all(torch.equal(result.state[name], weights[1][name]) for name in final)


def test_a_non_finite_loss_stops_the_training(words):
    data = run_data(RecordingSource(words), Run(AIRPORTS))
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL))
    with torch.no_grad():
        nn.init.constant_(model.heads["speed"].weight, float("nan"))
    with pytest.raises(FloatingPointError, match="epoch 1"):
        train(model, data, TrainConfig(tokens_per_batch=400, max_epochs=2), CPU, lambda line: None)



def test_the_learning_rate_rises_over_the_warm_up_then_stays_or_falls_along_a_cosine_to_zero():
    """`train.learning_rate_factor`: ``constant`` is the factor every run before had (``min(1, (step + 1) / warm-up)``);
    ``cosine`` falls from 1 at the first step after the warm-up toward 0 one step after the last, through 1/2 halfway:
    the last step still learns."""
    constant = TrainConfig(warmup_steps=10)
    assert [training.learning_rate_factor(k, constant, 100) for k in range(30)] == [min(1.0, (k + 1) / 10)
                                                                                    for k in range(30)]
    cosine = TrainConfig(warmup_steps=10, schedule="cosine", max_epochs=5, patience=5)
    factors = [training.learning_rate_factor(k, cosine, 110) for k in range(110)]
    assert factors[:10] == [(k + 1) / 10 for k in range(10)]
    assert all(a > b for a, b in zip(factors[10:], factors[11:]))
    assert factors[10] == 1.0 and factors[60] == pytest.approx(0.5) and 0.0 < factors[-1] < 1e-3


def test_the_decay_scope_all_decays_every_parameter_and_weights_spares_biases_norms_and_embeddings(words):
    """`decay_groups` (the user 2026-11-28): a new run takes `DECAY_WEIGHTS`; `DECAY_ALL` gives the groups as they are; `DECAY_WEIGHTS` splits each group into its weight matrices, decayed with its
    options, and its biases, norm gains and embedding tables at weight decay 0, every parameter once; another scope is
    refused by name, by `decay_groups` and by `TrainConfig`."""
    model = Prior(PriorConfig.from_words(words, "full", **SMALL))
    params = list(model.parameters())
    assert TrainConfig().decay_scope == training.DECAY_WEIGHTS
    (same,) = training.decay_groups(model, [{"params": params, "lr": 0.1}], training.DECAY_ALL)
    assert same["params"] == params and same["lr"] == 0.1 and "weight_decay" not in same
    decayed, spared = training.decay_groups(model, [{"params": params, "lr": 0.1}], training.DECAY_WEIGHTS)
    tables = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    assert tables and {id(p) for p in decayed["params"]} & tables == set()
    assert all(p.ndim >= 2 for p in decayed["params"]) and "weight_decay" not in decayed
    assert spared["weight_decay"] == 0.0 and spared["lr"] == decayed["lr"] == 0.1
    assert all(p.ndim < 2 or id(p) in tables for p in spared["params"]) and tables <= {id(p) for p in spared["params"]}
    assert sorted(map(id, decayed["params"] + spared["params"])) == sorted(map(id, params))
    optimiser = torch.optim.AdamW([decayed, spared], weight_decay=0.5)
    assert [g["weight_decay"] for g in optimiser.param_groups] == [0.5, 0.0]
    with pytest.raises(ValueError, match="decay scope 'norms'"):
        training.decay_groups(model, [{"params": params}], "norms")
    with pytest.raises(ValueError, match="decay_scope 'norms'"):
        TrainConfig(decay_scope="norms")


def test_a_schedule_is_one_of_the_known_and_a_cosine_one_trains_every_epoch():
    with pytest.raises(ValueError, match="schedule"):
        TrainConfig(schedule="linear")
    with pytest.raises(ValueError, match="patience 15 would cut it"):
        TrainConfig(schedule="cosine", max_epochs=120)
    assert TrainConfig().schedule == "constant"


def test_a_cosine_run_trains_every_epoch_and_records_its_learning_rate_and_gradient_norms(words, monkeypatch):
    data = run_data(RecordingSource(words), Run(AIRPORTS))
    rates = []
    real = training.learning_rate_factor
    monkeypatch.setattr(training, "learning_rate_factor", lambda *given: rates.append(given[0]) or real(*given))
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL))
    config = TrainConfig(tokens_per_batch=200, learning_rate=1e-3, warmup_steps=2, max_epochs=4, patience=4,
                         schedule="cosine")
    result = train(model, data, config, CPU, lambda line: None)
    assert len(result.history) == 4
    per_epoch = len(length_groups([s.rows for s in data.train], 200, None))
    assert max(rates) == 4 * per_epoch                     # the scheduler's last call: one step past the run's last
    lasts = [row["learning_rate"] for row in result.history]
    assert lasts[0] > lasts[1] > lasts[2] > lasts[3] >= 0.0
    assert lasts[3] == pytest.approx(1e-3 * real(4 * per_epoch - 1, config, 4 * per_epoch))
    assert all(0.0 < row["grad_norm"]["mean"] <= row["grad_norm"]["max"] for row in result.history)


def test_the_range_test_raises_the_learning_rate_exponentially_and_stops_where_the_loss_diverges(words):
    data = run_data(RecordingSource(words), Run(AIRPORTS))
    torch.manual_seed(0)
    model = Prior(PriorConfig.from_words(words, "full", **SMALL))
    rows = training.learning_rate_range(model, data, TrainConfig(tokens_per_batch=200), CPU, steps=40, low=1e-5,
                                        high=10.0)
    rates = [row["learning_rate"] for row in rows]
    assert rates[0] == pytest.approx(1e-5) and all(b / a == pytest.approx((1e6) ** (1 / 39)) for a, b in
                                                   zip(rates, rates[1:]))
    assert len(rows) < 40                                  # up to 10: the loss diverges before the last step
    smooth = training.smoothed([row["classes"] for row in rows])      # the part of the loss that is never negative
    assert not np.isfinite(rows[-1]["loss"]) or smooth[-1] > 4 * min(smooth)
    assert all(row["classes"] >= 0.0 for row in rows if np.isfinite(row["loss"]))
    with pytest.raises(ValueError):
        training.learning_rate_range(model, data, TrainConfig(), CPU, steps=1, low=1e-5, high=1.0)


def test_the_range_choice_is_a_tenth_of_the_learning_rate_at_the_smallest_smoothed_loss():
    losses = [5.0] * 20 + [1.0] * 30 + [50.0] * 10 + [float("nan")]
    rows = [{"learning_rate": 10.0 ** (k / 10 - 6), "loss": loss, "classes": loss} for k, loss in enumerate(losses)]
    choice = training.range_choice(rows)
    smooth = training.smoothed(losses[:-1])
    at = int(np.argmin(smooth))
    assert choice["at_step"] == at and 20 <= at < 60 and choice["smallest_smoothed_loss"] == smooth[at]
    assert choice["diverged"] and not choice["minimum_at_last_step"]
    falling = training.range_choice([{"learning_rate": 10.0 ** (k / 10 - 6), "loss": 5.0 - k / 10,
                                      "classes": 5.0 - k / 10} for k in range(40)])
    assert falling["minimum_at_last_step"] and not falling["diverged"]
    # falling straight into a non-finite loss: diverged below the upper end, the choice stands
    blown = training.range_choice([{"learning_rate": 10.0 ** (k / 10 - 6), "loss": 5.0 - k / 10,
                                    "classes": 5.0 - k / 10} for k in range(40)]
                                  + [{"learning_rate": 1.0, "loss": float("nan"), "classes": float("nan")}])
    assert blown["diverged"] and not blown["minimum_at_last_step"] and blown["at_step"] == 39
    # a non-finite loss before the end: the smallest loss at the last step run is still at the last step
    gap = [{"learning_rate": 10.0 ** (k / 10 - 6), "loss": 5.0 - k / 10} for k in range(40)]
    gap[5] = {**gap[5], "loss": float("inf")}
    assert training.range_choice(gap)["minimum_at_last_step"]
    assert choice["chosen_learning_rate"] == pytest.approx(rows[at]["learning_rate"] / 10)
    # the bias correction: a constant loss smooths to itself from the first step
    assert training.smoothed([2.0] * 5) == pytest.approx([2.0] * 5)


def procedure_root(tmp_path, airport, runways):
    """A tmp CIFP procedure tree with an RNAV(GPS) document for each of ``runways`` at ``airport`` (only its bytes are
    read here)."""
    root = tmp_path / "procedures"
    details = root / airport / "procedure-details"
    details.mkdir(parents=True)
    index = {"runways": [{"runwayIdent": f"RW{r}", "procedures": [{"procedureFamily": "RNAV_GPS",
                                                                   "procedureUid": f"R{r}"}]} for r in runways]}
    (details / "index.json").write_text(json.dumps(index))
    for r in runways:
        (details / f"R{r}.json").write_text(json.dumps({"runway": r}))
    return root


def run_runner(tmp_path, monkeypatch, *more, airports=("KXXX",), selection="landed", outcomes=("landed", "landed")):
    """`prior_train.main` on a synthetic artefact of ``airports``: every write root under tmp, the closed-loop check of
    the runner stubbed (the synthetic artefact has no reference), under the rule ``selection`` (D75), the artefact's
    first and second flight of each split and airport of stored outcomes ``outcomes``. Returns ``(artefact, out, argv,
    checked)``."""
    from ts_transformer.experiments import prior_train
    from io_utils import file_sha256
    from ts_transformer.tests.support import prior_artefact

    artefact = tmp_path / "artefact"
    prior_artefact(artefact, interval_s=4.0, airports=airports, outcomes=outcomes)
    checked = []
    monkeypatch.setattr(prior_train, "open_closed_loop", lambda *given: checked.append(given) or (None, {}, None))
    procedures = tmp_path / "procedures"
    for code in airports:
        procedure_root(procedures, code, ("09", "09L"))
    files = {path: file_sha256(path) for path in sorted(artefact.rglob("*")) if path.is_file()}
    out = tmp_path / "run"
    argv = ["--instructions", str(artefact), "--row-interval-s", "4", "--executor", str(tmp_path / "executor"),
            "--variant", "full", "--selection", selection, "--out", str(out),
            "--sample", "1", "--device", "cpu", "--procedure-root", str(procedures / "procedures"),
            "--d-model", "32", "--layers", "1", "--heads", "4", "--feedforward", "64", "--max-epochs", "2",
            "--warmup-steps", "1", *more]
    assert prior_train.main(argv) == 0
    # B8, D75: the selection is applied as the sentences are read; the artefact is never changed
    assert {path: file_sha256(path) for path in sorted(artefact.rglob("*")) if path.is_file()} == files
    return artefact, out, argv, checked


def test_the_runner_trains_a_smoke_run_into_a_new_directory(tmp_path, monkeypatch):
    from ts_transformer.experiments import prior_train
    from ts_transformer.prior.checkpoint import load_checkpoint
    from ts_transformer.prior.source import artefact_identity

    artefact, out, argv, checked = run_runner(tmp_path, monkeypatch)
    assert checked == [(artefact, tmp_path / "executor")]
    assert {p.name for p in out.iterdir()} == {"checkpoint.pt", "config.json", "memory.json", "history.json",
                                              "procedure_masks.json"}
    config = json.loads((out / "config.json").read_text())
    assert config["sample"] == {"per_airport_and_split": 1, "seed": 1337} and "checks" not in config
    assert config["sentences"] == {"train": 1, "select": 1}
    memory = json.loads((out / "memory.json").read_text())
    assert memory["batches"][0]["sentences"] == 1 and memory["gpu_peak_reserved_bytes"] is None
    masks = json.loads((out / "procedure_masks.json").read_text())
    assert set(masks["procedure_data"]["KXXX"]) == {"09", "09L"}
    loaded = load_checkpoint(out / "checkpoint.pt", artefact_identity(artefact, 4.0, "landed"))
    assert loaded.model.config.d_model == 32
    assert loaded.run["sample"] == config["sample"]                  # a smoke checkpoint says so itself
    with pytest.raises(SystemExit):
        prior_train.main(argv)                                       # never over an existing run


def test_a_run_started_early_makes_its_checks_then_waits_for_its_turn_before_it_writes(tmp_path, monkeypatch):
    """`--gate` (a campaign's step started early): with no turn given, the run stops before it writes a file; given its
    turn, it trains the run an ungated one trains."""
    import io

    from ts_transformer.prior.checkpoint import load_checkpoint
    from ts_transformer.prior.source import artefact_identity

    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with pytest.raises(SystemExit, match="stopped before this step's turn"):
        run_runner(tmp_path, monkeypatch, "--gate")
    assert not (tmp_path / "run").exists()
    runs = {}
    for name, more in (("gated", ("--gate",)), ("ungated", ())):
        (tmp_path / name).mkdir()
        monkeypatch.setattr("sys.stdin", io.StringIO("go\n"))
        artefact, out, _, checked = run_runner(tmp_path / name, monkeypatch, *more)
        assert len(checked) == 1
        runs[name] = load_checkpoint(out / "checkpoint.pt", artefact_identity(artefact, 4.0, "landed"))
    gated, ungated = (runs[name].model.state_dict() for name in ("gated", "ungated"))
    assert all(torch.equal(gated[key], ungated[key]) for key in ungated)


def test_a_landed_run_trains_on_the_landed_sentences_and_a_run_under_another_rule_is_refused(tmp_path, monkeypatch):
    """B8, D75: of two flights a split, the second's stored outcome not a landing, `landed` trains and stops on the
    first alone and records the counts; the checkpoint is refused against the identity of `all`, by name."""
    from labeller.artefact import SPLITS
    from ts_transformer.prior.checkpoint import load_checkpoint
    from ts_transformer.prior.selection import selection_totals
    from ts_transformer.prior.source import artefact_identity

    artefact, out, _, _ = run_runner(tmp_path, monkeypatch, "--sample", "2",
                                               outcomes=("landed", "landing_failed"))
    config = json.loads((out / "config.json").read_text())
    assert config["sentences"] == {"train": 1, "select": 1}
    assert config["identity"]["selection"]["rule"] == "landed"
    assert selection_totals(config["identity"]["selection"]) == {
        split: {"kept": 1, "left_out_fault": 0, "left_out_outcome": 1} for split in SPLITS}
    load_checkpoint(out / "checkpoint.pt", artefact_identity(artefact, 4.0, "landed"))
    with pytest.raises(ValueError, match=r"\['selection'\] differ"):
        load_checkpoint(out / "checkpoint.pt", artefact_identity(artefact, 4.0, "all"))


def test_the_range_test_mode_writes_its_rows_and_choice_and_trains_nothing(tmp_path, monkeypatch):
    _, out, _, _ = run_runner(tmp_path, monkeypatch, "--lr-range-steps", "6", "--lr-range-low", "1e-5",
                              "--lr-range-high", "1e-3")
    assert {p.name for p in out.iterdir()} == {"config.json", "memory.json", "lr_range.json"}
    written = json.loads((out / "lr_range.json").read_text())
    assert (written["steps"], written["low"], written["high"]) == (6, 1e-5, 1e-3) and len(written["rows"]) == 6
    assert written["chosen_learning_rate"] == training.range_choice(written["rows"])["chosen_learning_rate"]
    for bad in (["--lr-range-steps", "1"], ["--lr-range-steps", "6", "--lr-range-low", "1e-2", "--lr-range-high", "1e-3"]):
        with pytest.raises(SystemExit):
            run_runner(tmp_path / bad[-1], monkeypatch, *bad)
        assert not (tmp_path / bad[-1] / "run").exists()                 # refused before anything is written


def test_the_memory_check_only_writes_the_check_and_trains_nothing(tmp_path, monkeypatch):
    _, out, _, _ = run_runner(tmp_path, monkeypatch, "--memory-check-only")
    assert {p.name for p in out.iterdir()} == {"config.json", "memory.json"}
    assert json.loads((out / "memory.json").read_text())["batches"]


def test_a_fold_trains_without_its_held_out_airport_and_scores_it_on_its_select_days(tmp_path, monkeypatch):
    _, out, _, _ = run_runner(tmp_path, monkeypatch, "--held-out", "KYYY", "--sample", "2",
                                 airports=("KXXX", "KYYY"))
    config = json.loads((out / "config.json").read_text())
    assert config["run"] == {"airports": ["KXXX", "KYYY"], "held_out": "KYYY"}
    assert config["sentences"] == {"train": 2, "select": 2}         # KXXX's alone
    held_out = json.loads((out / "held_out.json").read_text())
    assert held_out["airport"] == "KYYY" and held_out["steps"] > 0 and np.isfinite(held_out["loss_per_step"])
    assert held_out["first_step_runway"]["sentences"] == 2                   # §5: a readout of a fold


def test_the_first_step_runway_counts_the_sentences_whose_top_class_is_the_labelled_one(words):
    """§5's first-step runway: a model whose runway head puts its largest logit on the labelled class at the first
    predicted step scores every sentence, one that puts it on another class none; only the first step is read."""
    from vocabulary.words import RUNWAY
    from ts_transformer.prior.train import first_step_runway

    rng = np.random.default_rng(0)
    sentences = [prior_sentence(rng, words, candidates=3, rows=20, first_step=6) for _ in range(5)]

    class Oracle(nn.Module):
        def __init__(self, shift):
            super().__init__()
            self.shift = shift

        def forward(self, rows):
            classes = 2 + 3                                                  # unchanged, go-around, 3 candidates
            target = (rows.targets[..., RUNWAY] + torch.where(rows.first, self.shift, 0)) % classes
            runway = nn.functional.one_hot(target, classes).float()
            runway[~rows.first] = nn.functional.one_hot((target[~rows.first] + 1) % classes, classes).float()
            return Outputs([runway], [])

    assert first_step_runway(Oracle(0), sentences, 4096, CPU) == {"sentences": 5, "top1": 5, "share": 1.0}
    assert first_step_runway(Oracle(1), sentences, 4096, CPU)["top1"] == 0


def test_the_memory_check_takes_the_batch_of_the_most_row_candidates(words):
    """§12 B3: the batches checked are the one with the most padded rows × sentences × candidates and the one of the
    longest sentences."""
    from ts_transformer.prior.train import largest_batches

    rng = np.random.default_rng(0)
    sentences = [prior_sentence(rng, words, rows=n, candidates=k) for n, k in ((30, 2), (30, 2), (60, 2), (31, 8))]
    most, longest = largest_batches(sentences, 64)
    assert [sentences[i].rows for i in most] == [31] and sentences[most[0]].candidates.shape[1] == 8
    assert [sentences[i].rows for i in longest] == [60]


def test_the_runner_prints_the_selection_of_train_and_select_only(tmp_path, monkeypatch, capsys):
    """D85, D120: the run counts the selection of every split for its identity, and prints train's and select's alone —
    nothing of val is shown before the base's one validation readout."""
    run_runner(tmp_path, monkeypatch, outcomes=("landed", "landing_failed"))
    printed = capsys.readouterr().out
    (line,) = [json.loads(text) for text in printed.splitlines() if text.startswith('{"artefact_selection"')]
    assert set(line["artefact_selection"]) == {"train", "select"}
    assert '"val"' not in printed


def test_a_fold_through_the_runner_reads_nothing_of_its_held_out_airport_to_train(tmp_path, monkeypatch):
    """§5 (D39): a fold's training reads nothing of its held-out airport — its sentences changed (every height 500 m up),
    the checkpoint's weights and the history are the same, bit for bit; only the held-out score moves."""
    import dataclasses

    import torch

    from ts_transformer.prior import source as source_module
    from ts_transformer.prior.batch import OWN_FEATURES

    a = run_runner(tmp_path / "a", monkeypatch, "--held-out", "KYYY", "--sample", "2", airports=("KXXX", "KYYY"))[1]
    real = source_module.ArtefactSource.sentences

    def moved(self, split, airport, *given, **named):
        out = real(self, split, airport, *given, **named)
        if airport != "KYYY":
            return out
        height = OWN_FEATURES.index("height_above_elevation")
        return [dataclasses.replace(s, own=s.own + 0.5 * (np.arange(s.own.shape[1]) == height)) for s in out]

    monkeypatch.setattr(source_module.ArtefactSource, "sentences", moved)
    b = run_runner(tmp_path / "b", monkeypatch, "--held-out", "KYYY", "--sample", "2", airports=("KXXX", "KYYY"))[1]
    weights = [torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)["state"] for run in (a, b)]
    assert weights[0].keys() == weights[1].keys()
    assert all(torch.equal(weights[0][name], weights[1][name]) for name in weights[0])
    histories = [json.loads((run / "history.json").read_text()) for run in (a, b)]
    assert [[{k: v for k, v in row.items() if k != "seconds"} for row in h["epochs"]] for h in histories] == [
        [{k: v for k, v in row.items() if k != "seconds"} for row in histories[0]["epochs"]]] * 2
    held = [json.loads((run / "held_out.json").read_text())["loss_per_step"] for run in (a, b)]
    assert held[0] != held[1]
