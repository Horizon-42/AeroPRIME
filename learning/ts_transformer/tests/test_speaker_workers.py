"""Stage C, C10: the speakers of a round in worker processes (`campaign.speaker_workers`; post-training §8 C10) — on
A26's one-flight synthetic artefact (the fixture of `test_window_loop`); every write root under tmp."""

from __future__ import annotations

import gc
import json
import os
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ts_transformer.campaign import round_readout, round_speak
from ts_transformer.campaign import round_loop, speaker_workers
from ts_transformer.campaign.round_draw import batches
from ts_transformer.campaign.round_loop import (
    STAGE_C, open_campaign, run_campaign, speak_round, start_model, window_record,
)
from ts_transformer.campaign.round_settings import BY_RULE, ON_SPEAK_DEVICE
from ts_transformer.campaign.round_speak import launch_of
from ts_transformer.campaign.speaker_workers import Speakers
from traffic_windows.kind_names import INSERTED
from ts_transformer.tests.test_grpo_round import _ahead
from ts_transformer.tests.test_round_loop import _context, _digest, _same_ends, _settings, short_round
from ts_transformer.tests.test_window_loop import CPU, setup  # noqa: F401


def test_speakers_give_the_groups_and_the_record_of_speaking_here(setup, tmp_path, monkeypatch):
    """Two worker processes speak a round's two batches (two short windows of the one flight, `short_round`'s, drawn by
    the workers too: the draw is patched before the fork): the same groups files, byte for byte, and the same record as
    speaking here; the round's model file is gone after; a worker refuses a batch whose windows are not the campaign's;
    one worker is no speakers."""
    s = setup
    context = _context(s)
    settings = _settings(continuations=2)
    model, _ = start_model(context, settings)
    windows = [_ahead(s["windows"][0])] * 2
    monkeypatch.setattr(round_loop, "draw_round", lambda context, per_kind, rng: (windows, {}))
    assert len(batches(windows, settings.batch_windows)) == 2
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    record = speak_round(model, context, windows, settings, 0, here)
    speakers = Speakers(context, settings, 2, CPU)
    try:
        assert gc.get_freeze_count() > 0                  # D181 (60): frozen before the fork, while the workers live
        assert speak_round(model, context, windows, settings, 0, there, speakers) == record
    finally:
        speakers.close()
    assert gc.get_freeze_count() == 0
    assert sorted(p.name for p in there.iterdir()) == ["groups_0.pt", "groups_1.pt", "record_0.json", "record_1.json",
                                                       "rollouts_0.pt", "rollouts_1.pt"]
    assert [json.loads((there / f"record_{k}.json").read_text())["record"] for k in (0, 1)] == \
        [json.loads((here / f"record_{k}.json").read_text())["record"] for k in (0, 1)]          # written by the workers
    assert all((here / name).read_bytes() == (there / name).read_bytes()
               for name in ("groups_0.pt", "groups_1.pt", "rollouts_0.pt", "rollouts_1.pt"))
    torch.save(model.state_dict(), tmp_path / "state.pt")
    wrong = [{**window_record(windows[0]), "row0_s": windows[0].row0_s + 4.0}]
    with pytest.raises(ValueError, match="other windows"):
        speaker_workers._speak(1, 0, str(tmp_path / "state.pt"), str(tmp_path), 0, [0], wrong, launch_of())
    with pytest.raises(ValueError, match="2 or more"):
        Speakers(context, settings, 1, CPU)


def test_a_speaking_worker_sets_its_cuda_allocator_before_it_uses_the_gpu(monkeypatch):
    """D188 (2): a worker's initialiser sets the CUDA allocator of its process (`SPEAKER_ALLOCATOR`, read at its first
    CUDA call), whatever the campaign's shell set; its torch on one thread; its handler of the host cap's signal
    (D193 (4))."""
    import signal

    import torch._inductor.config as inductor

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(inductor, "compile_threads", inductor.compile_threads)
    threads, handler = torch.get_num_threads(), signal.getsignal(signal.SIGUSR1)
    try:
        speaker_workers._initialise_speaker()
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == speaker_workers.SPEAKER_ALLOCATOR == "expandable_segments:True"
        assert torch.get_num_threads() == 1 and inductor.compile_threads == 1
        assert signal.getsignal(signal.SIGUSR1) is speaker_workers._past_host_share
    finally:
        torch.set_num_threads(threads)
        signal.signal(signal.SIGUSR1, handler)


def test_each_speaker_speaks_with_the_round_s_model_and_a_dead_one_fails_the_round(setup, tmp_path, monkeypatch):
    """Through the pool: in two rounds with two different models, every batch is spoken with that round's model (the
    worker reloads it each round) and the campaign's windows; a worker that dies fails the round with
    `BrokenProcessPool`, never hangs it. (The workers' one thread, `_initialise_speaker`, is not tested here: the suite
    runs with one OpenMP thread, where a fork never hangs.)"""
    from concurrent.futures.process import BrokenProcessPool

    s = setup
    context = _context(s)
    settings = _settings(continuations=2)
    windows = [_ahead(s["windows"][0])] * 2
    monkeypatch.setattr(round_loop, "draw_round", lambda context, per_kind, rng: (windows, {}))

    def spoken(model, context, windows, places, settings, round_, directory, k):
        if round_ == 9:
            os._exit(1)
        return {"round": round_, "k": k, "digest": _digest(model), "windows": [window_record(windows[i]) for i in places]}

    monkeypatch.setattr(round_loop, "speak_batch", spoken)
    speakers = Speakers(context, settings, 2, CPU)
    places = batches(windows, settings.batch_windows)
    try:
        for round_, shift in ((0, 0.01), (1, -0.02)):
            model, _ = start_model(context, settings)
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(shift)
            parts = speakers.speak(model, windows, places, round_, tmp_path, range(len(places)), launch_of())
            assert [(x["round"], x["k"]) for x in parts] == [(round_, 0), (round_, 1)]
            assert all(abs(x["digest"] - _digest(model)) < 1e-6 for x in parts)
            assert [x["windows"] for x in parts] == [[window_record(windows[i]) for i in p] for p in places]
            assert not (tmp_path / "speaking_model.pt").exists()
        with pytest.raises(BrokenProcessPool):
            speakers.speak(model, windows, places, 9, tmp_path, range(len(places)), launch_of())
        assert not (tmp_path / "speaking_model.pt").exists()
    finally:
        speakers.close()


def test_the_selection_readout_through_two_workers_is_the_one_process_readout(setup, tmp_path, monkeypatch):
    """C13: the readout's batches read by two speaking workers give the ends of the one-process readout, window for
    window (the words, the rewards, the states), and the same sums; a worker refuses readout windows not its own."""
    s = setup
    context = _context(s)
    settings = _settings()
    model, _ = start_model(context, settings)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)                                   # not the model at the start: the reading's model reaches them
    (real,) = round_readout.selection_windows(context, settings)
    select = [_ahead(real)] * 2           # one short window twice (`_ahead`): two batches, each window its own numbers
    monkeypatch.setattr(round_loop, "selection_windows", lambda context, settings, split="select": select)
    places = batches(select, settings.batch_windows)
    assert places == [[0], [1]]
    here = [round_readout.read_batch(model, context, select, p, settings, "select") for p in places]
    speakers = Speakers(context, settings, 2, CPU)
    try:
        there = speakers.read(model, select, places, "select", 0, ON_SPEAK_DEVICE)
        for a, b in zip(here, there, strict=True):
            _same_ends(a, b)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(-0.03)                              # a second reading's model: a worker keeping the first's fails
        again = [round_readout.read_batch(model, context, select, p, settings, "select") for p in places]
        with pytest.raises(AssertionError):                # the second model says otherwise: the check can fail
            _same_ends(here[0], again[0])
        for a, b in zip(again, speakers.read(model, select, places, "select", 0, ON_SPEAK_DEVICE), strict=True):
            _same_ends(a, b)
        assert (round_loop.selection_readout(model, context, select, settings, speakers=speakers)
                == round_loop.selection_readout(model, context, select, settings))
        wrong = [{**window_record(select[0]), "row0_s": real.row0_s + 4.0}]
        with pytest.raises(ValueError, match="other readout windows"):
            speakers.pools["cpu"].submit(speaker_workers._read, 99, str(tmp_path / "x.pt"), "select", [0], wrong, 0).result()
    finally:
        speakers.close()


def test_readout_windows_given_at_the_fork_are_read_and_never_drawn_again(setup, tmp_path, monkeypatch):
    """A reader's own readout windows (a fixed test list rebuilt from its records, `campaign_test`) given to the
    workers at their fork are the windows they read: no worker draws the split's selection (the draw here fails), and
    the ends are the one-process readout's."""
    s = setup
    context = _context(s)
    settings = _settings()
    model, _ = start_model(context, settings)
    (real,) = round_readout.selection_windows(context, settings)
    given = [_ahead(real)]

    def drawn(*a, **k):
        raise AssertionError("a worker drew the selection")
    monkeypatch.setattr(round_loop, "selection_windows", drawn)
    here = round_readout.read_batch(model, context, given, [0], settings, "select")
    speakers = Speakers(context, settings, 2, CPU, selection={"select": given})
    try:
        (there,) = speakers.read(model, given, [[0]], "select", 0, ON_SPEAK_DEVICE)
        _same_ends(here, there)
    finally:
        speakers.close()


def test_a_draw_reaches_each_window_s_numbers_here_and_through_the_workers(setup, tmp_path, monkeypatch):
    """P48 (D161): the ceiling readout's draw d reads each window with `readout_numbers(seed, place, d)`, in one process
    and through the workers (forked after the numbers are recorded to a file, so they record too)."""
    s = setup
    context = _context(s)
    settings = _settings()
    model, _ = start_model(context, settings)
    (real,) = round_readout.selection_windows(context, settings)
    select = [_ahead(real)] * 2
    monkeypatch.setattr(round_loop, "selection_windows", lambda context, settings, split="select": select)
    log = tmp_path / "numbers.txt"
    numbers = round_readout.readout_numbers

    def recorded(seed, place, draw=0):
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{seed} {place} {draw}\n")
        return numbers(seed, place, draw)

    monkeypatch.setattr(round_readout, "readout_numbers", recorded)
    places = batches(select, settings.batch_windows)
    round_readout.read_batch(model, context, select, places[0], settings, "select", 2)
    speakers = Speakers(context, settings, 2, CPU)
    try:
        speakers.read(model, select, places, "select", 3, ON_SPEAK_DEVICE)
    finally:
        speakers.close()
    assert sorted(log.read_text().splitlines()) == ["1337 0 2", "1337 0 3", "1337 1 3"]


def test_the_memory_sampler_sees_a_peak_freed_before_the_end_and_raises_its_failure(monkeypatch):
    """O15: memory taken and freed inside the measured block counts in its peak (the sampling thread sees it), and a
    failure of the thread is raised, not left as a smaller peak."""
    import threading
    import time

    with speaker_workers._PeakSampler(speaker_workers._own_memory()["swapped"]) as sampled:
        start = sampled.peak
        block = np.ones(400 << 20, dtype=np.uint8)                       # 400 MiB, written: resident
        time.sleep(3 * speaker_workers.PEAK_SAMPLE_S)
        del block
        time.sleep(speaker_workers.PEAK_SAMPLE_S)
    assert sampled.peak - start >= 380 << 20
    own = speaker_workers._own_memory

    def failing():
        if threading.current_thread() is not threading.main_thread():
            raise OSError("smaps_rollup unreadable")
        return own()

    monkeypatch.setattr(speaker_workers, "_own_memory", failing)
    with pytest.raises(RuntimeError, match="the memory sampler failed"):
        with speaker_workers._PeakSampler(0):
            time.sleep(3 * speaker_workers.PEAK_SAMPLE_S)


def test_n_workers_are_refused_by_name_where_one_workers_measured_memory_does_not_fit(setup, monkeypatch):
    """O15: one worker speaks the first batch of the round to come and its memory is measured (here on the CPU: the host
    only); N workers fit when N times its peak is at most what is available plus what it holds already, and the pass
    (on a GPU) when its growth and what the other workers hold fit in the free memory; refused by name otherwise."""
    gib = 1 << 30
    held = {"reader_model": gib // 4, "series": gib // 2, "round_flights": 100}
    measured = {"host": {"peak": 2 * gib, "now": 1 * gib}, "gpu": {"peak": 1 * gib, "now": gib // 4}, "held": held}
    passed = {"peak": 3 * gib, "now": gib // 2, "groups": 4}
    # host: 3 × (2 + 0.5 series) = 7.5 ≤ 6.5 + 1; GPU: 3 × (1 + 0.25 model) = 3.75 ≤ 3.75 + 0.25, the pass
    # 2.5 + 2 × (0.25 + 0.25) + 0.25 = 3.75 ≤ 3.75
    assert speaker_workers.workers_fit(3, measured, passed, {"host": int(6.5 * gib), "gpu": int(3.75 * gib)},
                                  held_now=True) == []
    short = speaker_workers.workers_fit(3, measured, passed, {"host": 6 * gib, "gpu": int(3.25 * gib)}, held_now=True)
    assert [line.split(":")[0] for line in short] == ["host", "gpu", "gpu"]
    assert "3 workers speaking need 7.5 GiB" in short[0] and "the pass beside 3 workers needs 3.8 GiB more" in short[2]
    assert [line.split(":")[0] for line in speaker_workers.workers_fit(3, measured, passed, {"host": int(6.5 * gib),
                                                                                      "gpu": int(3.7 * gib)},
                                                                      held_now=True)] == ["gpu"]
    on_cpu = {**measured, "gpu": None}                     # the readout's model on the host: 3 × 2.75 = 8.25 ≤ 7.25 + 1
    assert speaker_workers.workers_fit(3, on_cpu, None, {"host": int(7.25 * gib), "gpu": None}, held_now=True) == []
    assert speaker_workers.workers_fit(3, on_cpu, None, {"host": 7 * gib, "gpu": None}, held_now=True)
    s = setup
    context = _context(s)
    short_round(monkeypatch, s)                            # before the fork: the workers draw the short round too
    speakers = Speakers(context, _settings(continuations=2), 2, CPU)
    try:
        settings = _settings(continuations=2)
        measure = speaker_workers.require_workers_fit(speakers, context, settings, 0, start_model(context, settings)[0])
        assert measure["pass"] is None and measure["measured"]["gpu"] is None and measure["measured"]["windows"] >= 1
        assert measure["measured"]["host"]["peak"] >= measure["measured"]["host"]["now"] > 0
        held = measure["measured"]["held"]
        assert held["round_flights"] == 1 and held["series"] > 0 and held["reader_model"] == sum(
            p.numel() * p.element_size() for p in (*start_model(context, settings)[0].parameters(),
                                                   *start_model(context, settings)[0].buffers()))
        monkeypatch.setattr(speaker_workers, "available_memory", lambda device: {"host": 0, "gpu": None})
        with pytest.raises(SystemExit, match=r"do not fit \(O15\): host: 2 workers speaking need"):
            speaker_workers.require_workers_fit(speakers, context, settings, 0, start_model(context, settings)[0])
    finally:
        speakers.close()


def test_with_nothing_held_yet_the_workers_and_the_pass_need_their_whole_peaks():
    """D167: a fit read from a recorded measure, before this process uses the GPU (``held_now`` false): N workers need N
    times a worker's peak and what it holds besides of the free memory, the pass its whole peak beside what each
    worker holds."""
    gib = 1 << 30
    held = {"reader_model": gib // 4, "series": gib // 2, "round_flights": 100}
    measured = {"host": {"peak": 2 * gib, "now": 1 * gib}, "gpu": {"peak": 1 * gib, "now": gib // 4}, "held": held}
    passed = {"peak": 3 * gib, "now": gib // 2, "groups": 4}
    # host: 3 × 2.5 = 7.5; GPU: 3 × 1.25 = 3.75; the pass 3 + 3 × (0.25 + 0.25) = 4.5
    assert speaker_workers.workers_fit(3, measured, passed, {"host": int(7.5 * gib), "gpu": int(4.5 * gib)},
                                  held_now=False) == []
    short = speaker_workers.workers_fit(3, measured, passed, {"host": int(7.4 * gib), "gpu": int(4.4 * gib)},
                                   held_now=False)
    assert [line.split(":")[0] for line in short] == ["host", "gpu"] and "the pass beside 3 workers" in short[1]
    # the workers on the GPU beside what this process holds after a pass: 3 × 1.25 = 3.75 > 4.2 − 0.5
    short = speaker_workers.workers_fit(3, measured, {"peak": gib // 2, "now": gib // 2, "groups": 4},
                                   {"host": 8 * gib, "gpu": int(4.2 * gib)}, held_now=False)
    assert len(short) == 1 and short[0].startswith("gpu: 3 workers speaking need 3.8 GiB")


def _measure(workers):
    """A measure as `require_workers_fit` returns it (on the CPU: the host only)."""
    return {"speak_workers": workers, "pass": None, "available": {"host": 64 << 30, "gpu": None},
            "measured": {"host": {"peak": 1 << 30, "now": 1 << 29}, "gpu": None,
                         "held": {"reader_model": 1 << 20, "series": 1 << 20, "round_flights": 1}},
            "cpu_workers": 0, "cpu_measured": None}


def test_the_rule_and_its_cpu_workers_are_refused_by_name_where_they_do_not_go_together():
    """D191: the CPU's batches need CPU workers and CPU workers need batches, beside workers on another device; a period
    of 1 or more, at most its batches on the CPU."""
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    assert speaker_workers.cpu_workers_refused(0, 0, cuda) is None and speaker_workers.cpu_workers_refused(2, 2, cuda) is None
    assert "needs --cpu-workers" in speaker_workers.cpu_workers_refused(0, 2, cuda)
    assert "--cpu-workers needs --cpu-batches" in speaker_workers.cpu_workers_refused(2, 0, cuda)
    assert "the speak device is the CPU" in speaker_workers.cpu_workers_refused(2, 2, cpu)
    assert speaker_workers.cpu_workers_refused(0, 2, cpu) is None                      # every batch on the CPU already
    for batches, period in ((3, 2), (0, 0), (-1, 2)):
        with pytest.raises(ValueError, match=f"cpu_batches {batches} of every cpu_period {period}"):
            _settings(cpu_batches=batches, cpu_period=period)


def test_a_batch_the_rule_gives_a_device_without_workers_is_refused_by_name_when_it_is_spoken_or_read(tmp_path):
    """D191, D249: speakers take a campaign's settings as they are; a batch that the rule gives a device without
    workers is refused by name when it is spoken or read by the rule, before any task, while a readout on the speak
    device reads; CPU workers beside a CPU speak device are refused when the speakers are made."""
    speakers = object.__new__(Speakers)
    speakers.pools, speakers.device = {"cuda": None}, torch.device("cuda")
    speakers.settings = SimpleNamespace(cpu_batches=1, cpu_period=2, gpu_squares=0)
    speakers.stage = SimpleNamespace(kinds=STAGE_C.kinds)
    windows, places = [0, 1], [[0], [1]]
    assert speakers._kinds(windows, places, by_rule=False) == ["cuda", "cuda"]
    for refused in (lambda: speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, [0, 1], {}),
                    lambda: speakers.read(torch.nn.Linear(1, 1), windows, places, "select", 0, BY_RULE)):
        with pytest.raises(ValueError, match=r"gives \['cpu'\] batches and no speaking workers"):
            refused()
    assert not list(tmp_path.iterdir())                        # refused before the model is written
    with pytest.raises(ValueError, match="the speak device is the CPU"):
        Speakers(SimpleNamespace(device=CPU), _settings(cpu_batches=1, cpu_period=2), 1, CPU, cpu_workers=1)


def test_each_devices_workers_take_its_batches_in_order(tmp_path):
    """D191: with workers on two devices, each batch of a round goes to the workers of the device the rule gives it,
    each device's in the batches' order, and every batch of the selection readout to the speak device's (every round's
    readout on one device, whatever rule spoke the round), or by the rule each to its rule's device (D249); the results
    come back in batch order."""
    from concurrent.futures import Future

    class Pool:
        def __init__(self):
            self.places = []

        def submit(self, task, *args):
            places = args[5] if task is speaker_workers._speak else args[3]
            self.places.append(places[0])
            done = Future()
            done.set_result(places[0])
            return done

    speakers = object.__new__(Speakers)
    speakers.pools = {"cuda": Pool(), "cpu": Pool()}
    speakers.device = torch.device("cuda")
    speakers.settings = SimpleNamespace(cpu_batches=2, cpu_period=5, gpu_squares=0)
    speakers.stage = SimpleNamespace(record=lambda w: w, kinds=STAGE_C.kinds)
    speakers.readings, speakers.speakings = 0, 0
    speakers.deferred = {"cuda": [], "cpu": []}
    windows, places = list(range(7)), [[k] for k in range(7)]
    model = torch.nn.Linear(1, 1)
    assert speakers.speak(model, windows, places, 0, tmp_path, list(range(7)), {}) == list(range(7))
    assert speakers.pools["cpu"].places == [0, 1, 5, 6] and speakers.pools["cuda"].places == [2, 3, 4]
    assert speakers.read(model, windows, places, "select", 0, ON_SPEAK_DEVICE) == list(range(7))   # the speak device
    assert speakers.pools["cpu"].places == [0, 1, 5, 6] and speakers.pools["cuda"].places == [2, 3, 4, *range(7)]
    speakers.pools = {"cuda": Pool(), "cpu": Pool()}                     # D249: the readout by the rule, as a round
    assert speakers.read(model, windows, places, "select", 0, BY_RULE) == list(range(7))
    assert speakers.pools["cpu"].places == [0, 1, 5, 6] and speakers.pools["cuda"].places == [2, 3, 4]
    speakers.pools = {"cuda": Pool(), "cpu": Pool()}                     # batches 1 and 5 heavy: on the speak device
    speakers.settings.gpu_squares = 9
    heavy = [SimpleNamespace(signal_indices=range(3 if k in (1, 5) else 2)) for k in range(7)]
    assert speakers.speak(model, heavy, places, 0, tmp_path, list(range(7)), {}) == list(range(7))
    assert speakers.pools["cpu"].places == [0, 6] and speakers.pools["cuda"].places == [1, 2, 3, 4, 5]
    speakers.pools = {"cuda": Pool(), "cpu": Pool()}
    assert speakers.read(model, heavy, places, "select", 0, BY_RULE) == list(range(7))
    assert speakers.pools["cpu"].places == [0, 6] and speakers.pools["cuda"].places == [1, 2, 3, 4, 5]


def _held_device(_):
    """What a speaking worker was forked with (`Speakers`): its device's kind and its GPU budget."""
    return speaker_workers._SPEAKER["device"].type, speaker_workers._SPEAKER["gpu_budget"]


def test_each_pool_of_workers_is_forked_with_its_own_device_and_budget(tmp_path):
    """D191: beside the workers on the speak device (its GPU budget theirs), the CPU workers are forked with the CPU and
    no budget (no worker touches the GPU here); a rule that speaks batches on the CPU beside another device refuses a
    round spoken without speakers, before any change."""
    context = SimpleNamespace(device=CPU, speaking_holder=None)
    speakers = Speakers(context, _settings(cpu_batches=1, cpu_period=2), 1, torch.device("cuda"), gpu_budget=123,
                        cpu_workers=1)
    try:
        assert speakers.pools["cuda"].submit(_held_device, 0).result() == ("cuda", 123)
        assert speakers.pools["cpu"].submit(_held_device, 0).result() == ("cpu", None)
    finally:
        speakers.close()
    stage = SimpleNamespace(batches=lambda windows, settings: [[0], [1]], kinds=STAGE_C.kinds)
    with pytest.raises(ValueError, match="needs CPU speaking workers"):
        speak_round(None, SimpleNamespace(device=torch.device("cuda")), [0, 1], _settings(cpu_batches=1, cpu_period=2),
                    0, tmp_path, stage=stage)


def test_a_round_takes_each_batchs_device_from_its_stage(tmp_path):
    """The user (2026-11-17): a round's batches go to the devices its stage gives (`Stage.kinds`; stage D's merged
    batches no longer follow the rule by index): a stage that gives the CPU a batch beside a rule without CPU batches
    is refused for want of CPU speaking workers."""
    stage = SimpleNamespace(batches=lambda windows, settings: [[0], [1]],
                            kinds=lambda windows, places, settings, speak: ["cpu"] * len(places))
    with pytest.raises(ValueError, match="needs CPU speaking workers"):
        speak_round(None, SimpleNamespace(device=torch.device("cuda")), [0, 1], _settings(), 0, tmp_path,
                    stage=stage)


class _LevelPool:
    """Six workers on threads (D191's levels): each task held a moment, the most running at once counted by budget; a
    batch raises ``error`` at each budget of ``fails``."""

    def __init__(self, fails, error):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        self.fails, self.error = fails, error
        self.threads, self.lock = ThreadPoolExecutor(6), threading.Lock()
        self.asked, self.running, self.most, self.at = [], 0, {}, {}

    def submit(self, task, *args):
        import threading
        import time

        k, budget = args[4], args[-1]                     # `_speak`'s (speaking, round, state, directory, k, …)
        self.asked.append((k, budget))

        def run():
            with self.lock:
                self.running += 1
                self.most[budget] = max(self.most.get(budget, 0), self.running)
            begun = time.monotonic()
            threading.Event().wait(0.05)
            self.at[(k, budget)] = (begun, time.monotonic())             # its start and end
            with self.lock:
                self.running -= 1
            if budget in self.fails.get(k, ()):
                raise self.error("past its share")
            return k

        return self.threads.submit(run)


def test_a_batch_past_its_workers_share_is_spoken_again_after_the_others_at_fewer_at_once(tmp_path):
    """D191 (the user, 2026-10-10: the peaks last): a batch whose GPU worker runs out of its share is spoken again once
    the others are spoken, at each level in turn (fewer at once, more memory), at most a level's number at once, each
    level's batches in batch order; the results in batch order; past the last level, or with no level, the out of
    memory fails the round."""
    gib = 1 << 30
    fails = {1: (None,), 3: (None, 2 * gib), 4: (None,), 5: (None,)}  # the budgets each batch runs out of
    speakers = object.__new__(Speakers)
    speakers.pools, speakers.device = {"cuda": _LevelPool(fails, torch.OutOfMemoryError)}, torch.device("cuda")
    speakers.settings = SimpleNamespace(cpu_batches=0, cpu_period=1, gpu_squares=0)
    speakers.deferred = {"cuda": [(2, 2 * gib), (1, 4 * gib)]}
    speakers.stage = SimpleNamespace(record=lambda w: w, kinds=STAGE_C.kinds)
    speakers.readings, speakers.speakings = 0, 0
    windows, places = list(range(6)), [[k] for k in range(6)]
    assert speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(6)), {}) == list(range(6))
    pool = speakers.pools["cuda"]
    assert pool.asked[:6] == [(k, None) for k in range(6)]
    assert [k for k, budget in pool.asked if budget == 2 * gib] == [1, 3, 4, 5] and pool.most[2 * gib] == 2
    assert [k for k, budget in pool.asked if budget == 4 * gib] == [3] and pool.most[4 * gib] == 1
    fails[3] = (None, 2 * gib, 4 * gib)                                 # past the last level
    with pytest.raises(torch.OutOfMemoryError, match=r"batches \[3\]: past the last level"):
        speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(6)), {})
    speakers.deferred = {"cuda": []}
    with pytest.raises(torch.OutOfMemoryError, match="past its share"):
        speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(6)), {})


def test_a_cpu_batch_past_its_host_share_is_spoken_again_at_the_cpus_levels_on_the_cpu(tmp_path):
    """D193 (4): a CPU batch past its worker's host share (`HostMemoryError`) is spoken again after the others at the
    CPU's levels, by the CPU's workers (a batch keeps its rule's device), at most a level's number at once; the GPU's
    batches past their share at the GPU's levels; past the CPU's last level, once more on the GPU at the GPU's last level
    (the user, 2026-10-11: one batch must not stop the campaign); past that too, its error fails the round."""
    gib = 1 << 30
    gpu_fails, cpu_fails = {3: (None, 2 * gib)}, {0: (None,), 5: (None, 3 * gib), 6: (None,)}
    speakers = object.__new__(Speakers)
    speakers.pools = {"cuda": _LevelPool(gpu_fails, torch.OutOfMemoryError),
                      "cpu": _LevelPool(cpu_fails, speaker_workers.HostMemoryError)}
    speakers.device = torch.device("cuda")    # the CPU: 0, 1, 5, 6
    speakers.settings = SimpleNamespace(cpu_batches=2, cpu_period=5, gpu_squares=0)
    speakers.deferred = {"cuda": [(2, 2 * gib), (1, 4 * gib)], "cpu": [(2, 3 * gib), (1, 5 * gib)]}
    speakers.stage = SimpleNamespace(record=lambda w: w, kinds=STAGE_C.kinds)
    speakers.readings, speakers.speakings = 0, 0
    windows, places = list(range(7)), [[k] for k in range(7)]
    assert speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(7)), {}) == list(range(7))
    gpu, cpu = speakers.pools["cuda"], speakers.pools["cpu"]
    assert gpu.asked == [(2, None), (3, None), (4, None), (3, 2 * gib), (3, 4 * gib)]
    assert cpu.asked == [(0, None), (1, None), (5, None), (6, None), (0, 3 * gib), (5, 3 * gib), (6, 3 * gib),
                         (5, 5 * gib)]
    assert cpu.most[3 * gib] == 2 and cpu.most[5 * gib] == 1
    assert gpu.at[(3, 4 * gib)][1] < min(cpu.at[key][0] for key in cpu.asked[4:])     # the GPU's levels first
    cpu_fails[5] = (None, 3 * gib, 5 * gib)                             # past the CPU's last level: on the GPU
    del gpu.asked[:], cpu.asked[:]
    assert speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(7)), {}) == list(range(7))
    assert gpu.asked == [(2, None), (3, None), (4, None), (3, 2 * gib), (3, 4 * gib), (5, 4 * gib)]  # its last level
    assert cpu.asked[-1] == (5, 5 * gib) and gpu.at[(5, 4 * gib)][0] > cpu.at[(5, 5 * gib)][1]
    gpu_fails[5] = (4 * gib,)                                           # past the GPU's last level too
    with pytest.raises(torch.OutOfMemoryError, match=r"batches \[5\]: past the last level"):
        speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(7)), {})
    del gpu_fails[3]
    speakers.deferred["cuda"] = []                                      # no GPU level: no second try
    with pytest.raises(speaker_workers.HostMemoryError, match=r"batches \[5\]: past the last level"):
        speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(7)), {})


def test_a_cpu_speak_device_s_workers_take_the_host_share_and_its_levels(tmp_path, monkeypatch):
    """The user (2026-11-02): on a CPU speak device, its workers are CPU workers (D193 (4)) — each forked with the host
    share (``host_budget``), a batch past it spoken again at the speak device's levels (``deferred``) on the CPU; past
    the last level, its error fails the round. Beside a GPU speak device, the GPU's workers take no host share and the
    CPU workers do."""
    forked = []

    class Forked:
        def __init__(self, count, mp_context, initializer):
            forked.append(dict(speaker_workers._SPEAKER))

        def map(self, function, items):
            return [0 for _ in items]

        def shutdown(self, wait, cancel_futures):
            pass

    monkeypatch.setattr(speaker_workers, "ProcessPoolExecutor", Forked)
    context = SimpleNamespace(device=torch.device("cpu"), speaking_holder=None)
    settings = SimpleNamespace(cpu_batches=2, cpu_period=5, gpu_squares=0)
    speakers = Speakers(context, settings, 3, torch.device("cpu"), deferred=[(1, 5)], host_budget=4)
    speakers.close()
    assert [(f["device"].type, f["host_budget"]) for f in forked] == [("cpu", 4)] and speakers.deferred == {"cpu": [(1, 5)]}
    forked.clear()
    speakers = Speakers(context, settings, 2, torch.device("cuda"), gpu_budget=7, cpu_workers=2, deferred=[(1, 9)],
                        host_budget=4, cpu_deferred=[(1, 5)])
    speakers.close()
    assert [(f["device"].type, f["gpu_budget"], f["host_budget"]) for f in forked] == [("cuda", 7, None),
                                                                                       ("cpu", None, 4)]
    gib = 1 << 30
    fails = {1: (None,), 2: (None, 3 * gib)}
    speakers = object.__new__(Speakers)
    speakers.pools = {"cpu": _LevelPool(fails, speaker_workers.HostMemoryError)}
    speakers.device = torch.device("cpu")
    speakers.settings = SimpleNamespace(cpu_batches=2, cpu_period=5, gpu_squares=0)
    speakers.deferred = {"cpu": [(2, 3 * gib), (1, 5 * gib)]}
    speakers.stage = SimpleNamespace(record=lambda w: w, kinds=STAGE_C.kinds)
    speakers.readings, speakers.speakings = 0, 0
    windows, places = list(range(4)), [[k] for k in range(4)]
    assert speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(4)), {}) == list(range(4))
    assert speakers.pools["cpu"].asked[4:] == [(1, 3 * gib), (2, 3 * gib), (2, 5 * gib)]
    fails[2] = (None, 3 * gib, 5 * gib)
    with pytest.raises(speaker_workers.HostMemoryError, match=r"batches \[2\]: past the last level"):
        speakers.speak(torch.nn.Linear(1, 1), windows, places, 0, tmp_path, list(range(4)), {})


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_every_worker_gives_the_heap_s_free_pages_back_after_a_task(device, monkeypatch):
    """The user, 2026-10-11: a GPU worker, as a CPU worker (D193 (4)), calls ``malloc_trim`` after each task; a GPU
    worker frees its GPU cache too."""
    calls = []
    monkeypatch.setattr(speaker_workers.ctypes, "CDLL", lambda name: SimpleNamespace(malloc_trim=lambda pad: calls.append(
        ("trim", pad))))
    monkeypatch.setattr(speaker_workers.torch.cuda, "empty_cache", lambda: calls.append(("cache", None)))
    monkeypatch.setitem(speaker_workers._SPEAKER, "host_budget", None)
    speaker_workers._freed(SimpleNamespace(device=torch.device(device)), None)
    assert calls == ([("cache", None)] if device == "cuda" else []) + [("trim", 0)]


def test_a_host_cap_stops_the_block_where_it_is_and_a_worker_s_next_batch_starts_below_it(tmp_path, monkeypatch):
    """D193 (4): under a host cap the sampler's signal stops a growing block with `HostMemoryError` where it is (raised
    in the main thread by the worker's handler), soon after the cap; a block that starts past the cap stops at once.
    Through a CPU worker's task (`_speak`): its batch past the share fails by name, and the worker's next batch starts
    below its share: the heap's free pages are given back (`malloc_trim`) though a block taken after the batch's
    blocks keeps the heap's top."""
    import signal
    import time

    previous = signal.signal(signal.SIGUSR1, speaker_workers._past_host_share)
    try:
        def grow(held, step_s=0.005):
            """64 KiB blocks, written (resident), 1 MiB every ``step_s``, for at most 10 s."""
            for _ in range(1000):
                held.extend(np.full(64 << 10, 1, dtype=np.uint8) for _ in range(16))
                time.sleep(step_s)

        mib = 1 << 20
        held = []
        with pytest.raises(speaker_workers.HostMemoryError, match="past its host share"):
            with speaker_workers._PeakSampler(speaker_workers._own_memory()["swapped"], speaker_workers._own_memory()["resident"]
                                         + 64 * mib):
                grow(held)
        assert 32 <= len(held) // 16 < 300                       # stopped soon after the cap (MiB taken)
        held.clear()
        with pytest.raises(speaker_workers.HostMemoryError, match="before its batch"):
            with speaker_workers._PeakSampler(speaker_workers._own_memory()["swapped"], 0):
                pass
        with speaker_workers._PeakSampler(speaker_workers._own_memory()["swapped"], speaker_workers._own_memory()["resident"]
                                     + 512 * mib):
            time.sleep(2 * speaker_workers.PEAK_SAMPLE_S)                    # below the cap: no stop

        pins = []

        def spoken_batch(stage, model, context, windows, places, settings, round_, directory, k, launch):
            if k == 0:
                try:
                    grow([])
                finally:
                    pins.append(np.full(64 << 10, 1, dtype=np.uint8))      # above the batch's blocks on the heap
            return k

        context = SimpleNamespace(device=torch.device("cpu"))
        stage = SimpleNamespace(record=lambda w: w, kinds=STAGE_C.kinds)
        monkeypatch.setattr(speaker_workers, "_worker_context", lambda: (context, None, stage))
        monkeypatch.setattr(speaker_workers, "spoken_batch", spoken_batch)
        monkeypatch.setattr(speaker_workers, "HOST_CAP_SAMPLE_S", speaker_workers.PEAK_SAMPLE_S)
        monkeypatch.setattr(speaker_workers, "_SPEAKER", {"round": 0, "speaking": 1, "windows": [0], "model": None,
                                                     "gpu_budget": None,
                                                     "host_budget": speaker_workers._own_memory()["resident"] + 64 * mib})
        with pytest.raises(speaker_workers.HostMemoryError, match="past its host share"):
            speaker_workers._speak(1, 0, "", str(tmp_path), 0, [0], [0], {})
        assert speaker_workers._speak(1, 0, "", str(tmp_path), 1, [0], [0], {}) == 1
    finally:
        signal.signal(signal.SIGUSR1, previous)


def test_cpu_workers_count_in_the_host_budget_alone():
    """D191: the host's budget holds every worker's host memory — the workers on the speak device and the CPU workers
    (a CPU worker's whole peak, the readout's model on the host) —, the GPU's the workers on it and the pass."""
    gib = 1 << 30
    held = {"reader_model": gib // 4, "series": gib // 2, "round_flights": 100}
    measured = {"host": {"peak": 2 * gib, "now": 1 * gib}, "gpu": {"peak": 1 * gib, "now": gib // 4}, "held": held}
    on_cpu = {"host": {"peak": 3 * gib // 2, "now": 1 * gib}, "gpu": None, "held": held}
    passed = {"peak": 3 * gib, "now": gib // 2, "groups": 4}
    # host: 3 × (2 + 0.5) + 2 × (1.5 + 0.25 + 0.5) = 12 ≤ 10 + 1 + 1 (each measured worker holds its own now)
    fits = dict(held_now=True, cpu_workers=2, cpu_measured=on_cpu)
    assert speaker_workers.workers_fit(3, measured, passed, {"host": 10 * gib, "gpu": int(3.75 * gib)}, **fits) == []
    short = speaker_workers.workers_fit(3, measured, passed, {"host": int(9.9 * gib), "gpu": int(3.75 * gib)}, **fits)
    assert len(short) == 1 and short[0].startswith("host: 3 workers speaking and 2 on the CPU need 12.0 GiB")
    # the GPU's as without them
    assert ([line.split(":")[0] for line in speaker_workers.workers_fit(3, measured, passed, {"host": 10 * gib,
                                                                                        "gpu": int(3.7 * gib)}, **fits)]
            == ["gpu"])


def test_a_recorded_measure_is_read_on_its_devices_for_as_many_workers_as_it_was_checked_for(monkeypatch):
    """D167: the newest measure on the launch's devices, for at most the workers it admitted, checked against the free
    memory now; none on these devices, or more workers, or a record from before D167: a new measure is due; workers
    that do not fit are refused by name."""
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    monkeypatch.setattr(speaker_workers, "available_memory", lambda device: {"host": 8 << 30, "gpu": None})
    measures = [{**_measure(4), "utc": "first", "round": 0, "device": "cpu", "speak_device": "cpu"},
                {**_measure(2), "utc": "on the gpu", "round": 1, "device": "cuda", "speak_device": "cpu"},
                {**_measure(3), "utc": "newest", "round": 2, "device": "cpu", "speak_device": "cpu"}]
    record = {"measures": measures}
    assert speaker_workers.recorded_fit({}, 2, cpu, cpu) is None                       # a record from before D167
    assert speaker_workers.recorded_fit(record, 4, cpu, cpu) is None                    # the newest admitted 3
    fit = speaker_workers.recorded_fit(record, 3, cpu, cpu)
    assert fit == {"measure": 2, "measured": False, "speak_workers": 3, "cpu_workers": 0,
                   "available": {"host": 8 << 30, "gpu": None}}
    assert speaker_workers.recorded_fit(record, 2, cuda, cpu)["measure"] == 1
    assert speaker_workers.recorded_fit(record, 2, cuda, cuda) is None                  # no measure on these devices
    monkeypatch.setattr(speaker_workers, "available_memory", lambda device: {"host": 2 << 30, "gpu": None})
    with pytest.raises(SystemExit, match=r"do not fit \(O15, the measure recorded newest\): host: 3 workers"):
        speaker_workers.recorded_fit(record, 3, cpu, cpu)
    # D191: CPU workers read a measure that holds one of theirs, for as many (one from before D191: it measures)
    assert speaker_workers.recorded_fit(record, 2, cuda, cpu, cpu_workers=1) is None
    monkeypatch.setattr(speaker_workers, "available_memory", lambda device: {"host": 8 << 30, "gpu": None})
    with_cpu = {"measures": [{**_measure(2), "utc": "mixed", "round": 0, "device": "cuda", "speak_device": "cuda",
                              "cpu_workers": 2, "cpu_measured": _measure(2)["measured"]}]}
    assert speaker_workers.recorded_fit(with_cpu, 2, cuda, cuda, cpu_workers=2)["cpu_workers"] == 2
    assert speaker_workers.recorded_fit(with_cpu, 2, cuda, cuda, cpu_workers=3) is None


def test_a_round_resumed_through_the_speaking_workers_is_the_round_spoken_whole(setup, tmp_path, monkeypatch):
    """C27 (D185, post-training §8): a round stopped after its first batch in one process and resumed through two
    speaking workers (`Speakers`) reads the done batch back and has the workers speak the other: the groups files'
    bytes and the round's record are those of the round spoken whole; the done batch's record is not written again."""
    s = setup
    context = _context(s)
    settings = _settings(continuations=2)
    model, _ = start_model(context, settings)
    windows = [_ahead(s["windows"][0])] * 2
    monkeypatch.setattr(round_loop, "draw_round", lambda context, per_kind, rng: (windows, {}))   # the workers' draw
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    whole.mkdir()
    stopped.mkdir()
    record = speak_round(model, context, windows, settings, 0, whole)
    real = round_speak.speak_batch

    def stopping(model, context, windows, places, settings, round_, directory, k):
        if k == 1:
            raise RuntimeError("stopped")
        return real(model, context, windows, places, settings, round_, directory, k)

    monkeypatch.setattr(round_loop, "speak_batch", stopping)
    with pytest.raises(RuntimeError, match="stopped"):
        speak_round(model, context, windows, settings, 0, stopped)
    monkeypatch.setattr(round_loop, "speak_batch", real)              # the workers fork with the real one
    done = (stopped / "record_0.json").read_bytes()
    assert not (stopped / "record_1.json").exists()
    speakers = Speakers(context, settings, 2, CPU)
    try:
        assert speak_round(model, context, windows, settings, 0, stopped, speakers) == record
    finally:
        speakers.close()
    assert (stopped / "record_0.json").read_bytes() == done and (stopped / "record_1.json").exists()
    for name in ("groups_0.pt", "groups_1.pt"):
        assert (stopped / name).read_bytes() == (whole / name).read_bytes()


def test_the_speaking_workers_run_the_stages_parts(setup, tmp_path):
    """Post-training §9 item 11 (multi-aircraft control MC4): workers given a stage run its parts of a batch — its model
    at the start, its draw, its record of a window and its batch speaker; of a readout, its selection and its batch
    reader; of the measure (O15), its model, draw and batch speaker — not stage C's; one process speaks and reads with
    the same stage's parts; workers of another stage are refused by the speaking, the readout and the campaign; stage C's
    stage is the default."""
    from dataclasses import replace as dc_replace

    s = setup
    context = _context(s)
    settings = _settings(continuations=2)
    windows = [_ahead(s["windows"][0])] * 2                     # window A: stage C's draw of these settings has none
    marks, here_pid = tmp_path / "marks", os.getpid()
    marks.mkdir()

    def started(context, settings):
        (marks / f"started_{os.getpid()}").write_text("stage")
        return round_loop.STAGE_C.start_model(context, settings)

    def spoken(model, context, windows, places, settings, round_, directory, k):
        (directory / f"spoken_{k}").write_text("stage")
        if directory.name == "measured":                          # the measure: a real batch, whose series it weighs
            assert [windows[i].kind for i in places] == [INSERTED]  # of the stage's draw
            (marks / "measured_with").write_text(repr(sum(float(p.detach().double().sum()) for p in model.parameters())))
            return round_speak.speak_batch(model, context, windows, places, settings, round_, directory, k)
        return {"k": k, "windows": len(places), "groups": 0, "informative_groups": 0, "spoken_again": 0, "differed": [],
                "reward_sum": 0.0, "faulty_steps": 0, "losses_reading_fault": 0, "outcomes": {}}

    class Read(Exception):
        pass

    def read(model, context, windows, places, settings, split, draw=0):
        if os.getpid() == here_pid:
            raise Read(split)
        return [("read", split, len(places))]

    stage = dc_replace(round_loop.STAGE_C, start_model=started,
                       draw=lambda context, settings, round_, campaign=None: (windows, {}),
                       record=lambda window: {**window_record(window), "mine": True}, speak_batch=spoken,
                       read_batch=read, selection=lambda context, settings, split: windows)
    model, _ = start_model(context, settings)
    places = batches(windows, settings.batch_windows)
    here = tmp_path / "here"
    here.mkdir()
    assert round_loop.speak_round(model, context, windows, settings, 0, here, stage=stage)["batches"] == 2
    assert sorted(p.name for p in here.glob("spoken_*")) == ["spoken_0", "spoken_1"]          # one process: the stage's
    with pytest.raises(Read, match="select"):                                                # its reader too
        round_loop.selection_readout(model, context, windows, settings, stage=stage)
    speakers = Speakers(context, settings, 2, CPU, stage=stage)
    measured = tmp_path / "measured"
    measured.mkdir()
    try:
        assert [(x["k"], x["windows"]) for x in speakers.speak(model, windows, places, 0, tmp_path, range(len(places)),
                                                                                  launch_of())] == [(0, 1), (1, 1)]
        assert list(marks.glob("started_*"))                     # the speaking workers' model: the stage's
        assert speakers.read(model, windows, places, "select", 0, ON_SPEAK_DEVICE) == [[("read", "select", 1)]] * 2
        given, _ = start_model(context, settings)               # the round's model, not the stage's start model
        with torch.no_grad():
            next(given.parameters()).add_(0.5)
        assert speakers.measure(0, measured, given)["windows"] == 1
        assert float((marks / "measured_with").read_text()) == sum(float(p.detach().double().sum()) for p in given.parameters())
        assert not (measured / "measuring_model.pt").exists()
        with pytest.raises(ValueError, match="another stage"):
            round_loop.speak_round(model, context, windows, settings, 0, tmp_path, speakers)
        with pytest.raises(ValueError, match="another stage"):
            round_loop.selection_readout(model, context, windows, settings, speakers=speakers)
        with pytest.raises(ValueError, match="another stage"):
            run_campaign(tmp_path / "campaign", settings, context, speakers)
    finally:
        speakers.close()
    assert sorted(p.name for p in tmp_path.glob("spoken_*")) == ["spoken_0", "spoken_1"]
    assert (measured / "spoken_0").exists()                       # the measure spoke the stage's batch
    assert len(list(marks.glob("started_*"))) >= 1 and not (marks / f"started_{os.getpid()}").exists()
    import inspect

    defaults = inspect.signature(Speakers.__init__).parameters
    assert defaults["stage"].default is round_loop.STAGE_C and defaults["gpu_budget"].default is None


def test_a_stage_made_from_stage_cs_runs_its_own_batches_through_the_campaign(setup, tmp_path, monkeypatch):
    """Post-training §9 item 11 (the review of MC4, round 2): a stage that keeps stage C's speaking and readout and gives
    its own batch speaker runs that batch speaker through `run_campaign` in one process and with workers alike (the
    campaign hands the stage to its speaking and readout), with the same speaking record."""
    from dataclasses import replace as dc_replace

    s = setup
    short_round(monkeypatch, s)
    settings = _settings(rounds=1, continuations=2)

    def mine(model, context, windows, places, settings, round_, directory, k):
        (directory / f"mine_{k}").write_text("stage")
        return round_speak.speak_batch(model, context, windows, places, settings, round_, directory, k)

    stage = dc_replace(round_loop.STAGE_C, speak_batch=mine)
    records = []
    for name, workers in (("here", 0), ("there", 2)):
        out = tmp_path / name
        open_campaign(out, {"settings": asdict(settings)}, {"head": "x", "dirty": False}, {})
        context = _context(s)
        speakers = Speakers(context, settings, workers, CPU, stage=stage) if workers else None
        try:
            run_campaign(out, settings, context, speakers, stage=stage)
        finally:
            if speakers is not None:
                speakers.close()
        assert (out / "round_0" / "mine_0").exists(), name
        records.append(json.loads((out / "round_0" / "round.json").read_text())["speaking"])
    assert records[0] == records[1]


def test_workers_on_the_cpu_beside_a_pass_on_the_gpu_hold_nothing_of_the_gpu():
    """O15 with ``--speak-device cpu`` and a pass on the GPU: the workers' measure has no GPU part, and the pass needs
    only its own growth (each worker holds 0 of the GPU)."""
    measured = {"host": {"peak": 1 << 30, "now": 1 << 29}, "gpu": None,
                "held": {"reader_model": 1 << 20, "series": 1 << 20}}
    passed = {"peak": 3 << 30, "now": 1 << 30}
    assert speaker_workers.workers_fit(16, measured, passed, {"host": 64 << 30, "gpu": 2 << 30}, held_now=True) == []    # exactly the pass's
    short = speaker_workers.workers_fit(16, measured, passed, {"host": 64 << 30, "gpu": (2 << 30) - 1}, held_now=True)
    assert len(short) == 1 and short[0].startswith("gpu: the pass beside 16 workers")


def _cgroup_v2(root, own, groups):
    """A cgroup v2 tree under ``root``: this process in group ``own``; ``groups`` maps a group (relative, "" the root) to
    its files."""
    (root / "cgroup.controllers").parent.mkdir(parents=True, exist_ok=True)
    (root / "cgroup.controllers").write_text("cpu memory\n")
    for group, files in groups.items():
        (root / group).mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (root / group / name).write_text(text)
    membership = root.parent / "self_cgroup"
    membership.write_text(f"0::/{own}\n")
    return membership


def test_a_containers_memory_limit_bounds_the_hosts_available_memory(tmp_path):
    """In a container ``/proc/meminfo`` is the host's: each memory limit of the process's cgroups leaves it the limit
    less the group's usage without its inactive file cache — v2 every group from its own to the root that sets one
    ("max" sets none), v1 the memory controller's mount."""
    gib = 1 << 30
    root = tmp_path / "v2"
    membership = _cgroup_v2(root, "outer/inner", {
        "": {},                                                       # the root group has no memory.max
        "outer": {"memory.max": f"{63 * gib}\n", "memory.current": f"{10 * gib}\n",
                  "memory.stat": f"anon 1\ninactive_file {2 * gib}\n"},
        "outer/inner": {"memory.max": "max\n", "memory.current": f"{9 * gib}\n", "memory.stat": "inactive_file 0\n"}})
    assert speaker_workers.memory_limits_left(root, membership) == [63 * gib - 8 * gib]
    unbounded = _cgroup_v2(tmp_path / "free", "", {"": {}})
    assert speaker_workers.memory_limits_left(tmp_path / "free", unbounded) == []
    v1 = tmp_path / "v1"
    (v1 / "memory").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text(f"{32 * gib}\n")
    (v1 / "memory" / "memory.usage_in_bytes").write_text(f"{5 * gib}\n")
    (v1 / "memory" / "memory.stat").write_text(f"cache 7\ntotal_inactive_file {gib}\n")
    assert speaker_workers.memory_limits_left(v1, tmp_path / "unread") == [28 * gib]


def test_a_containers_cpu_quota_bounds_the_cores(tmp_path, monkeypatch):
    """`os.cpu_count` counts a container's host: the cores are the affinity's, no more than the tightest CPU quota of
    the process's cgroups rounded up (v2 ``cpu.max``, "max" none; v1 ``cpu.cfs_quota_us``, -1 none)."""
    monkeypatch.setattr(speaker_workers.os, "sched_getaffinity", lambda pid: set(range(128)))
    root = tmp_path / "v2"
    membership = _cgroup_v2(root, "pod", {"": {}, "pod": {"cpu.max": "3150000 100000\n"}})
    assert speaker_workers.usable_cores(root, membership) == 32                     # 31.5 cores of quota
    free = _cgroup_v2(tmp_path / "free", "pod", {"": {}, "pod": {"cpu.max": "max 100000\n"}})
    assert speaker_workers.usable_cores(tmp_path / "free", free) == 128
    monkeypatch.setattr(speaker_workers.os, "sched_getaffinity", lambda pid: set(range(8)))
    assert speaker_workers.usable_cores(root, membership) == 8                      # the affinity binds first
    v1 = tmp_path / "v1"
    (v1 / "cpu").mkdir(parents=True)
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    (v1 / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert speaker_workers.usable_cores(v1, tmp_path / "unread") == 8
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("400000\n")
    assert speaker_workers.usable_cores(v1, tmp_path / "unread") == 4
