"""The speaking workers of a round: worker processes that draw the instructions of a round's batches. A module shared
by the runners of stages C and D, not a runner.

It holds `Speakers` (a pool of worker processes that draw and read a round's batches), the memory caps of the
workers, the measure of a batch's memory and the check that the workers fit (`workers_fit`, `require_workers_fit`, the
recorded fit).

Design: post_training.md §9 (D167); multi_control.md §10 (D146, D172, D180, D181, D188, D191, D193, D249, D256).
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import multiprocessing
import os
import pickle
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from ts_transformer.campaign.round_loop import STAGE_C, Stage
from ts_transformer.campaign.round_settings import BY_RULE, Context, Settings
from ts_transformer.campaign.round_speak import SPEAK, gpu_used, measured_kind, spoken_batch
from ts_transformer.campaign.window_result import WindowResult
from io_utils import utc_now, write_json_atomic
from traffic_windows.scene import Window
from ts_transformer.prior.model import Prior


# ---- the speaking
#: How often a worker's own host memory is sampled while it draws the measured batch (`_PeakSampler`), s.
PEAK_SAMPLE_S = 0.2
#: How often a CPU worker's host cap reads its memory (`_host_capped`), s: one read of ``smaps_rollup`` took
#: 12–53 ms in a worker of 2.4 GB at a load of 35 (2026-10-10), 1–5 % of a core at this period. The block can grow
#: for this long past the cap before it stops.
HOST_CAP_SAMPLE_S = 1.0
#: What a speaker process holds (`Speakers`): set before the fork, so each worker inherits the campaign's context.
_SPEAKER: dict[str, Any] = {}


class HostMemoryError(MemoryError):
    """A CPU worker's batch past its host share (`_PeakSampler`'s cap)."""


#: A batch past its worker's share: CUDA's out of memory under the GPU's, `HostMemoryError` under the host's.
PAST_SHARE = (torch.OutOfMemoryError, HostMemoryError)
#: The host cap in force in this process (`_PeakSampler`): its bytes, and whether its sampler may still signal.
_HOST_CAP: dict[str, Any] = {"cap": None, "armed": False}


class Speakers:
    """Worker processes that draw a round's batches in parallel (step 3), each a whole batch (`speak_batch`) with the
    round's model, its groups file written by it, one task a batch. They are forked from the campaign's process once its
    context is open and BEFORE that process uses the GPU, so they share the context's memory (its splits are read
    once) and each starts the GPU itself; every worker is started here, at once. A worker runs torch on one thread
    (`_initialise_speaker`: a fork after the parent's CPU threads ran would hang otherwise), draws the round's windows
    itself (`draw_round`, the same random numbers) and refuses a batch whose windows are not the ones the campaign
    sent; the model of the round (of each on-policy step) reaches it as a file in the round's directory, deleted after
    the speaking. A worker that dies fails the round (`BrokenProcessPool`), never hangs it. The speaking in workers is
    the speaking in one process (a batch reads only its windows' own random numbers): the same groups and records; the
    pass after it agrees to float rounding (the GPU's kernels depend on what a process ran before, as on any resume).
    The number of workers is recorded as information. They read the selection readout's batches too (`read`; one
    process is the reference mode). Before a campaign, one worker draws a batch at the formal size and its memory is
    measured (`measure`).

    **Workers on two devices.** Beside the workers on the speak device, workers on the CPU
    (one thread each, as every worker): each batch of a round goes to the workers of the device the campaign's rule
    gives it by its place (`batch_device`), and each device's workers take its batches in order, so a round is the same
    whatever the workers' timing; the selection readout's batches go to the speak device's workers alone, so every
    round's readout is read on one device whatever rule spoke the round (a resume may change it, `RESUME_MAY_CHANGE`),
    or, by the rule (`round_settings.BY_RULE`), each to the workers of the device the rule gives it, as a round's.

    **The peaks last.** A batch whose GPU worker runs out of its share (CUDA's out of memory
    under its budget, ``gpu_budget``) is spoken again once every other batch of the round or the readout is spoken,
    with fewer at once and more memory each (``deferred``: each level's batches at once and their budget; a batch past
    one level's budget goes to the next): the batches that need the most memory are spoken with fewer beside them. A
    batch's words depend only on its own inputs and its device's kind, so the round is the same. A CPU batch past its
    worker's host share (``host_budget``; `HostMemoryError`) goes to the CPU's levels (``cpu_deferred``; on a CPU speak
    device its ``deferred``) in the same way, still on the CPU; the GPU's levels are drawn first, then the CPU's. A CPU
    batch past the CPU's last level is drawn again once more on the speak device, at its last level, so that one batch
    does not stop the campaign; its record holds that device. Only a batch past that level too fails the round.
    Whether a batch goes there depends on its sampled host peak, so such a batch's device can differ between two runs
    of a round."""

    #: the model file of a speaking in the round's directory (`speak`); a holder's own under shared speaking
    model_file = "speaking_model.pt"

    def __init__(self, context: Context, settings: Settings, workers: int, device: torch.device,
                 stage: Stage = STAGE_C, gpu_budget: int | None = None, cpu_workers: int = 0,
                 deferred: Sequence[tuple[int, int]] = (), host_budget: int | None = None,
                 cpu_deferred: Sequence[tuple[int, int]] = (),
                 selection: Mapping[str, Sequence[Window]] | None = None) -> None:
        """``gpu_budget``: each worker's GPU memory, bytes (its CUDA context and what its allocator holds; stage D's,
        from its profile, `multi_process.profiled_fit`): a worker's allocator is capped at it less its context, measured
        at its first task, so a worker past it stops by name (CUDA's out of memory) and takes nothing of the others';
        None: no cap (stage C's campaign). ``cpu_workers``: workers on the CPU besides, for the batches the rule
        (``settings``' ``cpu_batches`` of every ``cpu_period``) gives the CPU (refused beside a CPU speak device). A
        batch that the rule gives a device without workers is refused by name when it is drawn or read (`_kinds`):
        readers of a readout on the speak device take the campaign's settings as they are.
        ``deferred``: the levels at which a batch past its share is drawn again (class docstring), each its batches at
        once and their budget on the speak device (the GPU's; on a CPU speak device the host's), fewer and more; none:
        a batch past its share fails the round (as a worker with no cap).
        ``host_budget``: each CPU worker's host memory, bytes (its own, `_own_memory`; stage D's, from the profiles): a
        batch past it stops by name before the host swaps (`_PeakSampler`'s cap); None: no cap. On a CPU speak device
        its workers are CPU workers and take it (every speaker on the CPU, its peaks last).
        ``cpu_deferred``: the CPU workers' levels beside another speak device, each its batches at once and their host
        budget. ``selection``: the readout windows of a split given by the reader (a fixed test list rebuilt from its
        records, `campaign_test`), forked with the workers; a split not given is drawn by each worker (`_read`)."""
        if workers < 1 or workers + cpu_workers < 2:
            raise ValueError(f"{workers} worker(s) and {cpu_workers} on the CPU: speakers are 2 or more processes (one "
                             f"speaks without them)")
        if cpu_workers and device.type == "cpu":
            raise ValueError("CPU speaking workers speak beside workers on another device: the speak device is the CPU")
        if context.device.type != "cpu" or torch.cuda.is_initialized():
            raise ValueError("speakers are forked before the campaign's process uses the GPU: open the context on the "
                             "CPU, fork them, then move it")
        self.stage = stage
        # the campaign's objects moved out of the collector's reach before the fork: a worker's collection
        # then writes no page of the context it shares (copy on write); back in its reach once the workers are closed
        gc.collect()
        gc.freeze()
        #: each device's workers by its kind, each forked with its own device (what `_SPEAKER` holds at its fork)
        self.pools: dict[str, ProcessPoolExecutor] = {}
        speak_host = host_budget if device.type == "cpu" else None     # a CPU speak device's workers: CPU workers'
        for kind, count, budget, host in ((device.type, workers, gpu_budget, speak_host),
                                          ("cpu", cpu_workers, None, host_budget)):
            if not count:
                continue
            _SPEAKER.clear()
            _SPEAKER.update(context=context, settings=settings, device=device if kind == device.type else
                            torch.device("cpu"), stage=stage, gpu_budget=budget, host_budget=host,
                            selection=dict(selection or {}))
            self.pools[kind] = ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("fork"),
                                                   initializer=_initialise_speaker)
            list(self.pools[kind].map(_started, range(count)))   # every worker forked now, before the GPU is used
        self.workers, self.cpu_workers = workers, cpu_workers
        self.device = device
        self.settings = settings                                  # the rule's (`Stage.kinds`)
        #: each device's levels by its kind (the class docstring); CPU workers never speak beside a CPU speak device
        self.deferred = {device.type: [tuple(level) for level in deferred]}
        if cpu_workers:
            self.deferred["cpu"] = [tuple(level) for level in cpu_deferred]
        self.readings = self.speakings = 0
        if context.speaking_holder is not None:      # shared speaking: two holders' model files in one directory
            self.model_file = f"speaking_model_{context.speaking_holder}.pt"

    def speak(self, model: Prior, windows: Sequence[Window], places: Sequence[Sequence[int]], round_: int,
              directory: Path, batches: Sequence[int], launch: Mapping[str, Any]) -> list[dict[str, Any]]:
        """The records of the batches ``batches`` (their indices in ``places``), each closed by its record file
        (`spoken_batch`), in that order; on a failure the batches not started are cancelled."""
        kinds = self._kinds(windows, places, by_rule=True)
        self.speakings += 1                    # a round's, or an on-policy step's: its model loaded again
        state = directory / self.model_file
        torch.save(model.state_dict(), state)

        def submit(k: int, budget: int | None = None, kind: str | None = None) -> Any:
            return self.pools[kind or kinds[k]].submit(_speak, self.speakings, round_, str(state), str(directory), k,
                                                        list(places[k]),
                                                        [self.stage.record(windows[i]) for i in places[k]],
                                                        dict(launch), budget)

        return self._results(state, list(batches), submit, kinds.__getitem__)

    def read(self, model: Prior, windows: Sequence[Window], places: Sequence[Sequence[int]], split: str, draw: int,
             devices: str) -> list[list[WindowResult]]:
        """The selection readout's batches of ``split`` (``windows``, its `selection_windows`, at ``places``): each
        batch's ends (`read_batch` of ``draw``), in batch order, each read by the speak device's workers
        (`ON_SPEAK_DEVICE`) or by the workers of the device the rule gives it (`BY_RULE`: `Stage.kinds`,
        a batch past its share as a spoken one, class docstring)."""
        kinds = self._kinds(windows, places, by_rule=devices == BY_RULE)
        self.readings += 1
        with tempfile.TemporaryDirectory(prefix="post_reading_") as scratch:
            state = Path(scratch) / "reading_model.pt"
            torch.save(model.state_dict(), state)

            def submit(k: int, budget: int | None = None, kind: str | None = None) -> Any:
                return self.pools[kind or kinds[k]].submit(_read, self.readings, str(state), split, list(places[k]),
                                                            [self.stage.record(windows[i]) for i in places[k]], draw,
                                                            budget)

            return self._results(state, list(range(len(places))), submit, kinds.__getitem__)

    def _kinds(self, windows: Sequence[Window], places: Sequence[Sequence[int]], *, by_rule: bool) -> list[str]:
        """The kind of device of each batch at ``places``: the rule's (`Stage.kinds`), or without ``by_rule`` the
        speak device's; refused by name where a batch's device has no workers (`Speakers`' ``cpu_workers``)."""
        kinds = (self.stage.kinds(windows, places, self.settings, self.device.type)
                 if by_rule else [self.device.type] * len(places))
        missing = sorted(set(kinds) - set(self.pools))
        if missing:
            raise ValueError(f"the rule (D191) gives {missing} batches and no speaking workers are there "
                             f"(Speakers(cpu_workers=))")
        return kinds

    def measure(self, round_: int, directory: Path, model: Prior, kind: str | None = None) -> dict[str, Any]:
        """One worker's memory at the formal size — the measured batches of round ``round_`` (`measured_batches`:
        stage C's first batch) drawn by one worker with ``model``, the model the round starts from (`campaign_model`; it
        reaches the worker as a file in ``directory``, deleted after), its groups written to ``directory`` — its own
        peak host memory (sampled, not shared with the campaign's process), and on the GPU its peak (the CUDA context
        and the most the allocator held), each with what it still holds after the batch, and what a worker holds
        besides in a round (`_measure`). ``kind``: the device of the worker measured (the speak device's when not
        given; "cpu": a CPU worker)."""
        state = directory / "measuring_model.pt"
        torch.save(model.state_dict(), state)
        try:
            return self.pools[kind or self.device.type].submit(_measure, round_, str(state), str(directory)).result()
        finally:
            state.unlink()

    def _results(self, state: Path, keys: list[int], submit: Callable[..., Any], kind_of: Callable[[int], str]
                 ) -> list[Any]:
        """Each batch's result (``keys``, submitted by ``submit``; ``kind_of`` gives its device's kind), in order: a
        batch past its worker's share (`PAST_SHARE`) spoken again after the others at its device's levels of
        `deferred` (class docstring), each level's batches in order, at most its number at once; a CPU batch past the
        CPU's last level then once more on the speak device at its last level (``submit``'s ``kind``); past that, its
        error fails the round. On a failure the tasks not started are cancelled; the model file ``state`` goes once
        every running task has ended."""
        futures = [submit(k) for k in keys]
        submitted = list(futures)
        try:
            out: dict[int, Any] = {}
            pending: dict[str, list[int]] = {}
            for k, future in zip(keys, futures):
                try:
                    out[k] = future.result()
                except PAST_SHARE:
                    if not self.deferred[kind_of(k)]:
                        raise
                    pending.setdefault(kind_of(k), []).append(k)
            failed: BaseException | None = None

            def level(past: list[int], at_once: int, budget: int, kind: str | None = None) -> list[int]:
                """The batches ``past`` spoken again, at most ``at_once`` at a time with ``budget`` each (on the
                device of ``kind``; None: their own); those past it again."""
                nonlocal failed
                queue, running, again = sorted(past), {}, []
                while queue or running:
                    while queue and len(running) < at_once:
                        k = queue.pop(0)
                        future = submit(k, budget, kind)
                        submitted.append(future)
                        running[future] = k
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=running.get):
                        k = running.pop(future)
                        try:
                            out[k] = future.result()
                        except PAST_SHARE as error:
                            again.append(k)
                            failed = error
                return again

            for kind in sorted(pending, key=lambda kind: kind == "cpu"):       # the peaks last, the GPU's first
                past = pending[kind]
                for at_once, budget in self.deferred[kind]:                    # fewer at once
                    if past:
                        past = level(past, at_once, budget)
                speak_kind = self.device.type
                if past and kind == "cpu" and speak_kind != "cpu" and self.deferred[speak_kind]:
                    print(f"batches {sorted(past)}: past the CPU's last level, spoken again on {speak_kind} at its "
                          f"last level", flush=True)
                    past = level(past, *self.deferred[speak_kind][-1], kind=speak_kind)    # on the speak device
                if past:
                    raise type(failed)(f"batches {sorted(past)}: past the last level's budget (D191)")
            return [out[k] for k in keys]
        except BaseException:
            for future in submitted:
                future.cancel()
            raise
        finally:
            wait(submitted)
            state.unlink()

    def close(self) -> None:
        for pool in self.pools.values():
            pool.shutdown(wait=True, cancel_futures=True)
        gc.unfreeze()


#: The CUDA allocator of a speaking worker: segments that expand in place, so that what it reserves stays near what it
#: holds (without them, stage D measured 2.2 times the allocated memory reserved on a 1200 s batch). A
#: setting of the process, read before its first CUDA call: no number changes; the campaign's process (the pass) keeps
#: its own.
SPEAKER_ALLOCATOR = "expandable_segments:True"


def _initialise_speaker() -> None:
    """A worker's torch on one thread, its compiler too (module docstring of `Speakers`), its CUDA allocator
    (`SPEAKER_ALLOCATOR`), set before it first uses the GPU, and its handler of the host cap's signal
    (`_past_host_share`)."""
    import torch._inductor.config as inductor

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SPEAKER_ALLOCATOR
    torch.set_num_threads(1)
    inductor.compile_threads = 1
    signal.signal(signal.SIGUSR1, _past_host_share)


def _past_host_share(signum: int, frame: Any) -> None:
    """The handler of the host cap's signal (`_PeakSampler`): `HostMemoryError` in the main thread, where the batch
    is."""
    raise HostMemoryError(f"a CPU worker's batch past its host share of {_HOST_CAP['cap'] / 2**30:.2f} GiB "
                          f"(D193 (4))")


def _started(_: int) -> int:
    return os.getpid()


def _worker_context() -> tuple[Context, Settings, Stage]:
    """A worker's context, on its own device from its first task on (`Speakers`), the campaign's settings and its
    stage."""
    held = _SPEAKER
    if held["context"].device != held["device"]:                         # the worker's first task: its own GPU
        context = held["context"]
        held["context"] = replace(context, device=held["device"], base=context.base.to(held["device"]).eval())
        if held["gpu_budget"] is not None:
            _cap_gpu(held["device"], held["gpu_budget"])
    return held["context"], held["settings"], held["stage"]


def _freed(context: Context, budget: int | None) -> None:
    """After a task: a worker's GPU cache freed (its batch's tensors gone: an out of memory is raised again without
    the batch's frames, `_speak`) and its share capped again where the task had a budget of its own (``budget``: the
    share; None: unchanged). Every worker gives the heap's free pages back to the host (glibc's ``malloc_trim``): a CPU
    worker's next batch's cap then reads only what the worker holds, and a GPU worker does not keep the host memory of
    its largest batch to the campaign's end."""
    if context.device.type == "cuda":
        torch.cuda.empty_cache()
    ctypes.CDLL(None).malloc_trim(0)
    _budget(context, budget)


def _budget(context: Context, budget: int | None) -> None:
    """A GPU worker's allocator capped at ``budget`` for a task (`_cap_gpu`; a batch drawn again at a level), or left
    as it is (None). A CPU worker's budget is its host cap (`_host_capped`)."""
    if budget is not None and context.device.type == "cuda":
        _cap_gpu(context.device, budget)


def _host_capped(context: Context, budget: int | None) -> Any:
    """The host cap of a CPU worker's task (`_PeakSampler` with a cap): ``budget`` for a batch drawn again
    at a level, else the worker's share (`Speakers`' ``host_budget``); no cap on a GPU worker or without a share."""
    cap = _SPEAKER["host_budget"] if budget is None else budget
    if context.device.type != "cpu" or cap is None:
        return nullcontext()
    return _PeakSampler(_own_memory()["swapped"], cap, HOST_CAP_SAMPLE_S)


def _cap_gpu(device: torch.device, budget: int) -> None:
    """A worker's allocator capped at ``budget`` less its CUDA context (`Speakers`' ``gpu_budget``): its use by
    ``nvidia-smi`` less what its allocator holds now."""
    context_bytes = gpu_used() - torch.cuda.memory_reserved(device)
    total = torch.cuda.get_device_properties(device).total_memory
    if budget <= context_bytes:
        raise SystemExit(f"a speaking worker's GPU budget {budget / 2**30:.2f} GiB is not above its CUDA context "
                         f"{context_bytes / 2**30:.2f} GiB")
    index = device.index if device.index is not None else torch.cuda.current_device()   # torch needs the index
    torch.cuda.set_per_process_memory_fraction((budget - context_bytes) / total, index)


def _speak(speaking: int, round_: int, state: str, directory: str, k: int, places: list[int],
           records: list[dict[str, Any]], launch: dict[str, Any], budget: int | None = None) -> dict[str, Any]:
    """A worker's batch (`Speakers`): the speaking's model made once a speaking (`Speakers.speak`: a round's, or an
    on-policy step's) and the round's windows once a round (the stage's), then the stage's `Stage.speak_batch` and the
    batch's record (`spoken_batch`); ``budget``: this batch's GPU memory in place of the worker's share (a batch drawn
    again at a level), its share back after it."""
    held = _SPEAKER
    context, settings, stage = _worker_context()
    if held.get("round") != round_:
        context.splits["train"]["start"].release()        # a round's flights kept, not the campaign's
    if held.get("speaking") != speaking:
        model, _ = stage.start_model(context, settings)
        model.load_state_dict(torch.load(state, map_location=context.device, weights_only=True))
        held.update(speaking=speaking, model=model.eval())
    if held.get("round") != round_:
        # the round's directory is in the campaign's (`run_campaign`), which a draw that reads the round before reads
        windows, _ = stage.draw(context, settings, round_, Path(directory).parent)
        held.update(round=round_, windows=windows)
    windows = held["windows"]
    if [stage.record(windows[i]) for i in places] != records:
        raise ValueError(f"round {round_}, batch {k}: the worker drew other windows than the campaign")
    _budget(context, budget)
    try:
        with _host_capped(context, budget):
            return spoken_batch(stage, held["model"], context, windows, places, settings, round_, Path(directory), k,
                                launch)
    except PAST_SHARE as error:
        past = type(error), str(error)      # the batch's frames, and its tensors, let go with this block: freed below
    finally:
        _freed(context, None if budget is None else held["gpu_budget"])
    raise past[0](past[1])


def _read(reading: int, state: str, split: str, places: list[int], records: list[dict[str, Any]], draw: int,
          budget: int | None = None) -> list[WindowResult]:
    """A worker's batch of the selection readout (`Speakers.read`): the reading's model made once a reading, the split's
    readout windows once (given at the fork, `Speakers`' ``selection``, or else the stage's `Stage.selection`, the same
    draw), then the stage's `Stage.read_batch`;
    ``budget`` as `_speak`'s."""
    held = _SPEAKER
    context, settings, stage = _worker_context()
    selection = held["selection"]
    if split not in selection:
        selection[split] = stage.selection(context, settings, split)
    windows = selection[split]
    if [stage.record(windows[i]) for i in places] != records:
        raise ValueError(f"reading {reading}: the worker drew other readout windows than the campaign")
    if held.get("reading") != reading:
        model, _ = stage.start_model(context, settings)
        model.load_state_dict(torch.load(state, map_location=context.device, weights_only=True))
        held.update(reading=reading, reader=model.eval())
    _budget(context, budget)
    try:
        with _host_capped(context, budget):
            return stage.read_batch(held["reader"], context, windows, places, settings, split, draw)
    except PAST_SHARE as error:
        past = type(error), str(error)      # as `_speak`'s
    finally:
        _freed(context, None if budget is None else held["gpu_budget"])
    raise past[0](past[1])


def _measure(round_: int, state: str, directory: str) -> dict[str, Any]:
    """A worker's measure (`Speakers.measure`): the measured batches of round ``round_`` spoken one after another
    (`measured_batches`), each with its time, its own record (`Stage.speak_batch`'s) and, on a GPU, the most its
    allocator reserved and allocated in it, its own host memory sampled
    meanwhile (`_PeakSampler`: the most of any), then its memory after them (`_memory_after_batch`: the GPU's peak the
    most of any) and what a worker holds besides
    in a round (``held``): the selection readout's model (as large as the round's: `_read`) and the round's kept series
    (`Start.release` at each round) — at most the round's flights, at the mean pickled size of the series this batch
    kept (an estimate: a series in memory is not its pickle). Not counted: the selection readout's windows and the
    series its start keeps (the select split's, never released: bounded by `Settings.select_per_airport` × the
    airports). The swap share is read against its value here, once every worker is forked (`SwapPss` divides a shared
    page among the processes holding it, so it falls with each fork); a later move of the shared swap moves it too (an
    estimate)."""
    swapped_here = _own_memory()["swapped"]
    context, settings, stage = _worker_context()
    start = context.splits["train"]["start"]
    model, _ = stage.start_model(context, settings)
    model.load_state_dict(torch.load(state, map_location=context.device, weights_only=True))
    model.eval()
    windows, _ = stage.draw(context, settings, round_)
    found = stage.batches(windows, settings)
    measured = measured_batches(windows, found, stage.kinds(windows, found, settings, SPEAK),
                                measured_kind(context.device.type, settings.cpu_batches))
    cuda = context.device.type == "cuda"
    each = []
    with _PeakSampler(swapped_here) as sampled:
        for k in measured:
            if cuda:
                torch.cuda.reset_peak_memory_stats(context.device)
            started = time.perf_counter()
            spoken = stage.speak_batch(model, context, windows, found[k], settings, round_, Path(directory), k)
            if cuda:
                torch.cuda.synchronize(context.device)
            each.append({"batch": k, "span_s": windows[found[k][0]].span_s, "windows": len(found[k]),
                         "rows": sum(len(windows[p].signal_indices) for p in found[k]),
                         "s": time.perf_counter() - started, "record": spoken,
                         "gpu_reserved_peak": torch.cuda.max_memory_reserved(context.device) if cuda else None,
                         "gpu_allocated_peak": torch.cuda.max_memory_allocated(context.device) if cuda else None})
            if cuda:
                torch.cuda.empty_cache()                 # each batch's own peak (as a worker's batch, `_speak`)
    kept = [len(pickle.dumps(series)) for series in start.series.values()]
    flights = len({i for w in windows for i in w.signal_indices})      # every commanded flight's series
    held = {"reader_model": sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers())),
            "series": flights * sum(kept) // len(kept), "round_flights": flights}
    reserved_peak = max(b["gpu_reserved_peak"] for b in each) if cuda else None
    return {"round": round_, "windows": sum(len(found[k]) for k in measured), "batches": each,
            **_memory_after_batch(context.device, sampled.peak, reserved_peak), "held": held}


def measured_batches(windows: Sequence[Window], found: Sequence[Sequence[int]], kinds: Sequence[str], kind: str
                     ) -> list[int]:
    """The batches (their places in ``found``) that the memory measure draws, of the batches of ``kind`` (``kinds``:
    each batch's, `Stage.kinds` with `round_speak.SPEAK`; a worker measures the batches its device speaks,
    `round_speak.measured_kind`): the first batch of each span T_w and the batch of the most rows (a batch's ticks grow
    with its span, and a window of more rows than the batch size is a batch alone); stage C's windows, of one span,
    give its first batch (the batches are full in order, so no later one has more rows). Refused by name when no batch
    is of ``kind``."""
    mine = [k for k in range(len(found)) if kinds[k] == kind]
    if not mine:
        raise ValueError(f"no batch of the kind {kind!r} to measure: the rule gives every batch another device")
    rows = {k: sum(len(windows[p].signal_indices) for p in found[k]) for k in mine}
    firsts = {}
    for k in mine:
        firsts.setdefault(windows[found[k][0]].span_s, k)
    most = max(mine, key=lambda k: (rows[k], -k))
    return sorted({*firsts.values(), most})


def _own_memory() -> dict[str, int]:
    """This process's own host memory now, bytes (``/proc/self/smaps_rollup``): its private resident pages, and its
    share of what is swapped out (``SwapPss``: a page it shares with the process it was forked from counts in part)."""
    fields = {}
    for line in Path("/proc/self/smaps_rollup").read_text(encoding="utf-8").splitlines()[1:]:
        name, value = line.split(":")
        fields[name] = int(value.split()[0]) * 1024
    return {"resident": fields["Private_Clean"] + fields["Private_Dirty"], "swapped": fields["SwapPss"]}


class _PeakSampler:
    """The most of this process's own host memory while a block runs (`_own_memory`: its private resident pages and its
    share of the swap less ``swapped_at_start``), sampled every ``every_s`` by a thread and once at the end; a
    failure of the thread is raised at the end. The kernel's peak (``ru_maxrss``) is not used: a forked process
    inherits its parent's, and it counts the pages it shares.

    With a ``cap`` (a CPU worker's host share), the block stops with `HostMemoryError` once a sample is past
    it: at the start, raised here; later, the thread signals the main thread once and stops, and its handler
    (`_past_host_share`, set by `_initialise_speaker`) raises the error where the block is, after the C call in progress
    (one torch operation). The block stops before the host swaps, unless it grows by more than the host's free memory in
    one period ``every_s`` (an estimate)."""

    def __init__(self, swapped_at_start: int, cap: int | None = None, every_s: float = PEAK_SAMPLE_S) -> None:
        self.swapped_at_start = swapped_at_start
        self.cap = cap
        self.every_s = every_s
        self.peak = 0
        self._failed: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> bool:
        """One sample; True once it has signalled the main thread past the cap."""
        own = _own_memory()
        now = own["resident"] + own["swapped"] - self.swapped_at_start
        self.peak = max(self.peak, now)
        if self.cap is not None and _HOST_CAP["armed"] and now > self.cap:     # one signal; the main thread raises it
            _HOST_CAP["armed"] = False
            signal.pthread_kill(threading.main_thread().ident, signal.SIGUSR1)
            return True
        return False

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.every_s):
                if self._sample():
                    return
        except BaseException as error:                  # raised in the measuring thread at the end
            self._failed = error

    def __enter__(self) -> _PeakSampler:
        self._sample()
        if self.cap is not None:
            if self.peak > self.cap:
                raise HostMemoryError(f"a CPU worker past its host share of {self.cap / 2**30:.2f} GiB before its "
                                      f"batch (D193 (4))")
            _HOST_CAP.update(cap=self.cap, armed=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        _HOST_CAP["armed"] = False              # a signal sent before this is raised in the join below
        self._stop.set()
        self._thread.join()
        if self._failed is not None:
            raise RuntimeError("the memory sampler failed") from self._failed
        self._sample()


def _memory_after_batch(device: torch.device, host_peak: int, reserved_peak: int | None) -> dict[str, Any]:
    """This process's memory, bytes (`Speakers.measure`). Host: its own peak (``host_peak``, `_PeakSampler`) and its own
    resident memory now (`_own_memory`; what is swapped out gives back no RAM). GPU (a CUDA device): its use now by
    ``nvidia-smi`` (the context and what the allocator holds), less what the allocator holds now, plus the most it
    held (``reserved_peak``: the most of the measured batches') — the peak — and its use after the cache is released."""
    now = _own_memory()["resident"]
    out: dict[str, Any] = {"host": {"peak": max(host_peak, now), "now": now}, "gpu": None}   # held after: held at the peak
    if device.type == "cuda":
        used = gpu_used()
        peak_gpu = used - torch.cuda.memory_reserved(device) + reserved_peak
        torch.cuda.empty_cache()
        out["gpu"] = {"peak": peak_gpu, "now": gpu_used()}
    return out


def workers_fit(workers: int, measured: Mapping[str, Any], passed: Mapping[str, Any] | None,
                available: Mapping[str, int | None], *, held_now: bool, cpu_workers: int = 0,
                cpu_measured: Mapping[str, Any] | None = None) -> list[str]:
    """Where ``workers`` workers do not fit (``available``: the host's and the GPU's free memory; ``held_now``: with
    the measured worker and this process holding what they hold after the measures, as just after them
    (`require_workers_fit`), or with nothing held yet, as before this process uses the GPU with a recorded measure
    (`recorded_fit`) or its profile's (stage D's `multi_process.profiled_fit`)). Each worker needs the measured
    worker's peak (``measured``, `Speakers.measure`; it holds part of it already) and what a worker holds
    besides in a round (``measured["held"]``: the readout's model on the campaign's device, the round's kept series on
    the host). The pass, on a GPU: this process grows to its pass's peak (``passed``, `pass_memory_of`) while each of
    the other workers holds what the measured one holds after its batch and the readout's model, and the measured one
    its readout's model besides. With nothing held yet, the workers on the GPU speak beside what this process holds of
    it after a pass (``passed["now"]``: its model and optimizer stay there). APPROXIMATION, stated, with nothing held
    yet: the host's free memory is read before this process starts CUDA, so its own host memory for it (some hundred
    MB, not measured) is not taken out. ``cpu_workers`` workers on the CPU besides (
    ``cpu_measured``: one's measure, held as the measured one's where ``held_now``) count in the host's budget alone (a
    CPU worker's whole peak and what it holds besides in a round, the readout's model on the host); the GPU's is the
    other workers' and the pass's. One line for each that does not fit; none: they fit."""

    def besides_of(one: Mapping[str, Any]) -> dict[str, int]:
        """What a worker of measure ``one`` holds besides in a round, by budget: the readout's model on its device."""
        held = one["held"]
        on_gpu = one["gpu"] is not None
        return {"host": (0 if on_gpu else held["reader_model"]) + held["series"],
                "gpu": held["reader_model"] if on_gpu else 0}

    groups = [(workers, measured, besides_of(measured))] + \
        ([(cpu_workers, cpu_measured, besides_of(cpu_measured))] if cpu_workers else [])
    reader = {"gpu": besides_of(measured)["gpu"]}
    out = []
    for name in ("host", "gpu"):
        counted = [(count, m, b) for count, m, b in groups if m[name] is not None]
        if not counted:
            continue
        mine = passed["now"] if name == "gpu" and passed is not None else 0     # this process's, after a pass
        need = sum(count * (m[name]["peak"] + b[name]) for count, m, b in counted)
        have = available[name] + (sum(m[name]["now"] for _, m, _ in counted) if held_now else -mine)
        if need > have:
            each = [f"{count} {'on the CPU' if m is cpu_measured else 'workers speaking'}: one's peak "
                    f"{m[name]['peak'] / 2**30:.2f} GiB and {b[name] / 2**30:.2f} GiB held in a round"
                    for count, m, b in counted]
            out.append(f"{name}: {workers} workers speaking need {need / 2**30:.1f} GiB (one worker's peak "
                       f"{measured[name]['peak'] / 2**30:.2f} GiB and {besides_of(measured)[name] / 2**30:.2f} GiB "
                       f"held in a round), {have / 2**30:.1f} GiB available" if len(counted) == 1 else
                       f"{name}: {workers} workers speaking and {cpu_workers} on the CPU need {need / 2**30:.1f} GiB "
                       f"({'; '.join(each)}), {have / 2**30:.1f} GiB available")
    if passed is not None:
        # a worker on the CPU (``--speak-device cpu`` beside a pass on the GPU, or a CPU worker) holds nothing of the GPU
        each = (measured["gpu"]["now"] if measured["gpu"] is not None else 0) + reader["gpu"]
        need = (passed["peak"] - passed["now"] + (workers - 1) * each + reader["gpu"] if held_now else
                passed["peak"] + workers * each)
        if need > available["gpu"]:
            out.append(f"gpu: the pass beside {workers} workers needs {need / 2**30:.1f} GiB more (its peak "
                       f"{passed['peak'] / 2**30:.2f} GiB, each worker holding {each / 2**30:.2f} GiB), "
                       f"{available['gpu'] / 2**30:.1f} GiB free")
    return out


def cpu_workers_refused(cpu_workers: int, cpu_batches: int, speak_device: torch.device) -> str | None:
    """Why ``cpu_workers`` speaking workers on the CPU are refused with a rule that speaks ``cpu_batches`` batches of a
    period on the CPU, None where they are not: they draw beside workers on another
    device, the CPU's batches need them and they need batches."""
    if cpu_workers < 0:
        return f"--cpu-workers {cpu_workers}: none or more"
    if speak_device.type == "cpu":
        return ("--cpu-workers speak beside workers on another device: the speak device is the CPU" if cpu_workers else
                None)
    if (cpu_workers > 0) != (cpu_batches > 0):
        return ("--cpu-batches above 0 needs --cpu-workers (the CPU's batches are theirs) and --cpu-workers needs "
                "--cpu-batches above 0")
    return None


def speak_device_refused(speak_device: str | None, workers: int, device: str) -> str | None:
    """Why ``--speak-device`` ``speak_device`` (None: the campaign's ``device``) is refused beside ``workers`` speaking
    workers, None where it is not (stage C's and stage D's runners): a
    device of the workers needs two or more of them, and workers on CUDA need the campaign on CUDA (their memory is read
    against its GPU)."""
    if speak_device is not None and workers == 1:
        return "--speak-device is the speaking workers' device: it needs --speak-workers 2 or more"
    if speak_device is not None and torch.device(speak_device).type == "cuda" and torch.device(device).type != "cuda":
        return "--speak-device cuda needs --device cuda (the workers' memory is read against the campaign's GPU)"
    return None


CGROUP_ROOT = Path("/sys/fs/cgroup")
CGROUP_MEMBERSHIP = Path("/proc/self/cgroup")


def _cgroup_v2_groups(root: Path, membership: Path) -> list[Path] | None:
    """The cgroup v2 groups that bound this process: its own (``membership``'s ``0::`` line, under ``root``) and each
    ancestor up to ``root``, the directories there; None on cgroup v1 (no ``cgroup.controllers`` at ``root``)."""
    if not (root / "cgroup.controllers").exists():
        return None
    own = next(line[3:] for line in membership.read_text(encoding="utf-8").splitlines() if line.startswith("0::"))
    group = root / own.strip().lstrip("/")
    return [g for g in (group, *group.parents) if g.is_relative_to(root) and g.is_dir()]


def memory_limits_left(root: Path = CGROUP_ROOT, membership: Path = CGROUP_MEMBERSHIP) -> list[int]:
    """What each memory limit of this process's cgroups leaves it, bytes: the limit less the group's usage without its
    inactive file cache (the cache the kernel takes back before it kills; Docker's reading). cgroup v2: each group from
    its own to ``root`` that sets ``memory.max``; v1: the memory controller's mount (in a container, the container's
    group; without a limit it reads about 2**63 and binds nothing). In a container ``/proc/meminfo`` is the host's."""
    groups = _cgroup_v2_groups(root, membership)
    if groups is None:
        memory = root / "memory"
        bounds = [(memory, "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")]
    else:
        bounds = [(g, "memory.max", "memory.current", "inactive_file") for g in groups]
    left = []
    for group, limit, usage, inactive in bounds:
        if not (group / limit).exists() or (group / limit).read_text(encoding="utf-8").strip() == "max":
            continue
        stat = dict(line.split() for line in (group / "memory.stat").read_text(encoding="utf-8").splitlines())
        used = int((group / usage).read_text(encoding="utf-8")) - int(stat[inactive])
        left.append(int((group / limit).read_text(encoding="utf-8")) - used)
    return left


def usable_cores(root: Path = CGROUP_ROOT, membership: Path = CGROUP_MEMBERSHIP) -> int:
    """The cores this process may run on: its CPU affinity (`os.sched_getaffinity`), no more than the tightest CPU quota
    of its cgroups, rounded up (v2: ``cpu.max`` of each group from its own to ``root``; v1: the cpu controller's
    ``cpu.cfs_quota_us`` / ``cpu.cfs_period_us``; "max" and -1 are no quota). In a container `os.cpu_count` counts the
    host's cores."""
    groups = _cgroup_v2_groups(root, membership)
    if groups is None:
        cpu = root / "cpu"
        files = [(cpu / "cpu.cfs_quota_us", cpu / "cpu.cfs_period_us")]
        quotas = [(q.read_text(encoding="utf-8").strip(), p.read_text(encoding="utf-8").strip())
                  for q, p in files if q.exists()]
    else:
        quotas = [tuple((g / "cpu.max").read_text(encoding="utf-8").split()) for g in groups if (g / "cpu.max").exists()]
    cores = len(os.sched_getaffinity(0))
    for quota, period in quotas:
        if quota not in ("max", "-1"):
            cores = min(cores, math.ceil(int(quota) / int(period)))
    return cores


def available_memory(device: torch.device) -> dict[str, int | None]:
    """The host's available memory (``MemAvailable``, no more than what this process's cgroup limits leave it:
    `memory_limits_left`, a container's) and the GPU's free memory (a CUDA device; else None), bytes."""
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines())
    host = min([int(meminfo["MemAvailable"].split()[0]) * 1024, *memory_limits_left()])
    if device.type != "cuda":
        return {"host": host, "gpu": None}
    free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                           f"--id={device.index or 0}"], check=True, capture_output=True, text=True).stdout
    return {"host": host, "gpu": int(free.strip()) * (1 << 20)}


def require_workers_fit(speakers: Speakers, context: Context, settings: Settings, round_: int, model: Prior
                        ) -> dict[str, Any]:
    """The memory check before a campaign's rounds: one worker's memory measured on the measured batches of round
    ``round_`` (`Speakers.measure`, `measured_batches`; drawn with ``model``, the round's start: `campaign_model`) and
    this process's in one update of the pass on their groups (`pass_memory_of`), one CPU worker's besides where there
    are CPU workers, and the workers refused by name where they do not fit (`workers_fit`). The measures are printed
    (the campaign's log) and returned."""
    with tempfile.TemporaryDirectory(prefix="post_measure_") as scratch:
        measured = speakers.measure(round_, Path(scratch), model)
        passed = speakers.stage.pass_memory(context, settings, Path(scratch), speakers.stage)
    cpu_measured = None
    if speakers.cpu_workers:                                       # a CPU worker besides, its own groups
        with tempfile.TemporaryDirectory(prefix="post_measure_cpu_") as scratch:
            cpu_measured = speakers.measure(round_, Path(scratch), model, "cpu")
    available = available_memory(context.device)
    out = {"speak_workers": speakers.workers, "measured": measured, "pass": passed, "available": available,
           "cpu_workers": speakers.cpu_workers, "cpu_measured": cpu_measured}
    print(json.dumps(out), flush=True)
    short = workers_fit(speakers.workers, measured, passed, available, held_now=True, cpu_workers=speakers.cpu_workers,
                        cpu_measured=cpu_measured)
    if short:
        raise SystemExit("the speaking workers do not fit (O15): " + "; ".join(short) + " — start fewer "
                         "(--speak-workers, --cpu-workers)")
    return out


def _measures(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A campaign's recorded measures (`record_measure`); a record without ``measures`` holds none (the launch then
    measures)."""
    return record["measures"] if "measures" in record else []


def recorded_fit(record: Mapping[str, Any], workers: int, device: torch.device, speak_device: torch.device,
                 cpu_workers: int = 0) -> dict[str, Any] | None:
    """The launch's memory check read from campaign ``record``'s newest measure taken on these devices (``device``: the
    pass's, ``speak_device``: the workers'), before this process uses the GPU — the host's and the GPU's free memory now
    checked against ``workers`` workers (`workers_fit` with nothing held yet), refused by name where they do not fit;
    its fit (the measure's place in the record, the memory read). None: a new measure is due — the record holds no
    measure on these devices, or its newest admitted fewer workers than ``workers``, or fewer CPU workers than
    ``cpu_workers`` (a measure without ``cpu_workers`` holds no CPU worker's: the launch measures) (the measure allows
    the workers it was checked for)."""
    mine = [k for k, m in enumerate(_measures(record))
            if (m["device"], m["speak_device"]) == (str(device), str(speak_device))]
    if not mine or record["measures"][mine[-1]]["speak_workers"] < workers:
        return None
    measure = record["measures"][mine[-1]]
    if cpu_workers and ("cpu_workers" not in measure or measure["cpu_workers"] < cpu_workers):
        return None
    available = available_memory(device)
    short = workers_fit(workers, measure["measured"], measure["pass"], available, held_now=False,
                        cpu_workers=cpu_workers, cpu_measured=measure["cpu_measured"] if cpu_workers else None)
    if short:
        raise SystemExit(f"the speaking workers do not fit (O15, the measure recorded {measure['utc']}): "
                         + "; ".join(short) + " — start fewer (--speak-workers, "
                         "--cpu-workers)")
    return {"measure": mine[-1], "measured": False, "speak_workers": workers, "cpu_workers": cpu_workers,
            "available": available}


def record_measure(out: Path, measure: Mapping[str, Any], device: torch.device, speak_device: torch.device,
                   round_: int) -> dict[str, Any]:
    """A launch's new measure (`require_workers_fit`'s, taken before round ``round_``, on these devices) added to
    campaign ``out``'s ``campaign.json`` (``measures``); its fit."""
    path = out / "campaign.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["measures"] = [*_measures(record), {"utc": utc_now(), "round": round_, "device": str(device),
                                               "speak_device": str(speak_device), **measure}]
    write_json_atomic(path, record)
    return {"measure": len(record["measures"]) - 1, "measured": True, "speak_workers": measure["speak_workers"],
            "cpu_workers": measure["cpu_workers"], "available": measure["available"]}


def name_fit(out: Path, fit: dict[str, Any] | None) -> None:
    """The launch's entry in campaign ``out``'s ``campaign.json`` (a new campaign's record, or its newest
    resume's) names the measure it read (``fit``; None: no workers, or no round left)."""
    path = out / "campaign.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    (record["resumed"][-1] if record["resumed"] else record)["fit"] = fit
    write_json_atomic(path, record)
