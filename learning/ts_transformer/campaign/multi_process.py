"""Stage D's speaking workers (the worker processes that draw the instructions): the profile from which a campaign's
workers are sized, and the process options that a campaign and its readouts share.

Design: multi_control.md §10 (D179, D180, D181, D182, D191, D193, D239, D249, D253).
"""

from __future__ import annotations


import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ts_transformer.campaign.multi_settings import MultiSettings
from ts_transformer.campaign.round_loop import RULE, Stage
from ts_transformer.campaign.round_settings import Context
from ts_transformer.campaign.speaker_workers import Speakers, available_memory, usable_cores, workers_fit
from traffic_windows.scene import Window
from ts_transformer.repo_layout import this_checkout


#: The format of stage D's profile (`multi_profile`), from which a campaign's speaking workers are sized
#: (`profiled_fit`).
MULTI_PROFILE_SCHEMA = "ts-multi-profile-v2"


#: The factor on each measured peak before the workers are counted (a batch that was not measured needed about 30 % more
#: than its span's measured peak), recorded in the profile.
MEASURE_MARGIN = 1.3


#: The settings that set a round's memory, which a campaign shares with its profile (`profiled_fit`); the others (its
#: rounds, seed, learning rates, a start of the same traffic shape, and the select set, which the measure does not read)
#: change the instructions drawn, not the shapes — a worker past its share stops by name. The data term's weight is
#: among them: at 0 the term keeps no graph (`post.loss._data_part`), so an update's peak may differ. So is the rule of
#: the batches' devices (`round_loop.RULE`): a worker measures the batches its device speaks (`measured_batches`).
PROFILED_SETTINGS = ("per_kind", "spans_s", "c_min", "batch_rows", "continuations", "update_groups", "data_sentences",
                     "branching", "front_attention", "batch_squares", "joint_heads", "search_points", "judged_after_s",
                     "fine_point", "point_values", "method", "windows", "value_depths_s", "value_continuations",
                     "screen_draws", "data_weight", "on_policy_batches", "compressed_further", "windows_per_piece",
                     "piece_gib", "gpu_batch_rows", *RULE)


#: The inputs a campaign shares with its profile.
PROFILED_INPUTS = ("prior", "instructions", "executor", "windows", "procedure_root")


def with_margin(measure: Mapping[str, Any] | None, margin: float) -> dict[str, Any] | None:
    """A measure of `Speakers.measure` or `round_loop.pass_memory_of` with each peak (its own, or its host's and its
    GPU's) multiplied by ``margin`` — what it holds now unchanged; None stays None."""
    if measure is None:
        return None
    if "peak" in measure:
        return {**measure, "peak": int(measure["peak"] * margin)}
    return {**measure, **{name: None if measure[name] is None else {**measure[name],
                                                                    "peak": int(measure[name]["peak"] * margin)}
                          for name in ("host", "gpu")}}


#: The process options a profile is measured with: each one's value when not given. They change no instruction drawn
#: and no outcome, only the memory and speed of a batch.
PROFILED_PROCESS: dict[str, Any] = {"draws_together": 1, "copy_rows": None}


#: The share of the host's available memory the workers leave free (the reader's own process, the page cache).
MEMORY_MARGIN = 0.15


def host_levels(workers: int, host: int) -> tuple[int, list[tuple[int, int]]]:
    """CPU workers alone on a machine (`campaign_helper`, `waste_buffer_read`): each worker's host budget and the
    levels at which a batch past it is spoken again (`Speakers`' ``deferred``): the workers' share of ``host`` bytes
    (less `MEMORY_MARGIN`), then half the workers at once with twice the share, and so on down to one."""
    usable = int(host * (1.0 - MEMORY_MARGIN))
    out, at_once = [], workers // 2
    while at_once > 1:
        out.append((at_once, usable // at_once))
        at_once //= 2
    out.append((1, usable))
    return usable // workers, out


def add_process_arguments(parser: argparse.ArgumentParser) -> None:
    """`PROFILED_PROCESS`' options (`campaign_train --stage D`, `multi_profile`, `window_behaviour`,
    `multi_speed`)."""
    parser.add_argument("--draws-together", type=int, default=1,
                        help="standard GRPO: the draws flown in one loop (D239; Context.draws_together). Default 1: one "
                             "loop a draw")
    parser.add_argument("--copy-rows", type=int,
                        help="standard GRPO with points' values: D236's copies flown at most this many rows in one loop "
                             "(D239; Context.copy_rows). Default: all a draw's copies in one loop")


def process_refused(args: argparse.Namespace) -> str | None:
    """Why `add_process_arguments`' values are refused; None when they are not."""
    if args.draws_together < 1:
        return "--draws-together is at least 1"
    if args.copy_rows is not None and args.copy_rows < 1:
        return "--copy-rows is at least 1"
    return None


def process_of(args: argparse.Namespace) -> dict[str, Any]:
    """`add_process_arguments`' values, as `Context` fields."""
    return {"draws_together": args.draws_together, "copy_rows": args.copy_rows}


def _profiled(profile: Path, settings: MultiSettings, inputs: dict[str, Any], device: torch.device,
              speak_device: torch.device, process: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Stage D's profile ``profile``'s measure of the speaking workers (`multi_profile`), refused by name unless it is
    of these inputs (`PROFILED_INPUTS`, as this checkout reads them) and these settings (`PROFILED_SETTINGS`), its pass
    on this kind of device, its worker measured on ``speak_device``'s kind and with these process options
    (``process``, `PROFILED_PROCESS`: a profile without one measured its default)."""
    record = json.loads((profile / "profile.json").read_text(encoding="utf-8"))
    if record["schema"] != MULTI_PROFILE_SCHEMA:
        raise SystemExit(f"{profile} is a {record['schema']} record, not {MULTI_PROFILE_SCHEMA}")
    if "workers" not in record:
        raise SystemExit(f"{profile}: no measure of the speaking workers (a profile with --speak-workers 2 or more)")
    held = record["inputs"]
    other = [key for key in PROFILED_INPUTS if this_checkout(held[key]) != this_checkout(inputs[key])]
    # a setting added after the profile: its default; a setting that no profile measures (not in `PROFILED_SETTINGS`:
    # the readout's devices, the credit, the group weight, the mask contract, ...) is not read from the profile but taken
    # from this campaign, so a profile written before a value of it was archived or deleted opens (2026-11-06: every
    # profile records the readout on the speak device; 2026-11-18: the separation mask's earlier values deleted;
    # 2026-11-21: a profile before the mask contracts holds the mask groups ``masks``, dropped here)
    unmeasured = {key: value for key, value in asdict(settings).items() if key not in PROFILED_SETTINGS}
    measured = {key: value for key, value in held["settings"].items() if key != "masks"}
    try:
        profiled = asdict(MultiSettings(**{**measured, **unmeasured}))
    except ValueError as refused:                    # a measured setting of an archived design: profile these
        raise SystemExit(f"{profile}: {refused}") from None
    other += [key for key in PROFILED_SETTINGS if profiled[key] != asdict(settings)[key]]
    measure = record["workers"]
    if (measure["pass"] is None) != (device.type != "cuda"):
        other.append("device")
    if torch.device(measure["speak_device"]).type != speak_device.type:
        other.append("speaking device")
    asked = {**PROFILED_PROCESS, **(process or {})}
    other += [name.replace("_", " ") for name, default in PROFILED_PROCESS.items()
              if (held[name] if name in held else default) != asked[name]]
    if other:
        raise SystemExit(f"{profile} is a profile of other {', '.join(other)} than this campaign's: profile these "
                         f"(multi_profile)")
    return measure


def profiled_process(profile: Path) -> dict[str, Any]:
    """The process options ``profile`` was measured with (`PROFILED_PROCESS`; a profile without one measured its
    default): a campaign or a reader whose workers are sized from the profile runs with them (the user, 2026-11-07:
    not given on the command line)."""
    held = json.loads((profile / "profile.json").read_text(encoding="utf-8"))["inputs"]
    return {name: held[name] if name in held else default for name, default in PROFILED_PROCESS.items()}


def _cpu_workers(cpu: Mapping[str, Any], shared: int, workers: int) -> int:
    """The CPU workers sized from the CPU profile's measure ``cpu`` (`_profiled`) in ``shared`` bytes of the host (what
    the ``workers`` speaking workers leave): the most whose equal shares each hold a batch at the profile's host peak
    with its margin and what a worker holds beside its batch (the user, 2026-11-07: a CPU worker's share holds the
    peak, so a batch of the profile's size is not drawn again at the levels), and no more than the cores leave beside
    this process and the speaking workers (a worker speaks on one thread; `usable_cores`: a container's, not its host's);
    refused by name where none fits."""
    peak = _host_hold_and_peak(cpu)[1]
    cores = usable_cores() - 1 - workers
    if shared < peak or cores < 1:
        raise SystemExit(f"no CPU worker fits (O15, from the profile): the host left by the speaking workers, "
                         f"{shared / 2**30:.2f} GiB, holds {max(shared, 0) // peak} batch(es) at the CPU profile's host peak "
                         f"({peak / 2**30:.2f} GiB with its margin), the cores {cores} — start fewer (--speak-workers)")
    return min(shared // peak, cores)


def profiled_fit(profile: Path, settings: MultiSettings, inputs: dict[str, Any], workers: int,
                 device: torch.device, speak_device: torch.device, cpu_profile: Path | None = None,
                 process: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The speaking workers' memory read from stage D's profile (measured once, never before each run): the profile's
    measure of one worker and of the pass (`multi_profile`, `_profiled`), each peak times its recorded margin, and the
    memory free now (`speaker_workers.available_memory`, before any worker or this process uses the GPU), ``workers``
    workers refused by name where they do not fit (`speaker_workers.workers_fit` with nothing held yet: a worker on the
    CPU counts the host's memory only), and each worker's GPU budget (the GPU free now less what this process holds
    beside its pass, in equal shares: `Speakers`' ``gpu_budget``; None for workers off the GPU). With ``cpu_profile``
    (a profile of these inputs and settings with ``--speak-device cpu``), CPU workers besides, as many as the host
    left by the speaking workers holds at the CPU profile's peak (`_cpu_workers`), counted in the host's budget with
    the others'. A GPU batch past its worker's share is drawn again after the
    others at fewer at once (`Speakers`' ``deferred``): at half the workers, a quarter, … one, each batch's budget the
    GPU less this process's hold and what each idle GPU worker holds, shared by the batches at once. So the GPU refuses
    only workers that could not hold what they hold between batches; the margin applies to the pass and to the GPU
    workers' host part (a pass short of memory has no second try). The CPU workers in the same way: each has the
    host's part left by the GPU workers' (at their peak with its margin) in equal shares (`Speakers`'
    ``host_budget``), a CPU batch past its share goes to the CPU's levels (``cpu_deferred``); as each share holds the CPU
    profile's host peak with its margin, only `_cpu_workers` refuses them (none fits). On a CPU speak device its workers are counted and shared in the same way: the host's budget each
    (``host_budget``) and the host's levels (``deferred``)."""
    measure = _profiled(profile, settings, inputs, device, speak_device, process)
    if settings.piece_gib is not None and measure["pass"] is None:
        raise SystemExit(f"piece_gib {settings.piece_gib}: the pieces are packed by the profile's fit of their memory, "
                         f"and a profile off a GPU fits none (a profile measured with --piece-gib, on a GPU)")
    cpu = _profiled(cpu_profile, settings, inputs, device, torch.device("cpu"), process) if cpu_profile else None
    measured, passed = (with_margin(measure[k], measure["margin"]) for k in ("measured", "pass"))
    gpu = measure["measured"]["gpu"]
    if gpu is not None:                     # a batch past its share goes to the levels: a worker's floor its hold
        measured = {**measured, "gpu": {**gpu, "peak": gpu["now"]}}
    if speak_device.type == "cpu":          # the speak device's workers are CPU workers: as below
        host = measure["measured"]["host"]
        measured = {**measured, "host": {**host, "peak": host["now"]}}
    cpu_measured = None
    if cpu is not None:                     # a CPU batch past its share goes to the levels: its floor its hold
        host = cpu["measured"]["host"]
        cpu_measured = {**cpu["measured"], "host": {**host, "peak": host["now"]}}
    available = available_memory(device)
    gpu_host = workers * (measured["host"]["peak"] + measure["measured"]["held"]["series"])
    cpu_workers = 0 if cpu is None else _cpu_workers(cpu, available["host"] - gpu_host, workers)
    short = workers_fit(workers, measured, passed, available, held_now=False, cpu_workers=cpu_workers,
                        cpu_measured=cpu_measured)
    if short:
        raise SystemExit("the speaking workers do not fit (O15, from the profile): " + "; ".join(short)
                         + " — start fewer (--speak-workers)")
    budget, deferred = None, []
    if speak_device.type == "cuda":
        reader = measure["measured"]["held"]["reader_model"]
        budget, deferred = _levels(available["gpu"] - passed["now"], workers, gpu["now"] + reader,
                                   int(gpu["peak"] * measure["margin"]) + reader, "GPU", "--speak-workers")
    host_budget, cpu_deferred = None, []
    if speak_device.type == "cpu":
        host_budget, deferred = _host_levels(measure, available["host"], workers, "--speak-workers")
    if cpu is not None:
        host_budget, cpu_deferred = _host_levels(cpu, available["host"] - gpu_host, cpu_workers, "--speak-workers")
    return {"profile": str(profile), "speak_workers": workers, "speak_device": str(speak_device),
            "cpu_profile": None if cpu_profile is None else str(cpu_profile), "cpu_workers": cpu_workers,
            "margin": measure["margin"], "available": available, "gpu_budget": budget, "deferred": deferred,
            "host_budget": host_budget, "cpu_deferred": cpu_deferred,
            "piece_memory": measure["pass"]["piece_memory"] if settings.piece_gib is not None else None,
            **PROFILED_PROCESS, **(process or {})}


def add_worker_arguments(parser: argparse.ArgumentParser) -> None:
    """The profiles stage D's speaking workers are sized from (`profiled_speakers`): a campaign's (`campaign_train
    --stage D`) and a reader's (`campaign_validation`, `campaign_ceiling`, `campaign_test`); the workers on
    the speak device are ``--speak-workers``, each runner's own option; checked by `workers_refused`."""
    parser.add_argument("--profile", type=Path,
                        help="stage D: the campaign's profile (multi_profile) of the speak device's workers, which the "
                             "speaking workers are sized from")
    parser.add_argument("--cpu-profile", type=Path,
                        help="stage D: the campaign's profile of a CPU worker (multi_profile --speak-device cpu), where "
                             "its rule gives the CPU batches: the CPU workers are as many as the host holds at its peak")


def workers_refused(speak_workers: int, cpu_batches: int, profile: Path | None, cpu_profile: Path | None,
                    speak_device: torch.device) -> str | None:
    """Why stage D's speaking workers are refused, None where they are not: its readout is read by the rule (D249), so
    by speaking workers (``speak_workers`` above 1, or 1 beside a rule that gives the CPU ``cpu_batches``) sized from
    ``profile``; ``cpu_profile`` goes with CPU batches, whose workers speak beside workers on another device than the
    CPU (``speak_device``)."""
    if speak_workers < 1 or not (speak_workers > 1 or cpu_batches > 0) or profile is None:
        return ("stage D's readout is read by speaking workers (D249): give --speak-workers above 1 (or 1 beside a rule "
                "that gives the CPU batches) and --profile (they are sized from it)")
    if (cpu_batches > 0) != (cpu_profile is not None):
        return "--cpu-profile goes with a rule that gives the CPU batches (the CPU workers are sized from it)"
    if cpu_batches > 0 and speak_device.type == "cpu":
        return "a rule that gives the CPU batches speaks them beside workers on another device: the speak device is the CPU"
    return None


def require_profiles(profile: Path, cpu_profile: Path | None, settings: MultiSettings, inputs: dict[str, Any],
                     device: torch.device) -> None:
    """The profiles of a read by the rule (``profile`` on ``device``; ``cpu_profile`` on the CPU, where the rule gives
    the CPU batches), refused by name unless they are of these inputs and settings and of the same process options
    (`_profiled`, `profiled_process`); a reader checks them before it claims anything (`campaign_validation`)."""
    process = profiled_process(profile)
    _profiled(profile, settings, inputs, device, device, process)
    if cpu_profile is not None:
        _profiled(cpu_profile, settings, inputs, device, torch.device("cpu"), process)


def profiled_speakers(context: Context, settings: MultiSettings, inputs: dict[str, Any], stage: Stage, workers: int,
                      device: torch.device, speak_device: torch.device, profile: Path, cpu_profile: Path | None,
                      selection: Mapping[str, Sequence[Window]] | None = None
                      ) -> tuple[Context, Speakers, dict[str, Any]]:
    """The speaking workers of ``stage`` sized from the profiles (`profiled_fit`, printed as a line of the log: the CPU
    workers sized there, the process options the profile's, `profiled_process`), forked with ``context`` (opened on
    the CPU, before this process uses the GPU) given those options: a campaign's and a reader's (`campaign_train
    --stage D`, `campaign_validation`, `campaign_test` with its ``selection``, `Speakers`); the context, the workers
    and the fit."""
    process = profiled_process(profile)
    fit = profiled_fit(profile, settings, inputs, workers, device, speak_device, cpu_profile, process)
    print(json.dumps({"profiled_fit": fit}), flush=True)
    context = replace(context, **process, piece_memory=fit["piece_memory"])    # the process options, before the fork
    speakers = Speakers(context, settings, workers, speak_device, stage=stage, gpu_budget=fit["gpu_budget"],
                        cpu_workers=fit["cpu_workers"], deferred=fit["deferred"], host_budget=fit["host_budget"],
                        cpu_deferred=fit["cpu_deferred"], selection=selection)
    return context, speakers, fit


def _host_levels(profiled: Mapping[str, Any], shared: int, workers: int, option: str) -> tuple[int, list[list[int]]]:
    """`_levels` of ``workers`` CPU workers in ``shared`` bytes of the host, each measured as the CPU
    worker of ``profiled`` (`_profiled`'s measure): what it holds between batches and its peak with the profile's
    margin, each with what it holds beside its batch in a round (the readout's model and the round's series)."""
    return _levels(shared, workers, *_host_hold_and_peak(profiled), "host", option)


def _host_hold_and_peak(profiled: Mapping[str, Any]) -> tuple[int, int]:
    """What a CPU worker of ``profiled`` (`_profiled`'s measure) holds of the host between batches, and its peak with
    the profile's margin, each with what it holds beside its batch in a round (the readout's model and the round's
    series)."""
    held = profiled["measured"]["held"]
    besides = held["reader_model"] + held["series"]
    host = profiled["measured"]["host"]
    return host["now"] + besides, int(host["peak"] * profiled["margin"]) + besides


def _levels(shared: int, workers: int, hold: int, peak: int, memory: str, option: str) -> tuple[int, list[list[int]]]:
    """``workers`` workers' share of ``shared`` bytes, and the levels at which a batch past its share is drawn again:
    half the workers at once, a quarter, … one, each batch's budget ``shared`` less what each idle worker holds
    (``hold``), in equal parts. Refused by name where the last level cannot hold a batch at ``peak`` (the profile's
    peak with its margin and what a worker holds beside its batch; ``memory`` names it, ``option`` the workers)."""
    levels = []
    at_once = workers // 2
    while at_once >= 1:
        levels.append([at_once, (shared - (workers - at_once) * hold) // at_once])
        at_once = at_once // 2 if at_once > 1 else 0
    alone = levels[-1][1] if levels else shared // workers
    if alone < peak:
        raise SystemExit(f"the speaking workers do not fit (O15, from the profile): a batch at the profile's {memory} "
                         f"peak ({peak / 2**30:.2f} GiB with its margin) has {alone / 2**30:.2f} GiB at the last "
                         f"level — start fewer ({option})")
    return shared // workers, levels


#: The rows of a batch of windows (the profile's and the speed readout's size of a batch).
def rows_of(windows: Sequence[Window], batch: Sequence[int]) -> int:
    return sum(len(windows[p].signal_indices) for p in batch)
