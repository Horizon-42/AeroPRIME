"""The drawing of a round's batches (step 3 of a round in `campaign_train`): the prior draws the instructions of a batch
(`speak_batch`, stage C's), the batch's files and record are written, a rule gives the device of each batch, and a
resumed round reads back the batches that a stopped launch has done.

SHARED SPEAKING (the user, 2026-11-17: a second machine speaks with the campaign's). Under `Context.speaking_holder`
(None: off, every campaign's before it) a batch is claimed before it is spoken (`claimed`: ``claim_<k>`` created
exclusively in the round's directory, holding its holder's name), so the campaign's process (`CAMPAIGN_HOLDER`) and
helpers on other machines (`campaign_helper`, the directory shared by NFS) each speak the batches they claimed. A
batch claimed by another holder is not spoken (`Elsewhere`); the campaign waits for its record (`elsewhere_records`)
and takes back the batches of a helper whose heartbeat stopped (`helper_alive`: ``helpers/<holder>.alive`` in the
campaign's directory, touched every `HEARTBEAT_S`). A batch reads only its windows' own random numbers, and a done batch
is kept whatever device drew it (`done_batches`), so the round is the one a single machine speaks.

Design: outline.md §3.1 (D21); post_training.md §2, §9 (D185, D221); multi_control.md §7 (D191).
"""

from __future__ import annotations


import json
import os
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import torch

from ts_transformer.campaign.round_draw import window_squares
from ts_transformer.campaign.round_settings import Context, Settings
from ts_transformer.campaign.grpo_round import sampled_round, stage_c_rules
from io_utils import utc_now, write_json_atomic
from traffic_windows.scene import Window
from ts_transformer.prior.model import Prior
from ts_transformer.repo_layout import git_state
from vocabulary.masks.separation import TIERS
from vocabulary.masks.speed import LEAST_GAP, IFR_SEPARATION

if TYPE_CHECKING:
    from ts_transformer.campaign.round_loop import Stage
    from ts_transformer.campaign.speaker_workers import Speakers


# ---- the speaking
def speak_batch(model: Prior, context: Context, windows: Sequence[Window], places: Sequence[int], settings: Settings,
                round_: int, directory: Path, k: int) -> dict[str, Any]:
    """Batch ``k`` of a round (the windows at ``places``): its runs (`sampled_round`, standard GRPO), its informative
    groups written to ``groups_<k>.pt``, and its record (the counts of its groups, run 0's ends and the outcomes over
    all runs)."""
    batch = [windows[p] for p in places]
    common = dict(split="train",
                  rules=stage_c_rules(settings.seed, round_),
                  loop_options={"attention": settings.front_attention})
    data = (model, context.start_loop("train", batch), batch, places, context.loop_inputs("train"))
    found = sampled_round(*data, draws=settings.continuations, **common)
    informative = [g for g in found.groups if g.informative]
    save_batch_file(informative, directory / f"groups_{k}.pt")
    return {"groups": len(found.groups), "informative_groups": len(informative),
            "spoken_again": len(found.spoken_again), "differed": list(found.differed),
            "reward_sum": sum(r.reward for r in found.first), "faulty_steps": sum(r.faulty_steps for r in found.first),
            "losses_reading_fault": sum(r.loss_reads_fault for r in found.first),
            "outcomes": dict(Counter(r.outcome for r in found.first)), "draw_outcomes": found.draw_outcomes,
            **({"speed_mask_rows": sum(r.speed_mask_rows for r in found.first),         # D307: where the mask acted,
                "speed_mask_held_rows": sum(r.speed_mask_held_rows for r in found.first)}  # those with a held leader
               if settings.speed_mask == LEAST_GAP else {}),
            **({"speed_mask_rows": sum(r.speed_mask_rows for r in found.first),         # where the mask acted,
                "separation_tier_rows": [sum(r.separation_tier_rows[i] for r in found.first)    # by tier, fallback
                                         for i in range(len(TIERS))],
                "final_go_around_rows": [sum(r.final_go_around_rows[i] for r in found.first)  # forced,
                                         for i in range(2)]}                               # not permitted
               if settings.speed_mask == IFR_SEPARATION else {})}


def save_batch_file(value: Any, path: Path) -> None:
    """A batch's file of a round (its groups, kept or value sentences) written under a temporary name and renamed when
    complete: a file is never read half written, and its temporary name is no batch file's (``groups_<k>.tmp``:
    the stem kept, so torch names the file's inner folder as a file written in place, the same bytes)."""
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def batch_record_path(directory: Path, k: int) -> Path:
    """Batch ``k``'s record: written after its files, the mark that the batch is done."""
    return directory / f"record_{k}.json"


#: The holder name of the campaign's own process under shared speaking (`Context.speaking_holder`).
CAMPAIGN_HOLDER = "campaign"
#: A helper touches its heartbeat this often, seconds; the campaign takes back its batches once the heartbeat is
#: older than `HELPER_STALE_S` (the file's time is the shared directory's server's clock, on both sides).
HEARTBEAT_S = 30.0
HELPER_STALE_S = 600.0
#: How often the campaign looks for the records of the batches a helper speaks, seconds.
ELSEWHERE_POLL_S = 10.0


@dataclass(frozen=True)
class Elsewhere:
    """A batch that another holder claimed (`claimed`): not spoken here."""
    holder: str


def claim_path(directory: Path, k: int) -> Path:
    """Batch ``k``'s claim under shared speaking (module docstring)."""
    return directory / f"claim_{k}"


def claimed(directory: Path, k: int, holder: str) -> str:
    """The holder of batch ``k`` of the round in ``directory``: ``holder`` when it claims it now (the claim created
    exclusively, NFS's exclusive create on a shared directory) or claimed it before (a resumed holder), else the other
    holder that claimed it."""
    path = claim_path(directory, k)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return path.read_text(encoding="utf-8")
    with os.fdopen(descriptor, "w", encoding="utf-8") as claim:
        claim.write(holder)
    return holder


def heartbeat_path(campaign: Path, holder: str) -> Path:
    """A helper's heartbeat in the campaign's directory ``campaign``."""
    return campaign / "helpers" / f"{holder}.alive"


def helper_alive(campaign: Path, holder: str) -> bool:
    """Whether helper ``holder`` touched its heartbeat in the last `HELPER_STALE_S` seconds (the shared directory's
    clock: a file's time against a new file's, both set by its server)."""
    beat = heartbeat_path(campaign, holder)
    if not beat.exists():
        return False
    now = campaign / "helpers" / f".now_{os.getpid()}"
    now.touch()
    try:
        return now.stat().st_mtime - beat.stat().st_mtime < HELPER_STALE_S
    finally:
        now.unlink()


def shared_marker(campaign: Path) -> Path:
    """The mark that the campaign ``campaign``'s present launch shares its speaking (``helpers/shared``): a helper speaks
    only while it exists (`mark_shared`)."""
    return campaign / "helpers" / "shared"


def mark_shared(campaign: Path, shared: bool) -> None:
    """A campaign's launch says whether it shares its speaking (`shared_marker`): written when it does, removed when
    it does not, so that no helper speaks beside a launch that does not claim its batches."""
    marker = shared_marker(campaign)
    if shared:
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(utc_now(), encoding="utf-8")
    else:
        marker.unlink(missing_ok=True)


def batch_record(directory: Path, k: int, windows: Sequence[Window], places: Sequence[int], stage: Stage
                 ) -> dict[str, Any]:
    """Batch ``k``'s own record (its ``record_<k>.json``), refused by name when its windows are not ``places``'
    (a record of another draw of the round)."""
    held = json.loads(batch_record_path(directory, k).read_text(encoding="utf-8"))
    if held["windows"] != [stage.record(windows[p]) for p in places]:
        raise SystemExit(f"{batch_record_path(directory, k)}: batch {k} of another draw of the round; restart the "
                         f"round (--restart-round)")
    return held["record"]


def elsewhere_records(directory: Path, windows: Sequence[Window], places: Sequence[Sequence[int]], stage: Stage,
                      batches: Sequence[int]) -> tuple[dict[int, dict[str, Any]], list[int]]:
    """The records of ``batches``, claimed by helpers (`Elsewhere`), as each helper writes them, and the batches taken
    back: those of a helper whose heartbeat stopped (`helper_alive`), their claims removed so that this process claims
    them. Returns once every batch is done, or as soon as some are taken back (the others still claimed: the caller
    waits for them again after speaking those); says every few minutes what it waits for."""
    out: dict[int, dict[str, Any]] = {}
    back: list[int] = []
    waiting, said = list(batches), time.monotonic()
    while waiting:
        alive: dict[str, bool] = {}                 # each holder's heartbeat read once a poll
        for k in list(waiting):
            if batch_record_path(directory, k).exists():
                out[k] = batch_record(directory, k, windows, places[k], stage)
                waiting.remove(k)
                continue
            holder = claim_path(directory, k).read_text(encoding="utf-8")
            if holder not in alive:
                alive[holder] = helper_alive(directory.parent, holder)
            if not alive[holder]:
                claim_path(directory, k).unlink()
                back.append(k)
                waiting.remove(k)
        if back or not waiting:
            break
        if time.monotonic() - said > 300:
            holders = sorted({claim_path(directory, k).read_text(encoding="utf-8") for k in waiting})
            print(f"waiting for {len(waiting)} batches of {', '.join(holders)}", flush=True)
            said = time.monotonic()
        time.sleep(ELSEWHERE_POLL_S)
    if back:
        print(f"batches {sorted(back)}: their helper's heartbeat stopped; spoken here", flush=True)
    if out:                                         # as D185's line of the batches read back: who spoke them
        spoken_by = sorted({(held["launch"]["commit"], held["device"]) for held in (
            json.loads(batch_record_path(directory, k).read_text(encoding="utf-8")) for k in out)})
        print(f"{len(out)} batches of helpers read, spoken at {spoken_by}", flush=True)
    return out, back


def batch_device(k: int, cpu_batches: int, cpu_period: int, speak: str) -> str:
    """The kind of device that draws the instructions of batch ``k`` of a round: of every ``cpu_period`` batches by
    index, the first ``cpu_batches`` on the CPU, the others on the speak device's kind ``speak``. It is a rule of the
    batch's place, so a round is the same whatever the workers' timing."""
    return "cpu" if k % cpu_period < cpu_batches else speak


#: The kind that `batch_kinds` gives a batch of the speak device when asked for a kind of rule only (``speak``): the
#: rule's split, whatever the device (`measured_kind`).
SPEAK = "speak"


def measured_kind(device: str, cpu_batches: int) -> str:
    """The kind of the batches a worker on ``device`` measures (`speaker_workers.measured_batches`): "cpu" for a CPU
    worker beside a rule that gives the CPU batches (a rule refused on a CPU speak device, so its CPU workers speak
    only those), `SPEAK` for every other worker."""
    return "cpu" if device == "cpu" and cpu_batches > 0 else SPEAK


def batch_kinds(windows: Sequence[Window], places: Sequence[Sequence[int]], cpu_batches: int, cpu_period: int,
                gpu_squares: int, speak: str) -> list[str]:
    """The kind of device of each batch of a round (``places``): `batch_device`'s, but a batch whose `window_squares`
    reach ``gpu_squares`` (above 0) on the speak device's kind ``speak``; a rule of the batch's
    windows and place, so a round is the same whatever the workers' timing."""
    return [speak if gpu_squares and window_squares(windows, batch) >= gpu_squares
            else batch_device(k, cpu_batches, cpu_period, speak) for k, batch in enumerate(places)]


def spoken_batch(stage: Stage, model: Prior, context: Context, windows: Sequence[Window], places: Sequence[int],
                 settings: Settings, round_: int, directory: Path, k: int, launch: Mapping[str, Any]
                 ) -> dict[str, Any] | Elsewhere:
    """Batch ``k`` spoken by ``stage``'s `Stage.speak_batch` (its files written), then its record ``record_<k>.json``
    (the last file: the batch is done): the batch's own record (`Stage.speak_batch`'s), its windows (`Stage.record`),
    the launch that spoke it (``launch``: its time and commit, information), the kind of device it was spoken on and
    the runs flown in one loop and the rows of copies flown in one loop (`Context.draws_together`,
    `Context.copy_rows`, information). Under shared speaking (`Context.speaking_holder`) the batch is claimed first
    (`claimed`), and one another holder claimed is not spoken (`Elsewhere`)."""
    if context.speaking_holder is not None:
        holder = claimed(directory, k, context.speaking_holder)
        if holder != context.speaking_holder:
            return Elsewhere(holder)
    part = stage.speak_batch(model, context, windows, places, settings, round_, directory, k)
    write_json_atomic(batch_record_path(directory, k), {
        "batch": k, "record": part, "windows": [stage.record(windows[p]) for p in places], "launch": dict(launch),
        "device": context.device.type,
        "draws_together": context.draws_together, "copy_rows": context.copy_rows})
    return part


def done_batches(directory: Path, windows: Sequence[Window], places: Sequence[Sequence[int]], stage: Stage
                 ) -> dict[int, dict[str, Any]]:
    """The batches of a round left half done that are done (their records, ``record_<k>.json``), by batch: their own
    records. Refused by name: a record of another draw of the round (its windows not the batch's) or of a batch the
    round has not. A done batch is kept whatever device drew it (its record holds the device): the launch's rule
    (`batch_device`) and its workers place only the batches not done, so a change of the workers does not stop a resume
    in the middle of a round. Files under a temporary name are removed (never read)."""
    for path in directory.glob("*.tmp"):
        path.unlink()
    out = {}
    for path in sorted(directory.glob("record_*.json")):
        k = json.loads(path.read_text(encoding="utf-8"))["batch"]
        if path != batch_record_path(directory, k) or not 0 <= k < len(places):
            raise SystemExit(f"{path}: a record of a batch this round has not (it has {len(places)})")
        out[k] = batch_record(directory, k, windows, places[k], stage)
    return out


def launch_of() -> dict[str, Any]:
    """This launch's time and commit, as the records of the batches it draws hold them (information only: no check
    compares them)."""
    git = git_state()
    return {"utc": utc_now(), "commit": git["head"], "dirty": git["dirty"]}


def require_stage(speakers: Speakers | None, stage: Stage) -> None:
    """Speakers run one stage's parts (`Speakers`): refused by name for another stage's speaking or reading."""
    if speakers is not None and speakers.stage is not stage:
        raise ValueError("the speaking workers run another stage's parts than the one given (Speakers(..., stage=))")


#: In a container ``nvidia-smi`` lists the host's PIDs, never this process's: there a process's GPU memory is its
#: allocator's reserve plus this CUDA context, MiB, measured on that machine (an approximation, given explicitly).
CUDA_CONTEXT_ENV = "AEROVIZ_CUDA_CONTEXT_MIB"


def gpu_used() -> int:
    """This process's GPU memory by ``nvidia-smi``, bytes; in a container (this PID not listed) the allocator's reserve
    plus ``AEROVIZ_CUDA_CONTEXT_MIB`` (`CUDA_CONTEXT_ENV`), refused by name without it."""
    listed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True).stdout
    mine = [int(used) for pid, used in (line.split(",") for line in listed.splitlines()) if int(pid) == os.getpid()]
    if not mine and CUDA_CONTEXT_ENV in os.environ:
        return torch.cuda.memory_reserved() + int(os.environ[CUDA_CONTEXT_ENV]) * (1 << 20)
    if len(mine) != 1:
        raise RuntimeError(f"nvidia-smi lists process {os.getpid()} {len(mine)} times (in a container, where it lists "
                           f"the host's PIDs: set {CUDA_CONTEXT_ENV} to the CUDA context measured there)")
    return mine[0] * (1 << 20)
