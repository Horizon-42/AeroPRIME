"""The drawing of a round's batches (step 3 of a round in `campaign_train`): the prior draws the instructions of a batch
(`speak_batch`, stage C's), the batch's files and record are written, a rule gives the device of each batch, and a
resumed round reads back the batches that a stopped launch has done.

ROLLOUTS (the user, 2026-11-23: "以后默认保留最新一轮的rollout数据（可以在新一轮开始的时候清空）"). Each batch of stage C
and D writes ``rollouts_<k>.pt`` beside its groups (`save_rollouts`): every commanded aircraft's end in every run flown
— its window's place in the round, the run, its states on the 2 s rows, its words and their probabilities, its outcome,
loss and crossing — plain values and numpy arrays, no class of this code. The windows of the places are the batch's
record's (``record_<k>.json``, ``windows``). A round's rollouts are kept until the next round starts
(`round_loop.run_campaign` clears them, `clear_rollouts`): the newest round's are on disk. Their size, estimated from
the select windows of a stage C departures campaign (11-23, draw 0: 170 state rows and 81 word rows an aircraft on
average, 8 bytes a value): about 15 KB an aircraft's run, so about 0.5 GB a stage C round (4,000 windows × 8 runs) and
about 0.55 GB a stage D round of D324's size (1,980 windows, ~36,000 aircraft's runs); a batch holds its runs' ends in
memory until it returns (512 runs of a stage C batch of 64 windows: ~8 MB).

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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.campaign.round_draw import window_squares
from ts_transformer.campaign.round_pass import group_scale
from ts_transformer.campaign.round_settings import ROWS, Context, Settings
from ts_transformer.campaign.grpo_round import HEATED, Run, sampled_round, stage_c_rules
from ts_transformer.post.branches import TERM_VALUES, EasyWindows, Group, gives_samples, row_shortfall, tied_record
from io_utils import utc_now, write_json_atomic
from traffic_windows.scene import Window
from ts_transformer.prior.model import Prior
from ts_transformer.repo_layout import git_state
from vocabulary.masks.separation import TIERS

if TYPE_CHECKING:
    from ts_transformer.campaign.round_loop import Stage
    from ts_transformer.campaign.speaker_workers import Speakers


# ---- the speaking
def forced_flights(settings: Any, round_: int, batch: Sequence[Window]) -> frozenset[int]:
    """The commanded flights of ``batch`` (places in the split's signals) drawn for the forced go-around in round
    ``round_`` (`vocabulary.masks.forced`; stage C's `Settings` or stage D's `MultiSettings`): none without the
    setting."""
    forced = settings.forced_go_around
    if forced is None:
        return frozenset()
    return frozenset(i for w in batch for i, record in zip(w.signal_indices, w.commanded_all)
                     if forced.drawn(round_, record.key))


def forced_record(forced: frozenset[int], first: Sequence[Any]) -> dict[str, int]:
    """A batch's record of the forced go-around: the commanded aircraft drawn, and the rows forced and those where it
    was due but not permitted of the runs ``first`` (`WindowResult`s: run 0's under rule 103; every run's under rule
    105, whose run 0 is never forced); counts alone, which a round's record sums (`round_loop.speak_round`)."""
    return {"drawn": len(forced), "forced_rows": sum(r.forced_go_around_rows[0] for r in first),
            "not_permitted_rows": sum(r.forced_go_around_rows[1] for r in first)}


def tied_read(settings: Settings) -> bool:
    """Whether a stage C batch records the outcome push and the tied terms' sums (`speak_batch`): with a
    ``shortfall_margin`` or a ``waste_weight``; without either, the record of every campaign before them."""
    return bool(settings.shortfall_margin or settings.waste_weight)


def speak_batch(model: Prior, context: Context, windows: Sequence[Window], places: Sequence[int], settings: Settings,
                round_: int, directory: Path, k: int) -> dict[str, Any]:
    """Batch ``k`` of a round (the windows at ``places``): its runs (`sampled_round`, standard GRPO), the groups that
    give the pass samples (`post.branches.gives_samples`: the informative ones and, with a shortfall or waste weight,
    those of equal rewards whose margin shortfalls or spacing wastes differ) written to ``groups_<k>.pt``, its rollouts
    to ``rollouts_<k>.pt`` (`save_rollouts`), and its record (the
    counts of its groups, run 0's ends and the outcomes over all runs; where `tied_read`, the outcome push and the
    sums of the waste's groups, and with a ``shortfall_margin`` the shortfall's, at weight 0 too, as stage D's
    records: the numbers that measure a term's weight; and every tied term's record by kind of group,
    `post.branches.tied_record`: the shortfall's counted only with a ``shortfall_margin``). With the shortfall credit
    `ROWS` (D325), the groups written are those with an advantage on some row (`post.branches.row_shortfall`), and the
    record adds ``shortfall_rows`` (`rows_record`). With ``failed_extra_draws`` (D290) a window failed in every run
    (with ``failed_extra_landed`` k: one whose commanded aircraft landed in at most k runs) is drawn that many times
    more at ``failed_extra_temperature`` on the columns ``failed_extra_heated``, the added runs in its group, and the
    record adds their counts
    (`SampledRound.extra_record`)."""
    batch = [windows[p] for p in places]
    setting = settings.forced_go_around
    mixed = setting is not None and setting.mixed            # rule 105: the last runs of a group forced, weighed
    forced = forced_flights(settings, round_, batch)
    common = dict(split="train",
                  rules=stage_c_rules(settings.seed, round_),
                  loop_options={"attention": settings.front_attention, "shortfall_margin": settings.shortfall_margin,
                                "forced_go_around": forced,
                                **({"forced_weight": setting.weight} if mixed and forced else {})})
    data = (model, context.start_loop("train", batch), batch, places, context.loop_inputs("train"))
    found = sampled_round(*data, draws=settings.continuations, waste_margin=settings.waste_margin,
                          waste_reference=settings.waste_reference, waste_cap=settings.waste_cap,
                          forced_runs=setting.forced_runs(settings.continuations) if mixed else None,
                          failed_extra_draws=settings.failed_extra_draws,
                          failed_extra_temperature=settings.failed_extra_temperature,
                          failed_extra_heated=HEATED[settings.failed_extra_heated],
                          failed_extra_landed=settings.failed_extra_landed,
                          shortfall_scale=settings.shortfall_scale,
                          **common)
    informative = [g for g in found.groups if g.informative]
    wasted = ({id(g): a for g in found.groups if (a := g.waste_advantages(1.0)) is not None}
              if tied_read(settings) else {})                     # each tied group's wastes less its mean, negated
    save_batch_file(written_groups(found.groups, settings, 0.0, settings.easy), directory / f"groups_{k}.pt")
    save_rollouts(found.runs, directory, k)
    return {"groups": len(found.groups), "informative_groups": len(informative),
            "spoken_again": len(found.spoken_again), "differed": list(found.differed),
            "reward_sum": sum(r.reward for r in found.first), "faulty_steps": sum(r.faulty_steps for r in found.first),
            "losses_reading_fault": sum(r.loss_reads_fault for r in found.first),
            "outcomes": dict(Counter(r.outcome for r in found.first)), "draw_outcomes": found.draw_outcomes,
            **({"outcome_push": outcome_push(informative, settings.group_weight)} if tied_read(settings) else {}),
            **shortfall_record(found.groups, settings),
            **({"waste_groups": len(wasted), "waste_sentences": sum(len(a) for a in wasted.values()),
                "waste_deviation": float(sum(np.abs(a).sum() for a in wasted.values()))}
               if tied_read(settings) else {}),
            "tied_terms": tied_record(found.groups, tuple(TERM_VALUES)),
            **({"speed_mask_rows": sum(r.speed_mask_rows for r in found.first),         # where the mask acted,
                "separation_tier_rows": [sum(r.separation_tier_rows[i] for r in found.first)    # by tier, fallback
                                         for i in range(len(TIERS))],
                "final_go_around_rows": [sum(r.final_go_around_rows[i] for r in found.first)  # forced,
                                         for i in range(2)]}                               # not permitted
               if settings.masks.separation is not None else {}),
            **({"forced_go_around": forced_record(forced, [r.result for r in found.runs] if mixed else found.first)}
               if settings.forced_go_around is not None else {}),
            **(found.extra_record() if settings.failed_extra_draws else {})}


def written_groups(groups: Sequence[Group], settings: Any, reversal_weight: float,
                   easy: EasyWindows | None = None) -> list[Group]:
    """The groups a batch writes for the pass, the same rule in stages C and D (``settings``: `Settings` or
    `MultiSettings`; ``reversal_weight`` stage D's, stage C has none): those that give samples
    (`post.branches.gives_samples`) under the campaign's tied weights and its shortfall credit; with ``easy`` (stage C's
    `Settings.easy`) every easy window's too."""
    return [g for g in groups if gives_samples(g, reversal_weight, settings.waste_weight, settings.shortfall_weight,
                                               settings.shortfall_credit == ROWS, easy)]


def outcome_push(informative: Sequence[Group], group_weight: str) -> float:
    """The outcome's push of a batch's groups whose rewards differ: each sentence's |advantage| times its group's weight
    (`round_pass.group_scale` under ``group_weight``), summed — what a tied term's weight is measured against."""
    return float(sum(np.abs(g.advantages()).sum() * group_scale(g, group_weight) for g in informative))


def shortfall_record(groups: Sequence[Group], settings: Any) -> dict[str, Any]:
    """A batch's record of the margin shortfall, the same in stages C and D (``settings``: `Settings` or
    `MultiSettings`), in the campaign's unit (`Settings.shortfall_scale`): with a ``shortfall_margin`` the tied term's
    groups, sentences and deviation (at weight 0 too: what the weight's measure reads); with the credit `ROWS`, also
    ``shortfall_rows`` (`rows_record`). Empty without a ``shortfall_margin``."""
    if not settings.shortfall_margin:
        return {}
    short = {id(g): a for g in groups if (a := g.shortfall_advantages(1.0)) is not None}
    out: dict[str, Any] = {"shortfall_groups": len(short), "shortfall_sentences": sum(len(a) for a in short.values()),
                           "shortfall_deviation": float(sum(np.abs(a).sum() for a in short.values()))}
    if settings.shortfall_credit == ROWS:
        out["shortfall_rows"] = rows_record(groups, {id(g): row_shortfall(g, settings.shortfall_weight)
                                                     for g in groups})
    return out


def rows_record(groups: Sequence[Group], rowed: Mapping[int, Any]) -> dict[str, float]:
    """A batch's record of the margin shortfall row by row (D325; ``rowed``: each group's `post.branches.RowShortfall`
    by its id), what its weight's measure reads (λ_m = ρ · ``outcome_push`` / ``deviation``, both over the same rows):
    the groups with a counted row, the rows counted, the deviation Σ|G_r − Ḡ_r| over them, the outcome push over them
    (each row's |outcome advantage| of a group whose rewards differ, the group weight `EQUAL`), and the rows and groups
    cut and the sum cut off (0 at weight 0)."""
    out = {"groups": 0.0, "rows": 0.0, "deviation": 0.0, "outcome_push": 0.0, "cut_rows": 0.0, "cut_groups": 0.0,
           "cut_sum": 0.0}
    for g in groups:
        r = rowed[id(g)]
        out["groups"] += r.rows > 0
        out["rows"] += r.rows
        out["deviation"] += r.deviation
        out["cut_rows"] += r.cut_rows
        out["cut_groups"] += r.cut_rows > 0
        out["cut_sum"] += r.cut_sum
        if g.informative:
            out["outcome_push"] += float(np.abs(g.advantages()) @ np.array(r.counted, dtype=np.float64))
    return out


def rollouts_path(directory: Path, k: int) -> Path:
    """Batch ``k``'s rollouts (module docstring)."""
    return directory / f"rollouts_{k}.pt"


def save_rollouts(runs: Sequence[Run], directory: Path, k: int) -> None:
    """Batch ``k``'s rollouts (module docstring) written as `save_batch_file` writes a batch's file: one dict per `Run`,
    in the order flown. Read with ``torch.load(path, weights_only=False)``."""
    save_batch_file([{"place": r.place, "run": r.run, "member": r.member, "key": r.key,
                      "flight": r.result.index, "kind": r.result.kind, "outcome": r.result.outcome,
                      "reward": r.result.reward, "go_arounds": r.result.go_arounds, "given": r.result.given,
                      "loss": None if r.result.loss is None else asdict(r.result.loss),
                      "loss_step": r.result.loss_step, "other": r.result.other,
                      "crossing": None if r.result.crossing is None else dict(r.result.crossing),
                      "states": r.result.states, "words": r.result.words,
                      "word_probability": r.result.word_probability,
                      "reversals": r.result.turns.heading_reversals,
                      "waste_s": r.waste_s, "shortfall": r.result.shortfall,
                      "shortfall_rows": r.result.shortfall_rows} for r in runs],
                     rollouts_path(directory, k))


def clear_rollouts(directory: Path) -> None:
    """A round's rollouts removed (module docstring: when the next round starts)."""
    for path in directory.glob("rollouts_*.pt"):
        path.unlink()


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
