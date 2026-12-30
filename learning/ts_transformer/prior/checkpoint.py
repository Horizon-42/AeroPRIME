"""The prior's checkpoint: a format with its own name, and the identity of the instruction artefact it was trained on.

The identity is the spec sha, the day split, the candidate table, Δ, the sha256 of the instruction-sequence and signal
files and the selection of the instruction sequences; `prior.source.artefact_identity` builds it, and the checkpoint
keeps it as written. A checkpoint opens only on the same meaning of the words and the inputs and the same day split
(`prior.source.opened_entries`): a prior of another meaning or split is refused by what differs, never read with a
guess (no compatibility). The other entries describe the data and are not compared. The run (its airports and its
held-out airport, `runs.Run`) and the training configuration are recorded beside it.

`open_prior` opens a prior run as every runner of the prior does: its record, its checkpoint for the artefact's
identity and its procedure masks on today's procedure data. It reads no instruction sequence, no outcome and no mark.
A held-out airport's test artefact (`labeller.artefact.held_out_airport`) holds an airport the prior never read, with
its own candidate table: the prior reads an airport only through its candidates (no airport embedding), so it flies
there as designed. The checkpoint and the procedure masks are then checked against the artefact's SOURCE (the
development artefact the prior was trained on, `labeller.artefact.opened_from`), and the prior flies on the held-out
artefact's own candidates; the held-out airport must not be one of the source's.
Only the val readers count a selection again: val's, after the claim of the val read (`source.require_selection_of`);
a reader of train or select reads today's selection, not checked against the stored counts. A readout shows the
identity as `readable_identity` gives it: no val count.

Design: prior.md §7, §8 (D63, D75, D106, D111, D119, D128, D204, D206, D209); outline.md §2 (D21, D85).
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import IO, Any, Mapping, NamedTuple

import torch

from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from vocabulary.airport import AirportGeometry
from labeller.artefact import READ_SPLITS, held_out_airport, load_candidates, opened_from
from io_utils import file_sha256, utc_now, write_json_atomic
from ts_transformer.prior.model import Prior, PriorConfig
from vocabulary.masks.procedure import PROCEDURE_MASKS, opens_under_today
from labeller.procedure import procedure_digests
from ts_transformer.prior.source import opened_entries, opening_identity
from ts_transformer.repo_layout import repo_relative
from data_roots import repo_path

#: The prior's checkpoint format: four columns (primitives: runway, heading, altitude, speed; no angle column, v12,
#: notes/two_tier4_offset_stage_b_handover.zh.md §2.5), no airport or row-position embedding, RoPE on seconds,
#: candidate tokens of any number; the identity holds the selection of the instruction sequences
#: (`prior.selection.selection_record`), which leaves out the flights with a faulty observed track and counts them
#: apart; the offset right of a final's centreline goes in on the glidepath's scale (`inputs.PATH_OFFSET_SCALE_M`); a
#: candidate vector has no landings; every column after the runway says a class and its position in the class's band
#: (a position head of `PriorConfig.position_mixture` distributions after each such class, the positions in force an
#: input); v14: the altitude classes doubled (continue, then level; `Words`, THE TWO WAYS) and every position head with
#: its logit of "a new position is said"; v16 (the user 2026-12-08): each position head a mixture of truncated Gaussians
#: with a least spread (`model.PositionOutput`), not of Kumaraswamy distributions. A checkpoint of another format is not
#: opened.
CHECKPOINT_SCHEMA = "ts-prior-checkpoint-v16"


class Checkpoint(NamedTuple):
    model: Prior
    identity: dict[str, Any]
    run: dict[str, Any]
    train_config: dict[str, Any]


def save_checkpoint(path: Path, model: Prior, state: Mapping[str, torch.Tensor], *, identity: Mapping[str, Any],
                    run: Mapping[str, Any], train_config: Mapping[str, Any]) -> None:
    """Write ``state`` (the weights kept, of ``model``'s shape) to a new file ``path``; never over an existing one."""
    if any(layer.added is not None for layer in model.layers):
        raise ValueError("a prior with added modules is not a prior checkpoint")
    records = {"identity": identity, "run": run, "train_config": train_config}
    for name, record in records.items():
        # plain JSON values only: what `load_checkpoint` opens with ``weights_only`` and compares as it was written
        if json.loads(json.dumps(record)) != dict(record):
            raise ValueError(f"the {name} is not plain JSON values (lists, not tuples): {record}")
    with open(path, "xb") as file:              # never over an existing file
        torch.save({"schema": CHECKPOINT_SCHEMA, "model_config": model.config.to_dict(),
                    "state": {name: value.detach().cpu() for name, value in state.items()},
                    **{name: dict(record) for name, record in records.items()}}, file)


def load_checkpoint(path: Path, identity: Mapping[str, Any]) -> Checkpoint:
    """The prior at ``path`` on the CPU, in eval mode — refused unless it is a `CHECKPOINT_SCHEMA` checkpoint whose
    stored identity has the `source.opened_entries` of ``identity`` (an `artefact_identity` or an `opening_identity`):
    the other entries describe the data and are not compared."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError(f"{path} is a {payload['schema']!r} checkpoint, not {CHECKPOINT_SCHEMA!r}")
    stored, given = opened_entries(payload["identity"]), opened_entries(identity)
    if stored != given:
        differ = sorted(key for key in stored if stored[key] != given[key])
        raise ValueError(f"{path} was trained on another artefact: {differ} differ")
    model = Prior(PriorConfig.from_dict(payload["model_config"]))
    model.load_state_dict(payload["state"], strict=True)
    return Checkpoint(model.eval(), payload["identity"], payload["run"], payload["train_config"])


#: The file whose writing spends a claim of the val read: each val reader's last file (`prior_validation`,
#: `prior_free_generation`).
CLAIM_SPENT_BY = "readout.json"


def validation_claim(prior_dir: Path, reader: str) -> str | None:
    """The output a reader of the validation days (`claim_validation_read`) claimed for the prior's run, named relative
    to the repository (`repo_layout.repo_relative`; absolute outside it), None when nothing was claimed."""
    path = prior_dir / f"val_read_{reader}.json"
    return json.loads(path.read_text(encoding="utf-8"))["out"] if path.exists() else None


def lock_val_read(prior_dir: Path, reader: str) -> IO[str]:
    """The exclusive lock of ``reader``'s val read of the prior's run: a reader of val takes it before it looks
    at its output and keeps it to its end (the open lock is returned); a second run while it is held is refused by
    name. The kernel lets it go when the process ends, however it ends."""
    lock = open(prior_dir / f".val_read_{reader}.lock", "w", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError(f"{prior_dir}: another run holds the claim of {reader}'s val read; one run at a time "
                         f"(D128)") from None
    return lock


def claim_validation_read(prior_dir: Path, reader: str, out: Path, options: Mapping[str, Any]) -> None:
    """The validation days are read once for each stage: a reader of them (``reader``, a runner's name), holding
    the read's lock (`lock_val_read`), claims the prior's run's val read (``val_read_<reader>.json``) before it reads
    them, naming its output and its ``options`` — what decides the read. The claim file is written whole (a
    temporary file linked to its name). The read is spent when the reader has written its readout: its
    `CLAIM_SPENT_BY` in the output, and the claim marked spent (`spend_validation_claim`) — so an output moved away
    later opens nothing; a readout found written under a claim not marked spent (a kill between the two) is marked
    spent here (`settle_written_claim`), then refused. A claim not spent (a run that stopped before it wrote) may be run
    again to the same output with the same options, and only so (the rerun is the same read); any other read is
    refused by name. The output is named relative to the repository (`repo_relative`): the same name from any checkout,
    also once the worktree the readout ran in is gone."""
    options = json.loads(json.dumps(dict(options)))
    path = prior_dir / f"val_read_{reader}.json"
    written = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    written.write_text(json.dumps({"reader": reader, "out": repo_relative(out), "options": options, "utc": utc_now()}),
                       encoding="utf-8")
    try:
        os.link(written, path)                     # whole, or not at all
        return
    except FileExistsError:
        record = json.loads(path.read_text(encoding="utf-8"))
    finally:
        written.unlink()
    if record["out"] != repo_relative(out):
        raise ValueError(f"{prior_dir}: its validation days were claimed by {reader} for {record['out']} ({path.name}); "
                         f"a claim is run again only to its own output (D85, D119)")
    settle_written_claim(prior_dir, reader, out)                # killed between the readout and the mark
    if "spent_utc" in json.loads(path.read_text(encoding="utf-8")):
        raise ValueError(f"{prior_dir}: its validation days were read by {reader} already ({record['out']}); they are "
                         f"read once (D85)")
    if "options" not in record:
        raise ValueError(f"{prior_dir}: the claim of {reader} for {record['out']} records no options (written before "
                         f"D128): its rerun is not the same read by the code; the user decides on the claim file")
    if record["options"] != options:
        differ = sorted(k for k in set(record["options"]) | set(options) if record["options"].get(k) != options.get(k))
        raise ValueError(f"{prior_dir}: the claim of {reader} for {record['out']} was made with other {differ} "
                         f"({ {k: record['options'].get(k) for k in differ} }); a rerun is the same read (D128)")


def settle_written_claim(prior_dir: Path, reader: str, out: Path) -> None:
    """A claim of ``out`` not marked spent whose readout (`CLAIM_SPENT_BY`) is written there (a kill between the two)
    is marked spent: a reader does so, under the read's lock, before it refuses the output, and the campaign
    for its done val steps."""
    path = prior_dir / f"val_read_{reader}.json"
    if not path.exists() or not (out / CLAIM_SPENT_BY).exists():
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["out"] == repo_relative(out) and "spent_utc" not in record:
        spend_validation_claim(prior_dir, reader, out)


def spend_validation_claim(prior_dir: Path, reader: str, out: Path) -> None:
    """Mark the reader's claim spent, once its readout (`CLAIM_SPENT_BY`) is written in ``out``, the output it
    names."""
    path = prior_dir / f"val_read_{reader}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["out"] != repo_relative(out) or not (out / CLAIM_SPENT_BY).exists():
        raise ValueError(f"{prior_dir}: the claim of {reader} names {record['out']}; {out} holds no {CLAIM_SPENT_BY}")
    write_json_atomic(path, {**record, "spent_utc": utc_now()})


class ValRead(NamedTuple):
    """One reader's read of a split into a new output (`open_val_read`): on val, the read's lock (held while the object
    lives, so the reader keeps it to its end), its claim (`claim`) and its spent mark (`spend`); on another split no
    lock and no mark (the reader claims on val only)."""

    prior_dir: Path
    reader: str
    out: Path
    split: str
    lock: IO[str] | None

    def claim(self, options: Mapping[str, Any]) -> None:
        """Before the val days are read (the reader calls it on val only): the claim with what decides the read
        (`claim_validation_read`)."""
        claim_validation_read(self.prior_dir, self.reader, self.out, options)

    def spend(self) -> None:
        """Once the readout (`CLAIM_SPENT_BY`) is written in the output: the read is spent."""
        if self.split == "val":
            spend_validation_claim(self.prior_dir, self.reader, self.out)


def open_val_read(prior_dir: Path, reader: str, out: Path, split: str) -> ValRead:
    """The one guard of a readout of ``split`` into the new output ``out`` (val is read once for each stage), run before
    the output is looked at: on val, the read's lock (`lock_val_read`), and a readout written under a claim not marked
    spent marked spent (`settle_written_claim`, a kill between the two); then an existing output refused by name — a run
    that stopped before its readout (moved aside first) or a written readout (never read twice). The reader calls
    `ValRead.claim` before it reads the val days and `ValRead.spend` once it has written."""
    lock = lock_val_read(prior_dir, reader) if split == "val" else None
    if out.exists() and split == "val":
        settle_written_claim(prior_dir, reader, out)
    if out.exists() and not (out / CLAIM_SPENT_BY).exists():
        raise ValueError(f"{out} exists without its {CLAIM_SPENT_BY}: a run that stopped; move it aside "
                         f"({out.name}.aborted-<UTC>, outline E8) and run again to the same output")
    if out.exists():
        raise ValueError(f"{out} exists; a readout is never overwritten (D85)")
    return ValRead(prior_dir, reader, out, split, lock)


def holds_written_claim(prior_dir: Path, reader: str, out: Path) -> bool:
    """Whether the prior's run holds a claim by ``reader`` naming ``out`` with its readout written there
    (`written_claim`; a claim written before claims recorded their options is read for its output alone)."""
    return written_claim(prior_dir, reader) == repo_relative(out)


def written_claim(prior_dir: Path, reader: str) -> str | None:
    """The output a reader's claim names once its readout is written there (`CLAIM_SPENT_BY`); None before (no
    claim, or a read that stopped before it wrote)."""
    claimed = validation_claim(prior_dir, reader)
    if claimed is None:
        return None
    where = repo_path(claimed)
    return claimed if (where / CLAIM_SPENT_BY).exists() else None


def readable_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """``identity`` as a readout shows it (no val count before the val read): the selection's counts of the read splits
    (`READ_SPLITS`) alone."""
    counts = {split: cells for split, cells in identity["selection"]["counts"].items() if split in READ_SPLITS}
    return {**identity, "selection": {**identity["selection"], "counts": counts}}


class OpenedPrior(NamedTuple):
    """A prior run as `open_prior` opens it."""

    directory: Path
    config: dict[str, Any]                    # the run's ``config.json``
    checkpoint: Checkpoint
    geometries: dict[str, AirportGeometry]    # the artefact's candidates, by airport
    interval_s: float
    selection: str                            # the run's selection rule


def run_config(prior_dir: Path) -> dict[str, Any]:
    """A prior run's record, its ``config.json``."""
    return json.loads((prior_dir / "config.json").read_text(encoding="utf-8"))


def trained_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """A prior run's settings as its record ``config`` (`run_config`) holds them: the model's size (``model_config``),
    its training (``train_config``) and its count of parameters. A Training set carries them for the Training view's
    comparison of the models (frontend AV64)."""
    return {"model": config["model_config"], "training": config["train_config"], "parameters": config["parameters"]}


def open_prior(prior_dir: Path, instructions: Path, *, procedure_root: Path = DEFAULT_PROCEDURE_ROOT) -> OpenedPrior:
    """A prior run (``prior_train``'s directory) on the artefact ``instructions`` (module docstring): refused unless its
    record is a `CHECKPOINT_SCHEMA` run, its checkpoint opens on the artefact's `opening_identity` at its Δ and
    selection (no sentence read), and its procedure masks open under today's (`opens_under_today`: `PROCEDURE_MASKS` or
    an earlier set the user let open under it) on today's procedure data. On a held-out airport's test artefact, both
    are checked against its source and the prior flies on the held-out artefact's candidates (module docstring)."""
    config = run_config(prior_dir)
    if config["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError(f"{prior_dir}: a {config['schema']!r} prior, not {CHECKPOINT_SCHEMA!r}")
    interval_s = float(config["identity"]["row_interval_s"])
    selection = config["identity"]["selection"]["rule"]
    held_out = held_out_airport(instructions)
    trained_on = instructions if held_out is None else opened_from(instructions)
    trained_geometries = load_candidates(trained_on)
    if held_out is not None and held_out in trained_geometries:
        raise ValueError(f"{instructions}: the held-out airport {held_out} is an airport of its source {trained_on}")
    checkpoint = load_checkpoint(prior_dir / "checkpoint.pt", opening_identity(trained_on, interval_s, selection))
    masks = json.loads((prior_dir / "procedure_masks.json").read_text(encoding="utf-8"))
    if (set(masks) != {"set", "checkpoint_sha256", "procedure_data"} or not opens_under_today(masks["set"])
            or masks["checkpoint_sha256"] != file_sha256(prior_dir / "checkpoint.pt")
            or masks["procedure_data"] != procedure_digests(trained_geometries, root=procedure_root)):
        raise ValueError(f"{prior_dir}: the prior's procedure masks do not open under {PROCEDURE_MASKS} on today's "
                         f"procedure data (§8 item 2)")
    return OpenedPrior(prior_dir, config, checkpoint, load_candidates(instructions), interval_s, selection)
