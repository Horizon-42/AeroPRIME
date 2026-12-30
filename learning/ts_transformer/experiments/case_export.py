"""The case library's export: each case flown again exactly — its campaign's model, its window, its random numbers — and
written as a Training set of stage C of one window, for the frontend's Training view (the user, 2026-11-22: "建一个案例库
导出 后面可追加案例"; "training 最好是增量导出").

THE LIBRARY (`LIBRARY`, ``ts-case-library-v1``): ``cases``, each case with

- ``id`` (its set is ``case_<id>``), ``title`` and ``why`` (English: the view shows them), ``found`` (the date), and
  ``notes`` (documents that read it);
- ``campaign`` (a stage C campaign's directory), ``model`` (``start`` or a round whose checkpoint the campaign holds)
  and ``masks`` (null: the campaign's contract; else the contract the model speaks under);
- ``numbers``: ``{"from": "train", "round": r, "place": p, "draw": d}`` — run d of window p of round r's training draw
  (`branches.landed_numbers` under the campaign's seed; round r's runs are spoken by round r − 1's model), or
  ``{"from": "select", "place": p, "draw": d}`` — draw d of the selection readout's window p
  (`round_readout.readout_numbers` under the campaign's select seed; draw 0 the readout's, 1, 2, … the ceiling
  readout's);
- ``window``: its ``airport``, ``flight``, ``row0_s`` and ``kind``, refused by name unless they are the window's at that
  place.

and ``elsewhere``: earlier cases another export published (each its ``id``, ``title``, ``where`` and ``notes``), listed
there and never flown here.

INCREMENTAL: the cases named (``--cases``; default every case) whose set the airport's index does not list are flown and
written, one set each; a case whose set is listed is skipped and named (a set is never overwritten). A case added to the
library later adds its one set.

OPENING (the user, 2026-11-27: an export of one window must not open the whole training set, nor its whole airport): a
training case's window is built from its round's record of it (``round.json``'s ``windows`` at its place,
`round_loop.window_of_record`) on the real window of its flight, in a context of that window's flights alone
(`open_context`'s ``held``, `traffic_windows.scene.held_for`: its airport's flights and recorded tracks in the air near
its flight, and the flight its record moves; a question outside the held time is refused by name, so the case flies as
in the whole scene or not at all; a compressed window, which moves flights from any time, is refused), one context a
case; a selection case's window is drawn again among the selection readout's windows, in a context of every airport
(that draw reads them all), the selection cases of one campaign and contract in one context, opened once. The cases are
flown, and their sets written, in the order of their contexts, not of the library.

FLYING: the window alone in the loop (stage C's windows are flown independently: a readout and a training batch give each
window the same flight), its commanded aircraft with the case's numbers, the speaker at the context's readout
temperature (1, the training runs' and the readouts'); a training case with the campaign's front attention, as its round
spoke. Today's code flies the case: the set records its commit, the case its campaign.

WRITES each set ``<root>/<airport>/training/case_<id>/sample.json`` and its entry in ``index_post_v5.json``
(`post.training_files`), its cohort ``{"form": "case", ...}``: the split, the case's id, title, why and numbers, the
library's path and sha256. From a clean tree unless ``--smoke``.

    python learning/run_ts.py case_export [--cases <id> ...]

Design: this docstring; the library's README (`docs/learning/ts_transformer/two_tier/cases/README.zh.md`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ts_transformer.autopilot.closed_loop import open_closed_loop
from ts_transformer.campaign.round_loop import STAGE_C as ROUNDS, inputs_here, settings_of, window_of_record
from ts_transformer.campaign.round_readout import readout_numbers
from ts_transformer.campaign.round_settings import CampaignPaths, open_context
from ts_transformer.campaign.training_procedure import procedure_text, require_procedure, write_procedure
from ts_transformer.campaign.training_sets import runway_hae_minus_msl_m
from ts_transformer.campaign.window_training_export import (
    START, STAGE_C, index_entry, model_training, sample_of, stage_c_flying, window_set,
)
from ts_transformer.post import training_files as files
from ts_transformer.post.branches import landed_numbers
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from ts_transformer.repo_layout import git_state, repo_relative
from traffic_windows.kind_names import INSERTED, INSERTED_SUFFIX
from traffic_windows.scene import Held, held_for
from vocabulary.masks.contracts import CONTRACTS
from labeller import training_files as stage_a_files
from io_utils import file_sha256
from data_roots import PUBLISHED_AIRPORTS_ROOT, repo_path

LIBRARY_SCHEMA = "ts-case-library-v1"
#: The library (tracked: a case is added by an edit of this file).
LIBRARY = Path("docs/learning/ts_transformer/two_tier/cases/cases.json")
#: A case set's cohort form (frontend `TrainingWindowCase`).
CASE_FORM = "case"
TRAIN, SELECT = "train", "select"


@dataclass(frozen=True)
class Case:
    """One case of the library (module docstring)."""

    id: str
    title: str
    why: str
    campaign: Path
    model: str | int
    masks: str | None
    numbers: Mapping[str, Any]
    window: Mapping[str, Any]

    @property
    def set_id(self) -> str:
        return f"case_{self.id}"

    @property
    def split(self) -> str:
        return self.numbers["from"]


CASE_FIELDS = {"id", "title", "why", "found", "notes", "campaign", "model", "masks", "numbers", "window"}
NUMBERS_FIELDS = {TRAIN: {"from", "round", "place", "draw"}, SELECT: {"from", "place", "draw"}}
WINDOW_FIELDS = {"airport", "flight", "row0_s", "kind"}


def read_library(path: Path) -> list[Case]:
    """The library's cases, each refused by name unless it has exactly its fields (module docstring), its ids unique."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["schema"] != LIBRARY_SCHEMA:
        raise ValueError(f"{path} is a {payload['schema']} file, not {LIBRARY_SCHEMA}")
    cases = []
    for item in payload["cases"]:
        name = item.get("id", "?")
        if set(item) != CASE_FIELDS:
            raise ValueError(f"case {name}: fields {sorted(set(item) ^ CASE_FIELDS)} differ from {sorted(CASE_FIELDS)}")
        numbers, window = item["numbers"], item["window"]
        if numbers.get("from") not in NUMBERS_FIELDS or set(numbers) != NUMBERS_FIELDS[numbers["from"]]:
            raise ValueError(f"case {name}: numbers {numbers} are none of {NUMBERS_FIELDS}")
        if set(window) != WINDOW_FIELDS:
            raise ValueError(f"case {name}: window fields {sorted(window)}, not {sorted(WINDOW_FIELDS)}")
        if item["model"] != START and not isinstance(item["model"], int):
            raise ValueError(f"case {name}: model {item['model']!r} is neither {START!r} nor a round")
        cases.append(Case(id=item["id"], title=item["title"], why=item["why"], campaign=Path(item["campaign"]),
                          model=item["model"], masks=item["masks"], numbers=numbers, window=window))
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: a case id twice in {ids}")
    return cases


def listed_ids(training: Path) -> set[str]:
    """The ids of the sets an airport's stage C index lists (none without an index)."""
    path = training / files.FILES.index_file
    if not path.exists():
        return set()
    return {item["id"] for item in files.FILES.index_sets(json.loads(path.read_text(encoding="utf-8")), path,
                                                          training.parent.name)}


def case_numbers(case: Case, settings: Any) -> np.random.Generator:
    """The case's commanded aircraft's random numbers (module docstring)."""
    n = case.numbers
    if case.split == TRAIN:
        return landed_numbers(settings.seed, n["round"], n["place"], n["draw"])
    return readout_numbers(settings.select_seed, n["place"], n["draw"])


def case_window(case: Case, context: Any, settings: Any, campaign: Path) -> Any:
    """The case's window (module docstring, OPENING): a training case's from its round's record of it at its place, on
    the real window of its flight; a selection case's at its place among the selection readout's windows. Refused by
    name unless it is the window the case names."""
    if case.split == TRAIN:
        record = round_record(case, campaign)
        real = [w for w in context.splits[TRAIN]["windows"]
                if (w.commanded.key, w.row0_s) == (record["flight"], record["row0_s"])]
        if len(real) != 1:
            raise ValueError(f"case {case.id}: {len(real)} real windows of {record['flight']} at {record['row0_s']:g} s")
        window = window_of_record(record, real[0])
    else:
        window = ROUNDS.selection(context, settings, SELECT)[case.numbers["place"]]
    found = {"airport": window.scene.geometry.code, "flight": window.commanded.key, "row0_s": window.row0_s,
             "kind": window.kind}
    if found != dict(case.window):
        raise ValueError(f"case {case.id}: the window at {case.numbers} is {found}, not {dict(case.window)}")
    return window


@dataclass(frozen=True)
class Opened:
    """What the cases of one campaign, contract, split and context fly with (module docstring, OPENING), opened once."""

    campaign: Path
    record: Mapping[str, Any]
    settings: Any
    inputs: Mapping[str, Any]
    paths: CampaignPaths
    params: Any
    opened: Mapping[str, Any]
    words: Any
    context: Any


def opening_key(case: Case) -> tuple[Path, str | None, str, str | None]:
    """The context a case is flown in: its campaign, its contract, its split and, for a training case, the case (its
    context holds its window's flights alone; a selection case's holds every airport)."""
    return case.campaign, case.masks, case.split, case.id if case.split == TRAIN else None


def round_record(case: Case, campaign: Path) -> Mapping[str, Any]:
    """A training case's window as its round recorded it (``round.json``'s ``windows`` at its place)."""
    record = json.loads((campaign / f"round_{case.numbers['round']}" / "round.json").read_text(encoding="utf-8"))
    return record["windows"][case.numbers["place"]]


def held_of(case: Case, campaign: Path, instructions: Path) -> Held:
    """The held scene of a training case (module docstring, OPENING): its flight's, with the flight its record moves
    (window A's inserted flight's source, window D's leader)."""
    record = round_record(case, campaign)
    moved = [key.removesuffix(INSERTED_SUFFIX) if record["kind"] == INSERTED else key for key, _ in record["moved"]]
    return held_for(instructions, TRAIN, record["flight"], moved)


def opened_for(case: Case, device: str) -> Opened:
    """The campaign, settings and context of ``case``'s `opening_key`."""
    campaign = repo_path(case.campaign)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] != STAGE_C.campaign_schema:
        raise ValueError(f"case {case.id}: {campaign} is a {record['schema']} campaign, not stage C's")
    settings = settings_of(record)
    if settings.forced_go_around is not None:
        raise ValueError(f"case {case.id}: the campaign forces go-arounds; a case does not fly them")
    if case.masks is not None:
        if case.masks not in CONTRACTS:
            raise ValueError(f"case {case.id}: masks {case.masks!r} is no contract")
        settings = replace(settings, mask_contract=case.masks)
    inputs = inputs_here(record["inputs"])
    paths = CampaignPaths.of(inputs)
    params, opened, words = open_closed_loop(paths.instructions, paths.executor)
    context = open_context(paths, torch.device(device), masks=settings.masks, variation=settings.executor_variation,
                           recorded_traffic=settings.recorded_traffic,
                           recorded_losses=settings.recorded_losses, formal=False, data=False, splits=(case.split,),
                           held=held_of(case, campaign, paths.instructions) if case.split == TRAIN else None)
    return Opened(campaign, record, settings, inputs, paths, params, opened, words, context)


def built_case(case: Case, at: Opened, git: Mapping[str, Any], smoke: bool, device: str, library: Path
               ) -> tuple[str, dict[str, Any], str, str]:
    """A case flown in its context ``at`` (module docstring): its airport, its index entry, its sample's text and the
    airport's procedure text."""
    campaign, record, settings, inputs, paths, context = at.campaign, at.record, at.settings, at.inputs, at.paths, at.context
    params, opened, words = at.params, at.opened, at.words
    window = case_window(case, context, settings, campaign)
    airport = window.scene.geometry.code
    signals_record = json.loads((paths.instructions / "signals.json").read_text(encoding="utf-8"))
    hae = runway_hae_minus_msl_m(signals_record["runway_ends_from"], context.geometries[airport])
    flying = stage_c_flying(settings.batch_windows, lambda place, member: case_numbers(case, settings))
    if case.split == TRAIN:
        flying = replace(flying, options={"attention": settings.front_attention})
    built = window_set(context, case.split, [window], [case.model],
                       lambda r: STAGE_C.model_of(context, settings, campaign, r), flying, params, hae)
    if not built.kept:
        raise ValueError(f"case {case.id}: today's executor flies the commanded flight otherwise than its stored "
                         f"closed-loop sentence ({[c.to_json() for c in built.changed]})")
    model = {"campaign": repo_relative(campaign), "rounds": [case.model], "rowIntervalS": context.interval_s,
             "mostGoArounds": MOST_GO_AROUNDS, "procedureMasks": settings.mask_contract,
             **model_training(record, paths.prior, {STAGE_C.campaign_schema: STAGE_C})}
    source = {"campaign": repo_relative(campaign), "campaignGit": record["git"], "campaignSmoke": inputs["smoke"],
              "instructions": repo_relative(paths.instructions), "executor": repo_relative(paths.executor),
              "specSha256": words.spec.sha256, "executorSpecSha256": opened["sha256"],
              "git": dict(git), "smoke": smoke, "device": device}
    cohort = {"form": CASE_FORM, "split": case.split, "windows": 1, "case": case.id, "title": case.title,
              "why": case.why, "numbers": dict(case.numbers), "library": repo_relative(library),
              "sha256": file_sha256(library)}
    sample = sample_of(case.set_id, context, airport, hae, source, model, cohort, params.cycle_s, built.flights,
                       built.windows, STAGE_C.campaign_formats)
    entry = index_entry(STAGE_C.stage, case.set_id, case.title, sample)
    return airport, entry, stage_a_files.serialise(sample), procedure_text(context.finals[airport])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--cases", nargs="+", default=None, help="the cases to export: default every case")
    parser.add_argument("--root", type=Path, default=PUBLISHED_AIRPORTS_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    library = repo_path(args.library)
    cases = read_library(library)
    if args.cases is not None:
        unknown = sorted(set(args.cases) - {case.id for case in cases})
        if unknown:
            parser.error(f"--cases: {unknown} are no case of {library}")
        cases = [case for case in cases if case.id in args.cases]
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; a case set is exported from a commit")
    held: tuple[tuple, Opened] | None = None              # one context held at a time
    for case in sorted(cases, key=lambda c: [str(part) for part in opening_key(c)]):     # grouped by context
        training = args.root / case.window["airport"] / "training"
        if case.set_id in listed_ids(training):
            print(f"{case.id}: set {case.set_id} already listed at {case.window['airport']}, skipped", flush=True)
            continue
        if held is None or held[0] != opening_key(case):
            held = None                                     # the context before is let go first
            held = (opening_key(case), opened_for(case, args.device))
        airport, entry, text, procedure = built_case(case, held[1], git, args.smoke, args.device, library)
        existing = files.FILES.read_index(training, airport, case.set_id)
        files.FILES.require_writable(training, airport, entry, existing)
        require_procedure(training, procedure)
        print(f"→ {write_procedure(training, procedure)}")
        print(f"{case.id}: → {files.FILES.write_set(training, airport, entry, text, existing)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
