"""Make a list of select traffic windows from per-window readouts, by one rule on their outcomes.

The list holds the select windows whose outcome is one of ``--outcomes`` in any of the reads given, or, with ``--all``,
in every one. The runner reads readouts of stage C (post-training with one commanded aircraft) and stage D's ceiling
readouts (multi-aircraft control: a window chosen when any of its commanded aircraft has one of the outcomes; the list
of stage D, its windows by the anchor's flight, row 0 and span).

THE READS: ``--diagnose DIR READ`` (a diagnostic readout of the archived `post_diagnose`, still on disk: its lines of the read ``on`` or ``off``, with
Traffic Attention on or off, in ``per_window.jsonl``) and ``--ceiling DIR MODEL`` (a ceiling readout, `campaign_ceiling`:
draw 0 of ``model_<MODEL>.json``, which uses the readout's own random numbers; of stage D, each window's commanded
aircraft's rows). Each may be given any number of times;
at least one read in all. Every read must index the same selection windows: the same windows in the same places
(flight, start time, kind) under the same select seed and number of windows for each airport. The runner refuses by
name otherwise. The selection of a diagnostic readout is in the settings of its ``config.json``. The selection of a
ceiling readout is that of its campaign: the ``campaign.json`` of the campaign that its ``config.json`` names, as this
checkout reads that path (`repo_layout.this_checkout`), because a ceiling readout may be older than the select seed as
a setting. The runner refuses a smoke readout, and an outcome that no read gives (a mistyped name would choose nothing).

WRITES, into a new directory, ``list.json`` (`post.window_lists`, ``ts-window-list-v1``, of the stage of the reads:
each window's place, airport and identity) and ``SHA256SUMS``, and makes the directory read-only. Each window also
carries information fields, which no reader acts on: the outcome of each read and, for a diagnostic read that lost
separation, the failure fields of that readout. The readouts are named by path and sha256 (of the files read).

    python learning/run_ts.py window_list --diagnose outputs/learning/POOLED/post/<diagnose id> on \\
        --ceiling outputs/learning/POOLED/post/<ceiling id> start --outcomes lost_separation \\
        --out outputs/learning/POOLED/post/<list id> [--all]

Design: post_training.md (D161, D175, D176).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ts_transformer.campaign.ceiling import CEILING_SCHEMA, MULTI_CEILING_SCHEMA
from ts_transformer.campaign.multi_settings import multi_settings_of
from ts_transformer.campaign.multi_training_export import STAGE_D
from io_utils import file_sha256, seal
from ts_transformer.post.window_lists import IDENTITY_FIELDS, SPLIT, ListedWindow, WindowList, write_window_list
from ts_transformer.repo_layout import REPO_ROOT, repo_relative, this_checkout

#: The format of a diagnostic readout of stage C and its two reads (Traffic Attention on, off): a mirror of the archived
#: writer's (not in this repository; its readouts stay on disk).
DIAGNOSE_SCHEMA = "ts-post-diagnose-v1"
ON, OFF = "on", "off"



@dataclass(frozen=True)
class Read:
    """One read of the select windows: its name, its stage, the selection it indexes (select seed, number of windows for
    each airport), the windows' identities in place order, each window's outcome and fields, and the file read."""

    name: str
    stage: str
    selection: Mapping[str, Any]
    identities: tuple[tuple[Any, ...], ...]
    outcomes: tuple[tuple[str, ...], ...]
    fields: Mapping[int, Mapping[str, Any]]
    path: Path


def _identities(config: Mapping[str, Any]) -> tuple[tuple[Any, ...], ...]:
    """The stage C identity of each recorded window (`IDENTITY_FIELDS`, as `post.window_lists.identity_of` gives it for
    a window: the readouts record their windows by `round_loop.window_record`, which writes those fields), in place
    order."""
    return tuple(tuple(w[name] for name in IDENTITY_FIELDS["C"]) for w in config["windows"])


def diagnose_read(directory: Path, read: str) -> Read:
    """Read ``read`` (on or off) of the diagnostic readout ``directory``."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config["schema"] != DIAGNOSE_SCHEMA:
        raise SystemExit(f"{directory} is a {config['schema']} readout, not {DIAGNOSE_SCHEMA}")
    if config["smoke"]:
        raise SystemExit(f"{directory} is a smoke readout: no list is written from it")
    if read not in (ON, OFF):
        raise SystemExit(f"a diagnose readout's reads are {ON} and {OFF}, not {read!r}")
    path = directory / "per_window.jsonl"
    lines = [line for line in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if line["read"] == read]
    identities = _identities(config)
    if [line["place"] for line in lines] != list(range(len(identities))):
        raise SystemExit(f"{path}: the lines of read {read} are not one a window, in place order")
    settings = config["settings"]
    return Read(f"{directory.name}:{read}", "C", {"select_seed": settings["select_seed"],
                                                  "per_airport": settings["select_per_airport"]},
                identities, tuple((line["outcome"],) for line in lines),
                {line["place"]: line["fields"] for line in lines if "fields" in line}, path)


def ceiling_read(directory: Path, model: str) -> Read:
    """Draw 0 of model ``model`` in the ceiling readout ``directory`` (the readout's own random numbers): of stage C, or
    of stage D by its format (`multi_ceiling_read`)."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config["schema"] == MULTI_CEILING_SCHEMA:
        return multi_ceiling_read(directory, model, config)
    if config["schema"] != CEILING_SCHEMA:
        raise SystemExit(f"{directory} is a {config['schema']} readout, not {CEILING_SCHEMA} or {MULTI_CEILING_SCHEMA}")
    if config["smoke"]:
        raise SystemExit(f"{directory} is a smoke readout: no list is written from it")
    if model not in config["models"]:
        raise SystemExit(f"{directory} read the models {config['models']}, not {model!r}")
    campaign = json.loads((this_checkout(config["campaign"]) / "campaign.json").read_text(encoding="utf-8"))
    settings = campaign["inputs"]["settings"]
    if settings["select_per_airport"] != config["settings"]["select_per_airport"]:
        raise SystemExit(f"{directory}: its campaign's select windows an airport differ from the ceiling's record")
    path = directory / f"model_{model}.json"
    held = json.loads(path.read_text(encoding="utf-8"))
    identities = _identities(config)
    if len(held["outcomes"]) != len(identities):
        raise SystemExit(f"{path}: {len(held['outcomes'])} windows' draws for {len(identities)} windows")
    return Read(f"{directory.name}:{model}", "C", {"select_seed": settings["select_seed"],
                                                   "per_airport": settings["select_per_airport"]},
                identities, tuple((row[0],) for row in held["outcomes"]), {}, path)


def multi_ceiling_read(directory: Path, model: str, config: Mapping[str, Any]) -> Read:
    """Draw 0 of model ``model`` in stage D's ceiling readout ``directory`` (``config`` its ``config.json``): each
    window's outcomes, one a commanded aircraft (the readout's rows, `ceiling.readout`), its identity the anchor's
    flight, row 0 and span (`post.window_lists.IDENTITY_FIELDS`), its selection the export's (`STAGE_D.selection_fields`:
    the campaign's readout seed, windows an airport and spans)."""
    if config["smoke"]:
        raise SystemExit(f"{directory} is a smoke readout: no list is written from it")
    if model not in config["models"]:
        raise SystemExit(f"{directory} read the models {config['models']}, not {model!r}")
    settings = multi_settings_of(json.loads((this_checkout(config["campaign"]) / "campaign.json").read_text(
        encoding="utf-8")))
    if settings.select_per_airport != config["settings"]["select_per_airport"]:
        raise SystemExit(f"{directory}: its campaign's select windows an airport differ from the ceiling's record")
    path = directory / f"model_{model}.json"
    held = json.loads(path.read_text(encoding="utf-8"))
    identities = tuple((w["anchor"], w["row0_s"], w["span_s"]) for w in config["windows"])
    by_window: list[list[str]] = [[] for _ in identities]
    for (window, _), drawn in zip(held["rows"], held["outcomes"], strict=True):
        by_window[window].append(drawn[0])
    return Read(f"{directory.name}:{model}", "D", STAGE_D.selection_fields(settings), identities,
                tuple(tuple(outcomes) for outcomes in by_window), {}, path)


def chosen(reads: Sequence[Read], outcomes: Sequence[str], every: bool) -> list[int]:
    """The places whose outcome is one of ``outcomes`` in any of ``reads`` (in every one with ``every``); refused by
    name unless every read indexes the same selection windows."""
    first = reads[0]
    for read in reads[1:]:
        if read.stage != first.stage:
            raise SystemExit(f"{read.name} is a read of stage {read.stage}, {first.name} of stage {first.stage}")
        if read.selection != first.selection or read.identities != first.identities:
            raise SystemExit(f"{read.name} indexes other selection windows than {first.name}")
    given = {outcome for read in reads for window in read.outcomes for outcome in window}
    if not set(outcomes) <= given:
        raise SystemExit(f"--outcomes {sorted(set(outcomes) - given)}: no read gives it (the reads give {sorted(given)})")
    hits = [[any(outcome in outcomes for outcome in read.outcomes[place]) for read in reads]
            for place in range(len(first.identities))]
    return [place for place, hit in enumerate(hits) if (all(hit) if every else any(hit))]


def window_list(reads: Sequence[Read], outcomes: Sequence[str], every: bool) -> WindowList:
    """The list of the chosen windows (`chosen`), each with its reads' outcomes and fields as information."""
    first = reads[0]
    windows = []
    for place in chosen(reads, outcomes, every):
        identity = dict(zip(IDENTITY_FIELDS[first.stage], first.identities[place]))
        info: dict[str, Any] = {"outcomes": {read.name: read.outcomes[place][0] if read.stage == "C"
                                             else list(read.outcomes[place]) for read in reads}}
        fields = {read.name: read.fields[place] for read in reads if place in read.fields}
        if fields:
            info["fields"] = fields
        windows.append(ListedWindow(place, identity["flight"].partition(":")[0], identity,
                                    info))
    rule = f"whose outcome is one of {list(outcomes)} in {'every one' if every else 'any'} of the reads " \
           f"{[read.name for read in reads]}"
    return WindowList(first.stage, SPLIT, dict(first.selection), f"the {SPLIT} windows {rule}",
                      tuple({"path": repo_relative(this_checkout(read.path)), "sha256": file_sha256(read.path)}
                            for read in reads), tuple(windows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--diagnose", nargs=2, action="append", default=[], metavar=("DIR", "READ"),
                        help="a D175 readout and its read (on, off)")
    parser.add_argument("--ceiling", nargs=2, action="append", default=[], metavar=("DIR", "MODEL"),
                        help="a D161 readout and a model it read (draw 0)")
    parser.add_argument("--outcomes", nargs="+", required=True, help="the outcomes that choose a window")
    parser.add_argument("--all", action="store_true", help="chosen in every read (default: in any)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    args = parser.parse_args(argv)

    def here(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else REPO_ROOT / p

    if not args.diagnose and not args.ceiling:
        parser.error("give at least one read (--diagnose or --ceiling)")
    out = here(str(args.out))
    if out.exists():
        parser.error(f"{out} exists: the list is written into a new directory")
    reads = [diagnose_read(here(d), r) for d, r in args.diagnose] + [ceiling_read(here(d), m) for d, m in args.ceiling]
    if len({read.name for read in reads}) != len(reads):
        parser.error("each read once")
    listed = window_list(reads, args.outcomes, args.all)
    out.mkdir(parents=True)
    payload = write_window_list(out / "list.json", listed)
    seal(out)
    print(json.dumps({"windows": payload["count"], "by_airport": payload["by_airport"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
