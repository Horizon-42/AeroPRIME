"""A stage D campaign at a glance: what it is, whether it runs, and its rounds — one command for every campaign.

Everything shown is read from the campaign's own records; the runner writes nothing and changes nothing.

THE HEAD: the campaign, its start (the campaign and round it started from) and the settings in which it differs from
its start's campaign (the two records' ``inputs.settings`` as written; a field one record does not hold reads "not
recorded"), the commit it was started at, and what runs on it now: a ``campaign_train`` process writing it or a
``campaign_ceiling`` process reading it (found by its command line, `running`), with the free disk.

The runner is import-light (no torch, no C++ module: it runs from any checkout while a campaign runs), so the stage D
record's format is a mirror (`MULTI_CAMPAIGN_SCHEMA`); a campaign of another format is refused by name.

THE ROUNDS, newest first, one line each from the round's ``round.json``: landed % / lost separation % of the select
readout over every airport (each airport's ``all`` / ``all`` cell; ONE draw); the KL to the base after the round's
pass; heading reversals a minute; the aircraft that failed in the speaking; the groups with a margin-shortfall term;
the select rows where the speed mask acted; ``--airport``'s landed % / lost % and the other airports' together; the
round's end (local time); under the rule ``separation-go-around`` (D311) the select rows whose go-around was forced
(a column only the rounds of that rule hold, shown only there). A column the round's record does not hold (a campaign
older than the column) reads ``n/a`` (this display's reading of old records, and the head's "not recorded", are a
compatibility the user granted on 2026-11-15; no other reader follows them).
A round begun and not finished is shown by its phase and its batches spoken, against the batches of the last finished
round (of the campaign, or of its start's).

THE START: the start's campaign's rounds up to the start round (``--start-rounds`` of them), for the level.

THE READS: every 8-draw read (``campaign_ceiling``) beside the campaign that read it (``ceiling_*`` directories in the
campaign's parent whose ``config.json`` names it): each model's landed % / lost % over its 8 draws (the mean of the
draws), or "not finished".

    ./py learning/run_ts.py campaign_status --campaign <campaign id or directory> [--airport KRDU] [--start-rounds 6]

A campaign id alone (no ``/``) is the campaign of that name in ``outputs/learning/POOLED/multi`` (`CAMPAIGNS`).

Design: `docs/learning/ts_transformer/reference/runners.md` R99.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from data_roots import POOLED, this_checkout

#: MIRROR of `campaign.multi_settings.MULTI_CAMPAIGN_SCHEMA` (an import loads torch and the C++ modules; checked equal in
#: `tests/test_campaign_status.py`).
MULTI_CAMPAIGN_SCHEMA = "ts-multi-train-v3"

#: The airport shown apart by default: it holds most losses of separation (the user, 2026-11-15).
AIRPORT = "KRDU"
#: The start's rounds shown by default.
START_ROUNDS = 6
#: Where a campaign given by its id alone is (``--campaign <id>``).
CAMPAIGNS = POOLED / "multi"
#: Shown when a round's record does not hold a column.
NOT_RECORDED = "n/a"
#: Shown for a setting one record does not hold.
SETTING_NOT_RECORDED = "not recorded"


def record(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def done_rounds(campaign: Path) -> int:
    """The rounds of ``campaign`` with a ``round.json``, from round 0 on without a gap."""
    done = 0
    while (campaign / f"round_{done}" / "round.json").exists():
        done += 1
    return done


def share(outcomes: Counter) -> str:
    """Landed % / lost separation % of ``outcomes``."""
    n = sum(outcomes.values())
    return f"{100 * outcomes['landed'] / n:5.2f} / {100 * outcomes['lost_separation'] / n:4.2f}"


def held(source: dict[str, Any], *keys: str) -> Any:
    """``source[k0][k1]…``, or None where the record does not hold it."""
    for key in keys:
        if key not in source:
            return None
        source = source[key]
    return source


def shown(value: Any, form: str) -> str:
    """``value`` in ``form``, or `NOT_RECORDED` in the form's width (its leading digits) so the columns stay aligned."""
    if value is None:
        width = form[:len(form) - len(form.lstrip("0123456789"))]
        return NOT_RECORDED.rjust(int(width or 0))
    return format(value, form)


def round_line(campaign: Path, round_: int, airport: str) -> str:
    """Round ``round_`` of ``campaign`` as one line (module docstring)."""
    j = record(campaign / f"round_{round_}" / "round.json")
    every, apart, others = Counter(), Counter(), Counter()
    masked: int | None = 0
    forced: int | None = None
    for code, readout in j["selection_readout"].items():
        cell = readout["all"]["all"]
        every.update(cell["outcomes"])
        (apart if code == airport else others).update(cell["outcomes"])
        masked = None if masked is None or "speed_mask_rows" not in cell else masked + cell["speed_mask_rows"]
        if "final_go_around_rows" in cell:
            forced = (forced or 0) + cell["final_go_around_rows"][0]
    ended = datetime.fromisoformat(j["finished_utc"]).astimezone().strftime("%m-%d %H:%M")
    return (f"{share(every)}  KL {shown(held(j, 'pass', 'kl'), '.3f')}  "
            f"rev {shown(held(j, 'turns_readout', 'all', 'heading_reversals_per_min'), '.3f')}  "
            f"failed {shown(held(j, 'speaking', 'failed_aircraft'), '4d')}  "
            f"shortfall groups {shown(held(j, 'speaking', 'shortfall_groups'), '4d')}  mask rows {shown(masked, '6d')}  "
            f"{airport} {share(apart) if apart else NOT_RECORDED}  others {share(others) if others else NOT_RECORDED}  "
            f"ended {ended}" + ("" if forced is None else f"  forced go-arounds {forced}"))


def running(campaign: Path) -> list[str]:
    """What runs on ``campaign``: the processes that write it (``campaign_train … --out``) or read it
    (``campaign_ceiling … --campaign``), by their command lines and working directories, as ``<runner> (pid <lowest
    pid>, <n> processes)`` — a runner's speaking workers carry its command line too."""
    target, pids = campaign.resolve(), {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
            cwd = Path(os.readlink(entry / "cwd"))
        except (FileNotFoundError, PermissionError, ProcessLookupError):   # a process gone or not ours
            continue
        for runner, flag in (("campaign_train", "--out"), ("campaign_ceiling", "--campaign")):
            if runner in argv and flag in argv[:-1] and (cwd / argv[argv.index(flag) + 1]).resolve() == target:
                pids.setdefault(runner, []).append(int(entry.name))
    return [f"{runner} (pid {min(found)}, {len(found)} processes)" for runner, found in pids.items()]


def reads_of(campaign: Path) -> list[tuple[str, list[str]]]:
    """Every 8-draw read beside ``campaign`` that read it (module docstring): its name and a line a model."""
    target, reads = campaign.resolve(), []
    for read in sorted(campaign.parent.glob("ceiling_*")):
        if not (read / "config.json").exists():
            continue
        config = record(read / "config.json")
        if this_checkout(config["campaign"]).resolve() != target:
            continue
        if not (read / "summary.json").exists():
            reads.append((read.name, ["not finished"]))
            continue
        curves = record(read / "summary.json")["curves"]
        reads.append((read.name, [f"{model:<6}{share(Counter(curves[model]['outcomes']))}  "
                                  f"({config['draws']} draw{'s' if config['draws'] > 1 else ''})"
                                  for model in config["models"]]))
    return reads


def stage_d(path: Path) -> dict[str, Any]:
    """The record ``campaign.json`` of the stage D campaign ``path``, refused by name otherwise."""
    if not (path / "campaign.json").exists():
        raise SystemExit(f"{path}: no campaign.json (not a campaign, or not started yet)")
    own = record(path / "campaign.json")
    if own["schema"] != MULTI_CAMPAIGN_SCHEMA:
        raise SystemExit(f"{path}: a {own['schema']} campaign, not stage D's {MULTI_CAMPAIGN_SCHEMA}")
    return own


def differences(campaign: dict[str, Any], start: dict[str, Any]) -> list[str]:
    """The settings of ``campaign``'s record that differ from ``start``'s, ``name: start's → campaign's``, in
    ``campaign``'s order and then the names only ``start`` holds; the start itself left out."""
    a, b = campaign["inputs"]["settings"], start["inputs"]["settings"]
    names = [n for n in a if n != "start"] + [n for n in b if n not in a and n != "start"]
    return [f"{n}: {b.get(n, SETTING_NOT_RECORDED)} → {a.get(n, SETTING_NOT_RECORDED)}" for n in names
            if n not in a or n not in b or a[n] != b[n]]


def status(campaign: Path, airport: str, start_rounds: int) -> list[str]:
    """The lines the runner prints (module docstring)."""
    own = stage_d(campaign)
    settings = own["inputs"]["settings"]
    start = settings["start"]
    source = this_checkout(start["campaign"])
    lines = [f"{campaign.name}  (started {own['started_utc'][:16]} UTC at {own['git']['head'][:8]}"
             f"{', dirty' if own['git']['dirty'] else ''}; {settings['rounds']} rounds, seed {settings['seed']})",
             f"start: {source.name} round {start['round']}"]
    if (source / "campaign.json").exists():
        lines += [f"  differs from its start's campaign: {d}" for d in differences(own, stage_d(source))]
    else:
        lines.append(f"  its start's campaign is not in this checkout ({source})")
    now = running(campaign)
    disk = shutil.disk_usage(campaign).free / 2 ** 30
    lines.append(f"now: {', '.join(now) if now else 'nothing runs on it'}   disk free {disk:.0f} GiB")
    done = done_rounds(campaign)
    lines.append(f"rounds (select readout, one draw; {airport} apart), newest first:")
    if (campaign / f"round_{done}").is_dir():
        last = (campaign / f"round_{done - 1}" if done else source / f"round_{start['round']}") / "round.json"
        total = record(last)["speaking"]["batches"] if last.exists() else None       # a start not in this checkout
        spoken = sum(n.startswith("record_") for n in os.listdir(campaign / f"round_{done}"))
        phase = "the update" if (campaign / f"round_{done}" / "checkpoint.pt").exists() \
            or (total is not None and spoken >= total) else "speaking"
        lines.append(f"  {done:<4}running: {phase}, {spoken} of about {total if total is not None else '?'} "
                     "batches spoken")
    lines += [f"  {r:<4}{round_line(campaign, r, airport)}" for r in reversed(range(done))]
    if not done:
        lines.append("  (no round finished yet)")
    first = max(0, start["round"] - start_rounds + 1)
    lines.append(f"its start's campaign, rounds {start['round']} (the start) to {first}:")
    lines += [f"  {r:<4}{round_line(source, r, airport)}" if (source / f"round_{r}" / "round.json").exists()
              else f"  {r:<4}not in this checkout" for r in range(start["round"], first - 1, -1)]
    for name, models in reads_of(campaign):
        lines.append(f"read {name}:")
        lines += [f"  {m}" for m in models]
    return lines


def campaign_of(given: Path) -> Path:
    """The campaign's directory: ``given``, or `CAMPAIGNS` / ``given`` for an id alone (module docstring)."""
    return CAMPAIGNS / given if len(given.parts) == 1 else given


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True,
                        help=f"the stage D campaign's directory, or its id alone (in {CAMPAIGNS})")
    parser.add_argument("--airport", default=AIRPORT, help=f"the airport shown apart (default {AIRPORT})")
    parser.add_argument("--start-rounds", type=int, default=START_ROUNDS,
                        help=f"the start's rounds shown, up to the start round (default {START_ROUNDS})")
    args = parser.parse_args(argv)
    print("\n".join(status(campaign_of(args.campaign), args.airport, args.start_rounds)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
