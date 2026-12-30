"""Read the spacing waste and the buffer entries of stage D models on the select windows, under this checkout's code.

The user, 2026-11-18: the chain of stage D rounds (D270 … D309 r7) gets the waste and the buffer entries of every
round, measured again by one script on the newest code, on CPU workers. The landed and lost shares of a round come
from its ``round.json``; this read gives the two values that ``round.json`` does not hold.

THE READ: each model (``--models``: ``start``, the campaign's start model, or a round's number, its checkpoint) flies
the select windows of the selection readout (`Stage.selection`) once, each commanded aircraft with the numbers of draw
0 (`multi_readout.readout_numbers`), in the window loop of stage D with the campaign's settings (speed mask, procedure
rules). Every batch is read on the CPU (no device rule). Because the code is not the campaign's, the read is not the
round's selection readout: ``round_landed`` (from ``round.json``) is written beside the read's landed share, and a
difference is not refused.

OF EACH COMMANDED AIRCRAFT:
- its outcome;
- its spacing waste as training counts it (`multi.spacing.window_wastes` with the campaign's ``waste_margin``,
  ``waste_reference`` and ``waste_cap``), where it landed;
- its least margin: the smallest separation margin of a pair that it answers for, over the judged steps at which it
  drew instructions, among the pairs under 1 + k (k the campaign's ``shortfall_margin``); None where no such pair.

OF EACH MODEL, in all and by airport: the aircraft, the landed and lost shares, the mean waste of the landed aircraft
(``waste_mean_s``), and the buffer entries (``buffer_entries``: the share of the aircraft whose least margin is at
least 1 and under 1 + k: it came near the minimum but did not go under it).

The campaign's ``shortfall_margin`` must be above 0 and its ``waste_reference`` the leader's (`multi.spacing.LEADER`).
The read is made from a clean tree; ``--campaign-main`` reads the campaign's recorded inputs under this checkout on
another machine (`round_loop.inputs_here`). The machine's build is checked first (`require_conforming_closed_loop`,
`checked_edges`), as `campaign_helper` checks it. The workers share the host's available memory as the helper's do
(`multi_process.host_levels`).

Writes into ``--out`` (new): ``config.json``; ``model_<model>.json`` when the model is read (its rows and its values);
``summary.json`` at the end (the values of every model).

    python learning/run_ts.py waste_buffer_read --campaign outputs/learning/POOLED/multi/<campaign> \\
        --models start 0 1 2 --out <a new directory> --workers 8 [--campaign-main <the campaign machine's checkout>]

Design: multi_control.md (D298 the waste, D301 the margin shortfall). Manual: runners.md (R103).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from io_utils import utc_now, write_json_atomic
from labeller.closed_loop import require_conforming_closed_loop
from ts_transformer.campaign.multi_draw import loop_options
from ts_transformer.campaign.multi_process import host_levels
from ts_transformer.campaign.multi_readout import readout_numbers
from ts_transformer.campaign.multi_round import round_model, stage_d
from ts_transformer.campaign.multi_settings import MultiSettings, multi_settings_of
from ts_transformer.campaign.round_loop import done_rounds, inputs_here
from ts_transformer.campaign.round_settings import ON_SPEAK_DEVICE, Context, open_context
from ts_transformer.campaign.speaker_workers import Speakers, available_memory
from ts_transformer.campaign.window_loop import WindowLoop, checked_edges
from ts_transformer.multi.spacing import LEADER, window_wastes
from ts_transformer.post.reward import LANDED, LOST_SEPARATION
from ts_transformer.repo_layout import REPO_ROOT, git_state

#: The format of the read's files.
SCHEMA = "ts-waste-buffer-read-v1"
#: The split read: the select days.
SPLIT = "select"
#: The model at the campaign's start.
START = "start"


class MarginLoop(WindowLoop):
    """`WindowLoop` that also keeps each row's least margin (module docstring) from the pairs under 1 + k that
    `_shortfall` is given. It changes nothing that the loop computes."""

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **options)
        self.least: list[float | None] = [None] * len(self.order)

    def _shortfall(self, b, k, window, step, near, judged, commanded):      # noqa: ANN001, ANN202 (the parent's)
        mine = [pair.margin for pair in near if k in (pair.i, pair.j)
                and k in self.answering(window, step, pair.loss(), judged, commanded)]
        if mine:
            self.least[b] = min(mine) if self.least[b] is None else min(self.least[b], min(mine))
        return super()._shortfall(b, k, window, step, near, judged, commanded)


def read_batch(model: Any, context: Context, windows: Sequence[Any], places: Sequence[int], settings: MultiSettings,
               split: str, draw: int = 0) -> list[dict[str, Any]]:
    """A batch of the read (the windows at ``places``), flown as `multi_readout.read_batch` flies it with the loop
    `MarginLoop` at the campaign's ``shortfall_margin``: of each window, its airport and of each commanded aircraft
    (in the window's order) its outcome, waste and least margin."""
    batch = [windows[p] for p in places]
    loop = MarginLoop.started(model, context.start_loop(split, batch), batch, context.loop_inputs(split),
                              temperature=context.readout_temperature, shortfall_margin=settings.shortfall_margin,
                              **loop_options(context))
    numbers = [readout_numbers(settings.readout_seed, places[int(loop.window_of[b])], int(loop.member_of[b]), draw)
               for b in range(len(loop.order))]
    results = loop.run(numbers)
    cycle_s = loop.speaking.loop.params.cycle_s
    out = []
    for window, rows in zip(batch, loop.members, strict=True):
        ends = [results[b] for b in rows]
        geometry = loop.geometries[rows[0]]
        wastes = window_wastes(window, [e.crossing if e.outcome == LANDED else None for e in ends],
                               loop.separations[geometry.code], geometry, cycle_s, margin=settings.waste_margin,
                               reference=settings.waste_reference, cap=settings.waste_cap)
        out.append({"airport": geometry.code,
                    "aircraft": [{"outcome": e.outcome, "waste_s": w if e.outcome == LANDED else None,
                                  "least_margin": loop.least[b]}
                                 for b, e, w in zip(rows, ends, wastes, strict=True)]})
    return out


def values(rows: Sequence[dict[str, Any]], band: float) -> dict[str, Any]:
    """The values of ``rows`` (commanded aircraft, module docstring), ``band`` = 1 + k."""
    n = len(rows)
    landed = [r for r in rows if r["outcome"] == LANDED]
    return {"aircraft": n, "landed": len(landed) / n,
            "lost": sum(r["outcome"] == LOST_SEPARATION for r in rows) / n,
            "waste_mean_s": float(np.mean([r["waste_s"] for r in landed])),
            "buffer_entries": sum(r["least_margin"] is not None and 1.0 <= r["least_margin"] < band
                                  for r in rows) / n}


def by_airport(rows: Sequence[dict[str, Any]], band: float) -> dict[str, Any]:
    return {"all": values(rows, band),
            "airports": {code: values([r for r in rows if r["airport"] == code], band)
                         for code in sorted({r["airport"] for r in rows})}}


def round_landed(campaign: Path, round_: int | None) -> float | None:
    """The landed share of round ``round_``'s selection readout (``round.json``, every airport's ``all.all``); None
    for the start."""
    if round_ is None:
        return None
    held = json.loads((campaign / f"round_{round_}" / "round.json").read_text(encoding="utf-8"))
    cells = [airport["all"]["all"]["outcomes"] for airport in held["selection_readout"].values()]
    return sum(c.get(LANDED, 0) for c in cells) / sum(sum(c.values()) for c in cells)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True, help="a stage D campaign's directory")
    parser.add_argument("--models", nargs="+", required=True, help=f"'{START}' or a round's number, each once")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--workers", type=int, required=True, help="CPU workers (2 or more)")
    parser.add_argument("--campaign-main", type=Path,
                        help="the campaign machine's main checkout, where it is not this machine's "
                             "(`data_roots.this_checkout`)")
    args = parser.parse_args(argv)
    campaign, out = (p if p.is_absolute() else REPO_ROOT / p for p in (args.campaign, args.out))
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    settings = multi_settings_of(record)
    if not settings.shortfall_margin > 0.0 or settings.waste_reference != LEADER:
        parser.error(f"{campaign}: shortfall_margin {settings.shortfall_margin:g}, waste_reference "
                     f"{settings.waste_reference!r}; the read needs a margin above 0 and the leader's waste")
    if len(set(args.models)) != len(args.models) or any(m != START and not m.isdigit() for m in args.models):
        parser.error(f"--models {args.models}: each '{START}' or a round's number, each once")
    rounds = [None if m == START else int(m) for m in args.models]
    done = done_rounds(campaign)
    if any(r is not None and not 0 <= r < done for r in rounds):
        parser.error(f"{campaign} holds the checkpoints of rounds 0–{done - 1}: --models {args.models}")
    if args.workers < 2:
        parser.error("--workers is at least 2 (Speakers)")
    if out.exists():
        parser.error(f"{out} exists: the read writes into a new directory")
    git = git_state()
    if git["dirty"]:
        parser.error("the read needs a clean tree")
    inputs = inputs_here(record["inputs"], main=args.campaign_main)
    instructions, executor = Path(inputs["instructions"]), Path(inputs["executor"])
    _, opened, _ = require_conforming_closed_loop(instructions, executor)          # this machine's build, checked
    edges_reference = Path(inputs["windows"]) / "conformance" / "edges.npz"
    checked_edges(edges_reference)
    cpu = torch.device("cpu")
    context = open_context(Path(inputs["prior"]), instructions, executor, edges_reference, cpu,
                           Path(inputs["procedure_root"]), procedure_rules=settings.procedure_rules,
                           speed_mask=settings.speed_mask, formal=True, data=False, splits=(SPLIT,))
    stage = replace(stage_d(), read_batch=read_batch)            # one stage: the workers are checked against it
    windows = stage.selection(context, settings, SPLIT)
    places = stage.batches(windows, settings)
    budget, deferred = host_levels(args.workers, available_memory(cpu)["host"])
    band = 1.0 + settings.shortfall_margin
    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": SCHEMA, "written_utc": utc_now(), "campaign": str(campaign), "models": args.models,
        "settings": inputs["settings"], "instructions": str(instructions), "executor": str(executor), "git": git,
        "checks": opened["checks"], "workers": args.workers, "host_budget": budget, "deferred": deferred,
        "windows": len(windows), "batches": len(places)})
    speakers = Speakers(context, settings, args.workers, cpu, stage=stage, host_budget=budget, deferred=deferred,
                        selection={SPLIT: windows})
    read: dict[str, Any] = {}
    try:
        for name, round_ in zip(args.models, rounds):
            started = time.monotonic()
            model = (stage.start(context, settings)[0] if round_ is None
                     else round_model(context, settings, campaign, round_)).eval()
            batches = speakers.read(model, windows, places, SPLIT, 0, ON_SPEAK_DEVICE)
            rows = [{"window": p, **aircraft, "airport": part["airport"]}
                    for batch, got in zip(places, batches, strict=True) for p, part in zip(batch, got, strict=True)
                    for aircraft in part["aircraft"]]
            rows.sort(key=lambda r: r["window"])        # stable: each window's aircraft in its order
            read[name] = {**by_airport(rows, band), "round_landed": round_landed(campaign, round_),
                          "seconds": round(time.monotonic() - started, 1)}
            write_json_atomic(out / f"model_{name}.json", {"schema": SCHEMA, "model": name, **read[name],
                                                            "rows": rows})
            print(json.dumps({"model": name, **read[name]["all"], "round_landed": read[name]["round_landed"],
                              "seconds": read[name]["seconds"]}), flush=True)
    finally:
        speakers.close()
    write_json_atomic(out / "summary.json", {"schema": SCHEMA, "written_utc": utc_now(), "band": band,
                                             "models": read})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
