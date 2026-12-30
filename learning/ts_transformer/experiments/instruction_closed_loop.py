"""The closed-loop reading: fly every labelled flight on its instructions with the executor, and add the corrections.

Instruction labelling, closed-loop step (`ts_transformer.autopilot.closed_loop`): every labelled flight of every split is flown by an
executor spec on its open-loop instructions, with the correction instructions that its flown path needs, at each row
interval of the ablation. The result is written into the instruction artefact as ``closed_loop/`` (never over an
existing one), with its reference sample, written in the same run. ``--check`` runs the checks of the code
(`require_conforming_closed_loop`: the labeller's, the executor's and the closed loop's) and writes nothing.

ROW INTERVALS ADDED LATER (the user, 2026-12-06: "为啥不能补不同delta的标注？"). Where ``closed_loop/`` exists, the reading adds
the row intervals asked for beside those it holds — each one it holds already is refused by name, never written over. It
adds them only where the stored reading has this schema and this executor spec, no airframe changed since a commit that
wrote it (`changed_types`, as ``--reuse`` reads them: the flights drawn are counted, not named), and only once the code
reads the stored reference as it was read (`require_conforming_closed_loop`: results of different code go together once
the code is shown to behave the same on fixed inputs); the flights drawn at each split must be the stored reading's. The
new intervals' sentences and their reference go beside the stored ones; ``summary.json`` and the reference's
``reference.json`` gain them; ``additions.json`` (`ADDITIONS`, there only once an interval was added) records each
addition — its row intervals, its time and its commit. ``--reuse`` reads the airframes changed since every commit that
wrote a part of the reused reading. A test artefact and ``--reuse`` read whole, never add.

Who: the flights of the replay (`replay.group_of`), on their own dynamics or on a stand-in's; a flight with no
identified type, no aircraft dynamics or no published approach speed gives no training sentence. The flights of each
split are counted by reason in ``closed_loop/summary.json`` (not flown, refused on the row interval, refused by the
closed loop), beside: the correction instructions for each primitive (column), the flights with any correction, the
largest |e_y| and |e_h| per flight (percentiles), the flights done at their time limit, and the lateness of the
observed heading instructions (the observed time of the matched point at the row that says the instruction minus the
instruction's 2 s time, s; information). The val days are written as every split is, but no reading of them is shown,
because they are read once, in the stage's validation readout: of val, the summary and the printed text give only the
flights drawn and the sentences written at each row interval (`SEALED_READINGS`). The reading is written from a clean
tree only (the artefact records the commit).

``--workers N`` reads the splits in up to N processes (`read_part`: drawn once, then read at every row interval in
turn), the largest split (train) first. ``--parts P`` cuts every split into P parts, consecutive blocks of the one
seeded permutation it is drawn in (`replay.part_of`), each drawn and read by itself in its own process: a train reading
in one process took 1,837 s of a 31 min closed loop, and a part draws and reads only its flights. A part's sentences
are held until it ends: at 2 s about 1.8 MB a flight, so a split read whole outgrew the memory (2026-12-07: val, 10,661
flights, and select at once past 26 GB; train in 32 parts, ~1,270 flights, peaked at 5.7 GB a process). A part is the same
reading in a worker as in one process (read in chunks of ``--chunk``). Its sentences are put together in the order of
the parts (`join_parts`), and so are the description of its draw and its numbers (`replay.merge_descriptions`,
`merge_tallies`: the numbers of each sentence in order, so the percentiles are those of the split read whole). So the
files and the summary are the same whatever N and P. A worker reads one part and ends (its memory goes back), so the
peak printed is that of the part; a part that fails stops those not yet started, and its name is in the error. One
worker for each split and row interval would draw the train split three times over (12 min each), and three train draws
at once run the host out of memory.

    python learning/run_ts.py instruction_closed_loop --row-interval-s 2 4 8 \\
        --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --executor outputs/learning/POOLED/executor/<name>
    python learning/run_ts.py instruction_closed_loop --check --instructions <artefact> --executor <name>

``--reuse <artefact>``, so that a change of the airframe of some types flies only their flights: the reading copies the
sentences of the closed loop of an earlier artefact, and flies again only the flights whose airframe may have changed
(a flight whose identified or flown type has an entry that differs in `AIRFRAME_FILES` between the commit that wrote
the reused closed loop and this one) and the flights that the reused reading refused (a refusal keeps no sentence, and
its reason is counted). Before it copies, it flies a seeded sample of ``--check-per`` copied flights of each split (each
part of a split read in parts) and row interval, and requires their sentences to equal the reused ones field by field:
a difference stops the reading (results of different code go together once the code is shown to behave the same on
fixed inputs). Refused unless the reused closed loop has the same executor parameters and spec, its
row intervals include those of this reading, and the observed flights, labelled sentences and candidate runways of the
two artefacts are the same bytes (`SAME_FILES`). The summary names the reused artefact, the changed types and, at each
split and interval, the sentences copied, flown again and checked.

A test artefact (`artefact.TEST_OPENING`) holds the test split alone: it is read the same way, sealed (counts only),
and writes no reference — its closed-loop reference is its source's, checked before and after
(`artefact.reference_artefact`).

Design: vocabulary.md §4.9 (D32, D34, D44, D50, D73, D74); outline.md (D85).
"""

from __future__ import annotations

import argparse
import copy
import filecmp
import json
import os
import subprocess
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from traffic_scene.grid import interval_rows
from ts_transformer.autopilot import closed_loop
from ts_transformer.autopilot import conformance, replay
from executor.corrector import largest_m, uncorrected_m
from ts_transformer.autopilot.closed_loop import heading_lateness_rows, outside_rows
from executor.spec import params_sha256
from labeller.decoy import ADDED
from labeller.artefact import (
    CLOSED_LOOP_DIRECTORY,
    CLOSED_LOOP_SCHEMA,
    SEALED_READINGS,
    SPLITS,
    ClosedLoopSentence,
    artefact_splits,
    closed_loop_sentences,
    opened_from,
    write_closed_loop,
)
from vocabulary.words import COLUMNS, UNCHANGED
from io_utils import utc_now, write_json_atomic
from ts_transformer.repo_layout import REPO_ROOT, git_state
from data_roots import repo_path

SEED = 1337
#: How the workers start (`--workers`): spawned, as the other runners' pools, one split each (tests fork, so their
#: stand-ins carry over; a forked pool takes no task limit).
POOL_OPTIONS = {"start_method": "spawn", "max_tasks_per_child": 1}
#: The staging directory's folder for the parts of a split read in parts (`join_parts` empties and removes it).
PARTS = "parts"
#: The record of the row intervals added to a closed-loop reading after it was written (module docstring), in
#: ``closed_loop/``: a list, one entry an addition; no file where none was added.
ADDITIONS = "additions.json"
#: The artefact's files a copied sentence's flight is read from (the observed flights, the labelled sentences, the
#: candidate runways): ``--reuse`` refuses unless the reused artefact's are the same bytes.
SAME_FILES = ("candidates.json", *(f"{kind}_{split}.npz" for kind in ("signals", "sentences") for split in SPLITS))
#: The data files that decide a flight's airframe (`flight_scenarios`, `aircraft.openap_performance`): ``--reuse`` flies
#: again every flight whose identified or flown type has an entry that differs in one of them.
AIRFRAME_FILES = ("simulation/aircraft/performance_index.json", "simulation/aircraft/reference_speeds.json")


def changed_types(head: str) -> frozenset[str]:
    """The types whose entry in `AIRFRAME_FILES` differs between commit ``head`` and the working tree (added, removed
    or changed)."""
    changed: set[str] = set()
    for name in AIRFRAME_FILES:
        known = subprocess.run(["git", "cat-file", "-e", f"{head}:{name}"], cwd=REPO_ROOT, capture_output=True)
        if known.returncode != 0:
            raise SystemExit(f"commit {head[:8]} has no {name} (a closed loop read before the code moved to "
                             "simulation/ on 2026-11-11 is neither reused nor added to; read it whole)")
        old = json.loads(subprocess.run(["git", "show", f"{head}:{name}"], cwd=REPO_ROOT, check=True,
                                        capture_output=True, text=True).stdout)["types"]
        new = json.loads((REPO_ROOT / name).read_text())["types"]
        changed |= {t for t in old.keys() | new.keys() if old.get(t) != new.get(t)}
    return frozenset(changed)


def reading_commits(directory: Path) -> list[str]:
    """The commits that wrote the closed-loop reading of the artefact ``directory``: the one that wrote it
    (``summary.json``) and that of each row interval added after (`ADDITIONS`)."""
    reading = directory / CLOSED_LOOP_DIRECTORY
    heads = [json.loads((reading / "summary.json").read_text())["git"]["head"]]
    if (reading / ADDITIONS).exists():
        heads += [added["git"]["head"] for added in json.loads((reading / ADDITIONS).read_text())]
    return heads


def identified_type(series: Any) -> str:
    """The type a flight was identified as (by `flight_scenarios`), before any substitute."""
    return series.scenario.source["resolved_typecode"]


def same_sentence(a: ClosedLoopSentence, b: ClosedLoopSentence) -> bool:
    """Whether two closed-loop sentences are the same: every word, mark, row and outcome equal; every float array (the
    states, the errors, the matched rows) within `conformance.STATE_BOUND_M` element by element, NaN where NaN. A flight
    flown in a batch of other flights differs in round-off only (2026-11-01: flight 38043 of v21's train, alone against
    in its batch, 6.3e-13 m), the executor's batch-against-single bound (`conformance`)."""
    for part in ("rows", "withheld"):
        x, y = getattr(a, part), getattr(b, part)
        for field in fields(x):
            u, v = getattr(x, field.name), getattr(y, field.name)
            if isinstance(u, np.ndarray) or isinstance(v, np.ndarray):
                u, v = np.asarray(u), np.asarray(v)
                if u.shape != v.shape:
                    return False
                if u.dtype.kind == "f" and v.dtype.kind == "f":
                    if not np.allclose(u, v, rtol=0.0, atol=conformance.STATE_BOUND_M, equal_nan=True):
                        return False
                elif not np.array_equal(u, v):
                    return False
            elif u != v:
                return False
    return True


@dataclass(frozen=True)
class Reuse:
    """``--reuse`` (module docstring): the earlier artefact, the types whose airframe changed since its closed loop was
    written, and the copied flights flown again as a check at each split and row interval."""

    directory: Path
    changed: frozenset[str]
    check_per: int

    def read(self, batch: replay.Batch, split: str, params: Any, words: Any, *, chunk: int, device: torch.device) -> tuple[list[ClosedLoopSentence | Any], dict[str, int]]:
        """Every flight of ``batch``: its reused sentence, or flown again (module docstring); and the counts."""
        whole = closed_loop_sentences(self.directory, split, batch.row_interval_s, words.spec)
        old = {i: copy.deepcopy(whole[i]) for i in batch.indices if i in whole}    # this part's, the file let go
        del whole
        again = {j for j, i in enumerate(batch.indices)
                 if i not in old or batch.typecodes[j] in self.changed
                 or identified_type(batch.series[j]) in self.changed}
        copied = [j for j in range(len(batch.indices)) if j not in again]
        checked = sorted(np.random.default_rng(SEED).choice(copied, size=min(self.check_per, len(copied)),
                                                            replace=False).tolist())
        fly = sorted(again | set(checked))
        flown = dict(zip(fly, closed_loop.read_labels(replay.subset(batch, fly), params, words, chunk=chunk,
                                                      device=device)))
        for j in checked:
            if not same_sentence(flown[j], old[batch.indices[j]]):
                raise ValueError(f"{split} {batch.row_interval_s:g} s: flight {batch.indices[j]} flown again differs "
                                 f"from its sentence in {self.directory.name}; nothing is copied")
        results = [flown[j] if j in again else old[i] for j, i in enumerate(batch.indices)]
        return results, {"copied": len(copied), "flown_again": len(again), "checked": len(checked)}


@dataclass
class Tally:
    """What one split's numbers at one row interval are made of (`summarise`), sentence by sentence in the reading's
    order: the parts of a split drawn in parts are put together in their order (`merge_tallies`) and give the numbers of
    the split read whole."""

    corrections: np.ndarray                 # [sentences, 4] the correction words of each sentence per column
    #: [sentences, 4] of them, the positions said alone (under the class in force; `vocabulary.positions`)
    position_corrections: np.ndarray
    #: [sentences, 4] the positions said alone, corrections or not
    positions_alone: np.ndarray
    #: [4, POSITION_BINS] the positions said, every sentence's together, by part of the band (`position_histogram`)
    position_histogram: np.ndarray
    #: the approach crossings' deviations (`Withheld.crossing_lateral_m`, NaN without one), sentence by sentence
    crossing_lateral_m: np.ndarray
    crossing_vertical_m: np.ndarray
    #: [sentences] bool: the sentence's labelled sentence says a decoy runway (`labeller.decoy`)
    decoy: np.ndarray
    largest_lateral_m: np.ndarray           # [sentences] each sentence's largest |e_y| (`largest_m`)
    largest_vertical_m: np.ndarray
    uncorrected_lateral_m: np.ndarray       # [sentences] on the rows without a correction
    uncorrected_vertical_m: np.ndarray
    #: [sentences] the rows that say a level class where the target is level (`Withheld.levelled_off`)
    levelled_off: np.ndarray
    last_row_lateral_m: np.ndarray
    timed_out: np.ndarray                   # [sentences] bool
    outcomes: list[str]                     # the landing judge's outcome of each sentence
    rows_past_the_end: int                  # the rows past the end of the observed path
    refused: Counter                        # the flights the closed loop refused, by reason
    #: the sentences by the share of the executor's ability they were flown at (`closed_loop.read_labels`)
    shares: Counter
    refused_on_interval: Counter            # the flights the row interval refused, by reason in the order first met
    lateness_s: np.ndarray                  # the lateness of the observed heading words, sentence after sentence
    outside: dict[str, np.ndarray]          # by column the three counts of `outside_rows`
    reused: Counter                         # ``--reuse``: the sentences copied, flown again and checked (else empty)


def tally(batch: replay.Batch, results: list[ClosedLoopSentence | Any], words: Any,
          reused: Counter | None = None) -> Tally:
    """A row interval's reading of ``batch`` (`read_interval`) as its `Tally`."""
    kept = [(j, r) for j, r in enumerate(results) if isinstance(r, ClosedLoopSentence)]
    read = [r for _, r in kept]
    outside = {name: np.zeros(3, dtype=np.int64) for name in ("lateral", "vertical")}
    for j, r in kept:
        rows_of = outside_rows(r, batch.readings[j].words, batch.readings[j].positions, batch.readings[j].final_rows,
                               batch.sentences[j].first_row,
                               words, [c.course_deg for c in batch.geometries[j].candidates])
        for name, rows in rows_of.items():
            outside[name] += rows.sum(axis=1)
    first = [batch.sentences[j].first_row for j, _ in kept]
    lateness = [heading_lateness_rows(r, batch.readings[j].words[row:], batch.readings[j].positions[row:])
                * words.spec.step_s for (j, r), row in zip(kept, first)]
    said, withheld = [r.rows for r in read], [r.withheld for r in read]

    def per_column(values: list[np.ndarray]) -> np.ndarray:
        return np.array(values, dtype=np.int64).reshape(-1, len(COLUMNS))

    alone = [(r.grid == UNCHANGED) & ~np.isnan(r.positions) for r in said]
    return Tally(
        corrections=per_column([r.correction.sum(axis=0) for r in said]),
        position_corrections=per_column([(r.correction & a).sum(axis=0) for r, a in zip(said, alone)]),
        positions_alone=per_column([a.sum(axis=0) for a in alone]),
        position_histogram=position_histogram([r.positions for r in said]),
        crossing_lateral_m=np.array([w.crossing_lateral_m for w in withheld], dtype=np.float64),
        crossing_vertical_m=np.array([w.crossing_vertical_m for w in withheld], dtype=np.float64),
        decoy=np.array([batch.readings[j].checks["decoy"]["reason"] == ADDED if words.spec.decoy_share else False
                        for j, _ in kept], dtype=bool),
        largest_lateral_m=np.array([largest_m(w.lateral_m) for w in withheld]),
        largest_vertical_m=np.array([largest_m(w.vertical_m) for w in withheld]),
        uncorrected_lateral_m=np.array([uncorrected_m(w.lateral_m, w.uncorrectable[:, 0]) for w in withheld]),
        uncorrected_vertical_m=np.array([uncorrected_m(w.vertical_m, w.uncorrectable[:, 1])
                                         for w in withheld]),
        levelled_off=np.array([int(w.levelled_off.sum()) for w in withheld], dtype=np.int64),
        last_row_lateral_m=np.array([float(abs(w.lateral_m[-1])) for w in withheld]),
        timed_out=np.array([w.timed_out for w in withheld], dtype=bool), outcomes=[w.outcome for w in withheld],
        rows_past_the_end=int(sum(np.isnan(w.vertical_m).sum() for w in withheld)),
        refused=Counter(r.reason for r in results if not isinstance(r, ClosedLoopSentence)),
        shares=Counter(f"{w.ability_share:g}" for w in withheld),
        refused_on_interval=batch.refused_seen,
        lateness_s=np.concatenate([np.zeros(0), *lateness]), outside=outside,
        reused=Counter() if reused is None else reused)


def merge_tallies(parts: list[Tally]) -> Tally:
    """The `Tally` of a split read whole, from those of its parts in order."""
    joined = {name: np.concatenate([getattr(p, name) for p in parts]) for name in (
        "corrections", "position_corrections", "positions_alone", "crossing_lateral_m",
        "crossing_vertical_m", "decoy", "largest_lateral_m", "largest_vertical_m", "uncorrected_lateral_m",
        "uncorrected_vertical_m", "levelled_off", "last_row_lateral_m", "timed_out", "lateness_s")}
    return Tally(**joined, position_histogram=sum(p.position_histogram for p in parts), outcomes=[o for p in parts for o in p.outcomes],
                 rows_past_the_end=sum(p.rows_past_the_end for p in parts),
                 refused=sum((p.refused for p in parts), Counter()),
                 shares=sum((p.shares for p in parts), Counter()),
                 refused_on_interval=sum((p.refused_on_interval for p in parts), Counter()),
                 outside={name: sum(p.outside[name] for p in parts) for name in parts[0].outside},
                 reused=sum((p.reused for p in parts), Counter()))


#: The parts of a band the positions said are counted in (``positions_said``): its quartiles are read to 1/100 of the
#: band, each the lower edge of its part (a position said as the centre of one of 10 parts, 0.05, reads 0.05).
POSITION_BINS = 100
#: The outer parts of a band, each this share of it: positions piled there say a band too coarse
#: (notes/two_tier4_offset_handover.zh.md §4; the outer tenth: one part of a spec with 10).
POSITION_EDGE = 0.1


def position_histogram(positions: list[np.ndarray]) -> np.ndarray:
    """``[4, POSITION_BINS]`` the positions said (not NaN) of every sentence, counted by part of the band (a position
    on a part's lower edge in that part: the ε takes a centre such as 0.95, ×100 = 94.999…, into its own part)."""
    out = np.zeros((len(COLUMNS), POSITION_BINS), dtype=np.int64)
    for p in positions:
        said = ~np.isnan(p)
        parts = np.minimum(np.floor(p[said] * POSITION_BINS + 1e-6).astype(np.int64), POSITION_BINS - 1)
        np.add.at(out, (np.nonzero(said)[1], parts), 1)
    return out


def positions_said(histogram: np.ndarray) -> dict[str, Any]:
    """Each numbered column's positions said (`position_histogram`): how many, the share in each outer part
    (`POSITION_EDGE`), and the quartiles."""
    edge = int(round(POSITION_EDGE * POSITION_BINS))
    out = {}
    for c, column in enumerate(COLUMNS):
        if column == "runway":
            continue
        counts = histogram[c]
        n = int(counts.sum())
        if not n:
            out[column] = {"n": 0}
            continue
        cumulative = np.cumsum(counts)
        quartiles = {f"q{q}": float(np.searchsorted(cumulative, q / 100 * n) / POSITION_BINS) for q in (25, 50, 75)}
        out[column] = {"n": n, "share_near_0": float(counts[:edge].sum() / n),
                       "share_near_1": float(counts[-edge:].sum() / n), **quartiles}
    return out


def _percentiles(values: np.ndarray) -> dict[str, float] | None:
    if not len(values):
        return None
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 90, 95, 99)} | {"max": float(values.max()),
                                                                                   "n": len(values)}


def sealed_summary(counted: Tally) -> dict[str, Any]:
    """What the summary shows of a split of `SEALED_READINGS` at one row interval: the sentences written."""
    return {"sentences": len(counted.outcomes), "readings": "not shown: read once, in the stage's validation readout (D85)"}


def summarise(counted: Tally, excluded: dict[str, int]) -> dict[str, Any]:
    """One split's numbers at one row interval (module docstring), from its `Tally` and the flights its draw did not fly
    (``excluded``, by reason)."""
    corrections = counted.corrections
    lateness = counted.lateness_s
    return {"sentences": len(corrections),
            "without_a_sentence": {"not flown": excluded,
                                   "refused on the row interval": dict(counted.refused_on_interval.most_common()),
                                   "refused by the closed loop": dict(counted.refused.most_common())},
            "correction_words": dict(zip(COLUMNS, corrections.sum(axis=0).tolist())),
            # the rows that say a level class where the target is level, and the sentences with one
            "levelled_off": {"rows": int(counted.levelled_off.sum()),
                             "sentences": int((counted.levelled_off > 0).sum())},
            # of them, the positions said alone under the class in force (the rest say a class)
            "correction_positions_alone": dict(zip(COLUMNS, counted.position_corrections.sum(axis=0).tolist())),
            # every position said alone, corrections or not, and every position said: how many, the share in each
            # outer tenth of the band and the quartiles (to 1/100 of the band, `POSITION_BINS`)
            "positions_alone": dict(zip(COLUMNS, counted.positions_alone.sum(axis=0).tolist())),
            "positions_said": positions_said(counted.position_histogram),
            # the approach crossings' deviations (the evaluation's), on the sentences with one
            "crossing_lateral_abs_m": _percentiles(np.abs(counted.crossing_lateral_m[
                ~np.isnan(counted.crossing_lateral_m)])),
            "crossing_vertical_m": _percentiles(counted.crossing_vertical_m[~np.isnan(counted.crossing_vertical_m)]),
            # the sentences told a decoy runway, by the landing judge's outcome
            "decoy_outcomes": dict(Counter(o for o, d in zip(counted.outcomes, counted.decoy) if d).most_common()),
            "flights_with_a_correction": {column: int((corrections[:, c] > 0).sum())
                                          for c, column in enumerate(COLUMNS)},
            "largest_lateral_m": _percentiles(counted.largest_lateral_m),
            "largest_vertical_m": _percentiles(counted.largest_vertical_m),
            # the errors left where the closed-loop reading makes no correction
            "uncorrected_lateral_m": _percentiles(counted.uncorrected_lateral_m),
            "uncorrected_vertical_m": _percentiles(counted.uncorrected_vertical_m),
            "last_row_lateral_m": _percentiles(counted.last_row_lateral_m),
            # the correctable rows, those outside the tolerance, and of those the rows after which no correction
            # toward the path is in force (a record: the corrections read the errors ahead, `closed_loop` STEP TARGETS)
            "outside_the_tolerance": {name: {"correctable_rows": int(c[0]), "outside": int(c[1]),
                                             "share": float(c[1] / c[0]) if c[0] else None,
                                             "without_a_correction_toward_the_path": int(c[2])}
                                      for name, c in counted.outside.items()},
            "timed_out": int(counted.timed_out.sum()),
            # the sentences by the landing judge's outcome of what the reading flew (for readouts and selection)
            "outcomes": dict(Counter(counted.outcomes).most_common()),
            # the sentences by the share of the executor's ability they were flown at: the spec's, or a larger one
            # where a smaller left the flight refused or not landed (`closed_loop.read_labels`)
            "ability_shares": dict(sorted(counted.shares.items())),
            # the rows past the end of the observed path (no observed height there)
            "rows_past_the_end": counted.rows_past_the_end,
            "heading_word_lateness_s": None if not len(lateness) else {
                "mean": float(lateness.mean()), "n": len(lateness),
                **{f"p{q}": float(np.percentile(lateness, q)) for q in (5, 25, 50, 75, 95)}}}


def read_interval(drawn: replay.Drawn, readings: list[Any], interval_s: float, params: Any, words: Any, *, chunk: int,
                  device: torch.device, split: str = "",
                  reuse: Reuse | None = None) -> tuple[replay.Batch, list[ClosedLoopSentence | Any], Tally]:
    """One split's drawn flights (or a part of them) read in closed loop at one row interval: the batch, every flight's
    result and its `Tally`; with ``reuse``, the reused sentences copied where `Reuse.read` copies them."""
    batch = replay.batch_of(drawn, list(range(len(readings))), readings, interval_s, words)
    if reuse is None:
        results = closed_loop.read_labels(batch, params, words, chunk=chunk, device=device)
        return batch, results, tally(batch, results, words)
    results, counts = reuse.read(batch, split, params, words, chunk=chunk, device=device)
    return batch, results, tally(batch, results, words, Counter(counts))


def part_path(staging: Path, split: str, interval_s: float, part: tuple[int, int]) -> Path:
    """Where a part's closed-loop sentences wait to be put together (`read_part`); a split read whole goes straight
    to its file."""
    k, n = part
    if n == 1:
        return staging / f"{split}_{interval_s:g}s.npz"
    return staging / PARTS / f"{split}_{interval_s:g}s.part{k}.npz"


def read_part(instructions: Path, executor: Path, split: str, part: tuple[int, int], intervals_s: list[float],
              staging: Path, *, chunk: int, device: str, reuse: Reuse | None = None
              ) -> tuple[str, int, tuple[dict[str, Any], Counter], dict[float, Tally], float]:
    """Part ``part`` = ``(k, n)`` of a split (module docstring; ``(0, 1)`` the whole split): its labelled flights drawn
    once (`replay.draw_readings`) and read in closed loop at each of ``intervals_s`` in turn, each interval's sentences
    written (`part_path`) before the next is read (none when no flight keeps one: the tally says why). Returns the split,
    ``k``, the draw's description and exclusions in the order first met (`replay.merge_descriptions`), the tallies by
    interval and the process's peak memory (GB, Linux's ``ru_maxrss`` in KiB)."""
    params, _, words = replay.open_spec(executor, instructions)       # checked by the run that starts the parts
    drawn, readings = replay.draw_readings(instructions, split, words.spec, words, per_airport=0, seed=SEED,
                                           groups=(replay.OWN, replay.STAND_IN), part=part)
    tallies = {}
    for interval_s in intervals_s:
        batch, results, tallies[interval_s] = read_interval(drawn, readings, interval_s, params, words, chunk=chunk,
                                                            device=torch.device(device), split=split,
                                                            reuse=reuse)
        kept = [(j, r) for j, r in enumerate(results) if isinstance(r, ClosedLoopSentence)]
        if kept:
            write_closed_loop(part_path(staging, split, interval_s, part), words.spec,
                              executor_params_sha256=params_sha256(params), row_interval_s=interval_s,
                              start_row=closed_loop.start_row(interval_s),
                              sentences={batch.indices[j]: r for j, r in kept})
        del batch, results, kept
    return (split, part[0], (drawn.description, drawn.excluded_seen), tallies,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)


def join_parts(instructions: Path, staging: Path, split: str, tallies: list[dict[float, Tally]], params: Any,
               words: Any) -> None:
    """A split of ``instructions`` read in parts (``tallies``: each part's, in order): each interval's part files put
    together in order into
    the split's file, as the split read whole writes it, and taken away. Refused unless a part has a file exactly when
    its tally counts a sentence, and the split's file holds every sentence the tallies count."""
    for interval_s in tallies[0]:
        sentences: dict[int, ClosedLoopSentence] = {}
        written = []
        for k, counted in enumerate(tallies):
            path = part_path(staging, split, interval_s, (k, len(tallies)))
            if path.exists() != bool(counted[interval_s].outcomes):
                raise ValueError(f"{path.name}: a part's file is there exactly when its tally counts a sentence")
            if path.exists():
                sentences.update(closed_loop_sentences(instructions, split, interval_s, words.spec, path=path))
                written.append(path)
        if len(sentences) != sum(len(counted[interval_s].outcomes) for counted in tallies):
            raise ValueError(f"{split} {interval_s:g} s: the parts' files do not hold the sentences their tallies count")
        if sentences:
            write_closed_loop(staging / f"{split}_{interval_s:g}s.npz", words.spec,
                              executor_params_sha256=params_sha256(params), row_interval_s=interval_s,
                              start_row=closed_loop.start_row(interval_s), sentences=sentences)
        del sentences
        for path in written:
            path.unlink()


def reading_differs(old: dict[str, Any], params: Any, intervals_s: list[float]) -> str | None:
    """How a closed-loop reading of the executor parameters ``params`` and the row intervals ``intervals_s`` differs
    from the stored reading whose ``summary.json`` is ``old`` (its schema and executor parameters, and ``intervals_s``
    among its row intervals); None when it does not (``--reuse`` and a test artefact are read as the earlier reading
    was)."""
    mine = {"schema": CLOSED_LOOP_SCHEMA, "executor_params_sha256": params_sha256(params)}
    theirs = {"schema": old["schema"], "executor_params_sha256": old["executor_params_sha256"]}
    if mine == theirs and set(intervals_s) <= set(old["row_intervals_s"]):
        return None
    return f"its closed loop {theirs} at {old['row_intervals_s']} s is not this reading's {mine} at {intervals_s} s"


def add_intervals(instructions: Path, staging: Path, stored: dict[str, Any], summary: dict[str, Any], params: Any,
                  words: Any, *, git: dict[str, Any], checks: dict[str, Any]) -> None:
    """Put the row intervals read into ``staging`` (``summary``: this reading's) beside those of the stored closed-loop
    reading of ``instructions`` (``stored``: its ``summary.json``; module docstring, ROW INTERVALS ADDED LATER): refused
    unless each split drew the stored reading's flights; their reference written; then the files moved in, the stored
    reference's ``reference.json``, `ADDITIONS` and, last, ``summary.json`` written with them, and ``staging`` removed."""
    target = instructions / CLOSED_LOOP_DIRECTORY
    if list(summary["splits"]) != list(stored["splits"]):
        raise SystemExit(f"this reading's splits {list(summary['splits'])} are not the stored {list(stored['splits'])}")
    for split, one in summary["splits"].items():
        if one["drawn"] != stored["splits"][split]["drawn"]:
            raise SystemExit(f"{split}: the flights drawn are not those of the stored reading (the data moved); "
                             "read the closed loop whole into a new artefact")
    added = summary["row_intervals_s"]
    conformance_dir = staging / closed_loop.CONFORMANCE
    closed_loop.write_reference(instructions, params, words, added, git=git, target=conformance_dir)
    reference = json.loads((target / closed_loop.CONFORMANCE / "reference.json").read_text(encoding="utf-8"))
    new_reference = json.loads((conformance_dir / "reference.json").read_text(encoding="utf-8"))
    keys = ("schema", "spec_sha256", "executor_params_sha256", "split", "per_airport", "go_around_per_airport", "seed")
    if any(reference[k] != new_reference[k] for k in keys):
        raise SystemExit("the stored reference was drawn otherwise than this reading's; read the closed loop whole")
    reference["intervals"].update(new_reference["intervals"])
    merged = copy.deepcopy(stored)
    merged["row_intervals_s"] = stored["row_intervals_s"] + added
    for split, one in summary["splits"].items():
        merged["splits"][split]["intervals"].update(one["intervals"])
    additions = json.loads((target / ADDITIONS).read_text()) if (target / ADDITIONS).exists() else []
    additions.append({"row_intervals_s": added, "written_utc": summary["written_utc"], "git": git, "checks": checks})
    for path in sorted(staging.glob("*.npz")):
        path.rename(target / path.name)
    for path in sorted(conformance_dir.glob("*.npz")):
        path.rename(target / closed_loop.CONFORMANCE / path.name)
    write_json_atomic(target / closed_loop.CONFORMANCE / "reference.json", reference)
    write_json_atomic(target / ADDITIONS, additions)
    write_json_atomic(target / "summary.json", merged)
    (conformance_dir / "reference.json").unlink()
    conformance_dir.rmdir()
    staging.rmdir()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True, help="the executor spec directory")
    parser.add_argument("--row-interval-s", type=float, nargs="+", default=None,
                        help="the row intervals of the ablation (vocabulary §4.8, D25: 2, 4, 8 s)")
    parser.add_argument("--check", action="store_true", help="run the conformance checks (labeller, executor, closed loop) against the artefact; write nothing")
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1,
                        help="the parts of the splits read in up to this many processes (module docstring)")
    parser.add_argument("--parts", type=int, default=1,
                        help="every split read in this many parts, each drawn and read by itself (module docstring)")
    parser.add_argument("--reuse", type=Path, default=None,
                        help="an artefact whose closed-loop sentences are copied where no airframe changed (docstring)")
    parser.add_argument("--check-per", type=int, default=100,
                        help="with --reuse: copied flights flown again as a check at each split and row interval")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.parts < 1:
        parser.error("--workers and --parts must be at least 1")
    instructions = repo_path(args.instructions)
    executor = repo_path(args.executor)
    if args.check:
        closed_loop.require_conforming_closed_loop(instructions, executor)        # refused by name on a difference
        print("conforming")
        return 0
    git = git_state()
    if git["dirty"]:
        parser.error("the tree has uncommitted changes; the closed-loop reading is written at a commit (it records it)")
    params, record, words = replay.open_executor(executor, instructions)
    if args.row_interval_s is None:
        parser.error("--row-interval-s is required to write the closed-loop reading")
    for interval in args.row_interval_s:
        interval_rows(interval, words.spec.step_s)                      # refused unless it divides 16 s
    reuse = None
    if args.reuse is not None:
        reused_dir = repo_path(args.reuse)
        old = json.loads((reused_dir / CLOSED_LOOP_DIRECTORY / "summary.json").read_text())
        differs = reading_differs(old, params, args.row_interval_s)
        if differs or args.check_per < 1:
            parser.error(f"--reuse {reused_dir.name}: {differs or '--check-per < 1'}")
        differ = [name for name in SAME_FILES if not filecmp.cmp(reused_dir / name, instructions / name, shallow=False)]
        if differ:
            parser.error(f"--reuse {reused_dir.name}: its {', '.join(differ)} differ from this artefact's")
        reuse = Reuse(reused_dir, frozenset().union(*(changed_types(head) for head in reading_commits(reused_dir))),
                      args.check_per)
    if len(set(args.row_interval_s)) != len(args.row_interval_s):
        parser.error(f"--row-interval-s {args.row_interval_s} names a row interval twice")
    source = opened_from(instructions)
    if source is not None:                  # a test artefact: read as its source was read, checked by its reference
        if reuse is not None:
            parser.error("--reuse reads a development artefact's closed loop; a test artefact is read whole")
        differs = reading_differs(json.loads((source / CLOSED_LOOP_DIRECTORY / "summary.json").read_text()), params,
                                  args.row_interval_s)
        if differs:
            parser.error(f"a test artefact of {source.name}: {differs}")
        closed_loop.require_conforming_closed_loop(instructions, executor)   # its source's reference, before
    target = instructions / CLOSED_LOOP_DIRECTORY
    stored = None                                          # the reading the row intervals are added to (docstring)
    if target.exists():
        stored = json.loads((target / "summary.json").read_text())
        held = sorted(set(args.row_interval_s) & set(stored["row_intervals_s"]))
        if held:
            parser.error(f"{target} holds the row intervals {held} s already; a closed-loop reading is never "
                         f"overwritten (ask only for row intervals to add)")
        if source is not None or reuse is not None:
            parser.error("row intervals are added only to a development artefact's closed loop read whole: not to a "
                         "test artefact, not with --reuse")
        mine = (CLOSED_LOOP_SCHEMA, record["sha256"], params_sha256(params))
        theirs = (stored["schema"], stored["executor_spec_sha256"], stored["executor_params_sha256"])
        if mine != theirs:
            parser.error(f"{target} was read as (schema, executor spec, parameters) {theirs}, this reading is {mine}: "
                         "row intervals are added only to a reading of the same executor spec")
        changed = frozenset().union(*(changed_types(head) for head in reading_commits(instructions)))
        if changed:
            parser.error(f"{target}: the airframes of {sorted(changed)} changed since the stored reading was read; "
                         "read the closed loop whole into a new artefact")
        # the code reads the stored reference as it was read; its checks go into the addition's record
        record = closed_loop.require_conforming_closed_loop(instructions, executor)[1]
    staging = instructions / f".{CLOSED_LOOP_DIRECTORY}.writing-{os.getpid()}"
    staging.mkdir()
    started = time.perf_counter()
    summary: dict[str, Any] = {"schema": CLOSED_LOOP_SCHEMA, "written_utc": utc_now(), "git": git,
                               "executor": executor.relative_to(REPO_ROOT).as_posix()
                               if executor.is_relative_to(REPO_ROOT) else str(executor),
                               "executor_spec_sha256": record["sha256"], "executor_params_sha256": params_sha256(params),
                               "checks": record["checks"], "row_intervals_s": args.row_interval_s,
                               "splits": {}}
    if reuse is not None:
        summary["reused"] = {"artefact": reuse.directory.relative_to(REPO_ROOT).as_posix()
                             if reuse.directory.is_relative_to(REPO_ROOT) else str(reuse.directory),
                             "changed_types": sorted(reuse.changed), "check_per": reuse.check_per}
    splits = artefact_splits(instructions)
    if source is not None:
        summary["reference_from"] = source.relative_to(REPO_ROOT).as_posix() if source.is_relative_to(REPO_ROOT) \
            else str(source)
    parts = {split: args.parts for split in splits}
    tasks = [(split, (k, parts[split])) for split in splits for k in range(parts[split])]   # train, the largest, first
    done: dict[str, dict[int, tuple[tuple[dict[str, Any], Counter], dict[float, Tally]]]] = {split: {} for split in splits}
    intervals = list(args.row_interval_s)
    if any(n > 1 for n in parts.values()):
        (staging / PARTS).mkdir()

    def finished(split: str, k: int, drawn: tuple[dict[str, Any], Counter], tallies: dict[float, Tally],
                 peak_gb: float) -> None:
        done[split][k] = (drawn, tallies)
        name = split if parts[split] == 1 else f"{split} part {k + 1} of {parts[split]}"
        print(f"{name}: {drawn[0]['flights']} flights, peak {peak_gb:.1f} GB, {time.perf_counter() - started:.0f}s",
              flush=True)

    if args.workers == 1:
        for split, part in tasks:
            finished(*read_part(instructions, executor, split, part, intervals, staging, chunk=args.chunk,
                                device=args.device, reuse=reuse))
    else:
        options = dict(POOL_OPTIONS)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context(options.pop("start_method")),
                                 **options) as pool:
            futures = {pool.submit(read_part, instructions, executor, split, part, intervals, staging, chunk=args.chunk,
                                   device=args.device, reuse=reuse): (split, part) for split, part in tasks}
            for future in as_completed(futures):
                try:
                    finished(*future.result())
                except BaseException as error:                    # stop the parts not yet started, name the part
                    pool.shutdown(wait=False, cancel_futures=True)
                    split, (k, n) = futures[future]
                    raise SystemExit(f"the split {split} (part {k + 1} of {n}) failed: {error!r}") from error
    for split in splits:
        if parts[split] > 1:
            join_parts(instructions, staging, split, [done[split][k][1] for k in range(parts[split])], params, words)
        drawn = replay.merge_descriptions([done[split][k][0] for k in range(parts[split])])
        tallied = {interval: merge_tallies([done[split][k][1][interval] for k in range(parts[split])])
                   for interval in intervals}
        if split in SEALED_READINGS:                       # the val / test days: written and counted, never read here
            numbers = {interval: sealed_summary(counted) for interval, counted in tallied.items()}
            drawn = {"flights": drawn["flights"], "readings": numbers[intervals[0]]["readings"]}
            for interval, one in numbers.items():
                print(f"{split} {interval:g} s: {one['sentences']} sentences written (readings not shown, D85)",
                      flush=True)
        else:
            numbers = {interval: summarise(counted, drawn["excluded"]) for interval, counted in tallied.items()}
            for interval, one in numbers.items():
                print(f"{split} {interval:g} s: {one['sentences']} sentences, corrections {one['correction_words']}, "
                      f"without a sentence {one['without_a_sentence']}, outcomes {one['outcomes']}, shares {one['ability_shares']}", flush=True)
        if reuse is not None:                              # counts only: no reading of a sealed split
            for interval in intervals:
                numbers[interval]["reused"] = {k: tallied[interval].reused[k] for k in ("copied", "flown_again",
                                                                                         "checked")}
        summary["splits"][split] = {"drawn": drawn, "intervals": {
            f"{interval:g}": numbers[interval] for interval in intervals}}
    if any(n > 1 for n in parts.values()):
        (staging / PARTS).rmdir()
    if stored is not None:
        add_intervals(instructions, staging, stored, summary, params, words, git=git, checks=record["checks"])
    else:
        write_json_atomic(staging / "summary.json", summary)
        if source is None:
            closed_loop.write_reference(instructions, params, words, args.row_interval_s, git=git,
                                        target=staging / closed_loop.CONFORMANCE)
        staging.rename(target)
    checked = closed_loop.check(source or instructions, params, words)
    if not checked.passed:
        raise SystemExit(f"the code that wrote the reference reads it otherwise: {checked.mismatches}")
    print(f"→ {target} (its reference read again: {checked.flights} flights, largest state difference "
          f"{checked.largest_state_difference_m:.2g} m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
