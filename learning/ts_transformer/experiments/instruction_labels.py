"""Instruction labelling, step 3: label every flight of every split into its instruction sequence (its sentence).

The labeller reads every flight of every split (train, select, val) into its labelled instruction sequence with the
vocabulary spec of step 2, and writes the sentences and the readout.

A test artefact (`artefact.TEST_OPENING`) holds the test split alone: it is labelled the same way, and its labeller
reference is its source's (no conformance is written; the test days are sealed, so its readout gives counts only).

Writes ``sentences_{train,select,val}.npz`` (a test artefact: ``sentences_test.npz``), ``labels.json``, ``readout.json`` and ``readout.md`` into the signals
directory, never over an existing file. For a split of `SEALED_READINGS` the readout and the printed text give only the
counts. In the same run it writes the conformance reference of the labeller, ``conformance/``
(`labeller.conformance`: a fixed sample of the train flights and what this code read), so that the run that writes
the sentences also writes what pins them. Every later process that uses the labeller on the artefact runs the check
against this reference first (`require_conforming_labeller`). The candidate runways are the artefact's own
``candidates.json`` (written with the signals).

    python learning/run_ts.py instruction_labels --dir outputs/learning/POOLED/instruction_language/<name>

Design: vocabulary.md §4.7 (D70, D73); outline.md (D85).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from labeller import conformance
from vocabulary.airport import AirportGeometry
from labeller.artefact import (
    load_winds,
    READ_SPLITS,
    SEALED_READINGS,
    artefact_splits,
    load_candidates,
    load_signals,
    load_spec,
    opened_from,
    refused_label,
    write_labels,
    write_sentences,
)
from labeller.decoy_roster import load_decoys
from labeller.read import read_flight
from vocabulary.records import Refused
from labeller.readout import class_usage, flight_record, summarise
from vocabulary.spec import VocabularySpec
from vocabulary.words import COLUMNS, Words
from io_utils import utc_now, write_json_atomic
from ts_transformer.repo_layout import git_state
from data_roots import repo_path

CHUNK = 1000


def _label(flights: list[Any], spec_data: dict[str, Any], geometry_data: dict[str, Any], directory: Path
           ) -> list[tuple[str, Any, dict[str, Any]]]:
    spec = VocabularySpec.from_dict(spec_data)
    words = Words(spec)
    geometries = {code: AirportGeometry.from_dict(data) for code, data in geometry_data.items()}
    results = []
    winds, decoys = load_winds(directory, spec), load_decoys(directory, spec)
    for flight in flights:
        geometry = geometries[flight.airport]
        try:
            reading = read_flight(flight, geometry, spec, words, wind=winds.of(flight.airport),
                                  decoys=decoys.of(flight.dataset_id))
        except Refused as refusal:
            results.append(("refused", conformance.refused_record(flight.dataset_id, refusal),
                            refused_label(flight, refusal)))
            continue
        record = flight_record(reading, words)
        reading.checks = {"turning_deg": reading.checks["turning_deg"]}   # what the stratum of the sentence file reads
        results.append(("labelled", reading, record))
    return results


def _fmt(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f} %"


def shown(summary: dict[str, Any]) -> dict[str, Any]:
    """What the readout shows of the numbers of each split (``readout.json``, ``readout.md``, the printed text): for a
    split of `SEALED_READINGS` only its counts, the flights labelled and refused."""
    return {split: ({"labelled": numbers["labelled"], "refused": numbers["refused"],
                     "readings": "not shown: read once, in the stage's validation readout (D85)"}
                    if split in SEALED_READINGS else numbers)
            for split, numbers in summary.items()}


def render(summary: dict[str, Any], spec: VocabularySpec) -> str:
    """``readout.md`` of the numbers the readout shows (`shown`)."""
    lines = [f"# 指令标注读数（spec `{spec.sha256[:12]}`，{spec.reading_rule}）", ""]
    lines += ["## 1 完整性", "", "| 划分 | 成功 | 拒绝 |", "|---|---|---|"]
    read = [split for split in READ_SPLITS if split in summary]
    for split, s in summary.items():
        lines.append(f"| {split} | {s['labelled']} | {s['refused']} |")
    lines += ["", f"{' + '.join(s for s in SEALED_READINGS if s in summary)}：只列数目，不列读数（D85）。",
              "", f"拒绝原因（{' + '.join(read) or '—'}）：", ""]
    reasons: dict[str, int] = {}
    for split in read:
        for reason, count in summary[split]["refusal_reasons"].items():
            reasons[reason] = reasons.get(reason, 0) + count
    lines += [f"- {reason}：{count}" for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1])] or ["- 无"]

    def group_rows(title: str, groups: dict[str, dict[str, Any]]) -> list[str]:
        out = ["", f"### {title}", "",
               "| 组 | 架次 | 每架指令 均值 / p95 | 跑道 | 航向 | 高度 | 速度 | 只说位置：航向 / 高度 / 速度 | 非沉默步 | "
               "截获前转过的角度 p50 / p95 | 在入口处截断 | 复飞（架次 / 词） | 复飞时：该进近有截获 / 之后换跑道 / 最低点过了入口 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, g in groups.items():
            w, t = g["words_per_flight"], g["turning_deg"]
            out.append(f"| {name} | {g['flights']} | {_fmt(g['instructions_per_flight'].get('mean'))} / "
                       f"{_fmt(g['instructions_per_flight'].get('p95'), 0)} | "
                       + " | ".join(_fmt(w[c].get("mean"), 2) for c in ("runway", "heading", "altitude", "speed"))
                       + " | " + " / ".join(_fmt(g["positions_alone_per_flight"][c].get("mean"), 1)
                                            for c in ("heading", "altitude", "speed"))
                       + f" | {_pct(g['non_silent_step_share'])} | {_fmt(t.get('p50'), 0)} / {_fmt(t.get('p95'), 0)} | "
                       f"{_pct(g['cut_at_crossing_share'])} | {g['go_arounds']['flights']} / {g['go_arounds']['words']} | "
                       + " / ".join(str(g['go_arounds'][k]) for k in ("captured", "other_runway", "past_threshold"))
                       + " |")
        return out

    def envelope_rows(title: str, groups: dict[str, dict[str, Any]]) -> list[str]:
        out = ["", f"### {title}", "",
               "| 组 | 航向词包含：整条 / 逐行（容差 ±4.5°） | 截获时离入口 p5 / p50 (km) | 高度词包含 | 高度逐行 | "
               "管子末宽 p50 / p95 (m) | 速度词包含 | 速度带内逐行（±5 m/s） |",
               "|---|---|---|---|---|---|---|---|"]
        for name, g in groups.items():
            h, a, v, d = g["heading"], g["altitude"], g["speed"], g["capture_before_threshold_m"]
            out.append(f"| {name} | {_pct(h['contained_share'])} / {_pct(h['row_share'])} | "
                       f"{_fmt(d['p5'] / 1000, 1)} / {_fmt(d['p50'] / 1000, 1)} | "
                       f"{_pct(a['contained_share'])} | {_pct(a['row_share'])} | "
                       f"{_fmt(a['tube_width_end_m'].get('p50'), 0)} / {_fmt(a['tube_width_end_m'].get('p95'), 0)} | "
                       f"{_pct(v['contained_share'])} | {_pct(v['band_row_share'])} |")
        return out

    for split in read:
        s = summary[split]
        lines += ["", f"## {split}", ""]
        lines += group_rows("句子长度（第 0 步之后的指令数，每架）",
                            {"全部": s["all"], **s["by_stratum"], **s["by_airport"]})
        lines += envelope_rows("包络：包含率与宽度", {"全部": s["all"], **s["by_stratum"], **s["by_airport"]})
    if "train" not in summary:
        return "\n".join(lines) + "\n"
    lines += ["", "## 类别使用（train，含第 0 步）", "", "| 列 | 类别数 | 用到 | 少于 10 次 | 最少一类的次数 |", "|---|---|---|---|---|"]
    for column, u in summary["train"]["class_usage"].items():
        lines.append(f"| {column} | {u['classes']} | {u['used']} | {u['rare_under_10']} | {u['min_used']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--dir", type=Path, required=True, help="the directory instruction_signals and instruction_spec wrote")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    directory = repo_path(args.dir)
    splits = artefact_splits(directory)
    for name in (*(f"sentences_{split}.npz" for split in splits), "labels.json", "readout.json", "readout.md"):
        if (directory / name).exists():
            parser.error(f"{directory / name} exists; an instruction artefact is never overwritten")
    if (directory / conformance.DIRECTORY).exists():
        parser.error(f"{directory / conformance.DIRECTORY} exists; an instruction artefact is never overwritten")
    started = time.perf_counter()
    source = opened_from(directory)
    if source is not None:          # the test days are labelled by the labeller that labelled the source
        checked = conformance.require_conforming_labeller(source)
        print(f"checks: the labeller reads {checked.flights} reference flights of {source.name} as they were read",
              flush=True)
    spec = load_spec(directory)
    words = Words(spec)
    geometry_data = {code: geometry.to_dict() for code, geometry in load_candidates(directory).items()}

    summary: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for split in splits:
            flights = load_signals(directory, split)
            futures = [pool.submit(_label, flights[i: i + CHUNK], spec.to_dict(), geometry_data, directory) for i in range(0, len(flights), CHUNK)]
            readings, indices, records, refusals = [], [], [], []
            outcomes: list[dict[str, Any]] = []          # every flight's conformance record, in signal order
            labelled: list[Any] = []                     # every flight's reading, None where refused
            for chunk, future in enumerate(futures):
                for offset, (status, reading, record) in enumerate(future.result()):
                    if status == "labelled":
                        readings.append(reading)
                        indices.append(chunk * CHUNK + offset)
                        records.append(record)
                        outcomes.append(conformance.labelled_record(reading))
                        labelled.append(reading)
                    else:
                        refusals.append(record)
                        outcomes.append(reading)             # the refusal's conformance record
                        labelled.append(None)
            print(f"  {split}: {len(readings)} labelled, {len(refusals)} refused, "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
            if not readings:
                raise SystemExit(f"no {split} flight was labelled ({len(refusals)} refused): nothing to write")
            write_sentences(directory, split, spec, readings, indices)
            if split == conformance.SPLIT:                    # the reference, in the run that writes what it pins
                conformance.write_reference(directory, flights, outcomes, labelled, git=git_state())
            summary[split] = {**summarise(records, refusals),
                              "class_usage": class_usage(np.concatenate([r.words for r in readings]), words)}
            labels[split] = {"labelled": records, "refused": refusals}
    write_labels(directory, spec, labels, git_state())
    write_json_atomic(directory / "readout.json", {"spec_sha256": spec.sha256, "written_utc": utc_now(),
                                                   "columns": list(COLUMNS), "elapsed_s": time.perf_counter() - started,
                                                   **shown(summary)})
    text = render(shown(summary), spec)
    (directory / "readout.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
