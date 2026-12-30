"""Instruction labeller, step 1: read the development flights into per-step signals, split BY OPERATING DAY.

The day split is the committed deal (`data.day_split.pinned_day_split`) of the operating days of every harvested
airport's assigned landings into test / val / select / train; a harvest whose days differ from it is refused. A flight
belongs to the day it lands on. The flights are the live harvest's eligible arrivals on the development days (a test
day's flights are never opened — only counted from the roster), built by the ts data plane (`build_series`
under the default `SeriesSettings`, kept by `long_enough`, so the population and preprocessing are the one-tier models'
own; its state output keeps every flight, `all-flights`, those whose type has no aircraft dynamics
included, since the labeller reads kinematics only) and projected into each airport's frame
(`labeller.signals`). The rows are on the UTC clock's whole multiples of the step
(`data.series.on_utc_steps`): every flight's first row is the
first even second at or after its first kept sample, and its ``entry_time_utc`` is that row's — so a row
of any two flights at the same step is at the same time. The candidate runways are every runway end of the airport that
publishes a vertical path — a threshold crossing height, a glidepath and a decision altitude (the landing judge's
decision-altitude check, `labeller.airport.vertical_path`), each with the evaluation's
assessment context of its runway end (the judge's landing verdict reads it) — in the configuration and CIFP the
harvest and the evaluator read by default (`evaluation.cli.DEFAULT_CONFIG`, `DEFAULT_CIFP`), with or without arrivals:
no flight decides a candidate. Beside them go every runway end the harvest builds. They go into ``candidates.json``,
and nothing later reads the CIFP. A flight that landed on a runway end that is no candidate is refused by name and
counted (``counts.<split>.not_a_candidate``, by runway). Writes ``signals_{train,select,val}.npz``, ``signals.json``
(with the day split) and ``candidates.json`` into a NEW directory.

``--list-candidates`` builds nothing: for each airport, its candidates and the runway ends with arrivals that are no
candidate (their flights would be refused), each with its eligible arrivals by split — the test days' only counted, from
the roster — written as JSON to ``--out``. No former rule is kept here: a comparison with an earlier artefact is a
readout's.

``--open-test <artefact>`` (the user, 2026-11-07: the paper's comparison is read on the test days) builds the TEST
artefact of a development artefact instead: the test days' flights alone, with ``test_opening`` naming the source in
``signals.json`` (`artefact.TEST_OPENING`), from the source's harvest, under its build configuration and with its
candidates.json copied byte for byte, refused unless the harvest builds the same candidates today, the label of the
runway width's source apart (`SOURCE_LABEL`, renamed by TD29; the difference recorded in ``test_opening``; the user,
2026-11-07). The spec is kept by ``instruction_spec --spec-from <source>``.

``--open-test <artefact> --held-out KAUS`` (the user, 2026-11-09: "kaus的数据可以都作为测试集 也要有多机窗口") builds a
held-out airport's test artefact of the development artefact instead (`artefact.HELD_OUT`): every eligible arrival of
the airport's harvest in the held-out root (`data_roots.HELD_OUT_HARVEST_ROOT`, never the live root) in the test split,
refused unless the harvest's operating days are the airport's committed deal (`scenes.held_out_split`, D158; the deal goes
into ``test_opening``). Under the source's build configuration and day split; its candidates the airport's own, built
from the configuration and CIFP of every artefact (`evaluation.cli`). The spec is kept by ``instruction_spec
--spec-from <source>``, as a test artefact's.

    python learning/run_ts.py instruction_signals --out outputs/learning/POOLED/instruction_language/<name>
    python learning/run_ts.py instruction_signals --open-test <source artefact> --out <a new directory>
    python learning/run_ts.py instruction_signals --open-test <source artefact> --held-out KAUS --out <a new directory>
    python learning/run_ts.py instruction_signals --list-candidates --out <scratch>/candidates.json

Design: vocabulary.md §4.2, §5.8 (D61, D78); prior.md §3.3; multi_control.md §2.1; outline.md (D55).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from aircraft.performance_index import performance_index_identity
from evaluation.cli import DEFAULT_CIFP, DEFAULT_CONFIG
from trajectory_data_process.harvest.airports import load_airport
from scenes.day_split import (
    DAY_SPLITS,
    PINNED_DAY_SPLIT,
    DaySplit,
    harvest_operating_days,
    landing_day,
    pinned_day_split,
)
from scenes.held_out_split import PINNED_HELD_OUT_SPLITS, HeldOutSplit, pinned_held_out_split
from ts_transformer.data.data_provenance import arrival_data_provenance
from ts_transformer.data.lateral_eligibility import default_lateral_pass_roster_path
from ts_transformer.data.series_settings import SeriesSettings
from ts_transformer.data.splits import (
    FLIGHT_SPLIT_SEED, SPLIT_ASSIGNMENT_METHOD, TEST_FRACTION, VAL_FRACTION, split_name_for_dataset_id,
)
from vocabulary.airport import AirportGeometry
from labeller.airport import airport_geometry
from labeller.artefact import (
    CANDIDATES_SCHEMA,
    HELD_OUT,
    SPLITS,
    TEST_OPENING,
    TEST_SPLIT,
    keep_candidates,
    load_day_split,
    write_candidates,
    write_signals,
)
from io_utils import file_sha256, utc_now, write_json_atomic
from data_roots import HELD_OUT_HARVEST_ROOT
from ts_transformer.repo_layout import (
    REPO_ROOT, arrival_manifest_path, discover_k_airports, git_state, repo_relative, tracks_manifest_path,
)

CHUNK = 500


def eligible_arrivals(provenance: dict[str, Any], manifests: dict[str, Path], days: DaySplit
                      ) -> list[tuple[str, str, str, str]]:
    """Every eligible arrival as ``(split, airport, flight_key, runway)``, its split the one of the day it lands on — read
    from the arrival rosters (``manifests``: airport → its arrivals manifest), no track opened (``--list-candidates``)."""
    out = []
    for entry in provenance["manifests"]:
        rows = {row["flight_key"]: row
                for row in json.loads(manifests[entry["airport"]].read_text(encoding="utf-8"))["records"]}
        for record in entry["source_records"]:
            row = rows[record["flight_key"]]
            out.append((days.split_of(landing_day(row["landing_time_utc"])), entry["airport"], record["flight_key"],
                        str(row["runway"]).upper()))
    return out


def keys_by_day(provenance: dict[str, Any], manifests: dict[str, Path], days: DaySplit) -> dict[str, list[str]]:
    """The eligible arrivals' airport-qualified keys by the split of the day they land on — read from
    the arrival rosters' landing times (``manifests``: airport → its arrivals manifest), no track opened."""
    result: dict[str, list[str]] = {split: [] for split in DAY_SPLITS}
    for entry in provenance["manifests"]:
        landing = {row["flight_key"]: row["landing_time_utc"]
                   for row in json.loads(manifests[entry["airport"]].read_text(encoding="utf-8"))["records"]}
        for record in entry["source_records"]:
            day = landing_day(landing[record["flight_key"]])
            result[days.split_of(day)].append(f"{entry['airport']}:{record['flight_key']}")
    return result


def held_out_keys(provenance: dict[str, Any], operating_days: set[str], deal: HeldOutSplit) -> dict[str, list[str]]:
    """A held-out airport's test artefact's keys (``--held-out``): every eligible arrival (``provenance``) in the test
    split, refused unless the airport's harvest's operating days (``operating_days``) are its committed deal's — no day
    new, none gone."""
    if operating_days != deal.listed:
        raise ValueError(f"{deal.airport}'s harvest's operating days are not its committed deal's: "
                         f"{sorted(operating_days - deal.listed)} new, {sorted(deal.listed - operating_days)} gone")
    return {TEST_SPLIT: [f"{entry['airport']}:{record['flight_key']}" for entry in provenance["manifests"]
                         for record in entry["source_records"]]}


def runway_ends_from() -> dict[str, str]:
    """The runway configuration and CIFP the candidates and runway ends come from, by path and sha256 (information)."""
    return {"config": str(DEFAULT_CONFIG), "config_sha256": file_sha256(DEFAULT_CONFIG),
            "cifp": str(DEFAULT_CIFP), "cifp_sha256": file_sha256(DEFAULT_CIFP)}


def candidate_listing(geometries: dict[str, AirportGeometry], arrivals: list[tuple[str, str, str, str]]
                      ) -> dict[str, Any]:
    """For each airport (``--list-candidates``): its candidates and the runway ends with arrivals that are no candidate,
    each with its eligible arrivals by split (``arrivals``: `eligible_arrivals`)."""
    counts: Counter = Counter((airport, runway, split) for split, airport, _key, runway in arrivals)
    out = {}
    for airport in sorted(geometries):
        candidates = {c.ident for c in geometries[airport].candidates}
        landed = {runway for _split, at, _key, runway in arrivals if at == airport}
        out[airport] = {name: {ident: {split: counts[(airport, ident, split)] for split in DAY_SPLITS}
                               for ident in sorted(ends)}
                        for name, ends in (("candidates", candidates), ("not_candidates", landed - candidates))}
    return out


#: The seed of a smoke build's sample: the same flights at every run.
LIMIT_SEED = 1337


def build_jobs(keys: dict[str, list[str]], manifests: dict[str, Path], limit: int,
               splits: tuple[str, ...] = SPLITS) -> list[tuple[str, str, str, list[str]]]:
    """The chunks to build: ``(split, airport, manifest, keys)`` of ``splits``: the development splits — a test day's
    key never reaches a worker — or the test split alone (``--open-test``). ``limit``: a random sample of N flights per
    airport and split, `LIMIT_SEED` (random, since the first N of the sorted keys share a callsign prefix; 0: all)."""
    jobs = []
    for split in splits:
        for airport, manifest in manifests.items():
            mine = sorted(k for k in keys[split] if k.startswith(f"{airport}:"))
            if limit:
                drawn = np.random.default_rng(LIMIT_SEED).permutation(len(mine))[:limit]
                mine = [mine[i] for i in sorted(drawn.tolist())]
            for start in range(0, len(mine), CHUNK):
                jobs.append((split, airport, str(manifest), mine[start: start + CHUNK]))
    return jobs


def long_enough(series: Any, config: SeriesSettings) -> bool:
    """Whether a built flight is kept: it has ``seq_len`` observed rows and one supervision row after them.

    This is the one-tier models' shortest flight under the default settings (one window: a lookback of ``seq_len``
    rows and a remainder). The artefact's population was built by this rule and stays so."""
    return min(series.n_samples, series.n_supervision_samples - 1) >= config.seq_len


def _build(geometry_data: dict[str, Any], manifest: str, keys: list[str]
           ) -> tuple[list[Any], dict[str, Any], int, Counter, Counter, Counter]:
    """One chunk of one airport: flight dicts → series → the series `long_enough` → signals, with the
    types and the flights without aircraft dynamics counted over the flights that become signals (the build report's
    counts include flights `long_enough` drops), and the usable flights that landed on no candidate, by runway,
    refused."""
    from ts_transformer.data.series import build_series, load_flight_dicts, on_utc_steps
    from labeller.signals import signals_from_series

    config = SeriesSettings()
    geometry = AirportGeometry.from_dict(geometry_data)
    flights = load_flight_dicts([manifest], include_flight_keys=set(keys), verbose=False)
    built, report = build_series(flights, config, row_start=on_utc_steps(config.dt_s))
    usable = [item for item in built if long_enough(item, config)]
    candidates = {c.ident for c in geometry.candidates}
    landed = [str(item.scenario.source["runway"]).upper() for item in usable]
    not_candidate = Counter(runway for runway in landed if runway not in candidates)
    kept = [item for item, runway in zip(usable, landed) if runway in candidates]
    typecodes = Counter(str(item.scenario.source["resolved_typecode"] or "unresolved") for item in kept)
    without_dynamics = Counter(str(item.scenario.source["no_dynamics_reason"])
                               for item in kept if not item.scenario.has_dynamics)
    return ([signals_from_series(item, geometry) for item in kept], report.to_dict(), len(built) - len(usable),
            typecodes, without_dynamics, not_candidate)


#: The one field of a candidate's evaluation context in which a test artefact's source may differ from the candidates the
#: harvest builds today (the user, 2026-11-07): the label of the runway width's source, renamed by TD29 (2026-11-04,
#: ``faa_nasr_apt_rwy`` → ``faa_cifp_runway_record``) with every width the same. The test artefact keeps its source's
#: candidates.json byte for byte and records the difference (`label_differences`).
SOURCE_LABEL = "runway_source"


def _labels_apart(candidates: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """A candidates file's content without `SOURCE_LABEL`, and that label of each candidate (``<airport> <ident>``)."""
    content = json.loads(json.dumps(candidates))
    labels = {}
    for code, airport in content["airports"].items():
        for candidate in airport["candidates"]:
            labels[f"{code} {candidate['ident']}"] = candidate["evaluation"].pop(SOURCE_LABEL)
    return content, labels


def label_differences(source: Path, geometry_data: dict[str, Any]) -> dict[str, Any] | None:
    """How the `SOURCE_LABEL` of ``source``'s candidates differs from the candidates the harvest builds today
    (``geometry_data``): ``{"field", "source", "today", "candidates"}`` (the labels found on each side and the
    candidates that differ), or None when every label is the same."""
    _, theirs = _labels_apart(json.loads((source / "candidates.json").read_text(encoding="utf-8")))
    _, today = _labels_apart({"schema": CANDIDATES_SCHEMA, "airports": dict(sorted(geometry_data.items()))})
    differ = sorted(key for key in theirs if theirs[key] != today[key])
    if not differ:
        return None
    return {"field": SOURCE_LABEL, "source": sorted({theirs[key] for key in differ}),
            "today": sorted({today[key] for key in differ}), "candidates": differ}


def test_opening_refused(source: Path, out: Path, config_record: dict[str, Any], geometry_data: dict[str, Any],
                         provenance: dict[str, Any], held_out: bool) -> str | None:
    """Why a test artefact ``out`` of the development artefact ``source`` may not be built today (`--open-test`), or
    None: it is built beside its source (one parent directory), from a source that is not a test artefact, under the
    same build configuration ``config_record``; unless it is a held-out airport's (``held_out``: its own harvest and
    candidates), from the same harvest (each airport's eligible set, ``provenance``) and with the same candidates
    (``geometry_data``, as the harvest builds them today), `SOURCE_LABEL` apart."""
    theirs = json.loads((source / "signals.json").read_text(encoding="utf-8"))
    if source.parent != out.parent:
        return f"a test artefact is built beside its source, not in {out.parent}"
    if TEST_OPENING in theirs:
        return "a test artefact; the test days are opened from a development artefact"
    if theirs["config"] != config_record:
        return f"built under {theirs['config']}, not {config_record}"
    if held_out:
        return None
    eligible = {entry["airport"]: entry["eligibility"]["eligible_set_sha256"] for entry in provenance["manifests"]}
    if {entry["airport"]: entry["eligible_set_sha256"] for entry in theirs["sources"]} != eligible:
        return "built from another harvest (the eligible sets of its airports are not today's)"
    built, _ = _labels_apart({"schema": CANDIDATES_SCHEMA, "airports": dict(sorted(geometry_data.items()))})
    if _labels_apart(json.loads((source / "candidates.json").read_text(encoding="utf-8")))[0] != built:
        return f"its candidates are not the ones the harvest builds today ({SOURCE_LABEL} apart)"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True, help="a new directory (with --list-candidates: a new file)")
    parser.add_argument("--list-candidates", action="store_true",
                        help="build nothing: the candidates and the ends with arrivals that are none, their arrivals by "
                             "split (D78)")
    parser.add_argument("--airports", nargs="+", default=None, help="default: every harvested airport")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--open-test", type=Path, default=None,
                        help="a development artefact: build its test artefact (the test days alone) instead")
    parser.add_argument("--held-out", default=None, choices=sorted(PINNED_HELD_OUT_SPLITS),
                        help="with --open-test: a held-out airport's test artefact (every day of its committed deal)")
    parser.add_argument("--limit", type=int, default=0,
                        help="SMOKE TEST ONLY: a random sample of N flights per airport and split, seed LIMIT_SEED "
                             "(recorded in signals.json)")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    if out.exists():
        parser.error(f"{out} exists; an instruction artefact is never overwritten")
    source = None if args.open_test is None else (args.open_test if args.open_test.is_absolute()
                                                  else REPO_ROOT / args.open_test)
    if source is not None and (args.list_candidates or args.limit):
        parser.error("--open-test builds the whole test split: no --list-candidates, no --limit (the test days are read "
                     "once a model, so no smoke is made of them)")
    if args.held_out is not None and (source is None or args.airports):
        parser.error("--held-out builds a held-out airport's test artefact: with --open-test, without --airports")
    splits = SPLITS if source is None else (TEST_SPLIT,)
    started = time.perf_counter()
    config = SeriesSettings()
    airports = ([args.held_out] if args.held_out is not None
                else sorted(a.upper() for a in (args.airports or discover_k_airports())))
    root = {} if args.held_out is None else {"harvest_root": HELD_OUT_HARVEST_ROOT}
    manifests = {a: arrival_manifest_path(a, **root) for a in airports}
    rosters = {a: default_lateral_pass_roster_path(m) for a, m in manifests.items()}
    provenance = arrival_data_provenance(list(manifests.values()), eligibility_rosters=list(rosters.values()))
    # one committed deal for all airports; the days of EVERY harvested airport must be its days, whichever are read
    days = pinned_day_split()
    harvest = set(harvest_operating_days([tracks_manifest_path(a) for a in discover_k_airports()]))
    if harvest != days.listed:
        parser.error(f"the harvest's operating days are not the pinned day split's ({PINNED_DAY_SPLIT.name}): "
                     f"{sorted(harvest - days.listed)} new, {sorted(days.listed - harvest)} gone — extending the "
                     f"split is a decision, never a re-deal")
    if args.held_out is None:
        keys = keys_by_day(provenance, manifests, days)
    else:                                # every day of the airport's committed deal, every eligible arrival test
        deal = pinned_held_out_split(args.held_out)
        keys = held_out_keys(provenance, set(harvest_operating_days([tracks_manifest_path(args.held_out,
                                                                                           HELD_OUT_HARVEST_ROOT)])),
                             deal)
    # the candidate runways: every runway end the harvest builds that publishes a vertical path — a threshold crossing
    # height, a glidepath and a decision altitude (it goes into candidates.json) — and beside them every runway end
    # (its landing rule's parallel runways)
    runways = {a: load_airport(a, config_file=DEFAULT_CONFIG, cifp_file=DEFAULT_CIFP).runways for a in airports}
    geometries = {a: airport_geometry(a, runways[a]) for a in airports}
    if args.list_candidates:
        listing = candidate_listing(geometries, eligible_arrivals(provenance, manifests, days))
        write_json_atomic(out, {"written_utc": utc_now(), "manifests": {a: str(m) for a, m in manifests.items()},
                                "runway_ends_from": runway_ends_from(), "day_split": PINNED_DAY_SPLIT.name,
                                "airports": listing})
        for airport, listed in listing.items():
            print(f"{airport}: candidates {listed['candidates']}; no candidate {listed['not_candidates']}")
        print(f"→ {out}")
        return 0

    geometry_data = {a: g.to_dict() for a, g in geometries.items()}
    config_record = config.record()
    if source is not None:                             # the source's harvest, configuration and candidates, or nothing
        refused = test_opening_refused(source, out, config_record, geometry_data, provenance, args.held_out is not None)
        if refused:
            parser.error(f"--open-test {source}: {refused}")
    jobs = build_jobs(keys, manifests, args.limit, splits)
    print(f"{len(airports)} airports; days {', '.join(f'{s} {len(d)}' for s, d in days.days.items())}; flights requested "
          f"{', '.join(f'{s} {len(keys[s])}' for s in splits)}"
          f"{f' ({len(keys[TEST_SPLIT])} on test days stay closed)' if source is None else ''}"
          f"{' (the TEST days)' if source is not None and args.held_out is None else ''}"
          f"{f' (every day of held-out {args.held_out})' if args.held_out else ''}; "
          f"{len(jobs)} chunks on {args.workers} workers", flush=True)

    collected: dict[str, list[Any]] = {split: [] for split in splits}
    skipped: dict[str, Counter] = {split: Counter() for split in splits}
    typecodes: Counter = Counter()
    without_dynamics: Counter = Counter()
    unusable: Counter = Counter()
    not_candidate: dict[str, Counter] = {split: Counter() for split in splits}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        futures = [(split, airport, pool.submit(_build, geometry_data[airport], manifest, chunk))
                   for split, airport, manifest, chunk in jobs]
        for done, (split, airport, future) in enumerate(futures, start=1):
            signals, report, short, chunk_typecodes, chunk_without_dynamics, chunk_not_candidate = future.result()
            not_candidate[split].update({f"{airport} {runway}": n for runway, n in chunk_not_candidate.items()})
            collected[split] += signals
            skipped[split].update(report["skipped"])
            typecodes.update(chunk_typecodes)
            without_dynamics.update(chunk_without_dynamics)
            unusable[split] += short
            if done % 10 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)} chunks, {sum(len(v) for v in collected.values())} flights, "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
    for split in splits:
        collected[split].sort(key=lambda item: item.dataset_id)

    out.mkdir(parents=True)
    record = {
        "written_utc": utc_now(),
        "config": config_record,
        "sources": [{
            "airport": entry["airport"],
            "arrival_manifest": str(manifests[entry["airport"]]), "arrival_manifest_sha256": entry["arrival_manifest_sha256"],
            "eligibility_roster": str(rosters[entry["airport"]]),
            "eligibility_roster_sha256": file_sha256(rosters[entry["airport"]]),
            "eligible_set_sha256": entry["eligibility"]["eligible_set_sha256"],
        } for entry in provenance["manifests"]],
        "counts": {split: {"requested": len(keys[split]), "built_usable": len(collected[split]),
                           "skipped": dict(skipped[split]), "too_short_for_one_window": unusable[split],
                           "not_a_candidate": dict(sorted(not_candidate[split].items()))}
                   for split in splits},
        "runway_ends_from": runway_ends_from(),
        # the sealed days' flights, counted from the roster; the ones the per-flight split (`data.splits`, the
        # other ts models') also holds out are the flights no model on either line has seen
        "test_days": {"flights_not_opened": len(keys["test"]) if source is None else 0,
                      "of_which_in_the_flight_split_test": sum(split_name_for_dataset_id(k) == "test"
                                                               for k in keys["test"]),
                      "flight_split": {"method": SPLIT_ASSIGNMENT_METHOD, "seed": FLIGHT_SPLIT_SEED,
                                       "val_fraction": VAL_FRACTION, "test_fraction": TEST_FRACTION}},
        "limit_per_airport_and_split": args.limit or None,
        "limit_seed": LIMIT_SEED if args.limit else None,
        "typecodes": dict(typecodes.most_common()),
        # The labeller reads kinematics only, so a flight whose type has no dynamics is kept
        # (`all-flights`); how many, and why, against the index that decided it.
        "without_dynamics": dict(without_dynamics.most_common()),
        "performance_index": performance_index_identity(),
    }
    if source is not None and args.held_out is None:
        record[TEST_OPENING] = {"source": source.name, "git": git_state(), "utc": utc_now(),
                                "candidates": {"kept_from_source": True,
                                               "differ_from_today": label_differences(source, geometry_data)}}
    elif source is not None:
        record[TEST_OPENING] = {"source": source.name, "git": git_state(), "utc": utc_now(),
                                HELD_OUT: {"airport": args.held_out, "harvest_root": repo_relative(HELD_OUT_HARVEST_ROOT),
                                           "deal": deal.to_dict()}}
        days = load_day_split(source)                  # the source's, as every test artefact's (`artefact.opened_from`)
    write_signals(out, collected, record, days)
    if source is None or args.held_out is not None:
        write_candidates(out, geometries)
    else:                                              # the source's file, byte for byte (`artefact.KEPT_FROM_SOURCE`)
        keep_candidates(source, out)
    for split in splits:
        c = record["counts"][split]
        print(f"  {split}: {c['built_usable']} of {c['requested']} flights; skipped {c['skipped']}, "
              f"too short {c['too_short_for_one_window']}, landed on no candidate {c['not_a_candidate']}")
    print(f"wrote {out} in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
