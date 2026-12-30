"""The artefact of labelled instruction sequences (the sentence artefact) on disk: one directory, written once.

``signals_<split>.npz`` + ``signals.json``   the per-step signals, where they came from, and the day split
                                             (`data.day_split`) that dealt them — test days are never here, except in
                                             a TEST artefact (below)
``spec.json`` + ``measurements.json``        the vocabulary spec (with its sha) and the numbers behind it
``spec_from.json``                           only when the spec is another artefact's, kept unchanged (`keep_spec`):
                                             where it came from
``candidates.json``                          every airport's candidate runways and runway ends (its geometry)
``sentences_<split>.npz`` + ``labels.json``  the sentences, and every flight's outcome
``conformance/``                             the labeller's reference sample, written with the labels
                                             (`labeller.conformance`)
``closed_loop/``                             the closed-loop sentences of every split and row interval, flown by an
                                             executor spec (`write_closed_loop`), with ``summary.json`` and their
                                             reference sample (``conformance/``,
                                             `ts_transformer.autopilot.closed_loop`)

A reader checks the spec's sha against the sentences it opens and refuses a mismatch — the sentence files carry the sha
they were read with. The LABELLER is never named by its source code: a process that uses it on an artefact runs its
check against the artefact's reference first (`labeller.conformance.require_conforming_labeller`), and nothing
records a digest of code. The arrival manifests' sha256s are recorded as information too; a flight rebuilt from the
harvest is compared row by row with its stored signals (`labeller.flights.require_same_flight`). Nothing here is ever
overwritten.

**A test artefact** (the user, 2026-11-07: the paper's comparison is read on the test days) holds the test split ONLY,
and nothing else holds a test-day flight. Its ``signals.json`` carries ``test_opening`` (`TEST_OPENING`): the
development artefact whose spec and candidates it keeps (``source``, a directory beside it), byte for byte (`opened_from` checks them each
time). The code checks of a test artefact (the labeller's reference, the closed loop's) are its source's: the
reference flights are train flights, and a test artefact has none (`reference_artefact`).

**A held-out airport's test artefact** (the user, 2026-11-09: "kaus的数据可以都作为测试集") is a test artefact of the held-out
airport's flights alone: every flight of its harvest (``test_opening.held_out``: the airport, the harvest root, and the
committed deal of its days into parts, `scenes.held_out_split`, D158) in the test split, every day of the deal. It keeps
its source's spec and day split (`HELD_OUT_KEPT`), and its candidates are the airport's own, built when it was built;
its flights are rebuilt from its own harvest root (`recorded_harvest_root`).

Design: vocabulary.md §4.9, §6, §7.2 (D32, D34, D42, D44, D45, D46, D51, D58, D61, D70, D73, D74, D77, D78, D79, D82,
D83, D90, D201, D203); outline.md §3.1 (D21, D85). Contracts: ts_transformer `CLAUDE.md` (C32).
"""

from __future__ import annotations

import functools
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from scenes.day_split import DEVELOPMENT_SPLITS, DaySplit, landing_day
from scenes.held_out_split import HeldOutSplit
from traffic_scene.grid import interval_rows, parse_utc
from data_roots import STATIC_AIRPORTS_ROOT
from vocabulary.airport import AirportGeometry
from vocabulary.terrain import TerrainGrid, read_grid
from vocabulary.interval import on_interval_rows
from labeller.air import AirportWinds, field_identity
from labeller.read import Reading
from vocabulary.records import Refused
from labeller.readout import STRATA, stratum
from labeller.signals import SIGNALS_SCHEMA, pack_signals, unpack_signals
from vocabulary.signals import ROW_FIELDS, FlightSignals
from vocabulary.spec import SPEC_SCHEMA, VocabularySpec
from io_utils import utc_now, write_bytes_atomic, write_json_atomic

#: The sentence file's format: four primitives (v9: no angle column); per sentence the runway, the capture row and the
#: go-around rows (each go-around's row and the row the runway is said again); the altitude words as levels above the
#: airport elevation E, not MSL; each sentence's stratum by its name (`readout.STRATA`, from `readout.stratum`): for
#: readouts and strata, never an input (it reads the turns before the capture row); no digest of the labeller's code;
#: v7: no "unspecified" row (the speed column has only speeds); v8: each word's position in its class's band
#: (``positions``, NaN where none is said, `vocabulary.positions`; ``instruction_position``); v9: four columns, each
#: altitude word a target due one step after it is said (notes/two_tier4_offset_stage_b_handover.zh.md §2.1).
SENTENCES_SCHEMA = "ts-instruction-sentences-v10"
#: The candidates file's format: the candidates are the airport's runway ends with a published vertical path; no flight
#: decides one. Each candidate carries its published vertical path (TCH, glidepath angle, DA above the threshold; v6: the
#: missed approach altitude M, MSL, 2026-12-06) and
#: the evaluation's assessment context of its runway end (``evaluation``, `trajectory_data_process.harvest.assessment_context.assessment_for_runway`),
#: which the judge's landing verdict reads.
CANDIDATES_SCHEMA = "ts-instruction-candidates-v6"
#: The splits an artefact holds: the development operating days (the internal selection set is its
#: own split, so no reader carves it out of train by another rule).
SPLITS = DEVELOPMENT_SPLITS
#: The splits whose readings no readout, summary or printed text shows: read once, in the stage's validation
#: readout; their files are written and counted as every split's. `READ_SPLITS`: the splits a readout reads.
SEALED_READINGS = ("val", "test")
READ_SPLITS = tuple(split for split in SPLITS if split not in SEALED_READINGS)
#: The split a test artefact holds, alone.
TEST_SPLIT = "test"
#: The key of ``signals.json`` that makes an artefact a test artefact: ``{"source": <the development artefact's
#: directory name; the test artefact sits beside it>, ...}``.
TEST_OPENING = "test_opening"
#: The files a test artefact keeps from its source, byte for byte.
KEPT_FROM_SOURCE = ("spec.json", "measurements.json", "candidates.json")
#: The key of ``test_opening`` that makes a test artefact a held-out airport's: ``{"airport", "harvest_root" (relative to
#: the repository), "deal" (`HeldOutSplit.to_dict`)}``.
HELD_OUT = "held_out"
#: The files a held-out airport's test artefact keeps from its source, byte for byte: its candidates are its own.
HELD_OUT_KEPT = ("spec.json", "measurements.json")


def _fresh(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"{path} exists; an instruction artefact is never overwritten")
    return path


def require_split_days(days: DaySplit, split: str, flights: Sequence[FlightSignals | Mapping[str, Any]]) -> None:
    """Every flight (its signals, or its record, `signals_flights`) lands on a day of ``split``; on a development split a
    test day's flight is refused by name (`SealedDay`). The caller asks for `TEST_SPLIT` only of a test artefact."""
    for flight in flights:
        dataset_id, landing = ((flight["dataset_id"], flight["landing_time_utc"]) if isinstance(flight, Mapping)
                               else (flight.dataset_id, flight.landing_time_utc))
        day = landing_day(landing)
        found = days.split_of(day) if split == TEST_SPLIT else days.development_split(day)
        if found != split:
            raise ValueError(f"{dataset_id} lands on a {found} day, not a {split} day")


def _held_out_deal(record: Mapping[str, Any]) -> HeldOutSplit | None:
    """The deal of a held-out airport's test artefact (``signals.json`` ``record``); None for any other artefact."""
    if TEST_OPENING in record and HELD_OUT in record[TEST_OPENING]:
        return HeldOutSplit.from_dict(record[TEST_OPENING][HELD_OUT]["deal"])
    return None


def _require_days(record: Mapping[str, Any], split: str, flights: Sequence[FlightSignals | Mapping[str, Any]]) -> None:
    """`require_split_days` under the artefact's day split; in a held-out airport's test artefact, every flight is of
    that airport and lands on a day of its deal (no other day, no other airport)."""
    deal = _held_out_deal(record)
    if deal is None:
        require_split_days(DaySplit.from_dict(record["day_split"]), split, flights)
        return
    if split != TEST_SPLIT:
        raise ValueError(f"a held-out airport's test artefact holds the split {TEST_SPLIT} alone, not {split!r}")
    for flight in flights:
        dataset_id, airport, landing = ((flight["dataset_id"], flight["airport"], flight["landing_time_utc"])
                                        if isinstance(flight, Mapping)
                                        else (flight.dataset_id, flight.airport, flight.landing_time_utc))
        if airport != deal.airport:
            raise ValueError(f"{dataset_id} is of {airport}, not of the held-out airport {deal.airport}")
        deal.part_of(landing_day(landing))              # a day the deal never saw is refused by name


def write_signals(directory: Path, items: dict[str, Sequence[FlightSignals]], record: dict[str, Any],
                  days: DaySplit) -> None:
    """``items``: split → flights, every flight on a day ``days`` deals to that split — all checked before the
    first file is written. A record with `TEST_OPENING` writes a test artefact: the test split and nothing else; one with
    its `HELD_OUT` writes a held-out airport's (every flight on a day of its deal; ``days``: its source's)."""
    allowed = (TEST_SPLIT,) if TEST_OPENING in record else SPLITS
    if TEST_OPENING in record and tuple(items) != allowed:
        raise ValueError(f"a test artefact holds the split {TEST_SPLIT} alone, not {tuple(items)}")
    for split, flights in items.items():
        if split not in allowed:
            raise ValueError(f"an instruction artefact holds the splits {allowed}, not {split!r}")
        _require_days({**record, "day_split": days.to_dict()}, split, flights)
    splits = {}
    for split, flights in items.items():
        arrays, meta = pack_signals(flights)
        np.savez_compressed(_fresh(directory / f"signals_{split}.npz"), **arrays)
        splits[split] = {"flights": meta}
    write_json_atomic(_fresh(directory / "signals.json"),
                      {"schema": SIGNALS_SCHEMA, **record, "day_split": days.to_dict(), "splits": splits})


def signals_record(directory: Path) -> dict[str, Any]:
    record = json.loads((directory / "signals.json").read_text(encoding="utf-8"))
    if record["schema"] != SIGNALS_SCHEMA:
        raise ValueError(f"{directory / 'signals.json'} is not a {SIGNALS_SCHEMA} file")
    return record


def artefact_splits(directory: Path) -> tuple[str, ...]:
    """The splits the artefact holds: `TEST_SPLIT` alone in a test artefact, else `SPLITS`."""
    return (TEST_SPLIT,) if TEST_OPENING in signals_record(directory) else SPLITS


def _require_split(directory: Path, split: str) -> dict[str, Any]:
    """The artefact's signals record, refused unless it holds ``split`` (`artefact_splits`)."""
    record = signals_record(directory)
    held = (TEST_SPLIT,) if TEST_OPENING in record else SPLITS
    if split not in held:
        raise ValueError(f"{directory} holds the splits {held}, not {split!r}")
    return record


def opened_from(directory: Path) -> Path | None:
    """A test artefact's source (`TEST_OPENING`), refused unless the files it keeps (`KEPT_FROM_SOURCE`; a held-out
    airport's, `HELD_OUT_KEPT`) are the source's bytes and its day split is the source's; None for a development
    artefact."""
    record = signals_record(directory)
    if TEST_OPENING not in record:
        return None
    source = directory.parent / record[TEST_OPENING]["source"]
    kept = KEPT_FROM_SOURCE if _held_out_deal(record) is None else HELD_OUT_KEPT
    differ = [name for name in kept if (directory / name).read_bytes() != (source / name).read_bytes()]
    if differ or record["day_split"] != signals_record(source)["day_split"]:
        raise ValueError(f"{directory} is a test artefact of {source}, but its {differ or 'day split'} differ")
    return source


def reference_artefact(directory: Path) -> Path:
    """Where the code checks of the artefact read their reference: the artefact itself, or a test artefact's source
    (`opened_from`)."""
    return opened_from(directory) or directory


def held_out_airport(directory: Path) -> str | None:
    """The airport of a held-out airport's test artefact (`HELD_OUT`); None for any other artefact."""
    deal = _held_out_deal(signals_record(directory))
    return None if deal is None else deal.airport


def recorded_harvest_root(record: Mapping[str, Any]) -> str | None:
    """The harvest root a held-out airport's test artefact (``signals.json`` ``record``, `HELD_OUT`) was built from,
    relative to the repository; None for any other artefact (built from the live root)."""
    if TEST_OPENING in record and HELD_OUT in record[TEST_OPENING]:
        return record[TEST_OPENING][HELD_OUT]["harvest_root"]
    return None


def load_day_split(directory: Path) -> DaySplit:
    """The day split that dealt the artefact's flights (a held-out airport's test artefact: its source's, which dealt
    none of them; its flights' days are its deal's, `HELD_OUT`)."""
    return DaySplit.from_dict(signals_record(directory)["day_split"])


def load_signals(directory: Path, split: str) -> list[FlightSignals]:
    """One split's flights; each is checked to land on a day of that split."""
    record = _require_split(directory, split)
    with np.load(directory / f"signals_{split}.npz") as arrays:
        flights = unpack_signals({name: arrays[name] for name in arrays.files}, record["splits"][split]["flights"])
    _require_days(record, split, flights)
    return flights


def npz_rows(path: Path, names: Sequence[str], ranges: Sequence[tuple[int, int]]) -> dict[str, list[np.ndarray]]:
    """The rows ``ranges`` (each ``(start, stop)`` on the first axis, in ascending order of ``start``) of the arrays
    ``names`` of the ``.npz`` file ``path``, each range its own array: every array is read through once, and only its
    ranges are kept (a reader of a few flights of a split holds only their rows, not the split's arrays)."""
    if any(b[0] < a[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("npz_rows reads ranges in ascending order")
    out: dict[str, list[np.ndarray]] = {}
    with zipfile.ZipFile(path) as archive:
        for name in names:
            with archive.open(f"{name}.npy") as member:
                version = np.lib.format.read_magic(member)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0(member) if version == (1, 0)
                                         else np.lib.format.read_array_header_2_0(member))
                if fortran or dtype.hasobject:
                    raise ValueError(f"{path}: {name} is not a C-ordered array of plain values")
                row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
                origin = member.tell()
                parts = []
                for start, stop in ranges:
                    if not 0 <= start <= stop <= shape[0]:
                        raise ValueError(f"{path}: rows {start}–{stop} of {name}'s {shape[0]}")
                    member.seek(origin + start * row)
                    parts.append(np.frombuffer(member.read((stop - start) * row), dtype=dtype)
                                 .reshape((stop - start, *shape[1:])).copy())
                out[name] = parts
    return out


def load_signals_at(directory: Path, split: str, places: Collection[int]) -> dict[int, FlightSignals]:
    """The flights at ``places`` of one split's signals (`load_signals`), by their place, each its rows copied out of
    the split's arrays (a reader of a few flights holds only them); each is checked to land on a day of that split."""
    record = _require_split(directory, split)
    meta = record["splits"][split]["flights"]
    outside = sorted(p for p in places if not 0 <= p < len(meta))
    if outside:
        raise ValueError(f"{split} has {len(meta)} flights, no place {outside[:3]}")
    with np.load(directory / f"signals_{split}.npz") as arrays:
        offsets = arrays["offsets"]
    if len(offsets) != len(meta) + 1:
        raise ValueError(f"{len(meta)} flights but {len(offsets) - 1} row ranges")
    order = sorted(places)
    rows = npz_rows(directory / f"signals_{split}.npz", ROW_FIELDS,
                    [(int(offsets[p]), int(offsets[p + 1])) for p in order])
    flights = {p: FlightSignals(**meta[p], **{name: rows[name][k] for name in ROW_FIELDS}) for k, p in enumerate(order)}
    _require_days(record, split, list(flights.values()))
    return flights


def signal_spans(directory: Path, split: str) -> tuple[list[str], np.ndarray]:
    """Each flight of one split's signals, in signal order: its airport, and the UTC times (s) of its first and last
    rows (``[flight, 2]``; a scene's `Recorded.start_s` and `Recorded.end_s`), from the records and the rows' times
    alone."""
    record = _require_split(directory, split)
    meta = record["splits"][split]["flights"]
    with np.load(directory / f"signals_{split}.npz") as arrays:
        offsets, time_s = arrays["offsets"], arrays["time_s"]
    if len(offsets) != len(meta) + 1:
        raise ValueError(f"{len(meta)} flights but {len(offsets) - 1} row ranges")
    first = np.array([parse_utc(item["entry_time_utc"]).timestamp() for item in meta])
    return [item["airport"] for item in meta], np.stack([first, first + time_s[offsets[1:] - 1]], axis=1)


def signals_flights(directory: Path, split: str) -> list[dict[str, Any]]:
    """One split's flight records — identity, airport, runway, type, entry and landing times — in signal order, without
    the signal arrays (a sentence's ``signal_index`` indexes this list); each is checked to land on a day of that
    split."""
    record = _require_split(directory, split)
    flights = record["splits"][split]["flights"]
    _require_days(record, split, flights)
    return flights


def write_candidates(directory: Path, geometries: dict[str, AirportGeometry]) -> None:
    write_json_atomic(_fresh(directory / "candidates.json"),
                      {"schema": CANDIDATES_SCHEMA,
                       "airports": {code: geometry.to_dict() for code, geometry in sorted(geometries.items())}})


def keep_candidates(source: Path, directory: Path) -> None:
    """``source``'s ``candidates.json`` copied byte for byte into ``directory`` (a test artefact's, `KEPT_FROM_SOURCE`)."""
    write_bytes_atomic(_fresh(directory / "candidates.json"), (source / "candidates.json").read_bytes())


@functools.lru_cache(maxsize=None)
def terrain_grid(root: Path, code: str) -> TerrainGrid:
    """The airport's terrain grid (`vocabulary.terrain`), ``<root>/<ICAO>/terrain-floor/``, read once a process."""
    return read_grid(Path(root) / code / "terrain-floor", code)


def load_candidates(directory: Path, *, terrain_root: Path = STATIC_AIRPORTS_ROOT) -> dict[str, AirportGeometry]:
    """The artefact's airports, each with its terrain grid from ``terrain_root`` (`AirportGeometry.terrain`; refused
    by name where an airport has none)."""
    record = json.loads((directory / "candidates.json").read_text(encoding="utf-8"))
    if "schema" not in record or record["schema"] != CANDIDATES_SCHEMA:
        raise ValueError(f"{directory / 'candidates.json'} is not a {CANDIDATES_SCHEMA} file")
    return {code: airport_terrain(AirportGeometry.from_dict(data), Path(terrain_root))
            for code, data in record["airports"].items()}


def airport_terrain(geometry: AirportGeometry, root: Path) -> AirportGeometry:
    """``geometry`` with its terrain grid from ``root`` (`terrain_grid`)."""
    return geometry.with_terrain(terrain_grid(root, geometry.code))


def write_spec(directory: Path, spec: VocabularySpec, measurements: dict[str, Any], source: dict[str, Any]) -> None:
    """``source``: the git state the spec was measured at (information; no digest of code). Under an air-referenced
    spec the record also holds ``wind_fields`` (`labeller.air.field_identity`): every reader of the artefact reads
    those fields and refuses another (`load_winds`)."""
    record = {"schema": SPEC_SCHEMA, "sha256": spec.sha256, "spec": spec.to_dict(), "source": source}
    if spec.words_frame == "air":
        record["wind_fields"] = field_identity()
    write_json_atomic(_fresh(directory / "spec.json"), record)
    write_json_atomic(_fresh(directory / "measurements.json"), {"spec_sha256": spec.sha256, **measurements})


def keep_spec(source: Path, directory: Path, provenance: dict[str, Any]) -> VocabularySpec:
    """``source``'s spec kept for ``directory`` (a spec is the vocabulary's format, not the data's: new rows under the same
    words keep it, never measure it again): its ``spec.json`` and ``measurements.json`` copied byte for byte — the spec
    and the git state that measured it, on ``source``'s train signals — and ``spec_from.json`` saying so
    (``provenance``: the caller's name for ``source`` and the git state that kept it).
    Refused unless the two artefacts' signals were built under one configuration, and every train day of ``source`` (the
    days the spec was measured on) is a train day of ``directory``'s split (no select, val or test day measured the
    spec)."""
    spec = load_spec(source)
    built = {path: signals_record(path)["config"] for path in (source, directory)}
    if built[source] != built[directory]:
        raise ValueError(f"{source}'s signals were built under {built[source]}, {directory}'s under {built[directory]}")
    others = sorted(set(load_day_split(source).days["train"]) - set(load_day_split(directory).days["train"]))
    if others:
        raise ValueError(f"{source}'s spec was measured on train days that are not train days here: {others[:5]}"
                         f"{' …' if len(others) > 5 else ''} ({len(others)})")
    copies = {name: _fresh(directory / name) for name in ("spec.json", "measurements.json")}
    record = _fresh(directory / "spec_from.json")         # all three refused before any is written
    for name, path in copies.items():
        write_bytes_atomic(path, (source / name).read_bytes())
    write_json_atomic(record, {**provenance, "spec_sha256": spec.sha256, "written_utc": utc_now()})
    return spec


def _spec_record(directory: Path) -> dict[str, Any]:
    record = json.loads((directory / "spec.json").read_text(encoding="utf-8"))
    if record["schema"] != SPEC_SCHEMA:
        raise ValueError(f"{directory / 'spec.json'} is not a {SPEC_SCHEMA} file")
    return record


def load_winds(directory: Path, spec: VocabularySpec) -> AirportWinds:
    """The wind fields the artefact's readings read (`labeller.air.AirportWinds`): none under a ground spec, the
    fields recorded beside an air spec (`write_spec`)."""
    record = _spec_record(directory)
    return AirportWinds(spec, record["wind_fields"] if spec.words_frame == "air" else None)


def load_spec(directory: Path) -> VocabularySpec:
    record = _spec_record(directory)
    spec = VocabularySpec.from_dict(record["spec"])
    if spec.sha256 != record["sha256"]:
        raise ValueError(f"{directory / 'spec.json'}: the stored sha does not match its spec")
    return spec


def write_sentences(directory: Path, split: str, spec: VocabularySpec, readings: Sequence[Reading],
                    signal_index: Sequence[int]) -> None:
    """The labelled flights' sentences, in the order given; ``signal_index`` is each one's
    position in ``signals_<split>.npz``. A sentence's words line up row for row with the first
    ``len(words)`` rows of its signals (the rows before the threshold crossing). Sentence ``k``'s
    go-arounds are ``go_around_row[go_around_offsets[k]: go_around_offsets[k + 1]]`` (and the rows the
    runway is said again, ``runway_again_row``, alike); ``stratum`` is each one's stratum by name."""
    lengths = np.array([len(r.words) for r in readings], dtype=np.int64)
    counts = np.array([len(r.go_around_rows) for r in readings], dtype=np.int64)
    instructions = [(f, i.column, i.value, i.row) for f, r in enumerate(readings) for i in r.instructions]
    table = np.array(instructions, dtype=np.int64).reshape(-1, 4)
    said = np.array([i.position for r in readings for i in r.instructions], dtype=np.float64)
    np.savez_compressed(
        _fresh(directory / f"sentences_{split}.npz"),
        schema=np.array(SENTENCES_SCHEMA),
        spec_sha256=np.array(spec.sha256),
        offsets=np.concatenate(([0], np.cumsum(lengths))).astype(np.int64),
        words=np.concatenate([r.words for r in readings]).astype(np.int16),
        positions=np.concatenate([r.positions for r in readings]).astype(np.float64),
        signal_index=np.asarray(signal_index, dtype=np.int64),
        runway_index=np.array([r.runway_index for r in readings], dtype=np.int64),
        stratum=np.array([stratum(r) for r in readings], dtype=np.str_),
        capture_row=np.array([r.capture_row for r in readings], dtype=np.int64),
        go_around_offsets=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        go_around_row=np.array([row for r in readings for row in r.go_around_rows], dtype=np.int64),
        runway_again_row=np.array([row for r in readings for row in r.runway_again_rows], dtype=np.int64),
        instruction_flight=table[:, 0], instruction_column=table[:, 1],
        instruction_value=table[:, 2], instruction_row=table[:, 3], instruction_position=said,
    )


def labelled_flights(directory: Path, split: str) -> np.ndarray:
    """The places in ``signals_<split>.npz`` of the split's labelled flights, ascending: the flights the two-tier model
    is trained and read on (a flight the labeller does not admit has no sentence)."""
    index = load_sentences(directory, split, load_spec(directory), ("signal_index",))["signal_index"]
    return np.sort(np.asarray(index, dtype=np.int64))


def refused_label(flight: FlightSignals, refusal: Refused) -> dict[str, Any]:
    """The record of a flight the labeller refused, as ``labels.json`` keeps it (`write_labels`)."""
    return {"dataset_id": flight.dataset_id, "airport": flight.airport, "status": "refused",
            "reason": refusal.reason, "detail": refusal.detail}


def write_labels(directory: Path, spec: VocabularySpec, labels: Mapping[str, Mapping[str, list[dict[str, Any]]]],
                 git: Mapping[str, Any]) -> None:
    """``labels.json``: every flight's outcome by split (``labels[split]``: ``labelled``, the labelled flights' records,
    and ``refused``, `refused_label`'s), with the spec they were read with."""
    write_json_atomic(_fresh(directory / "labels.json"),
                      {"spec_sha256": spec.sha256, "git": dict(git), "written_utc": utc_now(), **labels})


def labeller_refusals(directory: Path, split: str) -> dict[str, str]:
    """The labeller's reason for each refused flight of ``split``, by the flight's key (`write_labels`). Refused unless
    the labels were read with the artefact's spec."""
    labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    if labels["spec_sha256"] != load_spec(directory).sha256:
        raise ValueError(f"{directory / 'labels.json'} was read with another spec than the artefact's")
    return {record["dataset_id"]: record["reason"] for record in labels[split]["refused"]}


def load_sentences(directory: Path, split: str, spec: VocabularySpec,
                   fields: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """One split's sentences (only the arrays ``fields`` when given), refused unless they are this schema's, were read
    with ``spec`` and name every stratum among `STRATA`."""
    with np.load(directory / f"sentences_{split}.npz") as arrays:
        wanted = arrays.files if fields is None else {"schema", "spec_sha256", "stratum", *fields}
        data = {name: arrays[name] for name in wanted}
    if str(data["schema"]) != SENTENCES_SCHEMA:
        raise ValueError(f"sentences_{split}.npz is not a {SENTENCES_SCHEMA} file")
    if str(data["spec_sha256"]) != spec.sha256:
        raise ValueError(f"sentences_{split}.npz was read with spec {str(data['spec_sha256'])[:12]}, "
                         f"not {spec.sha256[:12]}")
    unknown = set(data["stratum"].tolist()) - set(STRATA)
    if unknown:
        raise ValueError(f"sentences_{split}.npz names strata {sorted(unknown)}, not among {STRATA}")
    return data


#: The closed-loop sentences (the labelled instruction sequences flown by the executor; written by
#: `experiments/instruction_closed_loop.py` from `ts_transformer.autopilot.closed_loop`): per split and row interval, the words said
#: from the first predicted step, which are corrections, the states on every row (observed before that step, flown from
#: it) and the errors against the observed path. The file's format:
#: - `observed_row` and `timed_out`: the flight ends when the executor is done, not at the open-loop sentence's last
#:   row;
#: - the observed words from the 2 s reading, `observed_row` a 2 s row, `matched_row` the matched point's observed time;
#:   `vertical_m` NaN past the end of the observed path;
#: - the states on every 2 s row, the Δ rows marked (`on_interval`);
#: - the altitude words as levels above the airport elevation E (the states stay MSL);
#: - the directory's summary records no digest of code (the files and the summary share the name);
#: - each sentence's outcome by its name — the landing judge's (`landing_judge.outcome_of`) on what the reading's
#:   executor flew to its end; for readouts and selection, never an input. The outcome of an approach crossing is the
#:   evaluation's verdict on it, ``landed`` or ``landing_failed`` (`landing_judge.landing_verdict`); the
#:   decision-altitude check is a record on the crossing;
#: - the observed rows' track, ground speed and vertical rate by the executor spec's start rule, the track in [0°, 360°)
#:   on every row; the flight ends where the judge ends it; e_y to the path's segments; read as the rows apart from the
#:   withheld fields (`closed_loop_sentences`);
#: - on the final, once the observed aircraft is lined up, the heading corrections aim at the runway's centreline and
#:   `lateral_m` is the distance from it (`ts_transformer.autopilot.closed_loop`, ON THE FINAL);
#: - on the final the altitude targets aim at the runway's published glidepath's point at the threshold and
#:   `vertical_m` is the height above the glidepath; there the corrections go on past the end of the observed path to
#:   the threshold;
#: - v12: the words' positions in their bands (``positions``, NaN where none is said; `vocabulary.positions`), a
#:   correction an exact value said as class and position; each sentence's approach crossing's lateral and vertical
#:   deviation as the evaluation reads them (``crossing_lateral_m``, ``crossing_vertical_m``; NaN with no approach
#:   crossing).
#: - v13: the share of the executor's ability each sentence was flown at (``ability_share``: the weakest draw's floor,
#:   `closed_loop.read_labels`).
#: - v14: four columns; the corrector's path angle said by no word, each altitude target reached at its due row
#:   (`executor.corrector.due_errors_m`).
#: - v15: the level classes (stage B handover §2.4): the rows that say a level class for want of a continue target
#:   (``levelled_off``).
CLOSED_LOOP_SCHEMA = "ts-instruction-closed-loop-v16"
#: Every array a closed-loop file holds.
CLOSED_LOOP_FIELDS = {"schema", "spec_sha256", "executor_params_sha256", "row_interval_s", "start_row", "signal_index",
                      "first_row", "offsets", "state_offsets", "words", "positions", "correction", "states",
                      "on_interval",
                      "lateral_m", "vertical_m", "uncorrectable", "levelled_off", "observed_row", "matched_row",
                      "timed_out",
                      "outcome", "crossing_lateral_m", "crossing_vertical_m", "ability_share"}
#: The directory inside the artefact that holds them, written once (`closed_loop_path`).
CLOSED_LOOP_DIRECTORY = "closed_loop"


def closed_loop_path(directory: Path, split: str, row_interval_s: float) -> Path:
    return directory / CLOSED_LOOP_DIRECTORY / f"{split}_{row_interval_s:g}s.npz"


#: The columns of a state row of a closed-loop sentence: the airport frame's east and
#: north, MSL height, compass track, ground speed, vertical rate (SI).
STATE_COLUMNS = ("e_m", "n_m", "height_m", "track_deg", "ground_speed_mps", "vertical_rate_mps")


@dataclass(frozen=True)
class SentenceRows:
    """What a model may read of a closed-loop sentence: its rows — the words said, each
    correction word marked (targets), and the states."""

    first_row: int              # the signals' 2 s row of the sentence's first row on the Δ grid
    start: int                  # the first predicted step's Δ row (16 s after the first row)
    grid: np.ndarray            # [M, 4] int16: the words said from the first predicted step (row 0: every column)
    positions: np.ndarray       # [M, 4] float64: their positions in their bands, NaN where none is said
    correction: np.ndarray      # [M, 4] bool: a word (a class or a position) the closed-loop reading added
    #: [(start + M − 1)·every + 1, 6] `STATE_COLUMNS` on every 2 s row from the sentence's first row to its last said
    #: row: observed before the first predicted step (the track, ground speed and vertical rate by the executor spec's
    #: start rule), flown from it; the track in [0°, 360°)
    states: np.ndarray
    on_interval: np.ndarray     # [rows of ``states``] bool: the Δ rows among them (`on_interval_rows`)

    @property
    def flown_states(self) -> np.ndarray:
        """The flown 2 s rows: ``states`` from the first predicted step's row on."""
        return self.states[int(np.flatnonzero(self.on_interval)[self.start]):]


@dataclass(frozen=True)
class Withheld:
    """What a model must not read of a closed-loop sentence: the fields that use later rows
    or the observed path — for readouts, strata and selection, never an input."""

    runway: str                 # the landed runway (the flight's), and its candidate index
    runway_index: int
    landing_time_utc: str
    capture_row: int            # the open-loop reading's (2 s rows of the signals)
    go_around_rows: np.ndarray  # [G] the open-loop reading's go-around rows (2 s rows of the signals)
    stratum: str                # `readout.STRATA`
    #: the judge's outcome of what the reading's executor flew, from the first predicted step to its end, by name
    outcome: str
    timed_out: bool             # the judge's outcome is "timeout" (no reader holds the time limit)
    lateral_m: np.ndarray       # [M] e_y at each said row (from the path's segments; on the final from the centreline)
    #: [M] e_h at each said row (on the final from the glidepath; NaN past the end of the observed path off the
    #: final)
    vertical_m: np.ndarray
    #: [M, 2] bool: the rows where the closed-loop reading makes no heading / altitude correction (a readout of the Δ
    #: ablation)
    uncorrectable: np.ndarray
    #: [M] bool: the rows that say a level class where the target is level (`executor.corrector`, LEVEL CLASSES)
    levelled_off: np.ndarray
    #: [M] the last 2 s row of the open-loop reading, from the sentence's first row, whose words have been said at each
    #: said row (the step target row of the matched point's observed time, `interval.step_target_row`)
    observed_row: np.ndarray
    #: [M] the matched point's observed time at each said row, in 2 s rows from the sentence's first row (the first
    #: predicted step: its own observed time)
    matched_row: np.ndarray
    #: the approach crossing's deviation from the centreline and the glidepath, as the evaluation reads them
    #: (`landing_judge.landing_verdict`), m; NaN where the flight crossed no threshold on an approach
    crossing_lateral_m: float
    crossing_vertical_m: float
    #: the share of the executor's ability the sentence was flown at: every varied value at it (`variation.at_floor`);
    #: with positions the spec's `ability_share`, or a larger one where a smaller left the flight refused or not landed
    #: (`closed_loop.read_labels`)
    ability_share: float


@dataclass(frozen=True)
class ClosedLoopSentence:
    """One flight's closed-loop sentence on its row interval Δ: what the closed-loop
    reading (`ts_transformer.autopilot.closed_loop`) writes and `closed_loop_sentences` reads back — its rows apart from what is
    withheld from a model."""

    rows: SentenceRows
    withheld: Withheld


def write_closed_loop(path: Path, spec: VocabularySpec, *, executor_params_sha256: str, row_interval_s: float,
                      start_row: int, sentences: Mapping[int, ClosedLoopSentence]) -> None:
    """One split's closed-loop sentences at one row interval, by their flight's place in the split's signals, in the
    order given. Sentence ``k``'s words are ``words[offsets[k]: offsets[k + 1]]``, its states ``states[state_offsets[k]:
    state_offsets[k + 1]]`` with ``on_interval`` marking its Δ rows (`ClosedLoopSentence`, read back by
    `closed_loop_sentences`)."""
    if not sentences:
        raise ValueError(f"no closed-loop sentence for {path.name}: nothing to write")
    kept = [sentence.rows for sentence in sentences.values()]
    withheld = [sentence.withheld for sentence in sentences.values()]
    lengths = np.array([len(r.grid) for r in kept], dtype=np.int64)
    state_lengths = np.array([len(r.states) for r in kept], dtype=np.int64)
    every = interval_rows(row_interval_s, spec.step_s)
    marks = [np.asarray(r.on_interval, dtype=bool) for r in kept]
    if (any(r.start != start_row for r in kept)
            or not np.array_equal(state_lengths, (lengths + start_row - 1) * every + 1)
            or not all(np.array_equal(rows, on_interval_rows(len(rows), every)) for rows in marks)):
        raise ValueError("every sentence's states cover its 2 s rows from its first row to its last said row, its Δ rows "
                         "marked: the rows before the first predicted step and one Δ row for each word row")
    np.savez_compressed(
        _fresh(path),
        schema=np.array(CLOSED_LOOP_SCHEMA), spec_sha256=np.array(spec.sha256),
        executor_params_sha256=np.array(executor_params_sha256), row_interval_s=np.array(row_interval_s),
        start_row=np.array(start_row), signal_index=np.asarray(list(sentences), dtype=np.int64),
        first_row=np.asarray([r.first_row for r in kept], dtype=np.int64),
        offsets=np.concatenate(([0], np.cumsum(lengths))).astype(np.int64),
        state_offsets=np.concatenate(([0], np.cumsum(state_lengths))).astype(np.int64),
        words=np.concatenate([r.grid for r in kept]).astype(np.int16),
        positions=np.concatenate([r.positions for r in kept]).astype(np.float64),
        correction=np.concatenate([r.correction for r in kept]).astype(bool),
        states=np.concatenate([r.states for r in kept]).astype(np.float64), on_interval=np.concatenate(marks),
        lateral_m=np.concatenate([w.lateral_m for w in withheld]).astype(np.float64),
        vertical_m=np.concatenate([w.vertical_m for w in withheld]).astype(np.float64),
        uncorrectable=np.concatenate([w.uncorrectable for w in withheld]).astype(bool),
        levelled_off=np.concatenate([w.levelled_off for w in withheld]).astype(bool),
        observed_row=np.concatenate([w.observed_row for w in withheld]).astype(np.int64),
        matched_row=np.concatenate([w.matched_row for w in withheld]).astype(np.float64),
        timed_out=np.asarray([w.timed_out for w in withheld], dtype=bool),
        outcome=np.asarray([w.outcome for w in withheld], dtype=np.str_),
        crossing_lateral_m=np.asarray([w.crossing_lateral_m for w in withheld], dtype=np.float64),
        crossing_vertical_m=np.asarray([w.crossing_vertical_m for w in withheld], dtype=np.float64),
        ability_share=np.asarray([w.ability_share for w in withheld], dtype=np.float64))


def load_closed_loop(path: Path, spec: VocabularySpec) -> dict[str, np.ndarray]:
    """One split's closed-loop sentences at one row interval, refused unless they are this schema's and were read with
    ``spec``."""
    with np.load(path) as arrays:
        data = {name: arrays[name] for name in arrays.files}
    if set(data) != CLOSED_LOOP_FIELDS or str(data["schema"]) != CLOSED_LOOP_SCHEMA:
        raise ValueError(f"{path} is not a {CLOSED_LOOP_SCHEMA} file (fields {sorted(data)})")
    if str(data["spec_sha256"]) != spec.sha256:
        raise ValueError(f"{path} was read with spec {str(data['spec_sha256'])[:12]}, not {spec.sha256[:12]}")
    return data


#: The fields of a closed-loop file with a value for each sentence, on each of its rows, on each of its states, and
#: for the whole file (`load_closed_loop_at`).
CLOSED_LOOP_PER_SENTENCE = ("signal_index", "first_row", "outcome", "timed_out", "crossing_lateral_m",
                            "crossing_vertical_m", "ability_share")
CLOSED_LOOP_PER_ROW = ("words", "positions", "correction", "lateral_m", "vertical_m", "uncorrectable", "levelled_off",
                       "observed_row", "matched_row")
CLOSED_LOOP_PER_STATE = ("states", "on_interval")
CLOSED_LOOP_WHOLE = tuple(sorted(CLOSED_LOOP_FIELDS - {*CLOSED_LOOP_PER_SENTENCE, *CLOSED_LOOP_PER_ROW,
                                                       *CLOSED_LOOP_PER_STATE, "offsets", "state_offsets"}))


def load_closed_loop_at(path: Path, spec: VocabularySpec, places: Collection[int]) -> dict[str, np.ndarray]:
    """`load_closed_loop` of the sentences of the flights at ``places`` alone (a place without one has none), with its
    refusals: the same fields, the offsets counted again, each sentence's rows and states read out of the file's arrays
    (`npz_rows`) and the file's other arrays never held whole."""
    with np.load(path) as arrays:
        if set(arrays.files) != CLOSED_LOOP_FIELDS:
            raise ValueError(f"{path} is not a {CLOSED_LOOP_SCHEMA} file (fields {sorted(arrays.files)})")
        data = {name: arrays[name] for name in (*CLOSED_LOOP_WHOLE, *CLOSED_LOOP_PER_SENTENCE, "offsets", "state_offsets")}
    if str(data["schema"]) != CLOSED_LOOP_SCHEMA:
        raise ValueError(f"{path} is not a {CLOSED_LOOP_SCHEMA} file")
    if str(data["spec_sha256"]) != spec.sha256:
        raise ValueError(f"{path} was read with spec {str(data['spec_sha256'])[:12]}, not {spec.sha256[:12]}")
    sentences = np.flatnonzero(np.isin(data["signal_index"], np.fromiter(places, dtype=np.int64, count=len(places))))
    held = {name: data[name] for name in CLOSED_LOOP_WHOLE}
    for name in CLOSED_LOOP_PER_SENTENCE:
        held[name] = data[name][sentences]
    for names, offsets in ((CLOSED_LOOP_PER_ROW, "offsets"), (CLOSED_LOOP_PER_STATE, "state_offsets")):
        ranges = [(int(data[offsets][k]), int(data[offsets][k + 1])) for k in sentences]
        held[offsets] = np.concatenate([[0], np.cumsum([stop - start for start, stop in ranges])]).astype(
            data[offsets].dtype)
        rows = npz_rows(path, names, ranges or [(0, 0)])            # no sentence: each array with no row
        for name in names:
            held[name] = np.concatenate(rows[name])
    return held


def closed_loop_indices(directory: Path, split: str, row_interval_s: float, spec: VocabularySpec) -> set[int]:
    """The flights (signal indices of ``split``) with a closed-loop sentence at ``row_interval_s``: only the file's index
    read, refused unless the file is this schema's and was read with ``spec``."""
    path = closed_loop_path(directory, split, row_interval_s)
    with np.load(path) as arrays:
        schema, sha, index = str(arrays["schema"]), str(arrays["spec_sha256"]), arrays["signal_index"]
        interval = float(arrays["row_interval_s"])
    if schema != CLOSED_LOOP_SCHEMA or sha != spec.sha256:
        raise ValueError(f"{path} is not a {CLOSED_LOOP_SCHEMA} file read with spec {spec.sha256[:12]}")
    if interval != row_interval_s:
        raise ValueError(f"{path} holds sentences at {interval:g} s, not {row_interval_s:g} s")
    return set(index.tolist())


def closed_loop_sentences(directory: Path, split: str, row_interval_s: float, spec: VocabularySpec, *,
                          path: Path | None = None, places: Collection[int] | None = None
                          ) -> dict[int, ClosedLoopSentence]:
    """The artefact's closed-loop sentences of ``split`` at ``row_interval_s`` (`load_closed_loop`) by their flight's
    place in the split's signals: each its rows (its first row, its words and correction
    marks, all its states on the 2 s rows from its first row with the Δ rows marked) apart from what is withheld from a
    model — its landed runway and landing time (the signals' records), its capture row, go-around rows and stratum (the
    sentence file), its outcome, whether it timed out, and the closed-loop reading's errors, matched and
    observed rows and the rows without a correction. ``path``: a file of these sentences outside the artefact's
    ``closed_loop/`` (a part being put together, `experiments/instruction_closed_loop.py`). ``places``: None (the
    default), every sentence, each a view into the file's arrays; else the sentences of the flights at these places
    alone (a place without one has none), their arrays copied out of the file's (a reader of a few flights holds only
    them)."""
    path = closed_loop_path(directory, split, row_interval_s) if path is None else path
    data = load_closed_loop(path, spec) if places is None else load_closed_loop_at(path, spec, places)
    if float(data["row_interval_s"]) != row_interval_s:
        raise ValueError(f"{path} holds sentences at {float(data['row_interval_s']):g} s, not {row_interval_s:g} s")
    labelled = load_sentences(directory, split, spec, ("signal_index", "runway_index", "capture_row",
                                                     "go_around_offsets", "go_around_row"))
    records = signals_flights(directory, split)
    at = {int(index): k for k, index in enumerate(labelled["signal_index"])}
    out = {}
    for k, index in enumerate(data["signal_index"].tolist()):
        rows = slice(int(data["offsets"][k]), int(data["offsets"][k + 1]))
        states = slice(int(data["state_offsets"][k]), int(data["state_offsets"][k + 1]))
        if index not in at:
            raise ValueError(f"{split} flight {index} has a closed-loop sentence at {row_interval_s:g} s and no labelled one")
        n = at[index]
        go_arounds = slice(int(labelled["go_around_offsets"][n]), int(labelled["go_around_offsets"][n + 1]))
        out[index] = ClosedLoopSentence(
            rows=SentenceRows(first_row=int(data["first_row"][k]), start=int(data["start_row"]),
                              grid=data["words"][rows], positions=data["positions"][rows],
                              correction=data["correction"][rows],
                              states=data["states"][states], on_interval=data["on_interval"][states]),
            withheld=Withheld(runway=str(records[index]["runway"]), runway_index=int(labelled["runway_index"][n]),
                              landing_time_utc=str(records[index]["landing_time_utc"]),
                              capture_row=int(labelled["capture_row"][n]),
                              go_around_rows=labelled["go_around_row"][go_arounds], stratum=str(labelled["stratum"][n]),
                              outcome=str(data["outcome"][k]), timed_out=bool(data["timed_out"][k]),
                              crossing_lateral_m=float(data["crossing_lateral_m"][k]),
                              crossing_vertical_m=float(data["crossing_vertical_m"][k]),
                              ability_share=float(data["ability_share"][k]),
                              lateral_m=data["lateral_m"][rows], vertical_m=data["vertical_m"][rows],
                              uncorrectable=data["uncorrectable"][rows], levelled_off=data["levelled_off"][rows],
                              observed_row=data["observed_row"][rows],
                              matched_row=data["matched_row"][rows]))
    return out
