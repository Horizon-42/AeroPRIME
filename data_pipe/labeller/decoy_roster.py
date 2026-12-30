"""The runways in use of an artefact's flights (`labeller.decoy` item 2): written once beside the spec
(`write_decoy_runways`, by `instruction_spec`), read by every reader of the artefact (`load_decoys`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from data_roots import this_checkout
from io_utils import file_sha256, write_json_atomic
from labeller.artefact import load_candidates, signals_record
from labeller.decoy import flight_key
from traffic_scene.grid import parse_utc
from scenes.day_split import operational_day
from vocabulary.airport import AirportGeometry
from vocabulary.spec import VocabularySpec
from vocabulary.words import wrap180

#: The file of the runways in use, beside the spec, and its format.
DECOY_FILE = "decoy_runways.json"
DECOY_SCHEMA = "ts-decoy-runways-v1"


def _seconds(utc: str) -> float:
    return parse_utc(utc).timestamp()


@dataclass(frozen=True)
class Roster:
    """An airport's arrivals roster (its records' runway, landing time and `flight_key`), by landing time."""

    times: np.ndarray
    idents: list[str]
    keys: list[str]
    days: list[str]

    @classmethod
    def of(cls, records: Sequence[Mapping[str, Any]]) -> "Roster":
        times = np.array([_seconds(r["landing_time_utc"]) for r in records])
        order = np.argsort(times, kind="stable")
        return cls(times[order], [records[k]["runway"] for k in order], [records[k]["flight_key"] for k in order],
                   [operational_day(parse_utc(records[k]["landing_time_utc"])) for k in order])

    def in_use(self, flight: Mapping[str, Any], geometry: AirportGeometry, spec: VocabularySpec) -> list[int]:
        """The candidates labelled ``flight`` (its dataset id, runway and landing time) may be told as a decoy (the
        module docstring of `labeller.decoy`, item 2): the runways other arrivals of its own operating day landed on
        within `decoy_window_s` of its landing — never another day's, so a sealed test day is no context of a
        development flight (C32) — but its own, one that is no candidate and one more than
        `decoy_direction_limit_deg` from its own course."""
        index = {c.ident: k for k, c in enumerate(geometry.candidates)}
        own = index[flight["runway"]]
        course = geometry.candidates[own].course_deg
        landing = parse_utc(flight["landing_time_utc"])
        day, seconds = operational_day(landing), landing.timestamp()
        low = int(np.searchsorted(self.times, seconds - spec.decoy_window_s, side="left"))
        high = int(np.searchsorted(self.times, seconds + spec.decoy_window_s, side="right"))
        used = {self.idents[k] for k in range(low, high)
                if self.days[k] == day and self.keys[k] != flight_key(flight["dataset_id"])}
        return sorted(index[ident] for ident in used if ident in index and index[ident] != own
                      and abs(float(wrap180(geometry.candidates[index[ident]].course_deg - course)))
                      <= spec.decoy_direction_limit_deg)


def runways_in_use(directory: Path, spec: VocabularySpec) -> dict[str, Any]:
    """Every flight of the artefact (every split): the candidates it may be told as a decoy (module docstring item 2),
    by `flight_key`'s dataset id, and the rosters read."""
    record = signals_record(directory)
    geometries = load_candidates(directory)
    flights = [f for split in record["splits"].values() for f in split["flights"]]
    sources, runways = [], {}
    for airport in sorted({f["airport"] for f in flights}):
        recorded = next(s["arrival_manifest"] for s in record["sources"] if s["airport"] == airport)
        path = this_checkout(recorded)
        roster = Roster.of(json.loads(path.read_text(encoding="utf-8"))["records"])
        sources.append({"airport": airport, "arrival_manifest": str(path), "sha256": file_sha256(path)})
        for flight in (f for f in flights if f["airport"] == airport):
            runways[flight["dataset_id"]] = roster.in_use(flight, geometries[airport], spec)
    return {"sources": sources, "runways": runways}


def write_decoy_runways(directory: Path, spec: VocabularySpec) -> None:
    """``<directory>/decoy_runways.json`` (`runways_in_use`), written once beside the spec (never over one)."""
    path = directory / DECOY_FILE
    if path.exists():
        raise FileExistsError(f"{path} exists; an instruction artefact is never overwritten")
    write_json_atomic(path, {"schema": DECOY_SCHEMA, "spec_sha256": spec.sha256, **runways_in_use(directory, spec)})


@dataclass(frozen=True)
class Decoys:
    """The runways in use of an artefact's flights (`load_decoys`); ``runways`` None under a spec with no decoy."""

    runways: Mapping[str, Sequence[int]] | None

    def of(self, dataset_id: str) -> tuple[int, ...] | None:
        """The candidates flight ``dataset_id`` may be told as a decoy; None under a spec with no decoy."""
        return None if self.runways is None else tuple(self.runways[dataset_id])


def load_decoys(directory: Path, spec: VocabularySpec) -> Decoys:
    """The runways in use the artefact's readings read (`write_decoy_runways`): none under a spec with no decoy; the
    file is refused when written for another spec."""
    if not spec.decoy_share:
        return Decoys(None)
    record = json.loads((directory / DECOY_FILE).read_text(encoding="utf-8"))
    if record["schema"] != DECOY_SCHEMA or record["spec_sha256"] != spec.sha256:
        raise ValueError(f"{directory / DECOY_FILE} is no {DECOY_SCHEMA} file of spec {spec.sha256[:12]}")
    return Decoys(record["runways"])
