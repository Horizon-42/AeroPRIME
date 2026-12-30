"""The instruction artefact as the prior's instruction sequences (sentences): a `runs.SentenceSource` over the
closed-loop (labelled) instruction sequences of one row interval Δ, and the artefact's identity that a checkpoint
records.

Read-only, through the vocabulary's public interface: the spec, the day split, the candidate runways and their
vertical paths (`candidates.json`), the split's flight records, its sentence file (the strata) and its closed-loop file
(the sentences and their outcomes). A flight without a closed-loop sentence is not read, nor one the selection leaves
out (`prior.selection`). The test days are never asked for: the artefact holds only the development splits, and the
prior asks only for train, select and (for the base model's one readout) val. Whether today's code may read the
closed-loop sentences (their passed conformance record) is the runner's check: it imports the executor, the prior does
not.

Design: prior.md §5, §8, §12 (D63, D75, D111, D209); vocabulary.md §6 (D70, D74, D82, D111); outline.md (D21, D85).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from labeller.faults import faulty_flights
from labeller.artefact import (
    SPLITS,
    closed_loop_path,
    closed_loop_sentences,
    load_candidates,
    load_day_split,
    load_spec,
    load_winds,
    signals_flights,
)
from labeller.air import AirportWinds
from vocabulary.spec import VocabularySpec
from vocabulary.words import Words
from io_utils import file_sha256
from ts_transformer.prior.batch import SentenceRows
from ts_transformer.prior.inputs import reads_wind, sentence_rows
from ts_transformer.prior.selection import Stored, kept, require_rule, selection_record


def stored_sentences(directory: Path, interval_s: float, split: str) -> list[Stored]:
    """What the selection reads of each closed-loop sentence of ``split`` at Δ: its flight's airport, of the withheld
    fields its stratum and its stored outcome, and whether the instruction labelling marks its flight's observed track
    as faulty (`faulty_flights`, by the same place in the signals)."""
    flights = signals_flights(directory, split)
    faulty = faulty_flights(directory, split)
    return [Stored(split, flights[index]["airport"], sentence.withheld.stratum, sentence.withheld.outcome,
                   index in faulty)
            for index, sentence in closed_loop_sentences(directory, split, interval_s, load_spec(directory)).items()]


#: The entries of an identity that a checkpoint opens on, with the selection's rule: what the words and the inputs mean
#: (the spec, the candidate table, Δ) and the day split. The others describe the data and are not compared: the sha256
#: of the sentence and signal files, the selection's counts (only the val readers count again: val's, after their
#: claim, `require_selection_of`), the landings that an older checkpoint holds.
OPENED = ("spec_sha256", "day_split", "candidates", "row_interval_s")


def opened_entries(identity: Mapping[str, Any]) -> dict[str, Any]:
    """The entries of ``identity`` (an `artefact_identity`, stored or of today, or an `opening_identity`) that a
    checkpoint opens on: `OPENED` and the selection's rule."""
    return {**{key: identity[key] for key in OPENED}, "selection": {"rule": identity["selection"]["rule"]}}


def opening_identity(directory: Path, interval_s: float, selection: str) -> dict[str, Any]:
    """`opened_entries` of the artefact's identity at Δ = ``interval_s`` under the rule ``selection``, read without a
    sentence, an outcome or a file's sha256 (`checkpoint.open_prior`)."""
    return {"spec_sha256": load_spec(directory).sha256, "day_split": load_day_split(directory).to_dict(),
            "candidates": json.loads((directory / "candidates.json").read_text(encoding="utf-8")),
            "row_interval_s": interval_s, "selection": {"rule": require_rule(selection)}}


def artefact_identity(directory: Path, interval_s: float, selection: str) -> dict[str, Any]:
    """The identity of the artefact's data: `opening_identity` (the spec sha, the day split, the candidate table —
    `candidates.json`, the vertical paths in it — and Δ = ``interval_s``); the sha256 of the closed-loop sentence files
    of Δ and of the stored signals (whose faulty-track marks the selection reads), every development split; and the
    selection — its rule and, for each split, airport, stratum and outcome, the sentences kept and left out
    (`prior.selection.selection_record` of the rule ``selection``). A run writes it with its checkpoint; a checkpoint
    opens on its `opened_entries` alone."""
    opened = opening_identity(directory, interval_s, selection)
    return {**{key: opened[key] for key in OPENED},
            "sentence_files": {split: file_sha256(closed_loop_path(directory, split, interval_s)) for split in SPLITS},
            # the stored signals of each split (MIRROR of `labeller.artefact`'s ``signals_<split>.npz``): the
            # faulty-track marks are read from them
            "signals_files": {split: file_sha256(directory / f"signals_{split}.npz") for split in SPLITS},
            "selection": selection_record(selection, (s for split in SPLITS
                                                     for s in stored_sentences(directory, interval_s, split)))}


def require_selection_of(directory: Path, interval_s: float, identity: Mapping[str, Any], split: str) -> None:
    """Refuse a prior whose identity's selection counts of ``split`` are not those of the artefact's sentences today
    (their outcomes and their marks): the val readers' check of val after the claim of the val read (val is read once
    for each stage). Opening a prior counts no selection, and a reader of train or select does not call it."""
    record = identity["selection"]
    today = selection_record(record["rule"], stored_sentences(directory, interval_s, split))["counts"]
    if split not in today or split not in record["counts"]:
        raise ValueError(f"{directory}: no closed-loop sentence of {split} in the artefact or in the prior's identity")
    if today[split] != record["counts"][split]:
        raise ValueError(f"{directory}: the selection of {split} is not the prior's identity's (its outcomes or its "
                         f"faulty-track marks changed)")


def artefact_winds(directory: Path, spec: VocabularySpec, variant: str) -> AirportWinds | None:
    """The wind fields of the artefact ``directory`` (spec ``spec``) that a prior of ``variant`` reads
    (`labeller.artefact.load_winds`, each sha-checked when first read): None for a variant that reads no wind; a
    variant that reads it refuses a ground-referenced artefact by name (the fields are recorded beside an air spec
    only, W4). Every reader of a prior's rows takes its fields from here."""
    if not reads_wind(variant):
        return None
    if spec.words_frame != "air":
        raise ValueError(f"variant {variant!r} reads the wind: an air-referenced artefact's (its wind fields beside "
                         f"its spec), not {directory}'s {spec.words_frame}-referenced one")
    return load_winds(directory, spec)


class ArtefactSource:
    """The closed-loop sentences of an artefact at one Δ that the rule ``selection`` keeps, as `SentenceRows` of a
    variant (module docstring); each split's file is read once, on first use. The artefact is not changed."""

    def __init__(self, directory: Path, interval_s: float, variant: str, selection: str) -> None:
        self.directory, self.interval_s, self.variant = directory, interval_s, variant
        self.selection = require_rule(selection)
        spec = load_spec(directory)
        #: the artefact's wind fields when the variant reads the wind (`artefact_winds`)
        self.winds = artefact_winds(directory, spec, variant)
        self.words = Words(spec)
        self.geometries = load_candidates(directory)
        self._split: dict[str, dict[str, list[SentenceRows]]] = {}

    def sentences(self, split: str, airport: str) -> list[SentenceRows]:
        if split not in SPLITS:
            raise ValueError(f"the prior reads the development splits {SPLITS}, not {split!r}")
        if airport not in self.geometries:
            raise ValueError(f"{airport} is not an airport of {self.directory}")
        if split not in self._split:
            self._split[split] = self._read(split)
        return self._split[split][airport]

    def _read(self, split: str) -> dict[str, list[SentenceRows]]:
        stored = closed_loop_sentences(self.directory, split, self.interval_s, self.words.spec)
        flights = signals_flights(self.directory, split)
        faulty = faulty_flights(self.directory, split)           # marks leave out, like outcomes, never an input
        # every airport of the artefact, also one with no sentence in this split (a small split can have none)
        out: dict[str, list[SentenceRows]] = {code: [] for code in self.geometries}
        for index, sentence in stored.items():
            if not kept(self.selection, sentence.withheld.outcome, index in faulty):
                continue
            flight = flights[index]
            code = flight["airport"]
            out[code].append(sentence_rows(           # the rows alone are an input
                sentence.rows, flight, self.geometries[code], self.words, interval_s=self.interval_s, split=split,
                variant=self.variant, wind=None if self.winds is None else self.winds.of(code)))
        return out
