"""The wind fields an air-referenced spec reads (design `docs/wind_air_referenced_words.md` W4): each airport's field
(`AirportWinds`), refused unless its file is the one recorded beside the spec (`field_identity`). The words' frame
itself is the vocabulary's (`vocabulary.word_frame`). The executor flies the same field (`executor.in_wind`), so a
labelled sentence flies back to its track whatever the field's own error: the error lands in the word values.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from data_roots import WIND_FIELD_ROOT

from vocabulary.spec import VocabularySpec
from wind.field import WindField, path_for


def field_identity(root: Path = WIND_FIELD_ROOT) -> dict[str, str]:
    """Every airport's wind field under ``root`` by the SHA-256 of its file: what an air spec's readings read besides
    the flight (recorded beside the spec, `labeller.artefact.write_spec`)."""
    return {path.stem: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.glob("*.npz"))}


@dataclass
class AirportWinds:
    """The wind field each flight is read in under ``spec``: none under ``ground``; under ``air`` its airport's field,
    `wind.WindField` from ``root`` (`data_roots.WIND_FIELD_ROOT`, written by `madis.build_wind_field`), loaded once an
    airport and refused by name unless its file is the one ``recorded`` (`field_identity`; the record beside the
    artefact's spec, `labeller.artefact.load_winds`). A missing field raises (FileNotFoundError): an air spec reads no
    flight without its airport's wind."""

    spec: VocabularySpec
    recorded: dict[str, str] | None
    root: Path = WIND_FIELD_ROOT
    _loaded: dict[str, WindField] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if (self.spec.words_frame == "air") != (self.recorded is not None):
            raise ValueError("the wind fields are recorded exactly for an air-referenced spec")

    def of(self, airport: str) -> WindField | None:
        if self.recorded is None:
            return None
        if airport not in self._loaded:
            path = path_for(self.root, airport)
            loaded = WindField.load(path)
            if loaded.sha256 != self.recorded[airport]:
                raise ValueError(f"{path} is not the wind field recorded beside the spec: the readings would move")
            self._loaded[airport] = loaded
        return self._loaded[airport]

    def calm(self) -> "AirportWinds":
        """These winds with the wind switched off (`wind.field.WindField.calm`; the Training and Solve views' wind
        switch): every recorded airport's field loaded, sha-checked, and made calm."""
        if self.recorded is None:
            raise ValueError("a ground-referenced spec reads no wind: there is none to switch off")
        return AirportWinds(self.spec, self.recorded, self.root,
                            {airport: self.of(airport).calm() for airport in self.recorded})
