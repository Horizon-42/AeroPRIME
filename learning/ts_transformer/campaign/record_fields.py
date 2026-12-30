"""The fields of a written record: a reader takes every one from the record (the user 2026-11-28).

A default is the newest design: a new campaign or run takes it. No reader fills a field the record does not hold: a
record written before a field existed is refused by name, and the field is added to it explicitly when the record is
needed (`experiments/add_record_fields`, which writes the value and a log beside the record). So a change of a default
changes no reading of a record.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Iterable, Mapping

#: The runner that adds a field to a record.
ADD_COMMAND = "./py -m ts_transformer.experiments add_record_fields"


def init_fields(cls: type) -> list[str]:
    """The fields a record of dataclass ``cls`` holds: those its constructor takes."""
    return [f.name for f in fields(cls) if f.init]


class MissingFields(ValueError):
    """A record written before some of its fields existed (an exception, not an exit: a server that opens records,
    the backend's Solve worker, reports it by name)."""


def require_fields(names: Iterable[str], recorded: Mapping[str, Any], what: str) -> None:
    """Refuse ``recorded`` (the record's ``what``) by name unless it holds every field of ``names``."""
    missing = sorted(set(names) - set(recorded))
    if missing:
        raise MissingFields(f"{what} written before {', '.join(missing)} existed: add each value to the record "
                         f"explicitly ({ADD_COMMAND} <record> --add NAME[=VALUE] ...)")
