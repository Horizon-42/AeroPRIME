"""The packets of a published comparison CZML that the viewer draws: ``POST /comparison/packets``.

A published category splits its groups into CZML files of up to ``--max-groups-per-czml`` groups (KRDU ``runway``: four
files of 31–44 MB, 1885 groups each with its result and replay). The viewer draws a SAMPLE of the groups (200 by default),
yet a static file is all or nothing: it downloaded 155 MB to draw 200 groups (2026-11-04, about 63 s on the user's
network). This route answers a file's document packet and the packets of the entity ids asked for, in the file's order;
an id the file does not hold (a group's ``ref-`` entity: the reference is the observed track) is not in the answer.

A file is read once and kept as each packet's JSON text (about the file's size in memory, never its parsed objects:
those are four to eight times larger); the last ``FILES_KEPT`` files are kept, a file changed on disk is read again.
Nothing is written.
"""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aeroviz_backend import paths
from data_roots import PUBLISHED_AIRPORTS_ROOT
from aeroviz_backend.http_errors import NotFound, Refused

DEFAULT_AIRPORTS_ROOT = PUBLISHED_AIRPORTS_ROOT
#: Files kept read: one category's files at the largest published airport (KRDU ``runway``: 4) twice over.
FILES_KEPT = 8

_CATEGORY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_FILE = re.compile(r"^comparison_[A-Za-z0-9._-]+\.czml$")


@dataclass(frozen=True)
class RawJson:
    """A JSON answer already written as text: the HTTP layer sends it as it is."""

    text: str


@dataclass(frozen=True)
class _ReadFile:
    signature: tuple[int, int]
    document: str
    packets: dict[str, str]


class ComparisonPackets:
    """``packets(airport, category, file, ids)``: the file's document packet and the asked packets (module docstring)."""

    def __init__(self, airports_root: Path = DEFAULT_AIRPORTS_ROOT) -> None:
        self.airports_root = Path(airports_root)
        self._files: OrderedDict[Path, _ReadFile] = OrderedDict()
        self._lock = threading.Lock()

    def packets(self, airport: Any, category: Any, file: Any, ids: Any) -> RawJson:
        """Refuses by name (`Refused`) a malformed field; `NotFound` for a file not published."""
        for name, value, pattern in (("airport", airport, paths.AIRPORT_CODE), ("category", category, _CATEGORY),
                                     ("file", file, _FILE)):
            if not isinstance(value, str) or pattern.fullmatch(value) is None:
                raise Refused(f"{name} {value!r} is not a published comparison {name}")
        if not isinstance(ids, list) or not ids or not all(isinstance(entity, str) for entity in ids):
            raise Refused("ids must be a non-empty list of entity ids")
        path = self.airports_root / airport / "comparison" / category / file
        read = self._read(path)
        wanted = set(ids)
        found = [text for entity, text in read.packets.items() if entity in wanted]
        return RawJson("[" + ",".join([read.document, *found]) + "]")

    def _read(self, path: Path) -> _ReadFile:
        try:
            stat = path.stat()
        except FileNotFoundError:
            raise NotFound(f"not published: {path}") from None
        signature = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            kept = self._files.get(path)
            if kept is not None and kept.signature == signature:
                self._files.move_to_end(path)
                return kept
        packets = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(packets, list) or not packets or packets[0].get("id") != "document":
            raise ValueError(f"{path.name}: a comparison CZML starts with its document packet")
        read = _ReadFile(
            signature,
            json.dumps(packets[0], separators=(",", ":")),
            {packet["id"]: json.dumps(packet, separators=(",", ":")) for packet in packets[1:]},
        )
        with self._lock:
            self._files[path] = read
            self._files.move_to_end(path)
            while len(self._files) > FILES_KEPT:
                self._files.popitem(last=False)
        return read
