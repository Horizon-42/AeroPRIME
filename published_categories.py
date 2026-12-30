"""The comparison categories manifest, `<published airports>/<ICAO>/comparison/categories.json`: the one reader, checker and
writer (architecture review 4.4, 2026-11-20). The CZML builder, the harvest's observed report and the experiment
publisher all write through it; a malformed file is refused by name, never replaced by an empty table.

The file is ``{"categories": [entry, …]}``, one entry per ``key``, sorted by key. Every entry carries `REQUIRED`
(the frontend's ``isComparisonCategory``, `apps/frontend/src/data/airportData.ts`); its other fields are the writer's.
Stdlib only, at the repository root beside `data_roots`: the builder runs as a plain script with only the root on its
path.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

FILE_NAME = "categories.json"
#: The fields every entry carries (MIRROR of the frontend's ``isComparisonCategory`` required fields).
REQUIRED = ("key", "label", "dir", "groups", "constrained")


def read(path: Path) -> list[dict[str, Any]]:
    """The entries of the manifest at ``path``; no file reads as no entries. A file that is not an object with a
    ``categories`` list of entries, each with `REQUIRED`, is refused."""
    path = Path(path)
    if not path.exists():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("categories"), list):
        raise ValueError(f"{path}: not a categories manifest (an object with a 'categories' list)")
    for entry in document["categories"]:
        _check(path, entry)
    return document["categories"]


def keys(path: Path) -> set[str]:
    """The keys the manifest at ``path`` lists."""
    return {entry["key"] for entry in read(path)}


def upsert(path: Path, entry: dict[str, Any]) -> int:
    """Add ``entry``, replacing the one of its key, and keep every other entry. Returns the number of entries."""
    _check(path, entry)
    entries = [kept for kept in read(path) if kept["key"] != entry["key"]] + [entry]
    _write(path, entries)
    return len(entries)


def refresh(path: Path, key: str, *, label: str, result_source: str, experiment: dict[str, Any] | None) -> bool:
    """Set the label, ``resultSource`` and ``experiment`` (removed when None) of the entry ``key``. Returns whether
    the manifest lists it; the file is written only when a field changed."""
    entries = read(path)
    found = [entry for entry in entries if entry["key"] == key]
    if not found:
        return False
    entry = found[0]
    before = dict(entry)
    entry["label"] = label
    entry["resultSource"] = result_source
    if experiment is None:
        entry.pop("experiment", None)
    else:
        entry["experiment"] = experiment
    if entry != before:
        _write(path, entries)
    return True


def _check(path: Path, entry: Any) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: a category entry is not an object: {entry!r}")
    missing = [field for field in REQUIRED if field not in entry]
    if missing:
        raise ValueError(f"{path}: category {entry.get('key')!r} has no {', '.join(missing)}")


def _write(path: Path, entries: list[dict[str, Any]]) -> None:
    """Write the entries sorted by key, atomically (a sibling temporary file, then a rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"categories": sorted(entries, key=lambda entry: entry["key"])}
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                     delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(document, output, indent=2, allow_nan=False)
        except BaseException:
            output.close()
            temporary.unlink()
            raise
    temporary.replace(path)
