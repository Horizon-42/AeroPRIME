"""What the three live-segment endpoints (`backend`, `prior`, `window`) share around a flight: reading a request's fields,
its page numbering, and the request scaffold (`Flight` → `AutopilotSegmentBackend.serve`), and the parsed Training samples
kept between clicks (`ListedSets`). Imported by all three at the top: `prior` and `window` read the airport rule and the
kept samples here, not through a lazy import of `backend` or a private member of it (audit D3, 2026-11-04)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from executor.params import ExecutorParams

from aeroviz_backend.autopilot_segment.errors import RequestRefused
from aeroviz_backend.paths import AIRPORT_CODE
from aeroviz_backend.autopilot_segment.fly import FlownSegment


#: The parsed Training samples kept (`ListedSets`): the last ones asked. A sample is up to ~85 MB of JSON on disk (the
#: published sets: 234 files over 1 MB, 1.2 GB) and 274 MB once parsed (measured 2026-11-04 on the largest, KRDU
#: majority_formal_r7_not_landed_20261012), so the page's current set and the one before it are kept, no more.
SAMPLES_KEPT = 2


def required_field(record: dict[str, Any], name: str) -> Any:
    if name not in record:
        raise RequestRefused(f"the request has no {name!r}")
    return record[name]


def whole(value: Any, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RequestRefused(f"{what} must be a whole number, got {value!r}")
    return value


def wind_on(payload: dict[str, Any]) -> bool:
    """The page's wind switch (``windOn``, the user 2026-11-21): off flies an air-referenced set in no wind
    (`fly.wind_switched`)."""
    value = required_field(payload, "windOn")
    if not isinstance(value, bool):
        raise RequestRefused(f"windOn must be true or false, got {value!r}")
    return value


def page_request(payload: dict[str, Any]) -> tuple[str, int]:
    """The page that asks (``clientId``) and the number it gave this request (``seq``)."""
    return str(required_field(payload, "clientId")), whole(required_field(payload, "seq"), "seq")


def require_split(split: str, splits: Sequence[str]) -> None:
    """A set's flights are of ``splits``, the service's caller's (D109): another split is refused by name."""
    if split not in splits:
        raise RequestRefused(f"a set's flights are of {tuple(splits)}, not {split!r}")


def require_airport(airport: str) -> None:
    if not AIRPORT_CODE.fullmatch(airport):
        raise RequestRefused(f"airport {airport!r} is not an airport code")


@dataclass(frozen=True)
class Flight:
    """A request's flight, found and its set opened OUTSIDE the request lock (audit B3, 2026-11-04: a request waiting for
    a set to open held every other page's click behind it): the artefact and the executor spec it is flown with, how it
    is flown (``fly``, under the request lock, stopped when ``superseded`` turns true) and what the answer says of it
    (``schema``: the endpoint's answer schema; ``answer``: the request's echo, then what follows the executor's and the
    artefact's names — the segment's payload; the answer's keys keep that order, which the frontend fixtures hold)."""

    schema: str
    instructions: Path
    executor: Path
    record: dict[str, Any]
    params: ExecutorParams
    fly: Callable[[Callable[[], bool]], FlownSegment]
    answer: Callable[[FlownSegment], tuple[dict[str, Any], dict[str, Any]]]


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_mtime_ns, status.st_size


class ListedSets:
    """Each asked set's index entry and sample (``files.listed_set``), parsed once and kept while the index stands as it
    was ((mtime, size); it is only appended to) — the last `SAMPLES_KEPT` asked (audit B5, 2026-11-04: each click read and
    parsed its set's sample again, 11 MB ~0.15 s). A sample file is never overwritten (an export writes a new set); its
    (mtime, size) is checked too. The kept sample is shared: its readers do not change it."""

    def __init__(self) -> None:
        self._kept: OrderedDict[tuple[str, Path, str], tuple[Any, Any, tuple[dict[str, Any], dict[str, Any]]]] = (
            OrderedDict())
        self._guard = threading.Lock()

    def listed_set(self, files: Any, training: Path, airport: str, set_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        key = (files.index_file, training, set_id)
        index_stamp = _stamp(training / files.index_file)
        with self._guard:
            kept = self._kept.get(key)
        if kept is not None and kept[0] == index_stamp and kept[1] == _stamp(training / kept[2][0]["file"]):
            listed = kept[2]
        else:
            listed = files.listed_set(training, airport, set_id)
            kept = (index_stamp, _stamp(training / listed[0]["file"]), listed)
        with self._guard:
            self._kept[key] = kept
            self._kept.move_to_end(key)
            while len(self._kept) > SAMPLES_KEPT:
                self._kept.popitem(last=False)
        return listed
