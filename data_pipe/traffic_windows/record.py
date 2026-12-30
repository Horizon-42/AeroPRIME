"""A traffic window as a record: the one format every method reads a window from (the two-tier model's round records
and readouts, the fixed test windows, the optimizer), so that every method flies the same aircraft from the same times.

* **t0** — the anchor's first predicted step: its row 0 plus `grid.OBSERVATION_S`;
* **the commanded aircraft** — the anchor first, then the others in the order of their row 0 (``commanded``);
* **taken over** — an aircraft with given rows (``given_rows[k] > 0``) was in the air before t0 and is commanded from
  t0, from its recorded state there;
* **joins** — every other commanded aircraft starts at its own first predicted step, in [t0, t0 + L);
* **span** — L, ``span_s``; L = 0 only for a real window of one commanded aircraft (stage C's window; the Solve view's
  modes single and multiOne fly it); **kind** — the kind the window is recorded as
  (`traffic_windows.kind_names.RECORDED_KINDS`) and the fields of an augmented kind (`KIND_FIELDS`).

`window_record` writes a window (`traffic_windows.scene.Window`) as its record's JSON form (`WindowRecord.to_json`), the
form a stage D round writes into ``round_<r>/round.json`` (key ``windows``). A flight is named by its scene key,
``"<airport>:<flight_key>"`` (`scene_key`, a MIRROR of ``flight_series.series.FlightSeries.dataset_id``).

Moved here from `scenes.windows` (architecture plan step 4.4): its kinds were a mirror of the two-tier model's, and are
now the layer's own. It imports only the grid and the kinds' names (`traffic_windows.kind_names`), so the optimizer
reads a record without the scene, the labeller or the vocabulary.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from traffic_scene.grid import OBSERVATION_S
from traffic_windows.kind_names import COMPRESSED, REAL, kind_of
from traffic_windows.kind_names import RECORDED_KINDS as KINDS

if TYPE_CHECKING:
    from traffic_windows.scene import Window

#: The fields a window of a kind other than ``real`` adds: the flights it moved, its start's move and (compressed) its
#: c.
KIND_FIELDS = ("moved", "start_move", "compression")
_REQUIRED = ("anchor", "row0_s", "span_s", "commanded", "shifts_s", "kind")


def scene_key(airport: str, flight_key: str) -> str:
    """A flight's key in a scene: its airport and its `trajectory_data_process.identity.flight_key`."""
    return f"{airport}:{flight_key}"


def split_scene_key(key: str) -> tuple[str, str]:
    """``(airport, flight_key)`` of a scene key (`scene_key`)."""
    airport, sep, flight = key.partition(":")
    if not sep or not airport or not flight:
        raise ValueError(f"a scene key is '<airport>:<flight_key>', got {key!r}")
    return airport, flight


@dataclass(frozen=True)
class WindowRecord:
    """One window (module docstring). ``kind_fields`` holds the fields of an augmented kind (`KIND_FIELDS`), empty for
    a real window."""

    anchor: str
    row0_s: float
    span_s: float
    commanded: tuple[str, ...]
    shifts_s: tuple[float, ...]
    kind: str
    given_rows: tuple[int, ...]
    kind_fields: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.commanded)
        if n == 0 or self.commanded[0] != self.anchor:
            raise ValueError(f"{self.anchor}: the anchor is the first commanded aircraft, got {self.commanded[:1]}")
        if len(set(self.commanded)) != n:
            raise ValueError(f"{self.anchor}: a window commands each flight once")
        if len(self.shifts_s) != n or len(self.given_rows) != n:
            raise ValueError(f"{self.anchor}: one shift and one count of given rows per commanded aircraft")
        if self.kind not in KINDS:
            raise ValueError(f"{self.anchor}: a window's kind is one of {KINDS}, not {self.kind!r}")
        if self.span_s < 0.0 or (self.span_s == 0.0 and (n > 1 or self.kind != REAL)):
            raise ValueError(f"{self.anchor}: a window's span is above 0 s, or 0 s for a real window of one commanded "
                             f"aircraft; got {self.span_s:g} s for a {self.kind} window of {n}")
        if self.given_rows[0] != 0 or min(self.given_rows) < 0:
            raise ValueError(f"{self.anchor}: the anchor has no given rows and no aircraft a negative count")
        if (self.kind == REAL and self.kind_fields) or set(self.kind_fields) - set(KIND_FIELDS):
            # a D146 window compressed by shifts alone has no kind fields either (its kind comes from the shifts)
            raise ValueError(f"{self.anchor}: a real window has no kind fields, another kind only {KIND_FIELDS}")
        split_scene_key(self.anchor)

    @property
    def airport(self) -> str:
        return split_scene_key(self.anchor)[0]

    @property
    def t0_s(self) -> float:
        """t0 (UTC epoch, s): the anchor's first predicted step."""
        return self.row0_s + OBSERVATION_S

    def taken_over(self, member: int) -> bool:
        """Whether commanded aircraft ``member`` is taken over at t0 (it has given rows)."""
        return self.given_rows[member] > 0

    def start_s(self, member: int, first_step_s: float) -> float:
        """Where commanded aircraft ``member`` starts to be commanded (UTC epoch, s), given its own first predicted step
        ``first_step_s`` on its record (`grid.first_step_utc_s` of its entry): t0 for the anchor and a taken-over
        aircraft, else its first step moved by its shift (a compressed window moves a joining aircraft's record), which
        must lie in [t0, t0 + L) — a record that disagrees with the caller's grid is refused."""
        first_step_s += self.shifts_s[member]
        if member == 0 or self.taken_over(member):
            if first_step_s > self.t0_s + 1e-6:
                raise ValueError(f"{self.commanded[member]}: commanded from t0 but its first step is after t0")
            return self.t0_s
        if not self.t0_s - 1e-6 <= first_step_s < self.t0_s + self.span_s:
            raise ValueError(f"{self.commanded[member]}: joins at {first_step_s:.0f}, outside [t0, t0 + L) = "
                             f"[{self.t0_s:.0f}, {self.t0_s + self.span_s:.0f})")
        return first_step_s

    def to_json(self) -> dict[str, Any]:
        """The record as stage D writes it: the six fields, an augmented kind's fields, and ``given_rows`` only when an
        aircraft is taken over (a window without one never had the field)."""
        record: dict[str, Any] = {"anchor": self.anchor, "row0_s": self.row0_s, "span_s": self.span_s,
                                  "commanded": list(self.commanded), "shifts_s": list(self.shifts_s),
                                  "kind": self.kind}
        record |= dict(self.kind_fields)          # ``|=`` merges a dict in place (Python 3.9+)
        if any(self.given_rows):
            record["given_rows"] = list(self.given_rows)
        return record

    @classmethod
    def from_json(cls, record: Mapping[str, Any]) -> "WindowRecord":
        """A record as `to_json` writes it; any other field is refused by name."""
        missing = [k for k in _REQUIRED if k not in record]
        unknown = set(record) - set(_REQUIRED) - set(KIND_FIELDS) - {"given_rows"}
        if missing or unknown:
            raise ValueError(f"a window record has the fields {_REQUIRED} (+ {KIND_FIELDS}, given_rows): "
                             f"missing {missing}, unknown {sorted(unknown)}")
        commanded = tuple(record["commanded"])
        given = tuple(int(g) for g in record["given_rows"]) if "given_rows" in record else (0,) * len(commanded)
        return cls(anchor=record["anchor"], row0_s=float(record["row0_s"]), span_s=float(record["span_s"]),
                   commanded=commanded, shifts_s=tuple(float(s) for s in record["shifts_s"]), kind=record["kind"],
                   given_rows=given, kind_fields={k: record[k] for k in KIND_FIELDS if k in record})


#: The format of a fixed window set's files (the test windows every method reads, `traffic_windows.fixed_sets`; D295,
#: the architecture plan step 4): the ``windows`` of a ``real.json`` or ``augmented.json``, each ``{"place",
#: "window"}`` (an augmented one also ``from_real``), with what built the set, the flights each method cannot fly and
#: the windows left out by reason. The set of 2026-11-09 (``ts-fixed-windows-v1``, drawn on the two-tier model's
#: anchors) is a record, refused by name.
FIXED_WINDOWS_SCHEMA = "traffic-fixed-windows-v1"


def window_record(window: Window) -> dict[str, Any]:
    """``window`` as its record's JSON form (module docstring): its anchor, its row 0, its span, its commanded flights,
    each one's shift, the kind it is recorded as (`kind_of`) and that kind's fields — the flights it moved, its start's
    move and a compressed window's c — and each commanded aircraft's given rows when one is taken over."""
    kind = kind_of(window)
    fields: dict[str, Any] = {}
    if window.kind != REAL:
        fields = {"moved": [list(m) for m in window.moved], "start_move": asdict(window.start_move)}
        if window.kind == COMPRESSED:
            fields["compression"] = window.compression
    return WindowRecord(anchor=window.commanded.key, row0_s=window.row0_s, span_s=window.span_s,
                        commanded=tuple(record.key for record in window.commanded_all),
                        shifts_s=(0.0, *(item.shift_s for item in window.joined)), kind=kind,
                        given_rows=tuple(window.given_rows().tolist()), kind_fields=fields).to_json()


def read_fixed_windows(path: str | Path) -> tuple[dict[str, Any], list[tuple[int, WindowRecord]]]:
    """A fixed window set's file: what built it (every field but ``windows``) and its windows with their places, in
    their order; another format is refused by name."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["schema"] != FIXED_WINDOWS_SCHEMA:
        raise ValueError(f"{path}: format {data['schema']!r}, not {FIXED_WINDOWS_SCHEMA!r}")
    header = {key: value for key, value in data.items() if key != "windows"}
    return header, [(int(item["place"]), WindowRecord.from_json(item["window"])) for item in data["windows"]]


#: The two lists of a fixed set (the builder `fixed_windows` writes both).
FIXED_LISTS = ("real", "augmented")
#: A fixed set directory's checksum file (`fixed_windows` writes it).
SUMS = "SHA256SUMS"


def checked_list(directory: Path, name: str, *, test: bool) -> tuple[Path, dict[str, Any]]:
    """The list ``name`` of the fixed set ``directory`` and its header, after its checksum: refused when the file differs
    from the set's `SUMS`, or it is not a list of that name. The test days are opened only when asked (C32): a list of
    the test days is refused without ``test``, any other list with it. Every method reads its list through it."""
    path = directory / f"{name}.json"
    sums = dict(reversed(line.split(maxsplit=1)) for line in (directory / SUMS).read_text().splitlines() if line)
    if sums.get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest():
        raise SystemExit(f"{path} is not the file its set's {SUMS} names")
    header, _ = read_fixed_windows(path)
    if header["list"] != name:
        raise SystemExit(f"{path}: the {header['list']} list, not the {name} list")
    if (header["split"] == "test") != test:
        raise SystemExit(f"{path}: a list of the {header['split']} days; " + (
            "--test reads only a list of the test days" if test else "the test days are read only with --test"))
    return path, header


def read_round_windows(round_json: str | Path) -> list[WindowRecord]:
    """The windows of one round of a stage D campaign (``round_<r>/round.json``, key ``windows``), in their order."""
    data = json.loads(Path(round_json).read_text(encoding="utf-8"))
    return [WindowRecord.from_json(w) for w in data["windows"]]
