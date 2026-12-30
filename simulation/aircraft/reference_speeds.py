"""Published per-type approach speeds and the weights they are quoted at (stdlib only).

The threshold speed gate (``simulation/judge/speed_gate.py``) anchors on the approach speed
each aircraft TYPE publishes -- not on a stall model -- so every bound traces to a
document a reader can open. Since 2026-09-23 the aircraft model reads the same rows for its
approach envelope (``aircraft.aircraft_sets.Approach``): the scenario target and the
optimizer's terminal speed, so a row edited here moves the gate and the model together. The table ``reference_speeds.json`` beside this module is
hand-curated from those documents; ``docs/reference_speeds/README.md`` is the
provenance index (URL, retrieval date, SHA-256, page) for every number in it, and the
downloaded sources live under ``data/reference_speeds/`` (git-ignored, re-fetched by
``docs/reference_speeds/fetch_sources.sh``).

Per type the table carries:

* ``approach_speed_kt``      -- the FAA Aircraft Characteristics Database
  ``Approach_Speed_knot``: indicated airspeed at the Maximum Allowable Landing Weight,
  the highest value over the landing flap configurations the Flight Standardization
  Board reports; ``approach_speed_min_kt`` / ``approach_speed_max_kt`` are the FAA's
  dual flap-configuration values where it gives them (else equal to the main value);
* ``malw_kg``                -- the landing weight the speed is quoted at;
* ``min_mass_kg``            -- the lowest PUBLISHED operating mass of the type
  (manufacturer minimum flight weight, OEW or BOW; ``min_mass_kind`` says which), or
  null when no document states one;
* ``min_mass_class``         -- for a type with no published minimum mass: the class whose
  ratio stands in for it (the user, 2026-11-14). A class (the table's ``min_mass_classes``)
  lists its member types; its ratio is the MEDIAN of their published ``min_mass_kg / malw_kg``,
  computed here from those rows, and a class type's minimum mass is that ratio times its own
  MALW (``min_mass_kind`` = ``CLASS_MEDIAN_KIND``, no source: it is derived, and says so).

Speed scales with the square root of mass at constant lift coefficient, so the
published pair (speed at MALW) gives the reference speed at any mass:

    V_ref(m) = V_published * sqrt(m / MALW)

That is the ONE piece of physics this module applies; it is the same law
``aircraft.aero_params.stall_speed_ms`` embodies, evaluated here from a published
anchor instead of a modelled Cl_max.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any, Literal, Mapping

REFERENCE_SPEEDS_SCHEMA = "aircraft-reference-speeds-v2"
#: The ``min_mass_kind`` of a minimum mass derived from a class's median ratio (module docstring).
CLASS_MEDIAN_KIND = "class median ratio"
REFERENCE_SPEEDS_PATH = Path(__file__).with_name("reference_speeds.json")

Edge = Literal["low", "high"]


@dataclass(frozen=True)
class ReferenceSpeed:
    """One type's published approach speed and the masses that frame it."""

    typecode: str
    approach_speed_kt: float
    approach_speed_min_kt: float
    approach_speed_max_kt: float
    malw_kg: float
    min_mass_kg: float | None
    min_mass_kind: str | None
    # Source ids (keys of the table's ``sources`` block) per fact.
    approach_speed_source: str
    malw_source: str
    min_mass_source: str | None
    # The class whose median ratio gave ``min_mass_kg`` (module docstring); None: the mass is published (or absent).
    min_mass_class: str | None = None

    def vref_kt(self, mass_kg: float, *, edge: Edge) -> float:
        """The published speed at ``mass_kg``: the lower flap-configuration value
        (``edge="low"``) or the higher one (``edge="high"``), scaled by sqrt(m/MALW)."""
        if not math.isfinite(mass_kg) or mass_kg <= 0.0:
            raise ValueError(f"{self.typecode}: mass must be a positive finite number, got {mass_kg!r}")
        base = self.approach_speed_min_kt if edge == "low" else self.approach_speed_max_kt
        return base * math.sqrt(mass_kg / self.malw_kg)


def _positive(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{where} must be positive and finite, got {value!r}")
    return numeric


_ROW_KEYS = frozenset({
    "approach_speed_kt", "approach_speed_min_kt", "approach_speed_max_kt",
    "approach_speed_source", "approach_speed_note",
    "malw_kg", "malw_source", "malw_note",
    "min_mass_kg", "min_mass_kind", "min_mass_source", "min_mass_note", "min_mass_class",
    "corroboration",
})


def _entry(typecode: str, row: Mapping[str, Any], sources: Mapping[str, Any]) -> ReferenceSpeed:
    where = f"reference_speeds[{typecode}]"
    unknown = set(row) - _ROW_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    main = _positive(row.get("approach_speed_kt"), f"{where}.approach_speed_kt")
    low = _positive(row.get("approach_speed_min_kt", main), f"{where}.approach_speed_min_kt")
    high = _positive(row.get("approach_speed_max_kt", main), f"{where}.approach_speed_max_kt")
    if not low <= main <= high:
        raise ValueError(f"{where}: expected min <= main <= max, got {low}, {main}, {high}")
    malw = _positive(row.get("malw_kg"), f"{where}.malw_kg")
    min_mass = row.get("min_mass_kg")
    min_mass_kind = row.get("min_mass_kind")
    min_mass_source = row.get("min_mass_source")
    if min_mass is not None:
        min_mass = _positive(min_mass, f"{where}.min_mass_kg")
        if min_mass >= malw:
            raise ValueError(f"{where}: min_mass_kg {min_mass} must be below malw_kg {malw}")
        if not isinstance(min_mass_kind, str) or not isinstance(min_mass_source, str):
            raise ValueError(f"{where}: min_mass_kg needs min_mass_kind and min_mass_source")
    elif min_mass_kind is not None or min_mass_source is not None:
        raise ValueError(
            f"{where}: min_mass_kind/min_mass_source without min_mass_kg (a mistyped key?)"
        )
    min_mass_class = row.get("min_mass_class")
    if min_mass_class is not None and (min_mass is not None or not isinstance(min_mass_class, str)):
        raise ValueError(f"{where}: min_mass_class names a class (a string) for a type with no published min_mass_kg")
    for key in ("approach_speed_source", "malw_source"):
        if row.get(key) not in sources:
            raise ValueError(f"{where}.{key} {row.get(key)!r} is not a listed source")
    if min_mass_source is not None and min_mass_source not in sources:
        raise ValueError(f"{where}.min_mass_source {min_mass_source!r} is not a listed source")
    for item in row.get("corroboration", ()):
        if not isinstance(item, Mapping) or item.get("source") not in sources:
            raise ValueError(f"{where}.corroboration entry {item!r} names no listed source")
    return ReferenceSpeed(
        typecode=typecode,
        approach_speed_kt=main,
        approach_speed_min_kt=low,
        approach_speed_max_kt=high,
        malw_kg=malw,
        min_mass_kg=min_mass,
        min_mass_kind=min_mass_kind if min_mass is not None else None,
        approach_speed_source=str(row["approach_speed_source"]),
        malw_source=str(row["malw_source"]),
        min_mass_source=min_mass_source if min_mass is not None else None,
        min_mass_class=min_mass_class,
    )


def _class_ratios(classes: Any, table: Mapping[str, ReferenceSpeed]) -> dict[str, float]:
    """Each class's median published ``min_mass_kg / malw_kg`` over its members (module docstring)."""
    if not isinstance(classes, dict) or not classes:
        raise ValueError("reference_speeds: needs a non-empty 'min_mass_classes' object")
    ratios = {}
    seen: set[str] = set()
    for name, block in classes.items():
        members = block.get("members") if isinstance(block, Mapping) else None
        if not isinstance(members, list) or not members:
            raise ValueError(f"reference_speeds.min_mass_classes[{name}]: needs a non-empty 'members' list")
        if set(block) - {"members", "note"}:
            raise ValueError(f"reference_speeds.min_mass_classes[{name}]: unknown keys {sorted(set(block) - {'members', 'note'})}")
        codes = [str(code).upper() for code in members]
        if len(set(codes)) != len(codes) or seen & set(codes):
            raise ValueError(f"reference_speeds.min_mass_classes[{name}]: a member is listed twice")
        seen |= set(codes)
        for code in members:
            entry = table.get(str(code).upper())
            if entry is None or entry.min_mass_kg is None:
                raise ValueError(
                    f"reference_speeds.min_mass_classes[{name}]: member {code} has no published min_mass_kg"
                )
        ratios[name] = median(table[str(c).upper()].min_mass_kg / table[str(c).upper()].malw_kg for c in members)
    return ratios


def load_reference_speeds(path: Path = REFERENCE_SPEEDS_PATH) -> dict[str, ReferenceSpeed]:
    """Read and validate the table; every row must trace to a listed source, every class minimum mass to its class's
    published members."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != REFERENCE_SPEEDS_SCHEMA:
        raise ValueError(
            f"{path}: expected schema {REFERENCE_SPEEDS_SCHEMA!r}, got {data.get('schema')!r}"
        )
    sources = data.get("sources")
    types = data.get("types")
    if not isinstance(sources, dict) or not sources or not isinstance(types, dict) or not types:
        raise ValueError(f"{path}: needs non-empty 'sources' and 'types' objects")
    table = {code.upper(): _entry(code.upper(), row, sources) for code, row in types.items()}
    ratios = _class_ratios(data.get("min_mass_classes"), table)
    for code, entry in table.items():
        if entry.min_mass_class is not None:
            if entry.min_mass_class not in ratios:
                raise ValueError(f"reference_speeds[{code}].min_mass_class {entry.min_mass_class!r} is not a listed class")
            table[code] = replace(
                entry, min_mass_kg=ratios[entry.min_mass_class] * entry.malw_kg, min_mass_kind=CLASS_MEDIAN_KIND
            )
    return table


@lru_cache(maxsize=1)
def _table() -> dict[str, ReferenceSpeed]:
    return load_reference_speeds()


def reference_speed(typecode: str) -> ReferenceSpeed | None:
    """The packaged table's entry for an ICAO type designator, or None when the type
    has no published entry (the gate grades speed indeterminate and says so; the aircraft
    model refuses the type)."""
    return _table().get(typecode.upper())


@lru_cache(maxsize=1)
def reference_speeds_identity() -> dict[str, Any]:
    """Which table a result was computed against: the packaged file's sha256 and row count."""
    return {
        "sha256": hashlib.sha256(REFERENCE_SPEEDS_PATH.read_bytes()).hexdigest(),
        "types": len(_table()),
    }
