"""The published reference-speed table: its contract, its math, and the packaged data."""

from __future__ import annotations

import json
import math

import pytest

from aircraft.reference_speeds import (
    CLASS_MEDIAN_KIND,
    REFERENCE_SPEEDS_SCHEMA,
    ReferenceSpeed,
    load_reference_speeds,
    reference_speed,
)

_SOURCES = {"faa": {"title": "t"}, "oem": {"title": "t"}}
_ROW = {
    "approach_speed_kt": 144, "approach_speed_min_kt": 140, "approach_speed_max_kt": 144,
    "approach_speed_source": "faa", "malw_kg": 66350, "malw_source": "faa",
    "min_mass_kg": 41412, "min_mass_kind": "OEW", "min_mass_source": "oem",
}


#: A class whose one member is the B738 row above.
_CLASSES = {"airliner": {"members": ["B738"]}}


def _write(tmp_path, types, sources=_SOURCES, schema=REFERENCE_SPEEDS_SCHEMA, classes=None):
    path = tmp_path / "table.json"
    classes = classes if classes is not None else {"airliner": {"members": [next(iter(types)).upper()]}}
    path.write_text(json.dumps({"schema": schema, "sources": sources, "min_mass_classes": classes, "types": types}))
    return path


def test_the_published_pair_scales_with_the_square_root_of_mass():
    entry = ReferenceSpeed("B738", 144.0, 140.0, 144.0, 66350.0, 41412.0, "OEW", "faa", "faa", "oem")
    assert entry.vref_kt(66350.0, edge="low") == pytest.approx(140.0)
    assert entry.vref_kt(66350.0, edge="high") == pytest.approx(144.0)
    # Empty weight: sqrt(41412/66350) = 0.790 -> 110.6 kt on the lower edge.
    assert entry.vref_kt(41412.0, edge="low") == pytest.approx(140.0 * math.sqrt(41412.0 / 66350.0))
    with pytest.raises(ValueError, match="mass"):
        entry.vref_kt(0.0, edge="low")


def test_a_table_row_is_validated_and_its_sources_must_be_listed(tmp_path):
    table = load_reference_speeds(_write(tmp_path, {"b738": _ROW}))
    assert table["B738"].min_mass_kind == "OEW" and table["B738"].approach_speed_min_kt == 140.0
    for broken, message in [
        ({**_ROW, "approach_speed_min_kt": 150}, "min <= main <= max"),
        ({**_ROW, "min_mass_kg": 70000}, "below malw_kg"),
        ({**_ROW, "malw_source": "nowhere"}, "not a listed source"),
        ({**_ROW, "min_mass_source": None}, "min_mass_kind and min_mass_source"),
        ({**_ROW, "approach_speed_kt": True}, "must be a number"),
        ({k: v for k, v in _ROW.items() if k != "min_mass_kg"}, "without min_mass_kg"),
        ({**_ROW, "min_mass_kgs": 41412}, "unknown keys"),
        ({**_ROW, "corroboration": [{"source": "nowhere", "vat_kt": 147}]}, "names no listed source"),
    ]:
        with pytest.raises(ValueError, match=message):
            load_reference_speeds(_write(tmp_path, {"B738": broken}))
    with pytest.raises(ValueError, match="expected schema"):
        load_reference_speeds(_write(tmp_path, {"B738": _ROW}, schema="other"))


def test_a_type_without_a_published_minimum_mass_is_allowed_and_says_so(tmp_path):
    row = {k: v for k, v in _ROW.items() if not k.startswith("min_mass")}
    row["corroboration"] = [{"source": "oem", "note": "listed source ids are accepted"}]
    entry = load_reference_speeds(_write(tmp_path, {"B738": _ROW, "C56X": row}, classes=_CLASSES))["C56X"]
    assert entry.min_mass_kg is None and entry.min_mass_kind is None and entry.min_mass_source is None
    assert entry.min_mass_class is None


def test_a_class_type_takes_the_median_ratio_of_its_published_members(tmp_path):
    """A type with no published minimum mass and a ``min_mass_class`` gets the class's median
    ``min_mass_kg / malw_kg`` times its own MALW, marked as derived; a member must be published."""
    light = {**_ROW, "malw_kg": 10000, "min_mass_kg": 5000}                   # ratio 0.5
    heavy = {**_ROW, "malw_kg": 10000, "min_mass_kg": 7000}                   # ratio 0.7
    middle = {**_ROW, "malw_kg": 10000, "min_mass_kg": 6000}                  # ratio 0.6
    unknown = {k: v for k, v in _ROW.items() if not k.startswith("min_mass")}
    classes = {"business_jet": {"members": ["LGHT", "HEVY", "MIDL"]}}
    table = load_reference_speeds(_write(
        tmp_path, {"LGHT": light, "HEVY": heavy, "MIDL": middle, "UNKN": {**unknown, "min_mass_class": "business_jet"}},
        classes=classes,
    ))
    entry = table["UNKN"]
    assert entry.min_mass_kg == pytest.approx(0.6 * 66350)
    assert (entry.min_mass_kind, entry.min_mass_source, entry.min_mass_class) == (CLASS_MEDIAN_KIND, None, "business_jet")
    assert table["MIDL"].min_mass_class is None
    for types, classes, message in [
        ({"LGHT": light, "UNKN": {**unknown, "min_mass_class": "turboprop"}},
         {"business_jet": {"members": ["LGHT"]}}, "not a listed class"),
        ({"LGHT": light, "UNKN": {**unknown, "min_mass_class": "business_jet"}},
         {"business_jet": {"members": ["UNKN"]}}, "has no published min_mass_kg"),
        ({"LGHT": {**light, "min_mass_class": "business_jet"}},
         {"business_jet": {"members": ["LGHT"]}}, "no published min_mass_kg"),
        ({"LGHT": light}, {}, "non-empty 'min_mass_classes'"),
        ({"LGHT": light}, {"business_jet": {"members": ["LGHT", "lght"]}}, "listed twice"),
        ({"LGHT": light}, {"business_jet": {"members": ["LGHT"], "ratio": 0.6}}, "unknown keys"),
    ]:
        with pytest.raises(ValueError, match=message):
            load_reference_speeds(_write(tmp_path, types, classes=classes))


def test_the_packaged_table_covers_the_fleet_and_pins_verified_values():
    """Spot checks read directly off the FAA Aircraft Characteristics Database
    (October 2024) rows and the manufacturer documents (docs/reference_speeds)."""
    b738 = reference_speed("b738")
    assert b738 is not None
    assert (b738.approach_speed_kt, b738.approach_speed_min_kt, b738.approach_speed_max_kt) == (144.0, 140.0, 144.0)
    assert b738.malw_kg == pytest.approx(146_275 * 0.45359237, abs=1.0)
    assert b738.min_mass_kg == pytest.approx(41_412.0) and b738.min_mass_kind == "OEW"
    a320 = reference_speed("A320")
    assert a320.approach_speed_kt == 136.0 and a320.malw_kg == pytest.approx(66_000.0, abs=1.0)
    e75l = reference_speed("E75L")
    assert e75l.approach_speed_kt == 126.0 and e75l.malw_kg == pytest.approx(34_000.0, abs=1.0)
    assert e75l.min_mass_kg == pytest.approx(21_500.0)
    crj9 = reference_speed("CRJ9")
    assert (crj9.approach_speed_min_kt, crj9.approach_speed_max_kt) == (132.0, 141.0)
    assert crj9.min_mass_kg == pytest.approx(20_412.0) and crj9.min_mass_kind == "MFW"
    # the two FAA cells that are wrong carry Boeing's figure instead (the provenance README's B739 and B737 rows)
    for code, malw in (("B739", 71_350.0), ("B737", 58_604.0)):
        row = reference_speed(code)
        assert (row.malw_kg, row.malw_source) == (malw, "boeing_737ng_acap_rev_c"), code
    for code in ("B38M", "B737", "B739", "A319", "A321", "A21N", "B39M", "A20N", "C56X", "B763", "B752"):
        assert reference_speed(code) is not None, code
    assert reference_speed("ZZZZ") is None
    # the classes the user decided on 2026-11-14 (business jets 0.655 over 24 types, airliners 0.642 over 35)
    e55p, a30b = reference_speed("E55P"), reference_speed("A30B")
    assert (e55p.min_mass_class, a30b.min_mass_class) == ("business_jet", "airliner")
    assert e55p.min_mass_kg / e55p.malw_kg == pytest.approx(0.655, abs=5e-4)
    assert a30b.min_mass_kg / a30b.malw_kg == pytest.approx(0.642, abs=5e-4)
