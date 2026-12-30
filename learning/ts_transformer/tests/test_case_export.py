"""The case library's reading (`experiments.case_export`): its fields refused by name, the tracked library read."""

from __future__ import annotations

import copy
import json

import pytest

from ts_transformer.experiments.case_export import LIBRARY, LIBRARY_SCHEMA, listed_ids, read_library
from ts_transformer.post import training_files as files
from data_roots import repo_path

CASE = {"id": "c1", "title": "A title", "why": "Why.", "found": "2026-11-22", "notes": [],
        "campaign": "outputs/learning/POOLED/post/x", "model": 9, "masks": None,
        "numbers": {"from": "train", "round": 10, "place": 3, "draw": 0},
        "window": {"airport": "KSTL", "flight": "KSTL:F", "row0_s": 1.0, "kind": "B"}}


def write(tmp_path, *cases):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"schema": LIBRARY_SCHEMA, "cases": list(cases), "elsewhere": []}), encoding="utf-8")
    return path


def test_a_case_is_read_with_its_set_id_and_split(tmp_path):
    [case] = read_library(write(tmp_path, CASE))
    assert (case.set_id, case.split, case.model) == ("case_c1", "train", 9)
    select = dict(CASE, numbers={"from": "select", "place": 3, "draw": 1}, model="start")
    assert read_library(write(tmp_path, select))[0].split == "select"


@pytest.mark.parametrize("change, named", [
    (lambda c: c.pop("why"), "fields"),
    (lambda c: c.update(extra=1), "fields"),
    (lambda c: c["numbers"].pop("round"), "numbers"),
    (lambda c: c["numbers"].update({"from": "val"}), "numbers"),
    (lambda c: c["window"].pop("kind"), "window fields"),
    (lambda c: c.update(model="r9"), "model"),
])
def test_a_case_without_its_fields_is_refused_by_name(tmp_path, change, named):
    case = copy.deepcopy(CASE)
    change(case)
    with pytest.raises(ValueError, match=named):
        read_library(write(tmp_path, case))


def test_a_case_id_twice_is_refused(tmp_path):
    with pytest.raises(ValueError, match="twice"):
        read_library(write(tmp_path, CASE, CASE))


def test_the_tracked_library_reads():
    assert read_library(repo_path(LIBRARY))


def test_an_airport_without_an_index_lists_no_set(tmp_path):
    assert listed_ids(tmp_path / "KSTL" / "training") == set()


def test_a_listed_case_set_is_found_so_the_export_skips_it(tmp_path):
    training = tmp_path / "KSTL" / "training"
    entry = {"id": "case_c1", "name": "A title", "file": "case_c1/sample.json"}
    files.FILES.write_set(training, "KSTL", entry, "{}", [])
    assert listed_ids(training) == {"case_c1"}
