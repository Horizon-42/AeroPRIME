"""The comparison categories manifest (`published_categories`): one reader, checker and writer (architecture review 4.4)."""

from __future__ import annotations

import json
import re

import pytest

import published_categories as pc

ENTRY = {"key": "runway", "label": "Runway target", "dir": "runway", "groups": 3, "constrained": False}


def test_no_file_reads_as_no_entries(tmp_path):
    assert pc.read(tmp_path / pc.FILE_NAME) == []


@pytest.mark.parametrize("text", ['[]', '{"categories": {}}', '{"categories": [1]}',
                                  '{"categories": [{"key": "a", "label": "A"}]}'])
def test_a_malformed_manifest_is_refused_by_name_and_left_alone(tmp_path, text):
    manifest = tmp_path / pc.FILE_NAME
    manifest.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(manifest))):
        pc.upsert(manifest, ENTRY)
    assert manifest.read_text(encoding="utf-8") == text


def test_an_entry_without_a_required_field_is_refused(tmp_path):
    with pytest.raises(ValueError, match="has no constrained"):
        pc.upsert(tmp_path / pc.FILE_NAME, {k: v for k, v in ENTRY.items() if k != "constrained"})


def test_refresh_sets_the_derived_fields_and_drops_an_experiment(tmp_path):
    manifest = tmp_path / pc.FILE_NAME
    pc.upsert(manifest, {**ENTRY, "experiment": {"id": "x"}, "datasetSplit": "val"})
    assert pc.refresh(manifest, "runway", label="New", result_source="experiment", experiment=None)
    (entry,) = json.loads(manifest.read_text(encoding="utf-8"))["categories"]
    assert entry == {**ENTRY, "label": "New", "resultSource": "experiment", "datasetSplit": "val"}
    assert not pc.refresh(manifest, "other", label="X", result_source="experiment", experiment=None)
    assert pc.keys(manifest) == {"runway"}
