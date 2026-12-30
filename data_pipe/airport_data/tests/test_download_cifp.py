"""`download_cifp`: a cycle is extracted whole and refused without either file the readers need (no network: the
download is a local zip)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from airport_data.download_cifp import RECORD_NAME, download_cycle


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as out:
        for name, body in members.items():
            out.writestr(name, body)
    return path


def _fetch_of(source: Path):
    asked: list[str] = []

    def fetch(url: str, path: Path) -> None:
        asked.append(url)
        path.write_bytes(source.read_bytes())
    return fetch, asked


FULL = {"FAACIFP18": b"HDR01\n", "IN_CIFP.txt": b"KRDU SIAP R05LY\n", "CIFP Readme 2608.pdf": b"%PDF"}


def test_a_cycle_is_extracted_whole_with_its_record(tmp_path):
    source = _zip(tmp_path / "src.zip", FULL)
    fetch, asked = _fetch_of(source)
    target = download_cycle("260806", parent=tmp_path / "CIFP", fetch=fetch)
    assert target == tmp_path / "CIFP" / "CIFP_260806"
    assert asked == ["https://aeronav.faa.gov/Upload_313-d/cifp/CIFP_260806.zip"]
    for name, body in FULL.items():
        assert (target / name).read_bytes() == body
    record = json.loads((target / RECORD_NAME).read_text())
    assert record["zip_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert record["members"] == {name: len(body) for name, body in FULL.items()}
    assert [p.name for p in (tmp_path / "CIFP").iterdir()] == ["CIFP_260806"]      # no work directory left


def test_a_cycle_without_its_procedure_index_is_refused_and_leaves_nothing(tmp_path):
    fetch, _ = _fetch_of(_zip(tmp_path / "src.zip", {"FAACIFP18": b"HDR01\n"}))
    with pytest.raises(ValueError, match="IN_CIFP.txt"):
        download_cycle("260806", parent=tmp_path / "CIFP", fetch=fetch)
    assert list((tmp_path / "CIFP").iterdir()) == []


def test_an_existing_cycle_and_a_member_with_a_path_are_refused(tmp_path):
    (tmp_path / "CIFP" / "CIFP_260806").mkdir(parents=True)
    fetch, asked = _fetch_of(_zip(tmp_path / "src.zip", FULL))
    with pytest.raises(FileExistsError):
        download_cycle("260806", parent=tmp_path / "CIFP", fetch=fetch)
    assert asked == []
    fetch, _ = _fetch_of(_zip(tmp_path / "bad.zip", {**FULL, "../escape.txt": b"x"}))
    with pytest.raises(ValueError, match="plain file name"):
        download_cycle("260903", parent=tmp_path / "CIFP", fetch=fetch)
    assert [p.name for p in (tmp_path / "CIFP").iterdir()] == ["CIFP_260806"]      # the refused one left nothing
    with pytest.raises(ValueError, match="YYMMDD"):
        download_cycle("2608", parent=tmp_path / "CIFP", fetch=fetch)
