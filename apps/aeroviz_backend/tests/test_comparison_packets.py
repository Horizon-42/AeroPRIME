"""`POST /comparison/packets` (`apps/aeroviz_backend/comparison_packets.py`) and the HTTP layer's gzip answer."""

from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path

import pytest

from aeroviz_backend import comparison_packets
from aeroviz_backend.comparison_packets import ComparisonPackets, RawJson
from aeroviz_backend.http_server import AeroVizBackendApp, AeroVizRequestHandler

DOCUMENT = {"id": "document", "version": "1.0", "clock": {"interval": "2026-04-01T08:00:00Z/2026-04-01T08:10:00Z"}}


def _packet(entity: str) -> dict:
    return {"id": entity, "position": {"epoch": "2026-04-01T08:00:00Z", "cartographicDegrees": [0, -78.8, 35.9, 900]}}


def _publish(root: Path, packets: list[dict], name: str = "comparison_KRDU_05L_abc.czml") -> Path:
    path = root / "KRDU" / "comparison" / "runway" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([DOCUMENT, *packets]), encoding="utf-8")
    return path


def test_answers_the_document_and_the_asked_packets_in_the_files_order(tmp_path):
    _publish(tmp_path, [_packet(entity) for entity in ("opt-a", "sim-a", "opt-b", "sim-b")])
    answer = ComparisonPackets(tmp_path).packets("KRDU", "runway", "comparison_KRDU_05L_abc.czml",
                                                 ["sim-b", "opt-a", "ref-a"])     # ref-a: the reference is not in a file
    assert [packet["id"] for packet in json.loads(answer.text)] == ["document", "opt-a", "sim-b"]
    assert json.loads(answer.text)[0] == DOCUMENT


def test_reads_a_file_again_once_it_changed_on_disk(tmp_path):
    path = _publish(tmp_path, [_packet("opt-a")])
    packets = ComparisonPackets(tmp_path)
    assert len(json.loads(packets.packets("KRDU", "runway", path.name, ["opt-a", "opt-b"]).text)) == 2
    _publish(tmp_path, [_packet("opt-a"), _packet("opt-b")])
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert len(json.loads(packets.packets("KRDU", "runway", path.name, ["opt-a", "opt-b"]).text)) == 3


def test_keeps_only_the_last_files_read(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison_packets, "FILES_KEPT", 2)
    names = [_publish(tmp_path, [_packet("opt-a")], f"comparison_KRDU_{i}.czml").name for i in range(3)]
    packets = ComparisonPackets(tmp_path)
    for name in names:
        packets.packets("KRDU", "runway", name, ["opt-a"])
    assert [path.name for path in packets._files] == names[1:]


@pytest.mark.parametrize("airport, category, file, ids", [
    ("../KRDU", "runway", "comparison_x.czml", ["opt-a"]),
    ("KRDU", "../../secrets", "comparison_x.czml", ["opt-a"]),
    ("KRDU", "runway", "../comparison_x.czml", ["opt-a"]),
    ("KRDU", "runway", "comparison_index.json", ["opt-a"]),
    ("KRDU", "runway", "comparison_x.czml", []),
    ("KRDU", "runway", "comparison_x.czml", "opt-a"),
    (None, "runway", "comparison_x.czml", ["opt-a"]),
])
def test_refuses_by_name_what_is_not_a_published_file_or_a_list_of_ids(tmp_path, airport, category, file, ids):
    with pytest.raises(ValueError, match="is not a published comparison|ids must be"):
        ComparisonPackets(tmp_path).packets(airport, category, file, ids)


def test_the_route_answers_a_file_not_published_with_404(tmp_path):
    _publish(tmp_path, [_packet("opt-a")])
    app = AeroVizBackendApp(comparison_packets=ComparisonPackets(tmp_path))
    status, answer, _ = app.handle_post("/comparison/packets", {
        "airport": "KRDU", "category": "runway", "file": "comparison_KRDU_05L_abc.czml", "ids": ["opt-a"]})
    assert status == 200 and isinstance(answer, RawJson)
    status, answer, _ = app.handle_post("/comparison/packets", {
        "airport": "KRDU", "category": "runway", "file": "comparison_KRDU_23R_abc.czml", "ids": ["opt-a"]})
    assert status == 404 and "comparison_KRDU_23R_abc.czml" in answer["error"]


class _App:
    def __init__(self, answer):
        self.answer = answer

    def handle_get(self, _path):
        return 200, self.answer


def _get(answer, accept_encoding: str | None) -> tuple[dict[str, str], bytes]:
    handler = AeroVizRequestHandler.__new__(AeroVizRequestHandler)
    handler.app = _App(answer)
    handler.request_version, handler.command, handler.path = "HTTP/1.1", "GET", "/x"
    handler.requestline, handler.client_address = "GET /x HTTP/1.1", ("page", 0)
    handler.headers = {} if accept_encoding is None else {"Accept-Encoding": accept_encoding}
    handler.wfile = io.BytesIO()
    handler.do_GET()
    head, _, body = handler.wfile.getvalue().partition(b"\r\n\r\n")
    headers = dict(line.split(": ", 1) for line in head.decode().split("\r\n")[1:])
    return headers, body


def test_an_answer_is_gzip_compressed_when_the_page_accepts_it_and_plain_otherwise():
    answer = {"czml": [[0.0, -78.8, 35.9, 900.0]] * 100}
    headers, body = _get(answer, "gzip, deflate, br")
    assert headers["Content-Encoding"] == "gzip" and int(headers["Content-Length"]) == len(body)
    assert json.loads(gzip.decompress(body)) == answer
    headers, body = _get(answer, None)
    assert "Content-Encoding" not in headers and json.loads(body) == answer


def test_a_raw_answer_is_sent_as_its_text():
    _headers, body = _get(RawJson('[{"id":"document"}]'), None)
    assert body == b'[{"id":"document"}]'


def test_the_frontend_asks_this_route():
    import re

    source = (Path(__file__).resolve().parents[2] / "frontend" / "src" / "data" / "comparisonFetch.ts").read_text(
        encoding="utf-8")
    assert re.search(r'export const COMPARISON_PACKETS_PATH = "([^"]*)"', source).group(1) == "/comparison/packets"
    app = AeroVizBackendApp(comparison_packets=ComparisonPackets(Path("/nonexistent")))
    assert app.handle_post("/comparison/packets", {"airport": "KRDU", "category": "runway",
                                                    "file": "comparison_x.czml", "ids": ["a"]})[0] == 404
