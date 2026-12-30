"""`experiments/campaign_status.py`: a stage D campaign at a glance, from its own records (R99)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest

from ts_transformer.experiments import campaign_status
from ts_transformer.experiments.campaign_status import MULTI_CAMPAIGN_SCHEMA, campaign_of, running, status


def test_the_mirrored_schema_is_stage_ds():
    from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA as REAL

    assert MULTI_CAMPAIGN_SCHEMA == REAL


def _cell(landed, lost, other, masked=None):
    cell = {"outcomes": {"landed": landed, "lost_separation": lost, "timeout": other}}
    return cell if masked is None else {**cell, "speed_mask_rows": masked}


def _round(directory, r, airports, *, batches=10, newer=True):
    """Round ``r``: ``airports`` = {code: (landed, lost, other)}; ``newer``: the columns of a recent campaign."""
    (directory / f"round_{r}").mkdir()
    j = {"finished_utc": "2026-11-15T12:00:00+00:00",
         "selection_readout": {code: {"all": {"all": _cell(*counts, masked=7 if newer else None)}}
                               for code, counts in airports.items()},
         "speaking": {"batches": batches, **({"failed_aircraft": 3, "shortfall_groups": 5} if newer else {})},
         "pass": {"kl": 0.5}, "turns_readout": {"all": {"heading_reversals_per_min": 0.25}}}
    (directory / f"round_{r}" / "round.json").write_text(json.dumps(j))


def _campaign(directory, settings, start=None, schema=MULTI_CAMPAIGN_SCHEMA):
    directory.mkdir(parents=True)
    settings = {**settings, "start": start}
    (directory / "campaign.json").write_text(json.dumps({
        "schema": schema, "started_utc": "2026-11-15T10:00:00+00:00", "git": {"head": "0123456789ab", "dirty": False},
        "inputs": {"settings": settings}}))
    return directory


def _pair(tmp_path):
    """A start's campaign of 3 older rounds and a campaign from its round 2 with 2 rounds done and round 2 begun."""
    source = _campaign(tmp_path / "source", {"rounds": 3, "seed": 1, "late_weight": 0.1})
    for r in range(3):
        _round(source, r, {"KRDU": (80, 20, 0), "KSJC": (100, 0, 0)}, batches=600 + r, newer=False)
    own = _campaign(tmp_path / "own", {"rounds": 12, "seed": 2, "late_weight": 0.1, "speed_mask": "least-gap"},
                    start={"campaign": str(source), "round": 2})
    _round(own, 0, {"KRDU": (90, 10, 0), "KSJC": (95, 0, 5)}, batches=620)
    _round(own, 1, {"KRDU": (85, 10, 5), "KSJC": (100, 0, 0)}, batches=630)
    (own / "round_2").mkdir()
    for k in range(4):
        (own / "round_2" / f"record_{k}.json").write_text("{}")
    return source, own


def test_the_head_says_the_start_and_only_the_settings_that_differ(tmp_path):
    source, own = _pair(tmp_path)
    lines = status(own, "KRDU", 6)
    assert lines[1] == f"start: {source.name} round 2"
    differs = [line for line in lines if "differs" in line]
    assert [d.split(": ", 1)[1] for d in differs] == ["rounds: 3 → 12", "seed: 1 → 2",
                                                      "speed_mask: not recorded → least-gap"]
    assert lines[len(differs) + 2].startswith("now: nothing runs on it")


def test_the_rounds_newest_first_with_the_airport_apart_and_the_round_begun(tmp_path):
    source, own = _pair(tmp_path)
    lines = status(own, "KRDU", 6)
    at = lines.index("rounds (select readout, one draw; KRDU apart), newest first:")
    assert lines[at + 1] == "  2   running: speaking, 4 of about 630 batches spoken"
    one, zero = lines[at + 2], lines[at + 3]
    assert one.startswith("  1   92.50 / 5.00  KL 0.500  rev 0.250  failed    3  shortfall groups    5  mask rows     14")
    assert "KRDU 85.00 / 10.00  others 100.00 / 0.00" in one
    assert zero.startswith("  0   92.50 / 5.00") and "KRDU 90.00 / 10.00  others 95.00 / 0.00" in zero


def test_the_starts_rounds_up_to_the_start_and_an_older_records_columns_read_not_recorded(tmp_path):
    """An older record's missing columns read ``n/a``: a compatibility of this display the user granted (2026-11-15)."""
    source, own = _pair(tmp_path)
    lines = status(own, "KRDU", 2)
    at = lines.index("its start's campaign, rounds 2 (the start) to 1:")
    assert [line[:6] for line in lines[at + 1:at + 3]] == ["  2   ", "  1   "] and len(lines) == at + 3
    assert "failed  n/a  shortfall groups  n/a  mask rows    n/a" in lines[at + 1]


def test_a_round_begun_first_is_counted_against_the_starts_round(tmp_path):
    source = _campaign(tmp_path / "source", {"rounds": 3, "seed": 1})
    for r in range(3):
        _round(source, r, {"KRDU": (80, 20, 0)}, batches=600 + r)
    own = _campaign(tmp_path / "own", {"rounds": 12, "seed": 2}, start={"campaign": str(source), "round": 1})
    (own / "round_0").mkdir()
    lines = status(own, "KRDU", 6)
    assert "  0   running: speaking, 0 of about 601 batches spoken" in lines
    assert "  (no round finished yet)" in lines



def test_a_start_not_in_this_checkout_is_shown_as_such(tmp_path):
    """The user (2026-11-18): a start the release snapshot does not hold still shows the campaign."""
    source, own = _pair(tmp_path)
    for r in (0, 2):
        shutil.rmtree(source / f"round_{r}")
    lines = status(own, "KRDU", 6)
    at = lines.index("its start's campaign, rounds 2 (the start) to 0:")
    assert lines[at + 1] == "  2   not in this checkout" and lines[at + 3] == "  0   not in this checkout"
    assert "KRDU 80.00 / 20.00" in lines[at + 2]
    shutil.rmtree(source)
    lines = status(own, "KRDU", 6)
    assert f"  its start's campaign is not in this checkout ({source})" in lines
    fresh = _campaign(tmp_path / "fresh", {"rounds": 3, "seed": 2}, start={"campaign": str(source), "round": 2})
    (fresh / "round_0").mkdir()
    assert "  0   running: speaking, 0 of about ? batches spoken" in status(fresh, "KRDU", 6)


def test_the_8_draw_reads_beside_it_that_read_it(tmp_path):
    source, own = _pair(tmp_path)
    done = tmp_path / "ceiling_own_8draws"
    done.mkdir()
    (done / "config.json").write_text(json.dumps({"campaign": str(own), "models": ["start", "1"], "draws": 8}))
    (done / "summary.json").write_text(json.dumps({"curves": {
        "start": {"outcomes": {"landed": 90, "lost_separation": 8, "timeout": 2}},
        "1": {"outcomes": {"landed": 95, "lost_separation": 5}}}}))
    going = tmp_path / "ceiling_own_going"
    going.mkdir()
    (going / "config.json").write_text(json.dumps({"campaign": str(own), "models": ["1"], "draws": 1}))
    other = tmp_path / "ceiling_other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"campaign": str(source), "models": ["1"], "draws": 8}))
    lines = status(own, "KRDU", 6)
    at = lines.index("read ceiling_own_8draws:")
    assert lines[at + 1:at + 3] == ["  start 90.00 / 8.00  (8 draws)", "  1     95.00 / 5.00  (8 draws)"]
    assert lines[lines.index("read ceiling_own_going:") + 1] == "  not finished"
    assert "read ceiling_other:" not in lines


def test_a_campaign_not_of_stage_d_or_not_started_is_refused_by_name(tmp_path):
    other = _campaign(tmp_path / "c", {"rounds": 1, "seed": 1}, schema="ts-post-train-v1")
    with pytest.raises(SystemExit, match="ts-post-train-v1 campaign, not stage D's"):
        status(other, "KRDU", 6)
    with pytest.raises(SystemExit, match="no campaign.json"):
        status(tmp_path / "nothing", "KRDU", 6)


def test_a_campaign_id_alone_is_found_in_the_campaigns_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign_status, "CAMPAIGNS", tmp_path)
    assert campaign_of(campaign_status.Path("multi_x")) == tmp_path / "multi_x"
    assert campaign_of(tmp_path / "a" / "b") == tmp_path / "a" / "b"


def test_what_runs_is_found_by_its_command_line_with_a_relative_out_read_from_its_directory(tmp_path):
    """A ``campaign_train`` process whose ``--out`` is relative to its working directory is found; a process of another
    campaign is not; the count says how many processes carry the command line (a runner's speaking workers do)."""
    (tmp_path / "own").mkdir()
    (tmp_path / "other").mkdir()
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    started = [subprocess.Popen([*sleep, "campaign_train", "--out", "own"], cwd=tmp_path) for _ in range(2)]
    started.append(subprocess.Popen([*sleep, "campaign_train", "--out", "other"], cwd=tmp_path))
    try:
        found = running(tmp_path / "own")
        assert found == [f"campaign_train (pid {min(p.pid for p in started[:2])}, 2 processes)"]
        assert running(tmp_path / "nothing") == []
    finally:
        for process in started:
            process.kill()
            process.wait()
