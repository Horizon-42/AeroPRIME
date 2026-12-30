"""Shared speaking (`campaign.round_speak` module docstring; `campaign_helper`): a batch is claimed once, a helper's
batches are read as it writes them, a dead helper's are spoken by the campaign, and the round is the one a single
process speaks."""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import torch

from ts_transformer.campaign import round_loop, round_speak
from ts_transformer.campaign.round_loop import speak_round
from ts_transformer.campaign.round_speak import (
    CAMPAIGN_HOLDER, Elsewhere, claim_path, claimed, heartbeat_path, helper_alive, mark_shared, shared_marker,
    spoken_batch,
)
from ts_transformer.campaign.multi_process import host_levels as levels
from ts_transformer.tests.test_round_loop import _settings

CPU = torch.device("cpu")
LAUNCH = {"utc": "", "commit": "", "dirty": False}
HELPER = "helper-host"


def _stage(spoken: list[tuple[str, int]]):
    """A stage of four one-window batches whose batch record names the batch, ``spoken`` the (holder, batch) spoken."""
    def speak_batch(model, context, windows, places, settings, round_, directory, k):
        spoken.append((context.speaking_holder, k))
        return {"groups": 1, "differed": [k], "outcomes": {"landed": 1}}

    return SimpleNamespace(batches=lambda windows, settings: [[k] for k in range(len(windows))],
                           record=lambda window: {"span_s": window.span_s}, kinds=round_loop.STAGE_C.kinds,
                           speak_batch=speak_batch)


def _context(holder):
    return SimpleNamespace(device=CPU, speaking_holder=holder, draws_together=1, copy_rows=None)


def _beat(campaign, holder, age_s=0.0):
    beat = heartbeat_path(campaign, holder)
    beat.parent.mkdir(exist_ok=True)
    beat.touch()
    os.utime(beat, (time.time() - age_s, time.time() - age_s))


def test_a_batch_is_claimed_once_and_its_holder_keeps_it(tmp_path):
    assert claimed(tmp_path, 3, CAMPAIGN_HOLDER) == CAMPAIGN_HOLDER
    assert claimed(tmp_path, 3, HELPER) == CAMPAIGN_HOLDER                     # taken: the other holder's name
    assert claimed(tmp_path, 3, CAMPAIGN_HOLDER) == CAMPAIGN_HOLDER            # a resumed holder keeps its batch
    assert claimed(tmp_path, 4, HELPER) == HELPER and claim_path(tmp_path, 4).read_text() == HELPER


def test_a_helper_is_alive_while_its_heartbeat_is_newer_than_the_bound(tmp_path):
    assert not helper_alive(tmp_path, HELPER)                                  # never started
    _beat(tmp_path, HELPER)
    assert helper_alive(tmp_path, HELPER)
    _beat(tmp_path, HELPER, age_s=round_speak.HELPER_STALE_S + 60)
    assert not helper_alive(tmp_path, HELPER)
    assert sorted(p.name for p in (tmp_path / "helpers").iterdir()) == [f"{HELPER}.alive"]   # no scratch left


def test_a_batch_claimed_by_another_holder_is_not_spoken(tmp_path):
    spoken = []
    window = SimpleNamespace(span_s=300.0)
    claimed(tmp_path, 0, HELPER)
    assert spoken_batch(_stage(spoken), None, _context(CAMPAIGN_HOLDER), [window], [0], _settings(), 0, tmp_path, 0,
                        LAUNCH) == Elsewhere(HELPER)
    assert spoken == [] and not round_speak.batch_record_path(tmp_path, 0).exists()


def test_a_shared_round_is_the_round_of_one_process_with_a_helper_and_after_its_death(tmp_path, monkeypatch):
    """Batches 1 and 3 claimed by a live helper that writes them a moment later, batch 2 by a helper whose heartbeat
    stopped: the campaign speaks 0 and takes back 2, reads 1 and 3, and its record is the record of one process."""
    monkeypatch.setattr(round_speak, "ELSEWHERE_POLL_S", 0.05)
    windows = [SimpleNamespace(span_s=300.0) for _ in range(4)]
    alone, spoken = [], []
    (tmp_path / "single").mkdir()
    single = speak_round(None, _context(None), windows, _settings(), 0, tmp_path / "single", stage=_stage(alone),
                         launch=LAUNCH)
    campaign = tmp_path / "campaign"
    directory = campaign / "round_0"
    directory.mkdir(parents=True)
    stage = _stage(spoken)
    _beat(campaign, HELPER)
    _beat(campaign, "dead", age_s=round_speak.HELPER_STALE_S + 60)
    for k, holder in ((1, HELPER), (3, HELPER), (2, "dead")):
        claimed(directory, k, holder)

    def helper() -> None:
        time.sleep(0.3)
        for k in (1, 3):
            spoken_batch(stage, None, _context(HELPER), windows, [k], _settings(), 0, directory, k, LAUNCH)

    thread = threading.Thread(target=helper)
    thread.start()
    shared = speak_round(None, _context(CAMPAIGN_HOLDER), windows, _settings(), 0, directory, stage=stage,
                         launch=LAUNCH)
    thread.join()
    assert shared == single
    assert sorted(spoken) == [(CAMPAIGN_HOLDER, 0), (CAMPAIGN_HOLDER, 2), (HELPER, 1), (HELPER, 3)]
    assert claim_path(directory, 2).read_text() == CAMPAIGN_HOLDER                     # taken back, claimed here


def test_a_launch_marks_whether_it_shares_its_speaking(tmp_path):
    mark_shared(tmp_path, True)
    assert shared_marker(tmp_path).exists()
    mark_shared(tmp_path, False)
    assert not shared_marker(tmp_path).exists()
    mark_shared(tmp_path, False)                                                       # nothing to remove


def test_a_helpers_workers_share_its_memory_and_fall_back_to_fewer():
    budget, deferred = levels(8, 100)
    assert budget == 85 // 8 and deferred == [(4, 85 // 4), (2, 85 // 2), (1, 85)]
    assert levels(2, 100) == (42, [(1, 85)])
