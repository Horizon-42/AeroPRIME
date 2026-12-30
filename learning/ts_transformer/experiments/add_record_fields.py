"""Add fields to a record written before they existed, explicitly (the user 2026-11-28).

A reader takes every field from its record (`campaign.record_fields`): a stage C or D campaign's ``campaign.json``
(its ``inputs.settings``) or a prior run's ``config.json`` (its ``train_config``) written before a field existed is
refused by name. When such a record is needed, this runner writes the missing fields into it:

    ./py -m ts_transformer.experiments add_record_fields <campaign.json | config.json> --add NAME[=VALUE] ...

``NAME=VALUE`` writes VALUE (JSON; a bare word is a string). ``NAME`` alone writes the value of `BEFORE_ADDED`: what
the code did before the field existed, as the code read a record without it up to 2026-11-28 (frozen here then; a
field added later has no entry and takes an explicit value). A field already in the record, or not a field of its
settings, is refused; after the write the record must read (its stage's reader). Each addition is appended to
``record_fields_added.json`` beside the record: the time, the commit, the record's file and the values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from io_utils import utc_now, write_json_atomic
from ts_transformer.campaign.prior_choice import recorded_train_config
from ts_transformer.campaign.multi_settings import MULTI_CAMPAIGN_SCHEMA, MultiSettings, multi_settings_of
from ts_transformer.campaign.record_fields import init_fields
from ts_transformer.campaign.round_loop import settings_of
from ts_transformer.campaign.round_settings import CAMPAIGN_SCHEMA, Settings
from ts_transformer.prior.train import TrainConfig
from ts_transformer.repo_layout import git_state

#: The log beside a record.
LOG_NAME = "record_fields_added.json"

_ARRIVALS = {"level": "arrivals", "artefact": None, "judge": None}

#: Each field's value before it existed, by the kind of record: what a record without it read as up to 2026-11-28
#: (the dataclass defaults then; stage C's were its `SETTINGS_ADDED`, the prior's `RECORDED_WITHOUT`).
BEFORE_ADDED: dict[str, dict[str, Any]] = {
    CAMPAIGN_SCHEMA: {
        "clip_norm": None, "epochs": 1, "segment_only": False, "branch_every_s": 120.0, "value_lr": None,
        "value_warmup": None, "advantage_centering": False, "value_epochs": None, "front_attention": "copied",
        "cpu_batches": 0, "cpu_period": 1, "gpu_squares": 0, "group_weight": "equal", "data_weight": 1.0,
        "recorded_traffic": _ARRIVALS, "executor_variation": None, "forced_go_around": None,
        "recorded_losses": "by_rules", "kl_weight": 0.04, "start_traffic": "kept", "shortfall_margin": 0.0,
        "shortfall_weight": 0.0, "waste_weight": 0.0, "waste_margin": 0.0, "waste_reference": "record",
        "waste_cap": None, "shortfall_credit": "tied", "shortfall_scale": "seconds", "failed_extra_draws": 0,
        "failed_extra_temperature": 1.0, "failed_extra_heated": "all", "failed_extra_landed": 0,
        "distil_weight": 0.0, "distil_share": 0.25, "kl_reference": "base", "update_order": "drawn",
        "decay_scope": "all", "start_scores": "read",
        "data_readout": True, "dual_clip": None, "hard_list": None, "hard_per_kind": None, "teach_lr": 0.0,
        "kl_easy_weight": None, "kl_easy_landed": 7},
    MULTI_CAMPAIGN_SCHEMA: {
        "branching": "grid", "front_attention": "copied", "cpu_batches": 0, "cpu_period": 1, "data_weight": 1.0,
        "group_weight": "spread", "batch_squares": [], "gpu_squares": 0, "gpu_batch_rows": [], "traffic_hidden": None,
        "traffic_heads": None, "branch_every_s": 120.0, "segment_only": False, "joint_heads": None,
        "search_points": 8, "judged_after_s": 60.0, "fine_point": True, "common_cut": False, "clip_norm": None,
        "dual_clip": None, "select_seed": None, "point_values": False, "method": "branch", "windows": "d146",
        "credit": "window", "value_depths_s": [], "value_continuations": 4, "epochs": 1, "readout_devices": "speak",
        "screen_draws": 0, "on_policy_batches": 0, "compressed_further": 0, "reversal_weight": 0.0,
        "waste_weight": 0.0, "waste_margin": 0.0, "waste_reference": "record", "waste_cap": None, "late_weight": 0.0,
        "shortfall_weight": 0.0, "shortfall_margin": 0.0, "kl_weight": 0.04, "speak_temperature": 1.0,
        "failed_extra_draws": 0, "replay_windows": 0, "a_without_opposite": False, "windows_per_piece": 1,
        "piece_gib": None, "carry_groups": False, "recorded_traffic": _ARRIVALS, "executor_variation": None,
        "forced_go_around": None, "recorded_losses": "by_rules", "shortfall_credit": "tied",
        "shortfall_scale": "seconds", "update_order": "drawn", "decay_scope": "all", "window_samples": "per_aircraft",
        "start_scores": "read"},
    "prior": {"schedule": "constant", "decay_scope": "all", "batches_by": "length"},
}


def _parts(record: dict[str, Any], path: Path) -> tuple[str, dict[str, Any], list[str]]:
    """The kind of ``record``, the mapping its fields go into, and the fields its reader takes."""
    if record.get("schema") in (CAMPAIGN_SCHEMA, MULTI_CAMPAIGN_SCHEMA):
        kind = record["schema"]
        return kind, record["inputs"]["settings"], init_fields(Settings if kind == CAMPAIGN_SCHEMA else MultiSettings)
    if path.name == "config.json" and "train_config" in record:
        return "prior", record["train_config"], init_fields(TrainConfig)
    raise SystemExit(f"{path}: neither a stage C or D campaign.json nor a prior run's config.json")


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _reads(kind: str, record: dict[str, Any], path: Path) -> None:
    """Refuse unless the record reads by its stage's reader."""
    if kind == CAMPAIGN_SCHEMA:
        settings_of(record)
    elif kind == MULTI_CAMPAIGN_SCHEMA:
        multi_settings_of(record)
    else:
        recorded_train_config(record, path)


def add_fields(path: Path, asked: list[str]) -> dict[str, Any]:
    """Write the fields ``asked`` (``NAME`` or ``NAME=VALUE``) into the record at ``path``; return the values written."""
    record = json.loads(path.read_text(encoding="utf-8"))
    kind, held, names = _parts(record, path)
    added: dict[str, Any] = {}
    for item in asked:
        name, given, text = item.partition("=")
        if name not in names:
            raise SystemExit(f"{path}: {name!r} is not a field of its settings")
        if name in held or name in added:
            raise SystemExit(f"{path}: {name!r} is already in the record")
        if given:
            added[name] = _value(text)
        elif name in BEFORE_ADDED[kind]:
            added[name] = BEFORE_ADDED[kind][name]
        else:
            raise SystemExit(f"{path}: {name!r} has no value before it was added; give one ({name}=VALUE)")
    held.update(added)
    _reads(kind, record, path)
    log = path.parent / LOG_NAME
    entries = json.loads(log.read_text(encoding="utf-8"))["entries"] if log.exists() else []
    entries.append({"utc": utc_now(), "git": git_state(), "record": path.name, "added": added})
    write_json_atomic(path, record)
    write_json_atomic(log, {"entries": entries})
    return added


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("record", type=Path, help="a stage C or D campaign.json or a prior run's config.json")
    parser.add_argument("--add", nargs="+", required=True, metavar="NAME[=VALUE]",
                        help="the fields to add: NAME takes its value before it was added (BEFORE_ADDED)")
    args = parser.parse_args(argv)
    added = add_fields(args.record, args.add)
    print(f"{args.record}: added {json.dumps(added)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
