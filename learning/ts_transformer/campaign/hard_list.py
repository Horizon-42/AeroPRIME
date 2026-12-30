"""The hard list: the train flights whose real window a model lands in few of its runs, as the runner `hard_windows`
wrote it. A stage C campaign draws most windows of its rounds from it (`Settings.hard_list`, `round_draw.draw_with_hard`).
A shared module, not a runner.

The file lists every window read with its landed count, and the bound that makes a window hard.

Design: training.md §5 (the hard list; the user 2026-12-28).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_roots import repo_relative, this_checkout
from io_utils import file_sha256
from traffic_windows.scene import Window

#: The format of the runner's file.
HARD_LIST_SCHEMA = "ts-hard-windows-v1"
#: The runner's file in its directory.
HARD_LIST_FILE = "hard_windows.json"


def hard_list_setting(path: Path) -> dict[str, str]:
    """`Settings.hard_list` of the file ``path``: its place (repository-relative) and its bytes' sha256."""
    return {"path": repo_relative(this_checkout(path)), "sha256": file_sha256(path)}


def is_hard(landed: int, most_landed: int) -> bool:
    """Whether a window landed in ``landed`` of its runs is hard: in at most ``most_landed``."""
    return landed <= most_landed


def hard_windows_of(setting: Mapping[str, str], *, formal: bool) -> set[tuple[str, float]]:
    """The hard windows of the file that ``setting`` names: each its flight and its start time. Refused by name when the
    file's bytes are not the recorded ones, it has another format, it lists no hard window, or it is a smoke's and the
    campaign is ``formal``."""
    path = this_checkout(setting["path"])
    if file_sha256(path) != setting["sha256"]:
        raise ValueError(f"{path}: not the hard list of the campaign (its sha256 is not the recorded one)")
    held = json.loads(path.read_text(encoding="utf-8"))
    if held["schema"] != HARD_LIST_SCHEMA:
        raise ValueError(f"{path} is a {held['schema']} file, not {HARD_LIST_SCHEMA}")
    if formal and held["smoke"]:
        raise ValueError(f"{path} is a smoke's hard list: a formal campaign does not draw from it")
    hard = {(w["flight"], w["row0_s"]) for w in held["windows"] if is_hard(w["landed"], held["most_landed"])}
    if not hard:
        raise ValueError(f"{path} lists no hard window")
    return hard


def hard_among(windows: Sequence[Window], hard: set[tuple[str, float]]) -> list[Window]:
    """The real windows of ``windows`` that ``hard`` names, in the order of ``windows``. Refused by name when a listed
    window is not among them: the list is of another artefact."""
    out = [w for w in windows if (w.commanded.key, w.row0_s) in hard]
    if len(out) != len(hard):
        raise ValueError(f"the hard list names {len(hard)} windows, {len(out)} of them among the campaign's train "
                         f"windows: a list of another artefact")
    return out
