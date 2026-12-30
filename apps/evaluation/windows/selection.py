"""The windows a method flies and the judge judges (`Selection`): a fixed set's list, or a smoke's few
windows of one airport of a development artefact's train split. A method records its selection in its tracks
(`windows.tracks`, ``selection``) with the procedure root its windows were built with (the finals and separation
minima of each airport); the judge rebuilds the same windows from that record (`selection_of`).

THE LISTED WINDOWS are a list of a fixed set (`traffic_windows.fixed_sets`; ``real`` or ``augmented``) of the days of
one split (the val days of a development artefact, or, only when asked, the test days of a test artefact), read after
the set's checksum (`traffic_windows.record.checked_list`) and rebuilt on that split of the set's artefact by the window
layer (`fixed_sets.split_windows`, `fixed_sets.rebuilt`).

A SMOKE reads no test day: of one airport of the development artefact's train split, `SMOKE_REAL` real windows of each
span and one window of each augmented kind and span, drawn as the set draws its lists (`fixed_sets.real_list`,
`fixed_sets.augmented_list`, the two-tier model's refusals given).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from labeller.artefact import TEST_SPLIT, closed_loop_indices
from traffic_windows.fixed_sets import AUGMENTED_KINDS, SplitWindows, augmented_list, real_list, rebuilt, split_windows
from traffic_windows.multi import Anchors
from traffic_windows.record import checked_list, read_fixed_windows
from traffic_windows.traffic_levels import refuse_above_arrivals, set_traffic
from traffic_windows.scene import Window
from ts_transformer.campaign.test_window_set import SEED, SPANS_MIN, unflyable
from ts_transformer.repo_layout import repo_relative, this_checkout

#: A smoke's real windows of each span (the augmented kinds are drawn from them: one each).
SMOKE_REAL = 5
#: A smoke's split.
SMOKE_SPLIT = "train"


@dataclass(frozen=True)
class Selection:
    """The windows of a read: their ``record`` (what a tracks directory stores), the artefact and split they are rebuilt
    on, Δ, the split's windows and tables, each window's place and the windows in that order."""

    record: dict[str, Any]
    instructions: Path
    split_name: str
    interval_s: float
    split: SplitWindows
    places: list[int]
    windows: list[Window]

    @property
    def test(self) -> bool:
        return self.split_name == TEST_SPLIT


def list_selection(windows_dir: Path, list_name: str, procedure_root: Path, *, test: bool) -> Selection:
    """The windows of the list ``list_name`` of the fixed set ``windows_dir`` (module docstring); a list of the test
    days only with ``test``."""
    path, header = checked_list(windows_dir, list_name, test=test)
    refuse_above_arrivals(set_traffic(header), "evaluation.windows")
    instructions, interval = this_checkout(header["instructions"]), float(header["row_interval_s"])
    split_name = header["split"]
    split, *_ = split_windows(instructions, split_name, interval, procedure_root)
    listed = read_fixed_windows(path)[1]
    return Selection({"windows": repo_relative(path.parent), "list": list_name, "set": header,
                      "procedure_root": repo_relative(procedure_root)}, instructions,
                     split_name, interval, split, [place for place, _ in listed],
                     [rebuilt(split, record.to_json()) for _, record in listed])


def smoke_selection(instructions: Path, airport: str, interval_s: float, procedure_root: Path) -> Selection:
    """A smoke's windows of ``airport`` (module docstring)."""
    split, anchors, spec, _ = split_windows(instructions, SMOKE_SPLIT, interval_s, procedure_root)
    mine = [w for w in anchors if w.scene.geometry.code == airport]
    if not mine:
        raise SystemExit(f"{airport} has no anchor on the {SMOKE_SPLIT} days of {instructions}")
    split = replace(split, anchors=Anchors(mine),
                    unflyable=unflyable(mine, closed_loop_indices(instructions, SMOKE_SPLIT, interval_s, spec)))
    spans_s = [60.0 * span for span in SPANS_MIN]
    real, _ = real_list(split, seed=SEED, spans_s=spans_s, per_airport=SMOKE_REAL)
    augmented, _ = augmented_list(split, real, seed=SEED, kinds=AUGMENTED_KINDS, per_airport=1)
    windows = [*real, *(w for _, w in augmented)]
    return Selection({"smoke": repo_relative(instructions), "smoke_airport": airport, "interval_s": interval_s,
                      "procedure_root": repo_relative(procedure_root)},
                     instructions, SMOKE_SPLIT, interval_s, split, list(range(len(windows))), windows)


def selection_of(record: dict[str, Any]) -> Selection:
    """The `Selection` that ``record`` (a tracks directory's ``selection``) names, rebuilt with its procedure root; a
    fixed set must still hold the header it was read with."""
    procedure_root = this_checkout(record["procedure_root"])
    if "list" in record:
        found = list_selection(this_checkout(record["windows"]), record["list"], procedure_root,
                               test=record["set"]["split"] == TEST_SPLIT)
        if found.record["set"] != record["set"]:
            raise SystemExit(f"the set {record['windows']} is not the one the tracks were flown on")
        return found
    return smoke_selection(this_checkout(record["smoke"]), record["smoke_airport"], float(record["interval_s"]),
                           procedure_root)
