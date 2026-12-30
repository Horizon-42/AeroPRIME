"""The names of the kinds of traffic window and the rule that names the kind a window is recorded as: a leaf of the
layer with no import, so that the window record (`traffic_windows.record`) and every reader of it — the optimizer
too — read the kinds without the scene, the labeller or the vocabulary.

The kinds: the real window; A, a flight inserted from another time; D, the aircraft ahead moved; B, the commanded
aircraft's start moved; the window compressed toward the commanded aircraft; and the window compressed further (D259),
its c below the compressed window's range. Their ranges and their draw: `traffic_windows.kinds`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from traffic_windows.scene import Window

#: The kinds of window of the scene (`traffic_windows.scene.Window.kind`, module docstring).
REAL, INSERTED, LEADER_MOVED, MOVED_START, COMPRESSED = "real", "A", "D", "B", "compressed"
WINDOW_KINDS = (REAL, INSERTED, LEADER_MOVED, MOVED_START, COMPRESSED)
#: The key of an inserted flight: its own key with this suffix, so that it never stands for the flight it came from.
INSERTED_SUFFIX = "+inserted"
#: The compressed window's c, drawn uniformly in [`COMPRESSED_C_MIN`, 1).
COMPRESSED_C_MIN = 0.8
#: The windows compressed further (D259): the compressed window with c uniform in [`FURTHER_C_MIN`,
#: `COMPRESSED_C_MIN`), below the compressed window's range, so a window's c says its kind (`kind_of`).
FURTHER, FURTHER_C_MIN = "compressed_further", 0.6
#: The kinds a window of several commanded aircraft is recorded as (`kind_of`; `traffic_windows.record.KINDS`).
RECORDED_KINDS = (*WINDOW_KINDS, FURTHER)


def kind_of(window: Window) -> str:
    """The kind ``window`` is recorded as (one of `RECORDED_KINDS`): its kind, and a compressed window with c below
    `COMPRESSED_C_MIN` compressed further (`FURTHER`). A real window whose commanded aircraft are moved (stage D's span
    rule D146, `traffic_windows.multi.compressed`) is compressed; one whose shifts all round to 0 reads as real."""
    if window.kind == COMPRESSED and window.compression < COMPRESSED_C_MIN:
        return FURTHER
    if window.kind != REAL:
        return window.kind
    return COMPRESSED if any(item.shift_s for item in window.joined) else REAL
