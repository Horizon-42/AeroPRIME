"""Fixed window sets: the real and the augmented traffic windows of one split, drawn once, written as records and
rebuilt from them — the multi-aircraft test set that every method reads (the user, 2026-11-09: "从test集建立窗口 建立窗口
列表 建立好后 再做增强窗口列表 建立后固定好 作为测试集"; 2026-11-13: one test set, the windows whose every commanded flight
both the two-tier model and the optimizer can fly).

THE REAL LIST (`real_list`, `listed_real_windows`): of each airport, its anchors (every flight that may be commanded,
`multi.Anchors`) in an order drawn once with the set's seed; of each span, each anchor's traffic window (`multi.aligned`)
in that order, kept unless it is left out, up to ``per_airport``.

THE AUGMENTED LIST (`augmented_list`): of each airport, span and augmented kind (`AUGMENTED_KINDS`), the real list's
windows of that airport and span in an order drawn once, each in turn an anchor: its window of the kind
(`kinds.kind_window`), its commanded aircraft chosen on that window's scene (`multi.aligned`), kept unless it is left
out, up to ``per_airport``. Each anchor gives at most one window of a kind. A window's random numbers come from the
seed, the kind, the span and the anchor's place in the real list, so a window does not depend on the windows drawn
before it.

ENOUGH (the user, 2026-11-15: "不要抽出来才剔除不能跑的 确保抽够"): a window left out is passed over while drawing and the
next one in the order is tried, so each airport and span (real) and each airport, span and kind (augmented) holds
exactly ``per_airport`` windows that every method can fly. A group with fewer is refused by name, never written short.

LEFT OUT (`SplitWindows.left_out_by`): a window in which a commanded aircraft opens inside a loss of separation that it
answers for (rule 7 of the window rules, `multi.left_out`; window B on its moved start, `kinds.judged_window`), or in
which a method cannot fly a commanded aircraft. Which flights a method cannot fly is given to the set, by method
(``unflyable``), never decided here: this layer knows no method. The set counts the windows left out by each reason.

WRITTEN as records (`record.window_record`, in the format `record.FIXED_WINDOWS_SCHEMA`); READ by rebuilding each window from its
record (`rebuilt`: the anchor's real window, its kind built from the record's fields, its commanded aircraft chosen
again by `multi.aligned`), refused by name when the rebuilt window's record is not the stored one. So a set stays fixed
while the code that draws windows changes, and a change of the code that builds a window from its fields is refused,
not read silently.

Moved here from the two-tier model's `campaign.fixed_windows` (architecture plan step 4.4), where the anchors were the
flights the two-tier model can fly and its start's refusals left an aircraft recorded. Now a takeover the two-tier
start refuses stays commanded: in a test read it is that model's failure (the plan, "Each method on top").

Design: multi_control.md §3.1 (D232, D259, D295); the architecture plan, step 4.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from labeller.artefact import load_candidates, load_spec
from labeller.procedure import airport_finals
from traffic_scene.runway_schedule import Separation
from traffic_windows.commandable import split_not_commandable
from traffic_windows.kind_names import COMPRESSED, FURTHER, INSERTED, INSERTED_SUFFIX, LEADER_MOVED, MOVED_START, REAL
from traffic_windows.kinds import compressed_by, inserted, judged_window, kind_window, leader_moved, moved_start
from traffic_windows.multi import Anchors, aligned, left_out
from traffic_windows.record import window_record
from traffic_windows.recorded import StartMove
from traffic_windows.runways import airport_separation
from traffic_windows.scene import Window, airport_scenes, commandable_windows
from traffic_windows.traffic_levels import ARRIVALS_ONLY, RecordedTraffic
from vocabulary.airport import AirportGeometry
from vocabulary.masks.procedure import Final
from vocabulary.signals import FlightSignals
from vocabulary.spec import VocabularySpec

#: The kinds of the augmented list, in the order it is drawn.
AUGMENTED_KINDS = (INSERTED, LEADER_MOVED, MOVED_START, COMPRESSED, FURTHER)
#: Why a window is left out by rule 7 (`left_out`).
OPENS_INSIDE_LOSS = "opens inside a loss of separation"


@dataclass(frozen=True)
class SplitWindows:
    """What drawing and rebuilding the windows of one split read: its anchors (the real windows of every flight that may
    be commanded, `Anchors`), its signals by key (window B is judged on its moved start), each airport's separation
    minima and finals, the step of the separation judge, and by method the flights it cannot fly and why
    (``unflyable``: method → key → reason)."""

    anchors: Anchors
    signals: Mapping[str, FlightSignals]
    separations: Mapping[str, Separation]
    finals: Mapping[str, Sequence[Final]]
    step_s: float
    unflyable: Mapping[str, Mapping[str, str]]

    def window_of(self, anchor: Window, span_s: float) -> Window:
        """``anchor``'s traffic window (a real window or one of a kind built from it) of span ``span_s``: its commanded
        aircraft chosen on its scene among the anchors (`multi.aligned`). A method that keeps only some of them in its
        own draws (the two-tier model's, `ts_transformer.campaign.multi_replay`) rebuilds those draws through its own
        subclass."""
        return aligned(anchor, span_s, self.anchors.signal_of)[0]

    def anchor(self, key: str) -> Window:
        """The real window whose commanded flight is ``key`` (refused by name for a flight that is no anchor)."""
        if key not in self.anchors.signal_of:
            raise KeyError(f"{key} is no anchor of this split: it may not be commanded here")
        code = key.partition(":")[0]
        index = self.anchors.signal_of[key]
        return next(w for w in self.anchors.by_airport[code] if w.signal_index == index)

    def left_out_by(self, window: Window) -> list[str]:
        """Why ``window`` is left out (module docstring), each reason once, in `OPENS_INSIDE_LOSS`, then method order;
        empty when it is kept. A method's reason reads ``"<method>: <reason>"``."""
        code = window.scene.geometry.code
        why = [OPENS_INSIDE_LOSS] if left_out(judged_window(window, self.signals, self.step_s),
                                               self.separations[code], self.finals[code], self.step_s) else []
        keys = [record.key for record in window.commanded_all]
        for method, refused in self.unflyable.items():
            why += sorted({f"{method}: {refused[key]}" for key in keys if key in refused})
        return why


def listed_real_windows(anchors: Anchors, window_of: Callable[[Window, float], Window],
                        kept: Callable[[Window], bool], *, seed: int, spans_s: Sequence[float],
                        per_airport: int) -> list[Window]:
    """Real windows read as a set (the real list, module docstring; a stage D selection readout's): of each airport,
    its ``anchors`` in an order drawn once with ``seed``; of each span, each anchor's real window of that span
    (``window_of``) in that order kept where ``kept``, up to ``per_airport``; by airport, then span, each span's windows
    in the order of their row 0 (then their place in the signals)."""
    rng = np.random.default_rng([seed, 1 << 31])
    out = []
    for code in sorted(anchors.by_airport):
        items, order = anchors.by_airport[code], rng.permutation(len(anchors.by_airport[code]))
        for span in spans_s:
            chosen = []
            for i in order:
                window = window_of(items[int(i)], span)
                if kept(window):
                    chosen.append(window)
                if len(chosen) == per_airport:
                    break
            out += sorted(chosen, key=lambda w: (w.row0_s, w.signal_index))
    return out


def real_list(split: SplitWindows, *, seed: int, spans_s: Sequence[float], per_airport: int
              ) -> tuple[list[Window], dict[str, int]]:
    """The real list (module docstring) and, by reason, the windows it left out (`SplitWindows.left_out_by`)."""
    counted: Counter = Counter()

    def kept(window: Window) -> bool:
        why = split.left_out_by(window)
        counted.update(why)
        return not why

    real = listed_real_windows(split.anchors, split.window_of, kept, seed=seed, spans_s=spans_s,
                               per_airport=per_airport)
    held = Counter((w.scene.geometry.code, w.span_s) for w in real)
    short = {f"{code} {span:g} s": held[(code, span)] for code in sorted(split.anchors.by_airport) for span in spans_s
             if held[(code, span)] < per_airport}
    if short:
        raise ValueError(f"the real list holds fewer than {per_airport} windows that every method can fly in: {short} "
                         f"(left out: {dict(sorted(counted.items()))})")
    return real, dict(sorted(counted.items()))


def window_numbers(seed: int, kind: str, span_s: float, place: int) -> np.random.Generator:
    """The random numbers of the augmented window of ``kind`` and span ``span_s`` built from the real list's window
    ``place``."""
    return np.random.default_rng([seed, 1 << 29, AUGMENTED_KINDS.index(kind), int(span_s), place])


def augmented_list(split: SplitWindows, real: Sequence[Window], *, seed: int, kinds: Sequence[str] = AUGMENTED_KINDS,
                   per_airport: int) -> tuple[list[tuple[int, Window]], dict[str, Any]]:
    """The augmented list (module docstring): each window with the place in ``real`` of the window it was built from,
    by airport, span and kind in `AUGMENTED_KINDS` order; and by airport, span and kind what the draw counted (the
    windows kept, the anchors whose kind admits no window, those left out by reason). A group that holds fewer than
    ``per_airport`` windows is refused by name (ENOUGH, module docstring)."""
    if per_airport < 1:
        raise ValueError(f"an augmented list keeps at least one window of each airport, span and kind, not {per_airport}")
    if set(kinds) - set(AUGMENTED_KINDS):
        raise ValueError(f"the augmented kinds are {AUGMENTED_KINDS}, not {sorted(set(kinds) - set(AUGMENTED_KINDS))}")
    groups: dict[tuple[str, float], list[int]] = {}
    for place, window in enumerate(real):
        groups.setdefault((window.scene.geometry.code, window.span_s), []).append(place)
    airports = sorted({code for code, _ in groups})
    out: list[tuple[int, Window]] = []
    counted: dict[str, Any] = {}
    for (code, span), places in groups.items():
        for kind in (k for k in AUGMENTED_KINDS if k in kinds):
            rng = np.random.default_rng([seed, 1 << 30, airports.index(code), AUGMENTED_KINDS.index(kind), int(span)])
            count: Counter = Counter()
            for i in rng.permutation(len(places)):
                place = places[int(i)]
                shaped = kind_window(kind, split.anchor(real[place].commanded.key),       # D295's set: any flight
                                     window_numbers(seed, kind, span, place), split.separations[code],
                                     a_without_opposite=False)
                if shaped is None:
                    count["no_window_of_kind"] += 1
                    continue
                window = split.window_of(shaped, span)
                why = split.left_out_by(window)
                if why:
                    count.update(f"left_out: {reason}" for reason in why)
                    continue
                out.append((place, window))
                count["kept"] += 1
                if count["kept"] == per_airport:
                    break
            counted.setdefault(code, {}).setdefault(f"{span:g}", {})[kind] = dict(sorted(count.items()))
    short = {f"{code} {span} s {kind}": count for code, spans in counted.items() for span, kinds_ in spans.items()
             for kind, count in kinds_.items() if count.get("kept", 0) < per_airport}
    if short:
        raise ValueError(f"the augmented list holds fewer than {per_airport} windows that every method can fly in: "
                         f"{short}")
    return out, counted


def shaped(split: SplitWindows, record: Mapping[str, Any]) -> Window:
    """The window of ``record``'s kind built from its anchor's real window with the record's own fields (module
    docstring, READ), before its commanded aircraft are chosen."""
    anchor, kind = split.anchor(record["anchor"]), record["kind"]     # an augmented kind's fields: the record's own
    if kind == REAL:
        return anchor
    if kind == INSERTED:
        (key, shift_s), = record["moved"]
        if not key.endswith(INSERTED_SUFFIX):
            raise ValueError(f"{record['anchor']}: window A's inserted flight is named <flight>{INSERTED_SUFFIX}, "
                             f"not {key!r}")
        return inserted(anchor, key[:-len(INSERTED_SUFFIX)], float(shift_s))
    if kind == LEADER_MOVED:
        (key, shift_s), = record["moved"]
        return leader_moved(anchor, key, float(shift_s))
    if kind == MOVED_START:
        return moved_start(anchor, StartMove(**record["start_move"]))
    if kind in (COMPRESSED, FURTHER):
        return compressed_by(anchor, float(record["compression"]))
    raise ValueError(f"{record['anchor']}: a fixed window's kind is real or one of {AUGMENTED_KINDS}, not {kind!r}")


def rebuilt(split: SplitWindows, record: Mapping[str, Any]) -> Window:
    """The window of ``record`` (`record.window_record`) rebuilt (module docstring): its kind's window, its commanded
    aircraft chosen again (`SplitWindows.window_of`); refused by name when its record differs."""
    return _as_recorded(split.window_of(shaped(split, record), float(record["span_s"])), record)


def rebuilt_as_drawn(split: SplitWindows, record: Mapping[str, Any]) -> Window:
    """The window of ``record`` as a method drew it, keeping some of the aircraft the layer may command (stage D's
    windows keep those the two-tier model flies, `ts_transformer.campaign.flyable.flown`): its kind's window, its
    commanded aircraft chosen again (`SplitWindows.window_of`) and only the record's kept; refused by name when its
    record differs. A reader that knows the method's own choice rebuilds through it instead (it checks more: an
    aircraft the choice would add is refused, not dropped)."""
    window = split.window_of(shaped(split, record), float(record["span_s"]))
    keep = set(record["commanded"])
    return _as_recorded(replace(window, joined=tuple(j for j in window.joined if j.record.key in keep)), record)


def _as_recorded(window: Window, record: Mapping[str, Any]) -> Window:
    """``window``, refused by name unless its record is ``record``."""
    again = window_record(window)
    if again != dict(record):
        differs = sorted(k for k in set(again) | set(record) if again.get(k) != record.get(k))
        raise ValueError(f"{record['anchor']} ({record['kind']}, span {record['span_s']:g} s): the window rebuilt from "
                         f"its record differs in {differs}: the code that builds a window from its record does not "
                         f"build this set's windows")
    return window


def split_windows(directory: Path, split: str, interval_s: float, procedure_root: Path,
                  traffic: RecordedTraffic = ARRIVALS_ONLY
                  ) -> tuple[SplitWindows, list[Window], VocabularySpec, Mapping[str, AirportGeometry]]:
    """The split ``split`` of the instruction artefact ``directory`` as the layer draws and rebuilds its windows: a
    `SplitWindows` of every flight that may be commanded (`scene.commandable_windows`), no method's refusals (a caller
    that has some gives them, `dataclasses.replace`), each airport's separation minima (`runways.airport_separation`)
    and finals (`labeller.procedure.airport_finals` under ``procedure_root``, the CIFP); beside it the anchors, the
    artefact's spec and each airport's geometry. ``traffic``: the kinds of recorded aircraft of the scenes (a set's
    level, `traffic_levels.set_traffic`)."""
    spec, geometries = load_spec(directory), load_candidates(directory)
    scenes, signals = airport_scenes(directory, split, spec, interval_s, geometries, traffic=traffic)
    windows = commandable_windows(scenes, dict(enumerate(signals)), split_not_commandable(directory, split, signals))
    by_key = {flight.dataset_id: flight for flight in signals}
    return (SplitWindows(Anchors(windows), by_key, {code: airport_separation(g) for code, g in geometries.items()},
                         {code: airport_finals(g, root=procedure_root) for code, g in geometries.items()},
                         spec.step_s, {}),
            windows, spec, geometries)
