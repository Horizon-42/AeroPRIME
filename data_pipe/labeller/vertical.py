"""The altitude targets (altitude words), read from one flight's smoothed height.

Every height here is a height above the airport elevation E: the caller gives the smoothed MSL altitude minus E. The
pieces and the level test do not depend on a constant offset.

THE PIECES. The smoothed height is fitted against horizontal distance by straight pieces. A piece that lasts the minimum
level time with every row within `level_band_m` of its own median, or with its path angle within `level_angle_deg` of
level, is a LEVEL — a physical test that does not use the grid; every other piece is a MOVE with a path angle.
Consecutive moves in one direction form a run. The pieces say no word: they place a go-around's rows, each approach's
final descent (`VerticalReading.final_descent_rows`, which only the labeller and the closed loop read) and the row from
which the words say the final straight-in line (`VerticalReading.final_angle_row`).

THE ANGLES (notes/two_tier4_offset_stage_b_handover.zh.md §2.1, §2.3; the user, 2026-12-07). Each row's height is the
height of the fitted pieces joined into one continuous line (`joined_line`); outside the level runs each row says the
path angle of that line over the next step — from its height at the row to its height one step on
(`vocabulary.interval.step_angle_deg`) — as an angle class and its position (`Words.angle_word`). A row says a word
where the class changes, or where the angle differs from the one in force by `angle_hold_deg` or more (the hold, as the
closed loop's corrector holds it). On a coarser grid Δ the Δ rows read the angle again over Δ
(`vocabulary.interval.on_interval`). The executor flies the angle said (`executor.vertical`, THE ANGLE LAW).

THE LEVEL RUNS (the user, 2026-12-06; notes/two_tier4_offset_stage_b_handover.zh.md §2.3). A level run of the smoothed
height (`level_runs`: every window of `level_off_window_s` changes it by at most `level_off_rate_mps` times the window,
for at least `level_off_min_s`) is said with LEVEL classes (`Words`, THE TWO KINDS): its first row's target T is the
joined line's height there, held over the run — the rows say no word — until the line leaves T by more than
`vocabulary.words.DUE_ERROR_MAX_M`, where T moves to the line's height (a new position, a level class still). The level
class is said from the row the executor's capture of T starts (`capture_start`, the user 2026-12-07): the rows before
the run, back to the run before it, while the joined line comes within v² / a of T (v its vertical speed toward T over
the row's step, a = `level_capture_accel_mps2`; `laws.hpp` THE CAPTURE starts where the speed it asks reaches
√(a |T − h|)) — an aircraft that hears T at T with a vertical speed would pass it. The first row after the run says an
angle class again. A run ends before the row the words say the final line from
(`VerticalReading.final_angle_row`).

THE LAST WORD. A track whose last run descends to its end ends on its final straight-in line (`read.final_line`:
`final_approach.fit_projected_segment`, the line the harvest extrapolates an observed crossing with, 5000–300 m before
the threshold); the last row's angle is toward the height on that line one step after the last row, never below the
runway (`vocabulary.interval.step_target_m`), so the executor flies on down the line past the end of the track to the
threshold. A track whose last descent has no such line is refused; one that climbs at its end is refused. A track that
ends level says at its last row the joined line one step on (the line extended at its last step's slope): a level class
where a level run reaches the end, otherwise an angle class.

THE GO-AROUND. Each go-around's climb is the first climb — a climbing run, or a level stepping up — still under way at
its lowest point (`climb_after`). Its GO-AROUND ROW is the first row whose target climbs: the target above the height
at the row at a path angle steeper than `level_angle_deg` (`_first_climbing_row`). The handover's "the target above the
aircraft by more than its class's tolerance" is the executor's climb (`executor.vertical`), not this row: on the 2 s
rows the labeller reads, a target one step on lies some 20 m above a go-around's climb, below every tolerance (40 m and
more).

Design: vocabulary.md §3.4, §3.5, §4.4, §4.6 (D26, D58, D227, D228, D229, D230);
notes/two_tier4_offset_stage_b_handover.zh.md §2.3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vocabulary import envelope
from vocabulary.interval import FinalLine, step_angle_deg, step_target_m
from vocabulary.records import POSITION, Instruction, Refused, said_earlier
from vocabulary.piecewise import Piece, fit_pieces
from vocabulary.spec import VocabularySpec
from vocabulary.words import ALTITUDE, DUE_ERROR_MAX_M, Words

LEVEL = "level"
MOVE = "move"


@dataclass
class VerticalPiece:
    start: int
    stop: int  # one past the last row
    kind: str                   # LEVEL or MOVE
    target_index: int = -1      # LEVEL: the altitude class
    median_m: float = 0.0       # LEVEL: the height it is held at (its first piece's median)
    angle_deg: float = 0.0      # MOVE: path angle, descending positive

    @property
    def rows(self) -> int:
        return self.stop - self.start

    def descending(self, spec: VocabularySpec) -> bool:
        """The piece's direction: down unless it climbs steeper than ``level_angle_deg`` (a flat piece is not a climb:
        439 train flights of 12-05d, labelled by v29, were refused as "climbing at the end" at +0.5°)."""
        return self.angle_deg >= -spec.level_angle_deg


@dataclass
class VerticalReading:
    instructions: list[Instruction]
    pieces: list[VerticalPiece]
    #: Each go-around's row, where "go-around" is said, in the order of the lowest points given (module docstring)
    go_around_rows: list[int]
    #: Each go-around's row as its climb is read (the climb's first row): where one approach ends and the next one's
    #: rows begin (`read.read_flight`)
    go_around_read_rows: list[int]
    #: The height above E at each row the targets are read from: the fitted pieces joined (`joined_line`).
    height_m: np.ndarray
    #: The row each descent to the end of an approach (the last run before the threshold, the run before a go-around's
    #: climb) is said at, one step before it begins: where the aircraft is on its final descent from
    #: (`read.final_rows`). The labeller's and the closed loop's; no word says it.
    final_descent_rows: list[int]
    #: The distance flown to each row, m (what the pieces are fitted against).
    distance_m: np.ndarray
    #: The row from which the words say the final straight-in line (one step before the last piece begins; the
    #: corrector aims at the final's aim point from there); None where the track ends in no descent.
    final_angle_row: int | None = None
    #: The final straight-in line where the track ends on it (``final_angle_row`` not None): the last target's (THE LAST
    #: WORD), and the last Δ row's on a coarser grid.
    final_line: FinalLine | None = None
    #: The level runs, (first row, last row) each (THE LEVEL RUNS), in the rows of the targets before they are said one
    #: step earlier.
    level_runs: list[tuple[int, int]] | None = None


def vertical_pieces(distance: np.ndarray, altitude: np.ndarray, spec: VocabularySpec, words: Words) -> list[VerticalPiece]:
    return classify_pieces(fit_pieces(distance, altitude, spec.altitude_fit_tolerance_m), altitude, spec, words)


def classify_pieces(fitted: list[Piece], altitude: np.ndarray, spec: VocabularySpec,
                    words: Words) -> list[VerticalPiece]:
    """The level and move pieces (module docstring) of the straight pieces ``fitted`` to the heights ``altitude``."""
    minimum = spec.rows(spec.level_min_s)
    pieces: list[VerticalPiece] = []
    for piece in fitted:
        rows = altitude[piece.start: piece.stop]
        median = float(np.median(rows))
        angle_deg = math.degrees(math.atan(-piece.slope))
        if piece.rows >= minimum and (bool(envelope.level_band(rows, median, spec.level_band_m).all())
                                      or abs(angle_deg) <= spec.level_angle_deg):
            try:
                index = words.altitude_index(median)
            except ValueError as error:
                raise Refused("altitude target out of range", str(error)) from None
            previous = pieces[-1] if pieces else None
            if previous is not None and previous.kind == LEVEL and previous.target_index == index:
                previous.stop = piece.stop          # the same level word
            else:
                pieces.append(VerticalPiece(piece.start, piece.stop, LEVEL, target_index=index, median_m=median))
        else:
            pieces.append(VerticalPiece(piece.start, piece.stop, MOVE, angle_deg=angle_deg))
    return pieces


def _runs(pieces: list[VerticalPiece], spec: VocabularySpec) -> list[list[VerticalPiece]]:
    """Group the pieces: a level alone, or consecutive moves in one direction."""
    groups: list[list[VerticalPiece]] = []
    for piece in pieces:
        previous = groups[-1][-1] if groups else None
        if (piece.kind == MOVE and previous is not None and previous.kind == MOVE
                and previous.descending(spec) == piece.descending(spec)):
            groups[-1].append(piece)
        else:
            groups.append([piece])
    return groups


def _climb_start(groups: list[list[VerticalPiece]], position: int, spec: VocabularySpec) -> tuple[int, int] | None:
    """``(row said, last row climbing)`` of the climb group ``position`` starts — a climbing run, or a level stepping up
    from the level before it (from the first level's last row) — or None when it starts none."""
    group = groups[position]
    if group[0].kind == MOVE:
        return None if group[0].descending(spec) else (group[0].start, group[-1].stop - 1)
    previous = groups[position - 1][0] if position else None
    if previous is None or previous.kind != LEVEL or group[0].target_index <= previous.target_index:
        return None
    return previous.stop - 1, group[0].start


def climb_after(groups: list[list[VerticalPiece]], point: int, before: int, spec: VocabularySpec) -> int:
    """The group of the go-around climb from the lowest point ``point``: the first climb (`_climb_start`) still under way
    at ``point``, said before row ``before`` (the next go-around's lowest point, or the end); refused when there is
    none."""
    for position in range(len(groups)):
        climb = _climb_start(groups, position, spec)
        if climb is not None and climb[1] >= point and climb[0] < before:
            return position
    raise Refused("go-around without a climb word", f"no climb after the lowest point at row {point}")


def read_vertical(distance: np.ndarray, altitude: np.ndarray, spec: VocabularySpec, words: Words,
                  go_around_points: list[int], final: FinalLine | None) -> VerticalReading:
    """The altitude words; ``go_around_points`` each go-around's lowest point, in row order; ``final`` the final
    straight-in line, None where the track has no such line (module docstring)."""
    fitted = fit_pieces(distance, altitude, spec.altitude_fit_tolerance_m)
    pieces = classify_pieces(fitted, altitude, spec, words)
    groups = _runs(pieces, spec)
    bounds = [*go_around_points[1:], len(altitude)]
    climbs = [climb_after(groups, point, before, spec) for point, before in zip(go_around_points, bounds)]
    # the last descent of each approach that ends at a go-around row: the run straight before its climb
    final_descents = {position - 1 for position in climbs
                      if position and groups[position - 1][0].kind == MOVE and groups[position - 1][0].descending(spec)}
    ends = sorted(final_descents | ({len(groups) - 1} if groups[-1][0].kind == MOVE else set()))
    distance = np.asarray(distance, dtype=np.float64)
    height = joined_line(distance, fitted, 1)
    reading = VerticalReading(instructions=[], pieces=pieces, go_around_rows=[], go_around_read_rows=[],
                              height_m=height, final_descent_rows=[groups[position][0].start for position in ends],
                              distance_m=distance)
    end_group = groups[-1]
    if end_group[0].kind == MOVE:               # THE LAST WORD (module docstring)
        if not end_group[0].descending(spec):
            raise Refused("climbing at the end", f"{height[-1] - height[end_group[0].start]:+.0f} m over the last run")
        if final is None:
            raise Refused("no final straight-in line",
                          f"the last descent from row {end_group[-1].start} has no line 5000–300 m before the threshold")
        reading.final_angle_row = max(end_group[-1].start - 1, 0)
        reading.final_line = final
    # a level end: the joined line one step on (`step_target_m`)
    targets = np.append(height, step_target_m(height, distance, reading.final_line, len(height) - 1, 1))
    end = len(altitude) if reading.final_angle_row is None else reading.final_angle_row + 1
    reading.level_runs = level_runs(np.asarray(altitude, dtype=np.float64)[:end], spec)
    # a run to the track's last row goes on to the target one step past it (said at the last row)
    runs = [(first, last + 1 if last == len(height) - 1 else last) for first, last in reading.level_runs]
    targets, levelling = level_targets(targets, runs, spec)
    last: tuple[int, float] | None = None       # the class in force and its value (a level, or an angle)
    for row, (target, level) in enumerate(zip(targets, levelling)):
        # each word is read at the row of its target and said one step earlier (`go_around_rows`): an angle word read
        # at row r is the joined line's angle from row r - 1 to row r (row 0: the angle row 1 says, which stands there)
        try:
            if level:
                index, _ = words.level_word(float(target))
                value = float(target)
            else:
                value = step_angle_deg(height, distance, reading.final_line, max(row - 1, 0), 1)
                index, _ = words.angle_word(value)
        except ValueError as error:
            raise Refused("altitude target out of range" if level else "altitude angle out of range",
                          f"row {row}: {error}") from None
        if last is not None and index == last[0] and (
                value == last[1] if level else abs(value - last[1]) < spec.angle_hold_deg):
            continue                                       # held: the level, or an angle within the hold
        before = reading.instructions[-1].value if reading.instructions else None
        kind = "initial" if row == 0 else POSITION if index == before else "target"
        info = {"level_m": words.altitude_level_m(index)} if level else {"angle_deg": value}
        reading.instructions.append(Instruction(ALTITUDE, index, row, kind, info, measured=value))
        last = (index, value)
    return go_around_rows(reading, groups, climbs, spec)


def level_runs(height_m: np.ndarray, spec: VocabularySpec) -> list[tuple[int, int]]:
    """(first row, last row) of each level run of ``height_m`` (the smoothed observed height; module docstring, THE
    LEVEL RUNS): the rows of every
    window of `level_off_window_s` that changes the height by at most `level_off_rate_mps` times the window, run
    together, kept where they last at least `level_off_min_s`."""
    window = spec.rows(spec.level_off_window_s)
    if len(height_m) <= window:
        return []
    flat = np.abs(height_m[window:] - height_m[:-window]) <= spec.level_off_rate_mps * spec.level_off_window_s
    edges = np.diff(np.concatenate(([0], flat.astype(np.int8), [0])))
    runs = []
    for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        last = int(stop) - 1 + window                     # the last window's last row
        if (last - int(first)) * spec.step_s >= spec.level_off_min_s:
            runs.append((int(first), last))
    return runs


def capture_start(targets: np.ndarray, first: int, earliest: int, spec: VocabularySpec) -> int:
    """The row a level run from ``first`` is said from (module docstring, THE LEVEL RUNS): back from ``first``, not
    before ``earliest``, while the joined line ``targets`` comes within v² / a of the run's level T, v its vertical
    speed toward T from the row to the next (m/s) and a `level_capture_accel_mps2`."""
    level, row = float(targets[first]), first
    while row > earliest:
        left = level - float(targets[row - 1])
        toward = (float(targets[row]) - float(targets[row - 1])) / spec.step_s * math.copysign(1.0, left)
        if not (toward > 0.0 and abs(left) <= toward * toward / spec.level_capture_accel_mps2):
            break
        row -= 1
    return row


def level_targets(targets: np.ndarray, runs: list[tuple[int, int]],
                  spec: VocabularySpec) -> tuple[np.ndarray, np.ndarray]:
    """The targets with each level run's held from its capture's start (`capture_start`; module docstring, THE LEVEL
    RUNS), and [rows] whether each row's target is a level class's."""
    out = np.array(targets, dtype=np.float64)
    levelling = np.zeros(len(out), dtype=bool)
    earliest = 0
    for first, last in runs:
        start = capture_start(targets, first, earliest, spec)
        held = out[first]
        out[start: first] = held
        for row in range(first, last + 1):
            if abs(out[row] - held) > DUE_ERROR_MAX_M:
                held = out[row]
            out[row] = held
        levelling[start: last + 1] = True
        earliest = last + 1
    return out, levelling


def go_around_rows(reading: VerticalReading, groups: list[list[VerticalPiece]], climbs: list[int],
                   spec: VocabularySpec) -> VerticalReading:
    """``reading`` with its words said one step earlier (each says the height at the next step; a word that would fall
    before row 0 is said there, the last one standing) and each go-around's rows (module docstring): the row it is said
    at (`_first_climbing_row`) and the row its climb is read at."""
    reading.instructions = said_earlier(reading.instructions, 1)
    reading.final_descent_rows = [max(row - 1, 0) for row in reading.final_descent_rows]
    for position in climbs:
        read_row, climbing = _climb_start(groups, position, spec)
        reading.go_around_rows.append(_first_climbing_row(reading, spec, max(read_row - 1, 0), climbing, read_row))
        reading.go_around_read_rows.append(read_row)
    return reading


def _first_climbing_row(reading: VerticalReading, spec: VocabularySpec, row: int, climbing: int, read_row: int) -> int:
    """The go-around row of the climb read at ``read_row`` (module docstring, THE GO-AROUND): the first row whose target
    (the joined line's height one step on) climbs steeper than `level_angle_deg`. Where the target at ``row`` (one step
    before the climb is read) already climbs, the first row of that run of climbing targets (the joined lines of the
    descent and the climb may cross before ``row``: the 12-05 review counted 7 of 82 train go-arounds, up to 10 rows
    late). Otherwise the first such row from ``row`` to the climb's last climbing row ``climbing``, or the flight is
    refused."""
    height, distance = reading.height_m, reading.distance_m
    climbs = np.degrees(np.arctan2(height[1:] - height[:-1], distance[1:] - distance[:-1])) > spec.level_angle_deg
    if row < len(climbs) and climbs[row]:
        while row > 0 and climbs[row - 1]:
            row -= 1
        return row
    found = np.flatnonzero(climbs[row: climbing + 1])
    if not len(found):
        raise Refused("go-around without a climbing target", f"the climb at row {read_row} says no climbing target "
                                                             f"from row {row} to row {climbing}")
    return row + int(found[0])


def joined_line(distance: np.ndarray, fitted: list[Piece], spread: int) -> np.ndarray:
    """The heights of the fitted pieces joined into one continuous broken line: two neighbours meet where their lines
    cross, where that lies inside the two pieces; elsewhere (two lines that cross far away: offset, nearly parallel) the
    gap between them is closed over ``spread`` rows on each side of their boundary, each piece on its own line beyond
    them. A path angle read over a few rows then never reads the gap between two pieces fitted apart as one step."""
    def line(piece: Piece, x: float) -> float:
        return piece.slope * x + piece.intercept

    xs, ys = [float(distance[0])], [line(fitted[0], float(distance[0]))]
    for before, after in zip(fitted, fitted[1:]):
        cross = (math.nan if before.slope == after.slope
                 else (after.intercept - before.intercept) / (before.slope - after.slope))
        if xs[-1] < cross < float(distance[after.stop - 1]) and cross >= float(distance[before.start]):
            xs.append(cross)
            ys.append(line(before, cross))
            continue
        leave = float(distance[max(before.stop - 1 - spread, before.start)])
        join = float(distance[min(after.start + spread, after.stop - 1)])
        if leave > xs[-1]:
            xs.append(leave)
            ys.append(line(before, leave))
        xs.append(join)
        ys.append(line(after, join))
    if float(distance[-1]) > xs[-1]:
        xs.append(float(distance[-1]))
        ys.append(line(fitted[-1], xs[-1]))
    return np.interp(distance, xs, ys)
