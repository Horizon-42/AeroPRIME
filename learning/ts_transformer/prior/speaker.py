"""The speaker: it draws instructions from the policy (constrained decoding). For each aircraft of a batch it draws one
instruction step (one row), column by column in the order of the columns (primitives), from the inputs of the row, with
the model's cache from row to row (`model.Prior.extend`), under the feasibility masks, with the random numbers that the
caller gives.

**Masks.** A word is drawn only where every mask permits it:

- the model's own: "unchanged" in each column and "go-around" at the first predicted step, a padded candidate;
- the procedure masks (`procedure.ProcedureMasks`, the heading and altitude columns, under the optional rules the
  speaker is given, `procedure.ProcedureRules`), under the runway and G in force after the row's runway word;
- the heights an altitude target may be said at (stage B handover §2.4), each way's own: a level class's, the
  procedure's floor and ceiling (the executor captures the target over as many steps as it takes); a continue class's,
  the reach of one step (`Reach`, the labels' model and share, `vocabulary.reach`) within them whose stop point after
  the step stays within that floor and ceiling — the
  four heights (`vocabulary.grammar.Reach`) computed in C++ once (`_masks_cpp.later_masks`); an altitude class is
  permitted where its band meets its way's heights (the grammar);
- the masks of a caller: for each column a ``[B, words]`` bool of the words it permits (`vocabulary.grammar.
  column_words` order, the heads' class order), the same at every column of the row; the prior does not know what they
  mean;
- a caller's masks by column (``column_masks``, `ColumnMasks`; the separation mask): before the runway column is
  drawn (with no words drawn, the runway words every other mask permits and the later columns' masks under the runway
  word "unchanged": the go-around on the final), and,
  after the runway word, before each later column is drawn, the caller is asked for that column's mask with the row's
  words drawn so far, the words every other mask permits in the column, the other masks of the later columns and the
  row's values of both kinds (`Heights`: the levels and the angles an altitude word may say,
  under the runway word asked). The
  caller answers for a lawful completion: each word it permits must leave some word the other masks permit in every
  later column;
- the grammar (`vocabulary.grammar.column_mask`): a word only where some words of the later columns, each among the
  words the other masks permit there, make the row pass the rules. In the runway column the later columns' masks depend
  on the runway word asked (the procedure of R, and G), so the grammar is asked once for each runway word, with the
  later columns' masks under it (at the heading column after that word: some permitted heading word must be able to
  follow). A row thus never reaches a column with no permitted word; one that does is a defect, and raises.

**Drawing** (the inverse-transform draw). The caller gives one uniform number in [0, 1) for each aircraft and column of
the row; the speaker draws the word whose cumulative probability, in the class order of the heads, under the
distribution with every mask applied (and the temperature), first passes the number (`draw`). An aircraft's words thus
depend only on its own numbers and inputs (the probabilities up to their last bits: a batch of other aircraft can move
a number that lies within the float tolerance of a boundary).

**Positions** (design notes/two_tier4_offset_stage_b_handover.zh.md §2.5). After a column's class (every column after
the runway), its position head (`model.PositionHead`) gives "a new position is said" and the position's mixture of
truncated Gaussians. A row that says a class says its position (the grammar): there a new position is certain;
so is it in the altitude column where the value in force (an angle or a level) lies outside the row's interval of its
kind (the labels say the clamped value there; stage B handover §2.4); else the speaker says one where the number of
"said" lies below the head's probability. Where the caller marks an aircraft silent in the column (``silent``: its
own mask permits only "unchanged", D144 — not a row the speed floor and ceiling leave "unchanged" alone), no new
position is said: the aircraft flies its words in force. A new altitude position is truncated to the part of its band within its
kind's interval (`Heights`: a level class's levels, an angle class's angles); a new speed position, under a caller's
speed bounds (mask rule 107), to the part of its band within them (`masks.speed.speed_target_part`), and a speed
position held outside that part is said again, as the altitude's; a heading position is not truncated (no mask reads
it). The truncated
mixture (`truncated_draw`): each component truncated alone, the components weighted again by w_m (F_m(b) − F_m(a)); the
component the row's first number of the position picks, then p = F_m⁻¹(F_m(a) + u (F_m(b) − F_m(a))) with the second:
two numbers a position, every step a formula. A position held (none said) is not truncated. Positions are drawn at
temperature 1 whatever the speaker's temperature (the classes' only), and so are the classes of a column the speaker
does not heat (`Speaker.heated`: every column by default; a failed window's added runs may heat some only, the user
2026-12-13). Each row keeps the mixture's mass outside the
altitude's part, 1 − Σ w_m (F_m(b) − F_m(a)) (`truncated_mass`; the free generation's readout), and of each
position column the part [a, b] it was drawn in, whether "said" was drawn (free) and the position part's log-probability
(`model.position_log_probability`, its "said" and its position): post-training scores the positions under these
records (`Permitted.positions`,
`drawn_position_log_p`). A row's numbers:
`NUMBERS_PER_ROW`, in the order of `NUMBER_COLUMNS`.

**What the speaker keeps of each row drawn.** `permitted`: for each column the words every mask permitted (an object
the caller keeps and gives back, `Permitted`; `train.masked_log_probability` gives the log-probability of words under
it); `forbidden`: the probability the model put on the words the masks removed (how much of the masks it has not
learned); the probability and the permission of "go-around"; the words the procedure masks blocked. The caller's input
of the added modules (``extra``) is passed to the model at every row it encodes or draws. `copy` gives chosen aircraft
of a speaker, repeats permitted: their cache, procedure masks, instructions in force, go-arounds and records.

**A row of several roles.** The aircraft of a loop may join it at their own ticks (a tick is one Δ step of the closed
loop on the loop's clock), so one row of the batch (`say`) may hold aircraft of three roles (`ABSENT`, `OBSERVED`,
`SAID`), each in that order along its own rows: the network runs once on the whole row; an absent aircraft's row is
written into the cache as not present (`Past.present` false: no later row reads it) and changes nothing of it; an
observed one's as `observe` writes it; a said one's words are drawn as `speak` draws them, with its numbers and masks.
The mark of the first predicted step is each aircraft's own. The records of a row (``forbidden`` …
``drawn_probability``) are kept for every row from the first in which some aircraft is said, ``[B, …]`` each, with
``said_rows`` the aircraft said in it: also for a later row in which no aircraft is said (the aircraft said have left,
the others are absent or observed), so that a loop keeps one row of records for each tick from its first predicted step
on (`Speaker.together` moves the rows by ticks); `permitted` gives each aircraft its own said rows. `observe` and
`speak` are the forms of a row in which every aircraft has one role (`speak` is `say` with every aircraft said).

**Given rows.** An aircraft airborne at t0 and taken over K rows after its first predicted step has K given rows
between its observed and its said rows: a fourth role, `GIVEN`, between `OBSERVED` and `SAID`. A given aircraft's row
is encoded as an observed one's (the network runs once on the whole row), its first given row marked as the first
predicted step; its words, the caller's (`Given`: its labelled instructions), are heard (`Heard`), taken by the procedure
masks (the runway and G in force after them) and counted as go-arounds; nothing is drawn for it and no records are
kept of it (`permitted` holds said rows only). Its first said row is an ordinary row: nothing marked, its instructions
in force the given ones.

Design: prior.md §4, §7, §12 (D64, D68, D72, D96, D106); vocabulary.md (D62, D80); multi_control.md §6 (D150, D181,
D182, D183, D188, D189, D190, D232).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np
from scipy import special
import torch
from vocabulary.grammar import InForce, Reach as Heights, cpp, in_force_arrays, vocabulary
from vocabulary.reach import reach_m
from vocabulary.masks.speed import speed_target_part
from vocabulary.words import (ALTITUDE, ANGLE_CLASSES, COLUMNS, EVERY_COLUMN, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED,
                              UNCHANGED, Words, require_heated)
from ts_transformer.prior.batch import (POSITION_COLUMNS, RUNWAY_FIXED_CLASSES, RUNWAY_GO_AROUND_CLASS,
                                        RowTensors)
from ts_transformer.prior.cache import COPIED
from ts_transformer.prior.inputs import Heard
from ts_transformer.prior.memory import Cached, Uncached
from ts_transformer.prior.model import (POINT_WIDTH, PositionOutput, Prior, lower_tail, position_log_probability,
                                        require_eval)
from vocabulary.masks.procedure import Final, ProcedureMasks, ProcedureRules, require_float64


class Position(NamedTuple):
    """Where each aircraft of the batch is at its newest row: airport frame (m), the height above E (m), the ground
    speed (m/s; the procedure masks' rule 4 reads it) and the path angle (deg, descending positive, ground frame; the
    reach of a step reads it, `Reach`), ``[B]``; ``air``: under an air-referenced vocabulary, each
    aircraft's true airspeed and the wind at it (east, north), ``[B]`` each (`masks.procedure` `AirMotion`: a heading
    word's straight run is the air velocity + the wind; design `docs/wind_air_referenced_words.md` W6), None under a
    ground-referenced one; ``track_deg``: each aircraft's present track (compass degrees true, ``[B]``; the procedure
    masks' rule 15 reads it, refused without it where that rule is on), None where no rule reads it."""

    e_m: np.ndarray
    n_m: np.ndarray
    height_m: np.ndarray
    ground_speed_mps: np.ndarray
    path_angle_deg: np.ndarray
    air: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    track_deg: np.ndarray | None = None

    def take(self, index: Sequence[int]) -> Position:
        """The positions of the aircraft ``index`` (repeats permitted), in that order."""
        return Position(self.e_m[index], self.n_m[index], self.height_m[index], self.ground_speed_mps[index],
                        self.path_angle_deg[index], None if self.air is None else tuple(a[index] for a in self.air),
                        None if self.track_deg is None else self.track_deg[index])


class Reach(NamedTuple):
    """The reach of one step that the speaker's heights read (module docstring, Masks): the labels' model
    (`vocabulary.reach.reach_m`, the closed-loop corrector's): ``seconds`` the step (the loop's Δ), the executor's
    largest normal acceleration (m/s², not drawn) and the flyable angles (lowest, steepest; deg, descending positive:
    `VocabularySpec.flyable_angles_deg` at the spec's `ability_share`)."""

    seconds: float
    normal_accel_max_mps2: float
    angles_deg: tuple[float, float]

    def arrays(self, at: Position) -> tuple[Any, ...]:
        """The reach as the C++ masks read it (`_masks_cpp`'s `ReachArrays`): the heights above E each aircraft can
        reach in one step (lower [B], upper [B]), its path angle [B] and the model (the step, the normal acceleration,
        the lowest and the steepest angle), from which the masks find the angle classes' interval."""
        lower, upper = reach_m(at.height_m, at.ground_speed_mps, at.path_angle_deg, self.seconds,
                               self.normal_accel_max_mps2, self.angles_deg)
        return (lower, upper, at.path_angle_deg, float(self.seconds), float(self.normal_accel_max_mps2),
                *map(float, self.angles_deg))


#: A row's uniform numbers for each aircraft (module docstring, Positions): one for each column's class, then one for
#: each "said" of a column that may hold its position, then two for each position column's position (its component,
#: its place).
NUMBER_COLUMNS = (*COLUMNS, *(f"{name}_said" for name in POSITION_COLUMNS),
                  *(f"{name}_{part}" for name in POSITION_COLUMNS for part in ("component", "position")))
NUMBERS_PER_ROW = len(NUMBER_COLUMNS)


def point_parts(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """``high`` with each part [low, high] narrower than `model.POINT_WIDTH` made the point ``low``."""
    return np.where(high - low < POINT_WIDTH, low, high)


def truncated_draw(out: PositionOutput, component: np.ndarray, place: np.ndarray, low: np.ndarray,
                   high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``([B] the position, [B] the mixture's mass outside [low, high])``: the mixture ``out`` (one row, [B, M] each)
    truncated to [``low``, ``high``] (each [B] within [0, 1]) and drawn with the numbers ``component`` and ``place``
    ([B] each in [0, 1); module docstring, Positions). Where ``low`` = ``high`` the position is that point (its mass
    outside reads 1).

    In float64 and in log space: each Gaussian's mass in the part is `PositionOutput.component_log_mass` (the one the
    trainer reads), a Gaussian is chosen by its share of the part's mass, and the place is drawn by the inverse of its
    distribution function in the lower tail (`model.lower_tail`), Φ(t) = Φ(a) + v (Φ(b) − Φ(a)) taken as a log and
    inverted by `scipy.special.ndtri_exp`, so that a part many spreads from every centre keeps its mass and its draw;
    v = u, or 1 − u where the part is mirrored, so the position rises with the place number u on both sides of a
    centre (u is its quantile in the part). A part whose mass is not a finite number is refused by name."""
    device = out.weights.device
    full = PositionOutput(out.said, out.weights.double(), out.centre.double(), out.spread.double())
    a = torch.as_tensor(low, dtype=torch.float64, device=device)
    b = torch.as_tensor(high, dtype=torch.float64, device=device)
    point = a == b
    log_mass = full.weights + full.component_log_mass(torch.where(point, torch.zeros_like(a), a),
                                                      torch.where(point, torch.ones_like(b), b))     # [B, M]
    total = torch.logsumexp(log_mass, dim=-1)
    if bool((~torch.isfinite(total) & ~point).any()):
        raise ValueError("a position's part of its band has a mass of the mixture that is not a finite number")
    share = torch.softmax(log_mass, dim=-1)
    chosen = (share.cumsum(dim=-1) <= torch.as_tensor(component, dtype=torch.float64, device=device)[:, None]).sum(-1)
    chosen = torch.minimum(chosen, (share > 0).to(torch.int64).cumsum(dim=-1).argmax(dim=-1))[:, None]
    centre = full.centre.gather(-1, chosen)[:, 0].cpu().numpy()
    spread = full.spread.gather(-1, chosen)[:, 0].cpu().numpy()
    a, b, point = a.cpu().numpy(), b.cpu().numpy(), point.cpu().numpy()
    z_low, z_high = (a - centre) / spread, (b - centre) / spread
    mirrored, log_a, log_part = (t.numpy() for t in lower_tail(torch.as_tensor(z_low), torch.as_tensor(z_high)))
    u = np.asarray(place, dtype=np.float64)
    with np.errstate(divide="ignore"):                                     # u = 0: log 0, the part's lower end
        t = special.ndtri_exp(np.logaddexp(log_a, np.where(mirrored, np.log1p(-u), np.log(u)) + log_part))
    position = np.clip(centre + spread * np.where(mirrored, -t, t), a, b)
    outside = (1.0 - torch.exp(total)).clamp(min=0.0).cpu().numpy()
    return np.where(point, a, position), np.where(point, 1.0, outside)


def class_words(column: int, classes: np.ndarray) -> np.ndarray:
    """The heads' classes of ``column`` as the vocabulary's words (the inverse of `batch.target_classes`)."""
    classes = np.asarray(classes, dtype=np.int64)
    if column == RUNWAY:
        return np.where(classes == 0, UNCHANGED,
                        np.where(classes == RUNWAY_GO_AROUND_CLASS, RUNWAY_GO_AROUND, classes - RUNWAY_FIXED_CLASSES))
    return classes - 1


#: The roles of an aircraft in a row of a loop (module docstring): not joined yet, in its observed rows, in
#: its given rows, said.
ABSENT, OBSERVED, GIVEN, SAID = 0, 1, 2, 3



class Given(NamedTuple):
    """The given aircraft's part of a row (module docstring: given rows), read for the given aircraft only."""

    words: np.ndarray       # [B, 4] the words of the row
    positions: np.ndarray   # [B, 4] the positions they say, NaN none (the runway's always)


#: A caller's masks by column (module docstring): ``(column, said, permitted, later, at, heights)`` → ``[B, words]``,
#: with ``said`` the row's words drawn so far ``[B, column]``, ``permitted`` the words every other mask and the grammar
#: permit in the column, ``later`` the procedure's and the fixed caller masks of each column from the heading on,
#: ``heights`` the row's values of both kinds (`vocabulary.grammar.Reach` of [B] arrays, m above E, NaN no bound;
#: `Speaker._later_masks`).
ColumnMasks = Callable[[int, np.ndarray, np.ndarray, Mapping[int, np.ndarray], Position, Heights], np.ndarray]

#: The most go-arounds a flight may say in free generation; a caller forbids "go-around" after them
#: (`go_around_bound`).
MOST_GO_AROUNDS = 2


def go_around_bound(go_arounds: np.ndarray, words: Words, most_candidates: int,
                    most: int = MOST_GO_AROUNDS) -> np.ndarray:
    """A caller's mask of the runway column (`column_words` order) for aircraft that have said ``go_arounds``
    go-arounds: "go-around" forbidden to those that have said ``most``, every other word permitted (a grammar rule of
    free generation, `_masks_cpp.go_around_bound`)."""
    return cpp.go_around_bound(vocabulary(words), np.asarray(go_arounds, dtype=np.int64), most, most_candidates)


def draw(probabilities: torch.Tensor, numbers: np.ndarray) -> torch.Tensor:
    """``[B, 1]`` the class whose cumulative probability (in the class order) first passes each aircraft's number
    (``numbers`` [B], uniform in [0, 1)) under ``probabilities`` [B, classes] (the inverse-transform draw): a number
    past the float sum of the probabilities says the last class of positive probability."""
    cumulative = probabilities.double().cumsum(dim=-1)
    u = torch.as_tensor(np.asarray(numbers, dtype=np.float64), device=probabilities.device)[:, None]
    passed = (cumulative <= u).sum(dim=-1)
    positive = probabilities > 0
    last = positive.shape[-1] - 1 - positive.flip(-1).to(torch.int64).argmax(dim=-1)
    return torch.minimum(passed, last)[:, None]


@dataclass(frozen=True)
class Permitted:
    """The words every mask permitted at each row a speaker said: for each column ``[B, rows, classes]``
    bool (the heads' class order; a class past an aircraft's own — a runway class of a candidate its airport does not
    have, or one past the width of the batch it was said in — is False), each row's time (``time_s`` [B, rows], the
    aircraft's own seconds, as its inputs give it), each row's own-state inputs (``own`` [B, rows, features]: which
    aircraft and row a record is, checked where it is read), the temperature it drew with (on the columns ``heated``,
    the others at 1: `Speaker.heated`) and each row's weight of
    its runway word in the loss (``runway_weight`` [B, rows]: 1, but at a row whose go-around was forced under the
    mixed forced go-around, `Speaker.forced_weight`, that weight). The caller keeps it and gives it back
    (`train.masked_log_probability`); it does not read it."""

    masks: tuple[np.ndarray, ...]
    time_s: np.ndarray
    own: np.ndarray
    temperature: float
    runway_weight: np.ndarray
    #: ``[B, rows, 3, 3]`` float64: of each position column (`POSITION_COLUMNS` order) the part of its band its position
    #: was drawn in and whether "a new position is said" was drawn (low, high, free 0 or 1; module docstring, Positions)
    positions: np.ndarray
    #: the columns whose classes were drawn at ``temperature`` (`Speaker.heated`; the others at 1)
    heated: tuple[int, ...]

    def select(self, indices: Sequence[int]) -> Permitted:
        """The rows of the aircraft ``indices`` (repeats permitted), in that order."""
        indices = list(indices)
        return Permitted(tuple(mask[indices] for mask in self.masks), self.time_s[indices], self.own[indices],
                         self.temperature, self.runway_weight[indices], self.positions[indices], self.heated)

    @staticmethod
    def join(records: Sequence[Permitted]) -> Permitted:
        """The records of several speakers (or copies) as one, their aircraft in the order given: each
        column as wide as the widest record's, the rows as many as the longest's; a padded class is not permitted, a
        padded row has no time (NaN: no row asked matches it) and no inputs. One temperature and one set of heated
        columns for all."""
        if not records:
            raise ValueError("no records to join")
        if any((r.temperature, r.heated) != (records[0].temperature, records[0].heated) for r in records):
            raise ValueError(f"records drawn at the temperatures {sorted({(r.temperature, r.heated) for r in records})} "
                             f"(temperature, heated columns): one batch has one")
        rows = max(r.time_s.shape[1] for r in records)

        def padded(value: np.ndarray, width: int, fill: Any) -> np.ndarray:
            pad = [(0, 0), (0, rows - value.shape[1])] + ([(0, width - value.shape[2])] if value.ndim == 3 else [])
            return np.pad(value, pad, constant_values=fill)

        masks = []
        for c in range(len(COLUMNS)):
            width = max(r.masks[c].shape[2] for r in records)
            masks.append(np.concatenate([padded(r.masks[c], width, False) for r in records]))
        own = np.concatenate([padded(r.own, r.own.shape[2], 0.0) for r in records])
        parts = np.concatenate([np.pad(r.positions, [(0, 0), (0, rows - r.positions.shape[1]), (0, 0), (0, 0)])
                                for r in records])
        parts[np.isnan(np.concatenate([padded(r.time_s, 0, np.nan) for r in records])), :, 1] = 1.0   # (0, 1, 0)
        return Permitted(tuple(masks), np.concatenate([padded(r.time_s, 0, np.nan) for r in records]), own,
                         records[0].temperature, np.concatenate([padded(r.runway_weight, 0, 1.0) for r in records]),
                         parts, records[0].heated)


def runway_after(word: np.ndarray, in_force: Sequence[InForce | None], n_candidates: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The runway and G in force after each aircraft's runway word ``word``, its words in force ``in_force`` before the
    row (the runway in force for "unchanged" and "go-around"; at the first predicted step, where those are never said,
    candidate 0 stands for the procedure masks of a row that says no candidate — `column_mask` refuses such a row). A
    candidate beyond an aircraft's own airport (a batch of airports of different sizes) is never permitted to it
    (`column_mask`); its procedure masks are read on the airport's last candidate, a stand-in that decides nothing.
    Computed in C++ (`simulation/vocabulary/cpp/`, `masks/grammar/grammar.hpp`)."""
    return cpp.runway_after(in_force_arrays(in_force), np.asarray(word, dtype=np.int64),
                            np.asarray(n_candidates, dtype=np.int64))


def _rows_together(records: Sequence[list[np.ndarray]], index: Sequence[np.ndarray], shifts: Sequence[int],
                   fill: Any) -> list[np.ndarray]:
    """Several speakers' records of the rows said (one ``[B, ...]`` array a row; `Speaker.together`): of each, its
    aircraft ``index`` moved by its shift (its first rows left out below 0), joined row by row; a row a part did not say
    is ``fill``, and a narrower row (the runway column: a copy's batch has fewer candidates than the batch it was copied
    from, `permitted`) is padded with it to the widest."""
    lengths = {len(rows) + shift for rows, shift in zip(records, shifts)}
    if len(lengths) != 1:
        raise ValueError(f"the parts' rows said, moved, end at the rows {sorted(lengths)}, not one")
    (length,) = lengths
    if length == 0:
        return []
    widest = max((row for rows in records for row in rows), key=lambda row: row.shape[1:])
    width = widest.shape[1:]
    blocks = []
    for rows, i, shift in zip(records, index, shifts):
        kept = [row if row.shape[1:] == width else
                np.pad(row, [(0, 0)] + [(0, n - m) for n, m in zip(width, row.shape[1:])], constant_values=fill)
                for row in rows[max(-shift, 0):]]
        block = np.full((length, len(i), *width), fill, dtype=widest.dtype)
        if kept:
            block[length - len(kept):] = np.stack(kept)[:, i]
        blocks.append(block)
    return list(np.concatenate(blocks, axis=1))


def forced_runway(allowed: np.ndarray, due: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The runway column ``allowed`` ``[B, words]`` with the forced go-around (`vocabulary.masks.forced`), and ``[B]``
    the aircraft forced: an aircraft ``due`` (``[B]``) whose other masks permit "go-around" may say only it; one whose
    masks do not is not forced."""
    forced = due & allowed[:, RUNWAY_GO_AROUND_CLASS]
    if not forced.any():
        return allowed, forced
    out = allowed.copy()
    out[forced] = False
    out[forced, RUNWAY_GO_AROUND_CLASS] = True
    return out, forced


class Speaker:
    """A batch of aircraft the prior speaks to, all at the same row. `observe` encodes the rows before the first
    predicted step; `speak` says the next row (the first predicted step first). Rows come in time order, each later
    than the last encoded or said; no row is observed after the first is said. A refused row changes nothing: the
    cache, the procedure masks, the words heard and the records change only once every column of it has a word (as
    the start of a closed loop does)."""

    def __init__(self, model: Prior, words: Words, finals: Sequence[Sequence[Final]], *, capacity: int,
                 temperature: float = 1.0, heated: tuple[int, ...] = EVERY_COLUMN, attention: str = COPIED,
                 cache: bool = True, rules: ProcedureRules, reach: Reach) -> None:
        """``finals``: each aircraft's airport's finals, one for each candidate in the pointer's order (the procedure
        masks it speaks under, kept fresh for this batch: their state is this batch's); ``rules``: the optional rules of
        the procedure masks (every one off by default); ``reach``: the reach of one step its [L, U] reads; ``capacity``: the rows the
        cache has room for at first (it grows as a sentence needs, `cache.Past.grown`); ``attention``: how its copies
        read the front of the cache they hold once (`cache.FRONT_ATTENTIONS`); ``cache``: whether it keeps the cache of
        the time attention (True, the default) or runs the model on every row again at each row (False: the experiment
        that measures the cache, `memory.Uncached`; never copied or joined); ``heated``: the columns whose classes it
        draws at ``temperature`` (every column, the default; the others at 1; module docstring)."""
        if not temperature > 0.0:
            raise ValueError(f"temperature {temperature}: it must be positive")
        require_heated(heated)
        require_eval(model, "the speaker")
        for finals_b in finals:
            geometry = finals_b[0].geometry
            if [f.index for f in finals_b] != list(range(len(geometry.candidates))):
                raise ValueError(f"{geometry.code}: the finals are not one for each candidate, in the pointer's order")
        self.model, self.words, self.reach = model, words, reach
        self.procedure = ProcedureMasks(finals, words, rules)
        self._n_candidates = np.array([len(f) for f in finals], dtype=np.int64)
        self.temperature, self.heated = temperature, tuple(heated)
        #: what it keeps of the rows encoded or said (`memory`)
        self.memory = Cached.empty(model, len(finals), capacity, attention) if cache else Uncached.empty()
        # each aircraft's words in force (`inputs.Heard`, the training sentences' own walk): a loop reads the inputs of
        # the next row from it (`heard`). A Heard held here is never changed: a row said replaces the aircraft's that
        # hear it with changed copies (`_hold`), so copies of the speaker share the others.
        self._hold([Heard(finals_b[0].geometry, words) for finals_b in finals])
        self.forbidden: dict[int, list[np.ndarray]] = {c: [] for c in range(len(COLUMNS))}
        #: per row said: each aircraft's probability of "go-around" in the distribution its runway word was drawn from
        #: (the masks applied; the readout's "probability of go-around")
        self.go_around_probability: list[np.ndarray] = []
        #: per row said: whether the masks permitted each aircraft "go-around" (no G in force, the bound of go-arounds
        #: not met)
        self.go_around_permitted: list[np.ndarray] = []
        #: per row said: for each column the procedure masks rule (`ProcedureMasks.columns`), ``[B, words]`` the words
        #: they blocked, under the runway and G after the row's runway word (the Training view shows them)
        self.procedure_blocked: list[dict[int, np.ndarray]] = []
        #: per row said: for each column ``[B, classes]`` the words every mask permitted, and ``[B]`` the row's time
        #: (`permitted` stacks them; the runway column's width is the batch's, padded with False when stacked)
        self.permitted_rows: list[tuple[np.ndarray, ...]] = []
        self.permitted_times: list[np.ndarray] = []
        self.permitted_own: list[np.ndarray] = []
        #: per row said: ``[B]`` the weight of each aircraft's runway word in the loss (`Permitted.runway_weight`)
        self.permitted_weight: list[np.ndarray] = []
        #: The mixed forced go-around (`vocabulary.masks.forced`, mask rule 105; set by the window loop): a forced row is
        #: recorded with the masks before the forcing (trained as if the model had said "go-around" itself, its
        #: probability its own) and its runway word weighs this in the loss. None (the default, rule 103): a forced row
        #: is recorded as drawn (only "go-around" permitted: no gradient) and weighs 1.
        self.forced_weight: float | None = None
        #: per row said: ``[B, 4]`` the probability of each word said in the distribution it was drawn from
        self.drawn_probability: list[np.ndarray] = []
        #: per row said: ``[B, 3, 3]`` of each position column its part and freedom (`Permitted.positions`), and ``[B, 6]``
        #: the log-probabilities as drawn of each column's "said", then of each column's position
        #: (`model.position_log_probability`, `train.DRAWN_TERMS` after the classes; 0 where none was drawn)
        self.permitted_positions: list[np.ndarray] = []
        self.drawn_position_log_p: list[np.ndarray] = []
        #: per row said: ``[B]`` the mass of the altitude position's mixture outside the part of its band within
        #: its way's heights (module docstring, Positions), NaN where no new altitude position was drawn
        self.truncated_mass: list[np.ndarray] = []
        #: the newest row said: ``[B, 4]`` each aircraft's positions said (module docstring, Positions), NaN none (the
        #: runway's always, an aircraft not said); given to ``accept`` with the words
        self.positions_row = np.full((len(finals), len(COLUMNS)), np.nan)
        #: per row said: ``[B]`` bool, the aircraft said in it (module docstring: a row of several roles)
        self.said_rows: list[np.ndarray] = []
        # each aircraft's role in the last row it was given (`ABSENT` before any)
        self._role = np.full(len(finals), ABSENT, dtype=np.int64)
        # the go-arounds each aircraft has said (a caller bounds them with `go_around_bound`; `go_arounds`)
        self._go_arounds = np.zeros(len(finals), dtype=np.int64)
        #: the newest row said: ``[B, 2]`` each aircraft's go-around forced, and due but "go-around" not permitted
        #: (`vocabulary.masks.forced`; read by the loop right after the row)
        self.forced_row = np.zeros((len(finals), 2), dtype=bool)
        # each aircraft's time of the last row encoded or said: a row comes later
        self._last_s = np.full(len(finals), -np.inf)

    def _in_time_order(self, time_s: torch.Tensor) -> np.ndarray:
        """``[B, R]`` the rows' times, refused unless each aircraft's come after its last row and after each other."""
        times = time_s.cpu().numpy().astype(np.float64)
        if not ((times[:, 0] > self._last_s).all() and (np.diff(times, axis=1) > 0).all()):
            raise ValueError("a row at or before the time of the last row encoded or said: rows come in time order")
        return times

    @torch.no_grad()
    def observe(self, rows: RowTensors, positions: Sequence[Position], extra: Any = None) -> None:
        """Encode observed rows (each aircraft's rows before its first predicted step), ``positions`` one a row; the
        procedure masks take them on. ``extra``: the caller's input of the added modules. Refused, before any change,
        unless ``positions`` are one for each row and each aircraft."""
        count, length = rows.present.shape[:2]
        if len(positions) != length or any(len(np.atleast_1d(v)) != count
                                           for at in positions for v in (at.e_m, at.n_m, at.height_m,
                                                                         at.ground_speed_mps)):
            raise ValueError(f"the positions of observed rows: one for each of the {length} rows and {count} aircraft, "
                             f"got {len(positions)} rows of {sorted({len(np.atleast_1d(at.e_m)) for at in positions})}")
        if rows.first.any():
            raise ValueError("observed rows hold no first predicted step: the speaker says it")
        if self.permitted_rows:
            raise ValueError("a row was said: the rows before the first predicted step are observed before it")
        require_eval(self.model, "the speaker")
        times = self._in_time_order(rows.time_s)
        procedure = self.procedure.select(range(len(self._heard)))
        for at in positions:
            procedure.track(at.e_m, at.n_m, at.height_m, self._go_around())
        _, _, memory = self.memory.extend(self.model, rows, extra)
        self.memory, self.procedure, self._last_s = memory, procedure, times[:, -1]
        self._role = np.full(len(self._heard), OBSERVED, dtype=np.int64)

    def speak(self, row: RowTensors, at: Position, numbers: np.ndarray, caller: Mapping[int, np.ndarray] | None = None,
              extra: Any = None, accept: Callable[[np.ndarray], None] | None = None,
              column_masks: ColumnMasks | None = None, speed_bounds: np.ndarray | None = None,
              silent: Mapping[int, np.ndarray] | None = None) -> np.ndarray:
        """Say one row (``row``: its inputs, ``[B, 1]``; ``at``: where each aircraft is): ``[B, 4]`` words, in the
        vocabulary's values. ``numbers``: ``[B, NUMBERS_PER_ROW]`` the caller's uniform numbers in [0, 1) (`draw`); ``caller``: the
        masks of a caller, by column; ``extra``: the caller's input of the added modules; ``accept``: the caller's last
        step with the row's words before the speaker keeps it (a closed loop's executor): when it refuses, the speaker
        is as it was (its cache's rows past the kept ones are written over). A row whose mark of the first predicted
        step is not, for each aircraft, whether nothing is in force yet is refused before any change (the masks of the
        first step read the mark: a later row marked first would draw without "unchanged"). `say` with every aircraft
        said; ``column_masks``: a caller's masks by column (module docstring; None, the default: none);
        ``speed_bounds``: a caller's speed bounds, ``silent`` its silent aircraft (`say`)."""
        return self.say(row, at, np.full(len(self._heard), SAID, dtype=np.int64), numbers, caller, extra, accept,
                        column_masks=column_masks, speed_bounds=speed_bounds, silent=silent)

    @torch.no_grad()
    def say(self, row: RowTensors, at: Position, roles: np.ndarray, numbers: np.ndarray,
            caller: Mapping[int, np.ndarray] | None = None, extra: Any = None,
            accept: Callable[[np.ndarray], None] | None = None, given: Given | None = None,
            column_masks: ColumnMasks | None = None, speed_bounds: np.ndarray | None = None,
            silent: Mapping[int, np.ndarray] | None = None) -> np.ndarray:
        """One row of aircraft of several roles (module docstring; ``roles`` ``[B]``, each `ABSENT`, `OBSERVED`,
        `GIVEN` or `SAID`, in that order along an aircraft's rows; the row present for each aircraft not absent): the
        said aircraft's words, as `speak` says them, ``[B, 4]`` (`UNCHANGED` for the others, which are given to
        ``accept`` so). An observed aircraft's row is encoded as `observe` encodes it; a given one's too, its words
        heard (``given``, `Given`); an absent one's changes nothing of it. Refused
        before any change: roles out of order (an aircraft is observed only before a row is given or said to it), a
        row's presence not its role, a mark of the first predicted step that is not, for each given or said aircraft,
        whether nothing is in force yet (and on no other aircraft), a given row without its words or one the grammar
        refuses. ``speed_bounds``: ``[B, 2]`` each aircraft's speed floor and ceiling in the words' own speed, NaN where
        one does not bind (mask rule 107, the caller's; module docstring, Positions); None, the default: none.
        ``silent``: by position column, ``[B]`` bool the aircraft the caller holds silent there (its own mask permits
        only "unchanged": no new position is said; module docstring, Positions); None, the default: none."""
        silent = dict(silent or {})
        if row.present.shape[1] != 1:
            raise ValueError(f"a speaker says one row at a time, not {row.present.shape[1]}")
        count = len(self._heard)
        roles = np.asarray(roles)
        if roles.shape != (count,) or not np.isin(roles, (ABSENT, OBSERVED, GIVEN, SAID)).all():
            raise ValueError(f"a role (ABSENT, OBSERVED, GIVEN or SAID) for each of the {count} aircraft, got {roles!r}")
        if (roles < self._role).any():
            raise ValueError(f"aircraft {np.flatnonzero(roles < self._role)[:5].tolist()}: an aircraft's rows are absent, "
                             f"then observed, then given, then said")
        said_now, given_now, present = roles == SAID, roles == GIVEN, roles != ABSENT
        if given_now.any() and (given is None or np.shape(given.words) != (count, len(COLUMNS))
                                or np.shape(given.positions) != (count, len(COLUMNS))):
            raise ValueError(f"a row of given aircraft needs their words and positions, [{count}, {len(COLUMNS)}] "
                             f"each")
        if speed_bounds is not None and np.shape(speed_bounds) != (count, 2):
            raise ValueError(f"the speed bounds of a row: [{count}, 2], not {np.shape(speed_bounds)}")
        if not np.array_equal(row.present[:, 0].cpu().numpy(), present):
            raise ValueError("a row is present for each aircraft not absent, and only for those")
        nothing = np.array([heard.state is None for heard in self._heard])
        marked = row.first[:, 0].cpu().numpy()
        if (marked != (nothing & (said_now | given_now))).any():
            wrong = np.flatnonzero(marked != (nothing & (said_now | given_now))).tolist()
            raise ValueError(f"aircraft {wrong[:5]}: the row's mark of the first predicted step is not whether nothing is "
                             f"in force yet (the first step is the row said first)")
        require_eval(self.model, "the speaker")
        numbers = np.asarray(numbers, dtype=np.float64)
        if numbers.shape != (count, NUMBERS_PER_ROW) or not ((numbers >= 0.0) & (numbers < 1.0)).all():
            raise ValueError(f"the numbers of a row: [{count}, {NUMBERS_PER_ROW}] in [0, 1) (`NUMBER_COLUMNS`), not "
                             f"{numbers.shape}")
        times = row.time_s.cpu().numpy().astype(np.float64)
        if not (times[present, 0] > self._last_s[present]).all():
            raise ValueError("a row at or before the time of the last row encoded or said: rows come in time order")
        caller = dict(caller or {})
        # every change is made on copies, and kept only once every column of the row has a word
        procedure = self.procedure.select(range(count))
        procedure.track(at.e_m, at.n_m, at.height_m, self._go_around())
        reach = self.reach.arrays(at)
        h, tokens, memory = self.memory.extend(self.model, row, extra)
        g = h
        said = np.zeros((count, 0), dtype=np.int64)
        drawn_positions = np.full((count, len(COLUMNS)), np.nan)
        truncated = np.full(count, np.nan)
        parts = np.zeros((count, len(POSITION_COLUMNS), 3))                     # low, high, free (Permitted.positions)
        parts[:, :, 1] = 1.0
        part_log_p = np.zeros((count, 2 * len(POSITION_COLUMNS)))           # each "said", then each position
        in_force = row.positions_in_force[:, 0]                                      # [B, 3] before the row
        permitted_row, forbidden_row, drawn_row, empty = [], [], [], []
        heights = Heights(*(np.full(count, np.nan) for _ in range(4)))
        # the altitude class in force before the row (-1 none: the first predicted step says one)
        before = np.array([UNCHANGED if f is None else f.altitude for f in self._in_force], dtype=np.int64)

        def altitude_part() -> tuple[np.ndarray, np.ndarray]:
            """``[B]`` each, the part [low, high] of the row's altitude class's band within its kind's interval
            (``heights``: a level class's levels, an angle class's angles), in positions (module docstring,
            Positions); an aircraft not said: its whole band."""
            index = np.where(said[:, ALTITUDE] != UNCHANGED, said[:, ALTITUDE], np.maximum(before, 0))
            level = index >= ANGLE_CLASSES
            lower_v = np.where(level, heights.lower, heights.angle_lowest)
            upper_v = np.where(level, heights.upper, heights.angle_steepest)
            lower, width = self.words.lower[ALTITUDE][index], self.words.width[ALTITUDE][index]
            low = np.clip(np.nan_to_num((lower_v - lower) / width, nan=0.0), 0.0, 1.0)
            high = np.clip(np.nan_to_num((upper_v - lower) / width, nan=1.0), 0.0, 1.0)
            return np.where(said_now, low, 0.0), np.where(said_now, np.maximum(high, low), 1.0)

        def speed_part() -> tuple[np.ndarray, np.ndarray]:
            """``[B]`` each, the part [low, high] of the row's speed class's band within the caller's speed bounds, in
            positions (module docstring, Positions); an aircraft not said, or with no bounds: its whole band."""
            if speed_bounds is None:
                return np.zeros(count), np.ones(count)
            in_force_speed = np.array([UNCHANGED if f is None else f.speed for f in self._in_force], dtype=np.int64)
            index = np.where(said[:, SPEED] != UNCHANGED, said[:, SPEED], np.maximum(in_force_speed, 0))
            low, high = speed_target_part(index, speed_bounds[:, 0], speed_bounds[:, 1], self.words)
            return np.where(said_now, low, 0.0), np.where(said_now, high, 1.0)

        def say_position(column: int, chosen: torch.Tensor) -> None:
            """Draw ``column``'s position after its class ``chosen`` [B, 1] (module docstring, Positions)."""
            nonlocal g
            k = column - RUNWAY - 1
            out = PositionOutput(*(value[:, 0] for value in self.model.position_output(column, g)))
            classes = chosen[:, 0].cpu().numpy()
            low, high = (altitude_part() if column == ALTITUDE else speed_part() if column == SPEED
                         else (np.zeros(count), np.ones(count)))
            high = point_parts(low, high)
            # a class said: its position too; a class in force: a new position where the number of "said" says so —
            # the altitude's also where the value held has left the row's interval (the labels' corrector says the
            # clamped value there), the speed's where it has left the speed bounds (mask rule 107)
            probability = torch.sigmoid(out.said.double()).cpu().numpy()
            free = classes == 0
            if column in (ALTITUDE, SPEED):
                held = np.array([heard.positions[k] for heard in self._heard])     # the target flown, float64
                free = free & (held >= low) & (held <= high)
            # a silent aircraft holds its position too (D144)
            silenced = silent.get(column, np.zeros(count, dtype=bool))
            forced, free = ~free & ~silenced, free & ~silenced
            new = forced | (free & (numbers[:, len(COLUMNS) + k] < probability))
            first = len(COLUMNS) + len(POSITION_COLUMNS) + 2 * k
            position, outside = truncated_draw(out, numbers[:, first], numbers[:, first + 1], low, high)
            drawn_positions[:, column] = np.where(new, position, np.nan)
            parts[:, k] = np.stack([low, high, free], axis=1)
            device = out.said.device
            # scored as the record holds it (float32 rows, `batch.RowTensors.target_positions`): near the band's ends
            # the density is steep, and the float64 draw read 0.007 off the trainer's read on the first formal round
            stored = drawn_positions[:, column].astype(np.float32).astype(np.float64)
            terms = position_log_probability(
                out, torch.as_tensor(stored, device=device), torch.as_tensor(low, device=device),
                torch.as_tensor(high, device=device), torch.as_tensor(free, device=device))
            part_log_p[:, k] = terms[0].cpu().numpy()
            part_log_p[:, len(POSITION_COLUMNS) + k] = terms[1].cpu().numpy()
            if column == ALTITUDE:
                truncated[:] = np.where(new & said_now, outside, np.nan)
            if k < len(POSITION_COLUMNS) - 1:
                after = torch.as_tensor(np.where(new, position, in_force[:, k].cpu().numpy()), dtype=g.dtype,
                                        device=g.device)
                g = self.model.after_position(column, g, after[:, None],
                                              torch.as_tensor(new, device=g.device)[:, None])

        def say_column(column: int, allowed: np.ndarray, recorded: np.ndarray | None = None
                       ) -> tuple[torch.Tensor, np.ndarray]:
            """Draw ``column``'s word of every aircraft under the masks ``allowed`` and keep the row's records of it
            (the permitted words recorded: ``recorded``, by default ``allowed``); the drawn probabilities and the
            permitted words recorded."""
            nonlocal g, said
            logits = self.model.column_logits(column, g, tokens, row.valid, row.first)[:, 0]
            if allowed[said_now, logits.shape[-1]:].any():
                raise ValueError(f"column {COLUMNS[column]}: a mask permits a word the model has no class for")
            # an aircraft not said draws a word that no one keeps: every class of the model permitted to it
            permitted = allowed[:, : logits.shape[-1]] | ~said_now[:, None]
            on_device = torch.as_tensor(permitted, device=logits.device)
            masked = logits.masked_fill(~on_device, float("-inf"))
            empty.append(torch.isneginf(masked).all(dim=-1))
            probabilities = torch.softmax(logits, dim=-1)
            forbidden_row.append(probabilities.masked_fill(on_device, 0.0).sum(dim=-1))
            drawn = torch.softmax(masked / self.temperature if column in self.heated else masked, dim=-1)
            chosen = draw(drawn, numbers[:, column])
            if recorded is not None:
                permitted = recorded[:, : logits.shape[-1]] | ~said_now[:, None]
            permitted_row.append(permitted)
            drawn_row.append(drawn.gather(-1, chosen)[:, 0].double())
            g = self.model.after_choice(column, g, chosen, tokens)
            said = np.concatenate((said, class_words(column, chosen.cpu().numpy())), axis=1)   # the one value a column
            if column > RUNWAY:
                say_position(column, chosen)
            return drawn, permitted

        allowed = self._runway_allowed(at, reach, caller, procedure)
        if column_masks is not None:
            _, unchanged, unchanged_heights = self._later_masks(np.full(len(said), UNCHANGED, dtype=np.int64), at,
                                                                reach, procedure, caller)
            allowed = allowed & column_masks(RUNWAY, said, allowed, unchanged, at, unchanged_heights)
        due = procedure.forced_due(self._in_force_arrays[1], at.e_m, at.n_m) & said_now
        lawful = allowed
        allowed, forced = forced_runway(lawful, due)
        drawn, permitted = say_column(RUNWAY, allowed, lawful if self.forced_weight is not None else allowed)
        runway_weight = np.where(forced, self.forced_weight, 1.0) if self.forced_weight is not None \
            else np.ones(len(forced))
        go_around_drawn, go_around_permitted = drawn[:, RUNWAY_GO_AROUND_CLASS], permitted[:, RUNWAY_GO_AROUND_CLASS]
        runway_words = np.where(said_now, said[:, RUNWAY], UNCHANGED)
        held, others, heights = self._later_masks(runway_words, at, reach, procedure, caller)
        for column in range(HEADING, len(COLUMNS)):
            allowed = self._allowed(column, said, others, heights)
            if column_masks is not None:
                allowed = allowed & column_masks(column, said, allowed, others, at, heights)
            say_column(column, allowed)
            if column == HEADING and procedure.terrain is not None:
                # rule 15: the altitude mask and bounds for the heading word drawn (`ProcedureMasks.permitted`)
                drawn_held, drawn_others, heights = self._later_masks(runway_words, at, reach, procedure, caller,
                                                                      said[:, HEADING])
                held[ALTITUDE], others[ALTITUDE] = drawn_held[ALTITUDE], drawn_others[ALTITUDE]
        # the row's records on the device brought back at once, before the row is flown
        empty = torch.stack(empty).cpu().numpy()
        if empty.any():
            column = int(np.flatnonzero(empty.any(axis=1))[0])
            raise ValueError(f"column {COLUMNS[column]}: an aircraft has no permitted word (D62)")
        forbidden_row = list(torch.stack(forbidden_row).cpu().numpy())
        drawn_row = torch.stack(drawn_row, dim=1).cpu().numpy()
        go_around_drawn = go_around_drawn.cpu().numpy()
        said = np.where(said_now[:, None], said, UNCHANGED)
        positions_said = np.where(said_now[:, None], drawn_positions, np.nan)
        # the words heard: the said aircraft's, and the given aircraft's (module docstring: given rows)
        spoken = np.where(given_now[:, None], given.words, said) if given_now.any() else said
        runway, go_around = self._runway_after(spoken[:, RUNWAY])
        blocked = {c: ~held[c] for c in procedure.columns}
        heard = list(self._heard)
        for b in np.flatnonzero(said_now | given_now):     # only the aircraft that hear the row change
            heard[b] = heard[b].copy()
        for b in np.flatnonzero(said_now):
            heard[b].hear(said[b], positions_said[b], float(times[b, 0]))   # times on the host
        for b in np.flatnonzero(given_now):
            heard[b].hear(spoken[b], given.positions[b], float(times[b, 0]))
        procedure.after_row(at.e_m, at.n_m, at.height_m, go_around)      # a row that ends G starts the stretch again
        procedure.keep(self.procedure, ~present)                          # an absent aircraft takes nothing on
        if accept is not None:
            accept(said, positions_said)
        # the row is said: kept
        self.memory, self.procedure = memory, procedure
        self._hold(heard)
        self._last_s = np.where(present, times[:, 0], self._last_s)
        self._role = roles.astype(np.int64)
        self._go_arounds = self._go_arounds + (spoken[:, RUNWAY] == RUNWAY_GO_AROUND)
        self.forced_row = np.stack([forced, due & ~forced], axis=1)
        self.positions_row = positions_said
        if not (said_now | given_now).any() and not self.said_rows:     # records from the first predicted step on
            return said
        for column, value in enumerate(forbidden_row):
            self.forbidden[column].append(value)
        self.go_around_probability.append(go_around_drawn)
        self.go_around_permitted.append(go_around_permitted)
        self.procedure_blocked.append(blocked)
        self.permitted_rows.append(tuple(permitted_row))
        self.permitted_times.append(row.time_s[:, 0].cpu().numpy().copy())
        self.permitted_own.append(row.own[:, 0].cpu().numpy().copy())
        self.permitted_weight.append(runway_weight)
        self.drawn_probability.append(drawn_row)
        self.permitted_positions.append(parts)
        self.drawn_position_log_p.append(part_log_p)
        self.truncated_mass.append(truncated)
        self.said_rows.append(said_now.copy())
        return said

    def permitted(self, indices: Sequence[int] | None = None) -> Permitted:
        """The words every mask permitted at each row said so far, for the caller to keep: each aircraft's own said
        rows, in order (module docstring: a row of several roles; an aircraft said in fewer rows than another has its
        later rows padded as `Permitted.join` pads them); of the aircraft ``indices`` only (repeats permitted, in that
        order; every aircraft when not given), padded as with every aircraft: ``permitted().select(indices)``."""
        if not self.permitted_rows:
            raise ValueError("the speaker has said no row yet")
        said = np.stack(self.said_rows, axis=1)                          # [B, rows]
        rows = int(said.sum(axis=1).max())
        index = np.arange(len(said)) if indices is None else np.asarray(list(indices), dtype=np.int64)
        said = said[index]

        def own_rows(value: np.ndarray, fill: Any) -> np.ndarray:        # [B, rows, ...] → each aircraft's said rows first
            out = np.full((value.shape[0], rows, *value.shape[2:]), fill, dtype=value.dtype)
            for b in range(value.shape[0]):
                kept = value[b, said[b]]
                out[b, : len(kept)] = kept
            return out

        masks = []
        for c in range(len(COLUMNS)):
            width = max(row[c].shape[1] for row in self.permitted_rows)
            masks.append(own_rows(np.stack([np.pad(row[c][index], ((0, 0), (0, width - row[c].shape[1])))
                                            for row in self.permitted_rows], axis=1), False))
        times = own_rows(np.stack([row[index] for row in self.permitted_times], axis=1), np.nan)
        parts = own_rows(np.stack([row[index] for row in self.permitted_positions], axis=1), 0.0)
        parts[np.isnan(times), :, 1] = 1.0                               # a padded row: (0, 1, 0), as `RecordMasks.parts`
        return Permitted(tuple(masks), times,
                         own_rows(np.stack([row[index] for row in self.permitted_own], axis=1), 0.0), self.temperature,
                         own_rows(np.stack([row[index] for row in self.permitted_weight], axis=1), 1.0), parts,
                         self.heated)

    def copy(self, indices: Sequence[int], device: torch.device | None = None) -> Speaker:
        """A speaker of the aircraft ``indices`` of this one (repeats permitted), in that order: their cache, the state
        of their procedure masks, their words heard, their go-arounds, their roles and their records. Continued with the
        same inputs and numbers, a copy of every aircraft says what this speaker says (bit for bit; with copies of one
        aircraft that read their front `MERGED`, to the last bits of the attention). ``device``: the cache's (this one's
        when not given; e.g. a copy held in the host's memory). The cache holds the rows written and one step of room,
        the copies of an aircraft their rows to here once (`cache.Past.together`)."""
        indices = list(indices)
        out = object.__new__(Speaker)
        out.model, out.words, out.reach = self.model, self.words, self.reach
        out.temperature, out.heated = self.temperature, self.heated
        out.procedure = self.procedure.select(indices)
        out._n_candidates = self._n_candidates[indices].copy()
        out.memory = self.memory.copy(indices, device)
        out._hold([self._heard[i] for i in indices])
        out.forbidden = {c: [row[indices] for row in rows] for c, rows in self.forbidden.items()}
        out.go_around_probability = [row[indices] for row in self.go_around_probability]
        out.go_around_permitted = [row[indices] for row in self.go_around_permitted]
        out.procedure_blocked = [{c: mask[indices] for c, mask in row.items()} for row in self.procedure_blocked]
        out.permitted_rows = [tuple(mask[indices] for mask in row) for row in self.permitted_rows]
        out.permitted_times = [row[indices] for row in self.permitted_times]
        out.permitted_own = [row[indices] for row in self.permitted_own]
        out.permitted_weight = [row[indices] for row in self.permitted_weight]
        out.forced_weight = self.forced_weight
        out.drawn_probability = [row[indices] for row in self.drawn_probability]
        out.permitted_positions = [row[indices] for row in self.permitted_positions]
        out.drawn_position_log_p = [row[indices] for row in self.drawn_position_log_p]
        out.truncated_mass = [row[indices] for row in self.truncated_mass]
        out.said_rows = [row[indices] for row in self.said_rows]
        out._role = self._role[indices].copy()
        out._go_arounds = self._go_arounds[indices].copy()
        out.forced_row = self.forced_row[indices].copy()
        out.positions_row = self.positions_row[indices].copy()
        out._last_s = self._last_s[indices].copy()
        return out

    @staticmethod
    def together(parts: Sequence[tuple[Speaker, Sequence[int], int]], device: torch.device, room: int | None,
                 spent: Speaker | None = None) -> Speaker:
        """Aircraft of several speakers as one speaker, its cache on ``device``: ``parts`` each a speaker, its aircraft
        (repeats permitted) and the rows its clock moves later by (below 0: its first rows, before any of its aircraft's
        own, are left out), so that every part has encoded the same rows and said the same rows since. Each aircraft
        keeps what `copy` keeps, its cache with ``room`` rows past the rows written (a joint loop's, the steps to its
        next rebuild; None where they are not known: one step, as `copy`), its records of the rows said moved with its
        rows (a row its speaker did not say: said by none, nothing permitted). Continued with the same inputs and
        numbers, an aircraft says what it says in its own speaker (as `copy` says). The parts' model, words, temperature,
        heated columns and attention are one speaker's. ``spent``: a speaker among the parts that nothing reads after (the one this
        speaker replaces), its cache freed a layer at a time as it is copied, so that the device holds the two speakers'
        caches whole at no time."""
        first = parts[0][0]
        index = [np.asarray(list(aircraft), dtype=np.int64) for _, aircraft, _ in parts]
        shifts = [shift for _, _, shift in parts]
        out = object.__new__(Speaker)
        out.model, out.words, out.reach = first.model, first.words, first.reach
        if any(s.reach != first.reach for s, _, _ in parts):
            raise ValueError("speakers of different reaches together")
        if any((s.temperature, s.heated) != (first.temperature, first.heated) for s, _, _ in parts):
            raise ValueError("speakers of different temperatures or heated columns together")
        out.temperature, out.heated = first.temperature, first.heated
        if any(s.forced_weight != first.forced_weight for s, _, _ in parts):
            raise ValueError("speakers of different forced go-around weights together")
        out.forced_weight = first.forced_weight
        out.procedure = ProcedureMasks.together([(s.procedure, i) for (s, _, _), i in zip(parts, index)])
        out._n_candidates = np.concatenate([s._n_candidates[i] for (s, _, _), i in zip(parts, index)])
        out.memory = type(first.memory).together([(s.memory, i, shift) for (s, _, shift), i in zip(parts, index)],
                                                 room, device, None if spent is None else spent.memory)
        out._hold([s._heard[b] for (s, _, _), i in zip(parts, index) for b in i])

        def said(get: Callable[[Speaker], list[np.ndarray]], fill: Any) -> list[np.ndarray]:
            return _rows_together([get(s) for s, _, _ in parts], index, shifts, fill)

        out.forbidden = {c: said(lambda s, c=c: s.forbidden[c], np.nan) for c in first.forbidden}
        out.go_around_probability = said(lambda s: s.go_around_probability, np.nan)
        out.go_around_permitted = said(lambda s: s.go_around_permitted, False)
        blocked = {c: said(lambda s, c=c: [row[c] for row in s.procedure_blocked], False)
                   for c in first.procedure.columns}
        out.said_rows = said(lambda s: s.said_rows, False)
        out.procedure_blocked = [{c: rows[r] for c, rows in blocked.items()} for r in range(len(out.said_rows))]
        out.permitted_rows = list(zip(*(said(lambda s, c=c: [row[c] for row in s.permitted_rows], False)
                                        for c in range(len(COLUMNS)))))
        out.permitted_times = said(lambda s: s.permitted_times, np.nan)
        out.permitted_own = said(lambda s: s.permitted_own, 0.0)
        out.permitted_weight = said(lambda s: s.permitted_weight, 1.0)
        out.drawn_probability = said(lambda s: s.drawn_probability, np.nan)
        out.permitted_positions = said(lambda s: s.permitted_positions, 0.0)
        out.drawn_position_log_p = said(lambda s: s.drawn_position_log_p, np.nan)
        out.truncated_mass = said(lambda s: s.truncated_mass, np.nan)
        out._role = np.concatenate([s._role[i] for (s, _, _), i in zip(parts, index)])
        out._go_arounds = np.concatenate([s._go_arounds[i] for (s, _, _), i in zip(parts, index)])
        out.forced_row = np.concatenate([s.forced_row[i] for (s, _, _), i in zip(parts, index)])
        out.positions_row = np.concatenate([s.positions_row[i] for (s, _, _), i in zip(parts, index)])
        out._last_s = np.concatenate([s._last_s[i] for (s, _, _), i in zip(parts, index)])
        return out

    # ---- what a loop reads of the speaker, and does not change
    @property
    def heard(self) -> tuple[Heard, ...]:
        """Each aircraft's words in force as the inputs read them (`inputs.Heard`, `prior.loop.LoopRows`): copies."""
        return tuple(heard.copy() for heard in self._heard)

    @property
    def in_force(self) -> tuple[InForce | None, ...]:
        """Each aircraft's words in force (the grammar's), None before its first predicted step."""
        return self._in_force

    def _hold(self, heard: list[Heard]) -> None:
        """Keep ``heard`` as each aircraft's words in force, with what the masks read of them (computed once a row, not
        once a column: `in_force`, `grammar.in_force_arrays`)."""
        self._heard = heard
        self._in_force = tuple(h.state for h in heard)
        self._in_force_arrays = in_force_arrays(self._in_force)

    @property
    def go_arounds(self) -> np.ndarray:
        """The go-arounds each aircraft has said (a copy)."""
        return self._go_arounds.copy()

    @property
    def n_candidates(self) -> np.ndarray:
        """Each aircraft's number of candidates (a copy)."""
        return self._n_candidates.copy()

    def _go_around(self) -> np.ndarray:
        return self._in_force_arrays[2].copy()            # G of each aircraft (False before its first step)

    def _allowed(self, column: int, said: np.ndarray, others: Mapping[int, np.ndarray],
                 heights: Heights) -> np.ndarray:
        """``[B, words]``: the words of ``column`` (after the runway's) that every mask permits, after the row's earlier
        words ``said`` (module docstring); ``others`` the procedure's and the caller's masks of this column and every
        later one, the row's once its runway word is drawn; ``heights`` the row's values of both kinds (`_later_masks`)
        (`_masks_cpp.column_allowed`)."""
        return cpp.column_allowed(vocabulary(self.words), self._in_force_arrays, said, column, heights,
                                  self._n_candidates, [others.get(c) for c in range(len(COLUMNS))])

    def _runway_allowed(self, at: Position, reach: tuple[Any, ...], caller: Mapping[int, np.ndarray],
                        procedure: ProcedureMasks) -> np.ndarray:
        """``[B, words]``: the runway words every mask permits (module docstring): a runway word is permitted where some
        permitted heading word of the row can follow it — the grammar asked at the heading column after it, with the
        later columns' masks under the runway and G it leaves (exact, and one heading column's work for each runway
        word, not the whole row's; `_masks_cpp.runway_allowed`); ``reach`` the row's (`Reach.arrays`)."""
        return cpp.runway_allowed(*self._row_inputs(at, reach, procedure), [caller.get(c) for c in range(len(COLUMNS))],
                                  air=at.air, **procedure.terrain_inputs(at.track_deg))

    def _row_inputs(self, at: Position, reach: tuple[Any, ...], procedure: ProcedureMasks
                    ) -> tuple[Any, ...]:
        """What every mask of the row reads (`_masks_cpp`'s `RowInputs`), in the order of its functions' arguments."""
        require_float64(at.e_m, at.n_m, at.height_m, at.ground_speed_mps, at.path_angle_deg)
        if (self.words.spec.words_frame == "air") != (at.air is not None):
            raise ValueError(f"a {self.words.spec.words_frame}-referenced vocabulary's masks read "
                             + ("each aircraft's airspeed and wind (`Position.air`)" if at.air is None
                                else "no airspeed or wind"))
        return (vocabulary(self.words), self._in_force_arrays, at.height_m, reach, self._n_candidates,
                procedure.arrays(), at.e_m, at.n_m, at.ground_speed_mps, procedure.rules.values())

    def _runway_after(self, word: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return runway_after(word, self.in_force, self._n_candidates)

    def _later_masks(self, runway_words: np.ndarray, at: Position, reach: tuple[Any, ...],
                     procedure: ProcedureMasks, caller: Mapping[int, np.ndarray], heading_said: np.ndarray | None = None
                     ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], Heights]:
        """The masks of the columns after the runway, once the runway word of a row is drawn (computed once a row):
        under the runway and G that ``runway_words`` (`UNCHANGED` for an aircraft not said, which keeps its own) leave
        to each aircraft, the procedure's masks (``held``), for each column from the heading on the procedure's and
        the caller's together, and the values of both kinds (`Heights` of [B] arrays, NaN no bound: the reach and
        the procedure's bounds together; `_masks_cpp.later_masks`); ``heading_said``: the row's heading words once drawn (rule 15's altitude
        mask and floor are then theirs, `ProcedureMasks.permitted`)."""
        held, others, heights = cpp.later_masks(*self._row_inputs(at, reach, procedure),
                                                [caller.get(c) for c in range(len(COLUMNS))],
                                                np.ascontiguousarray(runway_words, dtype=np.int64), air=at.air,
                                                **procedure.terrain_inputs(at.track_deg, heading_said))
        return held, others, Heights(*heights)
