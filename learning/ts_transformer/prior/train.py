"""Training the prior (the pre-training of the base model): teacher forcing, the loss of each step and column, and the
stop on the select days.

**The loss** (the thesis's pre-training loss) is the four columns' (primitives') cross entropy at every asked row
(`batch.RowTensors.asked`: present, at or after the first predicted step), each head reading the truth of the columns
before it; and of each position column (`batch.POSITION_COLUMNS`; stage B handover §2.5, every weight 1) the binary
cross entropy of "a new position is said" at the asked rows whose class is unchanged (a row that says a class says its
position: no loss there) and the negative log density
of the position said at the asked rows that say one, untruncated
(the masks are the speaker's, as for the classes; the truncated Gaussians' density is finite on all of [0, 1], so no
position is clipped). `LOSS_TERMS` names the 10 terms. The per-step loss of a set of
instruction sequences (sentences) is the sum over its asked rows and the terms, divided by its asked rows.

**The loop** trains on a run's train sentences (`runs.RunData`) with AdamW, a linear warm-up and gradient clipping,
in batches of sentences of similar length of at most ``tokens_per_batch`` padded rows, shuffled each epoch. After each
epoch it reads the per-step loss on the run's select sentences, keeps the state of the epoch with the smallest one
and stops after ``patience`` epochs without a smaller one, or at ``max_epochs``. It reads nothing else.
`TrainConfig`'s defaults are configuration C (the start configuration of the design); the stop: 15 epochs without a
smaller select loss, at most 150.

**The schedule** (`SCHEDULES`): after the warm-up the learning rate stays constant (``constant``, the default; a run
recorded without a schedule reads as constant), or falls along a cosine to 0 at the last step of ``max_epochs``
(``cosine``, every epoch trained: its patience is at least ``max_epochs``). Each epoch's row records the learning rate
of its last step and the mean and largest gradient norm before the clip.

**The learning-rate range test** (`learning_rate_range`, Smith 2017): from the initial weights, a few hundred steps with
the learning rate rising exponentially; `range_choice` takes a tenth of the learning rate at the smallest smoothed loss.

**The words drawn** (`masked_log_probability`, post-training): the log-probability of each word a speaker drew under
its records, ``[B, R, len(DRAWN_TERMS)]``: the four columns' classes under the masks they were drawn under, then each
position column's "said" where it was free, then each position column's position truncated to the part it was drawn in
(`model.position_log_probability`; the user 2026-12-08), each read from the speaker's records (`speaker.Permitted`).

Design: prior.md §5, §7, §12 (D31, D40, D96, D107, D205).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
import torch
from torch import nn

from vocabulary.words import COLUMNS, EVERY_COLUMN, RUNWAY
from ts_transformer.prior.batch import POSITION_COLUMNS, RowTensors, SentenceRows, collate, require_words
from ts_transformer.prior.model import Outputs, Prior, position_log_probability, require_eval
from ts_transformer.prior.runs import RunData
from ts_transformer.prior.speaker import Permitted


#: The loss's terms (module docstring): each column's class, then each position column's "said", then its position.
LOSS_TERMS = (*COLUMNS, *(f"{name}_said" for name in POSITION_COLUMNS),
              *(f"{name}_position" for name in POSITION_COLUMNS))
#: The terms of a drawn row's log-probability (`masked_log_probability`): each column's class, then each position
#: column's "said", then each position column's position (module docstring, The words drawn).
DRAWN_TERMS = (*COLUMNS, *(f"{name}_said" for name in POSITION_COLUMNS),
               *(f"{name}_position" for name in POSITION_COLUMNS))
#: The first terms of `LOSS_TERMS`, never negative (cross entropies): what the range test's divergence reads.
NON_NEGATIVE_TERMS = len(COLUMNS) + len(POSITION_COLUMNS)
#: The learning-rate schedules after the warm-up (module docstring).
SCHEDULES = ("constant", "cosine")
#: The parameters the weight decay shrinks (`TrainConfig.decay_scope`; stage C's `Settings.decay_scope`, stage D's
#: `MultiSettings.decay_scope`; `decay_groups`): `DECAY_ALL`, every parameter (every run before 2026-11-28);
#: `DECAY_WEIGHTS`, only the weight matrices — no bias, no norm gain and no embedding table (a parameter of fewer than
#: two dimensions, or the weight of an `nn.Embedding`), which the decay would pull to 0 and whose rare rows get no
#: gradient to hold them. A new run takes `DECAY_WEIGHTS` (the user 2026-11-28: "这三项都默认不衰减").
DECAY_ALL, DECAY_WEIGHTS = "all", "weights"
DECAY_SCOPES = (DECAY_ALL, DECAY_WEIGHTS)
#: How the training batches are made (`TrainConfig.batches_by`, `train_groups`): `BY_LENGTH`, sentences of similar
#: length (every run before 2026-11-28), so that a batch of airports with other counts of candidates pads each to the
#: most (4 to 8 in the in-service set); `BY_LENGTH_AND_CANDIDATES`, of similar length and the same count of candidates.
BY_LENGTH, BY_LENGTH_AND_CANDIDATES = "length", "length_and_candidates"
BATCHES_BY = (BY_LENGTH, BY_LENGTH_AND_CANDIDATES)


def decay_groups(model: nn.Module, groups: Sequence[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    """The optimizer's parameter groups ``groups`` (each a dict with its ``params`` and its own options, of
    ``model``'s parameters) under the decay scope ``scope`` (`DECAY_SCOPES`): `DECAY_ALL`, as given; `DECAY_WEIGHTS`,
    each group as its decayed parameters with its options, then its others with the same options and ``weight_decay``
    0 (a part without parameters left out). Refused by name for a scope of none of them."""
    if scope not in DECAY_SCOPES:
        raise ValueError(f"decay scope {scope!r} is none of {DECAY_SCOPES}")
    if scope == DECAY_ALL:
        return [dict(group) for group in groups]
    tables = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    out = []
    for group in groups:
        params = list(group["params"])
        kept = [p for p in params if p.ndim < 2 or id(p) in tables]
        decayed = [p for p in params if not (p.ndim < 2 or id(p) in tables)]
        out += [part for part in ({**group, "params": decayed}, {**group, "params": kept, "weight_decay": 0.0})
                if part["params"]]
    return out


@dataclass(frozen=True)
class TrainConfig:
    tokens_per_batch: int = 16_384
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    clip_norm: float = 5.0               # the user 2026-11-28 (1.0 before: clipped almost every step)
    max_epochs: int = 150                # a limit of time; the stop is the patience
    patience: int = 15                   # epochs without a smaller select loss
    seed: int = 1337
    schedule: str = "constant"           # `SCHEDULES`
    decay_scope: str = DECAY_WEIGHTS     # `DECAY_SCOPES` (the user 2026-11-28)
    batches_by: str = BY_LENGTH          # `BATCHES_BY`

    def __post_init__(self) -> None:
        for name in ("tokens_per_batch", "warmup_steps", "max_epochs", "patience"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule {self.schedule!r} is not one of {SCHEDULES}")
        if self.decay_scope not in DECAY_SCOPES:
            raise ValueError(f"decay_scope {self.decay_scope!r} is not one of {DECAY_SCOPES}")
        if self.batches_by not in BATCHES_BY:
            raise ValueError(f"batches_by {self.batches_by!r} is not one of {BATCHES_BY}")
        if self.schedule == "cosine" and self.patience < self.max_epochs:
            raise ValueError(f"a cosine schedule trains every one of its {self.max_epochs} epochs: patience "
                             f"{self.patience} would cut it")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def length_groups(lengths: Sequence[int], tokens: int, rng: np.random.Generator | None,
                  kinds: Sequence[int] | None = None) -> list[list[int]]:
    """Indices in groups of similar length, each at most ``tokens`` padded rows (a longer one is a group of its own).
    With ``rng`` the sentences of one length are drawn in a new order and the groups shuffled, so each call makes new
    groups; without it, in length order. With ``kinds`` (one value a sentence), a group holds one kind only (the
    sentences sorted by kind first)."""
    groups: list[list[int]] = []
    current: list[int] = []
    ties = rng.permutation(len(lengths)) if rng is not None else np.arange(len(lengths))
    kind = (lambda i: 0) if kinds is None else (lambda i: kinds[i])
    for i in sorted(range(len(lengths)), key=lambda i: (kind(i), lengths[i], ties[i])):
        if current and (lengths[i] * (len(current) + 1) > tokens or kind(i) != kind(current[0])):
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    if rng is not None:
        rng.shuffle(groups)
    return groups


def train_kinds(sentences: Sequence[SentenceRows], config: TrainConfig) -> list[int] | None:
    """The kinds `length_groups` keeps apart in the training batches under ``config.batches_by``: each sentence's count
    of candidates (`BY_LENGTH_AND_CANDIDATES`), or None (`BY_LENGTH`)."""
    return [s.candidates.shape[1] for s in sentences] if config.batches_by == BY_LENGTH_AND_CANDIDATES else None


def learning_rate_factor(step: int, config: TrainConfig, total_steps: int) -> float:
    """The learning rate's factor at optimiser step ``step`` (0 the first) of a run of ``total_steps`` steps: linear over
    the warm-up, then 1 (``constant``) or a cosine from 1 at the first step after the warm-up toward 0 one step after
    the last (``cosine``: every step learns)."""
    if step < config.warmup_steps:
        return (step + 1) / config.warmup_steps
    if config.schedule == "constant":
        return 1.0
    span = max(total_steps - config.warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(step - config.warmup_steps, span) / span))


def step_nll(outputs: Outputs, rows: RowTensors,
             asked: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """``[B, R, len(LOSS_TERMS)]``: the teacher-forced loss of each row and term (module docstring), 0 where the row
    is not asked or the term does not apply. ``asked``: the asked rows' places (``rows.asked.nonzero(as_tuple=True)``;
    None: found here), found once for every column: indexing by them reads and writes what the mask does, in its order,
    with one wait for the device in place of one a column."""
    where = rows.asked.nonzero(as_tuple=True) if asked is None else asked
    logits, count = outputs.classes, len(COLUMNS)
    nll = logits[0].new_zeros((*rows.asked.shape, len(LOSS_TERMS)))
    for c, logit in enumerate(logits):
        nll[..., c][where] = nn.functional.cross_entropy(logit[where], rows.targets[..., c][where], reduction="none")
    said = ~torch.isnan(rows.target_positions)
    for k, out in enumerate(outputs.positions):
        unchanged = rows.asked & (rows.targets[..., RUNWAY + 1 + k] == 0)
        bce = nn.functional.binary_cross_entropy_with_logits(out.said, said[..., k].to(out.said.dtype),
                                                             reduction="none")
        nll[..., count + k] = torch.where(unchanged, bce, torch.zeros_like(bce))
        density = -out.log_density(rows.target_positions[..., k].nan_to_num(0.5).to(out.centre.dtype))
        nll[..., count + len(POSITION_COLUMNS) + k] = torch.where(rows.asked & said[..., k], density,
                                                              torch.zeros_like(density))
    return nll


def column_nll(outputs: Outputs, rows: RowTensors,
               asked: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """``[len(LOSS_TERMS)]``: each term's loss summed over the asked rows (the arguments as `step_nll`'s)."""
    return step_nll(outputs, rows, asked).sum(dim=(0, 1))


def batch_nll(model: Prior, rows: RowTensors) -> tuple[torch.Tensor, int]:
    """``(each term's summed loss [len(LOSS_TERMS)], the asked rows)`` of one batch, teacher-forced; the asked rows
    found once (one wait for the device, which also gives their count)."""
    asked = rows.asked.nonzero(as_tuple=True)
    return column_nll(model(rows), rows, asked), int(asked[0].numel())


@torch.no_grad()
def evaluate(model: Prior, sentences: Sequence[SentenceRows], tokens_per_batch: int, device: torch.device
             ) -> dict[str, Any]:
    """The per-step loss of ``sentences``, in all and for each column, with dropout off."""
    model.eval()
    total, steps = torch.zeros(len(LOSS_TERMS), dtype=torch.float64, device=device), 0
    for group in length_groups([s.rows for s in sentences], tokens_per_batch, None):
        rows = collate([sentences[i] for i in group], device)
        nll, asked = batch_nll(model, rows)
        total += nll.double()
        steps += asked
    per_column = (total / steps).cpu().numpy()
    return {"loss_per_step": float(per_column.sum()), "per_column": dict(zip(LOSS_TERMS, per_column.tolist())),
            "steps": steps}


class RecordMasks:
    """A batch's speaker's records read on its rows once (`masked_log_probability`): for each aircraft its asked rows and
    the record row said at each, refused when a row has no record or when its own-state inputs are not the record's
    (records of another aircraft or another row; the caller keeps records and rows of the same aircraft in the same
    order); each column's mask on the batch's rows read once for each width of the logits and kept (`column`), so the
    models that score the same rows under the same records (the model, its pass start, the base) build it once."""

    def __init__(self, rows: RowTensors, permitted: Permitted) -> None:
        count, length = rows.asked.shape
        if permitted.time_s.shape[0] != count:
            raise ValueError(f"records of {permitted.time_s.shape[0]} aircraft for a batch of {count}")
        asked, times, own = rows.asked.cpu().numpy(), rows.time_s.cpu().numpy(), rows.own.cpu().numpy()
        aircraft, where, said = [], [], []
        for b in range(count):
            at_rows = np.flatnonzero(asked[b])
            at = {float(t): k for k, t in enumerate(permitted.time_s[b])}
            missing = [float(times[b, r]) for r in at_rows if float(times[b, r]) not in at]
            if missing:
                raise ValueError(f"aircraft {b}: no record of the rows at {missing[:3]} s")
            rows_said = np.array([at[float(times[b, r])] for r in at_rows], dtype=np.int64)
            if not np.array_equal(own[b, at_rows], permitted.own[b, rows_said]):
                raise ValueError(f"aircraft {b}: its rows' inputs are not those its records were said with (another "
                                 f"aircraft's records, or another sentence)")
            aircraft.append(np.full(len(at_rows), b, dtype=np.int64))
            where.append(at_rows)
            said.append(rows_said)
        self.shape = (count, length)
        self.device = rows.asked.device
        self.stored = permitted.masks
        self.stored_weight = permitted.runway_weight
        self.stored_parts = permitted.positions
        self._at = (np.concatenate(aircraft), np.concatenate(where), np.concatenate(said))
        self._columns: dict[tuple[int, int], torch.Tensor] = {}
        self._weight: torch.Tensor | None = None
        self._parts: torch.Tensor | None = None

    def column(self, column: int, width: int) -> torch.Tensor:
        """Column ``column``'s mask ``[B, R, width]`` on the device: at each asked row the record's permitted words (a
        record narrower than ``width`` permits none of the extra classes, one wider is refused unless its extra
        classes are all blocked), every word at a row not asked."""
        key = (column, width)
        if key not in self._columns:
            stored = self.stored[column]
            if stored.shape[-1] > width and stored[..., width:].any():
                raise ValueError(f"column {COLUMNS[column]}: the records permit a class past the batch's {width}")
            stored = np.pad(stored[..., :width], ((0, 0), (0, 0), (0, max(0, width - stored.shape[-1]))))
            record = np.ones((*self.shape, width), dtype=bool)
            aircraft, where, said = self._at
            record[aircraft, where] = stored[aircraft, said]
            self._columns[key] = torch.as_tensor(record, device=self.device)
        return self._columns[key]

    def runway_weight(self) -> torch.Tensor | None:
        """``[B, R]`` on the device: at each asked row the record's weight of its runway word in the loss
        (`speaker.Permitted.runway_weight`), 1 at a row not asked; None where every weight is 1 (no forced row of the
        mixed forced go-around)."""
        if self._weight is None:
            aircraft, where, said = self._at
            weight = np.ones(self.shape, dtype=np.float32)
            weight[aircraft, where] = self.stored_weight[aircraft, said]
            self._weight = torch.as_tensor(weight, device=self.device)
        return None if bool((self._weight == 1.0).all()) else self._weight

    def parts(self) -> torch.Tensor:
        """``[B, R, 3, 3]`` float64 on the device: at each asked row each position column's part and freedom of the
        record (`speaker.Permitted.positions`: low, high, free), (0, 1, 0) at a row not asked."""
        if self._parts is None:
            aircraft, where, said = self._at
            parts = np.zeros((*self.shape, *self.stored_parts.shape[2:]), dtype=np.float64)
            parts[..., 1] = 1.0
            parts[aircraft, where] = self.stored_parts[aircraft, said]
            self._parts = torch.as_tensor(parts, device=self.device)
        return self._parts

    def on(self, device: torch.device) -> RecordMasks:
        """These records with their masks built on ``device`` (read on another device, e.g. ahead on the CPU:
        `campaign.round_pass.prefetched`); the masks built on the other device are dropped and built again here."""
        out = copy.copy(self)
        out.device, out._columns, out._weight, out._parts = torch.device(device), {}, None, None
        return out

    def select(self, index: torch.Tensor) -> SelectedMasks:
        """The masks of the aircraft ``index`` (a tensor of the batch's aircraft), in that order (`SelectedMasks`)."""
        return SelectedMasks(self, index)


class SelectedMasks:
    """The masks of some aircraft of a batch (`RecordMasks.select`): each column's the batch's at those aircraft."""

    def __init__(self, masks: RecordMasks, index: torch.Tensor) -> None:
        self.masks, self.index = masks, index

    def column(self, column: int, width: int) -> torch.Tensor:
        return self.masks.column(column, width)[self.index]

    def runway_weight(self) -> torch.Tensor | None:
        weight = self.masks.runway_weight()
        return None if weight is None else weight[self.index]

    def parts(self) -> torch.Tensor:
        return self.masks.parts()[self.index]


def masked_log_probability(model: Prior, rows: RowTensors, permitted: Permitted, extra: Any = None) -> torch.Tensor:
    """``[B, R, len(DRAWN_TERMS)]``: the log-probability of the words ``rows.targets`` and the positions
    ``rows.target_positions`` at each asked row (module docstring, The words drawn), under the speaker's records
    ``permitted`` (`speaker.Permitted`: the words every mask permitted at each row it said, the rows' times, the
    temperature and the columns it heated), teacher-forced with the caller's input of the added modules ``extra``, with gradients; 0 at a row that
    is not asked. Each asked row reads the record of the row said at its time (`RecordMasks`, refused by name when there
    is none or when its own-state inputs are not the record's). At the parameters that spoke, the probability is the
    one the speaker drew the word from (within the float tolerance); a word the record blocks has probability 0.
    Refused for a model with any module in training mode: the teacher-forced loss (`batch_nll`) is not. A caller that
    scores the same rows under the same records with several models reads the records once (`RecordMasks`,
    `log_probability_under`)."""
    return log_probability_under(model, rows, RecordMasks(rows, permitted), permitted.temperature, extra,
                                 heated=permitted.heated)


def log_probability_under(model: Prior, rows: RowTensors, masks: RecordMasks | SelectedMasks, temperature: float,
                          extra: Any = None, *, heated: tuple[int, ...] = EVERY_COLUMN) -> torch.Tensor:
    """`masked_log_probability` with the records read already (``masks``, of these rows) at ``temperature`` on the
    columns ``heated`` (the others' classes at 1: `speaker.Speaker.heated`)."""
    require_eval(model, "the log-probability under the speaker's records")
    count, length = rows.asked.shape
    outputs = model(rows, extra)
    logits = outputs.classes
    out = logits[0].new_zeros((count, length, len(DRAWN_TERMS)))
    for column, logit in enumerate(logits):
        masked = logit.masked_fill(~masks.column(column, logit.shape[-1]), float("-inf"))
        log_p = torch.log_softmax(masked / temperature if column in heated else masked, dim=-1)
        chosen = log_p.gather(-1, rows.targets[..., column: column + 1])[..., 0]
        out[..., column] = torch.where(rows.asked, chosen, torch.zeros_like(chosen))
    parts = masks.parts()
    for k, position in enumerate(outputs.positions):
        terms = position_log_probability(position, rows.target_positions[..., k], parts[..., k, 0], parts[..., k, 1],
                                         parts[..., k, 2] > 0.5)
        for j, term in enumerate(terms):                          # "said", then the position
            term = term.to(out.dtype)
            out[..., len(COLUMNS) + j * len(POSITION_COLUMNS) + k] = torch.where(rows.asked, term,
                                                                                   torch.zeros_like(term))
    return out


@torch.no_grad()
def first_step_runway(model: Prior, sentences: Sequence[SentenceRows], tokens_per_batch: int, device: torch.device
                      ) -> dict[str, Any]:
    """The runway word of the first predicted step (a readout of a cross-validation fold, not used for the choice): of
    ``sentences``, how many the model's most probable runway class there (the head's own, teacher-forced up to that
    row; the runway head reads no column before it) is the labelled one."""
    model.eval()
    right = 0
    for group in length_groups([s.rows for s in sentences], tokens_per_batch, None):
        rows = collate([sentences[i] for i in group], device)
        runway = model(rows).classes[RUNWAY]
        right += int((runway[rows.first].argmax(dim=-1) == rows.targets[..., RUNWAY][rows.first]).sum())
    return {"sentences": len(sentences), "top1": right, "share": right / len(sentences)}


class TrainResult(NamedTuple):
    state: dict[str, torch.Tensor]       # the weights of the best epoch
    best_epoch: int
    history: list[dict[str, Any]]        # one row an epoch


def train(model: Prior, data: RunData, config: TrainConfig, device: torch.device, log: Callable[[str], None]
          ) -> TrainResult:
    """Train ``model`` (on ``device``; the caller seeds its initial weights) on ``data`` (module docstring). The seed
    sets the batch order and dropout."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    optimiser = torch.optim.AdamW(decay_groups(model, [{"params": list(model.parameters())}], config.decay_scope),
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    for sentences in (data.train, data.select):
        require_words(sentences, model.config.word_values)
    lengths = [s.rows for s in data.train]
    # the same number of batches every epoch: the groups' sizes depend on the lengths alone, not on their order
    kinds = train_kinds(data.train, config)
    total_steps = len(length_groups(lengths, config.tokens_per_batch, None, kinds)) * config.max_epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser,
                                                 lambda step: learning_rate_factor(step, config, total_steps))
    best, best_state, best_epoch, stale, history = float("inf"), {}, 0, 0, []
    for epoch in range(1, config.max_epochs + 1):
        started = time.perf_counter()
        model.train()
        # summed on the device and read once an epoch: a step waits for the device only to find its asked rows
        total = torch.zeros((), dtype=torch.float64, device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        steps, norms = 0, []
        for group in length_groups(lengths, config.tokens_per_batch, rng, kinds):
            nll, asked = batch_nll(model, collate([data.train[i] for i in group], device))
            loss = nll.sum() / asked
            finite &= torch.isfinite(loss.detach())
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm).detach())
            rate = optimiser.param_groups[0]["lr"]
            optimiser.step()
            schedule.step()
            total += loss.detach().double() * asked
            steps += asked
        if not bool(finite):
            raise FloatingPointError(f"epoch {epoch}: a training loss is not finite")
        total = float(total)
        norm = torch.stack(norms).double().cpu()
        select = evaluate(model, data.select, config.tokens_per_batch, device)
        if not np.isfinite(select["loss_per_step"]):
            raise FloatingPointError(f"epoch {epoch}: the select loss is {select['loss_per_step']}")
        row = {"epoch": epoch, "train_loss_per_step": total / steps, "select_loss_per_step": select["loss_per_step"],
               "select_per_column": select["per_column"],
               "learning_rate": rate,
               "grad_norm": {"mean": float(norm.mean()), "max": float(norm.max())},
               "seconds": time.perf_counter() - started}
        history.append(row)
        improved = select["loss_per_step"] < best
        if improved:
            best, best_epoch, stale = select["loss_per_step"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        log(f"epoch {epoch:2d}  train {row['train_loss_per_step']:.4f}  select {row['select_loss_per_step']:.4f}"
            f"{'  (best)' if improved else ''}  {row['seconds']:.0f}s")
        if stale >= config.patience:
            break
    return TrainResult(best_state, best_epoch, history)


def learning_rate_range(model: Prior, data: RunData, config: TrainConfig, device: torch.device, *, steps: int,
                        low: float, high: float) -> list[dict[str, float]]:
    """The learning-rate range test (module docstring): from ``model``'s weights, up to ``steps`` AdamW steps (the
    config's weight decay and clip, no warm-up, no schedule) on the train batches drawn as `train` draws them (the
    config's seed), the learning rate of step k = ``low`` · (``high`` / ``low``)^(k / (steps − 1)); each step's
    learning rate, training loss per asked row and its non-negative part (``classes``: the class and "said" terms,
    `NON_NEGATIVE_TERMS`). Stops after a step whose loss is not finite or whose smoothed non-negative part
    (`smoothed`) is above 4 times its smallest so far (`range_diverged`): the loss has diverged."""
    if steps < 2 or not 0 < low < high:
        raise ValueError(f"a range test needs at least 2 steps and 0 < low < high, got {steps}, {low}, {high}")
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    require_words(data.train, model.config.word_values)
    optimiser = torch.optim.AdamW(decay_groups(model, [{"params": list(model.parameters())}], config.decay_scope),
                                  lr=low, weight_decay=config.weight_decay)
    lengths = [s.rows for s in data.train]
    model.train()
    rows: list[dict[str, float]] = []
    kinds = train_kinds(data.train, config)
    while len(rows) < steps:
        for group in length_groups(lengths, config.tokens_per_batch, rng, kinds):
            rate = low * (high / low) ** (len(rows) / (steps - 1))
            for parameters in optimiser.param_groups:
                parameters["lr"] = rate
            nll, asked = batch_nll(model, collate([data.train[i] for i in group], device))
            loss = nll.sum() / asked
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimiser.step()
            rows.append({"learning_rate": rate, "loss": float(loss.detach()),
                         "classes": float(nll.detach()[:NON_NEGATIVE_TERMS].sum() / asked)})
            if not math.isfinite(rows[-1]["loss"]) or range_diverged(smoothed([row["classes"] for row in rows])) \
                    or len(rows) == steps:
                return rows
    raise AssertionError("unreachable: the loop returns at its last step")


#: The smoothing of the range test's losses: an exponential moving average with this weight on the past, corrected for
#: its start (fastai's ``lr_find``).
RANGE_SMOOTHING = 0.98
#: The range test's choice: the learning rate at the smallest smoothed loss divided by this (fastai's "minimum / 10").
RANGE_DIVISOR = 10.0


def range_diverged(smooth: Sequence[float]) -> bool:
    """A range test has diverged: the smoothed non-negative part of its loss (``classes``) is above 4 times its
    smallest (fastai's rule). The position terms are negative log densities, so the whole loss may be negative and
    its zero says nothing: the rule reads the part that is never negative (Claude's choice, stage B handover §10)."""
    return smooth[-1] > 4.0 * min(smooth)


def smoothed(losses: Sequence[float]) -> list[float]:
    """The range test's losses smoothed (`RANGE_SMOOTHING`, bias-corrected)."""
    average, out = 0.0, []
    for k, loss in enumerate(losses, start=1):
        average = RANGE_SMOOTHING * average + (1.0 - RANGE_SMOOTHING) * loss
        out.append(average / (1.0 - RANGE_SMOOTHING ** k))
    return out


def range_choice(rows: Sequence[dict[str, float]]) -> dict[str, Any]:
    """The learning rate a range test chooses: `RANGE_DIVISOR` below the one at the smallest smoothed loss (the steps
    whose loss is finite); whether the test diverged before its last step, and whether that smallest loss is at its last
    step run, finite (then where the test stopped decides the choice, not the loss)."""
    finite = [row for row in rows if math.isfinite(row["loss"])]
    smooth = smoothed([row["loss"] for row in finite])
    at = int(np.argmin(smooth))
    return {"rule": f"the learning rate at the smallest smoothed loss (smoothing {RANGE_SMOOTHING}, bias-corrected) "
                    f"divided by {RANGE_DIVISOR:g}",
            "diverged": len(finite) < len(rows) or range_diverged(smoothed([row["classes"] for row in finite])),
            "minimum_at_last_step": finite[at] is rows[-1],
            "smallest_smoothed_loss": smooth[at], "at_step": at, "at_learning_rate": finite[at]["learning_rate"],
            "chosen_learning_rate": finite[at]["learning_rate"] / RANGE_DIVISOR}


def largest_batches(sentences: Sequence[SentenceRows], tokens_per_batch: int) -> list[list[int]]:
    """The batches of `length_groups` that may need the most memory: the one with the most padded row-candidates
    (the candidate tokens) and the one of the longest sentences (the time attention, whose cost can grow with the
    square of the rows) — one batch when they are the same."""
    groups = length_groups([s.rows for s in sentences], tokens_per_batch, None)
    most = max(groups, key=lambda group: max(sentences[i].rows for i in group) * len(group)
               * max(sentences[i].candidates.shape[1] for i in group))
    longest = max(groups, key=lambda group: max(sentences[i].rows for i in group))
    return [most] if longest == most else [most, longest]


def largest_batch_memory(model: Prior, sentences: Sequence[SentenceRows], config: TrainConfig, device: torch.device
                         ) -> dict[str, Any]:
    """One teacher-forced forward and backward pass of each of `largest_batches`, the gradients cleared: the peak GPU
    memory the allocator reserved on a CUDA ``device`` (None on the CPU), the memory the training adds on top (AdamW's
    two moments, the gradients and the copy of the best state: four times the parameters) and each batch's shape — the
    check at the formal size before a run."""
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    shapes = []
    for group in largest_batches(sentences, config.tokens_per_batch):
        rows = collate([sentences[i] for i in group], device)
        nll, asked = batch_nll(model, rows)
        (nll.sum() / asked).backward()
        model.zero_grad(set_to_none=True)
        shapes.append({"sentences": len(group), "rows": int(rows.present.shape[1]),
                       "candidates": int(rows.valid.shape[1])})
    peak = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_reserved(device))
    state = 4 * sum(p.numel() * p.element_size() for p in model.parameters())
    return {"batches": shapes, "gpu_peak_reserved_bytes": peak, "training_state_bytes": state}
